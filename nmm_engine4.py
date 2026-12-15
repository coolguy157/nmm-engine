import sys
import time
import os
import pickle
import concurrent.futures
import multiprocessing
import cProfile
import pstats
import threading

# --- TABLEBASE & OPENING BOOK INTEGRATION ---
try:
    import tablebase
    TABLEBASE_AVAILABLE = True
except ImportError:
    TABLEBASE_AVAILABLE = False
    tablebase = None

# --- BITBOARD CONSTANTS & PRECOMPUTATION ---
FULL_BOARD_MASK = (1 << 23) - 1

MILLS_INDICES =[
    (0,1,2), (3,4,5), (8,9,10), (11,12,13), (14,15,16), (17,18,19), (20,21,22),
    (0,8,20), (3,9,17), (6,10,14), (15,18,21), (7,11,16), (5,12,19), (2,13,22),
    (0,3,6), (2,5,7), (14,17,20), (16,19,22)
]

NEIGHBORS_INDICES = {
    0:[1,3,8], 1:[0,2,4], 2:[1,5,13], 3:[0,4,6,9], 4:[1,3,5], 5:[2,4,7,12], 
    6:[3,7,10], 7:[5,6,11], 8:[0,9,20], 9:[3,8,10,17], 10:[6,9,14], 
    11:[7,12,16], 12:[5,11,13,19], 13:[2,12,22], 14:[10,15,17], 15:[14,16,18], 
    16:[11,15,19], 17:[9,14,18,20], 18:[15,17,19,21], 19:[12,16,18,22], 
    20:[8,17,21], 21:[18,20,22], 22:[13,19,21]
}


ALL_MILL_MASKS =[(1 << m[0]) | (1 << m[1]) | (1 << m[2]) for m in MILLS_INDICES]

MILL_MASKS_BY_POS = [[] for _ in range(23)]
for m_mask in ALL_MILL_MASKS:
    for i in range(23):
        if m_mask & (1 << i):
            MILL_MASKS_BY_POS[i].append(m_mask)

CENTRALITY_WEIGHTS = [len(MILL_MASKS_BY_POS[i]) for i in range(23)]  # 2, 2, 2, 3, 2, 3, 2, 2, 2, 3...

NEIGHBORS_MASKS = [0] * 23
for i in range(23):
    NEIGHBORS_MASKS[i] = sum(1 << n for n in NEIGHBORS_INDICES[i])

# Precomputed Centrality (spots belonging to multiple mills get higher base scores)
CENTRALITY_SCORE =[len(MILL_MASKS_BY_POS[i]) * 15 for i in range(23)]

# --- PERFORMANCE CONSTANTS ---
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2
MAX_SEARCH_DEPTH = 100
TT_SIZE = 1 << 22  # Fixed size TT: ~4 million entries. Using bitwise AND for fast indexing.
LOCAL_TT_MAX = 30000


def tt_index(state_key):
    # XOR-fold 64-bit state key for better distribution into TT_SIZE slots.
    return (state_key ^ (state_key >> 22) ^ (state_key >> 44)) & (TT_SIZE - 1)


def create_shared_tt_state():
    return {
        "tt_keys": multiprocessing.Array('Q', TT_SIZE, lock=False),
        "tt_vals": multiprocessing.Array('i', TT_SIZE, lock=False),
        "tt_depths": multiprocessing.Array('b', TT_SIZE, lock=False),
        "tt_flags": multiprocessing.Array('b', TT_SIZE, lock=False),
        "tt_src": multiprocessing.Array('b', TT_SIZE, lock=False),
        "tt_dst": multiprocessing.Array('b', TT_SIZE, lock=False),
    }

class TimeOutException(Exception):
    pass

def popcount(n):
    return n.bit_count() if hasattr(n, 'bit_count') else bin(n).count('1')

class NMMGrandmasterEngine4:
    def __init__(self, tt_state=None, enable_lmr=True):
        self.enable_lmr = enable_lmr
        self.positions_evaluated = 0
        self.nodes_visited = 0

        # Fast local front-cache for repeated probes in this process.
        self.tt_local = {}

        if tt_state is None:
            tt_state = create_shared_tt_state()

        # Shared TT backing store; workers should receive the same tt_state object.
        self.tt_keys = tt_state["tt_keys"]
        self.tt_vals = tt_state["tt_vals"]
        self.tt_depths = tt_state["tt_depths"]
        self.tt_flags = tt_state["tt_flags"]
        self.tt_src = tt_state["tt_src"]
        self.tt_dst = tt_state["tt_dst"]
        
        self.time_limit = 0.0
        self.best_root_move = None
        self.current_depth_best_move = None
        
        self.killer_moves = [[(-1, -1), (-1, -1)] for _ in range(MAX_SEARCH_DEPTH)]
        # [FIX] Restore history table to guide quiet move ordering
        self.history_table = [[0] * 23 for _ in range(23)]
        
        # Threading
        self.max_workers = min(8, (os.cpu_count() or 4))

        # --- TABLEBASE & OPENING BOOK INTEGRATION ---
        self.opening_book = self._load_opening_book()
        self.tablebase_available = TABLEBASE_AVAILABLE and hasattr(tablebase, 'table')
        self.opening_book_available = self.opening_book is not None

    def _tt_probe(self, state_key):
        local_entry = self.tt_local.get(state_key)
        if local_entry is not None:
            return local_entry

        idx = tt_index(state_key)
        key = self.tt_keys[idx]
        if key != state_key:
            return None

        # Read payload and confirm key is stable to reduce torn-read risk.
        val = self.tt_vals[idx]
        depth = self.tt_depths[idx]
        flag = self.tt_flags[idx]
        src = self.tt_src[idx]
        dst = self.tt_dst[idx]

        if self.tt_keys[idx] != state_key:
            return None

        entry = (val, depth, flag, src, dst)
        self.tt_local[state_key] = entry
        if len(self.tt_local) > LOCAL_TT_MAX:
            self.tt_local.clear()
        return entry

    def _tt_store(self, state_key, val, depth, flag, src, dst):
        idx = tt_index(state_key)
        prev_key = self.tt_keys[idx]
        prev_depth = self.tt_depths[idx] if prev_key == state_key else -1

        # Depth-preferred replacement on collisions.
        if prev_key != state_key and self.tt_depths[idx] > depth:
            return
        if prev_key == state_key and prev_depth > depth:
            return

        self.tt_vals[idx] = val
        self.tt_depths[idx] = depth
        self.tt_flags[idx] = flag
        self.tt_src[idx] = src
        self.tt_dst[idx] = dst
        # Publish key last.
        self.tt_keys[idx] = state_key

        entry = (val, depth, flag, src, dst)
        self.tt_local[state_key] = entry
        if len(self.tt_local) > LOCAL_TT_MAX:
            self.tt_local.clear()

    def _load_opening_book(self):
        """Load opening book from pickle file if available."""
        book_path = "opening_book.pickle"
        if os.path.exists(book_path):
            try:
                with open(book_path, "rb") as f:
                    data = pickle.load(f)
                    # data structure: {"frontier": deque(...), "ply": int}
                    # frontier contains tuples: (w_bb, b_bb, w_drops, b_drops, turn)
                    if isinstance(data, dict):
                        frontier = data.get("frontier")
                        if frontier is not None and not isinstance(frontier, set):
                            data["frontier_set"] = set(frontier)
                    # print(f"[+] Opened opening book from {book_path}")
                    return data
            except Exception as e:
                print(f"[-] Failed to load opening book: {e}")
                return None
        return None

    def lookup_tablebase(self, w_bb, b_bb, turn):
        """Look up position in tablebase. Returns score if found, None otherwise."""
        if not self.tablebase_available:
            return None
        try:
            cw, cb, ct = tablebase.canonicalize(w_bb, b_bb, turn)
            idx = tablebase.position_to_index(cw, cb)
            result = tablebase.table.get(idx)
            
            # Convert tablebase result to engine score
            if result == tablebase.WIN:
                return 100000 if turn == 0 else -100000
            elif result == tablebase.LOSS:
                return -100000 if turn == 0 else 100000
            elif result == tablebase.DRAW:
                return 0
            return None
        except Exception:
            return None

    def lookup_opening_book(self, w_bb, b_bb, w_drops, b_drops, turn):
        """Check if position is in opening book. Returns True if found."""
        if not self.opening_book_available:
            return False
        try:
            # If both sides have already placed 9 pieces, we're past the opening.
            # Count placed pieces directly from bitboards to be robust.
            white_placed = popcount(w_bb)
            black_placed = popcount(b_bb)
            if white_placed >= 9 and black_placed >= 9:
                return False

            frontier = self.opening_book.get("frontier_set")
            if frontier is None:
                frontier = self.opening_book.get("frontier", [])
            # frontier contains: (w_bb, b_bb, w_drops, b_drops, turn)
            return (w_bb, b_bb, w_drops, b_drops, turn) in frontier
        except Exception:
            return False

    def score_move(self, move, tt_best_move, depth, opening_book_bonus=False):
        # move = (new_my, new_opp, is_cap, src, dst)
        d_idx = min(depth, MAX_SEARCH_DEPTH - 1)
        if tt_best_move and move[3] == tt_best_move[0] and move[4] == tt_best_move[1]:
            return 2000000 # Evaluate TT Best Move absolutely first
        if move[2]: # Captures second
            return 1000000 + CENTRALITY_SCORE[move[4]]
        if opening_book_bonus:
            return 1500000 + CENTRALITY_SCORE[move[4]]  # Opening book moves ranked high
        if self.killer_moves[d_idx][0] == (move[3], move[4]):
            return 900000
        # [FIX] Add secondary killer move recognition
        if self.killer_moves[d_idx][1] == (move[3], move[4]):
            return 800000
            
        # [FIX] Use history table for quiet moves during the midgame (src >= 0)
        if move[3] >= 0:
            return self.history_table[move[3]][move[4]] + CENTRALITY_SCORE[move[4]]
            
        return CENTRALITY_SCORE[move[4]]

    # --- QUIESCENCE SEARCH (Handles Horizon Effect on Captures) ---
    def quiescence(self, my_bb, opp_bb, my_drops, opp_drops, alpha, beta, ply, q_depth=0):
        self.positions_evaluated += 1
        stand_pat = static_estimation_c(my_bb, opp_bb, my_drops, opp_drops)
        if stand_pat >= beta: return beta
        if alpha < stand_pat: alpha = stand_pat
            
        if q_depth >= 4: return stand_pat
        
        if my_drops == 0 and opp_drops == 0:
            if popcount(my_bb) <= 2: return -100000 + ply
            if popcount(opp_bb) <= 2: return 100000 - ply

        is_drop_phase = my_drops > 0
        captures = generate_drop_captures_c(my_bb, opp_bb) if is_drop_phase else generate_midgame_captures_c(my_bb, opp_bb)
        
        captures.sort(key=lambda m: self.score_move(m, None, 0), reverse=True)
        
        for m in captures:
            new_my, new_opp = m[0], m[1]
            n_md = opp_drops
            n_od = my_drops - 1 if is_drop_phase else 0
            
            score = -self.quiescence(new_opp, new_my, n_md, n_od, -beta, -alpha, ply + 1, q_depth + 1)
            if score >= beta: return beta
            if alpha < score: alpha = score
                
        return alpha

    # --- NEGAMAX WITH LMR & PHASE BLEEDING ---
    # --- NEGAMAX WITH LMR & PHASE BLEEDING ---
    def negamax(self, my_bb, opp_bb, my_drops, opp_drops, depth, alpha, beta, ply=0, is_root=False):
        self.nodes_visited += 1
        
        if self.time_limit > 0 and (self.nodes_visited & 255) == 0:
            if time.time() > self.time_limit: raise TimeOutException()

        # Phase-Aware unique state key
        state_key = (my_bb << 40) | (opp_bb << 17) | (my_drops << 8) | opp_drops
        
        tt_best_move = None
        tt_entry = self._tt_probe(state_key)
        if tt_entry is not None:
            val, tt_depth, tt_flag, tt_src, tt_dst = tt_entry
            tt_best_move = (tt_src, tt_dst)
            if not is_root and tt_depth >= depth:
                if val > 90000: val -= ply
                elif val < -90000: val += ply
                
                if tt_flag == EXACT: return val
                elif tt_flag == LOWERBOUND and val >= beta: return val
                elif tt_flag == UPPERBOUND and val <= alpha: return val

        # --- TABLEBASE LOOKUP (endgame lookup) ---
        if my_drops == 0 and opp_drops == 0:
            tb_score = self.lookup_tablebase(my_bb, opp_bb, 0)  # Normalize to my perspective
            if tb_score is not None:
                return tb_score

        if my_drops == 0 and opp_drops == 0:
            if popcount(my_bb) <= 2: return -100000 + ply
            if popcount(opp_bb) <= 2: return 100000 - ply

        if depth == 0:
            return self.quiescence(my_bb, opp_bb, my_drops, opp_drops, alpha, beta, ply)
            
        orig_alpha = alpha
        best_value = -float('inf')
        best_move_obj = None
        
        is_drop_phase = my_drops > 0
        children = generate_drop_moves_c(my_bb, opp_bb) if is_drop_phase else generate_midgame_moves_c(my_bb, opp_bb)
        
        if not children and not is_drop_phase: return -100000 + ply

        children.sort(key=lambda m: self.score_move(m, tt_best_move, depth), reverse=True)
        
        for i, move in enumerate(children):
            new_my, new_opp, is_cap, src, dst = move
            is_tt_move = (tt_best_move and move[3] == tt_best_move[0] and move[4] == tt_best_move[1])
            
            n_my_drops = opp_drops
            n_opp_drops = my_drops - 1 if is_drop_phase else 0
            
            v = None
            
            # Late Move Reductions (LMR) logic
            if self.enable_lmr and i >= 4 and depth >= 3 and not is_cap and not is_tt_move:
                # Try reduced depth with a null-window
                v = -self.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth - 2, -alpha - 1, -alpha, ply + 1)
                if alpha < v < beta: # If it beats alpha, it needs a full re-search
                    # Do a full-depth, full-window re-search immediately
                    v = -self.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth - 1, -beta, -alpha, ply + 1)
                    
            if v is None:
                if i == 0:
                    v = -self.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth - 1, -beta, -alpha, ply + 1)
                else:
                    v = -self.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth - 1, -alpha - 1, -alpha, ply + 1)
                    if alpha < v < beta:
                        v = -self.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth - 1, -beta, -alpha, ply + 1)
            
            if v > best_value:
                best_value = v
                best_move_obj = move
                if is_root: self.current_depth_best_move = move
                    
            alpha = max(alpha, best_value)
            if alpha >= beta:
                if not is_cap:
                    # [FIX] Don't overwrite secondary killer with the exact same move
                    if self.killer_moves[depth][0] != (src, dst):
                        self.killer_moves[depth][1] = self.killer_moves[depth][0]
                        self.killer_moves[depth][0] = (src, dst)
                    # [FIX] Update History Heuristic for successful quiet cutoffs
                    if src >= 0:
                        self.history_table[src][dst] += depth ** 2
                break
                
        # TT Storage logic
        flag = EXACT
        if best_value <= orig_alpha: flag = UPPERBOUND
        elif best_value >= beta: flag = LOWERBOUND
        
        tt_val = best_value
        if tt_val > 90000: tt_val += ply
        elif tt_val < -90000: tt_val -= ply

        if best_move_obj is None:
            tt_src, tt_dst = -1, -1
        else:
            tt_src, tt_dst = best_move_obj[3], best_move_obj[4]

        self._tt_store(state_key, tt_val, depth, flag, tt_src, tt_dst)
        return best_value

    def _root_worker(self, new_my, new_opp, n_my_drops, n_opp_drops, depth):
        # Worker that searches a root child. Returns the score from root perspective.
        # depth here is depth-1 (child search depth)
        # Use full window search for independent evaluation
        score = -self.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth, -1000000, 1000000, ply=1, is_root=False)
        return score

    def iterative_deepening(self, root_my, root_opp, my_drops, opp_drops, target_depth, time_allowed=19.5):
        self.time_limit = time.time() + time_allowed
        self.best_root_move = None
        best_estimate = 0

        # Local TT is a per-search front cache; reset it between root searches.
        self.tt_local.clear()

        # Decay history so stale cutoffs do not dominate ordering forever.
        for src in range(23):
            row = self.history_table[src]
            for dst in range(23):
                row[dst] //= 2

        search_depth = target_depth if target_depth > 0 else MAX_SEARCH_DEPTH

        for current_depth in range(1, search_depth + 1):
            try:
                if self.time_limit > 0 and time.time() > self.time_limit:
                    break

                self.current_depth_best_move = None

                is_drop_phase = my_drops > 0
                children = generate_drop_moves_c(root_my, root_opp) if is_drop_phase else generate_midgame_moves_c(root_my, root_opp)

                if not children and not is_drop_phase:
                    break

                def score_with_opening_book_root(move):
                    new_my, new_opp, is_cap, src, dst = move
                    n_my_drops = opp_drops
                    n_opp_drops = my_drops - 1 if is_drop_phase else 0
                    in_book = (self.lookup_opening_book(new_my, new_opp, n_my_drops, n_opp_drops, 1) or
                               self.lookup_opening_book(new_opp, new_my, n_opp_drops, n_my_drops, 0))
                    return self.score_move(move, None, current_depth, opening_book_bonus=in_book)

                children.sort(key=score_with_opening_book_root, reverse=True)

                best_value = -float('inf')
                best_move = children[0]
                self.current_depth_best_move = children[0]

                timed_out = False
                for move in children:
                    if self.time_limit > 0 and time.time() > self.time_limit:
                        timed_out = True
                        break

                    new_my, new_opp, is_cap, src, dst = move
                    n_my_drops = opp_drops
                    n_opp_drops = my_drops - 1 if is_drop_phase else 0

                    try:
                        score = -self.negamax(
                            new_opp,
                            new_my,
                            n_my_drops,
                            n_opp_drops,
                            current_depth - 1,
                            -1000000,
                            1000000,
                            ply=1,
                            is_root=False,
                        )
                    except TimeOutException:
                        timed_out = True
                        break

                    if score > best_value:
                        best_value = score
                        best_move = move
                        self.current_depth_best_move = move
                    if abs(best_value) > 90000:
                        break

                if timed_out:
                    break

                if best_value == -float('inf') and best_move is not None:
                    self.positions_evaluated += 1
                    best_value = static_estimation_c(root_my, root_opp, my_drops, opp_drops)

                estimate = best_value

                self.best_root_move = self.current_depth_best_move
                if self.best_root_move is None:
                    self.best_root_move = best_move
                best_estimate = estimate

                if abs(best_estimate) > 90000:
                    break
            except TimeOutException:
                break

        return best_estimate


# Try to use the engine4 Cython-accelerated move generators. This is required;
# engine4 must not silently fall back to engine3 assets.
try:
    from nmm_engine4_c import (
        generate_drop_captures_c,
        generate_drop_moves_c,
        generate_midgame_captures_c,
        generate_midgame_moves_c,
        static_estimation_c,
    )  # type: ignore
except ImportError as exc:
    raise ImportError(
        "nmm_engine4 requires the compiled nmm_engine4_c extension. "
        "Build it with 'python setup.py build_ext --inplace'."
    ) from exc
print("[+] Using engine4 Cython-accelerated move generation + static eval (nmm_engine4_c)")


NMMGrandmasterEngine3 = NMMGrandmasterEngine4


def _process_root_worker(args):
    """Top-level worker for ProcessPoolExecutor. Creates a fresh engine and searches the given child.
    Args is a tuple: (new_my,new_opp,n_my_drops,n_opp_drops,depth,time_allowed)
    """
    if len(args) == 6:
        new_my, new_opp, n_my_drops, n_opp_drops, depth, time_allowed = args
        tt_state = None
    else:
        new_my, new_opp, n_my_drops, n_opp_drops, depth, time_allowed, tt_state = args

    eng = NMMGrandmasterEngine4(tt_state=tt_state)
    # set a local time limit so worker can exit early
    eng.time_limit = time.time() + max(0.0, time_allowed)
    try:
        score = -eng.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth, -1000000, 1000000, ply=1, is_root=False)
    except TimeOutException:
        score = -float('inf')
    return score

# --- UTILITIES & API HARNESS ---
def str_to_bitboards(board_str):
    w_bb = b_bb = 0
    for i, char in enumerate(board_str):
        if char == 'W': w_bb |= (1 << i)
        elif char == 'B': b_bb |= (1 << i)
    return w_bb, b_bb

def bitboards_to_str(w_bb, b_bb):
    return "".join(['W' if w_bb & (1 << i) else 'B' if b_bb & (1 << i) else 'x' for i in range(23)])


def infer_drops_from_board(board_str):
    white_count = board_str.count('W')
    black_count = board_str.count('B')
    return max(0, 9 - white_count), max(0, 9 - black_count)


def update_drops_after_move(board_before, board_after, w_drops, b_drops, is_white_move):
    """Track drops after a move. If a drop was made, decrement that player's drops."""
    before_w = board_before.count('W')
    before_b = board_before.count('B')
    after_w = board_after.count('W')
    after_b = board_after.count('B')
    
    new_w_drops = w_drops
    new_b_drops = b_drops
    
    if is_white_move:
        # White just moved; check if it was a drop
        if after_w > before_w:
            new_w_drops = max(0, w_drops - 1)
    else:
        # Black just moved; check if it was a drop
        if after_b > before_b:
            new_b_drops = max(0, b_drops - 1)
    
    return new_w_drops, new_b_drops


def resolve_play_root(board_str, engine_is_white):
    root_w, root_b = str_to_bitboards(board_str)
    if engine_is_white:
        return root_w, root_b
    return root_b, root_w


def run_play_search(engine, board_str, engine_is_white, target_depth=100, time_allowed=19.5, w_drops=None, b_drops=None):
    root_my, root_opp = resolve_play_root(board_str, engine_is_white)
    # If explicit drop counts provided, use them; otherwise infer from board string.
    if w_drops is None or b_drops is None:
        my_drops, opp_drops = infer_drops_from_board(board_str)
    else:
        my_drops, opp_drops = (w_drops, b_drops) if engine_is_white else (b_drops, w_drops)

    if root_my == 0 and root_opp == 0 and engine_is_white:
        children = generate_drop_moves_c(root_my, root_opp)
        if not children:
            raise ValueError("No legal move available")
        best_move = max(children, key=lambda move: engine.score_move(move, None, 1))
        final_board = bitboards_to_str(best_move[0], best_move[1])
        return 0, final_board, 0.0

    start_time = time.time()
    engine.nodes_visited = 0
    engine.best_root_move = None
    engine.current_depth_best_move = None

    eval_score = engine.iterative_deepening(
        root_my,
        root_opp,
        my_drops,
        opp_drops,
        target_depth=target_depth,
        time_allowed=time_allowed,
    )

    if engine.best_root_move is None:
        raise ValueError("No legal move available")

    if engine_is_white:
        final_w, final_b = engine.best_root_move[0], engine.best_root_move[1]
    else:
        final_b, final_w = engine.best_root_move[0], engine.best_root_move[1]

    final_board = bitboards_to_str(final_w, final_b)
    elapsed = time.time() - start_time
    return eval_score, final_board, elapsed


def run_play_session(engine, engine_is_white, board_str, target_depth=100, time_allowed=19.5, w_drops=None, b_drops=None):
    side_name = "white" if engine_is_white else "black"
    print(f"Play session started as {side_name}.")
    print("Enter the current board string after each opponent move, or 'quit' to exit.")
    if board_str == "x" * 23:
        print("Starting from an empty board.")
    else:
        print(f"Starting from: {board_str}")

    # Package the main engine's TT references so the ponder engine can write to them
    shared_tt = {
        "tt_keys": engine.tt_keys,
        "tt_vals": engine.tt_vals,
        "tt_depths": engine.tt_depths,
        "tt_flags": engine.tt_flags,
        "tt_src": engine.tt_src,
        "tt_dst": engine.tt_dst,
    }

    # If the engine is Black starting from an empty board, the opponent moves first.
    is_our_turn = engine_is_white

    while True:
        if is_our_turn:
            try:
                # Engine's 19.5 second turn
                eval_score, final_board, elapsed = run_play_search(
                    engine,
                    board_str,
                    engine_is_white,
                    target_depth=target_depth,
                    time_allowed=time_allowed,
                    w_drops=w_drops,
                    b_drops=b_drops,
                )
            except ValueError as exc:
                print(f"info {exc}")
                return 0

            # Track drops after this move
            w_drops, b_drops = update_drops_after_move(board_str, final_board, w_drops, b_drops, engine_is_white)
            print(f"bestmove {final_board}")
            print(f"info score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s drops_left ({w_drops},{b_drops})")
            
            board_str = final_board  # Update state to the move we just made

        # --- PONDERING PHASE ---
        ponder_engine = NMMGrandmasterEngine4(tt_state=shared_tt)
        
        def ponder_task():
            try:
                # Ponder by searching from the opponent's perspective.
                # time_allowed is massive so it runs continuously until interrupted.
                run_play_search(
                    ponder_engine,
                    board_str,
                    not engine_is_white,
                    target_depth=100,
                    time_allowed=1000000,
                    w_drops=w_drops,
                    b_drops=b_drops,
                )
            except Exception:
                pass # Expected behavior when TimeOutException is forced

        ponder_thread = threading.Thread(target=ponder_task, daemon=True)
        ponder_thread.start()

        # Wait for the opponent's physical move
        try:
            line = input().strip()
        except EOFError:
            break

        # --- INTERRUPT PONDERING ---
        # The while-loop handles race conditions where iterative_deepening might overwrite the limit
        while ponder_thread.is_alive():
            # Setting time_limit to > 0 (but far in the past) forces the negamax TimeOutException
            ponder_engine.time_limit = 1.0 
            ponder_thread.join(timeout=0.01)

        if not line:
            continue

        if line == "quit":
            break

        # Apply opponent's move and track drops
        opponent_board = line
        w_drops, b_drops = update_drops_after_move(board_str, opponent_board, w_drops, b_drops, not engine_is_white)
        board_str = opponent_board
        is_our_turn = True

    return 0


def resolve_root_state(board_str, w_drops, b_drops):
    root_w, root_b = str_to_bitboards(board_str)
    is_white_turn = (w_drops == b_drops)

    if is_white_turn:
        return root_w, root_b, w_drops, b_drops, True

    return root_b, root_w, b_drops, w_drops, False


def run_search(engine, board_str, w_drops, b_drops, target_depth=100, time_allowed=19.5):
    root_my, root_opp, my_drops, opp_drops, is_white_turn = resolve_root_state(board_str, w_drops, b_drops)

    start_time = time.time()
    engine.nodes_visited = 0

    eval_score = engine.iterative_deepening(
        root_my, root_opp, my_drops, opp_drops,
        target_depth=target_depth,
        time_allowed=time_allowed,
    )

    if is_white_turn:
        final_w, final_b = engine.best_root_move[0], engine.best_root_move[1]
    else:
        final_b, final_w = engine.best_root_move[0], engine.best_root_move[1]

    final_board = bitboards_to_str(final_w, final_b)
    elapsed = time.time() - start_time
    return eval_score, final_board, elapsed


def print_profile_report(profiler, limit=30):
    stats = pstats.Stats(profiler, stream=sys.stdout)
    stats.strip_dirs()

    print("\n=== cProfile: top cumulative time ===")
    stats.sort_stats("cumulative").print_stats(limit)

    print("\n=== cProfile: top self time ===")
    stats.sort_stats("tottime").print_stats(limit)

    print("\n=== cProfile: functions in nmm_engine4.py ===")
    stats.sort_stats("cumulative").print_stats("nmm_engine4.py")


def run_profiled_search(engine, board_str, w_drops, b_drops, target_depth=100, time_allowed=19.5, limit=30):
    profiler = cProfile.Profile()
    profiler.enable()
    eval_score, final_board, elapsed = run_search(
        engine,
        board_str,
        w_drops,
        b_drops,
        target_depth=target_depth,
        time_allowed=time_allowed,
    )
    profiler.disable()

    # Track drops after this move (determine whose turn it was by comparing drops)
    is_white_turn = (w_drops == b_drops)
    new_w_drops, new_b_drops = update_drops_after_move(board_str, final_board, w_drops, b_drops, is_white_turn)
    print(f"bestmove {final_board}")
    print(f"info score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s drops_left ({new_w_drops},{new_b_drops})")
    print_profile_report(profiler, limit=limit)
    return eval_score, final_board, elapsed

def uci_loop():
    engine = NMMGrandmasterEngine4()
    print("Engine Ready. Protocol: 'go <board_string> <w_drops_left> <b_drops_left>'")
    print("Profile with: 'profile <board_string> <w_drops_left> <b_drops_left> [depth] [time] [limit]'")
    print("Example (Turn 1): go xxxxxxxxxxxxxxxxxxxxxxx 9 9")
    if engine.tablebase_available:
        print("[+] Tablebase loaded: endgame positions will use exact evaluation")
    else:
        print("[-] Tablebase not available")
    if engine.opening_book_available:
        print("[+] Opening book loaded: opening moves will be prioritized")
    else:
        print("[-] Opening book not available")
    
    while True:
        try:
            line = input().strip()
        except EOFError:
            break
            
        if not line: continue
        parts = line.split()
        command = parts[0]
        
        if command == "quit":
            break
        elif command == "go" and len(parts) >= 4:
            board_str = parts[1]
            w_drops = int(parts[2])
            b_drops = int(parts[3])

            eval_score, final_board, elapsed = run_search(
                engine,
                board_str,
                w_drops,
                b_drops,
                target_depth=100,
                time_allowed=19.5,
            )

            # Formatted Output - track drops after this move
            is_white_turn = (w_drops == b_drops)
            new_w_drops, new_b_drops = update_drops_after_move(board_str, final_board, w_drops, b_drops, is_white_turn)
            print(f"bestmove {final_board}")
            print(f"info score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s drops_left ({new_w_drops},{new_b_drops})")
        elif command == "profile" and len(parts) >= 4:
            board_str = parts[1]
            w_drops = int(parts[2])
            b_drops = int(parts[3])
            target_depth = int(parts[4]) if len(parts) >= 5 else 100
            time_allowed = float(parts[5]) if len(parts) >= 6 else 19.5
            limit = int(parts[6]) if len(parts) >= 7 else 30

            run_profiled_search(
                engine,
                board_str,
                w_drops,
                b_drops,
                target_depth=target_depth,
                time_allowed=time_allowed,
                limit=limit,
            )
        else:
            print("Unknown command. Use: go <board> <w_drops> <b_drops>")

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print("Usage: python nmm_engine4.py <white|black> [board_string]")
        print("       python nmm_engine4.py go <board_string> <w_drops> <b_drops> [depth] [time]")
        print("Example: python nmm_engine4.py white WBxxxxxxxxxxxxxxxxxxxxx")
        print("Example (start play from middle): python nmm_engine4.py go WB... 0 0 100 19.5")
        return 1

    # Allow dropping into a running game: `go <board> <w_drops> <b_drops> [depth] [time]`
    if argv[0] == "go":
        # Supported forms:
        # 1) go <board> <w_drops> <b_drops> [depth] [time]
        # 2) go <white|black> <board> <w_drops> <b_drops> [depth] [time]
        if len(argv) < 4:
            print("Usage: python nmm_engine4.py go <board_string> <w_drops> <b_drops> [depth] [time]")
            print("   or: python nmm_engine4.py go <white|black> <board_string> <w_drops> <b_drops> [depth] [time]")
            return 1

        explicit_color = None
        if argv[1] in ("white", "black"):
            # go <color> <board> <w_drops> <b_drops> ...
            if len(argv) < 5:
                print("Usage: python nmm_engine4.py go <white|black> <board_string> <w_drops> <b_drops> [depth] [time]")
                return 1
            explicit_color = argv[1]
            board_str = argv[2]
            try:
                w_drops = int(argv[3])
                b_drops = int(argv[4])
            except ValueError:
                print("w_drops and b_drops must be integers")
                return 1
            opt_idx = 5
        else:
            # go <board> <w_drops> <b_drops> ...
            board_str = argv[1]
            try:
                w_drops = int(argv[2])
                b_drops = int(argv[3])
            except ValueError:
                print("w_drops and b_drops must be integers")
                return 1
            opt_idx = 4

        target_depth = int(argv[opt_idx]) if len(argv) > opt_idx else 100
        time_allowed = float(argv[opt_idx + 1]) if len(argv) > opt_idx + 1 else 19.5

        if explicit_color is not None:
            engine_is_white = explicit_color == "white"
        else:
            # Determine which side to assign the engine: engine should play the side to move.
            _, _, _, _, is_white_turn = resolve_root_state(board_str, w_drops, b_drops)
            engine_is_white = is_white_turn

        engine = NMMGrandmasterEngine4()
        return run_play_session(engine, engine_is_white, board_str, target_depth=target_depth, time_allowed=time_allowed, w_drops=w_drops, b_drops=b_drops)

    # Legacy: explicit side selection
    if argv[0] not in {"white", "black"}:
        print("Usage: python nmm_engine4.py <white|black> [board_string]")
        return 1

    engine_is_white = argv[0] == "white"
    if len(argv) >= 2:
        board_str = argv[1]
    else:
        board_str = input("board> ").strip()
        if not board_str:
            return 1

    engine = NMMGrandmasterEngine4()
    return run_play_session(engine, engine_is_white, board_str, target_depth=100, time_allowed=19.5)


if __name__ == "__main__":
    raise SystemExit(main())