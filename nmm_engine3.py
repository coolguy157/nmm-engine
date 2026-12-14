import sys
import time
import os
import pickle
import concurrent.futures
import multiprocessing
import cProfile
import pstats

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

class TimeOutException(Exception):
    pass

def popcount(n):
    return n.bit_count() if hasattr(n, 'bit_count') else bin(n).count('1')

class NMMGrandmasterEngine3:
    def __init__(self):
        self.positions_evaluated = 0
        self.nodes_visited = 0

        # Fixed-array Transposition Table avoids Python Dictionary GC overhead
        self.tt = {}
        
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

    def _load_opening_book(self):
        """Load opening book from pickle file if available."""
        book_path = "opening_book.pickle"
        if os.path.exists(book_path):
            try:
                with open(book_path, "rb") as f:
                    data = pickle.load(f)
                    # data structure: {"frontier": deque(...), "ply": int}
                    # frontier contains tuples: (w_bb, b_bb, w_drops, b_drops, turn)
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
            frontier = self.opening_book.get("frontier", [])
            # frontier contains: (w_bb, b_bb, w_drops, b_drops, turn)
            return (w_bb, b_bb, w_drops, b_drops, turn) in frontier
        except Exception:
            return False

    def is_in_mill(self, bb, pos):
        for m_mask in MILL_MASKS_BY_POS[pos]:
            if (bb & m_mask) == m_mask: return True
        return False

    # --- FAST DROP MOVE GENERATION ---
    def generate_drop_moves(self, my_bb, opp_bb):
        moves =[]
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
        empty_spots = empty_bb
        
        while empty_spots:
            dst = (empty_spots & -empty_spots).bit_length() - 1
            empty_spots &= empty_spots - 1
            
            new_my = my_bb | (1 << dst)
            formed_mill = False
            
            for m_mask in MILL_MASKS_BY_POS[dst]:
                if (new_my & m_mask) == m_mask:
                    formed_mill = True
                    break
                    
            if formed_mill:
                removable_mask = 0
                for opp_pos in range(23):
                    if (opp_bb & (1 << opp_pos)) and not self.is_in_mill(opp_bb, opp_pos):
                        removable_mask |= (1 << opp_pos)
                if removable_mask == 0: 
                    removable_mask = opp_bb
                
                rem = removable_mask
                while rem:
                    opp_pos = (rem & -rem).bit_length() - 1
                    rem &= rem - 1
                    moves.append((new_my, opp_bb & ~(1 << opp_pos), True, -1, dst))
            else:
                moves.append((new_my, opp_bb, False, -1, dst))
                
        return moves

    # --- FAST MIDGAME MOVE GENERATION ---
    def generate_midgame_moves(self, my_bb, opp_bb):
        moves =[]
        is_hopping = (popcount(my_bb) == 3)
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

        my_pieces = my_bb
        while my_pieces:
            src = (my_pieces & -my_pieces).bit_length() - 1
            my_pieces &= my_pieces - 1
            
            valid_dst = empty_bb if is_hopping else (empty_bb & NEIGHBORS_MASKS[src])
            while valid_dst:
                dst = (valid_dst & -valid_dst).bit_length() - 1
                valid_dst &= valid_dst - 1
                
                new_my = (my_bb & ~(1 << src)) | (1 << dst)
                formed_mill = any((new_my & m) == m for m in MILL_MASKS_BY_POS[dst])
                
                if formed_mill:
                    removable_mask = opp_bb
                    safe_opp = 0
                    for op in range(23):
                        if (opp_bb & (1 << op)) and self.is_in_mill(opp_bb, op):
                            safe_opp |= (1 << op)
                    if removable_mask & ~safe_opp:
                        removable_mask &= ~safe_opp
                        
                    rem = removable_mask
                    while rem:
                        opp_pos = (rem & -rem).bit_length() - 1
                        rem &= rem - 1
                        moves.append((new_my, opp_bb & ~(1 << opp_pos), True, src, dst))
                else:
                    moves.append((new_my, opp_bb, False, src, dst))
        return moves

    # --- ADVANCED HEURISTICS ---
    def static_estimation(self, my_bb, opp_bb, my_drops, opp_drops):
        self.positions_evaluated += 1
        
        # 1. Piece Material (The biggest driver)
        num_my = my_bb.bit_count() + my_drops
        num_opp = opp_bb.bit_count() + opp_drops
        material_score = 787 * (num_my - num_opp)

        # Hardcoded tuned weights (from best_weights.json):
        # mills=144, potential=99, mobility=19
        MILLS_WEIGHT = 144
        POTENTIAL_WEIGHT = 99
        MOBILITY_WEIGHT = 19
        
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
        
        my_active = opp_active = 0
        my_pots_score = opp_pots_score = 0
        my_pot_spots = 0 # Use bitboards for faster deduplication/counting
        opp_pot_spots = 0

        # SINGLE PASS: Process all mills
        for m_mask in ALL_MILL_MASKS:
            # My side
            my_overlap = my_bb & m_mask
            if my_overlap == m_mask: 
                my_active += 1
            elif (my_overlap & (my_overlap - 1)) != 0: # Has at least 2 bits
                emp = empty_bb & m_mask
                if emp:
                    # If this spot was already a potential, it's a Fork (OLD engine behavior)
                    if my_pot_spots & emp:
                        my_pots_score += POTENTIAL_WEIGHT * 2
                    else:
                        my_pot_spots |= emp
                        my_pots_score += POTENTIAL_WEIGHT

            # Opponent side
            opp_overlap = opp_bb & m_mask
            if opp_overlap == m_mask:
                opp_active += 1
            elif (opp_overlap & (opp_overlap - 1)) != 0:
                emp = empty_bb & m_mask
                if emp:
                    if opp_pot_spots & emp:
                        opp_pots_score += POTENTIAL_WEIGHT * 2
                    else:
                        opp_pot_spots |= emp
                        opp_pots_score += POTENTIAL_WEIGHT

        # 2. Mobility & Centrality combined in one bit-traversal
        my_mob = 0
        my_cent = 0
        temp_my = my_bb
        while temp_my:
            i = (temp_my & -temp_my).bit_length() - 1
            my_mob += (NEIGHBORS_MASKS[i] & empty_bb).bit_count()
            my_cent += CENTRALITY_WEIGHTS[i]
            temp_my &= temp_my - 1

        opp_mob = 0
        opp_cent = 0
        temp_opp = opp_bb
        while temp_opp:
            i = (temp_opp & -temp_opp).bit_length() - 1
            opp_mob += (NEIGHBORS_MASKS[i] & empty_bb).bit_count()
            opp_cent += CENTRALITY_WEIGHTS[i]
            temp_opp &= temp_opp - 1

        return (material_score + 
            MILLS_WEIGHT * (my_active - opp_active) + 
            (my_pots_score - opp_pots_score) + # Magnitude fix integrated
            2 * (my_cent - opp_cent) + 
            MOBILITY_WEIGHT * (my_mob - opp_mob))

    def score_move(self, move, tt_best_move, depth, opening_book_bonus=False):
        # move = (new_my, new_opp, is_cap, src, dst)
        killer_depth = min(max(depth, 0), len(self.killer_moves) - 1)
        if tt_best_move and move[3] == tt_best_move[3] and move[4] == tt_best_move[4]:
            return 2000000 # Evaluate TT Best Move absolutely first
        if move[2]: # Captures second
            return 1000000 + CENTRALITY_SCORE[move[4]]
        if opening_book_bonus:
            return 1500000 + CENTRALITY_SCORE[move[4]]  # Opening book moves ranked high
        if self.killer_moves[killer_depth][0] == (move[3], move[4]):
            return 900000
        # [FIX] Add secondary killer move recognition
        if self.killer_moves[killer_depth][1] == (move[3], move[4]):
            return 800000
            
        # [FIX] Use history table for quiet moves during the midgame (src >= 0)
        if move[3] >= 0:
            return self.history_table[move[3]][move[4]] + CENTRALITY_SCORE[move[4]]
            
        return CENTRALITY_SCORE[move[4]]

    # --- QUIESCENCE SEARCH (Handles Horizon Effect on Captures) ---
    def quiescence(self, my_bb, opp_bb, my_drops, opp_drops, alpha, beta, ply, q_depth=0):
        stand_pat = self.static_estimation(my_bb, opp_bb, my_drops, opp_drops)
        if stand_pat >= beta: return beta
        if alpha < stand_pat: alpha = stand_pat
            
        if q_depth >= 4: return stand_pat
        
        if my_drops == 0 and opp_drops == 0:
            if popcount(my_bb) <= 2: return -100000 + ply
            if popcount(opp_bb) <= 2: return 100000 - ply

        is_drop_phase = my_drops > 0
        moves = self.generate_drop_moves(my_bb, opp_bb) if is_drop_phase else self.generate_midgame_moves(my_bb, opp_bb)
        captures = [m for m in moves if m[2]]
        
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
        
        if self.time_limit > 0 and (self.nodes_visited & 2047) == 0:
            if time.time() > self.time_limit: raise TimeOutException()

        # Phase-Aware unique state key
        state_key = (my_bb << 40) | (opp_bb << 17) | (my_drops << 8) | opp_drops
        
        # [FIX] XOR-fold the key to distribute all 64 bits across the 22-bit index
        # tt_index = (state_key ^ (state_key >> 22) ^ (state_key >> 44)) & (TT_SIZE - 1)
        tt_entry = self.tt.get(state_key)
        
        tt_best_move = None
        if tt_entry and tt_entry[0] == state_key:
            tt_best_move = tt_entry[4]
            if not is_root and tt_entry[2] >= depth:
                val = tt_entry[1]
                if val > 90000: val -= ply
                elif val < -90000: val += ply
                
                if tt_entry[3] == EXACT: return val
                elif tt_entry[3] == LOWERBOUND and val >= beta: return val
                elif tt_entry[3] == UPPERBOUND and val <= alpha: return val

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
        children = self.generate_drop_moves(my_bb, opp_bb) if is_drop_phase else self.generate_midgame_moves(my_bb, opp_bb)
        
        if not children and not is_drop_phase: return -100000 + ply
        
        # --- OPENING BOOK SUPPORT: Score moves, prioritizing opening book moves ---
        def score_with_opening_book(move):
            new_my, new_opp, is_cap, src, dst = move
            # After my move: new_my is my pieces, new_opp is opponent pieces
            # Next turn is opponent's, so from their perspective: their_board=new_opp, my_board=new_my
            # But we need absolute boards (w_bb, b_bb) - we need to know whose turn it was
            # For now, check opening book with both perspectives and see if either is in book
            
            n_my_drops = opp_drops
            n_opp_drops = my_drops - 1 if is_drop_phase else 0
            
            # Try to find this position in opening book (check both color orderings)
            in_book = (self.lookup_opening_book(new_my, new_opp, n_my_drops, n_opp_drops, 1) or
                      self.lookup_opening_book(new_opp, new_my, n_opp_drops, n_my_drops, 0))
            return self.score_move(move, tt_best_move, depth, opening_book_bonus=in_book)
        
        children.sort(key=score_with_opening_book, reverse=True)
        
        for i, move in enumerate(children):
            new_my, new_opp, is_cap, src, dst = move
            is_tt_move = (tt_best_move and move[3] == tt_best_move[3] and move[4] == tt_best_move[4])
            
            n_my_drops = opp_drops
            n_opp_drops = my_drops - 1 if is_drop_phase else 0
            
            v = None
            
            # Late Move Reductions (LMR) logic
            if i >= 4 and depth >= 3 and not is_cap and not is_tt_move:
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
                        v = -self.negamax(new_opp, new_my, n_my_drops, n_opp_drops, depth - 1, -beta, -v, ply + 1)
            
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
        
        self.tt[state_key] = (state_key, tt_val, depth, flag, best_move_obj)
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
        search_depth = target_depth if target_depth > 0 else MAX_SEARCH_DEPTH

        for current_depth in range(1, search_depth + 1):
            try:
                if self.time_limit and time.time() > self.time_limit:
                    break

                self.current_depth_best_move = None

                is_drop_phase = my_drops > 0
                children = self.generate_drop_moves(root_my, root_opp) if is_drop_phase else self.generate_midgame_moves(root_my, root_opp)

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

                time_left = max(0.01, self.time_limit - time.time() - 0.05) if self.time_limit else None
                for move in children:
                    if self.time_limit and time.time() > self.time_limit:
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
                        continue

                    if score > best_value:
                        best_value = score
                        best_move = move
                        self.current_depth_best_move = move
                    if abs(best_value) > 90000:
                        break

                if self.time_limit and time.time() > self.time_limit:
                    break

                if best_value == -float('inf') and best_move is not None:
                    best_value = self.static_estimation(root_my, root_opp, my_drops, opp_drops)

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


# Try to use Cython-accelerated move generators when available.
try:
    from nmm_engine3_c import generate_drop_moves_c, generate_midgame_moves_c, static_estimation_c  # type: ignore

    def _use_cython_move_gens():
        # Monkey-patch the Python class methods to call the C functions.
        NMMGrandmasterEngine3.generate_drop_moves = lambda self, my_bb, opp_bb: generate_drop_moves_c(my_bb, opp_bb)
        NMMGrandmasterEngine3.generate_midgame_moves = lambda self, my_bb, opp_bb: generate_midgame_moves_c(my_bb, opp_bb)

        def _static_estimation_wrapped(self, my_bb, opp_bb, my_drops, opp_drops):
            # Preserve engine statistics side effects while using Cython for scoring.
            self.positions_evaluated += 1
            return static_estimation_c(my_bb, opp_bb, my_drops, opp_drops)

        NMMGrandmasterEngine3.static_estimation = _static_estimation_wrapped

    _use_cython_move_gens()
    print("[+] Using Cython-accelerated move generation + static eval (nmm_engine3_c)")
except Exception:
    # If import/build not available, continue using the pure Python implementations.
    pass

def _process_root_worker(args):
    """Top-level worker for ProcessPoolExecutor. Creates a fresh engine and searches the given child.
    Args is a tuple: (new_my,new_opp,n_my_drops,n_opp_drops,depth,time_allowed)
    """
    new_my, new_opp, n_my_drops, n_opp_drops, depth, time_allowed = args
    eng = NMMGrandmasterEngine3()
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


def resolve_play_root(board_str, engine_is_white):
    root_w, root_b = str_to_bitboards(board_str)
    if engine_is_white:
        return root_w, root_b
    return root_b, root_w


def run_play_search(engine, board_str, engine_is_white, target_depth=100, time_allowed=19.5):
    root_my, root_opp = resolve_play_root(board_str, engine_is_white)
    my_drops, opp_drops = infer_drops_from_board(board_str)
    if not engine_is_white:
        my_drops, opp_drops = opp_drops, my_drops

    if root_my == 0 and root_opp == 0 and engine_is_white:
        children = engine.generate_drop_moves(root_my, root_opp)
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


def run_play_session(engine, engine_is_white, board_str, target_depth=100, time_allowed=19.5):
    side_name = "white" if engine_is_white else "black"
    print(f"Play session started as {side_name}.")
    print("Enter the current board string after each opponent move, or 'quit' to exit.")
    if board_str == "x" * 23:
        print("Starting from an empty board.")
    else:
        print(f"Starting from: {board_str}")

    while True:
        try:
            eval_score, final_board, elapsed = run_play_search(
                engine,
                board_str,
                engine_is_white,
                target_depth=target_depth,
                time_allowed=time_allowed,
            )
        except ValueError as exc:
            print(f"info {exc}")
            return 0

        print(f"bestmove {final_board}")
        print(f"info score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s")

        try:
            line = input().strip()
        except EOFError:
            break

        if not line:
            continue

        if line == "quit":
            break

        board_str = line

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

    print("\n=== cProfile: functions in nmm_engine3.py ===")
    stats.sort_stats("cumulative").print_stats("nmm_engine3.py")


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

    print(f"bestmove {final_board}")
    print(f"info score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s")
    print_profile_report(profiler, limit=limit)
    return eval_score, final_board, elapsed

def uci_loop():
    engine = NMMGrandmasterEngine3()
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

            # Formatted Output
            print(f"bestmove {final_board}")
            print(f"info score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s")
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

    if not argv or argv[0] not in {"white", "black"}:
        print("Usage: python nmm_engine3.py <white|black> [board_string]")
        print("Example: python nmm_engine3.py white WBxxxxxxxxxxxxxxxxxxxxx")
        return 1

    engine_is_white = argv[0] == "white"
    if len(argv) >= 2:
        board_str = argv[1]
    else:
        board_str = input("board> ").strip()
        if not board_str:
            return 1

    engine = NMMGrandmasterEngine3()
    return run_play_session(engine, engine_is_white, board_str, target_depth=100, time_allowed=19.5)


if __name__ == "__main__":
    raise SystemExit(main())