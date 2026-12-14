import sys
import time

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

class NMMGrandmasterEngine2:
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
                        my_pots_score += 180 # Heavier weight for overlapping potentials
                    else:
                        my_pot_spots |= emp
                        my_pots_score += 90

            # Opponent side
            opp_overlap = opp_bb & m_mask
            if opp_overlap == m_mask:
                opp_active += 1
            elif (opp_overlap & (opp_overlap - 1)) != 0:
                emp = empty_bb & m_mask
                if emp:
                    if opp_pot_spots & emp:
                        opp_pots_score += 180
                    else:
                        opp_pot_spots |= emp
                        opp_pots_score += 90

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
                150 * (my_active - opp_active) + 
                (my_pots_score - opp_pots_score) + # Magnitude fix integrated
                2 * (my_cent - opp_cent) + 
                10 * (my_mob - opp_mob))

    def score_move(self, move, tt_best_move, depth):
        # move = (new_my, new_opp, is_cap, src, dst)
        if tt_best_move and move[3] == tt_best_move[3] and move[4] == tt_best_move[4]:
            return 2000000 # Evaluate TT Best Move absolutely first
        if move[2]: # Captures second
            return 1000000 + CENTRALITY_SCORE[move[4]]
        if self.killer_moves[depth][0] == (move[3], move[4]):
            return 900000
        # [FIX] Add secondary killer move recognition
        if self.killer_moves[depth][1] == (move[3], move[4]):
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
        
        children.sort(key=lambda m: self.score_move(m, tt_best_move, depth), reverse=True)
        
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

    def iterative_deepening(self, root_my, root_opp, my_drops, opp_drops, target_depth, time_allowed=2.5):
        self.time_limit = time.time() + time_allowed
        self.best_root_move = None
        best_estimate = 0
        search_depth = target_depth if target_depth > 0 else MAX_SEARCH_DEPTH

        for current_depth in range(1, search_depth + 1):
            try:
                self.current_depth_best_move = None
                estimate = self.negamax(root_my, root_opp, my_drops, opp_drops, current_depth, -1000000, 1000000, ply=0, is_root=True)
                
                self.best_root_move = self.current_depth_best_move
                best_estimate = estimate
                
                if abs(best_estimate) > 90000:
                    break # Forced win/loss found
            except TimeOutException:
                break

        return best_estimate

# --- UTILITIES & API HARNESS ---
def str_to_bitboards(board_str):
    w_bb = b_bb = 0
    for i, char in enumerate(board_str):
        if char == 'W': w_bb |= (1 << i)
        elif char == 'B': b_bb |= (1 << i)
    return w_bb, b_bb

def bitboards_to_str(w_bb, b_bb):
    return "".join(['W' if w_bb & (1 << i) else 'B' if b_bb & (1 << i) else 'x' for i in range(23)])

def uci_loop():
    engine = NMMGrandmasterEngine2()
    print("Engine Ready. Protocol: 'go <board_string> <w_drops_left> <b_drops_left>'")
    print("Example (Turn 1): go xxxxxxxxxxxxxxxxxxxxxxx 9 9")
    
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
            
            root_w, root_b = str_to_bitboards(board_str)
            
            # Determine active player mathematically
            # If W has same drops left as B, it's White's turn. Otherwise Black's.
            is_white_turn = (w_drops == b_drops)
            
            if is_white_turn:
                root_my, root_opp = root_w, root_b
                my_drops, opp_drops = w_drops, b_drops
            else:
                root_my, root_opp = root_b, root_w
                my_drops, opp_drops = b_drops, w_drops

            start_time = time.time()
            engine.nodes_visited = 0
            
            # Allocate 2.5s to ensure execution strictly within 20s
            eval_score = engine.iterative_deepening(
                root_my, root_opp, my_drops, opp_drops, 
                target_depth=100, 
                time_allowed=2.5
            )

            if is_white_turn:
                final_w, final_b = engine.best_root_move[0], engine.best_root_move[1]
            else:
                final_b, final_w = engine.best_root_move[0], engine.best_root_move[1]
                
            final_board = bitboards_to_str(final_w, final_b)
            elapsed = time.time() - start_time
            
            # Formatted Output
            print(f"bestmove {final_board}")
            print(f"info score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s")
        else:
            print("Unknown command. Use: go <board> <w_drops> <b_drops>")

if __name__ == "__main__":
    # If run in standard prompt, start continuous background listener
    uci_loop()