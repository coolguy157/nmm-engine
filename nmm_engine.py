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

NEIGHBORS_MASKS =[0] * 23
for i in range(23):
    NEIGHBORS_MASKS[i] = sum(1 << n for n in NEIGHBORS_INDICES[i])


# --- PERFORMANCE CONSTANTS ---
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2
MAX_SEARCH_DEPTH = 100

class TimeOutException(Exception):
    pass

# --- FAST BIT COUNTING ---
def popcount(n):
    return n.bit_count() if hasattr(n, 'bit_count') else bin(n).count('1')


class NMMGrandmasterEngine:
    def __init__(self):
        self.positions_evaluated = 0
        self.nodes_visited = 0
        self.tt = {}
        
        self.time_limit = 0.0
        self.best_root_move = None
        self.current_depth_best_move = None
        
        # Advanced Heuristic Tables
        self.history_table = [[0] * 23 for _ in range(23)]
        self.killer_moves = [[(-1, -1), (-1, -1)] for _ in range(MAX_SEARCH_DEPTH)]

    def is_in_mill(self, bb, pos):
        for m_mask in MILL_MASKS_BY_POS[pos]:
            if (bb & m_mask) == m_mask: return True
        return False

    def generate_moves(self, my_bb, opp_bb):
        """Generates legal moves. Returns tuples: (new_my, new_opp, is_capture, src, dst)"""
        moves =[]
        is_hopping = (popcount(my_bb) == 3)
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

        for src in range(23):
            if not (my_bb & (1 << src)): continue

            valid_dst = empty_bb if is_hopping else (empty_bb & NEIGHBORS_MASKS[src])

            for dst in range(23):
                if not (valid_dst & (1 << dst)): continue

                new_my = (my_bb & ~(1 << src)) | (1 << dst)
                formed_mill = False
                
                for m_mask in MILL_MASKS_BY_POS[dst]:
                    if (new_my & m_mask) == m_mask:
                        formed_mill = True
                        break

                if formed_mill:
                    removable_mask = 0
                    for opp_pos in range(23):
                        if opp_bb & (1 << opp_pos):
                            if not self.is_in_mill(opp_bb, opp_pos):
                                removable_mask |= (1 << opp_pos)
                    
                    if removable_mask == 0: removable_mask = opp_bb
                    
                    for opp_pos in range(23):
                        if removable_mask & (1 << opp_pos):
                            new_opp = opp_bb & ~(1 << opp_pos)
                            moves.append((new_my, new_opp, True, src, dst))
                else:
                    moves.append((new_my, opp_bb, False, src, dst))
        return moves

    def fast_count_moves(self, my_bb, opp_bb):
        count = 0
        is_hopping = (popcount(my_bb) == 3)
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

        removable_count = sum(1 for opp_pos in range(23) if (opp_bb & (1 << opp_pos)) and not self.is_in_mill(opp_bb, opp_pos))
        if removable_count == 0: removable_count = popcount(opp_bb)
        if removable_count == 0: removable_count = 1 

        for src in range(23):
            if not (my_bb & (1 << src)): continue
            valid_dst = empty_bb if is_hopping else (empty_bb & NEIGHBORS_MASKS[src])

            for dst in range(23):
                if not (valid_dst & (1 << dst)): continue
                new_my = (my_bb & ~(1 << src)) | (1 << dst)
                
                formed_mill = False
                for m_mask in MILL_MASKS_BY_POS[dst]:
                    if (new_my & m_mask) == m_mask:
                        formed_mill = True
                        break

                count += removable_count if formed_mill else 1
        return count

    def get_mill_stats(self, my_bb, opp_bb):
        active = potential = 0
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
        for m_mask in ALL_MILL_MASKS:
            if (my_bb & m_mask) == m_mask: active += 1
            elif popcount(my_bb & m_mask) == 2 and popcount(empty_bb & m_mask) == 1: potential += 1
        return active, potential

    def is_terminal(self, my_bb, opp_bb):
    # 1. Piece count is O(1) - very fast
        if popcount(my_bb) <= 2: return True
        if popcount(opp_bb) <= 2: return True
        
        # 2. Mobility check - Only do this if we haven't lost on pieces
        # Use a simplified version or just check if ANY move exists
        return not self.has_any_move(my_bb, opp_bb)
    
    def has_any_move(self, my_bb, opp_bb):
        # Returns True as soon as ONE legal move is found
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
        if popcount(my_bb) == 3: return empty_bb > 0 # Hopping: if any spot is free, we have a move
        
        # Sliding: check if any piece has an empty neighbor
        for i in range(23):
            if (my_bb & (1 << i)) and (NEIGHBORS_MASKS[i] & empty_bb):
                return True
        return False

    def get_mobility_score(self, my_bb, opp_bb):
        # How many empty squares are next to my pieces?
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
        if popcount(my_bb) == 3: return popcount(empty_bb) # Hopping phase
        
        # Sum of empty neighbors for all pieces
        count = 0
        for i in range(23):
            if my_bb & (1 << i):
                count += popcount(NEIGHBORS_MASKS[i] & empty_bb)
        return count

    # Update your static_estimation to use this instead
    def static_estimation(self, my_bb, opp_bb):
        self.positions_evaluated += 1
        num_my, num_opp = popcount(my_bb), popcount(opp_bb)
        
        # Use the new lightweight mobility
        my_mob = self.get_mobility_score(my_bb, opp_bb)
        opp_mob = self.get_mobility_score(opp_bb, my_bb)
            
        my_mills, my_pots = self.get_mill_stats(my_bb, opp_bb)
        opp_mills, opp_pots = self.get_mill_stats(opp_bb, my_bb)
        
        return (787 * (num_my - num_opp) + 
                144 * (my_mills - opp_mills) + 
                99 * (my_pots - opp_pots) + 
                19 * (my_mob - opp_mob))

    def quiescence(self, my_bb, opp_bb, alpha, beta, ply, q_depth=0):
        # 1. Stand-pat first (Fast)
        stand_pat = self.static_estimation(my_bb, opp_bb)
        if stand_pat >= beta: return beta
        if alpha < stand_pat: alpha = stand_pat
            
        # 2. Limit depth and check terminal (Slow)
        if q_depth >= 4: return stand_pat
        
        # Optimization: Only check piece count in QS for terminal states
        if popcount(my_bb) <= 2: return -100000 + ply
        if popcount(opp_bb) <= 2: return 100000 - ply

        children = self.generate_moves(my_bb, opp_bb)
        captures = [m for m in children if m[2]] 
        
        for move in captures:
            new_my, new_opp = move[0], move[1]
            score = -self.quiescence(new_opp, new_my, -beta, -alpha, ply + 1, q_depth + 1)
            if score >= beta: return beta
            if alpha < score: alpha = score
                
        return alpha

    def score_move(self, move, depth):
        """Scores a move for Move Ordering before evaluation."""
        _, _, is_cap, src, dst = move
        if is_cap:
            return 1000000 # Evaluate captures first
        if self.killer_moves[depth][0] == (src, dst):
            return 900000  # Primary killer move
        if self.killer_moves[depth][1] == (src, dst):
            return 800000  # Secondary killer move
        return self.history_table[src][dst] # Historical cutoff success

    def negamax(self, my_bb, opp_bb, depth, alpha, beta, ply=0, is_root=False):
        self.nodes_visited += 1
        
        if self.time_limit > 0 and (self.nodes_visited & 2047) == 0:
            if time.time() > self.time_limit:
                raise TimeOutException()

        state_key = (my_bb << 23) | opp_bb
        
        # --- 1. TT RETRIEVAL ---
        if not is_root and state_key in self.tt:
            entry = self.tt[state_key]
            if entry['depth'] >= depth:
                val = entry['value']
                # Adjust Mate Score from TT (Relative to current path)
                if val > 90000: val -= ply
                elif val < -90000: val += ply
                
                if entry['flag'] == EXACT: return val
                elif entry['flag'] == LOWERBOUND and val >= beta: return val
                elif entry['flag'] == UPPERBOUND and val <= alpha: return val

        # Handle Terminal State/Win/Loss
        if self.is_terminal(my_bb, opp_bb):
            # Reward faster wins: 100,000 - ply (e.g., Mate in 1 = 99,999, Mate in 2 = 99,998)
            return -100000 + ply

        if depth == 0:
            return self.quiescence(my_bb, opp_bb, alpha, beta, ply)
            
        orig_alpha = alpha
        best_value = -float('inf')
        
        children = self.generate_moves(my_bb, opp_bb)
        children.sort(key=lambda m: self.score_move(m, depth), reverse=True)
        
        for i, move in enumerate(children):
            new_my, new_opp, is_cap, src, dst = move
            
            # --- 2. RECURSIVE CALL (Increment ply) ---
            if i == 0:
                v = -self.negamax(new_opp, new_my, depth - 1, -beta, -alpha, ply + 1)
            else:
                v = -self.negamax(new_opp, new_my, depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < v < beta:
                    v = -self.negamax(new_opp, new_my, depth - 1, -beta, -v, ply + 1)
            
            if v > best_value:
                best_value = v
                if is_root: self.current_depth_best_move = move
                    
            alpha = max(alpha, best_value)
            if alpha >= beta:
                if not is_cap:
                    if self.killer_moves[depth][0] != (src, dst):
                        self.killer_moves[depth][1] = self.killer_moves[depth][0]
                        self.killer_moves[depth][0] = (src, dst)
                    self.history_table[src][dst] += depth ** 2
                break
                
        # --- 3. TT STORAGE (Adjust Mate Score to be path-independent) ---
        flag = EXACT
        if best_value <= orig_alpha: flag = UPPERBOUND
        elif best_value >= beta: flag = LOWERBOUND
        
        tt_val = best_value
        if tt_val > 90000: tt_val += ply
        elif tt_val < -90000: tt_val -= ply
        
        self.tt[state_key] = {'value': tt_val, 'depth': depth, 'flag': flag}
            
        return best_value

    def iterative_deepening(self, root_w, root_b, target_depth, time_allowed=2.5):
        self.time_limit = time.time() + time_allowed
        self.best_root_move = None
        best_estimate = 0
        search_depth = target_depth if target_depth > 0 else MAX_SEARCH_DEPTH

        for current_depth in range(1, search_depth + 1):
            try:
                self.current_depth_best_move = None
                # We start searching. If we find a win, estimate will be > 90000
                # Inside iterative_deepening loop:
                estimate = self.negamax(root_w, root_b, current_depth, -1000000, 1000000, ply=0, is_root=True)
                
                self.best_root_move = self.current_depth_best_move
                best_estimate = estimate
                
                # STOP if we found a forced win. 
                # No need to search depth 9 if depth 8 found a guaranteed mate.
                if abs(best_estimate) > 90000:
                    # print(f"Forced Win/Loss found at depth {current_depth}. Stopping search.")
                    break
                    
            except TimeOutException:
                break

        return best_estimate


# --- I/O UTILITIES ---
def str_to_bitboards(board_str):
    w_bb = b_bb = 0
    for i, char in enumerate(board_str):
        if char == 'W': w_bb |= (1 << i)
        elif char == 'B': b_bb |= (1 << i)
    return w_bb, b_bb

def bitboards_to_str(w_bb, b_bb):
    return "".join(['W' if w_bb & (1 << i) else 'B' if b_bb & (1 << i) else 'x' for i in range(23)])

def main():
    if len(sys.argv) != 4:
        sys.stderr.write("Usage: python ABGame.py <input_file> <output_file> <depth>\n")
        sys.exit(1)
        
    input_file, output_file = sys.argv[1], sys.argv[2]
    try: depth_arg = int(sys.argv[3])
    except ValueError: sys.exit(1)
        
    try:
        with open(input_file, 'r') as f: board_pos = f.read().strip()
    except IOError: sys.exit(1)
        
    engine = NMMGrandmasterEngine()
    root_w, root_b = str_to_bitboards(board_pos)
    
    if engine.is_terminal(root_w, root_b) or depth_arg == 0:
        eval_estimate = engine.static_estimation(root_w, root_b, 0)
        final_board = board_pos
    else:
        eval_estimate = engine.iterative_deepening(root_w, root_b, target_depth=depth_arg, time_allowed=2.5)
        # engine.best_root_move contains: (new_w, new_b, is_cap, src, dst)
        final_board = bitboards_to_str(engine.best_root_move[0], engine.best_root_move[1])

    print(f"Board Position: {final_board}")
    print(f"Positions evaluated by static estimation: {engine.positions_evaluated}")
    print(f"MINIMAX estimate: {eval_estimate}")
    
    with open(output_file, 'w') as f: f.write(final_board)

if __name__ == "__main__":
    main()