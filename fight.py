import sys
import time
import os
import concurrent.futures
import multiprocessing
from collections import defaultdict

# --- Import BOTH Engines ---
from nmm_engine import NMMGrandmasterEngine as OldNMMEngine
from nmm_engine2 import NMMGrandmasterEngine2 as NewNMMEngine, str_to_bitboards, bitboards_to_str, popcount

def load_positions(filename="positions.txt"):
    if not os.path.exists(filename):
        return []
    return[line.strip() for line in open(filename, 'r') if len(line.strip()) == 23]

def simulate_match(engine_white, engine_black, name_white, name_black, start_board, time_per_move=0.5):
    w_bb, b_bb = str_to_bitboards(start_board)
    history = defaultdict(int)
    for move_num in range(1, 51):
        # White
        if isinstance(engine_white, NewNMMEngine): engine_white.iterative_deepening(w_bb, b_bb, 0, 0, 10, time_per_move)
        else: engine_white.iterative_deepening(w_bb, b_bb, 10, time_per_move)
        if engine_white.best_root_move is None: return name_black
        w_bb, b_bb = engine_white.best_root_move[0], engine_white.best_root_move[1]
        
        history[(w_bb, b_bb)] += 1
        if history[(w_bb, b_bb)] >= 3: return "Draw"
        if popcount(b_bb) <= 2: return name_white

        # Black
        if isinstance(engine_black, NewNMMEngine): engine_black.iterative_deepening(b_bb, w_bb, 0, 0, 10, time_per_move)
        else: engine_black.iterative_deepening(b_bb, w_bb, 10, time_per_move)
        if engine_black.best_root_move is None: return name_white
        b_bb, w_bb = engine_black.best_root_move[0], engine_black.best_root_move[1]
        
        history[(w_bb, b_bb)] += 1
        if history[(w_bb, b_bb)] >= 3: return "Draw"
        if popcount(w_bb) <= 2: return name_black

    return name_black 

def match_worker(args):
    board, white_name, black_name, time_per_move, pos_idx, game_idx = args
    e_w = NewNMMEngine() if white_name == "NEW" else OldNMMEngine()
    e_b = NewNMMEngine() if black_name == "NEW" else OldNMMEngine()
    winner = simulate_match(e_w, e_b, white_name, black_name, board, time_per_move)
    return {'pos_idx': pos_idx, 'game_idx': game_idx, 'winner': winner, 'board': board}

def run_tournament():
    TIME_PER_MOVE = 2.5 
    positions = load_positions("positions.txt")
    if not positions: return

    results = defaultdict(dict)
    tasks =[]
    for i, board in enumerate(positions):
        tasks.append((board, "OLD", "NEW", TIME_PER_MOVE, i, 1)) # Game 1: OLD is White
        tasks.append((board, "NEW", "OLD", TIME_PER_MOVE, i, 2)) # Game 2: NEW is White

    print(f"Running {len(tasks)} matches in parallel...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(61, multiprocessing.cpu_count() - 1)) as executor:
        futures = [executor.submit(match_worker, task) for task in tasks]
        
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            pos_idx = res['pos_idx']
            results[pos_idx][res['game_idx']] = res['winner']
            
            # When both games for a specific position are done:
            if len(results[pos_idx]) == 2:
                g1_winner = results[pos_idx][1] # OLD vs NEW
                g2_winner = results[pos_idx][2] # NEW vs OLD
                
                old_score = 0.0
                new_score = 0.0
                
                # Score Game 1
                if g1_winner == "OLD": old_score += 1.0
                elif g1_winner == "NEW": new_score += 1.0
                else: old_score += 0.5; new_score += 0.5
                
                # Score Game 2
                if g2_winner == "OLD": old_score += 1.0
                elif g2_winner == "NEW": new_score += 1.0
                else: old_score += 0.5; new_score += 0.5
                
                # Only flag if OLD strictly scores more points across both rounds
                if old_score > new_score:
                    board = res['board']
                    print(f"FLAG Pos {pos_idx} [{board}]: OLD {old_score} - {new_score} NEW | "
                          f"G1(Old=W): {g1_winner} won, G2(New=W): {g2_winner} won")
                if new_score > old_score:
                    board = res['board']
                    print(f"FLAG Pos {pos_idx} [{board}]: OLD {old_score} - {new_score} NEW | "
                          f"G1(Old=W): {g1_winner} won, G2(New=W): {g2_winner} won")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_tournament()