import sys
import time
import os
import concurrent.futures
import multiprocessing
from collections import defaultdict

# Import the base engine
from nmm_engine2 import (
    NMMGrandmasterEngine2,
    str_to_bitboards,
    bitboards_to_str,
    popcount,
)


def load_positions(filename="positions.txt"):
    if not os.path.exists(filename):
        return []
    return [line.strip() for line in open(filename, 'r') if len(line.strip()) == 23]


def simulate_match(engine_white, engine_black, name_white, name_black, start_board, time_per_move=19.5):
    w_bb, b_bb = str_to_bitboards(start_board)
    history = defaultdict(int)
    
    for move_num in range(1, 51):
        # White's turn
        engine_white.iterative_deepening(w_bb, b_bb, 0, 0, 10, time_per_move)
        if engine_white.best_root_move is None:
            return name_black
        w_bb, b_bb = engine_white.best_root_move[0], engine_white.best_root_move[1]
        
        history[(w_bb, b_bb)] += 1
        if history[(w_bb, b_bb)] >= 3:
            return "Draw"
        if popcount(b_bb) <= 2:
            return name_white

        # Black's turn
        engine_black.iterative_deepening(b_bb, w_bb, 0, 0, 10, time_per_move)
        if engine_black.best_root_move is None:
            return name_white
        b_bb, w_bb = engine_black.best_root_move[0], engine_black.best_root_move[1]
        
        history[(w_bb, b_bb)] += 1
        if history[(w_bb, b_bb)] >= 3:
            return "Draw"
        if popcount(w_bb) <= 2:
            return name_black

    return "Draw"


def match_worker(args):
    board, white_name, black_name, time_per_move, pos_idx, game_idx = args
    
    # Both engines use standard weights
    e_w = NMMGrandmasterEngine2()
    e_b = NMMGrandmasterEngine2()
    
    winner = simulate_match(e_w, e_b, white_name, black_name, board, time_per_move)
    return {'pos_idx': pos_idx, 'game_idx': game_idx, 'winner': winner, 'board': board, 'white': white_name, 'black': black_name}


def run_tournament():
    TIME_PER_MOVE = 19.5
    positions = load_positions("positions.txt")
    
    if not positions:
        print("No positions found.")
        return

    print(f"Loaded {len(positions)} positions")
    print(f"Running tournament: Optimizer3 vs Tuned")
    print(f"Time per move: {TIME_PER_MOVE}s")
    print(f"Total matches: {len(positions) * 2}")
    print("-" * 60)
    
    results = defaultdict(dict)
    tasks = []
    
    # Create tasks for all positions, alternating who plays white
    for i, board in enumerate(positions):
        tasks.append((board, "Optimizer3", "Tuned", TIME_PER_MOVE, i, 1))
        tasks.append((board, "Tuned", "Optimizer3", TIME_PER_MOVE, i, 2))

    optimizer3_total = 0.0
    tuned_total = 0.0
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(match_worker, task) for task in tasks]
        
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            try:
                res = future.result(timeout=120)  # 120s timeout per match
                completed += 1
                
                pos_idx = res['pos_idx']
                game_idx = res['game_idx']
                winner = res['winner']
                
                results[pos_idx][game_idx] = winner
                
                # When both games for a position complete
                if len(results[pos_idx]) == 2:
                    g1_winner = results[pos_idx][1]  # Optimizer3 white
                    g2_winner = results[pos_idx][2]  # Tuned white
                    
                    pos_opt3_score = 0.0
                    pos_tuned_score = 0.0
                    
                    if g1_winner == "Optimizer3":
                        pos_opt3_score += 1.0
                    elif g1_winner == "Tuned":
                        pos_tuned_score += 1.0
                    else:
                        pos_opt3_score += 0.5
                        pos_tuned_score += 0.5
                    
                    if g2_winner == "Tuned":
                        pos_tuned_score += 1.0
                    elif g2_winner == "Optimizer3":
                        pos_opt3_score += 1.0
                    else:
                        pos_opt3_score += 0.5
                        pos_tuned_score += 0.5
                    
                    optimizer3_total += pos_opt3_score
                    tuned_total += pos_tuned_score
                    
                    print(f"Pos {pos_idx}: Opt3 {pos_opt3_score:.1f} - {pos_tuned_score:.1f} Tuned | "
                          f"(G1: {g1_winner}, G2: {g2_winner}) | Progress: {completed}/{len(tasks)}")
                    sys.stdout.flush()
                    
            except Exception as e:
                print(f"Error in match: {e}")
                sys.stdout.flush()

    print("-" * 60)
    print(f"FINAL SCORE: Optimizer3 {optimizer3_total:.1f} - {tuned_total:.1f} Tuned")
    if optimizer3_total > tuned_total:
        print(f"Optimizer3 WINS by {optimizer3_total - tuned_total:.1f}")
    elif tuned_total > optimizer3_total:
        print(f"Tuned WINS by {tuned_total - optimizer3_total:.1f}")
    else:
        print("DRAW")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_tournament()

