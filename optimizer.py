import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import random
import json
import time
import sys

# Import the logic from your engine file
from nmm_engine import NMMGrandmasterEngine, str_to_bitboards, bitboards_to_str, popcount

# --- CONFIGURATION ---
POPULATION_SIZE = 6   
SEARCH_DEPTH = 6      # Ensure your PC can handle depth 6 over lots of games!
    
BASE_WEIGHTS = {
    'material': 1000,
    'mills': 300,
    'potential': 100,
    'mobility': 10
}

# --- LOAD POSITIONS ---
# (Recommended: change this to 'clean_positions.txt' if you used the filter)
def load_training_positions(filename="positions.txt"):
    """Loads a set of starting positions from a file."""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            positions =[line.strip() for line in f if len(line.strip()) == 23]
        
        if not positions:
            print(f"{filename} is empty. Using default start.")
            return["WWWWWWWWBBBBBBBBxxxxxxx"]
            
        print(f"Loaded {len(positions)} training positions from {filename}.")
        return positions
    except FileNotFoundError:
        print(f"No {filename} found, using default start.")
        return ["WWWWWWWWBBBBBBBBxxxxxxx"]

# Load them globally so child processes can inherit/access them quickly
TRAINING_SET = load_training_positions()

class EvolvableEngine(NMMGrandmasterEngine):
    def __init__(self, weights):
        super().__init__()
        self.w = weights

    def static_estimation(self, my_bb, opp_bb):
        num_my, num_opp = popcount(my_bb), popcount(opp_bb)
        my_moves, opp_moves = self.fast_count_moves(my_bb, opp_bb), self.fast_count_moves(opp_bb, my_bb)
        
        if num_opp <= 2 or opp_moves == 0: return 1000000 
        if num_my <= 2 or my_moves == 0: return -1000000
        
        my_mills, my_pots = self.get_mill_stats(my_bb, opp_bb)
        opp_mills, opp_pots = self.get_mill_stats(opp_bb, my_bb)
        
        return (self.w['material'] * (num_my - num_opp) + 
                self.w['mills']    * (my_mills - opp_mills) + 
                self.w['potential']* (my_pots - opp_pots) + 
                self.w['mobility'] * (my_moves - opp_moves))

def simulate_game(w_weights, b_weights, start_pos, depth):
    engine_w = EvolvableEngine(w_weights)
    engine_b = EvolvableEngine(b_weights)
    bw, bb = str_to_bitboards(start_pos)
    
    # Track history to detect draws
    history = set()
    
    for move_num in range(80): # Max 80 moves to prevent infinite loops
        # White Turn
        if engine_w.is_terminal(bw, bb): break
        engine_w.iterative_deepening(bw, bb, depth, time_allowed=0.05)
        if not engine_w.best_root_move: break
        bw, bb = engine_w.best_root_move[0], engine_w.best_root_move[1]
        
        # Black Turn
        if engine_b.is_terminal(bb, bw): break
        engine_b.iterative_deepening(bb, bw, depth, time_allowed=0.05)
        if not engine_b.best_root_move: break
        bb, bw = engine_b.best_root_move[0], engine_b.best_root_move[1]

        state = (bw, bb)
        if state in history: return "Draw", move_num
        history.add(state)

    cw, cb = popcount(bw), popcount(bb)
    if cb <= 2 or engine_b.fast_count_moves(bb, bw) == 0: return "W1", move_num
    if cw <= 2 or engine_w.fast_count_moves(bw, bb) == 0: return "W2", move_num
    return "Draw", move_num

def play_match_for_position(p1_data, p2_data, board, depth):
    """
    Plays exactly two games (P1 as White, P1 as Black) for a SINGLE board position.
    This allows us to parallelize much more effectively across CPU cores.
    """
    p1_idx, p1_w = p1_data
    p2_idx, p2_w = p2_data
    
    p1_score = 0
    p2_score = 0
    results =[]
    
    # Game 1: P1 is White
    res, moves = simulate_game(p1_w, p2_w, board, depth)
    if res == "W1": p1_score += 3
    elif res == "W2": p2_score += 3
    else: p1_score += 1; p2_score += 1 # Draws give 1 point
    results.append(res)
    
    # Game 2: P2 is White (for fairness)
    res, moves = simulate_game(p2_w, p1_w, board, depth)
    if res == "W1": p2_score += 3
    elif res == "W2": p1_score += 3
    else: p1_score += 1; p2_score += 1
    results.append(res)
        
    return p1_idx, p2_idx, p1_score, p2_score, results

def mutate(weights):
    new_w = weights.copy()
    key = random.choice(list(new_w.keys()))
    if key == 'mobility':
        new_w[key] = max(1, new_w[key] + random.randint(-5, 5))
    else:
        factor = random.uniform(0.7, 1.3)
        new_w[key] = int(new_w[key] * factor)
    return new_w

def run_optimization():
    population =[mutate(BASE_WEIGHTS) for _ in range(POPULATION_SIZE - 1)]
    population.append(BASE_WEIGHTS) 
    
    print(f"Starting INDEFINITE Genetic Optimization...")
    print(f"Depth: {SEARCH_DEPTH} | Pop Size: {POPULATION_SIZE}")
    print(f"Each generation will play {len(TRAINING_SET) * 2} games per matchup.\n")

    gen = 1
    try:
        # Loop indefinitely
        while True:
            start_time = time.time()
            scores = [0] * POPULATION_SIZE
            matchup_tasks =[]
            
            # Create a task for EVERY matchup using EVERY position
            for i in range(POPULATION_SIZE):
                for j in range(i + 1, POPULATION_SIZE):
                    for board in TRAINING_SET:
                        matchup_tasks.append(((i, population[i]), (j, population[j]), board, SEARCH_DEPTH))

            # Run games in parallel
            with ProcessPoolExecutor() as executor:
                futures = [executor.submit(play_match_for_position, *m) for m in matchup_tasks]
                
                draw_count = 0
                for fut in futures:
                    p1_i, p2_i, p1_s, p2_s, res_list = fut.result()
                    scores[p1_i] += p1_s
                    scores[p2_i] += p2_s
                    draw_count += res_list.count("Draw")

            # Rank population
            ranked = sorted(zip(scores, population), key=lambda x: x[0], reverse=True)
            best_score, best_w = ranked[0]
            
            gen_time = time.time() - start_time
            
            print(f"--- Generation {gen} Completed in {gen_time:.1f}s ---")
            print(f"Best Score: {best_score}")
            print(f"Best Weights: {best_w}")
            print(f"Draws this round: {draw_count} / {len(matchup_tasks) * 2}")
            
            # Show diversity
            unique_weights = len(set([tuple(p.values()) for p in population]))
            print(f"Unique Weight Sets: {unique_weights}/{POPULATION_SIZE}")

            # Evolution: Keep top 2, fill the rest with mutations of the winner
            new_population = [ranked[0][1], ranked[1][1]]
            while len(new_population) < POPULATION_SIZE:
                new_population.append(mutate(ranked[0][1]))
            
            population = new_population

            # Save the latest weights
            with open("best_weights.json", "w") as f:
                json.dump(best_w, f)
            print("Saved current best weights to best_weights.json")
            print("-" * 40)
            
            gen += 1
            
    except KeyboardInterrupt:
        print("\nOptimization cleanly stopped by user (Ctrl+C).")
        print("Last best weights remain saved in 'best_weights.json'.")
        sys.exit(0)

if __name__ == "__main__":
    run_optimization()