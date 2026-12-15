import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import random
import json
import time
import sys
import itertools

# Import your engine components
# Ensure ALL_MILL_MASKS, CENTRALITY_WEIGHTS, etc., are available globally
from nmm_engine2 import (
    NMMGrandmasterEngine2, str_to_bitboards, bitboards_to_str, 
    popcount, FULL_BOARD_MASK, ALL_MILL_MASKS, 
    CENTRALITY_WEIGHTS, NEIGHBORS_MASKS
)

# --- CONFIGURATION ---
POPULATION_SIZE = 8
TIME_PER_MOVE = 2.5  # Your target time
MAX_PLY = 120         # Prevents infinite games

BASE_WEIGHTS = {
    'material': 787,
    'mills': 150,
    'forks': 100,
    'pots': 50,
    'centrality': 2,
    'mobility': 10
}

# --- ENGINE WRAPPER ---
class EvolvableEngine2(NMMGrandmasterEngine2):
    def __init__(self, weights):
        super().__init__()
        self.w = weights

    def static_estimation(self, my_bb, opp_bb, my_drops, opp_drops):
        # Use the weights provided in self.w
        num_my = popcount(my_bb) + my_drops
        num_opp = popcount(opp_bb) + opp_drops
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
        
        my_active = opp_active = 0
        my_pot_spots = [0] * 23
        opp_pot_spots = [0] * 23
        
        for m_mask in ALL_MILL_MASKS:
            my_overlap = my_bb & m_mask
            if popcount(my_overlap) == 3: my_active += 1
            elif popcount(my_overlap) == 2:
                emp = empty_bb & m_mask
                if emp: my_pot_spots[emp.bit_length() - 1] += 1
            
            opp_overlap = opp_bb & m_mask
            if popcount(opp_overlap) == 3: opp_active += 1
            elif popcount(opp_overlap) == 2:
                emp = empty_bb & m_mask
                if emp: opp_pot_spots[emp.bit_length() - 1] += 1

        my_pots_count = sum(1 for c in my_pot_spots if c > 0)
        opp_pots_count = sum(1 for c in opp_pot_spots if c > 0)
        my_forks = sum(1 for c in my_pot_spots if c >= 2)
        opp_forks = sum(1 for c in opp_pot_spots if c >= 2)
        
        my_cent = sum(CENTRALITY_WEIGHTS[i] for i in range(23) if my_bb & (1 << i))
        opp_cent = sum(CENTRALITY_WEIGHTS[i] for i in range(23) if opp_bb & (1 << i))
        
        my_mob = sum(popcount(NEIGHBORS_MASKS[i] & empty_bb) for i in range(23) if my_bb & (1 << i))
        opp_mob = sum(popcount(NEIGHBORS_MASKS[i] & empty_bb) for i in range(23) if opp_bb & (1 << i))
        
        return (self.w['material'] * (num_my - num_opp) + 
                self.w['mills']    * (my_active - opp_active) + 
                self.w['forks']    * (my_forks - opp_forks) + 
                self.w['pots']     * (my_pots_count - opp_pots_count) + 
                self.w['centrality'] * (my_cent - opp_cent) + 
                self.w['mobility'] * (my_mob - opp_mob))

# --- SIMULATION ---
def simulate_game(w_weights, b_weights, start_pos):
    engine_w = EvolvableEngine2(w_weights)
    engine_b = EvolvableEngine2(b_weights)
    
    w_bb, b_bb = str_to_bitboards(start_pos)
    # If the board is not empty, we assume drops are finished for simplicity in tuning
    # or you can count the pieces to determine actual drops remaining.
    w_drops = 9 if start_pos == "xxxxxxxxxxxxxxxxxxxxxxx" else 0
    b_drops = 9 if start_pos == "xxxxxxxxxxxxxxxxxxxxxxx" else 0
    
    history = set()

    for ply in range(MAX_PLY): 
        is_white = (ply % 2 == 0)
        active_engine = engine_w if is_white else engine_b
        
        my_bb, opp_bb = (w_bb, b_bb) if is_white else (b_bb, w_bb)
        my_d, opp_d = (w_drops, b_drops) if is_white else (b_drops, w_drops)

        if (my_d == 0 and popcount(my_bb) < 3):
            return ("B" if is_white else "W")

        active_engine.iterative_deepening(
            my_bb, opp_bb, my_d, opp_d, 
            target_depth=100, 
            time_allowed=TIME_PER_MOVE
        )
        
        if not active_engine.best_root_move:
            return ("B" if is_white else "W")
        
        w_bb, b_bb = (active_engine.best_root_move[0], active_engine.best_root_move[1]) if is_white else (active_engine.best_root_move[1], active_engine.best_root_move[0])
        
        if is_white and w_drops > 0: w_drops -= 1
        elif not is_white and b_drops > 0: b_drops -= 1
            
        state = (w_bb, b_bb, w_drops, b_drops)
        if state in history: return "Draw"
        history.add(state)

    return "Draw"

# --- MULTIPROCESSING WORKER ---
def play_match(matchup_data):
    """Worker function: plays TWO games on one board for fairness."""
    p1_idx, p1_w, p2_idx, p2_w, board = matchup_data
    p1_score = p2_score = 0
    
    # Game 1
    res1 = simulate_game(p1_w, p2_w, board)
    if res1 == "W": p1_score += 3
    elif res1 == "B": p2_score += 3
    else: p1_score += 1; p2_score += 1
    
    # Game 2 (Swap Colors)
    res2 = simulate_game(p2_w, p1_w, board)
    if res2 == "W": p2_score += 3
    elif res2 == "B": p1_score += 3
    else: p1_score += 1; p2_score += 1
    
    return p1_idx, p2_idx, p1_score, p2_score

# --- EVOLUTION ---
def mutate(weights):
    new_w = weights.copy()
    # Mutate 1-3 keys for higher variance
    keys_to_change = random.sample(list(new_w.keys()), k=random.randint(1, 3))
    
    for key in keys_to_change:
        # Large jumps (50% chance for radical change)
        if random.random() < 0.5:
            factor = random.uniform(0.3, 2.5) 
            new_w[key] = max(1, int(new_w[key] * factor))
        else:
            # Small nudges
            new_w[key] = max(1, new_w[key] + random.randint(-50, 50))
            
    return new_w

def load_positions():
    try:
        with open("positions.txt", "r") as f:
            pos = [line.strip() for line in f if len(line.strip()) == 23]
        return pos if pos else ["xxxxxxxxxxxxxxxxxxxxxxx"]
    except:
        return ["xxxxxxxxxxxxxxxxxxxxxxx"]

def run_tuner():
    positions = load_positions()
    population = [mutate(BASE_WEIGHTS) for _ in range(POPULATION_SIZE - 1)]
    population.append(BASE_WEIGHTS)
    
    print(f"--- TUNER STARTING | Time: {TIME_PER_MOVE}s per move ---")
    gen = 1
    
    try:
        while True:
            start_gen = time.time()
            scores = [0] * POPULATION_SIZE
            
            # 1. Create the Matchup List (The missing step in your code)
            matchup_list = []
            for i, j in itertools.combinations(range(POPULATION_SIZE), 2):
                # Pick a random board (50% chance for a new game, 50% for a random pos)
                board = "xxxxxxxxxxxxxxxxxxxxxxx" if random.random() < 0.5 else random.choice(positions)
                matchup_list.append((i, population[i], j, population[j], board))

            # 2. Run Matchups
            with ProcessPoolExecutor() as executor:
                # We pass the matchup_list here!
                results = list(executor.map(play_match, matchup_list))
                
            for p1_i, p2_i, p1_s, p2_s in results:
                scores[p1_i] += p1_s
                scores[p2_i] += p2_s
            
            ranked = sorted(zip(scores, population), key=lambda x: x[0], reverse=True)
            best_score, best_w = ranked[0]
            
            print(f"Gen {gen} | Best Score: {best_score} | Time: {time.time()-start_gen:.1f}s")
            print(f"Weights: {best_w}")
            
            # Evolution
            new_pop = [ranked[0][1], ranked[1][1]] # Elitism
            while len(new_pop) < POPULATION_SIZE:
                new_pop.append(mutate(best_w))
            
            population = new_pop
            with open("tuned_weights.json", "w") as f:
                json.dump(best_w, f, indent=4)
            gen += 1
            
    except KeyboardInterrupt:
        print("\nStopped. Best weights saved.")

if __name__ == "__main__":
    run_tuner()