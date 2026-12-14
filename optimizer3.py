"""
Dynamic Genetic Optimizer for NMM Engine3
Tunes engine heuristic weights with 19.5s move timeout
Runs indefinitely to find the most effective heuristic function
Multiprocessing-enabled for parallel independent optimizations
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from nmm_engine3 import (
    ALL_MILL_MASKS,
    CENTRALITY_WEIGHTS,
    FULL_BOARD_MASK,
    NEIGHBORS_MASKS,
    NMMGrandmasterEngine3,
    popcount,
    str_to_bitboards,
)


BOARD_EMPTY = "x" * 23
MOVE_TIMEOUT = 19.5  # 19.5 second timeout per move

DEFAULT_FEATURE_ORDER = (
    "material",
    "completed_mills",
    "potential_mills_base",
    "forks",
    "centrality",
    "mobility",
)

# Current defaults from nmm_engine3.py static_estimation
BASE_WEIGHTS = {
    "material": 787,
    "completed_mills": 150,
    "potential_mills_base": 90,
    "forks": 180,
    "centrality": 2,
    "mobility": 10,
}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    base_weight: int
    min_weight: int = 1
    max_weight: int = 5000
    mutation_span: int = 60
    mandatory: bool = False
    expensive: bool = False


@dataclass
class TuningResult:
    feature_names: Tuple[str, ...]
    weights: Dict[str, int]
    best_score: int
    generation: int


FEATURE_SPECS = {
    spec.name: spec
    for spec in [
        FeatureSpec("material", 787, min_weight=100, max_weight=5000, mutation_span=120, mandatory=True),
        FeatureSpec("completed_mills", 150, min_weight=0, max_weight=1000, mutation_span=50),
        FeatureSpec("potential_mills_base", 90, min_weight=0, max_weight=1000, mutation_span=50),
        FeatureSpec("forks", 180, min_weight=0, max_weight=1500, mutation_span=60),
        FeatureSpec("centrality", 2, min_weight=0, max_weight=400, mutation_span=20),
        FeatureSpec("mobility", 10, min_weight=0, max_weight=300, mutation_span=20),
    ]
}


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def load_positions(filename: str, max_positions: int, seed: int) -> List[str]:
    try:
        with open(filename, "r", encoding="utf-8") as handle:
            positions = [line.strip() for line in handle if len(line.strip()) == 23]
        print(f"[+] Loaded {len(positions)} positions from '{filename}'")
    except FileNotFoundError:
        print(f"[-] Could not find '{filename}', using empty board only")
        positions = []

    if not positions:
        print(f"[!] No valid positions found, defaulting to empty board")
        return [BOARD_EMPTY]

    rng = random.Random(seed)
    rng.shuffle(positions)
    if max_positions > 0:
        positions = positions[:max_positions]
        print(f"[+] Using {len(positions)} positions (capped at --max-positions {max_positions})")

    if BOARD_EMPTY not in positions:
        positions.insert(0, BOARD_EMPTY)

    return positions


def extract_raw_features(my_bb: int, opp_bb: int, my_drops: int, opp_drops: int) -> Dict[str, int]:
    """Extract raw feature values from position - matches engine3 logic exactly."""
    num_my = popcount(my_bb) + my_drops
    num_opp = popcount(opp_bb) + opp_drops
    empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

    my_active = opp_active = 0
    my_pots_score = opp_pots_score = 0
    my_pot_spots = 0
    opp_pot_spots = 0

    # SINGLE PASS: Process all mills (matching engine3 exactly)
    for m_mask in ALL_MILL_MASKS:
        # My side
        my_overlap = my_bb & m_mask
        if my_overlap == m_mask:
            my_active += 1
        elif (my_overlap & (my_overlap - 1)) != 0:  # Has at least 2 bits
            emp = empty_bb & m_mask
            if emp:
                if my_pot_spots & emp:
                    my_pots_score += 180  # Fork
                else:
                    my_pot_spots |= emp
                    my_pots_score += 90  # Potential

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

    # Separate potential mills from forks
    my_potential_mills = my_pots_score // 90  # Count of potential mills
    opp_potential_mills = opp_pots_score // 90
    my_forks = sum(1 for _ in range(23) if (my_pot_spots >> _) & 1 and ((my_pot_spots >> _) & 1))  # Approximate
    opp_forks = sum(1 for _ in range(23) if (opp_pot_spots >> _) & 1 and ((opp_pot_spots >> _) & 1))

    # Mobility & Centrality
    my_mob = 0
    my_cent = 0
    temp_my = my_bb
    while temp_my:
        i = (temp_my & -temp_my).bit_length() - 1
        my_mob += popcount(NEIGHBORS_MASKS[i] & empty_bb)
        my_cent += CENTRALITY_WEIGHTS[i]
        temp_my &= temp_my - 1

    opp_mob = 0
    opp_cent = 0
    temp_opp = opp_bb
    while temp_opp:
        i = (temp_opp & -temp_opp).bit_length() - 1
        opp_mob += popcount(NEIGHBORS_MASKS[i] & empty_bb)
        opp_cent += CENTRALITY_WEIGHTS[i]
        temp_opp &= temp_opp - 1

    return {
        "material": num_my - num_opp,
        "completed_mills": my_active - opp_active,
        "potential_mills_base": my_potential_mills - opp_potential_mills,
        "forks": my_forks - opp_forks,
        "centrality": my_cent - opp_cent,
        "mobility": my_mob - opp_mob,
    }


class TunableFeatureEngine(NMMGrandmasterEngine3):
    """Engine3 with tunable heuristic weights."""
    
    def __init__(self, feature_names: Sequence[str], weights: Dict[str, int]):
        super().__init__()
        self.feature_names = tuple(feature_names)
        self.w = dict(weights)

    def static_estimation(self, my_bb, opp_bb, my_drops, opp_drops):
        """Override with tuned weights."""
        self.positions_evaluated += 1
        
        # 1. Piece Material
        num_my = my_bb.bit_count() + my_drops
        num_opp = opp_bb.bit_count() + opp_drops
        material_score = self.w.get("material", 787) * (num_my - num_opp)
        
        empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
        
        my_active = opp_active = 0
        my_pots_score = opp_pots_score = 0
        my_pot_spots = 0
        opp_pot_spots = 0

        # SINGLE PASS: Process all mills (from engine3)
        for m_mask in ALL_MILL_MASKS:
            # My side
            my_overlap = my_bb & m_mask
            if my_overlap == m_mask:
                my_active += 1
            elif (my_overlap & (my_overlap - 1)) != 0:  # Has at least 2 bits
                emp = empty_bb & m_mask
                if emp:
                    if my_pot_spots & emp:
                        my_pots_score += self.w.get("forks", 180)
                    else:
                        my_pot_spots |= emp
                        my_pots_score += self.w.get("potential_mills_base", 90)

            # Opponent side
            opp_overlap = opp_bb & m_mask
            if opp_overlap == m_mask:
                opp_active += 1
            elif (opp_overlap & (opp_overlap - 1)) != 0:
                emp = empty_bb & m_mask
                if emp:
                    if opp_pot_spots & emp:
                        opp_pots_score += self.w.get("forks", 180)
                    else:
                        opp_pot_spots |= emp
                        opp_pots_score += self.w.get("potential_mills_base", 90)

        # 2. Mobility & Centrality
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
                self.w.get("completed_mills", 150) * (my_active - opp_active) + 
                (my_pots_score - opp_pots_score) + 
                self.w.get("centrality", 2) * (my_cent - opp_cent) + 
                self.w.get("mobility", 10) * (my_mob - opp_mob))


def project_weights(weights: Dict[str, int], feature_names: Sequence[str]) -> Dict[str, int]:
    projected = {}
    for name in feature_names:
        spec = FEATURE_SPECS[name]
        projected[name] = clamp(int(weights.get(name, spec.base_weight)), spec.min_weight, spec.max_weight)
    return projected


def mutate_weights(weights: Dict[str, int], feature_names: Sequence[str], rng: random.Random) -> Dict[str, int]:
    candidate = dict(weights)
    change_count = rng.randint(1, min(3, len(feature_names)))
    for name in rng.sample(list(feature_names), k=change_count):
        spec = FEATURE_SPECS[name]
        current = candidate[name]
        if rng.random() < 0.5:
            factor = rng.uniform(0.65, 1.55)
            updated = int(current * factor)
        else:
            updated = current + rng.randint(-spec.mutation_span, spec.mutation_span)
        candidate[name] = clamp(updated, spec.min_weight, spec.max_weight)
    return candidate


def build_population(
    feature_names: Sequence[str],
    population_size: int,
    rng: random.Random,
    seed_weights: Dict[str, int] | None = None,
) -> List[Dict[str, int]]:
    base = project_weights(seed_weights or BASE_WEIGHTS, feature_names)
    population = [base]
    while len(population) < population_size:
        parent = rng.choice(population)
        population.append(mutate_weights(parent, feature_names, rng))
    return population


def simulate_game(
    weight_a: Dict[str, int],
    weight_b: Dict[str, int],
    feature_names: Sequence[str],
    start_pos: str,
) -> str:
    """Simulate a game with extended timeout (19.5s per move)."""
    engine_a = TunableFeatureEngine(feature_names, weight_a)
    engine_b = TunableFeatureEngine(feature_names, weight_b)

    w_bb, b_bb = str_to_bitboards(start_pos)
    w_drops = 9 if start_pos == BOARD_EMPTY else 0
    b_drops = 9 if start_pos == BOARD_EMPTY else 0
    history = set()

    for ply in range(120):
        is_white = (ply % 2 == 0)
        active_engine = engine_a if is_white else engine_b
        my_bb, opp_bb = (w_bb, b_bb) if is_white else (b_bb, w_bb)
        my_drops, opp_drops = (w_drops, b_drops) if is_white else (b_drops, w_drops)

        if my_drops == 0 and popcount(my_bb) < 3:
            return "B" if is_white else "W"

        active_engine.iterative_deepening(
            my_bb,
            opp_bb,
            my_drops,
            opp_drops,
            target_depth=0,  # Use full iterative deepening
            time_allowed=MOVE_TIMEOUT,  # 19.5 seconds per move
        )

        if not active_engine.best_root_move:
            return "B" if is_white else "W"

        if is_white:
            w_bb, b_bb = active_engine.best_root_move[0], active_engine.best_root_move[1]
        else:
            b_bb, w_bb = active_engine.best_root_move[0], active_engine.best_root_move[1]

        if is_white and w_drops > 0:
            w_drops -= 1
        elif not is_white and b_drops > 0:
            b_drops -= 1

        state = (w_bb, b_bb, w_drops, b_drops)
        if state in history:
            return "Draw"
        history.add(state)

    return "Draw"


def play_match(matchup_data):
    p1_idx, p1_w, p2_idx, p2_w, board, feature_names = matchup_data
    p1_score = 0
    p2_score = 0

    res1 = simulate_game(p1_w, p2_w, feature_names, board)
    if res1 == "W":
        p1_score += 3
    elif res1 == "B":
        p2_score += 3
    else:
        p1_score += 1
        p2_score += 1

    res2 = simulate_game(p2_w, p1_w, feature_names, board)
    if res2 == "W":
        p2_score += 3
    elif res2 == "B":
        p1_score += 3
    else:
        p1_score += 1
        p2_score += 1

    return p1_idx, p2_idx, p1_score, p2_score


def evaluate_population(
    population: Sequence[Dict[str, int]],
    feature_names: Sequence[str],
    positions: Sequence[str],
    seed: int,
) -> List[int]:
    rng = random.Random(seed)
    tasks = []
    for i, j in itertools.combinations(range(len(population)), 2):
        board = rng.choice(positions)
        tasks.append((i, population[i], j, population[j], board, tuple(feature_names)))

    scores = [0] * len(population)
    with ProcessPoolExecutor() as executor:
        for p1_i, p2_i, p1_s, p2_s in executor.map(play_match, tasks):
            scores[p1_i] += p1_s
            scores[p2_i] += p2_s

    return scores


def run_tuning_round(
    feature_names: Sequence[str],
    positions: Sequence[str],
    population_size: int,
    generations: int,
    seed: int,
    seed_weights: Dict[str, int] | None = None,
) -> TuningResult:
    rng = random.Random(seed)
    population = build_population(feature_names, population_size, rng, seed_weights=seed_weights)

    best_result = TuningResult(tuple(feature_names), dict(population[0]), -10**9, 0)

    for generation in range(1, generations + 1):
        scores = evaluate_population(
            population,
            feature_names,
            positions,
            seed + generation * 7919,
        )

        ranked = sorted(zip(scores, population), key=lambda item: item[0], reverse=True)
        best_score, best_weights = ranked[0]

        if best_score > best_result.best_score:
            best_result = TuningResult(tuple(feature_names), dict(best_weights), int(best_score), generation)

        print(f"Gen {generation} | Features: {','.join(feature_names)} | Best Score: {best_score}")
        print(f"Weights: {best_weights}")

        elites = [dict(ranked[0][1])]
        if len(ranked) > 1:
            elites.append(dict(ranked[1][1]))

        next_population = list(elites)
        while len(next_population) < population_size:
            next_population.append(mutate_weights(best_weights, feature_names, rng))
        population = next_population

    return best_result


def select_feature_set(
    positions: Sequence[str],
    population_size: int,
    probe_generations: int,
    seed: int,
    score_margin: int,
) -> TuningResult:
    current_features = list(DEFAULT_FEATURE_ORDER)
    current_result = run_tuning_round(
        current_features,
        positions,
        population_size,
        probe_generations,
        seed,
    )

    improved = True
    while improved:
        improved = False
        removable = [name for name in current_features if not FEATURE_SPECS[name].mandatory]
        for feature_name in removable:
            candidate_features = [name for name in current_features if name != feature_name]
            candidate_seed_weights = project_weights(current_result.weights, candidate_features)
            candidate_result = run_tuning_round(
                candidate_features,
                positions,
                population_size,
                probe_generations,
                seed + 10_000 + sum(ord(ch) for ch in feature_name),
                seed_weights=candidate_seed_weights,
            )

            print(
                f"Ablation check | removed={feature_name} | best={candidate_result.best_score} | current={current_result.best_score}"
            )

            if candidate_result.best_score >= current_result.best_score + score_margin:
                current_features = candidate_features
                current_result = candidate_result
                improved = True
                break

    return current_result


def save_result(path: str, result: TuningResult, seed: int, iteration: int = 0) -> None:
    payload = {
        "feature_names": list(result.feature_names),
        "weights": result.weights,
        "best_score": result.best_score,
        "generation": result.generation,
        "seed": seed,
        "iteration": iteration,
        "timestamp": time.time(),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Feature-tuner for Engine3 with 19.5s move timeout.")
    parser.add_argument("--positions-file", default="positions.txt")
    parser.add_argument("--output", default="optimizer_engine3_result.json")
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--probe-generations", type=int, default=1)
    parser.add_argument("--final-generations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-positions", type=int, default=12)
    parser.add_argument("--score-margin", type=int, default=0)
    parser.add_argument("--skip-search", action="store_true", help="Skip feature ablation and tune the full feature set.")
    parser.add_argument("--infinite", action="store_true", help="Run indefinitely, saving results periodically.")
    parser.add_argument("--save-interval", type=int, default=5, help="Save results every N iterations in infinite mode.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes to run in infinite mode.")
    return parser.parse_args()


def worker_optimization_loop(
    worker_id: int,
    positions: Sequence[str],
    args: argparse.Namespace,
    result_queue: mp.Queue,
) -> None:
    """Worker process that runs independent optimization iterations."""
    iteration = 0
    base_seed = args.seed + worker_id * 10_000_000
    
    while True:
        try:
            iteration += 1
            start_time = time.time()
            
            if args.skip_search:
                result = run_tuning_round(
                    DEFAULT_FEATURE_ORDER,
                    positions,
                    args.population,
                    args.final_generations,
                    base_seed + iteration * 1_000_000,
                )
            else:
                probe_result = select_feature_set(
                    positions,
                    args.population,
                    args.probe_generations,
                    base_seed + iteration * 1_000_000,
                    args.score_margin,
                )
                result = run_tuning_round(
                    probe_result.feature_names,
                    positions,
                    args.population,
                    args.final_generations,
                    base_seed + iteration * 1_000_000 + 100_000,
                    seed_weights=probe_result.weights,
                )

            elapsed = time.time() - start_time
            
            # Send result to queue
            result_queue.put({
                "worker_id": worker_id,
                "iteration": iteration,
                "elapsed": elapsed,
                "features": list(result.feature_names),
                "weights": result.weights,
                "best_score": result.best_score,
                "best_generation": result.generation,
            })
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[Worker {worker_id}] Error in iteration {iteration}: {e}")
            result_queue.put({
                "worker_id": worker_id,
                "error": str(e),
            })


def monitor_workers(
    workers: List[mp.Process],
    result_queue: mp.Queue,
    args: argparse.Namespace,
) -> None:
    """Monitor worker processes and save results."""
    save_counts = {i: 0 for i in range(len(workers))}
    iteration_counts = {i: 0 for i in range(len(workers))}
    best_global = {"score": -10**9, "weights": {}, "features": []}
    
    while any(w.is_alive() for w in workers):
        try:
            result = result_queue.get(timeout=1)
            
            if "error" in result:
                print(f"[Worker {result['worker_id']}] Error: {result['error']}")
                continue
                
            worker_id = result["worker_id"]
            iteration_counts[worker_id] = result["iteration"]
            
            print(f"\n[Worker {worker_id}] Iteration {result['iteration']} | "
                  f"Features: {','.join(result['features'])} | "
                  f"Score: {result['best_score']} | Elapsed: {result['elapsed']:.1f}s")
            print(f"[Worker {worker_id}] Weights: {result['weights']}")
            
            # Track global best
            if result["best_score"] > best_global["score"]:
                best_global = {
                    "score": result["best_score"],
                    "weights": result["weights"],
                    "features": result["features"],
                }
                print(f"[GLOBAL BEST] Score: {best_global['score']} | "
                      f"Features: {','.join(best_global['features'])}")
            
            # Save results periodically
            save_counts[worker_id] += 1
            if save_counts[worker_id] % args.save_interval == 0:
                output_path = args.output.replace(".json", f"_worker{worker_id}.json")
                payload = {
                    "worker_id": worker_id,
                    "iteration": result["iteration"],
                    "features": result["features"],
                    "weights": result["weights"],
                    "best_score": result["best_score"],
                    "best_generation": result["best_generation"],
                    "timestamp": time.time(),
                }
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=4)
                print(f"[Worker {worker_id}] Saved to {output_path}")
                
        except:
            pass
    
    # Save final global best
    output_path = args.output.replace(".json", "_global_best.json")
    payload = {
        "features": best_global["features"],
        "weights": best_global["weights"],
        "best_score": best_global["score"],
        "timestamp": time.time(),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
    print(f"\n[FINAL] Global best saved to {output_path}")
    print(f"[FINAL] Best Features: {','.join(best_global['features'])}")
    print(f"[FINAL] Best Weights: {best_global['weights']}")
    print(f"[FINAL] Best Score: {best_global['score']}")


def main_multiprocessing(
    positions: Sequence[str],
    args: argparse.Namespace,
) -> None:
    """Run optimization with multiple worker processes."""
    num_workers = args.workers
    print(f"Starting INFINITE multiprocessing optimization with {num_workers} workers (ctrl+c to stop)")
    
    result_queue = mp.Queue()
    workers = []
    
    # Start worker processes
    for worker_id in range(num_workers):
        p = mp.Process(
            target=worker_optimization_loop,
            args=(worker_id, positions, args, result_queue),
        )
        p.start()
        workers.append(p)
    
    try:
        # Monitor workers
        monitor_workers(workers, result_queue, args)
    except KeyboardInterrupt:
        print("\nStopping workers...")
        for w in workers:
            w.terminate()
        for w in workers:
            w.join(timeout=5)
    
    print("Optimization complete.")


def main() -> None:
    args = parse_args()
    positions = load_positions(args.positions_file, args.max_positions, args.seed)

    if args.workers > 1:
        main_multiprocessing(positions, args)
        return

    if args.infinite:
        print("Starting INFINITE optimization mode (ctrl+c to stop)")
        iteration = 0
        while True:
            try:
                iteration += 1
                start_time = time.time()
                
                if args.skip_search:
                    print(f"\n[Iteration {iteration}] Starting tuning on full feature set...")
                    result = run_tuning_round(
                        DEFAULT_FEATURE_ORDER,
                        positions,
                        args.population,
                        args.final_generations,
                        args.seed + iteration * 1_000_000,
                    )
                else:
                    print(f"\n[Iteration {iteration}] Starting feature selection probe...")
                    probe_result = select_feature_set(
                        positions,
                        args.population,
                        args.probe_generations,
                        args.seed + iteration * 1_000_000,
                        args.score_margin,
                    )
                    print(f"Selected features: {', '.join(probe_result.feature_names)}")
                    print("Starting final tuning...")
                    result = run_tuning_round(
                        probe_result.feature_names,
                        positions,
                        args.population,
                        args.final_generations,
                        args.seed + iteration * 1_000_000 + 100_000,
                        seed_weights=probe_result.weights,
                    )

                elapsed = time.time() - start_time
                print(f"\n[Iteration {iteration}] Complete in {elapsed:.1f}s")
                print(f"Final features: {', '.join(result.feature_names)}")
                print(f"Final weights: {result.weights}")
                print(f"Best score: {result.best_score} | Best generation: {result.generation}")

                if iteration % args.save_interval == 0:
                    save_result(args.output, result, args.seed, iteration)
                    print(f"Saved result to {args.output}")

            except KeyboardInterrupt:
                print(f"\nStopped at iteration {iteration}")
                save_result(args.output, result, args.seed, iteration)
                print(f"Final result saved to {args.output}")
                break

    else:
        print("Starting single optimization run.")
        start_time = time.time()
        if args.skip_search:
            print("Starting tuning on the full feature set.")
            result = run_tuning_round(
                DEFAULT_FEATURE_ORDER,
                positions,
                args.population,
                args.final_generations,
                args.seed,
            )
        else:
            print("Starting feature selection probe.")
            probe_result = select_feature_set(
                positions,
                args.population,
                args.probe_generations,
                args.seed,
                args.score_margin,
            )

            print(f"Selected features: {', '.join(probe_result.feature_names)}")
            print("Starting final tuning on the selected feature set.")
            result = run_tuning_round(
                probe_result.feature_names,
                positions,
                args.population,
                args.final_generations,
                args.seed + 100_000,
                seed_weights=probe_result.weights,
            )

        save_result(args.output, result, args.seed)
        elapsed = time.time() - start_time
        print(f"Saved result to {args.output}")
        print(f"Final features: {', '.join(result.feature_names)}")
        print(f"Final weights: {result.weights}")
        print(f"Best score: {result.best_score} | Best generation: {result.generation} | Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    mp.freeze_support()
    main()
