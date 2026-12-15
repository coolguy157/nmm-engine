import argparse
import itertools
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from nmm_engine2 import (
    ALL_MILL_MASKS,
    CENTRALITY_WEIGHTS,
    FULL_BOARD_MASK,
    NEIGHBORS_MASKS,
    NMMGrandmasterEngine2,
    popcount,
    str_to_bitboards,
)


BOARD_EMPTY = "x" * 23

DEFAULT_FEATURE_ORDER = (
    "material",
    "completed_mills",
    "potential_mills",
    "forks",
    "centrality",
    "mobility",
)

BASE_WEIGHTS = {
    "material": 787,
    "completed_mills": 150,
    "potential_mills": 90,
    "forks": 180,
    "centrality": 24,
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
        FeatureSpec("potential_mills", 90, min_weight=0, max_weight=1000, mutation_span=50),
        FeatureSpec("forks", 180, min_weight=0, max_weight=1500, mutation_span=60),
        FeatureSpec("centrality", 24, min_weight=0, max_weight=400, mutation_span=20),
        FeatureSpec("mobility", 10, min_weight=0, max_weight=300, mutation_span=20),
    ]
}


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def load_positions(filename: str, max_positions: int, seed: int) -> List[str]:
    try:
        with open(filename, "r", encoding="utf-8") as handle:
            positions = [line.strip() for line in handle if len(line.strip()) == 23]
    except FileNotFoundError:
        positions = []

    if not positions:
        return [BOARD_EMPTY]

    rng = random.Random(seed)
    rng.shuffle(positions)
    if max_positions > 0:
        positions = positions[:max_positions]

    if BOARD_EMPTY not in positions:
        positions.insert(0, BOARD_EMPTY)

    return positions


def extract_raw_features(my_bb: int, opp_bb: int, my_drops: int, opp_drops: int) -> Dict[str, int]:
    num_my = popcount(my_bb) + my_drops
    num_opp = popcount(opp_bb) + opp_drops
    empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

    my_active = 0
    opp_active = 0
    my_pot_spots = [0] * 23
    opp_pot_spots = [0] * 23

    for mill_mask in ALL_MILL_MASKS:
        my_overlap = my_bb & mill_mask
        if popcount(my_overlap) == 3:
            my_active += 1
        elif popcount(my_overlap) == 2:
            empty_spot = empty_bb & mill_mask
            if empty_spot:
                my_pot_spots[empty_spot.bit_length() - 1] += 1

        opp_overlap = opp_bb & mill_mask
        if popcount(opp_overlap) == 3:
            opp_active += 1
        elif popcount(opp_overlap) == 2:
            empty_spot = empty_bb & mill_mask
            if empty_spot:
                opp_pot_spots[empty_spot.bit_length() - 1] += 1

    my_pots_count = sum(1 for count in my_pot_spots if count > 0)
    opp_pots_count = sum(1 for count in opp_pot_spots if count > 0)
    my_forks = sum(1 for count in my_pot_spots if count >= 2)
    opp_forks = sum(1 for count in opp_pot_spots if count >= 2)

    my_cent = 0
    opp_cent = 0
    my_mob = 0
    opp_mob = 0

    temp_my = my_bb
    while temp_my:
        pos = (temp_my & -temp_my).bit_length() - 1
        my_cent += CENTRALITY_WEIGHTS[pos]
        my_mob += popcount(NEIGHBORS_MASKS[pos] & empty_bb)
        temp_my &= temp_my - 1

    temp_opp = opp_bb
    while temp_opp:
        pos = (temp_opp & -temp_opp).bit_length() - 1
        opp_cent += CENTRALITY_WEIGHTS[pos]
        opp_mob += popcount(NEIGHBORS_MASKS[pos] & empty_bb)
        temp_opp &= temp_opp - 1

    return {
        "material": num_my - num_opp,
        "completed_mills": my_active - opp_active,
        "potential_mills": my_pots_count - opp_pots_count,
        "forks": my_forks - opp_forks,
        "centrality": my_cent - opp_cent,
        "mobility": my_mob - opp_mob,
    }


class FeatureEngine(NMMGrandmasterEngine2):
    def __init__(self, feature_names: Sequence[str], weights: Dict[str, int]):
        super().__init__()
        self.feature_names = tuple(feature_names)
        self.w = dict(weights)

    def static_estimation(self, my_bb, opp_bb, my_drops, opp_drops):
        raw = extract_raw_features(my_bb, opp_bb, my_drops, opp_drops)
        return sum(self.w.get(name, 0) * raw[name] for name in self.feature_names)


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
    time_per_move: float,
    search_depth: int,
) -> str:
    engine_a = FeatureEngine(feature_names, weight_a)
    engine_b = FeatureEngine(feature_names, weight_b)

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
            target_depth=search_depth,
            time_allowed=time_per_move,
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
    p1_idx, p1_w, p2_idx, p2_w, board, feature_names, time_per_move, search_depth = matchup_data
    p1_score = 0
    p2_score = 0

    res1 = simulate_game(p1_w, p2_w, feature_names, board, time_per_move, search_depth)
    if res1 == "W":
        p1_score += 3
    elif res1 == "B":
        p2_score += 3
    else:
        p1_score += 1
        p2_score += 1

    res2 = simulate_game(p2_w, p1_w, feature_names, board, time_per_move, search_depth)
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
    time_per_move: float,
    search_depth: int,
    seed: int,
) -> List[int]:
    rng = random.Random(seed)
    tasks = []
    for i, j in itertools.combinations(range(len(population)), 2):
        board = rng.choice(positions)
        tasks.append((i, population[i], j, population[j], board, tuple(feature_names), time_per_move, search_depth))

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
    time_per_move: float,
    search_depth: int,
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
            time_per_move,
            search_depth,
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
    time_per_move: float,
    search_depth: int,
    seed: int,
    score_margin: int,
) -> TuningResult:
    current_features = list(DEFAULT_FEATURE_ORDER)
    current_result = run_tuning_round(
        current_features,
        positions,
        population_size,
        probe_generations,
        time_per_move,
        search_depth,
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
                time_per_move,
                search_depth,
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


def save_result(path: str, result: TuningResult, seed: int) -> None:
    payload = {
        "feature_names": list(result.feature_names),
        "weights": result.weights,
        "best_score": result.best_score,
        "generation": result.generation,
        "seed": seed,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Feature-selection tuner for Morris Variant engine weights.")
    parser.add_argument("--positions-file", default="positions.txt")
    parser.add_argument("--output", default="optimizer3_result.json")
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--probe-generations", type=int, default=2)
    parser.add_argument("--final-generations", type=int, default=6)
    parser.add_argument("--time-per-move", type=float, default=1.5)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-positions", type=int, default=24)
    parser.add_argument("--score-margin", type=int, default=0)
    parser.add_argument("--skip-search", action="store_true", help="Skip feature ablation and tune the full feature set.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positions = load_positions(args.positions_file, args.max_positions, args.seed)

    start_time = time.time()
    if args.skip_search:
        print("Starting final tuning on the full feature set.")
        result = run_tuning_round(
            DEFAULT_FEATURE_ORDER,
            positions,
            args.population,
            args.final_generations,
            args.time_per_move,
            args.depth,
            args.seed,
        )
    else:
        print("Starting feature selection probe.")
        probe_result = select_feature_set(
            positions,
            args.population,
            args.probe_generations,
            args.time_per_move,
            args.depth,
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
            args.time_per_move,
            args.depth,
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
    main()