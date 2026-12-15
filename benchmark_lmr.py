"""
A/B benchmark for Late Move Reductions (LMR) in NMMGrandmasterEngine4:
1. Fixed-depth search speed & node count comparison (depth 7).
2. Head-to-head match suite (LMR vs No-LMR) at fixed time per move (0.5s).
"""

from collections import defaultdict
import random
import time

from benchmark_speed import POSITIONS
from nmm_engine4 import NMMGrandmasterEngine4, popcount
from nmm_engine4_c import generate_drop_moves_c, generate_midgame_moves_c


def benchmark_fixed_depth(depth: int = 7) -> None:
    print("=" * 60, flush=True)
    print(f"LMR Fixed-Depth Search Benchmark (depth={depth})", flush=True)
    print("=" * 60, flush=True)

    for my_bb, opp_bb, name in POSITIONS:
        for enable_lmr in (True, False):
            eng = NMMGrandmasterEngine4(enable_lmr=enable_lmr)
            t0 = time.perf_counter()
            score = eng.iterative_deepening(my_bb, opp_bb, 0, 0, target_depth=depth, time_allowed=30.0)
            elapsed = time.perf_counter() - t0
            label = "LMR=ON " if enable_lmr else "LMR=OFF"
            print(
                f"  [{name}] {label} | time={elapsed:.3f}s | nodes={eng.nodes_visited:,} | "
                f"evals={eng.positions_evaluated:,} | score={score}",
                flush=True,
            )


def _random_opening(plies: int, seed: int):
    rng = random.Random(seed)
    my_bb, opp_bb = 0, 0
    my_drops, opp_drops = 9, 9
    white_to_move = True
    for _ in range(plies):
        moves = generate_drop_moves_c(my_bb, opp_bb) if my_drops > 0 else generate_midgame_moves_c(my_bb, opp_bb)
        if not moves:
            break
        new_my, new_opp, _, _, _ = moves[rng.randrange(len(moves))]
        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0
        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        white_to_move = not white_to_move
    return my_bb, opp_bb, my_drops, opp_drops, white_to_move


def _play_match(eng_w: NMMGrandmasterEngine4, eng_b: NMMGrandmasterEngine4, start_state, depth: int = 7, time_per_move: float = 0.5) -> str:
    my_bb, opp_bb, my_drops, opp_drops, white_to_move = start_state
    history = defaultdict(int)
    for _ in range(120):
        key = (my_bb, opp_bb, my_drops, opp_drops, white_to_move)
        history[key] += 1
        if history[key] >= 3:
            return "Draw"
        if my_drops == 0 and opp_drops == 0:
            if popcount(my_bb) <= 2:
                return "Black" if white_to_move else "White"
            if popcount(opp_bb) <= 2:
                return "White" if white_to_move else "Black"

        eng = eng_w if white_to_move else eng_b
        eng.iterative_deepening(my_bb, opp_bb, my_drops, opp_drops, target_depth=depth, time_allowed=time_per_move)
        move = eng.best_root_move
        if move is None:
            return "Black" if white_to_move else "White"

        new_my, new_opp, _, _, _ = move
        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0
        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        white_to_move = not white_to_move
    return "Draw"


def benchmark_head_to_head(num_games: int = 20, depth: int = 7, time_per_move: float = 0.5) -> None:
    print("\n" + "=" * 60, flush=True)
    print(f"LMR vs No-LMR Head-to-Head ({num_games} games, max_depth={depth}, time={time_per_move}s)", flush=True)
    print("=" * 60, flush=True)

    lmr_wins = 0
    nolmr_wins = 0
    draws = 0

    for g in range(num_games):
        lmr_is_white = (g % 2 == 0)
        start_state = _random_opening(4, 100 + g // 2)
        eng_lmr = NMMGrandmasterEngine4(enable_lmr=True)
        eng_nolmr = NMMGrandmasterEngine4(enable_lmr=False)

        if lmr_is_white:
            res = _play_match(eng_lmr, eng_nolmr, start_state, depth=depth, time_per_move=time_per_move)
            winner = "LMR" if res == "White" else ("No-LMR" if res == "Black" else "Draw")
        else:
            res = _play_match(eng_nolmr, eng_lmr, start_state, depth=depth, time_per_move=time_per_move)
            winner = "LMR" if res == "Black" else ("No-LMR" if res == "White" else "Draw")

        if winner == "LMR":
            lmr_wins += 1
        elif winner == "No-LMR":
            nolmr_wins += 1
        else:
            draws += 1
        print(f"  Game {g + 1}/{num_games} (LMR={'White' if lmr_is_white else 'Black'}): {winner}", flush=True)

    score = lmr_wins + 0.5 * draws
    print("-" * 60, flush=True)
    print(f"LMR: {lmr_wins}W | No-LMR: {nolmr_wins}W | Draws: {draws} (LMR score: {score}/{num_games} = {100.0 * score / num_games:.1f}%)", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    benchmark_fixed_depth(depth=7)
    benchmark_head_to_head(num_games=20, depth=7, time_per_move=0.5)
