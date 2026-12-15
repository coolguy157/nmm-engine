r"""Validation harness for `nmm_engine4.py`.

This script:
- plays a full self-play game from the starting position,
- validates every move with `StrictNMMValidator`, and
- tests a random sample of positions from `positions.txt`.

Example:
  .\.venv\Scripts\python.exe validate_harness.py --sample-count 25 --self-play-time 0.1
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from validator import StrictNMMValidator
from nmm_engine4 import NMMGrandmasterEngine4, bitboards_to_str, generate_midgame_moves_c, str_to_bitboards


WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_ENGINE = WORKSPACE_ROOT / "nmm_engine4.py"
DEFAULT_POSITIONS = WORKSPACE_ROOT / "positions.txt"


def load_positions(path: Path):
    positions =[]
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            board = raw.strip()
            if len(board) == 23 and all(ch in "WBx" for ch in board):
                positions.append(board)
    return positions


def parse_board_from_engine_reply(reply: str) -> str:
    if len(reply) != 23 or any(ch not in "WBx" for ch in reply):
        raise ValueError(f"Engine returned an invalid board string: {reply!r}")
    return reply


def search_move(engine: NMMGrandmasterEngine4, board: str, w_drops: int, b_drops: int, is_white_turn: bool, time_allowed: float):
    budgets =[max(0.05, time_allowed), max(0.15, time_allowed * 5)]
    last_error = None

    for budget in budgets:
        try:
            root_w, root_b = str_to_bitboards(board)

            if is_white_turn:
                root_my, root_opp = root_w, root_b
                my_drops, opp_drops = w_drops, b_drops
            else:
                root_my, root_opp = root_b, root_w
                my_drops, opp_drops = b_drops, w_drops

            start_time = time.time()
            eval_score = engine.iterative_deepening(
                root_my,
                root_opp,
                my_drops,
                opp_drops,
                target_depth=100,
                time_allowed=budget,
            )
            elapsed = time.time() - start_time

            if engine.best_root_move is None:
                raise TypeError("Engine returned no best_root_move")

            if is_white_turn:
                final_w, final_b = engine.best_root_move[0], engine.best_root_move[1]
            else:
                final_b, final_w = engine.best_root_move[0], engine.best_root_move[1]

            next_board = bitboards_to_str(final_w, final_b)
            return eval_score, next_board, elapsed, budget
        except TypeError as exc:
            last_error = exc

    raise RuntimeError(
        f"Engine did not return a move for {board} with drops=({w_drops},{b_drops}); "
        f"last error: {last_error}"
    )


def is_terminal(board: str, w_drops: int, b_drops: int, is_white_turn: bool, engine: NMMGrandmasterEngine4) -> bool:
    if w_drops > 0 or b_drops > 0:
        return False

    white_bb, black_bb = str_to_bitboards(board)
    my_bb, opp_bb = (white_bb, black_bb) if is_white_turn else (black_bb, white_bb)

    if my_bb.bit_count() < 3:
        return True
    return not generate_midgame_moves_c(my_bb, opp_bb)


def validate_self_play(engine: NMMGrandmasterEngine4, validator: StrictNMMValidator, self_play_time: float, max_plies: int):
    board = "x" * 23
    w_drops = 9
    b_drops = 9
    is_white_turn = True

    print("=== Self-play validation ===")
    print(f"Start: {board}  drops=({w_drops},{b_drops})")

    for ply in range(max_plies):
        eval_score, next_board, elapsed, budget = search_move(
            engine,
            board,
            w_drops,
            b_drops,
            is_white_turn,
            self_play_time,
        )

        success, message = validator.validate_transition(board, next_board, checkPlayer=True)
        if not success:
            raise AssertionError(
                f"Self-play validation failed on ply {ply + 1}: {message}\n"
                f"prev={board}\nnext={next_board}\nscore={eval_score} elapsed={elapsed:.2f}s budget={budget:.2f}s"
            )

        if is_white_turn:
            if w_drops > 0:
                w_drops -= 1
        else:
            if b_drops > 0:
                b_drops -= 1

        board = next_board
        print(f"Ply {ply + 1:02d}: {message}")

        # Check if the side *about to move next* has been checkmated or exhausted pieces
        if is_terminal(board, w_drops, b_drops, not is_white_turn, engine):
            print("Game ended: side to move is terminal.")
            break

        is_white_turn = not is_white_turn

    print("Self-play validation completed successfully.")


def validate_random_positions(engine: NMMGrandmasterEngine4, sample_count: int, positions_path: Path, seed: int | None):
    positions = load_positions(positions_path)
    if not positions:
        raise RuntimeError(f"No valid positions loaded from {positions_path}")

    rng = random.Random(seed)
    sample_count = min(sample_count, len(positions))
    samples = rng.sample(positions, sample_count)

    print("\n=== Random position validation ===")
    for idx, board in enumerate(samples, 1):
        w_pieces = board.count("W")
        b_pieces = board.count("B")
        if w_pieces < 3 or b_pieces < 3:
            print(f"[{idx:02d}] Skipping terminal-ish position: {board}")
            continue

        # Assume midgame configurations are being evaluated from White's perspective
        eval_score, next_board, elapsed, budget = search_move(
            engine,
            board,
            0,
            0,
            True,  # is_white_turn
            0.1,
        )

        validator = StrictNMMValidator()
        success, message = validator.validate_transition(board, next_board, checkPlayer=False)
        if not success:
            raise AssertionError(
                f"Random position validation failed for sample {idx}: {message}\n"
                f"board={board}\nnext={next_board}\nscore={eval_score} elapsed={elapsed:.2f}s budget={budget:.2f}s"
            )

        print(f"[{idx:02d}] PASS {message}")

    print("Random position validation completed successfully.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run validator against a self-play game and random positions.")
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE, help="Path to nmm_engine4.py")
    parser.add_argument("--positions", type=Path, default=DEFAULT_POSITIONS, help="Path to positions.txt")
    parser.add_argument("--sample-count", type=int, default=20, help="How many random positions to test")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for sampling positions")
    parser.add_argument("--self-play-plies", type=int, default=120, help="Maximum plies to self-play")
    parser.add_argument("--self-play-time", type=float, default=0.1, help="Engine think time per move during self-play")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if not args.positions.exists():
        raise FileNotFoundError(f"Positions file not found: {args.positions}")

    if not args.engine.exists():
        raise FileNotFoundError(f"Engine not found: {args.engine}")

    engine = NMMGrandmasterEngine4()
    validator = StrictNMMValidator()
    validate_self_play(engine, validator, args.self_play_time, args.self_play_plies)
    validate_random_positions(engine, args.sample_count, args.positions, args.seed)

    print("\nAll validation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())