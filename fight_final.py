import argparse
import concurrent.futures
import multiprocessing
import os
from collections import defaultdict

from nmm_engine3 import NMMGrandmasterEngine3 as Engine3, popcount, str_to_bitboards
from nmm_engine4 import NMMGrandmasterEngine4 as Engine4, create_shared_tt_state


MAX_PLIES = 50


def load_positions(filename="positions.txt"):
    if not os.path.exists(filename):
        return []
    with open(filename, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if len(line.strip()) == 23]


def simulate_match(engine_white, engine_black, name_white, name_black, start_board, time_per_move=1.0, depth=10):
    w_bb, b_bb = str_to_bitboards(start_board)
    history = defaultdict(int)

    for _ in range(MAX_PLIES):
        engine_white.iterative_deepening(w_bb, b_bb, 0, 0, depth, time_per_move)
        if engine_white.best_root_move is None:
            return name_black
        w_bb, b_bb = engine_white.best_root_move[0], engine_white.best_root_move[1]

        history[(w_bb, b_bb)] += 1
        if history[(w_bb, b_bb)] >= 3:
            return "Draw"
        if popcount(b_bb) <= 2:
            return name_white

        engine_black.iterative_deepening(b_bb, w_bb, 0, 0, depth, time_per_move)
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
    board, white_name, black_name, time_per_move, depth, pos_idx, game_idx, tt_state = args

    e_white = Engine3() if white_name == "E3" else Engine4(tt_state=tt_state)
    e_black = Engine3() if black_name == "E3" else Engine4(tt_state=tt_state)

    winner = simulate_match(
        e_white,
        e_black,
        white_name,
        black_name,
        board,
        time_per_move=time_per_move,
        depth=depth,
    )
    return {
        "pos_idx": pos_idx,
        "game_idx": game_idx,
        "winner": winner,
        "board": board,
    }


def score_game(winner, white_name, black_name):
    e3 = 0.0
    e4 = 0.0

    if winner == "Draw":
        return 0.5, 0.5

    if winner == white_name:
        if white_name == "E3":
            e3 += 1.0
        else:
            e4 += 1.0
    elif winner == black_name:
        if black_name == "E3":
            e3 += 1.0
        else:
            e4 += 1.0

    return e3, e4


def run_tournament(positions_file, time_per_move, depth, workers):
    positions = load_positions(positions_file)
    if not positions:
        print(f"No positions found in {positions_file}")
        return

    tasks = []
    shared_tt_state = create_shared_tt_state()
    for i, board in enumerate(positions):
        tasks.append((board, "E3", "E4", time_per_move, depth, i, 1, shared_tt_state))
        tasks.append((board, "E4", "E3", time_per_move, depth, i, 2, shared_tt_state))

    if workers <= 0:
        workers = max(1, (os.cpu_count() or 2) - 1)

    per_pos_results = defaultdict(dict)
    total_e3 = 0.0
    total_e4 = 0.0
    diff_count = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(match_worker, t) for t in tasks]

        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            pos_idx = res["pos_idx"]
            per_pos_results[pos_idx][res["game_idx"]] = res

            if len(per_pos_results[pos_idx]) != 2:
                continue

            g1 = per_pos_results[pos_idx][1]
            g2 = per_pos_results[pos_idx][2]

            e3_g1, e4_g1 = score_game(g1["winner"], "E3", "E4")
            e3_g2, e4_g2 = score_game(g2["winner"], "E4", "E3")

            pos_e3 = e3_g1 + e3_g2
            pos_e4 = e4_g1 + e4_g2

            total_e3 += pos_e3
            total_e4 += pos_e4

            if pos_e3 != pos_e4:
                diff_count += 1
                print(
                    f"DIFF Pos {pos_idx} [{g1['board']}]: E3 {pos_e3:.1f} - {pos_e4:.1f} E4 | "
                    f"G1(E3=W): {g1['winner']}, G2(E4=W): {g2['winner']}"
                )

    print(f"Done. Compared {len(positions)} positions ({len(tasks)} games).")
    print(f"Differences found: {diff_count}")
    print(f"Total score: E3 {total_e3:.1f} - {total_e4:.1f} E4")


def parse_args():
    parser = argparse.ArgumentParser(description="Compare nmm_engine3 vs nmm_engine4 and print only differences.")
    parser.add_argument("--positions", default="positions.txt", help="Path to positions file")
    parser.add_argument("--time", type=float, default=0.5, help="Time per move in seconds")
    parser.add_argument("--depth", type=int, default=10, help="Search depth target")
    parser.add_argument("--workers", type=int, default=8, help="Process worker count (<=0 means auto)")
    return parser.parse_args()


def main():
    args = parse_args()
    run_tournament(
        positions_file=args.positions,
        time_per_move=args.time,
        depth=args.depth,
        workers=args.workers,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
