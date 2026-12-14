import random
import time

import tablebase
from nmm_engine2 import NMMGrandmasterEngine2, popcount

SAMPLE_SECONDS = 30.0
ENGINE_TIME_PER_SAMPLE = 0.20
MAX_PIECES = tablebase.MAX_TOTAL_PIECES


def random_position(max_pieces=MAX_PIECES):
    total = random.randint(2, max_pieces)
    w_count = random.randint(1, total - 1)
    b_count = total - w_count

    squares = list(range(23))
    random.shuffle(squares)

    w = squares[:w_count]
    b = squares[w_count:w_count + b_count]

    w_bb = sum(1 << x for x in w)
    b_bb = sum(1 << x for x in b)
    turn = random.randint(0, 1)
    return w_bb, b_bb, turn


def engine_score_for_position(w_bb, b_bb, turn):
    if turn == 0:
        root_my, root_opp = w_bb, b_bb
    else:
        root_my, root_opp = b_bb, w_bb

    engine = NMMGrandmasterEngine2()
    engine.nodes_visited = 0
    engine.positions_evaluated = 0
    score = engine.iterative_deepening(
        root_my,
        root_opp,
        0,
        0,
        target_depth=6,
        time_allowed=ENGINE_TIME_PER_SAMPLE,
    )
    return score, engine.best_root_move


def main():
    random.seed(0)
    deadline = time.time() + SAMPLE_SECONDS

    sampled = 0
    known = 0
    agree = 0
    forced_win_agree = 0
    forced_loss_agree = 0
    mismatches = []
    uncertain = 0

    print(f"Starting tablebase/engine sampling for {SAMPLE_SECONDS:.0f}s...")

    while time.time() < deadline:
        w_bb, b_bb, turn = random_position()
        cw, cb, ct = tablebase.canonicalize(w_bb, b_bb, turn)
        idx = tablebase.position_to_index(cw, cb)
        tb_result = tablebase.table.get(idx)

        sampled += 1

        # Only compare positions the loaded tablebase actually knows about.
        if tb_result == tablebase.UNKNOWN:
            continue

        known += 1
        score, best_move = engine_score_for_position(w_bb, b_bb, turn)

        if tb_result == tablebase.WIN:
            if score > 90000:
                agree += 1
                forced_win_agree += 1
            else:
                mismatches.append((w_bb, b_bb, turn, tb_result, score, best_move))
        elif tb_result == tablebase.LOSS:
            if score < -90000:
                agree += 1
                forced_loss_agree += 1
            else:
                mismatches.append((w_bb, b_bb, turn, tb_result, score, best_move))
        else:
            uncertain += 1
            if abs(score) > 90000:
                agree += 1
            else:
                mismatches.append((w_bb, b_bb, turn, tb_result, score, best_move))

        if len(mismatches) >= 5:
            break

    print("\nValidation summary")
    print(f"sampled_positions={sampled}")
    print(f"known_tablebase_positions={known}")
    print(f"engine_agreements={agree}")
    print(f"forced_win_agreements={forced_win_agree}")
    print(f"forced_loss_agreements={forced_loss_agree}")
    print(f"uncertain_scores={uncertain}")

    if mismatches:
        print("\nMismatches (up to 5):")
        for item in mismatches:
            print(item)
        raise SystemExit(1)

    print("\n✅ Sampling validation passed")


if __name__ == "__main__":
    main()
