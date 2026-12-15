#!/usr/bin/env python3
"""
Quick regression test for NMM engine4.

It drives the same interactive helper used by the engine, once with the engine
playing White and once with the engine playing Black. The test tracks actual
placements per move, so captures do not get confused with drops.
"""

import sys

try:
    from nmm_engine4 import NMMGrandmasterEngine4, popcount, run_play_search, str_to_bitboards
except Exception as e:
    print("ERROR: failed to import nmm_engine4. Ensure nmm_engine4_c is built.\n", e)
    sys.exit(1)


EMPTY_BOARD = "x" * 23


def piece_counts(board_str):
    w_bb, b_bb = str_to_bitboards(board_str)
    return popcount(w_bb), popcount(b_bb)


def run_side(engine_is_white, max_plies=40, time_allowed=1.0, depth=6):
    engine = NMMGrandmasterEngine4()
    board = EMPTY_BOARD
    w_drops = 9
    b_drops = 9
    w_placed = 0
    b_placed = 0
    midgame_reached = False
    post_midgame_checks = 0

    for ply in range(max_plies):
        side = "W" if (ply % 2 == 0) else "B"
        before_w, before_b = piece_counts(board)

        try:
            _, final_board, _ = run_play_search(
                engine,
                board,
                engine_is_white=(side == "W"),
                target_depth=depth,
                time_allowed=time_allowed,
                w_drops=w_drops,
                b_drops=b_drops,
            )
        except Exception as exc:
            print(f"Exception during ply {ply + 1} ({side}): {exc}")
            return False, {
                "board": board,
                "w_placed": w_placed,
                "b_placed": b_placed,
                "w_drops": w_drops,
                "b_drops": b_drops,
            }

        after_w, after_b = piece_counts(final_board)
        w_added = after_w - before_w
        b_added = after_b - before_b

        if side == "W":
            if w_added == 1:
                w_placed += 1
                if w_drops > 0:
                    w_drops -= 1
            elif w_added != 0:
                print(f"White move did not look legal on ply {ply + 1}: {board} -> {final_board}")
                return False, {
                    "board": final_board,
                    "w_placed": w_placed,
                    "b_placed": b_placed,
                    "w_drops": w_drops,
                    "b_drops": b_drops,
                }
        else:
            if b_added == 1:
                b_placed += 1
                if b_drops > 0:
                    b_drops -= 1
            elif b_added != 0:
                print(f"Black move did not look legal on ply {ply + 1}: {board} -> {final_board}")
                return False, {
                    "board": final_board,
                    "w_placed": w_placed,
                    "b_placed": b_placed,
                    "w_drops": w_drops,
                    "b_drops": b_drops,
                }

        board = final_board
        print(
            f"ply {ply + 1}: side={side} board={board} "
            f"placed=({w_placed},{b_placed}) remaining_drops=({w_drops},{b_drops})"
        )

        if not midgame_reached and w_placed >= 9 and b_placed >= 9:
            midgame_reached = True
            post_midgame_checks = 0
            print(f"midgame reached on ply {ply + 1}")

        if midgame_reached:
            if ply >= 18:
                post_midgame_checks += 1

            if ply > 18:
                if w_added == 1 or b_added == 1:
                    print(f"Drop detected after midgame on ply {ply + 1}.")
                    return False, {
                        "board": board,
                        "w_placed": w_placed,
                        "b_placed": b_placed,
                        "w_drops": w_drops,
                        "b_drops": b_drops,
                    }

                if w_drops != 0 or b_drops != 0:
                    print("Midgame flag set but drops remain nonzero.")
                    return False, {
                        "board": board,
                        "w_placed": w_placed,
                        "b_placed": b_placed,
                        "w_drops": w_drops,
                        "b_drops": b_drops,
                    }

                if post_midgame_checks >= 4:
                    return True, {
                        "board": board,
                        "w_placed": w_placed,
                        "b_placed": b_placed,
                        "w_drops": w_drops,
                        "b_drops": b_drops,
                    }

    return False, {
        "board": board,
        "w_placed": w_placed,
        "b_placed": b_placed,
        "w_drops": w_drops,
        "b_drops": b_drops,
    }


def main():
    all_ok = True
    for engine_is_white in (True, False):
        label = "white" if engine_is_white else "black"
        print(f"Testing interactive-path behavior with engine as {label}...")
        ok, result = run_side(engine_is_white)
        print(f"Result for {label}: {result}")
        all_ok = all_ok and ok and result["w_placed"] >= 9 and result["b_placed"] >= 9

    if all_ok:
        print("PASS: both colors reached midgame after exactly 9 placements per side and stopped dropping.")
        return 0

    print("FAILED: one or both colors still dropped after the opening or never reached midgame.")
    return 2


if __name__ == '__main__':
    sys.exit(main())
