import os
import opening_gen
import nmm_engine2

# DummyPool to avoid multiprocessing on Windows
class DummyPool:
    def __init__(self, processes=None):
        pass
    def imap_unordered(self, func, states, chunksize=1):
        for s in states:
            yield func(s)
    def close(self): pass
    def join(self): pass


def bitboards_to_str(w_bb, b_bb):
    return "".join(['W' if w_bb & (1 << i) else 'B' if b_bb & (1 << i) else 'x' for i in range(23)])


def main():
    # keep book small
    opening_gen.START_W_DROPS = 3
    opening_gen.START_B_DROPS = 3
    MAX_PLY = 2
    save_path = "opening_book_test.pickle"

    # monkeypatch Pool
    orig_pool = opening_gen.mp.Pool
    opening_gen.mp.Pool = DummyPool

    try:
        print("Building small opening book test (may overwrite opening_book_test.pickle)...")
        opening_gen.build_opening_book(max_ply=MAX_PLY, save_path=save_path, save_interval=1.0)

        # starting state
        start = (0, 0, opening_gen.START_W_DROPS, opening_gen.START_B_DROPS, 0)
        children = opening_gen.generate_drop_moves(start[0], start[1], start[2], start[3], start[4])

        print(f"Generated {len(children)} opening moves from start")

        engine = nmm_engine2.NMMGrandmasterEngine2()
        # engine expects root_my, root_opp, my_drops, opp_drops (my side is side to move)
        root_my = 0
        root_opp = 0
        my_drops = opening_gen.START_W_DROPS
        opp_drops = opening_gen.START_B_DROPS

        print("Running engine iterative deepening (short)...")
        score = engine.iterative_deepening(root_my, root_opp, my_drops, opp_drops, target_depth=4, time_allowed=1.5)

        best = engine.best_root_move
        if best is None:
            print("Engine did not return a best move")
            return

        best_w, best_b = best[0], best[1]
        print("Engine best move board:", bitboards_to_str(best_w, best_b))
        print("Engine score:", score)

        # check if engine's result is in children
        match = None
        for i, (nw, nb, nw_d, nb_d, nt) in enumerate(children):
            if nw == best_w and nb == best_b:
                match = i
                break

        if match is not None:
            print(f"✅ Engine's best move matches opening-book move #{match}")
        else:
            print("❌ Engine's best move NOT found among opening-book moves")
            print("Listing opening-book moves (as bitboard strings):")
            for i, (nw, nb, nw_d, nb_d, nt) in enumerate(children):
                print(f"#{i}: {bitboards_to_str(nw, nb)} (w_drops={nw_d}, b_drops={nb_d})")

    finally:
        opening_gen.mp.Pool = orig_pool

if __name__ == '__main__':
    main()
