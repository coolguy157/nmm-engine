import os
import tempfile
import pickle

# Lightweight test for the opening book generator (deterministic, fast)
import opening_gen
import nmm_engine2
import tablebase

# Test config
MAX_PLY = 2
ENGINE_TARGET_DEPTH = 4
ENGINE_TIME_ALLOWED = 1.5

# --- Dummy single-process pool to avoid multiprocessing on Windows in tests ---
class DummyPool:
    def __init__(self, processes=None):
        pass

    def imap_unordered(self, func, states, chunksize=1):
        for s in states:
            yield func(s)

    def close(self):
        pass

    def join(self):
        pass


def run_test():
    print("Starting opening book test...")

    with tempfile.TemporaryDirectory() as td:
        save_path = os.path.join(td, "opening_test.pickle")
        bits_path = save_path + ".bits"

        # Monkeypatch the Pool to run deterministically in-process
        orig_pool = opening_gen.mp.Pool
        opening_gen.mp.Pool = DummyPool

        try:
            # Reduce drops to keep the state space small for the test
            opening_gen.START_W_DROPS = 3
            opening_gen.START_B_DROPS = 3

            # Run generator with small depth and controlled paths
            opening_gen.build_opening_book(max_ply=MAX_PLY, save_path=save_path, save_interval=1.0)

            # Basic assertions: checkpoint and bits file should exist
            if not os.path.exists(save_path):
                print("ERROR: Checkpoint file not created", save_path)
                return False

            if not os.path.exists(bits_path):
                print("ERROR: Bits file not created", bits_path)
                return False

            # Load checkpoint and verify structure
            with open(save_path, "rb") as f:
                data = pickle.load(f)

            ply = data.get("ply", None)
            frontier = data.get("frontier", None)

            if ply is None:
                print("ERROR: Checkpoint missing 'ply'")
                return False

            if frontier is None:
                print("ERROR: Checkpoint missing 'frontier'")
                return False

            if ply < 0 or not isinstance(frontier, list):
                print("ERROR: Invalid checkpoint contents")
                return False

            # Bits file should be non-empty
            if os.path.getsize(bits_path) == 0:
                print("ERROR: Bits file is empty")
                return False

            # Check that the engine agrees with at least one generated opening move.
            start = (0, 0, opening_gen.START_W_DROPS, opening_gen.START_B_DROPS, 0)
            children = opening_gen.generate_drop_moves(
                start[0], start[1], start[2], start[3], start[4]
            )

            engine = nmm_engine2.NMMGrandmasterEngine2()
            engine_score = engine.iterative_deepening(
                start[0],
                start[1],
                start[2],
                start[3],
                target_depth=ENGINE_TARGET_DEPTH,
                time_allowed=ENGINE_TIME_ALLOWED,
            )

            best = engine.best_root_move
            if best is None:
                print("ERROR: Engine did not return a best move")
                return False

            best_w, best_b = best[0], best[1]
            match = None
            for i, (nw, nb, nw_d, nb_d, nt) in enumerate(children):
                if nw == best_w and nb == best_b:
                    match = i
                    break

            if match is None:
                print("ERROR: Engine best move is not among the generated opening-book moves")
                print(f"Engine score: {engine_score}")
                print("Generated opening moves:")
                for i, (nw, nb, nw_d, nb_d, nt) in enumerate(children):
                    print(f"#{i}: W={nw:023b} B={nb:023b} (w_drops={nw_d}, b_drops={nb_d})")
                return False

            print(
                f"OK: Opening book test passed (ply={ply}, frontier={len(frontier)}, "
                f"engine_move=#{match}, score={engine_score})"
            )
            return True

        finally:
            # restore Pool
            opening_gen.mp.Pool = orig_pool


if __name__ == "__main__":
    ok = run_test()
    if not ok:
        raise SystemExit(1)
