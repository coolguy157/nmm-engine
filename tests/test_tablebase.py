import random
import time
import os

# ============================================================
# CONFIG
# ============================================================

NUM_SAMPLES = 769_4283
CHECK_SYMMETRY = True
CHECK_INDEX = True

# ============================================================
# IMPORT FROM YOUR ENGINE
# ============================================================

# You must import these:
from tablebase import (
    table,
    canonicalize,
    generate_moves,
    generate_parents,
    is_terminal,
    position_to_index,
    transform_bb,
    SYMMETRIES,
    SAVE_PATH,
    WIN,
    LOSS,
    DRAW,
)

HAS_TABLE_DATA = os.path.exists(SAVE_PATH)

# ============================================================
# HELPERS
# ============================================================

def get_result(w_bb, b_bb, turn):
    if not HAS_TABLE_DATA:
        return None
    cw, cb, ct = canonicalize(w_bb, b_bb, turn)
    idx = position_to_index(cw, cb)
    return table.get(idx)


def random_position(max_pieces=6):
    total = random.randint(2, max_pieces)
    w_count = random.randint(1, total - 1)
    b_count = total - w_count

    positions = list(range(23))
    random.shuffle(positions)

    w = positions[:w_count]
    b = positions[w_count:w_count + b_count]

    w_bb = sum(1 << x for x in w)
    b_bb = sum(1 << x for x in b)

    turn = random.randint(0, 1)
    return w_bb, b_bb, turn


# ============================================================
# VALIDATION CORE
# ============================================================

def validate_position(w_bb, b_bb, turn):

    # canonical
    cw, cb, ct = canonicalize(w_bb, b_bb, turn)
    idx = position_to_index(cw, cb)
    result = table.get(idx) if HAS_TABLE_DATA else None

    # --------------------------------------------------------
    # 1. Terminal correctness
    # --------------------------------------------------------
    term = is_terminal(cw, cb, ct)
    if HAS_TABLE_DATA and term is not None:
        if result != term:
            return False, "Terminal mismatch"

    # --------------------------------------------------------
    # 2. Move consistency
    # --------------------------------------------------------
    children = generate_moves(cw, cb, ct)

    if not children:
        if HAS_TABLE_DATA and result != LOSS:
            return False, "No-move state not LOSS"
        return True, ""

    child_results = []
    if HAS_TABLE_DATA:
        for nw, nb, nt in children:
            cr = get_result(nw, nb, nt)
            child_results.append(cr)

    # --------------------------------------------------------
    # 3. Retrograde rules
    # --------------------------------------------------------
    if HAS_TABLE_DATA:
        if result == WIN:
            if LOSS not in child_results:
                return False, "WIN without losing child"

        elif result == LOSS:
            if any(r != WIN for r in child_results):
                return False, "LOSS with non-WIN child"

        elif result == DRAW:
            # DRAW = not forced win or loss
            if (LOSS not in child_results) and all(r == WIN for r in child_results):
                return False, "DRAW inconsistency"

    # --------------------------------------------------------
    # 4. Parent consistency (VERY IMPORTANT)
    # --------------------------------------------------------
    parents = generate_parents(cw, cb, ct)

    for pw, pb, pt in parents:
        pcw, pcb, pct = canonicalize(pw, pb, pt)
        p_children = generate_moves(pcw, pcb, pct)

        found = False
        for nw, nb, nt in p_children:
            cnw, cnb, cnt = canonicalize(nw, nb, nt)
            if cnw == cw and cnb == cb and cnt == ct:
                found = True
                break

        if not found:
            return False, "Parent does not reproduce child"

    # --------------------------------------------------------
    # 5. Symmetry consistency
    # --------------------------------------------------------
    if CHECK_SYMMETRY and HAS_TABLE_DATA:
        base = result
        for sym in SYMMETRIES:
            tw = transform_bb(w_bb, sym)
            tb = transform_bb(b_bb, sym)

            r2 = get_result(tw, tb, turn)
            if r2 != base:
                return False, "Symmetry mismatch"

    return True, ""


# ============================================================
# INDEX VALIDATION
# ============================================================

def test_indexing(samples=100000):
    print("Testing indexing...")

    seen = {}

    for _ in range(samples):
        w_bb, b_bb, turn = random_position()
        cw, cb, ct = canonicalize(w_bb, b_bb, turn)

        idx = position_to_index(cw, cb)

        # duplicate samples are expected; only fail if two distinct canonical states
        # map to the same compact index.
        if idx in seen and seen[idx] != (cw, cb):
            print("❌ Index collision detected")
            print("Existing:", seen[idx], "New:", (cw, cb), "Idx:", idx)
            return False

        seen[idx] = (cw, cb)

    print("✅ No collisions detected")
    return True


# ============================================================
# MAIN VALIDATION LOOP
# ============================================================

def run_validation():

    print("Starting validation...")
    if not HAS_TABLE_DATA:
        print("Note: tb.bin not found, running structural validation only (no solved-result checks).")
    start = time.time()

    if CHECK_INDEX:
        if not test_indexing():
            return

    checked = 0

    for i in range(NUM_SAMPLES):
        w_bb, b_bb, turn = random_position()

        ok, msg = validate_position(w_bb, b_bb, turn)

        if not ok:
            print("\n❌ VALIDATION FAILURE")
            print("Position:", w_bb, b_bb, turn)
            print("Reason:", msg)

            # deep debug dump
            cw, cb, ct = canonicalize(w_bb, b_bb, turn)
            print("Canonical:", cw, cb, ct)
            print("Result:", get_result(w_bb, b_bb, turn))

            children = generate_moves(cw, cb, ct)
            print("Children:", len(children))

            return

        checked += 1

        if checked % 10000 == 0:
            print(f"Checked {checked}...")

    elapsed = time.time() - start
    print(f"\n✅ Validation passed ({checked} positions in {elapsed:.2f}s)")


if __name__ == "__main__":
    run_validation()