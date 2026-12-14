import os
import json
import time
from collections import deque
import itertools

from discord_export import DiscordWebhookExporter

# ============================================================
# ===================== CONFIG ===============================
# ============================================================

MAX_TOTAL_PIECES = 6   # You control this
SAVE_PATH = "tb.bin"
META_PATH = "tb.meta"
SAVE_INTERVAL = 100    # seconds


# Results (2-bit encoding)
DRAW = 0
WIN  = 1
LOSS = 2
UNKNOWN = 3

# ============================================================
# BINOMIAL COEFFICIENTS
# ============================================================

MAX_N = 23

C = [[0]*(MAX_N+1) for _ in range(MAX_N+1)]

for n in range(MAX_N+1):
    C[n][0] = C[n][n] = 1
    for k in range(1, n):
        C[n][k] = C[n-1][k-1] + C[n-1][k]

# ---- YOU MUST PROVIDE THIS ----
MILLS_INDICES =[
    (0,1,2), (3,4,5), (8,9,10), (11,12,13), (14,15,16), (17,18,19), (20,21,22),
    (0,8,20), (3,9,17), (6,10,14), (15,18,21), (7,11,16), (5,12,19), (2,13,22),
    (0,3,6), (2,5,7), (14,17,20), (16,19,22)
]

NEIGHBORS_INDICES = {
    0:[1,3,8], 1:[0,2,4], 2:[1,5,13], 3:[0,4,6,9], 4:[1,3,5], 5:[2,4,7,12], 
    6:[3,7,10], 7:[5,6,11], 8:[0,9,20], 9:[3,8,10,17], 10:[6,9,14], 
    11:[7,12,16], 12:[5,11,13,19], 13:[2,12,22], 14:[10,15,17], 15:[14,16,18], 
    16:[11,15,19], 17:[9,14,18,20], 18:[15,17,19,21], 19:[12,16,18,22], 
    20:[8,17,21], 21:[18,20,22], 22:[13,19,21]
}

FULL_BOARD_MASK = (1 << 23) - 1

ALL_MILL_MASKS =[(1 << m[0]) | (1 << m[1]) | (1 << m[2]) for m in MILLS_INDICES]

MILL_MASKS_BY_POS = [[] for _ in range(23)]
for m_mask in ALL_MILL_MASKS:
    for i in range(23):
        if m_mask & (1 << i):
            MILL_MASKS_BY_POS[i].append(m_mask)

CENTRALITY_WEIGHTS = [len(MILL_MASKS_BY_POS[i]) for i in range(23)]  # 2, 2, 2, 3, 2, 3, 2, 2, 2, 3...

NEIGHBORS_MASKS = [0] * 23
for i in range(23):
    NEIGHBORS_MASKS[i] = sum(1 << n for n in NEIGHBORS_INDICES[i])

# --- utility: is a piece at `pos` in a mill on bitboard `bb` ---
def is_in_mill(bb, pos):
    for m_mask in MILL_MASKS_BY_POS[pos]:
        if (bb & m_mask) == m_mask:
            return True
    return False

# --- compute compact bucket offsets for combinatorial indexing ---
def compute_bucket_offsets(max_total, min_total=0):
    """Compute offsets for combinatorial buckets.

    Args:
        max_total: maximum total pieces (inclusive)
        min_total: minimum total pieces (inclusive)

    Returns:
        (offsets_dict, total_count)
    """
    offsets = {}
    offset = 0
    if min_total < 0:
        min_total = 0
    if max_total > 23:
        max_total = 23
    for total in range(min_total, max_total + 1):
        for w_count in range(0, total + 1):
            b_count = total - w_count
            w_size = C[23][w_count]
            b_size = C[23 - w_count][b_count]
            bucket_size = w_size * b_size
            offsets[(w_count, b_count)] = (offset, b_size)
            offset += bucket_size
    return offsets, offset
# ============================================================
# ===================== REQUIRED INPUT =======================
# ============================================================



# ---- YOU MUST PROVIDE THIS ----
# EXACT symmetry mapping from your solver (ONLY valid ones)
SYMMETRIES = [
    # identity is optional but recommended
    list(range(23)),
    [2, 1, 0, 5, 4, 3, 7, 6, 13, 12, 11, 10, 9, 8, 16, 15, 14, 19, 18, 17, 22, 21, 20]

    # fill with YOUR solver output
    # e.g.
    # [ ... 23 ints ... ],
]

# ============================================================
# ===================== BIT HELPERS ==========================
# ============================================================
def rank_combination(indices, n):
    """
    indices: sorted list of positions (e.g. [0,4,10])
    n: total universe size (23)
    """
    rank = 0
    k = len(indices)

    prev = -1
    for i in range(k):
        start = prev + 1
        for j in range(start, indices[i]):
            rank += C[n - j - 1][k - i - 1]
        prev = indices[i]

    return rank

def bb_to_indices(bb):
    out = []
    while bb:
        lsb = bb & -bb
        i = (lsb.bit_length() - 1)
        out.append(i)
        bb ^= lsb
    return out

def rank_position(w_bb, b_bb):
    """
    Returns compact index
    """
    w_idx = bb_to_indices(w_bb)
    w_idx.sort()
    w_count = len(w_idx)

    w_rank = rank_combination(w_idx, 23)

    # Build remaining squares
    occupied = set(w_idx)
    remaining = [i for i in range(23) if i not in occupied]

    b_idx_raw = bb_to_indices(b_bb)
    b_idx_raw.sort()

    # Map black indices into reduced space
    pos_map = {v:i for i,v in enumerate(remaining)}
    b_idx = [pos_map[x] for x in b_idx_raw]

    b_rank = rank_combination(b_idx, 23 - w_count)

    return (w_count, w_rank, b_rank)

def popcount(x):
    return x.bit_count()

def transform_bb(bb, mapping):
    out = 0
    for i in range(23):
        if bb & (1 << i):
            out |= (1 << mapping[i])
    return out

# ============================================================
# ===================== CANONICALIZATION =====================
# ============================================================

def canonicalize(w_bb, b_bb, turn):
    """
    Applies:
    1. Turn normalization
    2. Symmetry reduction
    """

    # ---- Turn normalization ----
    if turn == 1:
        w_bb, b_bb = b_bb, w_bb
        turn = 0

    best = None

    for sym in SYMMETRIES:
        tw = transform_bb(w_bb, sym)
        tb = transform_bb(b_bb, sym)

        key = (tw, tb)
        if best is None or key < best:
            best = key

    return best[0], best[1], 0

# ============================================================
# ===================== INDEXING =============================
# ============================================================

def position_to_index(w_bb, b_bb):
    """
    ⚠️ Replace this if you implement combinatorial indexing
    """
    # combinatorial indexing using rank_position to pack boards compactly
    w_count = popcount(w_bb)
    b_count = popcount(b_bb)

    # rank white and black within their buckets
    _, w_rank, b_rank = rank_position(w_bb, b_bb)

    # compute offset for this (w_count,b_count) bucket
    key = (w_count, b_count)
    if key not in BUCKET_OFFSETS:
        raise KeyError(f"Bucket offsets not computed for {key}")

    offset, b_size = BUCKET_OFFSETS[key]
    return offset + (w_rank * b_size) + b_rank

# ============================================================
# ===================== STORAGE ==============================
# ============================================================

class BitTable:
    def __init__(self, size):
        self.size = size
        needed = (size + 3) // 4
        if os.path.exists(SAVE_PATH):
            with open(SAVE_PATH, "rb") as f:
                data = bytearray(f.read())
                # print(f"Loaded existing table from {SAVE_PATH}, size={len(data)} bytes, expected entries={len(data)*4}, needed entries={size}")
            # ensure proper length
            if len(data) < needed:
                data.extend(b"\xff" * (needed - len(data)))
            elif len(data) > needed:
                data = data[:needed]

            # An all-zero table is invalid because zero encodes DRAW, not UNKNOWN.
            # This typically means a fresh table was mistakenly saved before seeding.
            if data and all(byte == 0 for byte in data):
                print(f"Warning: {SAVE_PATH} is all-zero; reinitializing table entries to UNKNOWN.")
                data = bytearray([0xFF] * needed)

            self.array = data
        else:
            # Fresh table must start as UNKNOWN (binary 11), not DRAW (binary 00).
            self.array = bytearray([0xFF] * needed)
            print(f"Initialized new table, size={needed} bytes, entries={size}")

    def get(self, idx):
        byte_i = idx // 4
        shift = (idx % 4) * 2
        return (self.array[byte_i] >> shift) & 0b11

    def set(self, idx, val):
        byte_i = idx // 4
        shift = (idx % 4) * 2
        self.array[byte_i] &= ~(0b11 << shift)
        self.array[byte_i] |= (val << shift)

    def save(self):
        with open(SAVE_PATH, "wb") as f:
            f.write(self.array)


_DISCORD_EXPORTER = DiscordWebhookExporter()


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def write_checkpoint_meta(**state):
    state.setdefault("saved_at", time.time())
    atomic_write_json(META_PATH, state)


def export_checkpoint_to_discord(file_paths, content, dry_run=False):
    return _DISCORD_EXPORTER.export_files(file_paths, message=content, dry_run=dry_run)

# ============================================================
# ===================== TERMINAL STATES ======================
# ============================================================

def is_terminal(w_bb, b_bb, turn):
    if popcount(w_bb) <= 2:
        return LOSS if turn == 0 else WIN
    if popcount(b_bb) <= 2:
        return WIN if turn == 0 else LOSS
    return None
    

# ============================================================
# ===================== MOVE GENERATION ======================
# ============================================================

def generate_moves(w_bb, b_bb, turn):
    """
    Generate forward children positions (nw, nb, next_turn).
    """
    if popcount(w_bb) <= 2 and popcount(b_bb) <= 2:
        return []
    moves = []
    # normalize: turn==0 means white to move (canonicalize produces turn 0)
    if turn == 0:
        my_bb, opp_bb = w_bb, b_bb
    else:
        my_bb, opp_bb = b_bb, w_bb

    is_hopping = (popcount(my_bb) == 3)
    empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

    my_pieces = my_bb
    while my_pieces:
        src = (my_pieces & -my_pieces).bit_length() - 1
        my_pieces &= my_pieces - 1

        valid_dst = empty_bb if is_hopping else (empty_bb & NEIGHBORS_MASKS[src])
        while valid_dst:
            dst = (valid_dst & -valid_dst).bit_length() - 1
            valid_dst &= valid_dst - 1

            new_my = (my_bb & ~(1 << src)) | (1 << dst)
            formed_mill = any((new_my & m) == m for m in MILL_MASKS_BY_POS[dst])

            if formed_mill:
                removable_mask = opp_bb
                safe_opp = 0
                for op in range(23):
                    if (opp_bb & (1 << op)) and is_in_mill(opp_bb, op):
                        safe_opp |= (1 << op)
                if removable_mask & ~safe_opp:
                    removable_mask &= ~safe_opp

                rem = removable_mask
                while rem:
                    opp_pos = (rem & -rem).bit_length() - 1
                    rem &= rem - 1
                    # construct child boards according to who moved
                    if turn == 0:
                        nw = new_my
                        nb = opp_bb & ~(1 << opp_pos)
                    else:
                        nb = new_my
                        nw = opp_bb & ~(1 << opp_pos)
                    moves.append((nw, nb, 1 - turn))
            else:
                if turn == 0:
                    nw = new_my
                    nb = opp_bb
                else:
                    nb = new_my
                    nw = opp_bb
                moves.append((nw, nb, 1 - turn))

    return moves

# ============================================================
# ===================== POSITION GENERATION ==================
# ============================================================

def generate_positions(max_total):
    for total in range(0, max_total + 1): # Start at 0
        for w_count in range(0, total + 1): # Start at 0, go up to total
            b_count = total - w_count

            for w_pos in itertools.combinations(range(23), w_count):
                w_bb = sum(1 << p for p in w_pos)

                remaining =[i for i in range(23) if not (w_bb & (1 << i))]
                for b_pos in itertools.combinations(remaining, b_count):
                    b_bb = sum(1 << p for p in b_pos)

                    yield w_bb, b_bb

# ============================================================
# ===================== RETROGRADE ===========================
# ============================================================
def generate_parents(w_bb, b_bb, turn):
    """
    Returns list of parent states:
    [(pw, pb, prev_turn), ...]
    """
    if popcount(w_bb) <= 2 and popcount(b_bb) <= 2:
        return[]
    parents = []

    # ------------------------------------------
    # Case 1: Previous move was NON-CAPTURE
    # ------------------------------------------
    prev_turn = 1 - turn

    if prev_turn == 0:
        mover_bb = w_bb
        opp_bb = b_bb
    else:
        mover_bb = b_bb
        opp_bb = w_bb

    # For each piece of mover, try reverse moves
    pieces = bb_to_indices(mover_bb)

    for dst in pieces:
        # Remove piece from dst
        for src in range(23):

            if src == dst:
                continue

            # must be empty in current position
            if (w_bb | b_bb) & (1 << src):
                continue

            # check legality: was src → dst valid forward move?
            # YOU MUST MATCH YOUR MOVE RULES HERE

            # --- adjacency or hopping ---
            is_hopping = (popcount(mover_bb) == 3)

            if not is_hopping:
                if src not in NEIGHBORS_INDICES[dst]:
                    continue

            # reconstruct parent mover bb
            prev_mover = (mover_bb & ~(1 << dst)) | (1 << src)

            # ensure no mill was formed (otherwise it would be capture case)
            formed_mill = is_in_mill(mover_bb, dst)

            if formed_mill:
                continue  # handled in capture case

            if prev_turn == 0:
                parents.append((prev_mover, opp_bb, prev_turn))
            else:
                parents.append((opp_bb, prev_mover, prev_turn))

    # ------------------------------------------
    # Case 2: Previous move WAS a CAPTURE
    # ------------------------------------------

    for restored_pos in range(23):

        # must be empty now
        if (w_bb | b_bb) & (1 << restored_pos):
            continue

        # restore opponent piece
        if prev_turn == 0:
            new_b = b_bb | (1 << restored_pos)
            new_w = w_bb
        else:
            new_w = w_bb | (1 << restored_pos)
            new_b = b_bb

        mover_bb2 = new_w if prev_turn == 0 else new_b
        opp_bb2   = new_b if prev_turn == 0 else new_w

        # now reverse the movement like before
        pieces = bb_to_indices(mover_bb2)

        for dst in pieces:
            for src in range(23):

                if src == dst:
                    continue

                if (new_w | new_b) & (1 << src):
                    continue

                is_hopping = (popcount(mover_bb2) == 3)

                if not is_hopping:
                    if src not in NEIGHBORS_INDICES[dst]:
                        continue

                prev_mover = (mover_bb2 & ~(1 << dst)) | (1 << src)

                # IMPORTANT: this move MUST have formed a mill
                if not is_in_mill(mover_bb2, dst):
                    continue

                # Capture legality: in the forward position (after move, before capture),
                # a mill piece can be captured only if all opponent pieces are in mills.
                if opp_bb2 & (1 << restored_pos):
                    restored_in_mill = is_in_mill(opp_bb2, restored_pos)
                    if restored_in_mill:
                        has_non_mill_opp = False
                        temp = opp_bb2
                        while temp:
                            p = (temp & -temp).bit_length() - 1
                            if not is_in_mill(opp_bb2, p):
                                has_non_mill_opp = True
                                break
                            temp &= temp - 1
                        if has_non_mill_opp:
                            continue

                if prev_turn == 0:
                    parents.append((prev_mover, opp_bb2, prev_turn))
                else:
                    parents.append((opp_bb2, prev_mover, prev_turn))

    return parents

def build_tablebase():
    global table, BUCKET_OFFSETS

    # Ensure BUCKET_OFFSETS and module-level `table` exist when run as __main__
    if 'BUCKET_OFFSETS' not in globals():
        try:
            BUCKET_OFFSETS, total_size = compute_bucket_offsets(MAX_TOTAL_PIECES, min_total=0)
            table = BitTable(total_size)
        except Exception as e:
            print("Warning: failed to compute BUCKET_OFFSETS at runtime:", e)
            BUCKET_OFFSETS = {}
            table = BitTable(1)

    print("Initializing tablebase retrograde (using module-level table)")
    queue = deque()
    last_save = time.time()
    started_at = time.time()
    seeded = 0
    processed = 0

    def save_and_export(phase):
        checkpoint_state = {
            "phase": phase,
            "seeded": seeded,
            "processed": processed,
            "queue": len(queue),
            "max_total_pieces": MAX_TOTAL_PIECES,
            "table_size": table.size,
            "elapsed_seconds": round(time.time() - started_at, 3),
        }
        write_checkpoint_meta(**checkpoint_state)
        table.save()
        export_checkpoint_to_discord(
            [SAVE_PATH, META_PATH],
            content=(
                f"Tablebase checkpoint | phase={phase} | seeded={seeded} | "
                f"processed={processed} | queue={len(queue)} | elapsed={checkpoint_state['elapsed_seconds']}s"
            ),
        )

    print("Seeding terminal states...")

    for w_bb, b_bb in generate_positions(MAX_TOTAL_PIECES):
        for turn in (0, 1):

            cw, cb, ct = canonicalize(w_bb, b_bb, turn)
            idx = position_to_index(cw, cb)

            if table.get(idx) != UNKNOWN:
                continue

            term = is_terminal(cw, cb, ct)
            if term is not None:
                table.set(idx, term)
                queue.append((cw, cb, ct))
                seeded += 1
            else:
                # If a player has no legal moves, they have lost
                if len(generate_moves(cw, cb, ct)) == 0:
                    table.set(idx, LOSS)
                    queue.append((cw, cb, ct))
                    seeded += 1

        if time.time() - last_save > SAVE_INTERVAL:
            save_and_export("seeding")
            print(f"Seeding progress: seeded={seeded} queue={len(queue)}")
            last_save = time.time()

    print("Starting retrograde...")

    while queue:
        w_bb, b_bb, turn = queue.popleft()
        processed += 1
        idx = position_to_index(w_bb, b_bb)
        result = table.get(idx)

        # ---- YOU MUST PROVIDE REVERSE MOVE GENERATION ----
        parents = generate_parents(w_bb, b_bb, turn)

        for pw, pb, pt in parents:
            # Prevent out-of-bounds lookups for partial endgames
            if popcount(pw) + popcount(pb) > MAX_TOTAL_PIECES:
                continue
            cw, cb, ct = canonicalize(pw, pb, pt)
            p_idx = position_to_index(cw, cb)

            if table.get(p_idx) != UNKNOWN:
                continue

            # LOSS child → WIN parent
            if result == LOSS:
                table.set(p_idx, WIN)
                queue.append((cw, cb, ct))
                continue

            # Check if all children are WIN
            all_win = True
            children = generate_moves(cw, cb, ct)

            for nw, nb, nt in children:
                cnw, cnb, cnt = canonicalize(nw, nb, nt)
                c_idx = position_to_index(cnw, cnb)

                if table.get(c_idx) != WIN:
                    all_win = False
                    break

            if all_win:
                table.set(p_idx, LOSS)
                queue.append((cw, cb, ct))

        # periodic save
        if time.time() - last_save > SAVE_INTERVAL:
            save_and_export("retrograde")
            print("Checkpoint saved...")
            last_save = time.time()

    print("Finalizing draws...")

    # Remaining UNKNOWN → DRAW
    for i in range(len(table.array)):
        byte = table.array[i]
        for j in range(4):
            val = (byte >> (j*2)) & 0b11
            if val == UNKNOWN:
                table.array[i] &= ~(0b11 << (j*2))
                table.array[i] |= (DRAW << (j*2))

    save_and_export("final")
    print("Done.")


# ============================================================
# MODULE INITIALIZATION
# ============================================================

# This MUST be min_total=0 to match the builder!
try:
    BUCKET_OFFSETS, total_size = compute_bucket_offsets(MAX_TOTAL_PIECES, min_total=0)
    # allocate table object (will load existing SAVE_PATH if present)
    table = BitTable(total_size)
except Exception as e:
    print("Warning: module-level bucket initialization failed:", e)
    BUCKET_OFFSETS = {}
    total_size = 1
    table = BitTable(1)


# ALWAYS put the main execution block at the absolute bottom
# so that the module is fully initialized before the builder runs.
if __name__ == "__main__":
    print("Tablebase builder starting")
    build_tablebase()