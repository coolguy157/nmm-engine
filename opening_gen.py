import os
import time
import pickle
from collections import deque
import tablebase
import nmm_engine2
from discord_export import DiscordWebhookExporter
import multiprocessing as mp
import math

# Configuration
MAX_PLY = 6               # how many plies to expand (each ply = one side move)
SAVE_PATH = "opening_book.pickle"
META_PATH = "opening_book.meta"
SAVE_INTERVAL = 5.0       # seconds
EXPORT_INTERVAL = 3 * 60 * 60

# Optional engine-guided mode: evaluates each child with a deep search and keeps
# only the strongest candidate moves for the next frontier.
ENGINE_GUIDED_DEFAULT = False
ENGINE_TARGET_DEPTH = 4
ENGINE_TIME_ALLOWED = 1.5
ENGINE_KEEP_TOP_MOVES = 1

# Initial drop counts for standard Nine Men's Morris
START_W_DROPS = 9
START_B_DROPS = 9

_ENGINE_SCORE_CACHE = {}
_DISCORD_EXPORTER = DiscordWebhookExporter()

# --- Helpers ---

def canonicalize_with_drops(w_bb, b_bb, turn, w_drops, b_drops):
    """Return canonical (w_bb, b_bb, w_drops, b_drops) with turn normalized to white (0).
    We normalize by swapping colors if necessary, then apply symmetries (from tablebase.SYMMETRIES)
    and pick lexicographically smallest transformed pair.
    """
    if turn == 1:
        w_bb, b_bb = b_bb, w_bb
        w_drops, b_drops = b_drops, w_drops
        turn = 0

    best = None
    for sym in tablebase.SYMMETRIES:
        tw = tablebase.transform_bb(w_bb, sym)
        tb = tablebase.transform_bb(b_bb, sym)
        key = (tw, tb)
        if best is None or key < best:
            best = key
    # canonical turn is always 0 here
    return best[0], best[1], w_drops, b_drops


def generate_drop_moves(w_bb, b_bb, w_drops, b_drops, turn):
    """Generate drop moves for the player to move. Returns list of (nw, nb, nw_drops, nb_drops, next_turn).
    Uses tablebase helpers for mills and masks."""
    moves = []
    if turn == 0:
        my_bb = w_bb
        opp_bb = b_bb
        my_drops = w_drops
    else:
        my_bb = b_bb
        opp_bb = w_bb
        my_drops = b_drops

    if my_drops <= 0:
        return moves

    empty_bb = tablebase.FULL_BOARD_MASK & ~(w_bb | b_bb)
    empty_spots = empty_bb

    while empty_spots:
        dst = (empty_spots & -empty_spots).bit_length() - 1
        empty_spots &= empty_spots - 1

        new_my = my_bb | (1 << dst)
        formed_mill = False
        for m_mask in tablebase.MILL_MASKS_BY_POS[dst]:
            if (new_my & m_mask) == m_mask:
                formed_mill = True
                break

        if formed_mill:
            removable_mask = 0
            for opp_pos in range(23):
                if (opp_bb & (1 << opp_pos)) and not tablebase.is_in_mill(opp_bb, opp_pos):
                    removable_mask |= (1 << opp_pos)
            if removable_mask == 0:
                removable_mask = opp_bb

            rem = removable_mask
            while rem:
                opp_pos = (rem & -rem).bit_length() - 1
                rem &= rem - 1
                if turn == 0:
                    nw = new_my
                    nb = opp_bb & ~(1 << opp_pos)
                    nw_d = w_drops - 1
                    nb_d = b_drops
                else:
                    nb = new_my
                    nw = opp_bb & ~(1 << opp_pos)
                    nw_d = w_drops
                    nb_d = b_drops - 1

                moves.append((nw, nb, nw_d, nb_d, 1 - turn))
        else:
            if turn == 0:
                nw = new_my
                nb = opp_bb
                nw_d = w_drops - 1
                nb_d = b_drops
            else:
                nb = new_my
                nw = opp_bb
                nw_d = w_drops
                nb_d = b_drops - 1

            moves.append((nw, nb, nw_d, nb_d, 1 - turn))

    return moves


def atomic_save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def write_meta(path, **fields):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for key, value in fields.items():
            f.write(f"{key}={value}\n")
    os.replace(tmp, path)


def load_checkpoint(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def score_state_with_engine(engine, w_bb, b_bb, turn, w_drops, b_drops, target_depth, time_allowed):
    cw, cb, cd_wd, cd_bd = canonicalize_with_drops(w_bb, b_bb, turn, w_drops, b_drops)
    cache_key = (cw, cb, cd_wd, cd_bd, target_depth, round(time_allowed, 3))
    cached = _ENGINE_SCORE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    score = engine.iterative_deepening(
        cw,
        cb,
        cd_wd,
        cd_bd,
        target_depth=target_depth,
        time_allowed=time_allowed,
    )
    _ENGINE_SCORE_CACHE[cache_key] = score
    return score


def worker_func(state):
    """Module-level worker used by multiprocessing pool."""
    w_bb, b_bb, w_drops, b_drops, turn = state
    if (turn == 0 and w_drops > 0) or (turn == 1 and b_drops > 0):
        return generate_drop_moves(w_bb, b_bb, w_drops, b_drops, turn)
    else:
        children_raw = tablebase.generate_moves(w_bb, b_bb, turn)
        return [(nw, nb, w_drops, b_drops, nt) for (nw, nb, nt) in children_raw]


class VisitedBitSet:
    """Sparse on-disk bitset for exact visited state tracking."""

    CHUNK_BYTES = 1 << 16  # 64 KiB per chunk keeps the bitmap sparse-friendly.

    def __init__(self, size, path):
        self.size = size
        self.path = path
        self.chunk_bits = self.CHUNK_BYTES * 8
        self.chunks = {}
        if os.path.exists(path):
            with open(path, "rb") as f:
                try:
                    data = pickle.load(f)
                except Exception:
                    f.seek(0)
                    data = f.read()

            if isinstance(data, dict) and "chunks" in data:
                self.chunk_bits = int(data.get("chunk_bits", self.chunk_bits))
                raw_chunks = data.get("chunks", {})
                for key, chunk in raw_chunks.items():
                    if isinstance(chunk, bytes):
                        chunk = bytearray(chunk)
                    elif not isinstance(chunk, bytearray):
                        chunk = bytearray(chunk)
                    if len(chunk) < self.CHUNK_BYTES:
                        chunk.extend(b"\x00" * (self.CHUNK_BYTES - len(chunk)))
                    elif len(chunk) > self.CHUNK_BYTES:
                        chunk = chunk[:self.CHUNK_BYTES]
                    self.chunks[int(key)] = chunk
            else:
                if isinstance(data, bytes):
                    data = bytearray(data)
                elif not isinstance(data, bytearray):
                    data = bytearray(data)
                for offset in range(0, len(data), self.CHUNK_BYTES):
                    chunk = bytearray(data[offset:offset + self.CHUNK_BYTES])
                    if len(chunk) < self.CHUNK_BYTES:
                        chunk.extend(b"\x00" * (self.CHUNK_BYTES - len(chunk)))
                    self.chunks[offset // self.CHUNK_BYTES] = chunk

    def get(self, idx):
        if idx < 0 or idx >= self.size:
            raise IndexError(idx)
        chunk_i, chunk_offset = divmod(idx, self.chunk_bits)
        chunk = self.chunks.get(chunk_i)
        if chunk is None:
            return 0
        byte_i = chunk_offset >> 3
        bit = chunk_offset & 7
        return (chunk[byte_i] >> bit) & 1

    def set(self, idx):
        if idx < 0 or idx >= self.size:
            raise IndexError(idx)
        chunk_i, chunk_offset = divmod(idx, self.chunk_bits)
        chunk = self.chunks.get(chunk_i)
        if chunk is None:
            chunk = bytearray(self.CHUNK_BYTES)
            self.chunks[chunk_i] = chunk
        byte_i = chunk_offset >> 3
        bit = chunk_offset & 7
        chunk[byte_i] |= (1 << bit)

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(
                {
                    "chunk_bits": self.chunk_bits,
                    "chunks": self.chunks,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(tmp, self.path)


def build_opening_book(
    max_ply=MAX_PLY,
    save_path=SAVE_PATH,
    save_interval=SAVE_INTERVAL,
    engine_guided=ENGINE_GUIDED_DEFAULT,
    engine_target_depth=ENGINE_TARGET_DEPTH,
    engine_time_allowed=ENGINE_TIME_ALLOWED,
    engine_keep_top_moves=ENGINE_KEEP_TOP_MOVES,
    export_interval=EXPORT_INTERVAL,
):
    print("Opening generator starting")

    # state representation: (w_bb, b_bb, w_drops, b_drops, turn)
    start = (0, 0, START_W_DROPS, START_B_DROPS, 0)

    # try to resume
    # compute combinatorial offsets for exact compact indexing
    max_total = min(START_W_DROPS + START_B_DROPS, 23)
    # opening generator needs buckets starting at 0 (empty board), so min_total=0
    offsets, pos_count = tablebase.compute_bucket_offsets(max_total, min_total=0)
    # expose to tablebase so its position_to_index works
    tablebase.BUCKET_OFFSETS = offsets

    # each position includes drops: w_drops (0..9), b_drops (0..9)
    drops_mul = 10
    per_pos_variants = drops_mul * drops_mul
    total_entries = pos_count * per_pos_variants

    bits_path = save_path + ".bits"

    visited_bits = VisitedBitSet(total_entries, bits_path)

    engine = nmm_engine2.NMMGrandmasterEngine2() if engine_guided else None

    data = load_checkpoint(save_path)
    if data:
        frontier = deque(data.get("frontier", []))
        ply = data.get("ply", 0)
        print(f"Resuming from checkpoint: ply={ply}, frontier={len(frontier)}")
        # restore visited bits if separate file exists (already loaded)
    else:
        frontier = deque([start])
        ply = 0

    # mark root visited on fresh start
    if ply == 0 and len(frontier) == 1 and frontier[0] == start:
        cw, cb, cd_wd, cd_bd = canonicalize_with_drops(start[0], start[1], start[4], start[2], start[3])
        pos_idx = tablebase.position_to_index(cw, cb)
        start_idx = pos_idx * per_pos_variants + (cd_wd * drops_mul + cd_bd)
        visited_bits.set(start_idx)

    last_save = time.time()
    last_export = time.time()

    cpu_count = max(1, (mp.cpu_count() or 1) - 1)
    pool = mp.Pool(processes=cpu_count)

    try:
        while ply < max_ply and frontier:
            next_frontier = deque()
            print(f"Expanding ply {ply} -> frontier size {len(frontier)}")

            states = list(frontier)
            frontier = deque()

            # use module-level worker_func (picklable)

            # map across pool in chunks
            chunk = max(1, math.ceil(len(states) / (cpu_count * 4)))
            results = pool.imap_unordered(worker_func, states, chunksize=chunk)

            added = 0
            for children in results:
                if engine_guided and children:
                    scored_children = []
                    for child in children:
                        nw, nb, nw_d, nb_d, nt = child
                        child_score = score_state_with_engine(
                            engine,
                            nw,
                            nb,
                            nt,
                            nw_d,
                            nb_d,
                            engine_target_depth,
                            engine_time_allowed,
                        )
                        scored_children.append((child_score, child))

                    scored_children.sort(key=lambda item: (item[0], item[1][0], item[1][1], item[1][2], item[1][3], item[1][4]))
                    best_score = scored_children[0][0]
                    limited = [child for score, child in scored_children if score == best_score]
                    if engine_keep_top_moves > 0:
                        limited = limited[:engine_keep_top_moves]
                    children = limited
                    print(
                        f"Engine-guided pruning: kept {len(children)} child(ren) at ply {ply} "
                        f"with best score {best_score}"
                    )

                for nw, nb, nw_d, nb_d, nt in children:
                    # canonicalize child
                    ccw, ccb, cd_wd2, cd_bd2 = canonicalize_with_drops(nw, nb, nt, nw_d, nb_d)
                    try:
                        pos_idx = tablebase.position_to_index(ccw, ccb)
                    except KeyError:
                        # skip positions outside precomputed bucket range
                        continue
                    idx = pos_idx * per_pos_variants + (cd_wd2 * drops_mul + cd_bd2)
                    if not visited_bits.get(idx):
                        visited_bits.set(idx)
                        next_frontier.append((nw, nb, nw_d, nb_d, nt))
                        added += 1

                # periodic save of bitset and frontier snapshot
                if time.time() - last_save > save_interval:
                    visited_bits.save()
                    to_save = {"frontier": list(states), "ply": ply}
                    atomic_save(save_path, to_save)
                    print(f"Checkpoint saved: visited_bits approx set, next_frontier={len(next_frontier)}")
                    last_save = time.time()

            frontier = next_frontier
            ply += 1

            # save after each ply
            visited_bits.save()
            to_save = {"frontier": list(frontier), "ply": ply}
            atomic_save(save_path, to_save)
            write_meta(
                META_PATH,
                ply=ply,
                frontier=len(frontier),
                added=added,
                engine_guided=engine_guided,
                max_ply=max_ply,
            )
            print(f"Ply {ply} complete. next_frontier={len(frontier)} added={added} (saved)")

            if time.time() - last_export >= export_interval:
                exported = _DISCORD_EXPORTER.export_files(
                    [save_path, bits_path, META_PATH],
                    message=f"Opening generator export: ply={ply}, frontier={len(frontier)}, added={added}",
                )
                print(f"Discord export complete: sent {exported} file(s)")
                last_export = time.time()
    finally:
        pool.close()
        pool.join()

    print("Done building opening book")


if __name__ == "__main__":
    build_opening_book(engine_guided=True)
