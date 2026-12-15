"""
Torch-free board/action encoding and Cython move-generation helpers
for the 23-position Nine Men's Morris variant.
"""

from typing import List, Tuple
import numpy as np

from nmm_engine4_c import generate_drop_moves_c, generate_midgame_moves_c

_MILL_INDICES = (
    (0, 1, 2), (3, 4, 5), (8, 9, 10), (11, 12, 13), (14, 15, 16), (17, 18, 19), (20, 21, 22),
    (0, 8, 20), (3, 9, 17), (6, 10, 14), (15, 18, 21), (7, 11, 16), (5, 12, 19), (2, 13, 22),
    (0, 3, 6), (2, 5, 7), (14, 17, 20), (16, 19, 22),
)
_MILL_MASKS = tuple((1 << a) | (1 << b) | (1 << c) for a, b, c in _MILL_INDICES)

# Exact left-right mirror symmetry for the 23-position board (top inner 6<->7, etc.)
MIRROR_POS: Tuple[int, ...] = (
    2, 1, 0,
    5, 4, 3,
    7, 6,
    13, 12, 11, 10, 9, 8,
    16, 15, 14,
    19, 18, 17,
    22, 21, 20,
)

STATE_V2_DIM = 23 * 6 + 5  # 143


def mirror_action_id(action_id: int) -> int:
    """Return the left-right mirrored action_id in [0, ACTION_SIZE)."""
    cap_idx = action_id % 24
    tmp = action_id // 24
    dst = tmp % 23
    src_idx = tmp // 23
    m_src = 23 if src_idx == 23 else MIRROR_POS[src_idx]
    m_dst = MIRROR_POS[dst]
    m_cap = 23 if cap_idx == 23 else MIRROR_POS[cap_idx]
    return (m_src * 23 + m_dst) * 24 + m_cap


def mirror_state_v2(vec: np.ndarray) -> np.ndarray:
    """Return the left-right mirrored 143-dim state_v2 vector."""
    out = vec.copy()
    for i, mi in enumerate(MIRROR_POS):
        src_base = i * 6
        dst_base = mi * 6
        out[dst_base:dst_base + 6] = vec[src_base:src_base + 6]
    return out

POS_TO_COORD: Tuple[Tuple[int, int], ...] = (
    (0, 0), (0, 3), (0, 6),          # 0, 1, 2
    (1, 1), (1, 3), (1, 5),          # 3, 4, 5
    (2, 2), (2, 4),                  # 6, 7
    (3, 0), (3, 1), (3, 2),          # 8, 9, 10
    (3, 4), (3, 5), (3, 6),          # 11, 12, 13
    (4, 2), (4, 3), (4, 4),          # 14, 15, 16
    (5, 1), (5, 3), (5, 5),          # 17, 18, 19
    (6, 0), (6, 3), (6, 6),          # 20, 21, 22
)

NUM_POSITIONS = 23
NUM_PLANES = 8
ACTION_SIZE = 24 * 23 * 24  # 13,248

_BOARD_MASK_PLANE = np.zeros((7, 7), dtype=np.float32)
for _r, _c in POS_TO_COORD:
    _BOARD_MASK_PLANE[_r, _c] = 1.0


def popcount(x: int) -> int:
    return x.bit_count()


def encode_move(my_bb: int, opp_bb: int, move: Tuple[int, int, bool, int, int]) -> int:
    """Encode an engine move tuple (new_my, new_opp, is_cap, src, dst) into [0, ACTION_SIZE)."""
    _, new_opp, is_cap, src, dst = move
    src_idx = 23 if src < 0 else src
    if is_cap:
        captured_bb = opp_bb & ~new_opp
        cap_idx = captured_bb.bit_length() - 1
    else:
        cap_idx = 23
    return (src_idx * 23 + dst) * 24 + cap_idx


def encode_state(
    my_bb: int,
    opp_bb: int,
    my_drops: int,
    opp_drops: int,
    ply: int = 0,
) -> np.ndarray:
    """Encode board state from the current player's perspective into shape (8, 7, 7)."""
    planes = np.zeros((NUM_PLANES, 7, 7), dtype=np.float32)

    for pos, (r, c) in enumerate(POS_TO_COORD):
        bit = 1 << pos
        if my_bb & bit:
            planes[0, r, c] = 1.0
        elif opp_bb & bit:
            planes[1, r, c] = 1.0

    planes[2] = _BOARD_MASK_PLANE
    planes[3].fill(my_drops / 9.0)
    planes[4].fill(opp_drops / 9.0)

    if my_drops == 0 and popcount(my_bb) == 3:
        planes[5].fill(1.0)
    if opp_drops == 0 and popcount(opp_bb) == 3:
        planes[6].fill(1.0)

    planes[7].fill(min(ply / 120.0, 1.0))
    return planes


def encode_state_v2(
    my_bb: int,
    opp_bb: int,
    my_drops: int,
    opp_drops: int,
    ply: int = 0,
) -> np.ndarray:
    """
    Encode board state into a 143-dim graph/tactical feature vector:
    23 nodes x 6 features (my_piece, opp_piece, my_mill, opp_mill, my_open_mill, opp_open_mill)
    + 5 global features (my_drops, opp_drops, my_flying, opp_flying, ply).
    """
    vec = np.zeros(STATE_V2_DIM, dtype=np.float32)
    empty_bb = ((1 << NUM_POSITIONS) - 1) & ~(my_bb | opp_bb)

    my_mill_bb = 0
    opp_mill_bb = 0
    my_open_bb = 0
    opp_open_bb = 0
    for mask in _MILL_MASKS:
        my_in = my_bb & mask
        opp_in = opp_bb & mask
        if my_in == mask:
            my_mill_bb |= mask
        elif opp_in == 0 and my_in.bit_count() == 2:
            my_open_bb |= (empty_bb & mask)

        if opp_in == mask:
            opp_mill_bb |= mask
        elif my_in == 0 and opp_in.bit_count() == 2:
            opp_open_bb |= (empty_bb & mask)

    for i in range(NUM_POSITIONS):
        bit = 1 << i
        base = i * 6
        if my_bb & bit:
            vec[base] = 1.0
            if my_mill_bb & bit:
                vec[base + 2] = 1.0
        elif opp_bb & bit:
            vec[base + 1] = 1.0
            if opp_mill_bb & bit:
                vec[base + 3] = 1.0
        else:
            if my_open_bb & bit:
                vec[base + 4] = 1.0
            if opp_open_bb & bit:
                vec[base + 5] = 1.0

    g = NUM_POSITIONS * 6
    vec[g] = my_drops / 9.0
    vec[g + 1] = opp_drops / 9.0
    vec[g + 2] = 1.0 if (my_drops == 0 and popcount(my_bb) == 3) else 0.0
    vec[g + 3] = 1.0 if (opp_drops == 0 and popcount(opp_bb) == 3) else 0.0
    vec[g + 4] = min(ply / 120.0, 1.0)
    return vec


def get_legal_moves(my_bb: int, opp_bb: int, my_drops: int) -> List[Tuple[int, int, bool, int, int]]:
    """Return legal moves using the Cython move generator."""
    if my_drops > 0:
        return generate_drop_moves_c(my_bb, opp_bb)
    return generate_midgame_moves_c(my_bb, opp_bb)
