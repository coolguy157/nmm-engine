"""
Torch-free board/action encoding and Cython move-generation helpers
for the 23-position Nine Men's Morris variant.
"""

from typing import List, Tuple
import numpy as np

from nmm_engine4_c import generate_drop_moves_c, generate_midgame_moves_c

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


def get_legal_moves(my_bb: int, opp_bb: int, my_drops: int) -> List[Tuple[int, int, bool, int, int]]:
    """Return legal moves using the Cython move generator."""
    if my_drops > 0:
        return generate_drop_moves_c(my_bb, opp_bb)
    return generate_midgame_moves_c(my_bb, opp_bb)
