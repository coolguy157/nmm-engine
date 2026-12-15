"""
Pure-Python baseline alpha-beta minimax for the 23-position Nine Men's Morris variant.

Designed as an unoptimized classical baseline (no Cython, no transposition table,
no LMR, no killer/history tables, no quiescence search, no opening book, and no
endgame tablebase) for evaluating AlphaZero checkpoints.
"""

import time
from typing import Optional, Tuple

from alphazero_net import get_legal_moves
from nmm_engine4 import ALL_MILL_MASKS


INF = 10_000_000


def _popcount(n: int) -> int:
    return n.bit_count()


def _evaluate_static(my_bb: int, opp_bb: int, my_drops: int, opp_drops: int) -> int:
    """Simple material + mill + open-mill heuristic from side-to-move's perspective."""
    my_count = _popcount(my_bb) + my_drops
    opp_count = _popcount(opp_bb) + opp_drops

    if my_drops == 0 and opp_drops == 0:
        if _popcount(my_bb) <= 2:
            return -INF + 100
        if _popcount(opp_bb) <= 2:
            return INF - 100

    score = (my_count - opp_count) * 100

    empty_bb = ((1 << 23) - 1) & ~(my_bb | opp_bb)
    for mask in ALL_MILL_MASKS:
        my_in = my_bb & mask
        opp_in = opp_bb & mask
        if opp_in == 0:
            cnt = _popcount(my_in)
            if cnt == 3:
                score += 35
            elif cnt == 2 and (empty_bb & mask):
                score += 10
        elif my_in == 0:
            cnt = _popcount(opp_in)
            if cnt == 3:
                score -= 35
            elif cnt == 2 and (empty_bb & mask):
                score -= 10

    return score


class PurePythonMinimax:
    """Plain pure-Python alpha-beta minimax without search or tablebase optimizations."""

    def __init__(self):
        self.best_root_move: Optional[Tuple[int, int, bool, int, int]] = None
        self.nodes_visited: int = 0
        self._deadline: float = 0.0

    def _negamax(
        self,
        my_bb: int,
        opp_bb: int,
        my_drops: int,
        opp_drops: int,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
    ) -> int:
        self.nodes_visited += 1
        if (self.nodes_visited & 1023) == 0 and time.perf_counter() >= self._deadline:
            raise TimeoutError

        if my_drops == 0 and opp_drops == 0:
            if _popcount(my_bb) <= 2:
                return -INF + ply
            if _popcount(opp_bb) <= 2:
                return INF - ply

        if depth <= 0:
            return _evaluate_static(my_bb, opp_bb, my_drops, opp_drops)

        moves = get_legal_moves(my_bb, opp_bb, my_drops)
        if not moves:
            return -INF + ply

        # Minimal ordering: captures first
        moves.sort(key=lambda m: 1 if m[2] else 0, reverse=True)

        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0

        best_val = -INF
        for new_my, new_opp, _, _, _ in moves:
            val = -self._negamax(
                new_opp,
                new_my,
                next_my_drops,
                next_opp_drops,
                depth - 1,
                -beta,
                -alpha,
                ply + 1,
            )
            if val > best_val:
                best_val = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best_val

    def iterative_deepening(
        self,
        my_bb: int,
        opp_bb: int,
        my_drops: int,
        opp_drops: int,
        target_depth: int = 3,
        time_allowed: float = 2.0,
    ) -> Optional[Tuple[int, int, bool, int, int]]:
        """Run fixed-depth alpha-beta search up to target_depth within time_allowed."""
        self.nodes_visited = 0
        self.best_root_move = None
        self._deadline = time.perf_counter() + time_allowed

        moves = get_legal_moves(my_bb, opp_bb, my_drops)
        if not moves:
            return None

        moves.sort(key=lambda m: 1 if m[2] else 0, reverse=True)
        self.best_root_move = moves[0]

        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0

        for depth in range(1, target_depth + 1):
            try:
                best_move_at_d = None
                best_val = -INF
                alpha = -INF
                beta = INF
                for move in moves:
                    new_my, new_opp, _, _, _ = move
                    val = -self._negamax(
                        new_opp,
                        new_my,
                        next_my_drops,
                        next_opp_drops,
                        depth - 1,
                        -beta,
                        -alpha,
                        1,
                    )
                    if val > best_val or best_move_at_d is None:
                        best_val = val
                        best_move_at_d = move
                    if val > alpha:
                        alpha = val
                if best_move_at_d is not None:
                    self.best_root_move = best_move_at_d
            except TimeoutError:
                break

        return self.best_root_move
