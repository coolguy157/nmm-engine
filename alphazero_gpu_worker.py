"""
Torch-free CPU worker process for centralized GPU inference self-play and DAgger.
"""

import random
from typing import Tuple
import numpy as np

from alphazero_mcts import AlphaZeroMCTS
from alphazero_selfplay import play_dagger_game, play_selfplay_game


class PipeModelProxy:
    """Routes MCTS predict/predict_batch calls over a dedicated duplex Pipe."""

    def __init__(self, pipe_conn):
        self.pipe_conn = pipe_conn

    def predict(self, state_planes: np.ndarray) -> Tuple[np.ndarray, float]:
        logits_b, vals_b = self.predict_batch(state_planes[None, ...])
        return logits_b[0], float(vals_b[0])

    def predict_batch(self, states_planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.pipe_conn.send(states_planes)
        return self.pipe_conn.recv()


def gpu_worker_loop(wid: int, pipe_conn, task_q, result_q) -> None:
    proxy = PipeModelProxy(pipe_conn)
    teacher = None
    while True:
        task = task_q.get()
        if task is None:
            break
        (
            arch,
            sims,
            batch_size_mcts,
            use_tablebase,
            is_dagger,
            dagger_depth,
            dagger_time,
            az_is_white,
            fast_sims,
            full_playout_prob,
            tree_reuse,
            mirror_augment,
            seed,
        ) = task
        np.random.seed(seed)
        random.seed(seed)
        mcts = AlphaZeroMCTS(
            proxy,
            num_simulations=sims,
            batch_size=batch_size_mcts,
            use_tablebase=use_tablebase,
            arch=arch,
        )
        if is_dagger:
            if teacher is None:
                from nmm_engine4 import NMMGrandmasterEngine4
                teacher = NMMGrandmasterEngine4()
            transitions, _ = play_dagger_game(
                mcts,
                teacher,
                teacher_depth=dagger_depth,
                teacher_time=dagger_time,
                az_is_white=az_is_white,
                mirror_augment=mirror_augment,
            )
        else:
            transitions, _ = play_selfplay_game(
                mcts,
                fast_sims=fast_sims,
                full_playout_prob=full_playout_prob,
                tree_reuse=tree_reuse,
                mirror_augment=mirror_augment,
            )
        result_q.put(transitions)
