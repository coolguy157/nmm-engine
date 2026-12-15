"""
AlphaZero self-play transition generator and Python-vs-Cython self-play speedup benchmark.
"""

import argparse
from collections import defaultdict
import math
import os
import random
import time
from typing import TYPE_CHECKING, List, Tuple
import numpy as np

from alphazero_game import encode_state, popcount
from alphazero_mcts import AlphaZeroMCTS, terminal_value
from nmm_engine4 import FULL_BOARD_MASK, MILL_MASKS_BY_POS, NEIGHBORS_MASKS
from nmm_engine4_c import generate_drop_moves_c, generate_midgame_moves_c

if TYPE_CHECKING:
    from alphazero_net import AlphaZeroResNet


Transition = Tuple[np.ndarray, np.ndarray, float]


def play_selfplay_game(
    mcts: AlphaZeroMCTS,
    temp_threshold: int = 18,
    max_plies: int = 120,
    fast_sims: int = 0,
    full_playout_prob: float = 0.25,
    tree_reuse: bool = True,
    mirror_augment: bool = False,
) -> Tuple[List[Transition], float]:
    """
    Play one full AlphaZero self-play game from the empty board.
    Supports KataGo playout cap randomization (fast_sims > 0), MCTS tree reuse,
    and 2-fold mirror symmetry augmentation for resmlp.
    """
    from alphazero_game import mirror_action_id, mirror_state_v2

    my_bb = 0
    opp_bb = 0
    my_drops = 9
    opp_drops = 9
    player = 1  # +1 = White (first), -1 = Black (second)
    ply = 0

    history = defaultdict(int)
    trajectory = []
    tree = None

    while ply < max_plies:
        state_key = (my_bb, opp_bb, my_drops, opp_drops, player)
        history[state_key] += 1
        if history[state_key] >= 3:
            outcome_for_first = 0.0
            break

        term = terminal_value(my_bb, opp_bb, my_drops, opp_drops)
        if term is not None:
            outcome_for_first = term * player
            break

        use_cap = (fast_sims > 0 and fast_sims < mcts.num_simulations)
        is_full = (random.random() < full_playout_prob) if use_cap else True
        sim_budget = mcts.num_simulations if is_full else fast_sims

        pi, moves, root = mcts.search(
            my_bb, opp_bb, my_drops, opp_drops,
            ply=ply,
            add_noise=is_full,
            root_node=tree if tree_reuse else None,
            num_simulations_override=sim_budget,
        )
        if not moves:
            outcome_for_first = -1.0 * player
            break

        action_ids = list(moves.keys())
        visits = np.array([root.children[a].visit_count for a in action_ids], dtype=np.float64)
        temp = 1.0 if ply < temp_threshold else 0.0
        if temp <= 1e-6:
            chosen_idx = int(np.argmax(visits))
        else:
            probs = visits ** (1.0 / temp)
            probs /= np.sum(probs)
            chosen_idx = int(np.random.choice(len(action_ids), p=probs))

        chosen_action = action_ids[chosen_idx]
        move = moves[chosen_action]
        tree = root.children[chosen_action] if tree_reuse else None

        state_planes = mcts.encode_fn(my_bb, opp_bb, my_drops, opp_drops, ply)
        if is_full:
            nz_idx = np.flatnonzero(pi)
            pi_sparse = (nz_idx.astype(np.uint16), pi[nz_idx].astype(np.float32))
        else:
            pi_sparse = None
        trajectory.append((state_planes, pi_sparse, player))

        new_my, new_opp, _, _, _ = move
        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0

        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        player = -player
        ply += 1
    else:
        outcome_for_first = 0.0

    transitions: List[Transition] = []
    for state_planes, pi_sparse, p in trajectory:
        z = float(outcome_for_first * p)
        transitions.append((state_planes, pi_sparse, z))
        if mirror_augment and mcts.arch == "resmlp":
            m_state = mirror_state_v2(state_planes)
            if pi_sparse is not None:
                m_idx = np.array([mirror_action_id(int(a)) for a in pi_sparse[0]], dtype=np.uint16)
                m_pi = (m_idx, pi_sparse[1])
            else:
                m_pi = None
            transitions.append((m_state, m_pi, z))
    return transitions, outcome_for_first


def play_dagger_game(
    mcts: AlphaZeroMCTS,
    teacher_engine,
    teacher_depth: int = 5,
    teacher_time: float = 0.05,
    az_is_white: bool = True,
    random_opening_plies: int = 2,
    max_plies: int = 120,
    mirror_augment: bool = False,
) -> Tuple[List[Transition], float]:
    """
    Play one DAgger game: AlphaZero (MCTS) vs teacher_engine (NMMGrandmasterEngine4).
    Every visited position is labeled with the teacher's best move (and MCTS policy
    blended on AZ's turns) plus the true game outcome z.
    """
    from alphazero_game import encode_move, get_legal_moves, mirror_action_id, mirror_state_v2

    my_bb, opp_bb = 0, 0
    my_drops, opp_drops = 9, 9
    player = 1
    ply = 0
    history = defaultdict(int)
    trajectory = []

    while ply < max_plies:
        state_key = (my_bb, opp_bb, my_drops, opp_drops, player)
        history[state_key] += 1
        if history[state_key] >= 3:
            outcome_for_first = 0.0
            break

        term = terminal_value(my_bb, opp_bb, my_drops, opp_drops)
        if term is not None:
            outcome_for_first = term * player
            break

        is_az_turn = ((player == 1) == az_is_white)

        if ply < random_opening_plies:
            moves = get_legal_moves(my_bb, opp_bb, my_drops)
            move = moves[random.randrange(len(moves))] if moves else None
            if move is None:
                outcome_for_first = -1.0 * player
                break
        else:
            teacher_eval = teacher_engine.iterative_deepening(
                my_bb, opp_bb, my_drops, opp_drops,
                target_depth=teacher_depth,
                time_allowed=teacher_time,
            )
            teacher_move = teacher_engine.best_root_move
            if teacher_move is None:
                outcome_for_first = -1.0 * player
                break

            teacher_action = encode_move(my_bb, opp_bb, teacher_move)
            state_planes = mcts.encode_fn(my_bb, opp_bb, my_drops, opp_drops, ply)
            teacher_v = math.tanh(teacher_eval / 1500.0)

            if is_az_turn:
                move, _ = mcts.select_move(
                    my_bb, opp_bb, my_drops, opp_drops,
                    ply=ply,
                    temperature=0.5 if ply < 14 else 0.0,
                    add_noise=True,
                )
                if move is None:
                    move = teacher_move
            else:
                move = teacher_move

            pi_sparse = (
                np.array([teacher_action], dtype=np.uint16),
                np.array([1.0], dtype=np.float32),
            )
            trajectory.append((state_planes, pi_sparse, player, teacher_v))

        new_my, new_opp, _, _, _ = move
        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0
        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        player = -player
        ply += 1
    else:
        outcome_for_first = 0.0

    transitions: List[Transition] = []
    for state_planes, pi_sparse, p, tv in trajectory:
        z = float(0.7 * tv + 0.3 * (outcome_for_first * p))
        transitions.append((state_planes, pi_sparse, z))
        if mirror_augment and mcts.arch == "resmlp":
            m_state = mirror_state_v2(state_planes)
            m_idx = np.array([mirror_action_id(int(a)) for a in pi_sparse[0]], dtype=np.uint16)
            transitions.append((m_state, (m_idx, pi_sparse[1]), z))
    return transitions, outcome_for_first


def generate_selfplay_dataset(
    model: "AlphaZeroResNet",
    num_games: int = 10,
    num_simulations: int = 50,
    max_plies: int = 120,
    save_path: str = "",
) -> List[Transition]:
    """Generate self-play transitions and optionally save them to an .npz file."""
    mcts = AlphaZeroMCTS(model, num_simulations=num_simulations, max_plies=max_plies)
    all_transitions: List[Transition] = []

    t0 = time.perf_counter()
    for _ in range(num_games):
        game_transitions, _ = play_selfplay_game(mcts, max_plies=max_plies)
        all_transitions.extend(game_transitions)
    elapsed = time.perf_counter() - t0

    if save_path:
        from alphazero_net import ACTION_SIZE
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        states = np.stack([t[0] for t in all_transitions]).astype(np.float32)
        pis = np.zeros((len(all_transitions), ACTION_SIZE), dtype=np.float32)
        for i, t in enumerate(all_transitions):
            if isinstance(t[1], tuple):
                idx_arr, prob_arr = t[1]
                pis[i, idx_arr] = prob_arr
            else:
                pis[i] = t[1]
        zs = np.array([t[2] for t in all_transitions], dtype=np.float32)
        np.savez_compressed(save_path, states=states, pis=pis, zs=zs)

    print(
        f"Self-play: {num_games} games -> {len(all_transitions)} transitions "
        f"in {elapsed:.2f}s ({len(all_transitions) / max(elapsed, 1e-6):.1f} transitions/s)"
    )
    return all_transitions


# --- Pure-Python move gen for Python-vs-Cython self-play pipeline benchmark ---

def _is_in_mill_py(bb: int, pos: int) -> bool:
    for m_mask in MILL_MASKS_BY_POS[pos]:
        if (bb & m_mask) == m_mask:
            return True
    return False


def _generate_drop_moves_py(my_bb: int, opp_bb: int):
    empty_spots = FULL_BOARD_MASK & ~(my_bb | opp_bb)
    moves = []
    while empty_spots:
        dst = (empty_spots & -empty_spots).bit_length() - 1
        empty_spots &= empty_spots - 1
        new_my = my_bb | (1 << dst)
        formed_mill = any((new_my & m) == m for m in MILL_MASKS_BY_POS[dst])
        if formed_mill:
            removable_mask = 0
            for opp_pos in range(23):
                if (opp_bb & (1 << opp_pos)) and not _is_in_mill_py(opp_bb, opp_pos):
                    removable_mask |= (1 << opp_pos)
            if removable_mask == 0:
                moves.append((new_my, opp_bb, False, -1, dst))
            else:
                rem = removable_mask
                while rem:
                    opp_pos = (rem & -rem).bit_length() - 1
                    rem &= rem - 1
                    moves.append((new_my, opp_bb & ~(1 << opp_pos), True, -1, dst))
        else:
            moves.append((new_my, opp_bb, False, -1, dst))
    return moves


def _generate_midgame_moves_py(my_bb: int, opp_bb: int):
    moves = []
    is_hopping = (my_bb.bit_count() == 3)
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
                    if (opp_bb & (1 << op)) and _is_in_mill_py(opp_bb, op):
                        safe_opp |= (1 << op)
                if removable_mask & ~safe_opp:
                    removable_mask &= ~safe_opp
                    rem = removable_mask
                    while rem:
                        opp_pos = (rem & -rem).bit_length() - 1
                        rem &= rem - 1
                        moves.append((new_my, opp_bb & ~(1 << opp_pos), True, src, dst))
                else:
                    moves.append((new_my, opp_bb, False, src, dst))
            else:
                moves.append((new_my, opp_bb, False, src, dst))
    return moves


def _run_rollout_games(num_games: int, use_cython: bool, seed: int = 42) -> int:
    rng = random.Random(seed)
    transitions = 0
    for _ in range(num_games):
        my_bb, opp_bb = 0, 0
        my_drops, opp_drops = 9, 9
        for _ply in range(120):
            if my_drops == 0 and opp_drops == 0:
                if popcount(my_bb) <= 2 or popcount(opp_bb) <= 2:
                    break
            if use_cython:
                moves = generate_drop_moves_c(my_bb, opp_bb) if my_drops > 0 else generate_midgame_moves_c(my_bb, opp_bb)
            else:
                moves = _generate_drop_moves_py(my_bb, opp_bb) if my_drops > 0 else _generate_midgame_moves_py(my_bb, opp_bb)
            if not moves:
                break
            move = moves[rng.randrange(len(moves))]
            transitions += 1
            new_my, new_opp, _, _, _ = move
            next_my_drops = opp_drops
            next_opp_drops = my_drops - 1 if my_drops > 0 else 0
            my_bb, opp_bb = new_opp, new_my
            my_drops, opp_drops = next_my_drops, next_opp_drops
    return transitions


def benchmark_selfplay_speedup(num_games: int = 200) -> None:
    """Compare pure-Python vs Cython self-play rollout transition throughput."""
    t0 = time.perf_counter()
    py_trans = _run_rollout_games(num_games, use_cython=False)
    py_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    cy_trans = _run_rollout_games(num_games, use_cython=True)
    cy_time = time.perf_counter() - t0

    speedup = py_time / cy_time if cy_time > 0 else float("inf")
    print("=" * 60)
    print(f"Self-Play Rollout Benchmark ({num_games} games)")
    print(f"  Pure Python: {py_trans:,} transitions in {py_time:.3f}s ({py_trans / py_time:,.0f} trans/s)")
    print(f"  Cython (C):  {cy_trans:,} transitions in {cy_time:.3f}s ({cy_trans / cy_time:,.0f} trans/s)")
    print(f"  Speedup:     {speedup:.2f}x faster")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AlphaZero self-play and benchmark")
    parser.add_argument("--benchmark", action="store_true", help="Run Python vs Cython self-play rollout benchmark")
    parser.add_argument("--games", type=int, default=200, help="Games for benchmark or self-play")
    args = parser.parse_args()

    if args.benchmark:
        benchmark_selfplay_speedup(args.games)
    else:
        from alphazero_net import AlphaZeroResNet
        net = AlphaZeroResNet()
        generate_selfplay_dataset(net, num_games=args.games, num_simulations=25)
