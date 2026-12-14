"""
Proof-of-Concept: Batched MCTS (virtual loss) + Engine Bootstrapping + Multiprocess RL.

Demonstrates:
1. Batched MCTS leaf evaluation speedup (batch_size=1 vs batch_size=16).
2. Parallel bootstrapping from NMMGrandmasterEngine4 (depth-4 games with random opening plies).
3. Supervised pre-training of AlphaZeroResNet on engine transitions.
4. Parallel batched-MCTS RL self-play fine-tuning across CPU workers.
5. Evaluation against depth-7 minimax (NMMGrandmasterEngine4).
"""

import argparse
from collections import defaultdict
import concurrent.futures
import os
import random
import time
from typing import List, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from alphazero_eval import evaluate_vs_minimax
from alphazero_mcts import AlphaZeroMCTS, terminal_value
from alphazero_net import (
    ACTION_SIZE,
    AlphaZeroResNet,
    encode_move,
    encode_state,
    get_legal_moves,
)
from alphazero_selfplay import play_selfplay_game
from alphazero_train import ReplayBuffer, save_checkpoint, train_epoch
from nmm_engine4 import NMMGrandmasterEngine4


def benchmark_batched_mcts(sims: int = 128) -> None:
    """Compare single-leaf vs batched-leaf MCTS search throughput."""
    model = AlphaZeroResNet(channels=64, num_blocks=4)
    model.eval()

    mcts_b1 = AlphaZeroMCTS(model, num_simulations=sims, batch_size=1)
    mcts_b16 = AlphaZeroMCTS(model, num_simulations=sims, batch_size=16)

    # Warmup
    mcts_b1.search(0, 0, 9, 9, ply=0, add_noise=False)
    mcts_b16.search(0, 0, 9, 9, ply=0, add_noise=False)

    t0 = time.perf_counter()
    for _ in range(3):
        mcts_b1.search(0, 0, 9, 9, ply=0, add_noise=False)
    t_b1 = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(3):
        mcts_b16.search(0, 0, 9, 9, ply=0, add_noise=False)
    t_b16 = time.perf_counter() - t0

    speedup = t_b1 / t_b16 if t_b16 > 0 else float("inf")
    print("=" * 60, flush=True)
    print(f"Batched MCTS Benchmark ({sims} sims x 3 searches)", flush=True)
    print(f"  batch_size=1:  {t_b1:.3f}s ({(3 * sims) / t_b1:.1f} sims/s)", flush=True)
    print(f"  batch_size=16: {t_b16:.3f}s ({(3 * sims) / t_b1:.1f} sims/s)", flush=True)
    print(f"  Speedup:       {speedup:.2f}x faster", flush=True)
    print("=" * 60, flush=True)


def _bootstrap_worker(args) -> List[Tuple[np.ndarray, int, float]]:
    """Play one engine-vs-engine game with random opening plies for diversity."""
    seed, teacher_depth, teacher_time, random_opening_plies = args
    rng = random.Random(seed)
    engine = NMMGrandmasterEngine4()

    my_bb, opp_bb = 0, 0
    my_drops, opp_drops = 9, 9
    player = 1
    ply = 0
    history = defaultdict(int)
    trajectory: List[Tuple[np.ndarray, int, int]] = []

    while ply < 100:
        state_key = (my_bb, opp_bb, my_drops, opp_drops, player)
        history[state_key] += 1
        if history[state_key] >= 3:
            outcome_first = 0.0
            break

        term = terminal_value(my_bb, opp_bb, my_drops, opp_drops)
        if term is not None:
            outcome_first = term * player
            break

        if ply < random_opening_plies:
            moves = get_legal_moves(my_bb, opp_bb, my_drops)
            move = moves[rng.randrange(len(moves))] if moves else None
        else:
            engine.iterative_deepening(
                my_bb, opp_bb, my_drops, opp_drops,
                target_depth=teacher_depth,
                time_allowed=teacher_time,
            )
            move = engine.best_root_move

        if move is None:
            outcome_first = -1.0 * player
            break

        if ply >= random_opening_plies:
            state_planes = encode_state(my_bb, opp_bb, my_drops, opp_drops, ply)
            action_id = encode_move(my_bb, opp_bb, move)
            trajectory.append((state_planes, action_id, player))

        new_my, new_opp, _, _, _ = move
        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0

        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        player = -player
        ply += 1
    else:
        outcome_first = 0.0

    return [(s, a, float(outcome_first * p)) for s, a, p in trajectory]


def generate_bootstrap_data(
    num_games: int = 160,
    workers: int = 8,
    teacher_depth: int = 4,
    teacher_time: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    tasks = [
        (1000 + i, teacher_depth, teacher_time, i % 5)
        for i in range(num_games)
    ]
    all_samples: List[Tuple[np.ndarray, int, float]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        for res in executor.map(_bootstrap_worker, tasks):
            all_samples.extend(res)

    elapsed = time.perf_counter() - t0
    states = np.stack([s for s, _, _ in all_samples]).astype(np.float32)
    actions = np.array([a for _, a, _ in all_samples], dtype=np.int64)
    zs = np.array([z for _, _, z in all_samples], dtype=np.float32)

    print(
        f"[Bootstrap] Generated {len(actions):,} transitions from {num_games} depth-{teacher_depth} games "
        f"using {workers} workers in {elapsed:.2f}s ({len(actions) / elapsed:.1f} trans/s)",
        flush=True,
    )
    return states, actions, zs


def pretrain_supervised(
    model: AlphaZeroResNet,
    states: np.ndarray,
    actions: np.ndarray,
    zs: np.ndarray,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 2e-3,
) -> None:
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(actions)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        loss_sum = 0.0
        pi_sum = 0.0
        v_sum = 0.0
        batches = 0

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = torch.from_numpy(states[idx]).to(device)
            ab = torch.from_numpy(actions[idx]).to(device)
            zb = torch.from_numpy(zs[idx]).to(device)

            logits, vals = model(xb)
            pi_loss = F.cross_entropy(logits, ab)
            v_loss = F.mse_loss(vals, zb)
            loss = pi_loss + v_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item())
            pi_sum += float(pi_loss.item())
            v_sum += float(v_loss.item())
            batches += 1

        print(
            f"  [Pretrain Epoch {ep}/{epochs}] loss={loss_sum / batches:.4f} "
            f"(pi={pi_sum / batches:.4f}, v={v_sum / batches:.4f})",
            flush=True,
        )
    print(f"[Bootstrap] Supervised pre-training finished in {time.perf_counter() - t0:.2f}s", flush=True)


def _rl_selfplay_worker(args):
    state_dict, channels, num_blocks, sims, batch_size, seed = args
    torch.set_num_threads(1)
    np.random.seed(seed)
    random.seed(seed)
    model = AlphaZeroResNet(channels=channels, num_blocks=num_blocks)
    model.load_state_dict(state_dict)
    model.eval()
    mcts = AlphaZeroMCTS(model, num_simulations=sims, batch_size=batch_size)
    transitions, _ = play_selfplay_game(mcts, temp_threshold=16, max_plies=100)
    return transitions


def run_poc(
    bootstrap_games: int = 160,
    teacher_depth: int = 4,
    teacher_time: float = 0.05,
    pretrain_epochs: int = 10,
    rl_iters: int = 4,
    rl_games_per_iter: int = 24,
    sims: int = 48,
    eval_sims: int = 48,
    batch_size_mcts: int = 16,
    workers: int = 8,
    eval_games: int = 10,
) -> None:
    total_t0 = time.perf_counter()

    # 1. Benchmark batched MCTS
    benchmark_batched_mcts(sims=128)

    # 2. Bootstrap from NMMGrandmasterEngine4
    states, actions, zs = generate_bootstrap_data(
        num_games=bootstrap_games,
        workers=workers,
        teacher_depth=teacher_depth,
        teacher_time=teacher_time,
    )
    model = AlphaZeroResNet(channels=64, num_blocks=4)
    pretrain_supervised(model, states, actions, zs, epochs=pretrain_epochs, batch_size=128)

    bootstrap_ckpt = "checkpoints/alphazero_bootstrap.pt"
    save_checkpoint(model, bootstrap_ckpt, total_transitions=len(actions), iteration=0)
    print(f"\n--- Evaluating Bootstrapped Model (vs Depth-7 Minimax, {eval_games} games) ---", flush=True)
    evaluate_vs_minimax(
        checkpoint_path=bootstrap_ckpt,
        num_games=eval_games,
        sims=eval_sims,
        minimax_depth=7,
        minimax_time=0.5,
    )

    # 3. Multiprocess batched-MCTS RL fine-tuning
    replay_buffer = ReplayBuffer(capacity=100_000)
    # Seed replay buffer with a slice of bootstrap targets as 1-hot pi
    for s, a, z in zip(states[:4000], actions[:4000], zs[:4000]):
        pi = np.zeros(ACTION_SIZE, dtype=np.float32)
        pi[a] = 1.0
        replay_buffer.buffer.append((s, pi, float(z)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    total_transitions = len(actions)
    rl_ckpt = "checkpoints/alphazero_bootstrap_rl.pt"

    print(f"\n--- Running {rl_iters} Parallel Batched-MCTS RL Iterations ---", flush=True)
    for it in range(1, rl_iters + 1):
        t0 = time.perf_counter()
        cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
        tasks = [
            (cpu_state, 64, 4, sims, batch_size_mcts, it * 1000 + g)
            for g in range(rl_games_per_iter)
        ]
        iter_trans = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            for game_trans in executor.map(_rl_selfplay_worker, tasks):
                replay_buffer.extend(game_trans)
                iter_trans += len(game_trans)

        total_transitions += iter_trans
        sp_time = time.perf_counter() - t0

        loss_info = (0.0, 0.0, 0.0)
        for _ in range(4):
            loss_info = train_epoch(model, optimizer, replay_buffer, batch_size=128, steps=20)

        save_checkpoint(model, rl_ckpt, total_transitions=total_transitions, iteration=it, optimizer=optimizer)
        print(
            f"[RL Iter {it}/{rl_iters}] self-play={iter_trans} trans ({sp_time:.2f}s, {workers} workers) | "
            f"total={total_transitions:,} | loss={loss_info[0]:.4f} (pi={loss_info[1]:.4f}, v={loss_info[2]:.4f})",
            flush=True,
        )

    print(f"\n--- Evaluating Bootstrap + RL Model (vs Depth-7 Minimax, {eval_games} games) ---", flush=True)
    evaluate_vs_minimax(
        checkpoint_path=rl_ckpt,
        num_games=eval_games,
        sims=eval_sims,
        minimax_depth=7,
        minimax_time=0.5,
    )
    print(f"Total PoC runtime: {(time.perf_counter() - total_t0) / 60.0:.2f} minutes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap + Batched MCTS + Parallel RL PoC")
    parser.add_argument("--bootstrap-games", type=int, default=160)
    parser.add_argument("--teacher-depth", type=int, default=4)
    parser.add_argument("--teacher-time", type=float, default=0.05)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--rl-iters", type=int, default=4)
    parser.add_argument("--rl-games-per-iter", type=int, default=24)
    parser.add_argument("--sims", type=int, default=48)
    parser.add_argument("--eval-sims", type=int, default=48)
    parser.add_argument("--batch-size-mcts", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--eval-games", type=int, default=10)
    args = parser.parse_args()

    run_poc(
        bootstrap_games=args.bootstrap_games,
        teacher_depth=args.teacher_depth,
        teacher_time=args.teacher_time,
        pretrain_epochs=args.pretrain_epochs,
        rl_iters=args.rl_iters,
        rl_games_per_iter=args.rl_games_per_iter,
        sims=args.sims,
        eval_sims=args.eval_sims,
        batch_size_mcts=args.batch_size_mcts,
        workers=args.workers,
        eval_games=args.eval_games,
    )
