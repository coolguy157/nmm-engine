"""
AlphaZero training pipeline: self-play transition generation, replay buffer,
and policy/value optimization for AlphaZeroResNet.
"""

from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures
import copy
import json
import multiprocessing as mp
from multiprocessing.connection import wait as mp_wait
import os
import queue
import random
import shutil
import time
from typing import Deque, Tuple
import numpy as np

from alphazero_game import ACTION_SIZE, NUM_PLANES
from alphazero_gpu_worker import gpu_worker_loop
from alphazero_mcts import AlphaZeroMCTS
from alphazero_selfplay import Transition, play_dagger_game, play_selfplay_game


class ReplayBuffer:
    """Fixed-capacity FIFO replay buffer of (state_planes, pi, z) transitions."""

    def __init__(self, capacity: int = 100_000):
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def extend(self, transitions) -> None:
        self.buffer.extend(transitions)

    def __len__(self) -> int:
        return len(self.buffer)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        import torch
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = torch.from_numpy(np.stack([b[0] for b in batch]).astype(np.float32))
        pis_np = np.zeros((len(batch), ACTION_SIZE), dtype=np.float32)
        has_pi_np = np.ones(len(batch), dtype=np.float32)
        for i, b in enumerate(batch):
            if b[1] is None:
                has_pi_np[i] = 0.0
            elif isinstance(b[1], tuple):
                idx_arr, prob_arr = b[1]
                pis_np[i, idx_arr] = prob_arr
            else:
                pis_np[i] = b[1]
        pis = torch.from_numpy(pis_np)
        zs = torch.from_numpy(np.array([b[2] for b in batch], dtype=np.float32))
        has_pi = torch.from_numpy(has_pi_np)
        return states, pis, zs, has_pi


def train_epoch(
    model: AlphaZeroResNet,
    optimizer: torch.optim.Optimizer,
    replay_buffer: ReplayBuffer,
    batch_size: int = 64,
    steps: int = 20,
    device=None,
) -> Tuple[float, float, float]:
    """Run gradient steps over replay buffer samples; return (total_loss, policy_loss, value_loss)."""
    import torch
    import torch.nn.functional as F
    if device is None:
        device = torch.device("cpu")
    model.train()
    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0

    for _ in range(steps):
        states, target_pis, target_zs, has_pi = replay_buffer.sample(batch_size)
        states = states.to(device)
        target_pis = target_pis.to(device)
        target_zs = target_zs.to(device)
        has_pi = has_pi.to(device)

        logits, values = model(states)
        log_probs = F.log_softmax(logits, dim=-1)
        policy_loss = (-(target_pis * log_probs).sum(dim=-1) * has_pi).sum() / has_pi.sum().clamp_min(1.0)
        value_loss = F.mse_loss(values, target_zs)
        loss = policy_loss + value_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss_sum += float(loss.item())
        policy_loss_sum += float(policy_loss.item())
        value_loss_sum += float(value_loss.item())

    return (
        total_loss_sum / steps,
        policy_loss_sum / steps,
        value_loss_sum / steps,
    )


class EMAModel:
    """Shadow Exponential Moving Average (EMA) copy of AlphaZeroResNet."""

    def __init__(self, model: AlphaZeroResNet, decay: float = 0.99):
        self.decay = decay
        self.model = copy.deepcopy(model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def update(self, model: AlphaZeroResNet, step: int = None) -> None:
        import torch
        with torch.no_grad():
            d = self.decay if step is None else min(self.decay, (1.0 + step) / (10.0 + step))
            for ema_p, p in zip(self.model.parameters(), model.parameters()):
                ema_p.data.mul_(d).add_(p.data, alpha=1.0 - d)
            for ema_b, b in zip(self.model.buffers(), model.buffers()):
                if ema_b.is_floating_point():
                    ema_b.data.mul_(d).add_(b.data, alpha=1.0 - d)
                else:
                    ema_b.copy_(b)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict) -> None:
        self.model.load_state_dict(state_dict)
        self.model.eval()


def save_checkpoint(
    model: AlphaZeroResNet,
    path: str,
    total_transitions: int,
    iteration: int,
    optimizer: torch.optim.Optimizer = None,
    ema_model: EMAModel = None,
    best_score_rate: float = -1.0,
) -> None:
    import torch
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "in_channels": model.in_channels,
        "channels": model.channels,
        "num_blocks": model.num_blocks,
        "action_size": model.action_size,
        "policy_mode": model.policy_mode,
        "arch": getattr(model, "arch", "resnet"),
        "total_transitions": total_transitions,
        "iteration": iteration,
        "best_score_rate": best_score_rate,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if ema_model is not None:
        payload["ema_state_dict"] = ema_model.state_dict()
    torch.save(payload, path)


def _infer_policy_mode(ckpt: dict) -> str:
    if "policy_mode" in ckpt:
        return str(ckpt["policy_mode"])
    sd = ckpt.get("model_state_dict", {})
    return "flat" if "policy_fc.weight" in sd else "factored"


def _infer_arch(ckpt: dict) -> str:
    if "arch" in ckpt:
        return str(ckpt["arch"])
    sd = ckpt.get("model_state_dict", {})
    return "resmlp" if "policy_move.weight" in sd else "resnet"


def _build_model(arch: str, channels: int, num_blocks: int, policy_mode: str, in_channels: int = None, action_size: int = ACTION_SIZE):
    from alphazero_game import STATE_V2_DIM
    from alphazero_net import AlphaZeroResMLP, AlphaZeroResNet
    if arch == "resmlp":
        return AlphaZeroResMLP(
            in_features=in_channels or STATE_V2_DIM,
            hidden_dim=channels,
            num_blocks=num_blocks,
            action_size=action_size,
        )
    return AlphaZeroResNet(
        in_channels=in_channels or NUM_PLANES,
        channels=channels,
        num_blocks=num_blocks,
        action_size=action_size,
        policy_mode=policy_mode,
    )


def load_checkpoint(
    path: str,
    device=None,
    use_ema: bool = True,
):
    import torch
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    arch = _infer_arch(ckpt)
    model = _build_model(
        arch=arch,
        channels=ckpt.get("channels", 64),
        num_blocks=ckpt.get("num_blocks", 4),
        policy_mode=_infer_policy_mode(ckpt),
        in_channels=ckpt.get("in_channels"),
        action_size=ckpt.get("action_size", ACTION_SIZE),
    ).to(device)
    if use_ema and "ema_state_dict" in ckpt:
        model.load_state_dict(ckpt["ema_state_dict"])
    else:
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


_WORKER_MODEL = None
_WORKER_CFG = None
_WORKER_TEACHER = None


def _selfplay_worker(args):
    global _WORKER_MODEL, _WORKER_CFG, _WORKER_TEACHER
    (
        state_dict,
        arch,
        channels,
        num_blocks,
        policy_mode,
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
    ) = args
    import torch
    torch.set_num_threads(1)
    np.random.seed(seed)
    random.seed(seed)
    cfg = (arch, channels, num_blocks, policy_mode)
    if _WORKER_MODEL is None or _WORKER_CFG != cfg:
        _WORKER_MODEL = _build_model(arch, channels, num_blocks, policy_mode)
        _WORKER_CFG = cfg
    _WORKER_MODEL.load_state_dict(state_dict)
    _WORKER_MODEL.eval()
    mcts = AlphaZeroMCTS(
        _WORKER_MODEL,
        num_simulations=sims,
        batch_size=batch_size_mcts,
        use_tablebase=use_tablebase,
    )
    if is_dagger:
        if _WORKER_TEACHER is None:
            from nmm_engine4 import NMMGrandmasterEngine4
            _WORKER_TEACHER = NMMGrandmasterEngine4()
        transitions, _ = play_dagger_game(
            mcts,
            _WORKER_TEACHER,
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
    return transitions


def train_alphazero(
    iterations: int = 3,
    games_per_iter: int = 4,
    num_simulations: int = 25,
    epochs: int = 2,
    steps_per_epoch: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    channels: int = 64,
    num_blocks: int = 4,
    policy_mode: str = "factored",
    arch: str = "resmlp",
    checkpoint_path: str = "checkpoints/alphazero_nmm.pt",
    resume: bool = False,
    workers: int = 1,
    batch_size_mcts: int = 16,
    use_tablebase: bool = True,
    eval_every: int = 0,
    eval_games: int = 10,
    eval_sims: int = 100,
    eval_opening_plies: int = 2,
    ema_decay: float = 0.0,
    dagger_ratio: float = 0.0,
    dagger_depth: int = 5,
    dagger_time: float = 0.05,
    buffer_capacity: int = 200_000,
    gpu_server: bool = False,
    fast_sims: int = 0,
    full_playout_prob: float = 0.25,
    tree_reuse: bool = True,
    mirror_augment: bool = True,
) -> AlphaZeroResNet:
    import torch
    from alphazero_net import AlphaZeroResNet
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_iter = 1
    total_transitions = 0
    best_score_rate = -1.0
    ema_model = None

    if resume and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        channels = int(ckpt.get("channels", channels))
        num_blocks = int(ckpt.get("num_blocks", num_blocks))
        policy_mode = _infer_policy_mode(ckpt)
        arch = _infer_arch(ckpt)
        model = _build_model(
            arch=arch,
            channels=channels,
            num_blocks=num_blocks,
            policy_mode=policy_mode,
            in_channels=ckpt.get("in_channels"),
            action_size=ckpt.get("action_size", ACTION_SIZE),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = int(ckpt.get("iteration", 0)) + 1
        total_transitions = int(ckpt.get("total_transitions", 0))
        best_score_rate = float(ckpt.get("best_score_rate", -1.0))
        if ema_decay > 0.0:
            ema_model = EMAModel(model, decay=ema_decay)
            if "ema_state_dict" in ckpt:
                ema_model.load_state_dict(ckpt["ema_state_dict"])
        print(
            f"[Resume] Loaded {checkpoint_path} at iteration {start_iter - 1} "
            f"(arch={arch}, total_transitions={total_transitions}, policy={policy_mode}, ema_decay={ema_decay})",
            flush=True,
        )
    else:
        model = _build_model(arch, channels, num_blocks, policy_mode).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        if ema_decay > 0.0:
            ema_model = EMAModel(model, decay=ema_decay)

    replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    if start_iter > iterations:
        print(f"Checkpoint already at iteration {start_iter - 1} >= target {iterations}. Nothing to do.", flush=True)
        return model

    use_gpu_server = (workers > 1) and (gpu_server or device.type == "cuda")
    task_q = None
    result_q = None
    main_conns = []
    gpu_procs = []
    executor = None

    if use_gpu_server:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        for wid in range(workers):
            w_conn, m_conn = ctx.Pipe(duplex=True)
            p = ctx.Process(target=gpu_worker_loop, args=(wid, w_conn, task_q, result_q))
            p.start()
            w_conn.close()
            main_conns.append(m_conn)
            gpu_procs.append(p)
        print(f"[Server] Pipe-based inference server enabled ({workers} CPU workers -> {device})", flush=True)
    elif workers > 1:
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=200)

    try:
        for it in range(start_iter, iterations + 1):
            t0 = time.perf_counter()
            iter_transitions = 0
            actor_model = ema_model.model if ema_model is not None else model

            num_dagger = int(round(games_per_iter * dagger_ratio))
            if use_gpu_server:
                for g in range(games_per_iter):
                    task_q.put((
                        arch,
                        num_simulations,
                        batch_size_mcts,
                        use_tablebase,
                        g < num_dagger,
                        dagger_depth,
                        dagger_time,
                        (g % 2 == 0),
                        fast_sims,
                        full_playout_prob,
                        tree_reuse,
                        mirror_augment,
                        it * 10000 + g,
                    ))

                completed = 0
                while completed < games_per_iter:
                    while True:
                        try:
                            game_trans = result_q.get_nowait()
                        except queue.Empty:
                            break
                        replay_buffer.extend(game_trans)
                        iter_transitions += len(game_trans)
                        completed += 1
                        if completed % 16 == 0 or completed == games_per_iter:
                            print(
                                f"  [Iter {it}] games {completed}/{games_per_iter} ({time.perf_counter() - t0:.1f}s)",
                                flush=True,
                            )

                    if completed >= games_per_iter:
                        break

                    ready = mp_wait(main_conns, timeout=0.01)
                    if ready:
                        batch_conns = []
                        states_list = []
                        total_states = 0
                        for conn in ready:
                            arr = conn.recv()
                            batch_conns.append((conn, arr.shape[0]))
                            states_list.append(arr)
                            total_states += arr.shape[0]
                            if total_states >= 512:
                                break
                        states_np = np.concatenate(states_list, axis=0)
                        logits_all, vals_all = actor_model.predict_batch(states_np)
                        offset = 0
                        for conn, n in batch_conns:
                            conn.send((logits_all[offset:offset + n], vals_all[offset:offset + n]))
                            offset += n
            elif executor is not None:
                cpu_state = {k: v.cpu() for k, v in actor_model.state_dict().items()}
                tasks = [
                    (
                        cpu_state,
                        arch,
                        channels,
                        num_blocks,
                        policy_mode,
                        num_simulations,
                        batch_size_mcts,
                        use_tablebase,
                        g < num_dagger,
                        dagger_depth,
                        dagger_time,
                        (g % 2 == 0),
                        fast_sims,
                        full_playout_prob,
                        tree_reuse,
                        mirror_augment,
                        it * 10000 + g,
                    )
                    for g in range(games_per_iter)
                ]
                for game_trans in executor.map(_selfplay_worker, tasks):
                    replay_buffer.extend(game_trans)
                    iter_transitions += len(game_trans)
            else:
                from nmm_engine4 import NMMGrandmasterEngine4
                teacher = NMMGrandmasterEngine4() if num_dagger > 0 else None
                mcts = AlphaZeroMCTS(
                    actor_model,
                    num_simulations=num_simulations,
                    batch_size=batch_size_mcts,
                    use_tablebase=use_tablebase,
                )
                for g in range(games_per_iter):
                    if g < num_dagger:
                        game_trans, _ = play_dagger_game(
                            mcts,
                            teacher,
                            teacher_depth=dagger_depth,
                            teacher_time=dagger_time,
                            az_is_white=(g % 2 == 0),
                            mirror_augment=mirror_augment,
                        )
                    else:
                        game_trans, _ = play_selfplay_game(
                            mcts,
                            fast_sims=fast_sims,
                            full_playout_prob=full_playout_prob,
                            tree_reuse=tree_reuse,
                            mirror_augment=mirror_augment,
                        )
                    replay_buffer.extend(game_trans)
                    iter_transitions += len(game_trans)

            total_transitions += iter_transitions
            sp_time = time.perf_counter() - t0

            loss_info = (0.0, 0.0, 0.0)
            if len(replay_buffer) >= 8:
                for _ in range(epochs):
                    loss_info = train_epoch(
                        model, optimizer, replay_buffer,
                        batch_size=batch_size,
                        steps=steps_per_epoch,
                        device=device,
                    )
                if ema_model is not None:
                    ema_model.update(model, step=it)

            save_checkpoint(
                model,
                checkpoint_path,
                total_transitions,
                it,
                optimizer=optimizer,
                ema_model=ema_model,
                best_score_rate=best_score_rate,
            )
            print(
                f"[Iter {it}/{iterations}] self-play={iter_transitions} trans ({sp_time:.2f}s, workers={workers}, tb={use_tablebase}) | "
                f"total={total_transitions:,} | loss={loss_info[0]:.4f} "
                f"(pi={loss_info[1]:.4f}, v={loss_info[2]:.4f}) | saved={checkpoint_path}",
                flush=True,
            )

            if eval_every > 0 and (it % eval_every == 0 or it == iterations):
                from alphazero_eval import evaluate_vs_minimax
                stats = evaluate_vs_minimax(
                    checkpoint_path=checkpoint_path,
                    num_games=eval_games,
                    sims=eval_sims,
                    minimax_depth=7,
                    minimax_time=0.5,
                    batch_size_mcts=batch_size_mcts,
                    use_tablebase=use_tablebase,
                    opening_plies=eval_opening_plies,
                    use_ema=(ema_model is not None),
                )
                stats["iteration"] = it
                stats["total_transitions"] = total_transitions
                stats["timestamp"] = time.time()
                os.makedirs("checkpoints", exist_ok=True)
                with open("checkpoints/eval_history.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(stats) + "\n")

                if stats["score_rate"] > best_score_rate:
                    best_score_rate = stats["score_rate"]
                    best_path = os.path.join(os.path.dirname(checkpoint_path) or "checkpoints", "alphazero_best.pt")
                    shutil.copy2(checkpoint_path, best_path)
                    print(
                        f"[Best] New high score_rate={best_score_rate:.1f}% at iter {it} -> saved {best_path}",
                        flush=True,
                    )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if use_gpu_server:
            for _ in gpu_procs:
                task_q.put(None)
            for p in gpu_procs:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
            for conn in main_conns:
                conn.close()

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AlphaZero agent for Nine Men's Morris")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--games-per-iter", type=int, default=4)
    parser.add_argument("--sims", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/alphazero_nmm.pt")
    parser.add_argument("--resume", action="store_true", help="Resume training from --checkpoint")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size-mcts", type=int, default=16)
    parser.add_argument("--no-tablebase", action="store_true")
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-games", type=int, default=10)
    parser.add_argument("--eval-sims", type=int, default=100)
    parser.add_argument("--eval-opening-plies", type=int, default=2)
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Enable shadow EMA model when > 0 (e.g. 0.99)")
    parser.add_argument("--policy-mode", type=str, default="factored", choices=["factored", "flat"])
    parser.add_argument("--arch", type=str, default="resmlp", choices=["resmlp", "resnet"])
    parser.add_argument("--dagger-ratio", type=float, default=0.0, help="Fraction of games per iter played vs teacher")
    parser.add_argument("--dagger-depth", type=int, default=5)
    parser.add_argument("--dagger-time", type=float, default=0.05)
    parser.add_argument("--buffer-capacity", type=int, default=200_000)
    parser.add_argument("--gpu-server", action="store_true", help="Force centralized inference server (auto on CUDA)")
    parser.add_argument("--fast-sims", type=int, default=0, help="KataGo playout cap fast-sim budget (0=disabled)")
    parser.add_argument("--full-playout-prob", type=float, default=0.25, help="Probability of full --sims playout")
    parser.add_argument("--no-tree-reuse", action="store_true")
    parser.add_argument("--no-mirror-augment", action="store_true")
    args = parser.parse_args()

    train_alphazero(
        iterations=args.iterations,
        games_per_iter=args.games_per_iter,
        num_simulations=args.sims,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        channels=args.channels,
        num_blocks=args.blocks,
        policy_mode=args.policy_mode,
        arch=args.arch,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
        workers=args.workers,
        batch_size_mcts=args.batch_size_mcts,
        use_tablebase=not args.no_tablebase,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        eval_sims=args.eval_sims,
        eval_opening_plies=args.eval_opening_plies,
        ema_decay=args.ema_decay,
        dagger_ratio=args.dagger_ratio,
        dagger_depth=args.dagger_depth,
        dagger_time=args.dagger_time,
        buffer_capacity=args.buffer_capacity,
        gpu_server=args.gpu_server,
        fast_sims=args.fast_sims,
        full_playout_prob=args.full_playout_prob,
        tree_reuse=not args.no_tree_reuse,
        mirror_augment=not args.no_mirror_augment,
    )
