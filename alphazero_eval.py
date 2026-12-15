"""
Evaluate a trained AlphaZero (ResNet + MCTS) agent against a depth-7 minimax/alpha-beta
bot (NMMGrandmasterEngine4) with alternating colors.
"""

import argparse
from collections import defaultdict
import os
import random
import time
from typing import Optional, Tuple
import torch

from alphazero_mcts import AlphaZeroMCTS, terminal_value
from alphazero_net import AlphaZeroResNet, get_legal_moves
from alphazero_train import load_checkpoint
from nmm_engine4 import NMMGrandmasterEngine4, bitboards_to_str, popcount
from toy_minimax import PurePythonMinimax


def _generate_opening_state(opening_plies: int, seed: int) -> Tuple[int, int, int, int, bool, int]:
    """Play opening_plies random legal moves and return (my_bb, opp_bb, my_drops, opp_drops, white_to_move, ply)."""
    rng = random.Random(seed)
    my_bb, opp_bb = 0, 0
    my_drops, opp_drops = 9, 9
    white_to_move = True
    ply = 0

    for _ in range(opening_plies):
        if terminal_value(my_bb, opp_bb, my_drops, opp_drops) is not None:
            break
        moves = get_legal_moves(my_bb, opp_bb, my_drops)
        if not moves:
            break
        move = moves[rng.randrange(len(moves))]
        new_my, new_opp, _, _, _ = move
        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0
        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        white_to_move = not white_to_move
        ply += 1

    return my_bb, opp_bb, my_drops, opp_drops, white_to_move, ply


def play_eval_game(
    mcts: AlphaZeroMCTS,
    minimax_engine: NMMGrandmasterEngine4,
    az_is_white: bool,
    minimax_depth: int = 7,
    minimax_time: float = 5.0,
    max_plies: int = 120,
    start_state: Optional[Tuple[int, int, int, int, bool, int]] = None,
    transcript: Optional[list] = None,
    tree_reuse: bool = True,
) -> str:
    """
    Play one full game from start_state (or empty board with 9 drops each).
    Returns 'AZ', 'Minimax', or 'Draw'.
    """
    from alphazero_game import encode_move
    if start_state is None:
        my_bb, opp_bb, my_drops, opp_drops, white_to_move, ply = 0, 0, 9, 9, True, 0
    else:
        my_bb, opp_bb, my_drops, opp_drops, white_to_move, ply = start_state
    history = defaultdict(int)
    az_tree = None

    while ply < max_plies:
        state_key = (my_bb, opp_bb, my_drops, opp_drops, white_to_move)
        history[state_key] += 1
        if history[state_key] >= 3:
            if transcript is not None:
                transcript.append(f"  -> Draw by 3-fold repetition at ply {ply}")
            return "Draw"

        current_is_az = (white_to_move == az_is_white)
        term = terminal_value(my_bb, opp_bb, my_drops, opp_drops)
        if term is not None:
            res = ("AZ" if current_is_az else "Minimax") if term > 0 else ("Minimax" if current_is_az else "AZ")
            if transcript is not None:
                transcript.append(f"  -> Terminal ({res}) at ply {ply}")
            return res

        info_str = ""
        if current_is_az:
            pi, moves, root = mcts.search(
                my_bb, opp_bb, my_drops, opp_drops,
                ply=ply,
                add_noise=False,
                root_node=az_tree if tree_reuse else None,
            )
            if moves:
                best_aid = max(moves.keys(), key=lambda a: root.children[a].visit_count)
                move = moves[best_aid]
                if transcript is not None:
                    q_val = -root.children[best_aid].q_value(mcts.virtual_loss)
                    info_str = f"q={q_val:+.3f} v={root.children[best_aid].visit_count}/{root.visit_count}"
                az_tree = root.children[best_aid] if tree_reuse else None
            else:
                move = None
                az_tree = None
        else:
            minimax_engine.iterative_deepening(
                my_bb, opp_bb, my_drops, opp_drops,
                target_depth=minimax_depth,
                time_allowed=minimax_time,
            )
            move = minimax_engine.best_root_move
            info_str = f"d={minimax_depth}"
            if tree_reuse and az_tree is not None and move is not None and az_tree.is_expanded:
                aid = encode_move(my_bb, opp_bb, move)
                az_tree = az_tree.children.get(aid)
            else:
                az_tree = None

        if move is None:
            res = "Minimax" if current_is_az else "AZ"
            if transcript is not None:
                transcript.append(f"  -> No legal move ({res}) at ply {ply}")
            return res

        new_my, new_opp, is_cap, src, dst = move
        if transcript is not None:
            w_bb, b_bb = (new_my, new_opp) if white_to_move else (new_opp, new_my)
            side = "W" if white_to_move else "B"
            who = "AZ" if current_is_az else "MM"
            cap_str = f" x{(opp_bb & ~new_opp).bit_length() - 1}" if is_cap else ""
            src_str = "drop" if src < 0 else str(src)
            transcript.append(
                f"  ply {ply:3d} [{side}/{who}] {src_str}->{dst}{cap_str} ({info_str}) | "
                f"W:{popcount(w_bb)} B:{popcount(b_bb)} | {bitboards_to_str(w_bb, b_bb)}"
            )

        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0

        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        white_to_move = not white_to_move
        ply += 1

    if transcript is not None:
        transcript.append(f"  -> Draw by max_plies ({max_plies})")
    return "Draw"


def play_arena_game(
    mcts_a: AlphaZeroMCTS,
    mcts_b: AlphaZeroMCTS,
    a_is_white: bool,
    max_plies: int = 120,
    start_state: Optional[Tuple[int, int, int, int, bool, int]] = None,
) -> str:
    """Play one head-to-head game between two MCTS agents. Returns 'A', 'B', or 'Draw'."""
    if start_state is None:
        my_bb, opp_bb, my_drops, opp_drops, white_to_move, ply = 0, 0, 9, 9, True, 0
    else:
        my_bb, opp_bb, my_drops, opp_drops, white_to_move, ply = start_state
    history = defaultdict(int)

    while ply < max_plies:
        state_key = (my_bb, opp_bb, my_drops, opp_drops, white_to_move)
        history[state_key] += 1
        if history[state_key] >= 3:
            return "Draw"

        current_is_a = (white_to_move == a_is_white)
        term = terminal_value(my_bb, opp_bb, my_drops, opp_drops)
        if term is not None:
            if term > 0:
                return "A" if current_is_a else "B"
            return "B" if current_is_a else "A"

        agent = mcts_a if current_is_a else mcts_b
        move, _ = agent.select_move(
            my_bb, opp_bb, my_drops, opp_drops,
            ply=ply,
            temperature=0.0,
            add_noise=False,
        )
        if move is None:
            return "B" if current_is_a else "A"

        new_my, new_opp, _, _, _ = move
        next_my_drops = opp_drops
        next_opp_drops = my_drops - 1 if my_drops > 0 else 0
        my_bb, opp_bb = new_opp, new_my
        my_drops, opp_drops = next_my_drops, next_opp_drops
        white_to_move = not white_to_move
        ply += 1

    return "Draw"


def evaluate_vs_minimax(
    checkpoint_path: str = "checkpoints/alphazero_nmm.pt",
    num_games: int = 10,
    sims: int = 25,
    minimax_depth: int = 7,
    minimax_time: float = 2.0,
    batch_size_mcts: int = 16,
    use_tablebase: bool = True,
    opening_plies: int = 0,
    opening_seed: int = 42,
    use_ema: bool = True,
    log_games: str = "",
    opponent: str = "grandmaster",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if os.path.exists(checkpoint_path):
        model = load_checkpoint(checkpoint_path, device=device, use_ema=use_ema)
        print(f"Loaded AlphaZero checkpoint: {checkpoint_path} (use_ema={use_ema})", flush=True)
    else:
        model = AlphaZeroResNet().to(device)
        model.eval()
        print(f"Checkpoint not found at {checkpoint_path}; using untrained AlphaZeroResNet.", flush=True)

    mcts = AlphaZeroMCTS(
        model,
        num_simulations=sims,
        batch_size=batch_size_mcts,
        use_tablebase=use_tablebase,
    )
    if opponent == "toy":
        minimax_engine = PurePythonMinimax()
        opponent_label = f"Depth-{minimax_depth} Pure-Python Minimax"
    else:
        minimax_engine = NMMGrandmasterEngine4()
        opponent_label = f"Depth-{minimax_depth} Minimax"

    az_wins = 0
    minimax_wins = 0
    draws = 0

    log_handle = open(log_games, "w", encoding="utf-8") if log_games else None
    t0 = time.perf_counter()
    try:
        for game_idx in range(num_games):
            az_is_white = (game_idx % 2 == 0)
            start_state = (
                _generate_opening_state(opening_plies, opening_seed + (game_idx // 2))
                if opening_plies > 0
                else None
            )
            transcript = [] if log_handle is not None else None
            result = play_eval_game(
                mcts,
                minimax_engine,
                az_is_white=az_is_white,
                minimax_depth=minimax_depth,
                minimax_time=minimax_time,
                start_state=start_state,
                transcript=transcript,
            )
            if result == "AZ":
                az_wins += 1
            elif result == "Minimax":
                minimax_wins += 1
            else:
                draws += 1

            side = "White" if az_is_white else "Black"
            print(f"  Game {game_idx + 1}/{num_games} (AZ={side}): {result}", flush=True)
            if log_handle is not None:
                log_handle.write(f"=== Game {game_idx + 1}/{num_games} (AZ={side}) -> {result} ===\n")
                for line in transcript:
                    log_handle.write(line + "\n")
                log_handle.write("\n")
                log_handle.flush()
    finally:
        if log_handle is not None:
            log_handle.close()

    elapsed = time.perf_counter() - t0
    score = az_wins + 0.5 * draws
    win_rate = (az_wins / num_games) * 100.0 if num_games > 0 else 0.0
    score_rate = (score / num_games) * 100.0 if num_games > 0 else 0.0

    print("=" * 60, flush=True)
    print(
        f"AlphaZero vs {opponent_label} "
        f"({num_games} games, opening_plies={opening_plies}, {elapsed:.2f}s)",
        flush=True,
    )
    print(f"  AZ Wins: {az_wins} | Minimax Wins: {minimax_wins} | Draws: {draws}", flush=True)
    print(f"  AZ Win Rate: {win_rate:.1f}% | Score Rate: {score_rate:.1f}%", flush=True)
    print("=" * 60, flush=True)
    return {
        "az_wins": az_wins,
        "minimax_wins": minimax_wins,
        "draws": draws,
        "win_rate": win_rate,
        "score_rate": score_rate,
        "opening_plies": opening_plies,
    }


def evaluate_vs_checkpoint(
    checkpoint_a: str,
    checkpoint_b: str,
    num_games: int = 20,
    sims: int = 50,
    batch_size_mcts: int = 16,
    use_tablebase: bool = True,
    opening_plies: int = 2,
    opening_seed: int = 42,
    use_ema: bool = True,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a = load_checkpoint(checkpoint_a, device=device, use_ema=use_ema)
    model_b = load_checkpoint(checkpoint_b, device=device, use_ema=use_ema)
    print(f"Arena: A={checkpoint_a} vs B={checkpoint_b} (use_ema={use_ema})", flush=True)

    mcts_a = AlphaZeroMCTS(model_a, num_simulations=sims, batch_size=batch_size_mcts, use_tablebase=use_tablebase)
    mcts_b = AlphaZeroMCTS(model_b, num_simulations=sims, batch_size=batch_size_mcts, use_tablebase=use_tablebase)

    a_wins = 0
    b_wins = 0
    draws = 0

    t0 = time.perf_counter()
    for game_idx in range(num_games):
        a_is_white = (game_idx % 2 == 0)
        start_state = (
            _generate_opening_state(opening_plies, opening_seed + (game_idx // 2))
            if opening_plies > 0
            else None
        )
        result = play_arena_game(mcts_a, mcts_b, a_is_white=a_is_white, start_state=start_state)
        if result == "A":
            a_wins += 1
        elif result == "B":
            b_wins += 1
        else:
            draws += 1

        side = "White" if a_is_white else "Black"
        print(f"  Game {game_idx + 1}/{num_games} (A={side}): {result}", flush=True)

    elapsed = time.perf_counter() - t0
    score = a_wins + 0.5 * draws
    win_rate = (a_wins / num_games) * 100.0 if num_games > 0 else 0.0
    score_rate = (score / num_games) * 100.0 if num_games > 0 else 0.0

    print("=" * 60, flush=True)
    print(f"Arena ({num_games} games, sims={sims}, opening_plies={opening_plies}, {elapsed:.2f}s)", flush=True)
    print(f"  A Wins: {a_wins} | B Wins: {b_wins} | Draws: {draws}", flush=True)
    print(f"  A Win Rate: {win_rate:.1f}% | A Score Rate: {score_rate:.1f}%", flush=True)
    print("=" * 60, flush=True)
    return {
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "win_rate": win_rate,
        "score_rate": score_rate,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AlphaZero vs depth-7 minimax or another checkpoint")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/alphazero_nmm.pt")
    parser.add_argument("--vs-checkpoint", type=str, default="", help="Optional second checkpoint for head-to-head Arena")
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--sims", type=int, default=25)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--minimax-time", type=float, default=1.0)
    parser.add_argument("--batch-size-mcts", type=int, default=16)
    parser.add_argument("--no-tablebase", action="store_true")
    parser.add_argument("--opening-plies", type=int, default=0, help="Random opening plies (paired across White/Black)")
    parser.add_argument("--opening-seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true", help="Ignore ema_state_dict if present in checkpoint")
    parser.add_argument("--log-games", type=str, default="", help="Optional path to write move-by-move game transcripts")
    parser.add_argument("--opponent", type=str, default="grandmaster", choices=["grandmaster", "toy"], help="Minimax opponent: 'grandmaster' (Cython) or 'toy' (pure-Python baseline)")
    args = parser.parse_args()

    if args.vs_checkpoint:
        evaluate_vs_checkpoint(
            checkpoint_a=args.checkpoint,
            checkpoint_b=args.vs_checkpoint,
            num_games=args.games,
            sims=args.sims,
            batch_size_mcts=args.batch_size_mcts,
            use_tablebase=not args.no_tablebase,
            opening_plies=args.opening_plies,
            opening_seed=args.opening_seed,
            use_ema=not args.no_ema,
            log_games=args.log_games,
            opponent=args.opponent,
        )
    else:
        evaluate_vs_minimax(
            checkpoint_path=args.checkpoint,
            num_games=args.games,
            sims=args.sims,
            minimax_depth=args.depth,
            minimax_time=args.minimax_time,
            batch_size_mcts=args.batch_size_mcts,
            use_tablebase=not args.no_tablebase,
            opening_plies=args.opening_plies,
            opening_seed=args.opening_seed,
            use_ema=not args.no_ema,
            log_games=args.log_games,
            opponent=args.opponent,
        )
