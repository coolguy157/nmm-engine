"""Asynchronous game manager for Morris-Variant move validation.

Features:
- Accept moves interactively from stdin.
- Optionally tail an inbox file for asynchronously appended moves.
- Validate every transition with StrictNMMValidator.
- Print a formatted board after each accepted move.

A move is represented as a full 23-char board string using only W/B/x.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pretty_print import to_table
from validator import StrictNMMValidator


EMPTY_BOARD = "x" * 23


def is_board_string(value: str) -> bool:
    return len(value) == 23 and all(ch in "WBx" for ch in value)


@dataclass
class GameState:
    board: str = EMPTY_BOARD
    check_player: bool = True
    validator: StrictNMMValidator = field(default_factory=StrictNMMValidator)
    history: list[str] = field(default_factory=lambda: [EMPTY_BOARD])

    @property
    def move_count(self) -> int:
        """Returns the number of moves made (history length - 1 for initial board)."""
        return len(self.history) - 1

    def reset(self, board: str = EMPTY_BOARD) -> None:
        self.board = board
        self.validator.reset()
        self.history = [board]

    def apply_move(self, next_board: str) -> tuple[bool, str]:
        ok, msg = self.validator.validate_transition(self.board, next_board, checkPlayer=self.check_player)
        if not ok:
            return False, msg
        self.board = next_board
        self.history.append(next_board)
        return True, msg

    def undo(self) -> bool:
        if len(self.history) <= 1:
            return False
        self.history.pop()
        self.board = self.history[-1]
        # Rebuild validator state deterministically from remaining history.
        self.validator.reset()
        for i in range(1, len(self.history)):
            prev_b = self.history[i - 1]
            cur_b = self.history[i]
            ok, _ = self.validator.validate_transition(prev_b, cur_b, checkPlayer=self.check_player)
            if not ok:
                # If reconstruction fails unexpectedly, reset to safe baseline.
                self.reset(self.board)
                return False
        return True


async def stdin_producer(queue: asyncio.Queue[str]) -> None:
    while True:
        line = await asyncio.to_thread(input, "gm> ")
        await queue.put(line.strip())


async def inbox_producer(queue: asyncio.Queue[str], inbox: Path, poll_interval: float = 0.2) -> None:
    inbox.parent.mkdir(parents=True, exist_ok=True)
    inbox.touch(exist_ok=True)

    with inbox.open("r", encoding="utf-8", errors="ignore") as handle:
        handle.seek(0, 2)
        while True:
            line = handle.readline()
            if not line:
                await asyncio.sleep(poll_interval)
                continue
            line = line.strip()
            if line:
                await queue.put(line)


def print_board(board: str, move_count: int = 0) -> None:
    print(f"Move {move_count}:")
    print(to_table(board))


def print_help() -> None:
    print("Commands:")
    print("  <BOARD>               Apply a move as a full 23-char board string")
    print("  move <BOARD>          Same as above")
    print("  set <BOARD>           Force set current board (no validation, resets history)")
    print("  show                  Print current board")
    print("  undo                  Undo last accepted move")
    print("  check on|off          Toggle turn-alternation checks")
    print("  reset                 Reset to empty board")
    print("  help                  Show this help")
    print("  quit                  Exit")


async def command_consumer(queue: asyncio.Queue[str], state: GameState) -> None:
    print("Game manager started.")
    print("Enter `help` for commands.")
    print("Current board:")
    print_board(state.board, state.move_count)

    while True:
        raw = await queue.get()
        if not raw:
            continue

        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"quit", "exit"}:
            print("Exiting game manager.")
            return

        if cmd == "help":
            print_help()
            continue

        if cmd == "show":
            print_board(state.board, state.move_count)
            continue

        if cmd == "reset":
            state.reset(EMPTY_BOARD)
            print("State reset to empty board.")
            print_board(state.board, state.move_count)
            continue

        if cmd == "undo":
            if state.undo():
                print("Undo accepted.")
                print_board(state.board, state.move_count)
            else:
                print("Cannot undo.")
            continue

        if cmd == "check":
            v = arg.lower()
            if v == "on":
                state.check_player = True
                print("Turn check enabled.")
            elif v == "off":
                state.check_player = False
                print("Turn check disabled.")
            else:
                print("Usage: check on|off")
            continue

        if cmd == "set":
            if not is_board_string(arg):
                print("Invalid board for set. Expect 23 chars from W/B/x.")
                continue
            state.reset(arg)
            print("Board force-set.")
            print_board(state.board, state.move_count)
            continue

        if cmd == "move":
            candidate = arg
        else:
            candidate = raw

        if not is_board_string(candidate):
            print("Invalid input. Use a 23-char board string or `help`.")
            continue

        ok, msg = state.apply_move(candidate)
        if not ok:
            print(f"Validation failed: {msg}")
            print("Current board unchanged:")
            print_board(state.board, state.move_count)
            continue

        print(f"Accepted: {msg}")
        print_board(state.board, state.move_count)


async def main_async(start_board: str, inbox: Optional[Path]) -> int:
    state = GameState(board=start_board, history=[start_board])
    state.validator.reset()

    queue: asyncio.Queue[str] = asyncio.Queue()

    tasks = [asyncio.create_task(stdin_producer(queue))]
    if inbox is not None:
        tasks.append(asyncio.create_task(inbox_producer(queue, inbox)))

    try:
        await command_consumer(queue, state)
        return 0
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Asynchronous move manager with validation.")
    parser.add_argument("--start-board", default=EMPTY_BOARD, help="Initial board string (23 chars W/B/x)")
    parser.add_argument(
        "--inbox",
        type=Path,
        default=None,
        help="Optional text file to tail for incoming commands/boards",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not is_board_string(args.start_board):
        raise ValueError("--start-board must be a 23-char board string using only W/B/x")
    return asyncio.run(main_async(args.start_board, args.inbox))


if __name__ == "__main__":
    raise SystemExit(main())
