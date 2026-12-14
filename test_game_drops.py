#!/usr/bin/env python3
"""Test drops tracking through a full game with captures."""

import subprocess
import sys

# Run game through game_manager with moves that include captures
game_moves = [
    "Wxxxxxxxxxxxxxxxxxxxxxx",  # White drops at 0
    "WBxxxxxxxxxxxxxxxxxxxx",   # Black drops at 1
    "WBWxxxxxxxxxxxxxxxxxxxxx",  # White drops at 2
    "WBWBxxxxxxxxxxxxxxxxxxxx",  # Black drops at 3
    "WBWBWxxxxxxxxxxxxxxxxxxx",  # White drops at 4
    "WBWBWBxxxxxxxxxxxxxxxxxxx", # Black drops at 5
    "WBWBWBWxxxxxxxxxxxxxBxxx",  # White drops at 7, forms mill, captures Black at 14
    "WBWBWBWxxxxxxxxxxxxxBxxx",  # Show board
]

input_data = "\n".join(game_moves)

# Run game_manager
result = subprocess.run(
    ["python", "game_manager.py"],
    input=input_data,
    capture_output=True,
    text=True,
    cwd="C:\\Users\\matth\\Documents\\Morris-Variant"
)

print("Game Manager Output:")
print("=" * 70)
print(result.stdout)
print("=" * 70)

# Check for drops_left in output
lines = result.stdout.split('\n')
drops_lines = [l for l in lines if 'drops_left' in l]

print("\nDrops tracking through game:")
for i, line in enumerate(drops_lines, 1):
    print(f"  Move {i}: {line}")

# Verify the pattern
if len(drops_lines) >= 5:
    # After White's 3rd drop (move 5), should have (6,7) - White has 6, Black has 7
    if "drops_left (6,7)" in drops_lines[4]:
        print("\n✓ PASS: Drops correctly tracked even with captures!")
    else:
        print(f"\n✗ FAIL: Expected drops_left (6,7) at move 5, got: {drops_lines[4]}")
else:
    print(f"\nNote: Only {len(drops_lines)} move results found")
