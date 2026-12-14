#!/usr/bin/env python3
"""Test that captures don't incorrectly affect drops_left display."""

import sys
sys.path.insert(0, '.')

from nmm_engine4 import update_drops_after_move

# Test case 1: White drop move (no capture)
print("Test 1: White drop move")
before = "xxxxxxxxxxxxxxxxxxxxxxx"  # Empty
after = "Wxxxxxxxxxxxxxxxxxxxxxx"   # White at 0
w_drops, b_drops = update_drops_after_move(before, after, 9, 9, True)
print(f"  Input: w_drops=9, b_drops=9")
print(f"  After White drops: w_drops={w_drops}, b_drops={b_drops}")
assert w_drops == 8 and b_drops == 9, f"Expected (8,9), got ({w_drops},{b_drops})"
print("  ✓ PASS\n")

# Test case 2: Black drop move (no capture)
print("Test 2: Black drop move")
before = "Wxxxxxxxxxxxxxxxxxxxxxx"  # White at 0
after = "WBxxxxxxxxxxxxxxxxxxxx"    # Black at 1
w_drops, b_drops = update_drops_after_move(before, after, 8, 9, False)
print(f"  Input: w_drops=8, b_drops=9")
print(f"  After Black drops: w_drops={w_drops}, b_drops={b_drops}")
assert w_drops == 8 and b_drops == 8, f"Expected (8,8), got ({w_drops},{b_drops})"
print("  ✓ PASS\n")

# Test case 3: White moves and captures Black (drops should NOT change)
print("Test 3: White movement with capture (no drops change)")
before = "WBWxxxxxxxxxxxxxxxxxxxxx"  # W at 0, B at 1, W at 2
after = "WxWxxxxxxxxxxxxxxxxxxxxx"   # B at 1 captured
w_drops, b_drops = update_drops_after_move(before, after, 5, 7, True)
print(f"  Input: w_drops=5, b_drops=7 (not dropping anymore)")
print(f"  After White moves+captures: w_drops={w_drops}, b_drops={b_drops}")
assert w_drops == 5 and b_drops == 7, f"Expected (5,7), got ({w_drops},{b_drops})"
print("  ✓ PASS - Capture didn't affect drops!\n")

# Test case 4: The exact scenario from user's bug report
# Black mills at 3,4,5, White at 17,18,19
# Move: Black places to complete mill at 3,4,5, captures White at 17
print("Test 4: Bug scenario - Black completes mill and captures")
before = "BxxxBBxxxxxxxxxxxxxxWWWB"   # B at 0,3,5,22; W at 17,18,19; B at 22
after = "BxxxBBxxxxxxxxxxxxxxxWWB"    # W at 17 captured
w_drops, b_drops = update_drops_after_move(before, after, 0, 1, False)
print(f"  Input: w_drops=0, b_drops=1")
print(f"  After Black moves+captures: w_drops={w_drops}, b_drops={b_drops}")
assert w_drops == 0 and b_drops == 1, f"Expected (0,1), got ({w_drops},{b_drops})"
print("  ✓ PASS - Capture didn't incorrectly increase White's drops!\n")

print("=" * 50)
print("All tests PASSED! Captures no longer affect drops_left.")
