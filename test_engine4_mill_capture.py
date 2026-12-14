#!/usr/bin/env python3
"""
Regression test for engine4 mill capture legality.

Tests that when all opponent pieces are in mills, no capture is generated.
Based on the bug report: Black's move from BxxxBBxxxxxxxxxxBWWWBBB was
generating an illegal capture of a mill-protected White piece.
"""

import sys

try:
    from nmm_engine4_c import (
        generate_drop_moves_c,
        generate_midgame_moves_c,
        generate_drop_captures_c,
        generate_midgame_captures_c,
    )
    from nmm_engine4 import str_to_bitboards, bitboards_to_str
except Exception as e:
    print(f"ERROR: failed to import engine4. Ensure nmm_engine4_c is built.\n{e}")
    sys.exit(1)


def test_drop_phase_all_mills():
    """Test drop phase: all opponent pieces in mills -> no capture moves."""
    print("Test 1: Drop phase with all opponent pieces in mills")
    
    # Scenario: My side drops and forms a mill, but all opponent pieces are protected
    # Set up: opponent has 3 pieces forming a mill
    w_bb, b_bb = str_to_bitboards("Wxxxxxxxxxxxxxxxx" + "xxxBBB" + "xxxxxxx")
    
    # White (my_bb=w_bb) drops at position 7 to form a mill at positions 5,6,7
    my_bb = w_bb | (1 << 7)
    opp_bb = b_bb
    
    # Generate all moves (including non-captures)
    moves = generate_drop_moves_c(my_bb, opp_bb)
    
    # Count capture moves
    capture_moves = [m for m in moves if m[2]]  # is_cap == True
    
    print(f"  Generated {len(moves)} total moves")
    print(f"  Generated {len(capture_moves)} capture moves")
    
    if capture_moves:
        print("  ERROR: Found capture moves when all opponent pieces are in mills!")
        for m in capture_moves:
            print(f"    Capture: {m}")
        return False
    
    print("  PASS: No illegal captures when all opponent pieces in mills")
    return True


def test_midgame_all_mills():
    """Test midgame phase: all opponent pieces in mills -> no capture moves."""
    print("\nTest 2: Midgame phase with all opponent pieces in mills")
    
    # Scenario: both sides have 3+ pieces, opponent's pieces form mills
    # White: pieces at 0, 8, 20 (form a vertical mill)
    # Black: pieces at 3, 4, 5 (form a horizontal mill)
    w_bb = (1 << 0) | (1 << 8) | (1 << 20)
    b_bb = (1 << 3) | (1 << 4) | (1 << 5)
    
    # White (my_bb) moves from 0 to 1 and forms mill at 1,2,4
    # First set up so white can move: add piece at 2 and 4
    w_bb = (1 << 1) | (1 << 2) | (1 << 4)
    
    # After moving from 1, white is at 0,2,4 (forms a mill at 0,1,2)
    # Actually, let me set this up more carefully. 
    # Initial: White at positions forming one completed mill + one piece
    # White: 0,1,2 (mill), 8 (extra piece)
    # Black: 3,4,5 (mill), 9 (extra piece)
    
    w_bb = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 8)
    b_bb = (1 << 3) | (1 << 4) | (1 << 5) | (1 << 9)
    
    # White moves from 8 to 20 (neighbor move in midgame)
    # and forms a new mill with pieces at different positions
    # Let's set up: White moves to form mill at 14,15,16
    w_bb = (1 << 14) | (1 << 15) | (1 << 16) | (1 << 17)
    
    # Generate moves (captures)
    moves = generate_midgame_captures_c(w_bb, b_bb)
    
    print(f"  Generated {len(moves)} capture moves in midgame")
    
    if moves:
        print("  ERROR: Found capture moves when all opponent pieces are in mills!")
        for m in moves:
            print(f"    Capture: {m}")
        return False
    
    print("  PASS: No illegal captures in midgame when opponent pieces in mills")
    return True


def test_user_scenario():
    """Test the exact scenario from the bug report."""
    print("\nTest 3: User's exact scenario (Black's illegal capture)")
    
    # Before Black's move: BxxxBBxxxxxxxxxxBWWWBBB
    # Black moved to form mill, attempting to capture at b5[17]
    board_before = "BxxxBBxxxxxxxxxxBWWWBBB"
    w_bb_before, b_bb_before = str_to_bitboards(board_before)
    
    # Black's move: slide a0[0] -> b1[3] (forms mill 3,4,5)
    # After slide, board would be: xxxBBBxxxxxxxxxxBWWWBBB
    # White pieces remaining: 17,18,19 (form a mill at b5,d5,f5)
    
    w_bb_after = (1 << 17) | (1 << 18) | (1 << 19)
    b_bb_after_without_capture = (1 << 3) | (1 << 4) | (1 << 5)  # from the slide
    
    # Black formed a mill at 3,4,5, so it can attempt to capture
    # But all White pieces (17,18,19) are in a mill, so no capture should be legal
    
    my_bb = b_bb_after_without_capture  # Black's pieces after forming mill
    opp_bb = w_bb_after  # White's pieces
    
    # Generate all moves (midgame context - both sides have dropped)
    moves = generate_midgame_moves_c(my_bb, opp_bb)
    
    # Filter for capture moves
    capture_moves = [m for m in moves if m[2]]
    
    print(f"  Black formed mill at 3,4,5")
    print(f"  White pieces all in mill at 17,18,19")
    print(f"  Generated {len(moves)} total moves")
    print(f"  Generated {len(capture_moves)} capture moves")
    
    if capture_moves:
        print("  ERROR: Black can illegally capture White mill piece!")
        for m in capture_moves:
            new_w, new_b, is_cap, src, dst = m
            print(f"    Move: src={src} dst={dst}, capture={is_cap}")
            board_after = bitboards_to_str(new_w, new_b)
            print(f"    Board: {board_after}")
        return False
    
    print("  PASS: Black cannot capture when all White pieces in mills")
    return True


def main():
    all_ok = True
    all_ok &= test_drop_phase_all_mills()
    all_ok &= test_midgame_all_mills()
    all_ok &= test_user_scenario()
    
    if all_ok:
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED: Mill capture fix is working correctly")
        print("=" * 60)
        return 0
    else:
        print("\n" + "=" * 60)
        print("TESTS FAILED: Some moves are still illegal")
        print("=" * 60)
        return 1


if __name__ == '__main__':
    sys.exit(main())
