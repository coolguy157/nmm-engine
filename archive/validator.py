import re
import os
import sys

# --- IMPORT ENGINE CONSTANTS ---
try:
    from nmm_engine import (
        str_to_bitboards, popcount, NEIGHBORS_MASKS, 
        MILL_MASKS_BY_POS, ALL_MILL_MASKS
    )
except ImportError:
    print("Error: Could not find nmm_engine.py in the same folder.")
    print("Please ensure nmm_engine.py is accessible to import the board definitions.")
    sys.exit(1)

class StrictNMMValidator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_player = None
        self.white_drops_completed = 0
        self.black_drops_completed = 0

    def is_in_mill(self, bb, pos):
        for m_mask in MILL_MASKS_BY_POS[pos]:
            if (bb & m_mask) == m_mask: 
                return True
        return False

    def has_only_mills(self, bb):
        for i in range(23):
            if (bb & (1 << i)) and not self.is_in_mill(bb, i):
                return False
        return True

    def validate_transition(self, prev_str, curr_str, checkPlayer=True):
        pw, pb = str_to_bitboards(prev_str)
        cw, cb = str_to_bitboards(curr_str)
        
        w_add_cnt = popcount(cw & ~pw)
        w_rem_cnt = popcount(pw & ~cw)
        b_add_cnt = popcount(cb & ~pb)
        b_rem_cnt = popcount(pb & ~cb)
        
        # 1. Determine Actor purely by piece additions
        if w_add_cnt == 1 and b_add_cnt == 0:
            player = "W"
            my_p, my_c, opp_p, opp_c = pw, cw, pb, cb
            my_add, my_rem = w_add_cnt, w_rem_cnt
        elif b_add_cnt == 1 and w_add_cnt == 0:
            player = "B"
            my_p, my_c, opp_p, opp_c = pb, cb, pw, cw
            my_add, my_rem = b_add_cnt, b_rem_cnt
        elif w_add_cnt == 0 and b_add_cnt == 0:
            return False, "Desync/Undo: Pieces vanished or board unchanged without any valid placement/move"
        else:
            return False, f"Desync: Complex board modification (W added {w_add_cnt}, B added {b_add_cnt})"

        # 2. Check turn alternation
        if checkPlayer and (player == self.last_player):
            return False, f"Turn Violation: {player} took two turns in a row"

        # 3. Form Validation (Placement vs Move Phase)
        if my_add == 1 and my_rem == 0:
            action_name = "Placement"
            # In NMM you can only place 9 pieces max
            if (player == "W" and self.white_drops_completed >= 9) or (player == "B" and self.black_drops_completed >= 9):
                return False, f"Placement Limit Exceeded: {player} has already placed 9 pieces"
            dst = (my_c & ~my_p).bit_length() - 1

            # Increment drop counter for this player
            if player == "W":
                self.white_drops_completed += 1
            else:
                self.black_drops_completed += 1
            
        elif my_add == 1 and my_rem == 1:
            action_name = "Move"
            
            # Enforce full-drop phase: both players must have completed exactly 9 drops
            # before any moves are made (no early moving during placement).
            if self.white_drops_completed != 9 or self.black_drops_completed != 9:
                return False, (
                    f"Move Phase Violation: both players must complete exactly 9 drops "
                    f"before any moves are made (W drops={self.white_drops_completed}, B drops={self.black_drops_completed})"
                )
            
            # You can't move if you've already lost
            if popcount(my_p) < 3:
                return False, f"Illegal Move: {player} has less than 3 pieces (Game Over)"
                
            src = (my_p & ~my_c).bit_length() - 1
            dst = (my_c & ~my_p).bit_length() - 1
            
            # Hopping Rule: Required to be adjacent unless they only have 3 pieces left
            if popcount(my_p) > 3 and not (NEIGHBORS_MASKS[src] & (1 << dst)):
                return False, f"Illegal Jump: {player} {src}->{dst} (Must be adjacent)"
        else:
            return False, f"Invalid Action Mechanics (Added {my_add}, Removed {my_rem})"

        # 4. Mill & Capture Logic
        formed_mill = self.is_in_mill(my_c, dst)
        captured = opp_p & ~opp_c
        cap_cnt = popcount(captured)
        
        if formed_mill:
            if cap_cnt != 1:
                return False, f"{player} closed a mill but did not remove exactly 1 piece"
            cap_pos = captured.bit_length() - 1
            # When a mill is formed, can only capture an isolated (non-mill) piece
            if self.is_in_mill(opp_p, cap_pos):
                return False, f"Illegal Capture: {player} formed a mill but captured a piece already in a mill (must capture isolated piece)"
        else:
            if cap_cnt > 0:
                return False, f"Illegal Removal: {player} removed a piece without forming a mill"

        self.last_player = player
        
        # Build descriptive success string
        action_desc = f"{player} {action_name}"
        if cap_cnt > 0:
            action_desc += " with Capture"
            
        return True, f"{action_desc} Accepted"

    def process_game_file(self, filename):
        """Process a clean game file (one board state per line)."""
        if not os.path.exists(filename):
            print(f"Error: {filename} not found.")
            return

        with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        if not lines:
            print("No board strings found in file.")
            return

        self.reset()
        game_name = os.path.basename(filename)
        print(f"\n=== VALIDATING {game_name} ===")
        error_found = False

        for i, board_state in enumerate(lines):
            if not is_board_string(board_state):
                print(f"Move {i:02}[Line {i+1}]: ❌ INVALID FORMAT: '{board_state[:20]}...'")
                error_found = True
                break

            if i == 0:
                print(f"Start 00: ✅ Board Initialization")
                continue

            prev_board = lines[i-1]
            success, msg = self.validate_transition(prev_board, board_state)

            if not success:
                print(f"Move {i:02} [Line {i+1}]: ❌ LOGIC ANOMALY: {msg}")
                print(f"   Prev : {prev_board}")
                print(f"   State: {board_state}")
                error_found = True
                break
            else:
                print(f"Move {i:02}[Line {i+1}]: ✅ {msg}")

        if not error_found:
            print(f"Result: {game_name} validated successfully without anomalies.")

    def process_games_directory(self, directory='games'):
        """Process all game files in a directory."""
        if not os.path.isdir(directory):
            print(f"Error: Directory {directory} not found.")
            return

        game_files = sorted([f for f in os.listdir(directory) if f.startswith('game') and f.endswith('.txt')])
        
        for game_file in game_files:
            filepath = os.path.join(directory, game_file)
            self.process_game_file(filepath)

def is_board_string(board_str):
    """Check if string is a valid 23-char board."""
    return len(board_str) == 23 and all(ch in "WBx" for ch in board_str)

if __name__ == "__main__":
    validator = StrictNMMValidator()
    validator.process_games_directory('games')