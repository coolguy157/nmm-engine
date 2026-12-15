import sys
import re
from collections import defaultdict

def main():
    # Read log content from a file (if provided) or standard input
    with open('games.log', 'r') as f:
        log_text = f.read()
    # Dictionary to hold the game text blocks grouped by position
    positions = defaultdict(list)
    
    current_block =[]
    pos_num = None
    winner = None

    # Parse the log file
    for line in log_text.splitlines():
        # Match the start of a new game chunk (e.g. "[1000/1006] Position 488...")
        if re.search(r'\[\d+/\d+\] Position \d+', line):
            # Save the previous block if it exists
            if current_block and pos_num is not None:
                positions[pos_num].append({
                    'winner': winner,
                    'text': '\n'.join(current_block).strip()
                })
            
            # Start tracking a new block
            current_block = [line]
            m_pos = re.search(r'Position (\d+)', line)
            pos_num = m_pos.group(1) if m_pos else None
            winner = None
        else:
            if line.strip() or current_block:
                current_block.append(line)
                
            # Extract the winner from the current line
            m_win = re.search(r'Winner:\s*([A-Za-z0-9]+)', line)
            if m_win:
                winner = m_win.group(1).upper()

    # Save the very last block
    if current_block and pos_num is not None:
        positions[pos_num].append({
            'winner': winner,
            'text': '\n'.join(current_block).strip()
        })

    asymmetric_positions = {}
    symmetric_positions = {}
    incomplete_positions = {}

    # Evaluate the pairs
    for pos, games in positions.items():
        # Only evaluate complete pairs (2 games per position)
        if len(games) != 2:
            incomplete_positions[pos] = games
            continue
            
        new_score = 0.0
        old_score = 0.0
        
        # Tally the points
        for g in games:
            if g['winner'] == 'NEW':
                new_score += 1.0
            elif g['winner'] == 'OLD':
                old_score += 1.0
            else: 
                # Anything else (DRAW, NONE) gets 0.5 points each
                new_score += 0.5
                old_score += 0.5

        # Check for asymmetry
        if new_score != old_score:
            asymmetric_positions[pos] = games
        else:
            symmetric_positions[pos] = games

    # --- OUTPUT ---
    print("=== ASYMMETRICAL POSITIONS ===\n")
    for pos, games in asymmetric_positions.items():
        print(f"--- Position {pos} ---")
        for g in games:
            print(g['text'])
            print() # Blank line between games in a pair
    
    # Print a helpful summary at the bottom
    print("=== SUMMARY ===")
    print(f"Total Completed Pairs: {len(asymmetric_positions) + len(symmetric_positions)}")
    print(f"Symmetrical Pairs:     {len(symmetric_positions)} (Equal score for both)")
    print(f"Asymmetrical Pairs:    {len(asymmetric_positions)} (One engine outscored the other)")
    if incomplete_positions:
        print(f"Incomplete Positions:  {len(incomplete_positions)} (1 game missing or extra games played)")

if __name__ == '__main__':
    main()