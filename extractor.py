import os
import re
from validator import StrictNMMValidator

def _get_valid_games_and_positions(filename):
    """
    Helper function to parse the log file, validate games, 
    and split out the valid sequences, opening phases, and midgame phases.
    """
    if not os.path.exists(filename):
        print(f"Error: {filename} not found.")
        return[]

    # FIX: Added encoding='utf-8' and errors='ignore' to prevent UnicodeDecodeError
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    # 1. Parse raw board arrays (mimics the original validator format logic)
    board_data =[]
    for i, line in enumerate(lines):
        matches = re.finditer(r'\b[WBx]{15,23}\b', line)
        for m in matches:
            board_str = m.group()
            if 'W' not in board_str and 'B' not in board_str and len(board_str) != 23:
                continue
            board_str = board_str.ljust(23, 'x')
            board_data.append({'board': board_str, 'line': i + 1})

    if not board_data:
        return[]

    # 2. Split data into separate game groups using empty boards (count('x') >= 22)
    games = []
    cur_game =[]
    for b in board_data:
        b_str = b['board']
        if cur_game:
            prev_str = cur_game[-1]['board']
            if prev_str.count('x') < 22 and b_str.count('x') >= 22:
                games.append(cur_game)
                cur_game =[]
        cur_game.append(b)
    if cur_game:
        games.append(cur_game)

    valid_games =[]
    validator = StrictNMMValidator()

    # 3. Validate each split game tracking the absolute game index
    for game_idx, g in enumerate(games, start=1):
        # Group identical consecutive boards (the log outputs states twice)
        groups =[]
        cur_group = []
        for b in g:
            if not cur_group or b['board'] == cur_group[-1]['board']:
                cur_group.append(b)
            else:
                groups.append(cur_group)
                cur_group = [b]
        if cur_group:
            groups.append(cur_group)

        if len(groups) < 2:
            continue 

        validator.reset()
        error_found = False
        
        opening_positions = []
        midgame_positions =[]
        phase = "placement"

        for i, grp in enumerate(groups):
            # Strict format check: state must occur exactly twice
            if len(grp) != 2:
                error_found = True
                break
            
            board_state = grp[0]['board']
            
            if i > 0:
                prev_board = groups[i-1][0]['board']
                success, msg = validator.validate_transition(prev_board, board_state)
                
                if not success:
                    error_found = True
                    break
                
                # As soon as an action involves moving a piece, we enter Midgame
                if "Move" in msg:
                    if phase == "placement":
                        phase = "midgame"
                        # The board state directly before the first move is our starting midgame position
                        midgame_positions.append(prev_board)
                    
                    # Store all subsequent board strings resulting from moves/hops
                    midgame_positions.append(board_state)
                else:
                    # Anything else (Placement / Placement with Capture) belongs to the opening phase
                    if phase == "placement":
                        opening_positions.append(board_state)

            else:
                # i == 0 is the starting initial board
                opening_positions.append(board_state)

        # If the entire game processed smoothly, save it with its absolute ID!
        if not error_found:
            # We take grp[0]['board'] so the final game text file only has 1 board per turn
            game_sequence = [grp[0]['board'] for grp in groups]
            valid_games.append({
                'index': game_idx,  # Tracking absolute game number
                'sequence': game_sequence,
                'opening': opening_positions,
                'midgame': midgame_positions
            })

    return valid_games


# --- REQUESTED FUNCTIONS ---

def extract_valid_games(input_filename='games.txt', output_dir='./games'):
    """
    Extracts an entire valid game (just board strings with newlines) to individual files.
    Files will be saved in the format /games/game#.txt
    """
    valid_games = _get_valid_games_and_positions(input_filename)
    if not valid_games:
        print("No valid games found to extract.")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    for game_data in valid_games:
        idx = game_data['index']  # Use absolute game number
        file_path = os.path.join(output_dir, f"game{idx}.txt")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(game_data['sequence']) + '\n')
            
    print(f"Successfully extracted {len(valid_games)} entire valid games to {output_dir}/")


def extract_opening_positions(input_filename='games.txt', output_file='./opening_positions.txt'):
    """
    Extracts a list of opening positions (initial boards + Placements).
    Saves them to ./opening_positions.txt (removes duplicate states dynamically while maintaining order).
    """
    valid_games = _get_valid_games_and_positions(input_filename)
    if not valid_games:
        print("No valid games found to extract opening positions from.")
        return

    all_opening_positions =[]
    for game_data in valid_games:
        all_opening_positions.extend(game_data['opening'])

    # Deduplicate while preserving chronological order
    unique_positions = list(dict.fromkeys(all_opening_positions))

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(unique_positions) + '\n')

    print(f"Successfully extracted {len(unique_positions)} unique opening positions to {output_file}")


def extract_midgame_positions(input_filename='games.txt', output_file='./positions.txt'):
    """
    Extracts a list of midgame positions (after all placements are done and just moves occur).
    Saves them to ./positions.txt (removes duplicate states dynamically while maintaining order).
    Also updated to remove endgame positions (<= 3 pieces for either side) since they are trivial and not useful for training the engine.
    """
    valid_games = _get_valid_games_and_positions(input_filename)
    if not valid_games:
        print("No valid games found to extract midgame positions from.")
        return

    all_midgame_positions =[]
    for game_data in valid_games:
        all_midgame_positions.extend(game_data['midgame'])

    # Deduplicate while preserving chronological order 
    unique_positions = list(dict.fromkeys(all_midgame_positions))
    # Filter out endgame positions (<= 3 pieces for either side)
    unique_positions = [pos for pos in unique_positions if pos.count('W') > 3 and pos.count('B') > 3]

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(unique_positions) + '\n')

    print(f"Successfully extracted {len(unique_positions)} unique midgame positions to {output_file}")


if __name__ == "__main__":
    # Test run the extraction functions 
    extract_valid_games('games.txt', './games')
    extract_opening_positions('games.txt', './opening_positions.txt')
    extract_midgame_positions('games.txt', './positions.txt')