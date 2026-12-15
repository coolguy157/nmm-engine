from nmm_engine2 import NMMGrandmasterEngine2, str_to_bitboards
from validator import StrictNMMValidator
import subprocess

# Start the process in the background once
engine_process = subprocess.Popen(
    ["C:\\Users\\matth\\AppData\\Local\\Programs\\Python\\Python312\\python.exe", "nmm_engine2.py"], # Or "python" if PyPy is not installed
    stdin=subprocess.PIPE, 
    stdout=subprocess.PIPE, 
    text=True
)

def get_engine_move(board_string, w_drops, b_drops):
    # Send the command to the running background engine
    command = f"go {board_string} {w_drops} {b_drops}\n"
    engine_process.stdin.write(command)
    engine_process.stdin.flush()
    
    # Read the engine's outputs
    best_move = ""
    while True:
        line = engine_process.stdout.readline().strip()
        if line.startswith("bestmove"):
            best_move = line.split(" ")[1]
        elif line.startswith("info"):
            # Print metrics to your console for debugging
            print(f"Engine Details: {line}") 
            break
            
    return best_move


def test_single_move():
    engine = NMMGrandmasterEngine2()
    validator = StrictNMMValidator()
    
    # 1. Define a state
    board = "xxxxxxxxxxxxxxxxxxxxxxx"
    w_drops, b_drops = 9, 9
    
    # 2. Get engine move
    # (Mock the uci_loop logic here)
    engine_output_board = get_engine_move(board, w_drops, b_drops)
    # 3. Validate
    success, msg = validator.validate_transition(board, engine_output_board, checkPlayer=False)
    assert success, f"Engine produced invalid move: {msg}"
    # loop through all positions in positions.txt with no drops left and validate each move
    with open("positions.txt", "r") as f:
        for line in f:
            pos = line.strip()
            if pos.count('x') == 0: # No drops left
                w_drops, b_drops = 0, 0
                engine_output_board = get_engine_move(pos, w_drops, b_drops)
                success, msg = validator.validate_transition(pos, engine_output_board, checkPlayer=False)
                assert success, f"Engine produced invalid move from position {pos}: {msg}\n move was {engine_output_board}"

    print("Move passed validation!")

def test_all_positions():
    validator = StrictNMMValidator()
    
    with open("positions.txt", "r") as f:
        # use tqdm for progress bar
        from tqdm import tqdm
        from pretty_print import to_table
        for line in tqdm(f, desc="Testing positions"):
            pos = line.strip()
            w_pieces = pos.count('W')
            b_pieces = pos.count('B')
            # check for win
            if w_pieces < 3 or b_pieces < 3:
                print(f"Skipping position {pos} as it is already a win for {'Black' if w_pieces < 3 else 'White'}")
                continue
            engine_output_board = get_engine_move(pos, 0, 0)
            success, msg = validator.validate_transition(pos, engine_output_board, checkPlayer=False)
            assert success, f"{msg} \n {to_table(pos)}\n {to_table(engine_output_board)}\n"

    print("All positions passed validation!")

test_single_move()
test_all_positions()