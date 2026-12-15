import sys
import time
# Import your engine class here
# from ABOpening import NMMOpeningGrandmaster, str_to_bitboards, bitboards_to_str

def uci_loop():
    engine = NMMOpeningGrandmaster()
    print("NMM Engine Ready. Type 'go <board_string> <w_drops_left> <b_drops_left>'")
    
    while True:
        try:
            line = input().strip()
        except EOFError:
            break
            
        if not line:
            continue
            
        parts = line.split()
        command = parts[0]
        
        if command == "quit":
            break
        elif command == "go" and len(parts) >= 4:
            board_str = parts[1]
            w_drops = int(parts[2])
            b_drops = int(parts[3])
            
            root_w, root_b = str_to_bitboards(board_str)
            
            # Start timing
            start_time = time.time()
            
            # Time allocated = 2.5s to ensure we reply before 20.0s deadline
            eval_score = engine.iterative_deepening(
                root_w, root_b, w_drops, b_drops, 
                target_depth=100, 
                time_allowed=2.5
            )
            
            best_move_w, best_move_b = engine.best_root_move[0], engine.best_root_move[1]
            final_board = bitboards_to_str(best_move_w, best_move_b)
            
            elapsed = time.time() - start_time
            
            print(f"bestmove {final_board}")
            print(f"info depth {engine.current_depth} score {eval_score} nodes {engine.nodes_visited} time {elapsed:.2f}s")
        else:
            print("Unknown command. Use: go <board> <w_drops> <b_drops>")

if __name__ == "__main__":
    uci_loop()