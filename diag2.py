import time
# Make sure this matches your filename if running in a separate file (e.g., nmm_engine.py)
from nmm_engine2 import NMMGrandmasterEngine, str_to_bitboards, popcount

def run_diagnostics():
    engine = NMMGrandmasterEngine()
    print("--- Fixed NMM Engine Diagnostics ---")

    # 1. Test Mill Detection
    w_bb, b_bb = str_to_bitboards("WWWxxxxxxxxxxxxxxxxxxxx")
    if engine.is_in_mill(w_bb, 0):
        print("[OK] Mill detection working.")
    else:
        print("[ERROR] Mill detection failed!")

    # 2. Test Move Generation (Properly Blocked)
    # White at 0. Black at its neighbors 1, 3, and 8.
    # 0=W, 1=B, 2=x, 3=B, 4=x, 5=x, 6=x, 7=x, 8=B
    blocked_pos = "WBxBxBxxBxxxxxxxxxxxxxx"
    w_bb, b_bb = str_to_bitboards(blocked_pos)
    
    # Replaced generate_moves with generate_midgame_moves
    moves = engine.generate_midgame_moves(w_bb, b_bb)
    if len(moves) == 0:
        print("[OK] Blocked pieces correctly return 0 moves.")
    else:
        print(f"[ERROR] Blocked piece generated {len(moves)} moves! Check move generation.")

    # 2.5. Test Drop Move Generation
    empty_pos = "xxxxxxxxxxxxxxxxxxxxxxx"
    e_w_bb, e_b_bb = str_to_bitboards(empty_pos)
    drop_moves = engine.generate_drop_moves(e_w_bb, e_b_bb)
    if len(drop_moves) == 23:
        print("[OK] Empty board generates 23 drop moves.")
    else:
        print(f"[ERROR] Empty board generated {len(drop_moves)} drop moves! Check drop generation.")

    # 3. Test Search Speed & Depth Efficiency
    # Position: Both sides have 4 pieces (so no hopping yet) and plenty of moves.
    # Length of string must be exactly 23
    board = "WWxWWxxxxxxBBBBxxxxxxxx"
    w_bb, b_bb = str_to_bitboards(board)
    
    print("\n--- Speed Test (No Timeout) ---")
    for d in range(1, 10):
        engine.nodes_visited = 0
        start = time.time()
        
        # Call negamax directly to bypass the timeout logic for testing.
        # Added 'my_drops=0' and 'opp_drops=0' to match the new signature.
        # Shifted from float('inf') to 1000000 to safely play with integer depth offsets.
        score = engine.negamax(w_bb, b_bb, 0, 0, d, -1000000, 1000000, ply=0, is_root=True)
        
        end = time.time()
        nps = int(engine.nodes_visited / (end - start)) if (end - start) > 0 else 0
        print(f"Depth {d}: Nodes={engine.nodes_visited}, Time={end-start:.4f}s, NPS={nps}, Score={score}")
        
    # 4. Check for "Hollow Search" (Is it actually evaluating?)
    engine.positions_evaluated = 0
    engine.negamax(w_bb, b_bb, 0, 0, 3, -1000000, 1000000, ply=0, is_root=True)
    
    if engine.positions_evaluated == 0:
        print("[ERROR] Static estimation is never called!")
    else:
        print(f"[OK] Static estimation called {engine.positions_evaluated} times at Depth 3.")

if __name__ == "__main__":
    run_diagnostics()