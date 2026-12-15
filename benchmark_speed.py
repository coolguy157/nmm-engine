import time
import sys
import os

from nmm_engine4_c import (
    generate_drop_captures_c,
    generate_drop_moves_c,
    generate_midgame_captures_c,
    generate_midgame_moves_c,
    static_estimation_c,
)

from nmm_engine4 import NMMGrandmasterEngine4, FULL_BOARD_MASK, MILL_MASKS_BY_POS, NEIGHBORS_MASKS, ALL_MILL_MASKS
from nmm_engine import NMMGrandmasterEngine

def is_in_mill_py(bb, pos):
    for m_mask in MILL_MASKS_BY_POS[pos]:
        if (bb & m_mask) == m_mask:
            return True
    return False

def generate_midgame_moves_py(my_bb, opp_bb):
    moves = []
    is_hopping = (my_bb.bit_count() == 3)
    empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

    my_pieces = my_bb
    while my_pieces:
        src = (my_pieces & -my_pieces).bit_length() - 1
        my_pieces &= my_pieces - 1
        
        valid_dst = empty_bb if is_hopping else (empty_bb & NEIGHBORS_MASKS[src])
        while valid_dst:
            dst = (valid_dst & -valid_dst).bit_length() - 1
            valid_dst &= valid_dst - 1
            
            new_my = (my_bb & ~(1 << src)) | (1 << dst)
            formed_mill = any((new_my & m) == m for m in MILL_MASKS_BY_POS[dst])
            
            if formed_mill:
                removable_mask = opp_bb
                safe_opp = 0
                for op in range(23):
                    if (opp_bb & (1 << op)) and is_in_mill_py(opp_bb, op):
                        safe_opp |= (1 << op)
                if removable_mask & ~safe_opp:
                    removable_mask &= ~safe_opp
                    
                rem = removable_mask
                while rem:
                    opp_pos = (rem & -rem).bit_length() - 1
                    rem &= rem - 1
                    moves.append((new_my, opp_bb & ~(1 << opp_pos), True, src, dst))
            else:
                moves.append((new_my, opp_bb, False, src, dst))
    return moves

POSITIONS = [
    (0b00000000000000000000111, 0b00000000000000000111000, "Early Positions"),
    (0b00001001000100101000001, 0b00010010100000100100010, "Complex Midgame"),
    (0b00000000000010000000101, 0b00000000000000000001110, "Endgame / 3-piece flying"),
]

def benchmark_move_generation(iterations=50000):
    print("\n" + "="*60)
    print(f"BENCHMARK 1: Move Generation ({iterations:,} iterations per position)")
    print("="*60)
    
    total_py_time = 0.0
    total_c_time = 0.0
    total_moves_c = 0
    
    for my_bb, opp_bb, name in POSITIONS:
        _ = generate_midgame_moves_py(my_bb, opp_bb)
        _ = generate_midgame_moves_c(my_bb, opp_bb)
        
        t0 = time.perf_counter()
        for _ in range(iterations):
            m_py = generate_midgame_moves_py(my_bb, opp_bb)
        t_py = time.perf_counter() - t0
        total_py_time += t_py
        
        t0 = time.perf_counter()
        for _ in range(iterations):
            m_c = generate_midgame_moves_c(my_bb, opp_bb)
        t_c = time.perf_counter() - t0
        total_c_time += t_c
        total_moves_c += len(m_c) * iterations
        
        speedup = t_py / t_c if t_c > 0 else float('inf')
        ops_sec_c = iterations / t_c
        print(f"[{name}]")
        print(f"  Moves generated: {len(m_c)}")
        print(f"  Pure Python:     {t_py:.3f}s ({iterations/t_py:,.0f} states/s)")
        print(f"  Cython (C):      {t_c:.3f}s ({ops_sec_c:,.0f} states/s)")
        print(f"  --> Speedup:     {speedup:.2f}x faster")

    overall_speedup = total_py_time / total_c_time
    print("-" * 60)
    print(f"OVERALL Move Gen Speedup: {overall_speedup:.2f}x faster")
    print(f"Cython State Rate:        {iterations * len(POSITIONS) / total_c_time:,.0f} states/sec")
    print(f"Raw Move Throughput:      {total_moves_c / total_c_time:,.0f} moves/sec")

def benchmark_static_eval(iterations=500000):
    print("\n" + "="*60)
    print(f"BENCHMARK 2: Static Evaluation ({iterations:,} evaluations)")
    print("="*60)
    my_bb, opp_bb, _ = POSITIONS[1]
    py_engine = NMMGrandmasterEngine()
    _ = py_engine.static_estimation(my_bb, opp_bb)
    _ = static_estimation_c(my_bb, opp_bb, 0, 0)

    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = py_engine.static_estimation(my_bb, opp_bb)
    t_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = static_estimation_c(my_bb, opp_bb, 0, 0)
    t_c = time.perf_counter() - t0

    py_rate = iterations / t_py
    c_rate = iterations / t_c
    speedup = t_py / t_c if t_c > 0 else float('inf')
    print(f"  Evaluations:  {iterations:,}")
    print(f"  Pure Python:  {t_py:.3f}s ({py_rate:,.0f} evals/sec)")
    print(f"  Cython (C):   {t_c:.3f}s ({c_rate:,.0f} evals/sec, {c_rate/1e6:.2f}M evals/sec)")
    print(f"  --> Speedup:  {speedup:.2f}x faster")

def benchmark_search():
    print("\n" + "="*60)
    print("BENCHMARK 3: Full Engine Search (Iterative Deepening Negamax)")
    print("="*60)
    my_bb, opp_bb, _ = POSITIONS[1]
    engine = NMMGrandmasterEngine4()
    time_limit = 3.0
    print(f"Searching complex midgame position for {time_limit:.1f}s...")
    
    t0 = time.perf_counter()
    best_eval = engine.iterative_deepening(my_bb, opp_bb, my_drops=0, opp_drops=0, target_depth=20, time_allowed=time_limit)
    elapsed = time.perf_counter() - t0
    
    nps = engine.nodes_visited / elapsed if elapsed > 0 else 0
    eps = engine.positions_evaluated / elapsed if elapsed > 0 else 0
    
    print(f"  Search time:          {elapsed:.2f}s")
    print(f"  Nodes visited:        {engine.nodes_visited:,}")
    print(f"  Positions evaluated:  {engine.positions_evaluated:,}")
    print(f"  Search NPS:           {nps:,.0f} nodes/sec ({nps/1000:,.1f} kNPS)")
    print(f"  Evaluation Rate:      {eps:,.0f} evals/sec")
    print(f"  Best Move Found:      {engine.best_root_move}")
    print(f"  Eval Score:           {best_eval}")
    print("="*60)

if __name__ == "__main__":
    benchmark_move_generation(50000)
    benchmark_static_eval(500000)
    benchmark_search()
