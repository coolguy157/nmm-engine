import time
from collections import deque

MILLS =[
    (0,1,2), (3,4,5), (8,9,10), (11,12,13), (14,15,16), (17,18,19), (20,21,22),
    (0,8,20), (3,9,17), (6,10,14), (15,18,21), (7,11,16), (5,12,19), (2,13,22),
    (0,3,6), (2,5,7), (14,17,20), (16,19,22)
]
NEIGHBORS = {
    0:[1,3,8], 1:[0,2,4], 2:[1,5,13], 3:[0,4,6,9], 4:[1,3,5], 5:[2,4,7,12], 
    6:[3,7,10], 7:[5,6,11], 8:[0,9,20], 9:[3,8,10,17], 10:[6,9,14], 
    11:[7,12,16], 12:[5,11,13,19], 13:[2,12,22], 14:[10,15,17], 15:[14,16,18], 
    16:[11,15,19], 17:[9,14,18,20], 18:[15,17,19,21], 19:[12,16,18,22], 
    20:[8,17,21], 21:[18,20,22], 22:[13,19,21]
}
MILL_MASKS =[sum(1<<pos for pos in m) for m in MILLS]

def popcount(x): return bin(x).count('1')

def get_moves(P_me, P_opp):
    moves =[]
    empty = ((1<<23)-1) & ~(P_me | P_opp)
    is_hopping = (popcount(P_me) == 3)
    opp_mills_mask = 0
    
    for m in MILL_MASKS:
        if (P_opp & m) == m: opp_mills_mask |= m
        
    for i in range(23):
        if (1<<i) & P_me:
            targets = [j for j in range(23) if (1<<j) & empty] if is_hopping else [j for j in NEIGHBORS[i] if (1<<j) & empty]
            for t in targets:
                new_P = (P_me | (1<<t)) & ~(1<<i)
                formed_mill = any(((m & (1<<t)) and (new_P & m) == m) for m in MILL_MASKS)
                if formed_mill:
                    non_mill = P_opp & ~opp_mills_mask
                    cands = non_mill if non_mill else P_opp
                    for r in range(23):
                        if (1<<r) & cands: moves.append((new_P, P_opp & ~(1<<r)))
                else: moves.append((new_P, P_opp))
    return moves

def verify_true_draw():
    W_start = (1<<1) | (1<<4) | (1<<15) | (1<<18)  
    B_start = (1<<8) | (1<<20) | (1<<13) | (1<<22) 

    print("Phase 1: Building complete state graph (finding all reachabilities)...")
    t0 = time.time()
    reachable = set()
    q = deque([(W_start, B_start, True)])
    reachable.add((W_start, B_start, True))
    
    parents = {}
    out_degree = {}
    
    while q:
        w, b, is_w = q.popleft()
        state = (w, b, is_w)
        
        # If terminal state
        if popcount(w) <= 2 or popcount(b) <= 2:
            out_degree[state] = 0
            parents.setdefault(state,[])
            continue
            
        if is_w:
            formatted_ms =[(nw, nb, False) for nw, nb in get_moves(w, b)]
        else:
            # If Black moves, get_moves returns (new_B, new_W). We swap them back to standard W, B form
            formatted_ms =[(nw, nb, True) for nb, nw in get_moves(b, w)]
            
        out_degree[state] = len(formatted_ms)
        parents.setdefault(state,[])
        
        for child in formatted_ms:
            parents.setdefault(child,[]).append(state)
            if child not in reachable:
                reachable.add(child)
                q.append(child)

    print(f"Graph built in {time.time()-t0:.2f}s. Total distinct states: {len(reachable)}")

    print("Phase 2: Running Retrograde Analysis (Proof Generation)...")
    t0 = time.time()
    state_values = {s: None for s in reachable} # None = Undecided/Draw
    eval_q = deque()
    
    # Pre-load known wins/losses
    for s in reachable:
        w, b, is_w = s
        if popcount(w) <= 2:
            state_values[s] = "B_WIN"
            eval_q.append(s)
        elif popcount(b) <= 2:
            state_values[s] = "W_WIN"
            eval_q.append(s)
        elif out_degree[s] == 0:
            state_values[s] = "B_WIN" if is_w else "W_WIN"
            eval_q.append(s)

    # Work backwards
    while eval_q:
        s = eval_q.popleft()
        val = state_values[s]
        
        for p in parents[s]:
            if state_values[p] is not None: continue
            
            p_w, p_b, p_is_w = p
            
            # If the child state is a win for the parent's turn, the parent state is definitively a win
            if (p_is_w and val == "W_WIN") or (not p_is_w and val == "B_WIN"):
                state_values[p] = "W_WIN" if p_is_w else "B_WIN"
                eval_q.append(p)
            else:
                # The child is a loss. We remove one "out_degree" path from the parent.
                out_degree[p] -= 1
                if out_degree[p] == 0:
                    # ALL paths from this parent lead to a loss. Parent is definitively a loss.
                    state_values[p] = "B_WIN" if p_is_w else "W_WIN"
                    eval_q.append(p)
                    
    print(f"Retrograde analysis complete in {time.time()-t0:.2f}s")
    
    start_state = (W_start, B_start, True)
    ans = state_values[start_state]
    
    print("\n" + "="*40)
    if ans is None:
        print("RESULT: PROVEN TRUE DRAW.")
        print("Neither player can ever force a win.")
    else:
        print(f"RESULT: Forced Win for {ans}")
    print("="*40)

if __name__ == "__main__":
    verify_true_draw()