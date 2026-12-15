from tablebase import canonicalize, position_to_index
import random

def random_position(max_pieces=6):
    total = random.randint(2, max_pieces)
    w_count = random.randint(1, total - 1)
    b_count = total - w_count
    positions = list(range(23))
    random.shuffle(positions)
    w = positions[:w_count]
    b = positions[w_count:w_count + b_count]
    w_bb = sum(1 << x for x in w)
    b_bb = sum(1 << x for x in b)
    turn = random.randint(0,1)
    return w_bb, b_bb, turn

seen = {}
for _ in range(20000):
    w_bb,b_bb,turn = random_position()
    cw,cb,ct = canonicalize(w_bb,b_bb,turn)
    idx = position_to_index(cw,cb)
    if idx in seen and seen[idx] != (cw,cb):
        print('Collision for idx', idx)
        print('Existing:', seen[idx])
        print('New     :', (cw,cb))
        break
    seen[idx]=(cw,cb)
else:
    print('no collision in 20k')
