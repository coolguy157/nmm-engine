# Cython-accelerated move generation helpers for nmm_engine4.
# This module is self-contained so engine4 does not depend on engine3's
# accelerator module at import time.

cdef unsigned long long FULL_BOARD_MASK = (1 << 23) - 1

# Mills indices copied from nmm_engine4.py
MILLS_INDICES = [
	(0,1,2), (3,4,5), (8,9,10), (11,12,13), (14,15,16), (17,18,19), (20,21,22),
	(0,8,20), (3,9,17), (6,10,14), (15,18,21), (7,11,16), (5,12,19), (2,13,22),
	(0,3,6), (2,5,7), (14,17,20), (16,19,22)
]

cdef list ALL_MILL_MASKS = []
for m in MILLS_INDICES:
	ALL_MILL_MASKS.append((1 << m[0]) | (1 << m[1]) | (1 << m[2]))

cdef list MILL_MASKS_BY_POS = [[] for _ in range(23)]
for m_mask in ALL_MILL_MASKS:
	for i in range(23):
		if m_mask & (1 << i):
			MILL_MASKS_BY_POS[i].append(m_mask)

NEIGHBORS_INDICES = {
	0:[1,3,8], 1:[0,2,4], 2:[1,5,13], 3:[0,4,6,9], 4:[1,3,5], 5:[2,4,7,12],
	6:[3,7,10], 7:[5,6,11], 8:[0,9,20], 9:[3,8,10,17], 10:[6,9,14],
	11:[7,12,16], 12:[5,11,13,19], 13:[2,12,22], 14:[10,15,17], 15:[14,16,18],
	16:[11,15,19], 17:[9,14,18,20], 18:[15,17,19,21], 19:[12,16,18,22],
	20:[8,17,21], 21:[18,20,22], 22:[13,19,21]
}

cdef list NEIGHBORS_MASKS = [0] * 23
for i in range(23):
	mask = 0
	for n in NEIGHBORS_INDICES[i]:
		mask |= (1 << n)
	NEIGHBORS_MASKS[i] = mask

cdef list CENTRALITY_WEIGHTS = [len(MILL_MASKS_BY_POS[i]) for i in range(23)]


cdef int popcount_u64(unsigned long long x):
	cdef int c = 0
	while x:
		x &= x - 1
		c += 1
	return c


cpdef bint is_in_mill_c(unsigned long long bb, int pos):
	cdef unsigned long long m_mask
	for m_mask in MILL_MASKS_BY_POS[pos]:
		if (bb & m_mask) == m_mask:
			return True
	return False


cpdef list generate_drop_moves_c(unsigned long long my_bb, unsigned long long opp_bb):
	cdef unsigned long long empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
	cdef unsigned long long empty_spots = empty_bb
	cdef int dst, opp_pos
	cdef unsigned long long new_my, removable_mask, rem
	cdef list moves = []

	while empty_spots:
		dst = (empty_spots & -empty_spots).bit_length() - 1
		empty_spots &= empty_spots - 1

		new_my = my_bb | (1 << dst)
		formed_mill = False

		for m_mask in MILL_MASKS_BY_POS[dst]:
			if (new_my & m_mask) == m_mask:
				formed_mill = True
				break

		if formed_mill:
			removable_mask = 0
			for opp_pos in range(23):
				if (opp_bb & (1 << opp_pos)) and not is_in_mill_c(opp_bb, opp_pos):
					removable_mask |= (1 << opp_pos)
			if removable_mask == 0:
				# All opponent pieces are in mills; no capture is legal
				moves.append((new_my, opp_bb, False, -1, dst))
			else:
				rem = removable_mask
				while rem:
					opp_pos = (rem & -rem).bit_length() - 1
					rem &= rem - 1
					moves.append((new_my, opp_bb & ~(1 << opp_pos), True, -1, dst))
		else:
			moves.append((new_my, opp_bb, False, -1, dst))

	return moves


cpdef list generate_drop_captures_c(unsigned long long my_bb, unsigned long long opp_bb):
	cdef unsigned long long empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
	cdef unsigned long long empty_spots = empty_bb
	cdef int dst, opp_pos
	cdef unsigned long long new_my, removable_mask, rem
	cdef list moves = []

	while empty_spots:
		dst = (empty_spots & -empty_spots).bit_length() - 1
		empty_spots &= empty_spots - 1

		new_my = my_bb | (1 << dst)
		formed_mill = False

		for m_mask in MILL_MASKS_BY_POS[dst]:
			if (new_my & m_mask) == m_mask:
				formed_mill = True
				break

		if formed_mill:
			removable_mask = 0
			for opp_pos in range(23):
				if (opp_bb & (1 << opp_pos)) and not is_in_mill_c(opp_bb, opp_pos):
					removable_mask |= (1 << opp_pos)
			if removable_mask > 0:
				rem = removable_mask
				while rem:
					opp_pos = (rem & -rem).bit_length() - 1
					rem &= rem - 1
					moves.append((new_my, opp_bb & ~(1 << opp_pos), True, -1, dst))

	return moves


cpdef list generate_midgame_moves_c(unsigned long long my_bb, unsigned long long opp_bb):
	cdef list moves = []
	cdef bint is_hopping = (my_bb.bit_count() == 3)
	cdef unsigned long long empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
	cdef unsigned long long my_pieces = my_bb
	cdef int src, dst, op
	cdef unsigned long long valid_dst, new_my, formed_mill, removable_mask, safe_opp, rem

	while my_pieces:
		src = (my_pieces & -my_pieces).bit_length() - 1
		my_pieces &= my_pieces - 1

		valid_dst = empty_bb if is_hopping else (empty_bb & NEIGHBORS_MASKS[src])
		while valid_dst:
			dst = (valid_dst & -valid_dst).bit_length() - 1
			valid_dst &= valid_dst - 1

			new_my = (my_bb & ~(1 << src)) | (1 << dst)
			formed_mill = 0
			for m in MILL_MASKS_BY_POS[dst]:
				if (new_my & m) == m:
					formed_mill = 1
					break

			if formed_mill:
				removable_mask = opp_bb
				safe_opp = 0
				for op in range(23):
					if (opp_bb & (1 << op)) and is_in_mill_c(opp_bb, op):
						safe_opp |= (1 << op)
				if removable_mask & ~safe_opp:
					removable_mask &= ~safe_opp
					rem = removable_mask
					while rem:
						opp_pos = (rem & -rem).bit_length() - 1
						rem &= rem - 1
						moves.append((new_my, opp_bb & ~(1 << opp_pos), True, src, dst))
				else:
					# All opponent pieces are in mills; no capture is legal
					moves.append((new_my, opp_bb, False, src, dst))
			else:
				# All opponent pieces are in mills; no capture is legal
				moves.append((new_my, opp_bb, False, src, dst))
		else:
			moves.append((new_my, opp_bb, False, src, dst))

	return moves


cpdef list generate_midgame_captures_c(unsigned long long my_bb, unsigned long long opp_bb):
	cdef list moves = []
	cdef bint is_hopping = (my_bb.bit_count() == 3)
	cdef unsigned long long empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)
	cdef unsigned long long my_pieces = my_bb
	cdef int src, dst, op
	cdef unsigned long long valid_dst, new_my, formed_mill, removable_mask, safe_opp, rem

	while my_pieces:
		src = (my_pieces & -my_pieces).bit_length() - 1
		my_pieces &= my_pieces - 1

		valid_dst = empty_bb if is_hopping else (empty_bb & NEIGHBORS_MASKS[src])
		while valid_dst:
			dst = (valid_dst & -valid_dst).bit_length() - 1
			valid_dst &= valid_dst - 1

			new_my = (my_bb & ~(1 << src)) | (1 << dst)
			formed_mill = 0
			for m in MILL_MASKS_BY_POS[dst]:
				if (new_my & m) == m:
					formed_mill = 1
					break

			if formed_mill:
				removable_mask = opp_bb
				safe_opp = 0
				for op in range(23):
					if (opp_bb & (1 << op)) and is_in_mill_c(opp_bb, op):
						safe_opp |= (1 << op)
				if removable_mask & ~safe_opp:
					removable_mask &= ~safe_opp
					rem = removable_mask
					while rem:
						opp_pos = (rem & -rem).bit_length() - 1
						rem &= rem - 1
						moves.append((new_my, opp_bb & ~(1 << opp_pos), True, src, dst))

	return moves


cpdef int static_estimation_c(unsigned long long my_bb, unsigned long long opp_bb, int my_drops, int opp_drops):
	cdef int num_my = popcount_u64(my_bb) + my_drops
	cdef int num_opp = popcount_u64(opp_bb) + opp_drops
	cdef int material_score = 787 * (num_my - num_opp)

	cdef int MILLS_WEIGHT = 144
	cdef int POTENTIAL_WEIGHT = 99
	cdef int MOBILITY_WEIGHT = 19

	cdef unsigned long long empty_bb = FULL_BOARD_MASK & ~(my_bb | opp_bb)

	cdef int my_active = 0
	cdef int opp_active = 0
	cdef int my_pots_score = 0
	cdef int opp_pots_score = 0
	cdef unsigned long long my_pot_spots = 0
	cdef unsigned long long opp_pot_spots = 0

	cdef unsigned long long m_mask, my_overlap, opp_overlap, emp
	cdef int i

	for m_mask in ALL_MILL_MASKS:
		my_overlap = my_bb & m_mask
		if my_overlap == m_mask:
			my_active += 1
		elif (my_overlap & (my_overlap - 1)) != 0:
			emp = empty_bb & m_mask
			if emp:
				if my_pot_spots & emp:
					my_pots_score += POTENTIAL_WEIGHT * 2
				else:
					my_pot_spots |= emp
					my_pots_score += POTENTIAL_WEIGHT

		opp_overlap = opp_bb & m_mask
		if opp_overlap == m_mask:
			opp_active += 1
		elif (opp_overlap & (opp_overlap - 1)) != 0:
			emp = empty_bb & m_mask
			if emp:
				if opp_pot_spots & emp:
					opp_pots_score += POTENTIAL_WEIGHT * 2
				else:
					opp_pot_spots |= emp
					opp_pots_score += POTENTIAL_WEIGHT

	cdef int my_mob = 0
	cdef int my_cent = 0
	cdef int opp_mob = 0
	cdef int opp_cent = 0

	for i in range(23):
		if my_bb & (1 << i):
			my_mob += popcount_u64(NEIGHBORS_MASKS[i] & empty_bb)
			my_cent += CENTRALITY_WEIGHTS[i]

		if opp_bb & (1 << i):
			opp_mob += popcount_u64(NEIGHBORS_MASKS[i] & empty_bb)
			opp_cent += CENTRALITY_WEIGHTS[i]

	return (
		material_score
		+ MILLS_WEIGHT * (my_active - opp_active)
		+ (my_pots_score - opp_pots_score)
		+ 2 * (my_cent - opp_cent)
		+ MOBILITY_WEIGHT * (my_mob - opp_mob)
	)
