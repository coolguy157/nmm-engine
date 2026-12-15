import tablebase

mismatches = []
for w, b in tablebase.generate_positions(tablebase.MAX_TOTAL_PIECES):
    for turn in (0, 1):
        cw, cb, ct = tablebase.canonicalize(w, b, turn)
        term = tablebase.is_terminal(cw, cb, ct)
        if term is None:
            continue
        idx = tablebase.position_to_index(cw, cb)
        val = tablebase.table.get(idx)
        if val != term:
            mismatches.append((w, b, turn, cw, cb, ct, term, val, idx))
            if len(mismatches) >= 10:
                break
    if len(mismatches) >= 10:
        break

print(f"mismatches={len(mismatches)}")
for m in mismatches:
    print(m)
