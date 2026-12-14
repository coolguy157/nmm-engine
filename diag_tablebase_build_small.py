import os
import tempfile
from collections import Counter

import tablebase


def main():
    with tempfile.TemporaryDirectory() as td:
        save_path = os.path.join(td, "tb_small.bin")

        old_save = tablebase.SAVE_PATH
        old_max = tablebase.MAX_TOTAL_PIECES
        old_table = getattr(tablebase, "table", None)
        old_offsets = getattr(tablebase, "BUCKET_OFFSETS", None)

        try:
            tablebase.SAVE_PATH = save_path
            tablebase.MAX_TOTAL_PIECES = 2
            tablebase.BUCKET_OFFSETS, total_size = tablebase.compute_bucket_offsets(tablebase.MAX_TOTAL_PIECES, min_total=2)
            tablebase.table = tablebase.BitTable(total_size)

            tablebase.build_tablebase()

            counts = Counter()
            for byte in tablebase.table.array:
                for shift in range(0, 8, 2):
                    counts[(byte >> shift) & 0b11] += 1

            print("value_counts:", dict(counts))
            print("saved_exists:", os.path.exists(save_path))
            print("saved_size:", os.path.getsize(save_path) if os.path.exists(save_path) else -1)

            with open(save_path, "rb") as f:
                data = f.read(16)
            print("saved_prefix:", data.hex())
        finally:
            tablebase.SAVE_PATH = old_save
            tablebase.MAX_TOTAL_PIECES = old_max
            if old_offsets is not None:
                tablebase.BUCKET_OFFSETS = old_offsets
            if old_table is not None:
                tablebase.table = old_table


if __name__ == "__main__":
    main()
