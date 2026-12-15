import os
import tempfile

import tablebase
from discord_export import DISCORD_MAX_FILE_BYTES


def main():
    with tempfile.TemporaryDirectory() as td:
        small_files = []
        for index in range(9):
            path = os.path.join(td, f"small{index + 1}.bin")
            with open(path, "wb") as f:
                f.write(bytes([97 + index]) * (100 + index))
            small_files.append(path)

        large = os.path.join(td, "large.bin")

        with open(large, "wb") as f:
            f.write(b"c" * (DISCORD_MAX_FILE_BYTES + 1024))

        batches = tablebase.export_checkpoint_to_discord(
            small_files + [large],
            content="dry run export",
            dry_run=True,
        )

        print(f"batch_count={len(batches)}")
        for index, batch in enumerate(batches, start=1):
            print(f"batch_{index}={batch}")

        assert len(batches) == 2, batches
        assert len(batches[0]) == 10, batches
        assert len(batches[1]) == 1, batches
        assert batches[0][-1].startswith("large.part001"), batches
        assert batches[1][0].startswith("large.part002"), batches


if __name__ == "__main__":
    main()
