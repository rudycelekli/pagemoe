"""Offline transfer-granularity sensitivity from published channel IDs."""

import argparse
import json

from .collect import TRACE


def replay(active, block):
    pages = set()
    for i in active:
        if not 0 <= i < 4096:
            raise ValueError("invalid channel")
        for offset, size in ((4096 * i, 4096), (2**24 + (i // 32) * 8192, 8192)):
            pages.update(range(offset // block, (offset + size - 1) // block + 1))
    return len(pages) * block


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kib", type=int, choices=[4, 8, 16, 32, 64, 128, 256, 512, 1024], default=16)
    size = p.parse_args().kib * 1024
    rows = json.loads(TRACE.read_text())["rows"]
    print(
        json.dumps(
            dict(
                simulated=True,
                block_bytes=size,
                original_bytes=len(rows) * 17 * 2**20,
                covered_bytes=sum(replay(r["active"], size) for r in rows),
            ),
            indent=2,
        )
    )
