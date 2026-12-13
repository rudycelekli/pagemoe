"""Collect public layer-1 expert slices for offline CPU experiments. Keep the directory private."""

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pagemoe.storage import REV, amazon
from pagemoe.suite import CASES

KEY = "layers.1.feed_forward."
PARTS = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale")
SUITE = Path(__file__).resolve().parents[1] / "docs/suite.json"


def routes(folder):
    suite = json.loads(SUITE.read_text())
    if suite["revision"] != REV or suite["cases"] != CASES:
        raise ValueError("suite changed")
    with np.load(folder / "prefix.npz", allow_pickle=False) as data:
        x, ids = data["x"], data["i"]
    if x.shape != (5, 8192) or ids.shape != (5, 8) or not np.isfinite(x).all():
        raise ValueError("invalid prefix")
    expected = {(row["prompt"], row["expert"]): row["active"] for row in suite["rows"]}
    if {(k, int(i)) for k, row in zip(CASES, ids) for i in row} != set(expected):
        raise ValueError("routes disagree with pinned suite")
    return x, ids, expected


def collect(folder):
    _, ids, _ = routes(folder)
    mx = amazon(3)

    def extract(expert):
        path = folder / f"{expert}.safetensors"
        if path.exists():
            return
        # Preserve original dtypes and raw bytes. Only the directory offsets change.
        header, blocks = {}, []
        offset = 0
        for part in PARTS:
            name = KEY + part
            t = mx.info[name]
            a, b = t["data_offsets"]
            stride = (b - a) // t["shape"][0]
            if not 0 <= expert < t["shape"][0] or not 0 < stride <= 16 << 20:
                raise ValueError("unexpected tensor layout")
            blocks.append(mx.read(mx.base + a + expert * stride, stride))
            header[name] = dict(dtype=t["dtype"], shape=[1, *t["shape"][1:]],
                                data_offsets=[offset, offset + stride])
            offset += stride
        h = json.dumps(header).encode()
        h += b" " * (-len(h) % 8)
        with tempfile.NamedTemporaryFile(dir=folder) as f:
            f.write(len(h).to_bytes(8, "little"))
            f.write(h)
            for block in blocks:
                f.write(block)
            f.flush()
            os.link(f.name, path)  # publish a complete file without replacing an existing slice
        print(expert, offset, flush=True)

    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(extract, np.unique(ids).tolist()))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--fetch", required=True, action="store_true")
    args = p.parse_args()
    root = args.directory
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (root / "prefix.npz").exists():
        from pagemoe.prefix import prefix

        x, ids, n = prefix(list(CASES.values()))
        ends = np.cumsum(list(map(len, CASES.values()))) - 1
        with tempfile.NamedTemporaryFile(dir=root) as f:
            np.savez(f, x=x[ends], i=ids[ends], n=n)
            f.flush()
            os.link(f.name, root / "prefix.npz")
    collect(root)
