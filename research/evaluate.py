"""Freeze layer-1 statistics before testing deeper tensors. No model weights in reports."""

import argparse
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np

from pagemoe.scale_codec import decode, encode, fit

from .collect import DEEP, SAMPLE, TRACE


def evaluate(cache):
    trace = json.loads(TRACE.read_text())
    groups = {}
    for r in trace["rows"]:
        groups.setdefault(r["expert"], []).append(sorted({k // 32 for k in r["active"]}))

    def load(layer, i):
        data = np.load(cache / f"{layer}-{i}.npy", allow_pickle=False)
        if data.shape != (8192, 128) or data.dtype != np.uint8 or np.any(data == 255):
            raise ValueError("bad scale tensor")
        return data.T.copy()

    # The statistical model only sees the compiler example's eight first-layer experts.
    train = {r["expert"] for r in trace["rows"] if r["prompt"] == "compiler"}
    model = fit(sum(np.bincount(load(1, i).ravel(), minlength=256) for i in sorted(train)))
    out = []
    for layer in [1, *DEEP]:
        for i in sorted(groups) if layer == 1 else SAMPLE:
            a = load(layer, i)
            t = time.perf_counter()
            packed = [encode(row, model) for row in a]
            pack_ms = 1000 * (time.perf_counter() - t)
            compressed = [zlib.compress(row, 6) for row in a]
            methods = {}
            for name, records, decoder in [
                ("rans", packed, lambda x: decode(x, model, 8192)),
                ("zlib", compressed, zlib.decompress),
            ]:
                times = []
                for trial in range(4):
                    t = time.perf_counter()
                    restored = b"".join(decoder(x) for x in records)
                    elapsed = 1000 * (time.perf_counter() - t)
                    if restored != a.tobytes():
                        raise ValueError(f"not lossless for {layer}.{i}")
                    if trial:
                        times.append(round(elapsed, 4))
                # 129 32-bit offsets. Charge the whole static table per expert for portability.
                overhead = 129 * 4 + (512 if name == "rans" else 0)
                methods[name] = dict(
                    storage_bytes=overhead + sum(map(len, records)),
                    median_decode_ms=float(np.median(times)),
                    requested_bytes=[
                        overhead + sum(len(records[k]) for k in active) for active in groups[i]
                    ]
                    if layer == 1
                    else [],
                )
            out.append(
                dict(
                    layer=layer,
                    expert=i,
                    split=("fit" if i in train else "unseen_expert")
                    if layer == 1
                    else "unseen_layer",
                    sha256=hashlib.sha256(a).hexdigest(),
                    pack_ms=round(pack_ms, 4),
                    methods=methods,
                )
            )
    return dict(
        revision=trace["revision"], table=list(map(int, np.frombuffer(model, "<u2"))), rows=out
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    print(json.dumps(evaluate(p.parse_args().cache), indent=2))
