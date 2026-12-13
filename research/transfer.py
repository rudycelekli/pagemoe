"""Prospective transfer check. Fit the first 8 of 128 groups per new expert, score the other 120."""

import argparse
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np

from pagemoe.scale_codec import decode, encode, fit
from pagemoe.storage import REV, Shard

LAYERS = (8, 24, 40, 56)
EXPERTS = (7, 53, 109, 179, 233)


def evaluate():
    frozen = np.asarray(
        json.loads((Path(__file__).resolve().parents[1] / "results/scales.json").read_text())[
            "table"
        ],
        dtype="<u2",
    ).tobytes()
    out = []
    for layer in LAYERS:
        src = Shard(
            f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/model-{layer + 2:05}-of-00065.safetensors",
            remote=True,
        )
        for expert in EXPERTS:
            a = src.get(f"layers.{layer}.feed_forward.down_proj_scale", expert).T.copy()
            if a.shape != (128, 8192) or a.dtype != np.uint8:
                raise ValueError("unexpected scale layout")
            calibrated = fit(np.bincount(a[:8].ravel(), minlength=256))
            val = a[8:]
            metrics = {}
            for name, model in [("zlib", None), ("frozen", frozen), ("calibrated", calibrated)]:
                blobs = [encode(x, model) if model else zlib.compress(x, 6) for x in val]
                sizes = sum(map(len, blobs)) + 121 * 4 + (512 if model else 0)
                trials = []
                for r in range(4):
                    start = time.perf_counter()
                    recovered = b"".join(
                        decode(b, model, 8192) if model else zlib.decompress(b) for b in blobs
                    )
                    elapsed = (time.perf_counter() - start) * 1000
                    if recovered != val.tobytes():
                        raise ValueError("round trip failure")
                    if r:
                        trials.append(round(elapsed, 4))
                metrics[name] = dict(bytes=sizes, ms=trials)
            out.append(
                dict(
                    layer=layer, expert=expert, sha256=hashlib.sha256(a).hexdigest(), methods=metrics
                )
            )
    return dict(revision=REV, fit_groups=8, test_groups=120, rows=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", required=True)
    p.parse_args()
    print(json.dumps(evaluate(), indent=2))
