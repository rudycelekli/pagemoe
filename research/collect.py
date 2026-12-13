"""Collect only scale tables for the fixed study. Keep the cache outside version control."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pagemoe.storage import REV, Shard

TRACE = Path(__file__).resolve().parents[1] / "docs" / "suite.json"
DEEP = (16, 32, 48, 63)
SAMPLE = (0, 63, 127, 191, 255)


def collect(cache):
    cache.mkdir(parents=True, exist_ok=True)
    experts = sorted({r["expert"] for r in json.loads(TRACE.read_text())["rows"]})
    for layer in (1, *DEEP):
        shard = layer + 2
        url = f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/model-{shard:05}-of-00065.safetensors"
        src = Shard(url, remote=True)

        def one(i):
            target = cache / f"{layer}-{i}.npy"
            if target.exists():
                return
            a = src.get(f"layers.{layer}.feed_forward.down_proj_scale", i)
            if a.shape != (8192, 128) or a.dtype != np.uint8:
                raise ValueError("unsupported layout")
            with target.open("xb") as f:
                np.save(f, a, allow_pickle=False)

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(one, experts if layer == 1 else SAMPLE))
        print(layer, src.bytes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("cache", type=Path)
    collect(p.parse_args().cache)
