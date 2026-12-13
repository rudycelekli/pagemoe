"""Replay fixed token sequences against a tiny random Ergo model or trusted local shards."""
import argparse
import json
import time
from pathlib import Path

from pagemoe.engine import Ergo

INPUTS = [[2, 42, 123], [2, 54], [2, 9, 11, 28], [2, 27, 148]]


def compare(root, prompts, count, native=False, page_mib=0):
    results = {}
    for name in ["independent", "shared"]:
        model = Ergo(root, page_mib=page_mib, native=native)
        try:
            t = time.perf_counter()
            if name == "independent":
                ids = [list(model.generate(prompt, count)) for prompt in prompts]
            else:
                ids = model.generate_many(prompts, count)
            results[name] = dict(
                generated=ids, seconds=time.perf_counter() - t,
                shard_bytes=sum(f.bytes for f in model.weights.files.values()),
                page_bytes=model.pages.read, page_writes=model.pages.written,
            )
        finally:
            model.pages.close()
    if results["independent"]["generated"] != results["shared"]["generated"]:
        raise ValueError("batch changed greedy tokens")
    return dict(prompts=prompts, count=count, native=native, page_mib=page_mib, **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--tokens", type=int, default=6)
    args = p.parse_args()
    print(json.dumps(compare(args.root, INPUTS, args.tokens), indent=2))
