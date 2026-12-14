"""One public Qwen3 8B snapshot in RAM. Abort instead of writing a checkpoint to disk."""
import argparse
import json
import platform
import time
import sys

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.bench import trial, process_usage
from pagemoe.qwen import Decoder
from pagemoe.resources import memory_available, MIB


PROMPTS = ["What is the capital of France? Answer in one word.",
           "Write a one-sentence description of an old oak tree in winter."]
LIMIT = 16


def compare():
    start = time.perf_counter()
    spec = MODELS['qwen3-8b']
    before = memory_available()
    m = Decoder(None, spec, tile=32)
    load = time.perf_counter()-start
    print("Loaded", round(load, 2), file=sys.stderr, flush=True)
    rows = []
    seen = {}
    for i in [0, 1, 1, 0]:
        for width in ([8, 32] if len(rows) < 4 else [32, 8]):
            if memory_available() < 1024*MIB:
                raise ValueError("memory headroom below one GiB")
            m.tile = width
            result = trial(m, PROMPTS[i], LIMIT)
            ids = result["ids"]
            if not ids or ids != seen.setdefault(i, ids):
                raise ValueError("different generated IDs")
            print(i, width, len(ids), round(result["first_ms"]), round(result["total_ms"]),
                  file=sys.stderr, flush=True)
            rows.append(dict(prompt=i, tile=width, input_ids=m.ids(PROMPTS[i]), **result,
                             output=m.tokenizer.decode(ids)))
    return dict(revision=spec.revision, model=spec.name, storage="in memory", python=platform.python_version(),
                numpy=np.__version__, platform=platform.system(), architecture=platform.machine(),
                prompts=PROMPTS, limit=LIMIT, available_before=before, load_s=load, runs=rows, **process_usage())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", required=True)
    p.parse_args()
    print(json.dumps(compare(), indent=2, allow_nan=False))
