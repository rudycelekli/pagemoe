"""One isolated inference worker. No benchmark answers enter this process."""

import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.qwen import Decoder
from research.pro_trial import score

NAMES = ("qwen3", "qwen25")


def run(cache, names, window, prompts):
    start = perf_counter()
    models = [Decoder(cache / name, spec=MODELS[name], tile=64, window_mib=window) for name in names]
    calls = {}
    reads = {}
    for name, model in zip(names, models):
        calls[name] = []
        for q, opts in prompts:
            call = score(model, q, opts)
            if not np.isfinite(call["scores"]).all():
                raise ValueError("invalid scores")
            calls[name].append(call)
        reads[name] = model.window.bytes_read if window else None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        calls=calls,
        projectionBytes=reads,
        seconds=perf_counter() - start,
        peakBytes=peak if sys.platform == "darwin" else 1024 * peak,
        revisions={n: MODELS[n].revision for n in names},
        windowMiB=window,
    )


def worker(cache, names, window, prompts):
    import subprocess

    raw = subprocess.check_output(
        [sys.executable, "-m", "research.science_rank", str(cache), str(window), *names],
        input=json.dumps(prompts).encode(),
        timeout=1800,
    )
    return json.loads(raw)


if __name__ == "__main__":
    print(
        json.dumps(
            run(Path(sys.argv[1]), sys.argv[3:], int(sys.argv[2]), json.load(sys.stdin)), allow_nan=False
        )
    )
