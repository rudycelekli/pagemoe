"""Offline paired workload for shared decode projections on the bounded weight reader."""
import argparse
import json
import statistics
import sys
from pathlib import Path

from pagemoe.adapters import MODELS
from pagemoe.batch import batch, parallel_batch, verify
from pagemoe.qwen import Decoder

PROMPTS = [f"Write a Python function called {name} that {task}." for name, task in (
    ("triple", "multiplies its input by three"),
    ("last", "returns the last item of a list"),
    ("area", "computes the area of a rectangle"),
    ("is_even", "tests whether an integer is even"),
)]
LIMIT = 8


def compare(root, key):
    m = Decoder(root / key, MODELS[key], window_mib=8)
    try:
        ids = [m.ids(p) for p in PROMPTS]
        list(m.generate("Hi", 2))
        trials = []
        for order in ((1, 4), (4, 1)):
            pair = {}
            for lanes in order:
                before = m.window.stats()
                run = (batch(m, PROMPTS, LIMIT) if lanes == 1 else
                       parallel_batch(m, PROMPTS, LIMIT, lanes))
                after = m.window.stats()
                pair[str(lanes)] = dict(
                    ms=run["elapsed_ms"], kv_bytes=run["kv_bytes"], reused=run["reused"],
                    output=[r["generated"] for r in run["responses"]],
                    payload_bytes=after["payload_bytes"]-before["payload_bytes"],
                    reads=after["read_calls"]-before["read_calls"],
                )
                if lanes == order[0]:
                    reference = run
                else:
                    verify(reference, run)
                print(key, lanes, round(run["elapsed_ms"]), file=sys.stderr, flush=True)
            if trials and trials[0]["1"]["output"] != pair["1"]["output"]:
                raise ValueError("nondeterministic replay")
            trials.append(pair)
        return dict(inputs=ids, revision=m.spec.revision, trials=trials)
    finally:
        m.close()


def ratios(trials):
    def median(lanes, field):
        return statistics.median(t[lanes][field] for t in trials)
    return median("1", "ms")/median("4", "ms"), 1-median("4", "payload_bytes")/median("1", "payload_bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    args = p.parse_args()
    runs = {}
    for key in dict.fromkeys(args.models):
        runs[key] = compare(args.cache, key)
        print(key, ratios(runs[key]["trials"]), file=sys.stderr, flush=True)
    print(json.dumps(dict(prompts=PROMPTS, limit=LIMIT, window_mib=8, reports=runs), indent=2))
