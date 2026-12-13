"""Replay two public prompts in fresh local processes and compare exact token IDs."""
import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.bench import process_usage, trial
from pagemoe.qwen import Decoder

PROMPTS = [
    "The parcel code is 472. Reply with just the parcel code.",
    "Write a Python function named square that returns the square of its argument.",
]
LIMIT = 16


def worker(key, root, window, reverse):
    spec = MODELS[key]
    start = time.perf_counter()
    decoder = Decoder(root / key, spec, window_mib=window)
    try:
        load_ms = 1000 * (time.perf_counter() - start)
        loaded = process_usage()
        trials = []
        for i in ([1, 0] if reverse else [0, 1]):
            row = trial(decoder, PROMPTS[i], LIMIT)
            trials.append(dict(prompt=i, input_ids=decoder.ids(PROMPTS[i]),
                               stop="limit" if len(row["ids"]) == LIMIT else "eos",
                               **row))
        return dict(window_mib=window, load_ms=load_ms, loaded=loaded, trials=trials,
                    window=decoder.window.stats() if decoder.window else None, **process_usage())
    finally:
        decoder.close()


def validate(rows, rounds, window):
    seen = {}
    if len(rows) != 2 * rounds or rounds < 1 or window <= 0:
        raise ValueError("incomplete benchmark")
    for i, row in enumerate(rows):
        size = row["window_mib"]
        if size != (window if (i % 2) ^ ((i // 2) % 2) else 0):
            raise ValueError("invalid comparison order")
        w = row["window"]
        if size and not (0 < w["peak_payload_bytes"] <= w["capacity_bytes"] <= size << 20):
            raise ValueError("invalid window")
        if [r["prompt"] for r in row["trials"]] != ([1, 0] if (i // 2) % 2 else [0, 1]):
            raise ValueError("wrong prompt order")
        for r in row["trials"]:
            identity = (r["ids"], r["input_ids"], r["stop"])
            if not r["ids"] or seen.setdefault(r["prompt"], identity) != identity:
                raise ValueError("token or termination mismatch")
            stamps = r["token_ms"]
            if (len(r["ids"]) != len(stamps) or len(r["ids"]) > LIMIT
                    or r["stop"] != ("limit" if len(r["ids"]) == LIMIT else "eos")
                    or not all(math.isfinite(t) and t > prev for prev, t in zip([0]+stamps, stamps))):
                raise ValueError("invalid sample length")
    return sum(len(ids) for ids, _, _ in seen.values()) * rounds


def summary(rows, size):
    runs = [r for r in rows if r["window_mib"] == size]
    trials = [t for r in runs for t in r["trials"]]
    out = {k: statistics.median(r[k] for r in runs) for k in ("peak_rss_bytes", "load_ms")}
    for k in ("first_ms", "total_ms", "decode_tps", "p95_gap_ms"):
        values = [t[k] for t in trials if t[k] is not None]
        out[k] = statistics.median(values) if values else None
    return out


def compare(key, args):
    rows = []
    for i in range(args.rounds):
        for size in ([args.window_mib, 0] if i % 2 else [0, args.window_mib]):
            cmd = [sys.executable, "-m", "research.memory", key, "--cache", str(args.cache),
                   "--worker", str(size), "--rounds", str(i+1)]
            row = json.loads(subprocess.check_output(cmd))
            rows.append(row)
            print(key, i, size, round(row["peak_rss_bytes"]/2**20, 1), "MiB",
                  [len(t["ids"]) for t in row["trials"]], file=sys.stderr, flush=True)
    pairs = validate(rows, args.rounds, args.window_mib)
    return dict(revision=MODELS[key].revision, name=MODELS[key].name, paired_ids=pairs,
                mapped=summary(rows, 0), streamed=summary(rows, args.window_mib), runs=rows)


def main():
    import tokenizers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--window-mib", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if sys.platform not in ("darwin", "linux") or args.rounds < 1 or args.window_mib <= 0:
        p.error("requires macOS or Linux, positive window and rounds")
    if args.worker is not None:
        print(json.dumps(worker(args.models[0], args.cache, args.worker, args.rounds % 2 == 0)))
        return
    report = dict(system=platform.system(), architecture=platform.machine(),
                  python=platform.python_version(), numpy=np.__version__, tokenizers=tokenizers.__version__,
                  prompts=PROMPTS, limit=LIMIT, rounds=args.rounds, window_mib=args.window_mib,
                  reports={key: compare(key, args) for key in dict.fromkeys(args.models)})
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
