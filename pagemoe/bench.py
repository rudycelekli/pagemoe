"""Measure user-visible token timing separately from checkpoint load."""

import argparse
import json
import platform
import statistics
import sys
import time

import numpy as np

from .qwen import FILES, Qwen

PROMPTS = [
    "Write a Python function to add two numbers.",
    "Explain why the sky is blue in one sentence.",
    "Write a short story about a train.",
]


def process_usage():
    """Process lifetime high-water mark, including startup and checkpoint verification."""
    if sys.platform not in ("darwin", "linux"):
        return {}
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(peak_rss_bytes=r.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                minor_faults=r.ru_minflt, major_faults=r.ru_majflt)


def timing(stamps, elapsed):
    intervals = np.diff(stamps)
    if len(intervals) and np.any(intervals <= 0):
        raise ValueError("token timestamps must increase")
    return dict(
        first_ms=stamps[0] if stamps else None,
        decode_tps=1000 / float(np.mean(intervals)) if len(intervals) else None,
        p95_gap_ms=float(np.percentile(intervals, 95)) if len(intervals) else None,
        total_ms=elapsed,
    )


def trial(model, prompt, n):
    ids = []
    stamps = []
    start = time.perf_counter()
    for token in model.generate(prompt, n):
        stamps.append(1000 * (time.perf_counter() - start))
        ids.append(token)
    elapsed = 1000 * (time.perf_counter() - start)
    return dict(ids=ids, token_ms=stamps, **timing(stamps, elapsed))


def run(model, rounds, n):
    variants = ["serial", "dispatch"] if sys.platform == "darwin" else ["serial"]
    reference = {}
    rows = []
    for mode in variants:
        model.parallel = mode == "dispatch"
        trial(model, "Hi", 2)
    for r in range(rounds):
        for i, prompt in enumerate(PROMPTS):
            for mode in variants if (i + r) % 2 == 0 else variants[::-1]:
                model.parallel = mode == "dispatch"
                row = trial(model, prompt, n)
                if not row["ids"] or reference.setdefault(i, row["ids"]) != row["ids"]:
                    raise ValueError(f"token parity failed for prompt {i}")
                print(
                    f"{r + 1}/{rounds} · {mode} · {i} · {row['first_ms']:.0f} ms",
                    file=sys.stderr,
                    flush=True,
                )
                rows.append(dict(mode=mode, prompt=i, round=r, **row))
    medians = {
        mode: {
            k: statistics.median(x[k] for x in rows if x["mode"] == mode and x[k] is not None)
            for k in ("first_ms", "decode_tps", "p95_gap_ms", "total_ms")
            if any(x[k] is not None for x in rows if x["mode"] == mode)
        }
        for mode in variants
    }
    return dict(prompts=PROMPTS, limit=n, medians=medians, trials=rows)


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fetch", action="store_true", help="fetch ~347 MB once for this process")
    src.add_argument("--directory")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--tokens", type=int, default=24)
    a = p.parse_args()
    if a.rounds < 1 or not 2 <= a.tokens <= 960:
        p.error("positive rounds and 2–960 tokens required")
    t = time.perf_counter()
    m = Qwen(a.directory, tile=0)  # Reproduce the original dispatch study.
    load = time.perf_counter() - t
    report = run(m, a.rounds, a.tokens)
    report.update(process_usage())
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                system=platform.system(),
                architecture=platform.machine(),
                numpy=np.__version__,
                checkpoint=FILES,
                load_seconds=load,
                source="fetch" if a.fetch else "local",
                **report,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
