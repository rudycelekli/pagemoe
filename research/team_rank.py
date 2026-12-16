"""Run two local models on your own six alternatives. Returns indices only."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from research.science_rank import NAMES, worker
from research.science_team import rank, policy
from pagemoe.adapters import MODELS
from pagemoe.resources import storage


def shortlist(cache, request):
    if not isinstance(request, dict) or set(request) != {"question", "options"}:
        raise ValueError("expected question and options")
    q, opts = request["question"], request["options"]
    if not isinstance(q, str) or not q.strip() or not isinstance(opts, list) or len(opts) != 6:
        raise ValueError("expected a question and six options")
    if not all(isinstance(s, str) and s.strip() for s in opts) or len({s.strip() for s in opts}) != 6:
        raise ValueError("each option must be distinct non-empty text")
    for n in NAMES:
        info = storage(cache / n, MODELS[n])
        if info["missing_bytes"] or info["invalid_files"]:
            raise ValueError(f"missing or invalid {n} checkpoint in --cache")
    begin = perf_counter()
    queries = [(q, opts), (q, opts[::-1])]
    reports = [worker(cache, [n], 8, queries, branch=True) for n in NAMES]
    return dict(
        zeroBasedChoices=policy("relay", reports),
        rankings={n: rank(r["calls"][n]) for n, r in zip(NAMES, reports)},
        peakWorkerMiB=max(r["peakBytes"] for r in reports) / 2**20,
        projectionBytes=sum(r["projectionBytes"][n] for n, r in zip(NAMES, reports)),
        seconds=perf_counter() - begin,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    raw = sys.stdin.buffer.read(65537)
    if len(raw) > 65536:
        parser.error("input JSON must be at most 64 KiB")
    try:
        result = shortlist(args.cache, json.loads(raw))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
