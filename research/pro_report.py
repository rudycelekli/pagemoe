"""Validate the 70-question CPU pilot against the saved scores."""

from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from pagemoe.adapters import MODELS
from research.online_report import require, pair
from research.pro_trial import NAMES, DATA

ROOT = Path(__file__).resolve().parents[1]
PIN = "daba16fda0a74fc8d87f7c20b6c2e2bfbd15658a729ed31449be3e4276de4cba"


def winner(values):
    return max(range(len(values)), key=values.__getitem__)


def analyze(record):
    require(record["source"] == DATA and record["revisions"] == {k: MODELS[k].revision for k in NAMES})
    rows = record["decisions"]
    require(len(rows) == 70 and len({r["id"] for r in rows}) == 70)
    require(sorted(Counter(r["category"] for r in rows).values()) == [5] * 14)
    require(
        len(record["loadSeconds"]) == 3 and all(isfinite(t) and t > 0 for t in record["loadSeconds"])
    )
    y = []
    predictions = {k: [] for k in [*NAMES, "majority", "probabilities"]}
    times = Counter()
    early = 0
    subjects = {}
    for r in rows:
        n = r["n"]
        require(type(n) is int and 3 <= n <= 10 and type(r["answer"]) is int and 0 <= r["answer"] < n)
        require(len(r["calls"]) == 3)
        y.append(r["answer"])
        scores = []
        for i, (k, c) in enumerate(zip(NAMES, r["calls"])):
            p = c["scores"]
            require(len(p) == n and all(0 <= v <= 1 for v in p) and abs(sum(p) - 1) < 1e-8)
            require(
                type(c["tokens"]) is int and 0 < c["tokens"] <= 4096 and 0 < c["seconds"] < float("inf")
            )
            times[k] += c["seconds"]
            if i < r["used"]:
                times["conditional"] += c["seconds"]
            scores.append(p)
            predictions[k].append(winner(p))
        picks = [winner(p) for p in scores]
        used = 2 if picks[0] == picks[1] else 3
        require(used == r["used"])
        early += 3 - used
        soft = winner([sum(v) for v in zip(*scores)])
        choice, count = Counter(picks).most_common(1)[0]
        expected = choice if count >= 2 else soft
        require(expected == r["pred"])
        predictions["majority"].append(expected)
        predictions["probabilities"].append(soft)
        group = subjects.setdefault(r["category"], Counter())
        for k, values in predictions.items():
            group[k] += int(values[-1] == y[-1])
    correct = {k: sum(a == b for a, b in zip(v, y)) for k, v in predictions.items()}
    return dict(
        n=len(rows),
        early=early,
        allSeconds=sum(times[k] for k in NAMES),
        times=dict(times),
        correct=correct,
        paired={k: pair(predictions["majority"], v, y) for k, v in predictions.items()},
        chance=sum(1 / r["n"] for r in rows),
        subjects=subjects,
        optionCounts={k: dict(Counter(v)) for k, v in predictions.items()},
        win=correct["majority"] > max(correct[k] for k in NAMES),
    )


def generate():
    data = (ROOT / "results" / "pro-pilot.json").read_bytes()
    require(sha256(data).hexdigest() == PIN)
    return analyze(json.loads(data))


if __name__ == "__main__":
    print(json.dumps(generate(), allow_nan=False))
