"""Post-hoc diagnostic on public training data only. Never runs a benchmark grader."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from research.science_tools import METHODS, program

TRAIN = "c043a37dbadfecce4b46ce7fa408c46311be02d021eb779338fdf6c0441e7c2f"
RAW = Path(__file__).resolve().parents[1] / "results/harbor-science.json"


def replay(job):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import f1_score

    x, y, index, candidates = job
    if index:
        y = np.random.default_rng(2300 + index).permutation(y)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=17).split(x, y))
    scores = {}
    for name in candidates if index else METHODS:
        # Only checked-in templates, no user or model generated Python.
        env = {}
        exec(compile(program(name), "<fixed template>", "exec"), env)
        predictions = np.empty_like(y)
        for fit, valid in folds:
            predictions[valid] = env["predict"](x[fit], y[fit], x[valid])
        scores[name] = float(f1_score(y, predictions, average="macro"))
    return scores


def diagnostic(training):
    import sklearn

    if sha256(training.read_bytes()).hexdigest() != TRAIN:
        raise ValueError("expected the public training file")
    record = json.loads(RAW.read_bytes())
    candidates = list(record["validation"])
    with np.load(training, allow_pickle=False) as data:
        x, y = data["X"], data["y"]
    start = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, [(x, y, i, candidates) for i in range(20)]))
    best = max(rows[0][k] for k in candidates)
    maxima = [max(row.values()) for row in rows[1:]]
    return dict(
        training=TRAIN,
        version=sklearn.__version__,
        scores=rows[0],
        shortlistBest=best,
        nullMax=maxima,
        nullMedian=median(maxima),
        atLeast=sum(v >= best for v in maxima),
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = diagnostic(a.training)
    with a.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(report)
