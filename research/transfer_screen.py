"""Distill cross-subject donor preferences with no evaluation-time teacher."""

import json
import re
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np
from research.pro_trial import panel
from research.science_advice import PRIOR, pick, center


def standard(a):
    a = np.asarray(a, dtype="d")
    return (a - a.mean()) / max(float(a.std()), 1e-8)


def features(text, receiver):
    q = set(re.findall(r"\w+", text["question"].casefold()))
    opts = text["options"]
    length = standard([np.log1p(len(s)) for s in opts])
    numeric = standard([sum(c.isdigit() for c in s) / max(len(s), 1) for s in opts])

    def overlap(s):
        toks = set(re.findall(r"\w+", s.casefold()))
        return len(q & toks) / max(1, len(toks))

    common = standard([overlap(s) for s in opts])
    return np.stack(
        [receiver, length, numeric, common, receiver * length, receiver * numeric, receiver * common],
        axis=1,
    )


def fit(old, source, subject):
    train = [d for d in old if d["category"] != subject]
    if len(train) != 65 or any(d["category"] == subject for d in train):
        raise ValueError("expected 13 training subjects")
    xs, ys = [], []
    for d in train:
        a, b = [standard(center(d["calls"][i]["scores"], train, subject, i)) for i in (0, 1)]
        xs.append(features(source[d["id"]], a))
        ys.append(np.column_stack([b - a, np.roll(b, 1) - a]))
    x, y = np.vstack(xs), np.vstack(ys)
    beta = np.linalg.solve(x.T @ x + 64 * np.eye(x.shape[1]), x.T @ y)
    return beta.astype("<f2").tobytes()


def predict(text, receiver, weights):
    x = standard(receiver)
    beta = np.frombuffer(weights, "<f2").reshape(7, 2).astype("d")
    values = x[:, None] + features(text, x) @ beta
    return values.argmax(axis=0).tolist()


def run(raw, advice):
    old = json.loads(PRIOR.read_bytes())["decisions"]
    source = {r["question_id"]: r for r in panel(raw)}
    weights = {d: fit(old, source, d) for d in sorted({r["category"] for r in old})}
    rows = pick(raw, old)
    results = []
    if len(rows) != len(advice["rows"]):
        raise ValueError("incomplete evaluation")
    for text, d in zip(rows, advice["rows"]):
        if (text["question_id"], text["category"], text["answer_index"], len(text["options"])) != (
            d["id"],
            d["category"],
            d["answer"],
            len(d["calls"][0]["scores"]),
        ):
            raise ValueError("dataset mismatch")
        receiver = center(d["calls"][0]["scores"], old, d["category"], 0)
        results.append(predict(text, receiver, weights[d["category"]]))
    return dict(
        source=sha256(raw).hexdigest(),
        weights={s: w.hex() for s, w in weights.items()},
        predictions=results,
    )


if __name__ == "__main__":
    raw, advice, out = map(Path, sys.argv[1:])
    result = run(raw.read_bytes(), json.loads(advice.read_bytes()))
    with out.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
