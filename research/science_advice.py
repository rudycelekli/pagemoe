"""Disjoint reasoning screen. Only the parent process receives evaluation labels."""

import io
import json
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
from research.pro_trial import DATA
from research.science_rank import NAMES, worker

PRIOR = Path(__file__).resolve().parents[1] / "results/pro-pilot.json"


def pick(raw, old):
    import pyarrow.parquet as pq

    if sha256(raw).hexdigest() != DATA:
        raise ValueError("wrong dataset")
    seen = {row["id"] for row in old}
    rows = pq.read_table(
        io.BytesIO(raw), columns=["question_id", "category", "question", "options", "answer_index"]
    ).to_pylist()

    def key(row):
        return sha256(f"PageMoE-advice-v1/{row['question_id']}".encode()).digest()

    return [
        r
        for cat in sorted({r["category"] for r in old})
        for r in sorted(
            (r for r in rows if r["question_id"] not in seen and r["category"] == cat), key=key
        )[:6]
    ]


def center(scores, ref, category, model):
    logits = np.log(np.maximum(1e-30, scores))
    for j in range(len(logits)):
        sample = [
            r["calls"][model]["scores"][j] for r in ref if r["category"] != category and r["n"] > j
        ]
        logits[j] -= np.mean(np.log(np.maximum(1e-30, sample)))
    return logits


def decisions(scores, ref, category):
    a, b = [center(s, ref, category, i) for i, s in enumerate(scores)]
    advice = np.clip(np.rint(b * 8), -127, 127).astype("i1").tobytes()
    decoded = np.frombuffer(advice, "i1") / 8
    values = [*scores, a, b, a + decoded, a + b, a + np.roll(decoded, 1)]
    return dict(
        zip(
            ("qwen3", "qwen25", "receiver", "donor", "relay", "float", "shifted"),
            [int(np.argmax(v)) for v in values],
        )
    ), advice.hex()


def trial(dataset, cache, out):
    if out.exists():
        raise FileExistsError(out)
    ref = json.loads(PRIOR.read_bytes())["decisions"]
    rows = pick(dataset.read_bytes(), ref)
    prompts = [(r["question"], r["options"]) for r in rows]
    records = []
    for name in NAMES:
        data = worker(cache, [name], 8, prompts)
        records.append(data)
        print(name, data["seconds"], data["peakBytes"], flush=True)
    calls = [r.pop("calls")[n] for n, r in zip(NAMES, records)]
    results = []
    for i, row in enumerate(rows):
        c = [x[i] for x in calls]
        pred, msg = decisions([x["scores"] for x in c], ref, row["category"])
        results.append(
            dict(id=row["question_id"], category=row["category"], calls=c, pred=pred, advice=msg)
        )
    for row, d in zip(rows, results):
        d["answer"] = row["answer_index"]
    with out.open("x") as f:
        json.dump(
            dict(
                source=DATA,
                calibration=sha256(PRIOR.read_bytes()).hexdigest(),
                workers=records,
                rows=results,
            ),
            f,
            separators=(",", ":"),
            allow_nan=False,
        )


if __name__ == "__main__":
    trial(*map(Path, sys.argv[1:]))
