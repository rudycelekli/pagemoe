"""MMLU-Pro zero-shot pilot using native packed PageMoE decoders."""

import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from string import ascii_uppercase
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from pagemoe.adapters import MODELS
from pagemoe.qwen import Decoder

REV = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
DATA = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
NAMES = ("qwen3", "qwen25", "smol")


def panel(data):
    import pyarrow.parquet as pq

    if sha256(data).hexdigest() != DATA:
        raise ValueError("unexpected data")
    rows = pq.read_table(
        io.BytesIO(data), columns=["question_id", "question", "options", "category", "answer_index"]
    ).to_pylist()
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)

    def order(row):
        return sha256(f"PageMoE-pro-v1/{row['question_id']}".encode()).digest()

    chosen = [row for category in sorted(groups) for row in sorted(groups[category], key=order)[:5]]
    if len(chosen) != 70 or len({r["question_id"] for r in chosen}) != 70:
        raise ValueError("unexpected panel")
    return chosen


def prompt(question, options):
    choices = "\n".join(f"{letter}. {option}" for letter, option in zip(ascii_uppercase, options))
    return f"Choose the correct option. Reply with only the capital letter.\n{question}\n{choices}"


def score(model, question, options):
    begin = perf_counter()
    ids = model.ids(prompt(question, options))
    if len(ids) > 4096 or not 3 <= len(options) <= 10:
        raise ValueError("unsupported input")
    letters = [
        model.tokenizer.encode(c, add_special_tokens=False).ids for c in ascii_uppercase[: len(options)]
    ]
    if any(len(item) != 1 for item in letters):
        raise ValueError("expected single-token answer labels")
    cache = model.allocate(len(ids))
    for start in range(0, len(ids), model.tile):
        logits = model._chunk(
            ids[start : start + model.tile], start, cache, start + model.tile >= len(ids)
        )
    values = logits[[a[0] for a in letters]].astype("d")
    probs = np.exp(values - values.max())
    return dict(tokens=len(ids), scores=(probs / probs.sum()).tolist(), seconds=perf_counter() - begin)


def vote(scores):
    # Majority is final after two agreeing votes, even if a third model is available.
    a, b = map(np.argmax, scores[:2])
    if a == b:
        return int(a)
    if len(scores) != 3:
        raise ValueError("need a third vote")
    c = int(np.argmax(scores[2]))
    if c in (a, b):
        return c
    return int(np.argmax(np.sum(scores, axis=0)))


def run(rows, cache):
    models = []
    loads = []
    for name in NAMES:
        start = perf_counter()
        models.append(Decoder(cache / name, spec=MODELS[name], tile=64))
        loads.append(perf_counter() - start)
    decisions = []

    def query(i):
        return score(models[i], row["question"], row["options"])

    for j, row in enumerate(rows):
        calls = [query(0), query(1)]
        if np.argmax(calls[0]["scores"]) != np.argmax(calls[1]["scores"]):
            calls.append(query(2))
        pred = vote([c["scores"] for c in calls])
        decisions.append(
            dict(
                id=row["question_id"],
                category=row["category"],
                n=len(row["options"]),
                calls=calls,
                pred=pred,
                used=len(calls),
            )
        )
        print("question", j + 1, "calls", len(calls), flush=True)
    # Fill in missing predictions only after the conditional policy finishes.
    for row, decision in zip(rows, decisions):
        if decision["used"] == 2:
            decision["calls"].append(query(2))
        decision["answer"] = row["answer_index"]
    return dict(
        commit=os.environ.get("GITHUB_SHA"),
        source=DATA,
        revisions={name: MODELS[name].revision for name in NAMES},
        loadSeconds=loads,
        decisions=decisions,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path)
    data.add_argument("--fetch", action="store_true")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    a = p.parse_args()
    if a.record.exists():
        p.error("choose a new output path")
    if a.fetch:
        with urlopen(
            f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{REV}/data/test-00000-of-00001.parquet",
            timeout=120,
        ) as f:
            raw = f.read(4144186)
    else:
        raw = a.dataset.read_bytes()
    result = run(panel(raw), a.cache)
    encoded = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    with a.record.open("xb") as f:
        f.write(encoded)
    print(sha256(encoded).hexdigest())
