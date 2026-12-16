"""Two ranked strategies under an identical solver budget. No hidden feedback."""

from hashlib import sha256
from pathlib import Path
import json
import math
import sys

from research import science_spin, science_tables
from research.science_rank import NAMES, worker

TASKS = {
    "spin": "tasks/physical-sciences/physics/spin-glass-groundstate",
    "tables": "tasks/mathematical-sciences/operations-research/linked-cell-suppression",
}
TOOLS = {"spin": science_spin, "tables": science_tables}
ARMS = (*NAMES, "relay", "fixed")


def questions(task, instruction):
    options = TOOLS[task].OPTIONS
    question = instruction.strip() + "\nWhich optimization strategy is most promising for this problem?"
    return [(question, options), (question, options[::-1])]


def rank(calls):
    a, b = [c["scores"] for c in calls]
    if any(
        len(s) != 6 or not all(math.isfinite(p) and 0 <= p <= 1 for p in s) or abs(sum(s) - 1) > 1e-6
        for s in (a, b)
    ):
        raise ValueError("invalid probability vector")
    return sorted(
        range(6), key=lambda j: -(math.log(max(a[j], 1e-300)) + math.log(max(b[5 - j], 1e-300)))
    )


def participants(arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    return NAMES if arm == "relay" else (() if arm == "fixed" else (arm,))


def policy(arm, records):
    names = participants(arm)
    if len(names) != len(records):
        raise ValueError("wrong model count")
    ranks = [rank(r["calls"][n]) for n, r in zip(names, records)]
    if arm == "fixed":
        return [0, 1]
    first = ranks[0][0]
    return [first, next(j for j in ranks[-1] if j != first)]


def control(folder, cache, path):
    if path.exists():
        raise FileExistsError(path)
    prompts = []
    hashes = {}
    for task, slug in TASKS.items():
        text = (folder / (slug.split("/")[-1] + ".md")).read_text()
        prompts.extend(questions(task, text))
        hashes[task] = sha256(text.strip().encode()).hexdigest()
    measures = {}
    for key, names, window in [("mapped", NAMES, 0)] + [
        (n, (n,), w) if w == 0 else ("stream-" + n, (n,), w) for n in NAMES for w in (0, 8)
    ]:
        record = worker(cache, names, window, prompts)
        print(key, record["peakBytes"], record["seconds"], flush=True)
        measures[key] = record
    with path.open("x") as f:
        json.dump(
            dict(instructions=hashes, measures=measures), f, separators=(",", ":"), allow_nan=False
        )


if __name__ == "__main__":
    control(*map(Path, sys.argv[1:]))
