"""Audit public metadata and controls without running the hidden verifier."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from research.online_report import require
from research.science_control import TRAIN
from research.science_tools import METHODS, program
from research.science_trial import REV, TASK

ROOT = Path(__file__).resolve().parents[1]
RUN = "9786f2e24bb58ccca733455d7ec3656663794c1a0a302dcf320dcc0e70aea1c9"
CONTROL = "fcbf66daf50468134b1ac0322979972e3317fdf6d149a9b7a25d39a321080eb4"


def analyze(raw, control):
    require(raw["task"] == TASK and raw["revision"] == REV and raw["harbor"] == "0.25.0")
    require(raw["reward"] in (0, 1) and 0 < raw["seconds"] < float("inf"))
    ranks = raw["top3"]
    require(set(ranks) == {"qwen3", "coder"})
    require(all(len(set(row)) == len(row) == 3 and set(row) <= METHODS.keys() for row in ranks.values()))
    keys = list(dict.fromkeys(ranks["qwen3"] + ranks["coder"]))
    scores = raw["validation"]
    require(list(scores) == keys and all(0 <= value <= 1 for value in scores.values()))
    choice = max(keys, key=scores.get)
    require(choice == raw["choice"] and raw["digest"] == sha256(program(choice).encode()).hexdigest())
    require(control["training"] == TRAIN and set(control["scores"]) == set(METHODS))
    require(all(0 <= v <= 1 for v in control["scores"].values()))
    best = max(control["scores"][k] for k in keys)
    null = control["nullMax"]
    require(len(null) == 19 and all(0 <= v <= 1 for v in null))
    require(control["nullMedian"] == median(null) and best == control["shortlistBest"])
    require(sum(v >= best for v in null) == control["atLeast"])
    return dict(
        reward=raw["reward"],
        candidates=len(keys),
        selected=choice,
        bestTraining=scores[choice],
        allMethods=max(control["scores"].values()),
        replay=best,
        shuffledMedian=median(null),
        atLeast=control["atLeast"],
    )


def generate():
    raw = (ROOT / "results" / "harbor-science.json").read_bytes()
    control = (ROOT / "results" / "science-control.json").read_bytes()
    require(sha256(raw).hexdigest() == RUN and sha256(control).hexdigest() == CONTROL)
    return analyze(json.loads(raw), json.loads(control))


if __name__ == "__main__":
    print(json.dumps(generate()))
