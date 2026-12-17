"""Bind generic engineering method IDs to numerical artifacts and Harbor grades."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from research.science_trial import REV

METHODS = {
    "microarch-modeling": ("engineering-sciences/electrical-engineering", "ipc_methods.py"),
    "navigation-sensor-calibration": (
        "engineering-sciences/electrical-engineering",
        "navigation_methods.py",
    ),
    "small-area-equivalence": ("mathematical-sciences/statistics", "survey_methods.py"),
    "sparse-network-assimilation": ("earth-sciences/atmospheric-sciences", "assimilation_methods.py"),
}


def task_path(task):
    return "tasks/" + METHODS[task][0] + "/" + task


def program(task, index):
    if task not in METHODS or type(index) is not int or index not in range(3):
        raise ValueError("unsupported task or method")
    text = Path(__file__).with_name(METHODS[task][1]).read_text()
    token = "\nCHOICE = 0\n"
    if text.count(token) != 1:
        raise ValueError("expected one method selector")
    return text.replace(token, f"\nCHOICE = {index}\n").encode()


def export(folder, task, index):
    files = list(folder.glob("*/*/result.json"))
    if len(files) != 1:
        raise ValueError("expected one trial")
    trial = json.loads(files[0].read_bytes())
    if trial.get("exception_info") or not trial.get("verifier_result"):
        raise ValueError("ungraded trial")
    reward = trial["verifier_result"]["rewards"]
    if (
        set(reward) != {"reward"}
        or type(reward["reward"]) not in (int, float)
        or reward["reward"] not in (0, 1)
    ):
        raise ValueError("expected a binary grade")
    digest = sha256(program(task, index)).hexdigest()
    meta = trial["agent_result"]["metadata"]
    if (
        type(meta["id"]) is not int
        or (meta["digest"], meta["id"], meta["task"]) != (digest, index, task)
        or trial.get("task_name") not in (task, "terminal-bench-science/" + task, task_path(task))
    ):
        raise ValueError("submission mismatch")
    return dict(task=task_path(task), revision=REV, id=index, digest=digest, reward=reward["reward"])


if __name__ == "__main__":
    folder, target = map(Path, sys.argv[1:])
    result = export(folder, os.environ["TASK_NAME"], int(os.environ["METHOD"]))
    with target.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(sha256(target.read_bytes()).hexdigest())
