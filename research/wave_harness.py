"""Score a fixed numerical method in Harbor. No model or training data required."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from research.science_trial import REV

TASKS = ("baseline-free-localization", "virtual-baseline-localization")
ROOT = "tasks/engineering-sciences/mechanical-engineering/"


def program(index):
    if type(index) is not int or index not in range(4):
        raise ValueError("invalid public solver ID")
    src = Path(__file__).with_name("wave_solver.py").read_text()
    marker = "\nCHOICE = 0\n"
    if src.count(marker) != 1:
        raise ValueError("unexpected solver template")
    return src.replace(marker, f"\nCHOICE = {index}\n").encode()


def export(folder, task, index):
    files = list(folder.glob("*/*/result.json"))
    if len(files) != 1 or task not in TASKS:
        raise ValueError("expected one trial for a supported task")
    record = json.loads(files[0].read_bytes())
    if record.get("exception_info") or not record.get("verifier_result"):
        raise ValueError("ungraded trial")
    reward = record["verifier_result"]["rewards"]
    if (
        set(reward) != {"reward"}
        or type(reward["reward"]) not in (int, float)
        or reward["reward"] not in (0, 1)
    ):
        raise ValueError("expected a binary grade")
    digest = sha256(program(index)).hexdigest()
    metadata = record["agent_result"]["metadata"]
    if (metadata["digest"], metadata["id"], metadata["task"]) != (digest, index, task):
        raise ValueError("submission mismatch")
    return dict(task=ROOT + task, revision=REV, id=index, digest=digest, reward=reward["reward"])


if __name__ == "__main__":
    folder, target = map(Path, sys.argv[1:])
    result = export(folder, os.environ["TASK_NAME"], int(os.environ["METHOD"]))
    with target.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(sha256(target.read_bytes()).hexdigest())
