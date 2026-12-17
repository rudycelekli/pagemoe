"""Bind public photometry method IDs to Harbor verifier grades."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from research.science_trial import REV

ROOT = "tasks/physical-sciences/astronomy/"
METHODS = {
    "variable-star-vetting": "variable_methods.py",
    "tess-transit-vetting": "transit_methods.py",
}


def program(task, index):
    if task not in METHODS or type(index) is not int or index not in range(9):
        raise ValueError("unsupported task or solver ID")
    template = Path(__file__).with_name(METHODS[task]).read_text()
    filter_code = Path(__file__).with_name("lightcurve_filters.py").read_text()
    marker = "\nCHOICE = 0\n"
    hook = "    # PREPARE_SIGNAL"
    if template.count(marker) != 1 or template.count(hook) != 1:
        raise ValueError("unexpected numerical method template")
    prefilter, estimator = divmod(index, 3)
    if task == "variable-star-vetting":
        call = f"    magnitude = prepare_signal(t, magnitude, err, band, {prefilter})"
    else:
        call = f"    flux = prepare_signal(t, flux, err, None, {prefilter})"
    source = template.replace(marker, f"\nCHOICE = {estimator}\n\n{filter_code}\n")
    return source.replace(hook, call).encode()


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
        or trial.get("task_name") not in (task, "terminal-bench-science/" + task, ROOT + task)
    ):
        raise ValueError("submission mismatch")
    return dict(task=ROOT + task, revision=REV, id=index, digest=digest, reward=reward["reward"])


if __name__ == "__main__":
    folder, target = map(Path, sys.argv[1:])
    result = export(folder, os.environ["TASK_NAME"], int(os.environ["METHOD"]))
    with target.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(sha256(target.read_bytes()).hexdigest())
