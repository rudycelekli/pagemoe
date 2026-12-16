"""Export only public task identity, aggregate metrics, and submission digest."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

TASK = "tasks/mathematical-sciences/statistics/symbolic-regression"
REV = "f81afac4f11048e77a15dfc8fb1dbfb897fea0ce"


def export(folder):
    paths = list(folder.glob("*/*/result.json"))
    if len(paths) != 1:
        raise ValueError("expected one trial")
    trial = json.loads(paths[0].read_bytes())
    if trial.get("exception_info") or not trial.get("verifier_result"):
        raise ValueError("trial infrastructure error")
    rewards = trial["verifier_result"]["rewards"]
    if set(rewards) != {"reward"} or rewards["reward"] not in (0, 1):
        raise ValueError("invalid reward")
    meta = trial["agent_result"]["metadata"]
    return dict(
        commit=os.environ["GITHUB_SHA"],
        revision=REV,
        task=TASK,
        harbor="0.25.0",
        reward=rewards["reward"],
        **{k: meta[k] for k in ("top3", "validation", "choice", "digest", "seconds")},
    )


if __name__ == "__main__":
    data = json.dumps(export(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")).encode()
    with Path(sys.argv[2]).open("xb") as f:
        f.write(data)
    print(sha256(data).hexdigest())
