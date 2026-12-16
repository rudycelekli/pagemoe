"""Export a single official grade, rejecting failures in the measurement process."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from research.science_trial import REV
from research.science_team import TASKS, policy


def export(folder, problem, arm):
    paths = list(folder.glob("*/*/result.json"))
    if len(paths) != 1:
        raise ValueError("expected one trial")
    trial = json.loads(paths[0].read_bytes())
    if trial.get("exception_info") or not trial.get("verifier_result"):
        raise ValueError("infrastructure failure")
    rewards = trial["verifier_result"]["rewards"]
    if (
        set(rewards) != {"reward"}
        or type(rewards["reward"]) not in (int, float)
        or rewards["reward"] not in (0, 1)
    ):
        raise ValueError("expected binary grade")
    meta = trial["agent_result"]["metadata"]
    if (meta["arm"], meta["problem"]) != (arm, problem) or policy(arm, meta["records"]) != meta[
        "selected"
    ]:
        raise ValueError("selection mismatch")
    return dict(
        commit=os.environ["GITHUB_SHA"],
        run=os.environ["GITHUB_RUN_ID"],
        revision=REV,
        task=TASKS[problem],
        harbor="0.25.0",
        engine=meta.get("engine", "stream"),
        reward=rewards["reward"],
        **{
            k: meta[k]
            for k in (
                "problem",
                "arm",
                "records",
                "selected",
                "instruction",
                "tool",
                "submission",
                "inferenceSeconds",
                "agentSeconds",
            )
        },
    )


if __name__ == "__main__":
    data = export(Path(sys.argv[1]), os.environ["PROBLEM"], os.environ["ARM"])
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    with Path(sys.argv[2]).open("xb") as f:
        f.write(raw)
    print(sha256(raw).hexdigest())
