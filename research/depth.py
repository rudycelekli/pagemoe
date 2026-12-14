"""Prospective test of a six-guess final pass on two seen and one unseen prompt."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from pagemoe.adapters import MODELS
from research.duel import page, PROMPTS, LIMIT, TARGET
from research.scale import install

TASKS = dict(PROMPTS, transfer="Name a drawback of storing model weights on a disk. Answer in one sentence.")
ORDER = (("transfer", 6), ("code", 5), ("count", 6))


def validate(rows):
    if len(rows) != 6:
        raise ValueError("missing depth pair")
    for index, (task, first) in enumerate(ORDER):
        a, b = rows[2*index:2*index+2]
        if (a["depth"], b["depth"]) != (first, 11-first):
            raise ValueError("unexpected depth order")
        if a["input_ids"] != b["input_ids"] or a["ids"] != b["ids"]:
            raise ValueError("depth changed tokens")
        for r in (a, b):
            if r["task"] != task or r["prompt"] != TASKS[task] or len(r["ids"]) != LIMIT:
                raise ValueError("unexpected workload or early stop")
            s = r["speculative"]
            if s["passes"]+s["accepted"] != LIMIT-1 or s["probes"] or "prefill" in s:
                raise ValueError("unexpected decoding mode")
            if any(span["drafted"] > r["depth"] for span in s["spans"]):
                raise ValueError("depth cap exceeded")


def run(root):
    rows = []
    for task, first in ORDER:
        for depth in (first, 11-first):
            cmd = [sys.executable, "-m", "research.depth", "--root", str(root),
                   "--task", task, "--depth", str(depth)]
            data = subprocess.check_output(cmd, text=True)
            print("DEPTH", data.strip(), flush=True)
            rows.append(json.loads(data))
    validate(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--depth", type=int, choices=[5,6], default=6)
    p.add_argument("--ci-fetch", action="store_true")
    a = p.parse_args()
    if a.ci_fetch:
        if os.environ.get("GITHUB_ACTIONS") != "true":
            p.error("use --root with existing files")
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory(dir="/dev/shm") as mem:
            root = Path(folder)
            for key in ("qwen3", TARGET):
                (root/key).mkdir()
                install(MODELS[key], root/key, Path(mem))
            run(root)
    elif not a.root:
        p.error("--root is required for offline trials")
    elif a.task:
        row = page(a.root, "fixed", TASKS[a.task], depth=a.depth)
        row.update(depth=a.depth, task=a.task, prompt=TASKS[a.task])
        print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    else:
        run(a.root)
