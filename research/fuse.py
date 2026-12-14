"""Check final-group draft verification on the two frozen CPU prompts."""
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


def validate(rows):
    if len(rows) != 4:
        raise ValueError("missing modes")
    for index, task in enumerate(("code", "count")):
        a, b = rows[2*index:2*index+2]
        if (a["fuse"], b["fuse"]) != (not index, bool(index)):
            raise ValueError("wrong execution order")
        if any(r["task"] != task or len(r["ids"]) != LIMIT for r in (a, b)):
            raise ValueError("wrong task or length")
        if a["ids"] != b["ids"] or a["input_ids"] != b["input_ids"]:
            raise ValueError("fused token mismatch")
        for row in (a, b):
            s = row["speculative"]
            pre = s.get("prefill", {})
            if row["fuse"] != bool(pre):
                raise ValueError("incorrect prefill mode")
            if pre and pre["drafted"] > min(5, (-pre["positions"]) % 8):
                raise ValueError("overflowed a kernel group")
            if s["passes"]+s["accepted"]+pre.get("accepted", 0) != LIMIT-1:
                raise ValueError("unaccounted token")


def run(root):
    rows = []
    for task, first in (("code", True), ("count", False)):
        for fuse in (first, not first):
            cmd = [sys.executable, "-m", "research.fuse", "--root", str(root), "--task", task]
            data = subprocess.check_output(cmd+(["--fuse"] if fuse else []), text=True)
            print("FUSION", data.strip(), flush=True)
            rows.append(json.loads(data))
    validate(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--task", choices=PROMPTS)
    p.add_argument("--fuse", action="store_true")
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
        row = page(a.root, "fixed", PROMPTS[a.task], fuse=a.fuse)
        row.update(fuse=a.fuse, task=a.task, prompt=PROMPTS[a.task])
        print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    else:
        run(a.root)
