"""Fresh-process measurements for the single-layer ranking path."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from hashlib import sha256

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.branch import branch_logits
from pagemoe.qwen import Decoder
from research.pro_trial import prompt
from research.science_rank import NAMES
from research.science_team import TASKS, questions


def score_orders(model, queries):
    """Score the same six strategies in both orderings with one layer of KV."""
    if len(queries) != 2 or any(len(opts) != 6 for q, opts in queries):
        raise ValueError("require two six-option prompts")
    labels = [model.tokenizer.encode(x, add_special_tokens=False).ids for x in "ABCDEF"]
    if not all(len(x) == 1 for x in labels):
        raise ValueError("unsupported labels")
    ids = [model.ids(prompt(q, opts)) for q, opts in queries]
    if max(map(len, ids)) > 4096:
        raise ValueError("unsupported input")
    before = model.window.bytes_read
    begin = perf_counter()
    logits, stats = branch_logits(model, ids, labels=[i[0] for i in labels])
    calls = []
    for tokens, v in zip(ids, logits):
        x = v.astype("d")
        p = np.exp(x - x.max())
        calls.append(dict(tokens=len(tokens), scores=(p / p.sum()).tolist()))
    return dict(
        calls=calls,
        projectionBytes=model.window.bytes_read - before,
        seconds=perf_counter() - begin,
        **stats,
    )


def run(name, cache, folder):
    start = perf_counter()
    model = Decoder(cache / name, spec=MODELS[name], tile=64, window_mib=8)
    tasks = {}
    for key, slug in TASKS.items():
        text = (folder / (slug.split("/")[-1] + ".md")).read_text()
        tasks[key] = dict(
            instruction=sha256(text.strip().encode()).hexdigest(),
            **score_orders(model, questions(key, text)),
        )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        revision=MODELS[name].revision,
        tasks=tasks,
        seconds=perf_counter() - start,
        peakBytes=peak if sys.platform == "darwin" else peak * 1024,
    )


def trial(cache, folder, out):
    records = {}
    for name in NAMES:
        data = subprocess.check_output(
            [sys.executable, "-m", "research.science_branch", name, str(cache), str(folder)],
            timeout=1800,
        )
        records[name] = json.loads(data)
        print(name, records[name]["peakBytes"], records[name]["seconds"], flush=True)
    with out.open("x") as dst:
        json.dump(records, dst, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    if sys.argv[1] in NAMES:
        print(json.dumps(run(sys.argv[1], *map(Path, sys.argv[2:])), allow_nan=False))
    else:
        trial(*map(Path, sys.argv[1:]))
