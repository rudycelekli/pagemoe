"""Compare reader scheduling with and without exact prompt reuse. Local files only."""
import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.adaptive import PromptReuse
from pagemoe.bench import process_usage, timing, trial
from pagemoe.qwen import Decoder

NOTE = ("Depot log. A brass compass arrived on Tuesday in a red crate. "
        "A silver bell arrived on Friday in a blue crate. Answer in one word. ")
PROMPTS = ["Write a sentence about a train crossing a bridge.",
           NOTE + "What color was the compass crate?",
           NOTE + "When did the bell arrive?"]
EXPECTED = [None, "red", "friday"]
LIMIT = 12
REUSE_MIB = 32
ORDER = ("standard", "parallel+reuse", "adaptive", "standard+reuse", "parallel", "adaptive+reuse")


def worker(root, key, mode):
    start = time.perf_counter()
    model = Decoder(root / key, MODELS[key], window_mib=8, readers=8 if mode.startswith("parallel") else 0,
                    adaptive=mode.startswith("adaptive"))
    try:
        if model.adaptive and model.adaptive.parallel != 8:
            raise ValueError("this fixed eight-reader experiment requires at least eight available CPUs")
        reuse = PromptReuse(model, REUSE_MIB) if mode.endswith("+reuse") else None
        load_ms = (time.perf_counter()-start)*1000
        runs = []
        for prompt in PROMPTS:
            before = model.window.stats()
            row = trial(reuse or model, prompt, LIMIT)
            after = model.window.stats()
            runs.append(dict(input_ids=model.ids(prompt), output=model.tokenizer.decode(row["ids"]),
                             stop="limit" if len(row["ids"]) == LIMIT else "eos",
                             reused=reuse.reused if reuse else 0,
                             payload_bytes=after["payload_bytes"]-before["payload_bytes"],
                             reads=after["read_calls"]-before["read_calls"], **row))
        return dict(mode=mode, runs=runs, load_ms=load_ms, window=model.window.stats(),
                    reuse_capacity_bytes=0 if not reuse or reuse.kv is None else reuse.kv.nbytes,
                    policy=model.adaptive.stats() if model.adaptive else None, **process_usage())
    finally:
        model.close()


def validate(rows, spec):
    if tuple(r["mode"] for r in rows) != ORDER + ORDER[::-1]:
        raise ValueError("wrong order or incomplete study")
    baseline = rows[0]["runs"]
    for p in rows:
        w = p["window"]
        mode = p["mode"]
        reuse = mode.endswith("+reuse")
        if len(p["runs"]) != len(PROMPTS) or not 0 < w["peak_payload_bytes"] <= w["capacity_bytes"] == 8 << 20:
            raise ValueError("invalid prompts or weight budget")
        if not 0 <= p["reuse_capacity_bytes"] <= REUSE_MIB << 20 or bool(p["reuse_capacity_bytes"]) != reuse:
            raise ValueError("invalid reuse budget")
        for key, target in (("reads", "read_calls"), ("payload_bytes", "payload_bytes")):
            if sum(r[key] for r in p["runs"]) != w[target]:
                raise ValueError("inconsistent traffic")
        previous = []
        layers = 0
        for idx, (r, ref) in enumerate(zip(p["runs"], baseline)):
            if any(r[k] != ref[k] for k in ("input_ids", "ids", "output", "stop")):
                raise ValueError("different inputs or outputs")
            inputs, ids = r["input_ids"], r["ids"]
            if not inputs or not 0 < len(ids) <= LIMIT or r["stop"] != ("limit" if len(ids)==LIMIT else "eos"):
                raise ValueError("incorrect termination")
            common = 0
            if reuse and (len(inputs)+LIMIT)*spec.kv_bytes <= p["reuse_capacity_bytes"]:
                for a, b in zip(previous, inputs[:-1]):
                    if a != b:
                        break
                    common += 1
                previous = inputs
            else:
                previous = []
            if common != r["reused"]:
                raise ValueError("bad prefix accounting")
            passes = (len(inputs)-common+7)//8 + len(ids) - int(len(ids) == LIMIT)
            layers += passes * spec.layers
            stamps = r["token_ms"]
            if (len(stamps) != len(ids) or stamps[0] <= 0 or stamps[-1] > r["total_ms"]
                    or not all(map(math.isfinite, [*stamps, r["total_ms"]]))):
                raise ValueError("invalid timestamps")
            for k, value in timing(stamps, r["total_ms"]).items():
                if value != r[k] and (value is None or r[k] is None or not math.isclose(value, r[k])):
                    raise ValueError("inconsistent timing")
            if not 0 < r["payload_bytes"] <= ref["payload_bytes"] or r["reads"] <= 0:
                raise ValueError("unexpected weight traffic")
            if r["payload_bytes"] != rows[1 if reuse else 0]["runs"][idx]["payload_bytes"]:
                raise ValueError("scheduling changed requested bytes")
        policy = p["policy"]
        if bool(policy) != mode.startswith("adaptive"):
            raise ValueError("missing or unexpected controller")
        if policy:
            observed = sum(x["standard_layers"]+x["parallel_layers"] for x in policy["widths"].values())
            if observed != layers or policy["max_readers"] != 8:
                raise ValueError("unaccounted layer visits")
    return sum(len(r["ids"]) for r in baseline)


def run(root, key):
    rows = []
    for mode in ORDER + ORDER[::-1]:
        raw = subprocess.check_output([sys.executable, "-m", "research.adaptive", key,
                                       "--cache", str(root.resolve()), "--worker", mode])
        row = json.loads(raw)
        rows.append(row)
        print(key, mode, [round(r["total_ms"]) for r in row["runs"]],
              [r["reused"] for r in row["runs"]], file=sys.stderr, flush=True)
    return dict(revision=MODELS[key].revision, ids_per_process=validate(rows, MODELS[key]), processes=rows)


if __name__ == "__main__":
    import tokenizers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--worker", choices=ORDER, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        result = worker(a.cache, a.models[0], a.worker)
    else:
        result = dict(system=platform.system(), architecture=platform.machine(),
                      python=platform.python_version(), numpy=np.__version__,
                      tokenizers=tokenizers.__version__, prompts=PROMPTS, expected=EXPECTED, limit=LIMIT,
                      reuse_mib=REUSE_MIB, reports={k: run(a.cache, k) for k in dict.fromkeys(a.models)})
    print(json.dumps(result, indent=2, allow_nan=False))
