"""Paired end-to-end CPU timing on new writing prompts with lookup disabled."""
import argparse
import json
import math
import platform
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.bench import process_usage, timing, trial
from pagemoe.qwen import Decoder

PROMPTS = [
    "Invent a five-word title for a mystery set in a greenhouse. Give only the title.",
    "Write one vivid sentence about an old piano in a forest.",
]
LIMIT = 24
ORDER = (0, 8, 8, 0)


def worker(key, folder, index):
    readers = ORDER[index]
    start = time.perf_counter()
    m = Decoder(folder / key, MODELS[key], window_mib=8, readers=readers)
    try:
        load_ms = 1000 * (time.perf_counter()-start)
        runs = []
        for i in ([0, 1] if index < 2 else [1, 0]):
            before = m.window.stats()
            result = trial(m, PROMPTS[i], LIMIT)
            after = m.window.stats()
            ids = result["ids"]
            runs.append(dict(prompt=i, input_ids=m.ids(PROMPTS[i]),
                             output=m.tokenizer.decode(ids), stop="limit" if len(ids)==LIMIT else "eos",
                             payload_bytes=after["payload_bytes"] - before["payload_bytes"],
                             reads=after["read_calls"] - before["read_calls"], **result))
        return dict(readers=readers, load_ms=load_ms, runs=runs,
                    window=m.window.stats(), **process_usage())
    finally:
        m.close()


def validate(processes):
    if tuple(s["readers"] for s in processes) != ORDER:
        raise ValueError("incomplete or unordered processes")
    references = {}
    for j, s in enumerate(processes):
        w = s["window"]
        if w["capacity_bytes"] != 8 << 20 or not 0 < w["peak_payload_bytes"] <= w["capacity_bytes"]:
            raise ValueError("invalid buffer budget")
        if [r["prompt"] for r in s["runs"]] != ([0,1] if j < 2 else [1,0]):
            raise ValueError("wrong prompt order")
        for k, target in (("reads", "read_calls"), ("payload_bytes", "payload_bytes")):
            if sum(r[k] for r in s["runs"]) != w[target]:
                raise ValueError("unaccounted weight traffic")
        for r in s["runs"]:
            stamps = r["token_ms"]
            if (not stamps or len(stamps) != len(r["ids"]) or stamps[0] <= 0
                    or not all(map(math.isfinite, [*stamps, r["total_ms"]]))
                    or stamps[-1] > r["total_ms"] or r["reads"] <= 0 or r["payload_bytes"] <= 0):
                raise ValueError("invalid timing or traffic")
            for key, expected in timing(stamps, r["total_ms"]).items():
                if r[key] != expected and (expected is None or r[key] is None or
                                           not math.isclose(r[key], expected, rel_tol=1e-8)):
                    raise ValueError("inconsistent token timing")
            record = (r["input_ids"], r["ids"], r["stop"], r["payload_bytes"], r["output"])
            if not r["ids"] or references.setdefault(r["prompt"], record) != record:
                raise ValueError("different inputs, decisions or byte counts")
            if r["stop"] != ("eos" if len(r["ids"]) < LIMIT else "limit") or len(r["ids"]) > LIMIT:
                raise ValueError("incorrect termination")
    return 2*sum(len(record[1]) for record in references.values())


def summarize(processes, readers):
    ps = [s for s in processes if s["readers"] == readers]
    runs = [r for s in ps for r in s["runs"]]
    elapsed = sum(r["token_ms"][-1]-r["first_ms"] for r in runs)
    return dict(peak_rss_bytes=statistics.median(s["peak_rss_bytes"] for s in ps),
                read_calls=sum(r["reads"] for r in runs),
                payload_bytes=sum(r["payload_bytes"] for r in runs),
                first_ms=statistics.median(r["first_ms"] for r in runs),
                total_ms=sum(r["total_ms"] for r in runs),
                decode_tps=1000*sum(len(r["ids"])-1 for r in runs) /
                elapsed if elapsed else None)


def recommend(processes):
    """Conservative interactive policy. A recommendation never changes the default."""
    validate(processes)
    a, b = (summarize(processes, n) for n in (0, 8))
    pairs = [(processes[i]["runs"], processes[j]["runs"]) for i, j in ((0, 1), (3, 2))]
    wins = sum(y["total_ms"] < x["total_ms"] for left, right in pairs for x, y in zip(left, right))
    reasons = []
    if wins < 3:
        reasons.append("Fewer than three of four replies finished faster.")
    if any(sum(y["total_ms"] for y in right) >= sum(x["total_ms"] for x in left)
           for left, right in pairs):
        reasons.append("The gain did not repeat in both rounds.")
    if b["total_ms"] > a["total_ms"] * 0.90:
        reasons.append("Total time fell by less than 10% or increased.")
    if b["first_ms"] > a["first_ms"] * 1.10:
        reasons.append("Median first token was more than 10% slower.")
    return dict(readers=0 if reasons else 8, faster_pairs=wins, total_speedup=a["total_ms"]/b["total_ms"],
                first_token_ratio=b["first_ms"]/a["first_ms"], reasons=reasons)


def tune(key, cache):
    from . import _cpu

    if _cpu.MAX_READERS < 8:
        raise ValueError("tuning needs macOS or a Linux PAGEMOE_OPENMP=1 build")
    if not all((cache / key / f).is_file() for f in ("model.safetensors", "tokenizer.json")):
        raise ValueError(f"missing local checkpoint for {key}, first run pagemoe chat with --cache")
    try:
        d = compare(key, cache)
    except subprocess.CalledProcessError as exc:
        raise ValueError("reader trial failed, no recommendation") from exc
    verdict = recommend(d.pop("processes"))
    cmd = ["pagemoe", "chat", key, "--cache", str(cache), "--window-mib", "8", "--stats"]
    if verdict["readers"]:
        cmd += ["--readers", "8"]
    return dict(**d, recommendation=verdict, command=shlex.join(cmd))


def compare(key, cache):
    rows = []
    for i in range(len(ORDER)):
        result = subprocess.check_output([sys.executable, "-m", "pagemoe.readers", key,
                                          "--cache", str(cache.resolve()), "--worker", str(i)])
        row = json.loads(result)
        rows.append(row)
        print(key, f"trial {i+1}/4", row["readers"], "readers, peak MiB", round(row["peak_rss_bytes"]/2**20,1), "reply ms",
              [round(r["total_ms"]) for r in row["runs"]], file=sys.stderr, flush=True)
    return dict(name=MODELS[key].name, revision=MODELS[key].revision, paired_ids=validate(rows),
                standard=summarize(rows, 0), parallel=summarize(rows, 8), processes=rows)


if __name__ == "__main__":
    import tokenizers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--worker", type=int, choices=range(len(ORDER)), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker is not None:
        print(json.dumps(worker(args.models[0], args.cache, args.worker), allow_nan=False))
    else:
        reports = {key: compare(key, args.cache) for key in dict.fromkeys(args.models)}
        print(json.dumps(dict(system=platform.system(), architecture=platform.machine(),
                              python=platform.python_version(), numpy=np.__version__,
                              tokenizers=tokenizers.__version__, prompts=PROMPTS, limit=LIMIT,
                              lookup=False, reports=reports), indent=2, allow_nan=False))
