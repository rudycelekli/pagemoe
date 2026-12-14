"""Turn completed GitHub job logs into an auditable two-prompt report."""
import argparse
import json
import math
from pathlib import Path

from pagemoe.bench import timing
from research.duel import PROMPTS, MODES, PAIRED, compare
from research.frontier import analyze
from research.breakeven import curve


def validate(task, rows):
    retry = task.startswith("paired-")
    task = task.removeprefix("paired-")
    modes = PAIRED if retry else (MODES[:5] if task == "count" else MODES)
    order = modes if task == "count" else modes[::-1]
    if [row["mode"] for row in rows] != order:
        raise ValueError("missing, duplicate or out-of-order mode")
    agree = compare(rows, modes)
    for row in rows:
        if row["task"] != task or row["prompt"] != PROMPTS[task] or row["cpus"] != 4:
            raise ValueError("wrong workload or CPU count")
        stamps = row["token_ms"]
        if len(row["ids"]) != len(stamps) or not 0 < stamps[0] <= stamps[-1] <= row["total_ms"]:
            raise ValueError("invalid emission times")
        for k, v in timing(stamps, row["total_ms"]).items():
            if not math.isfinite(row[k]) or not math.isclose(row[k], v, rel_tol=1e-6):
                raise ValueError(f"cannot reproduce {k}")
        if row["storage_read_bytes"] < 0 or row["peak_rss_bytes"] <= 0:
            raise ValueError("invalid resource counters")
        cache = row.get("window", {}).get("residency")
        if cache and not (0 < cache["peak_bytes"] <= cache["limit_bytes"] == 4096 << 20):
            raise ValueError("invalid cache peak")
        if row["mode"] in ("joint", "fixed", "draft"):
            if not row["speculative"] or bool(row["speculative"]["probes"]) != (row["mode"] != "fixed"):
                raise ValueError("incorrect proposal policy")
    proof = analyze(rows)
    proof["break_even"] = curve(proof["mask"])
    return agree, proof


def collect(directory, run, paired_count):
    report = dict(runs={}, commits={}, jobs={}, tasks={}, frontier={}, agreement={}, failures={})
    for source, number in [(directory, run), (directory/"paired-count", paired_count)]:
        meta = json.loads((source/"run.json").read_text())
        for job in meta["jobs"]:
            name = job["name"].split("(")[-1].rstrip(")")
            if source != directory:
                name = "paired-"+name
            job_id = job["databaseId"]
            lines = (source/f"{job_id}.log").read_text().splitlines()
            if name == "count":
                failures = [line for line in lines if "failed to allocate AMX buffer" in line]
                if job["conclusion"] != "failure" or len(failures) != 2:
                    raise ValueError("expected both original AMX load failures")
                report["failures"][name] = dict(modes=["llama", "llama-draft"],
                    reason="AMX allocation failed", requested_bytes=19735321600)
            elif job["conclusion"] != "success":
                raise ValueError(f"unexpected job status for {name}")
            rows = [json.loads(line.split(" DUEL ", 1)[1]) for line in lines if " DUEL {" in line]
            agree, proof = validate(name, rows)
            report["tasks"][name] = rows
            report["runs"][name] = number
            report["commits"][name] = meta["headSha"]
            report["jobs"][name] = job_id
            report["frontier"][name] = proof
            report["agreement"][name] = agree
    if set(report["tasks"]) != {"count", "code", "paired-count"}:
        raise ValueError("missing workload")
    original = report["tasks"]["count"][0]
    retry = report["tasks"]["paired-count"][0]
    if any(original[k] != retry[k] for k in ("ids", "input_ids")):
        raise ValueError("retry IDs changed")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("run", type=int)
    p.add_argument("paired_count", type=int)
    a = p.parse_args()
    print(json.dumps(collect(a.directory, a.run, a.paired_count), indent=2, allow_nan=False))
