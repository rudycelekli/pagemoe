"""Check local hardware, then optionally run a fresh, private Ledger comparison."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import psutil
from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import require_pair, verify
from pagemoe.gguf_fit import estimate
from pagemoe.resources import memory_available
from research.ledger_trial import RAM, TASKS


def sample():
    """Best effort. Never treat missing sensors as zero or battery loss as energy."""
    data = dict(at_ns=time.time_ns(),available_bytes=memory_available(),battery=None,
                plugged=None,cpu_celsius=None,swap_used_bytes=psutil.swap_memory().used)
    try:
        supply = psutil.sensors_battery()
        if supply:
            data.update(battery=supply.percent,plugged=supply.power_plugged)
    except (OSError,AttributeError,NotImplementedError):
        pass
    try:
        temps = psutil.sensors_temperatures()
        data["cpu_celsius"] = max((v.current for k in ("coretemp","k10temp","zenpower")
                                   for v in temps.get(k,[]) if 0<v.current<140),default=None)
    except (OSError,AttributeError,TypeError,NotImplementedError):
        pass
    return data


def preflight(directory, pair, size):
    available = memory_available()
    plan = estimate(directory,size,available)
    problems = []
    if platform.machine().lower() not in ("x86_64","amd64"):
        problems.append("Paired builds require x86-64 with AVX2, F16C and FMA")
    if not all(f.is_file() and os.access(f,os.X_OK) for f in (pair/"metered",pair/"upstream")):
        problems.append("Build the paired executables")
    else:
        try:
            require_pair(pair/"metered",ledger=True)
        except (ValueError,OSError,subprocess.CalledProcessError) as exc:
            problems.append(str(exc))
    if available<plan["with_draft_budget_bytes"]:
        problems.append("Insufficient estimated memory for the target and draft")
    if plan["invalid_files"]:
        problems.append("Unexpected cached file sizes")
    if plan["with_draft_download_bytes"]:
        problems.append("Missing verified model files or tokenizer")
        if plan["with_draft_download_bytes"]+(512<<20)>plan["disk_free_bytes"]:
            problems.append("Insufficient estimated disk space")
    return dict(model=size,system=platform.system(),arch=platform.machine(),checks=problems,
                available_gib=round(available/2**30,2),needed_gib=round(plan["with_draft_budget_bytes"]/2**30,2),
                missing_gb=round(plan["with_draft_download_bytes"]/1e9,3),
                disk_free_gib=round(plan["disk_free_bytes"]/2**30,2))


def report(path,tokenizer,*,learn=None):
    from research.cpu_dashboard import DOCS, standalone
    from research.ledger_report import process, read_local
    verify(tokenizer,*MODELS["qwen3"].tokenizer)
    reviews = json.loads((DOCS/"ledger.json").read_text())["reviews"]
    group = read_local(path)
    data = process([group],Tokenizer.from_file(str(tokenizer)),reviews,local=True)
    dest = path.with_suffix(".html")
    with dest.open("x",encoding="utf-8") as out:
        out.write(standalone(data,name="ledger"))
    if learn is not None:
        from pagemoe.routes import remember
        from research.replicate import digest
        h = group["host"]
        if any(digest(learn/k)!=sha for k,sha in h["builds"].items()):
            raise ValueError("build changed since the comparison")
        route = data["studies"][0]["route"]
        remember(path.parent/"profiles",learn/"metered",h["size"],h["threads"],h["task"],[],route)
        print("Local workload preference",h["task"],route["mode"],flush=True)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size",choices=RAM)
    p.add_argument("--directory",type=Path,default=Path(".cache/gguf"))
    p.add_argument("--pair",type=Path,default=Path(".cache-llama-pair"))
    p.add_argument("--threads",type=int,choices=range(1,9),default=2)
    p.add_argument("--run",choices=(*TASKS,"all"),help="omit for the offline preflight only")
    p.add_argument("--out",type=Path,help="new private results directory")
    p.add_argument("--learn",action="store_true",help="write a task preference under the new output directory")
    args = p.parse_args()
    if args.learn and not args.run:
        p.error("--learn requires a new --run comparison")
    state = preflight(args.directory,args.pair,args.size)
    print(json.dumps(state,indent=2),flush=True)
    if not args.run:
        return
    if state["checks"]:
        p.error("address the preflight findings before benchmarking")
    if not args.out or args.out.exists():
        p.error("choose a new --out directory")
    args.out.mkdir(mode=0o700,parents=True)
    for task in TASKS if args.run=="all" else [args.run]:
        path = args.out/(task+".jsonl")
        subprocess.run([sys.executable,"-m","research.ledger_trial",args.size,task,
                        "--threads",str(args.threads),"--out",str(path),"--directory",str(args.directory),
                        "--pair",str(args.pair)], check=True)
        print("Checked private report",report(path,args.directory/"tokenizer.json",learn=args.pair if args.learn else None),flush=True)


if __name__=="__main__":
    main()
