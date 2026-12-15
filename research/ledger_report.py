"""Validate CPU runs, recompute scores and build private offline laptop reports."""
import argparse
from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.arrival import sustained, transfer
from pagemoe.gguf import GGUF, LEDGER, MODELS_GGUF, verify
from research.cpu_dashboard import DOCS, standalone
from research.ledger_audit import audit, consistency
from research.ledger_quality import inspect
from research.ledger_trial import CLEAN, MODES, RAM, TASKS, order
from research.pair_report import counts, trial_log, validate_response


def check(row, tok, host, reviews):
    mode = row["mode"]
    validate_response(row,tok,host,TASKS,patched=mode not in CLEAN,dispatched=mode in ("pair",*LEDGER))
    wall = row["wall_ms"]
    ready = row["files_ms"] + 1000*row["load_s"]
    if (not all(math.isfinite(v) and v>0 for v in [wall,row["files_ms"],row["first_text_s"]])
            or ready+row["total_ms"]>wall+.001 or row["first_text_s"]*1000>row["total_ms"]):
        raise ValueError("invalid end-to-end clock")
    row["first_visible_ms"] = ready+row["first_text_s"]*1000
    if mode in LEDGER:
        row["audit"] = audit(row)
    elif row.get("rounds") or "decisions" in row or "audit" in row:
        raise ValueError("unexpected policy evidence")
    row["quality"] = inspect(row["task"],row["output"])
    row["correct"] = row["quality"]["ok"] and reviews.get(row["digest"],{}).get("pass") is True


def equal(a,b):
    return a["ids"]==b["ids"] and a["stop"]==b["stop"]


def compare(rows, mode):
    ref = next(r for r in rows if r["mode"]==mode and r["repeat"]==0)
    trials = []
    for i in range(2):
        by = {r["mode"]:r for r in rows if r["repeat"]==i}
        def cost(m):
            return by[m]["wall_ms"]
        spec = min(CLEAN[1:],key=cost)
        best = min(("plain",spec),key=cost)
        r = by[mode]
        required = [r,by["plain"],by["stock1"],by[spec]]
        same = all(equal(x,ref) for x in required)
        quality = all(x["eligible"] and x["correct"] for x in required)
        gains = {m:1-cost(mode)/cost(m) for m in MODES}
        trials.append(dict(best=best,spec=spec,same=same,quality=quality,saving=gains[best],
                           gain=gains,request_saving=1-r["total_ms"]/min(by[m]["total_ms"] for m in CLEAN),
                           kernel_matched=equal(r,by["off"]) and counts(r)==counts(by["off"]),
                           feedback_matched=all(x["correct"] and x["eligible"] and equal(x,ref)
                                                for x in [r,by["always"],by["censored"]])))
    win = all(t["saving"]>0 and t["same"] and t["quality"] for t in trials)
    return dict(orders=trials,win=win,practical=win and min(t["saving"] for t in trials)>=.05,
                feedback=mode=="ledger" and all(t["feedback_matched"] and
                         min(t["gain"]["always"],t["gain"]["censored"])>=.05 for t in trials))


def local_route(rows, results):
    """Post-study deployment guard. Preserve the prospectively defined scores."""
    best = dict(mode="plain",margin=0.)
    for mode in ("always","ledger"):
        result = results[mode]
        if not result["practical"]:
            continue
        # Even the fastest clean speculative setting must match through each stop.
        for i,t in enumerate(result["orders"]):
            by = {r["mode"]:r for r in rows if r["repeat"]==i}
            checks = [sustained(by[mode],by[b]) for b in {"plain","stock1",t["spec"]}]
            if not all(c and c["qualified"] and c["slack_ms"]>=0 for c in checks):
                break
        else:
            margin = min(t["saving"] for t in result["orders"])
            if margin>best["margin"]:
                best = dict(mode=mode,margin=margin)
    return best


def process(groups,tok,reviews,*,local=False,replica=None):
    groups = deepcopy(groups)
    if replica is not None:
        if (local or (replica["host"]["size"],replica["host"]["task"])!=("14B","batches")
                or any(g["host"]["run"]==replica["host"]["run"] for g in groups)):
            raise ValueError("invalid replication")
        replica = deepcopy(replica)
        groups.append(replica)
    seen, jobs, keys = set(), set(), set()
    for g in groups:
        h,rows = g["host"],g["rows"]
        size,task = h["size"],h["task"]
        if (size not in RAM or task not in TASKS or ((size,task) in keys and g is not replica)
                or h["arch"].lower() not in ("x86_64","amd64") or not h["processor"]
                or h["model_sha256"]!=MODELS_GGUF[size][-1] or not 1<=h["threads"]<=8
                or set(h["builds"])!={"upstream","metered"} or len(set(h["builds"].values()))!=2
                or not all(re.fullmatch("[0-9a-f]{64}",v) for v in h["builds"].values())):
            raise ValueError("unexpected study or build")
        if g is not replica:
            keys.add((size,task))
        if not local:
            q,period = h["cpu"]
            if (h["system"]!="Linux" or h["threads"]!=2 or period<=0 or q!=2*period
                    or h["swap"] or h["memory"]!=RAM[size]<<30 or not 0<h["peak_bytes"]<=h["memory"]
                    or h["job"] in jobs or h["run"]<=0 or h["job"]<=0
                    or any(h[k]!=v for k,v in h["builds"].items()) or h["parity_bits"]!=[2,3,4,6]*2):
                raise ValueError("host or resource mismatch")
            jobs.add(h["job"])
        if [(r["repeat"],r["mode"]) for r in rows]!=[(rep,m) for rep in (0,1) for m in order(size,task,rep)]:
            raise ValueError("missing or reordered run")
        for row in rows:
            check(row,tok,h,reviews)
            seen.add(row["digest"])
        g["consistency"] = consistency(rows)
        g["arrival"] = {m:transfer(rows,m) for m in ("always","ledger")}
        g["results"] = {m:compare(rows,m) for m in MODES if m not in CLEAN}
        g["route"] = local_route(rows,g["results"])
        g["against_plain"] = {m:transfer(rows,m,"plain") for m in ("always","ledger")}
    if replica:
        groups.pop()
    if ((local and len(groups)!=1) or (not local and
            (keys!=set(itertools.product(RAM,TASKS)) or seen!=set(reviews)))):
        raise ValueError("incomplete matrix or review coverage")
    used = {d:reviews[d] for d in sorted(seen & reviews.keys())}
    if any(type(r["pass"]) is not bool or not r["note"].strip() for r in used.values()):
        raise ValueError("invalid review")
    groups.sort(key=lambda g:(g["host"]["size"],list(TASKS).index(g["host"]["task"])))
    return dict(studies=groups,replica=replica,prompts=TASKS,reviews=used,local=local,draft_sha256=GGUF[1][-1])


def read_local(path, *, modes=MODES):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    n = 2*len(modes)
    if [r[0] for r in records]!=["HOST"]+["REPLY"]*n+["COMPLETE"] or records[-1][1]!=n:
        raise ValueError("incomplete local trial")
    return dict(host=records[0][1],rows=[r[1] for r in records[1:-1]])


def remote(source):
    groups = []
    with tempfile.TemporaryDirectory() as folder:
        for g in source["studies"] + ([source["replica"]] if source["replica"] else []):
            h = g["host"]
            job = int(h["job"])
            url = f"repos/rudycelekli/pagemoe/actions/jobs/{job}"
            meta = json.loads(subprocess.check_output(["gh","api",url]))
            if meta["run_id"]!=h["run"] or meta["conclusion"]!="success":
                raise ValueError("unexpected job provenance")
            path = Path(folder)/f"{job}.log"
            path.write_bytes(subprocess.check_output(["gh","api",url+"/logs"]))
            groups.append(trial_log(path,h["run"]))
    replica = groups.pop() if source["replica"] else None
    return groups,replica


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,default=Path(".cache/gguf/tokenizer.json"))
    p.add_argument("--data",type=Path,default=DOCS/"ledger.json")
    p.add_argument("--report",type=Path,help="new offline HTML file")
    p.add_argument("--summary",action="store_true",help="emit descriptive statistics as JSON")
    p.add_argument("--run",type=int)
    p.add_argument("--repeat-run",type=int)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--logs",type=Path,help="directory with JOB.log files and reviews.json")
    group.add_argument("--verify-jobs",action="store_true")
    group.add_argument("--local",type=Path,help="private trial JSONL")
    args = p.parse_args()
    verify(args.tokenizer,*MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.logs:
        groups = [trial_log(f,args.run) for f in args.logs.glob("[0-9]*.log")]
        replica = None
        if args.repeat_run:
            path, = (args.logs/"rep").glob("[0-9]*.log")
            replica = trial_log(path,args.repeat_run)
        data = process(groups,tok,json.loads((args.logs/"reviews.json").read_text()),replica=replica)
        args.data.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
    elif args.local:
        reviews = json.loads(args.data.read_text())["reviews"] if args.data.exists() else {}
        data = process([read_local(args.local)],tok,reviews,local=True)
    else:
        source = json.loads(args.data.read_text())
        groups,replica = remote(source) if args.verify_jobs else (source["studies"],source["replica"])
        data = process(groups,tok,source["reviews"],replica=replica)
        if data!=source:
            raise ValueError("published scores or inputs differ")
    if args.report:
        with args.report.open("x",encoding="utf-8") as f:
            f.write(standalone(data,name="ledger"))
    if args.summary:
        from research.ledger_summary import summary
        print(json.dumps(summary(data),indent=2,allow_nan=False))
        return
    for g in data["studies"]:
        h = g["host"]
        t = g["results"]["ledger"]
        print(h["size"],h["task"],"strict win" if t["win"] else "no strict win",
              *(f'{v["saving"]:+.1%}' for v in t["orders"]))


if __name__=="__main__":
    main()
