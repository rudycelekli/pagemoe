"""Reconstruct complete paired trials. Recheck with the pinned local tokenizer."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import GGUF,MODELS_GGUF,verify
from research.metered_report import offsets
from research.pulse import TASKS,RAM,order
from research.pulse_audit import audit, code_check, screen_audit
from research.screen import order as follow_up


def extract(log,run=None):
    lines = [re.sub(r"^\S+Z ","",line) for line in log.read_text().splitlines()]
    def fields(prefix):
        return [line[len(prefix):].strip() for line in lines if line.startswith(prefix)]
    def one(prefix):
        values = fields(prefix)
        if len(values)!=1:
            raise ValueError(f"{log.name} missing or duplicate {prefix}")
        return values[0]
    host = json.loads(one("HOST "))
    host["processor"] = one("Model name:")
    host["peak_bytes"] = int(one("PEAK "))
    host["job"] = int(log.stem)
    host["run"] = run
    for name in ("upstream","metered"):
        hashes = [line[:64] for line in lines if re.fullmatch("[a-f0-9]{64}  "+name,line)]
        if len(hashes)!=1:
            raise ValueError("invalid build digest")
        host[name] = hashes[0]
    return dict(host=host,rows=[json.loads(line) for line in fields("REPLY ")])


def check(row,tok,reviews,*,threads=4):
    mode,task = row["mode"],row["task"]
    ids = row["ids"]
    spec = MODELS["qwen3"]
    if row["input_ids"]!=tok.encode(spec.chat(TASKS[task]),add_special_tokens=False).ids:
        raise ValueError("wrong input")
    if not ids or len(ids)>512 or tok.decode(ids)!=row["output"] or any(i in spec.eos for i in ids[:-1]):
        raise ValueError("wrong output")
    if row["stop"] not in ("eos","limit") or (row["stop"]=="limit" and len(ids)!=512):
        raise ValueError("bad stop")
    server = row["server"]
    if (row["threads"]!=threads or server["prompt_n"]!=len(row["input_ids"]) or server.get("cache_n",0)
            or server["predicted_n"]!=len(ids)+int(ids[-1] not in spec.eos and row["stop"]=="eos")):
        raise ValueError("thread, cache or length mismatch")
    stamps,total = row["token_ms"],row["total_ms"]
    if (len(ids)!=len(stamps) or len(ids)<2 or stamps[-1]>total or
            not all(math.isfinite(v) and v>0 for v in [*stamps,total,row["load_s"]])):
        raise ValueError("invalid clock")
    for key,value in timing(stamps,total).items():
        if not math.isclose(row[key],value,rel_tol=1e-8):
            raise ValueError("stale timing")
    if row["binary"]!=("metered" if mode in ("pulse","adaptive","screen") else "upstream"):
        raise ValueError("binary mismatch")
    if mode=="pulse":
        row["audit"] = audit(row)
    elif mode=="screen":
        row["audit"] = screen_audit(row)
    elif row.get("pulse") or row.get("screen"):
        raise ValueError("unexpected trace")
    if mode=="plain" and server.get("draft_n",0):
        raise ValueError("unexpected drafting")
    if mode in ("stock1","stock2","stock5") and not server.get("draft_n",0):
        raise ValueError("no stock draft")
    length = len(ids)-int(ids[-1] in spec.eos)
    digest = hashlib.sha256(row["output"].encode()).hexdigest()
    approved = reviews.get(digest,{}).get("pass") is True
    if task=="code":
        code = row["code"] = code_check(row["output"])
        correct = (approved and code["syntax"] and code["examples"]==code["correct"]==2
                   and code["separate"])
    else:
        row["words"] = len(row["output"].split())
        correct = approved and 110<=row["words"]<=150 and "help@example.com" in row["output"]
    row.update(digest=digest,correct=correct,eligible=row["stop"]=="eos" and 128<=length<=512,
               content_tokens=length,text_ends=offsets(tok,ids,row["output"]),
               max_gap_ms=max(b-a for a,b in zip(stamps,stamps[1:])))


def comparison(rows,method="pulse"):
    reps = []
    for i in (0,1):
        cases = {r["mode"]:r for r in rows if r["repeat"]==i}
        candidate,plain = cases[method],cases["plain"]
        spec = min([cases["stock2"],cases["stock1" if method=="screen" else "stock5"]],key=lambda r:r["total_ms"])
        best = min(plain,spec,key=lambda r:r["total_ms"])
        group = [candidate,plain,spec]
        reps.append(dict(best=best["mode"],spec=spec["mode"],digest=candidate["digest"],
                         exact=all(r["ids"]==candidate["ids"] for r in group),
                         quality=all(r["eligible"] and r["correct"] for r in group),
                         faster=candidate["total_ms"]<best["total_ms"],
                         vs_spec=spec["total_ms"]/candidate["total_ms"],
                         vs_plain=plain["total_ms"]/candidate["total_ms"]))
    stable = reps[0]["digest"]==reps[1]["digest"]
    return dict(reps=reps,stable=stable,win=stable and all(
        r["exact"] and r["quality"] and r["faster"] for r in reps))


def report(studies,tok,reviews,partial=False):
    studies = deepcopy(studies)
    seen = set()
    jobs = set()
    runs = {}
    for s in studies:
        host,rows = s["host"],s["rows"]
        size,task = host["size"],host["task"]
        quota,period = host["cpu"]
        if (host["memory"]!=RAM[size]<<30 or host["swap"]!=0 or period<=0 or quota!=period*4
                or host["upstream"]==host["metered"] or host["model_sha256"]!=MODELS_GGUF[size][-1]
                or not all(re.fullmatch("[a-f0-9]{64}",host[k]) for k in ("upstream","metered"))):
            raise ValueError("invalid execution environment")
        method = "screen" if any(r["mode"]=="screen" for r in rows) else "pulse"
        sequence = follow_up if method=="screen" else order
        s["candidate"] = method
        group = "repeat" if s.get("replication") else method
        if host["job"] in jobs or runs.setdefault(group,host["run"])!=host["run"]:
            raise ValueError("duplicate job or inconsistent run")
        jobs.add(host["job"])
        if group=="repeat" and (size,task,method)!=("14B","writing","screen"):
            raise ValueError("unexpected replication")
        if (size,task,group) in seen:
            raise ValueError("duplicate study")
        seen.add((size,task,group))
        if [(r["size"],r["task"],r["repeat"],r["mode"]) for r in rows]!=[
                (size,task,i,m) for i in (0,1) for m in sequence(task,i)]:
            raise ValueError("incomplete or reordered trials")
        for r in rows:
            check(r,tok,reviews)
        s["result"] = comparison(rows,method)
    if not partial:
        expected = {(size,t,"pulse") for size in RAM for t in TASKS}|{("14B",t,"screen") for t in TASKS}
        if len(set(runs.values()))!=len(runs) or seen!=expected|{("14B","writing","repeat")}:
            raise ValueError("missing study")
        if set(reviews)!={r["digest"] for s in studies for r in s["rows"]}:
            raise ValueError("missing or unrelated manual review")
    return dict(studies=sorted(studies,key=lambda s:(s.get("replication",False),s["candidate"],s["host"]["size"],s["host"]["task"])),
                prompts=TASKS,reviews=reviews,draft_sha256=GGUF[1][-1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("file",type=Path)
    p.add_argument("--run",type=int)
    p.add_argument("--repeat-run",type=int)
    p.add_argument("--repeat-log",type=Path)
    p.add_argument("--screen-run",type=int)
    p.add_argument("--screen-logs",nargs="+",type=Path)
    p.add_argument("--logs",nargs="+",type=Path)
    p.add_argument("--reviews",type=Path)
    args=p.parse_args()
    verify(args.tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(args.tokenizer))
    if args.logs:
        if not args.run or not args.reviews or not args.screen_run or not args.screen_logs:
            p.error("supply --run, --screen-run, --screen-logs and --reviews when importing logs")
        if not args.repeat_run or not args.repeat_log:
            p.error("include the separate --repeat-log and --repeat-run")
        sources=[extract(log,args.run) for log in args.logs]
        sources.extend(extract(log,args.screen_run) for log in args.screen_logs)
        sources.append(dict(extract(args.repeat_log,args.repeat_run),replication=True))
        data=report(sources,tok,json.loads(args.reviews.read_text()))
        args.file.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    else:
        raw=json.loads(args.file.read_text())
        data=report(raw["studies"],tok,raw["reviews"])
        if data!=json.loads(args.file.read_text()):
            raise ValueError("stale results")
    for s in data["studies"]:
        print(s["candidate"],s["host"]["run"],s["host"]["size"],s["host"]["task"],len(s["rows"]),s["result"]["win"])


if __name__=="__main__":
    main()
