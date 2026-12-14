"""Audit metered runs from raw CI output or recompute a published comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import METERED, verify
from pagemoe.lookup import repair
from pagemoe.meter import audit
from research import bursts, metered, paced
from research.metered_native import NATIVE
from research.example_checks import check_text

PROMPTS = {**metered.PROMPTS, **paced.TASKS, **bursts.TASKS}
EXACT = {**metered.EXPECTED, "fair": bursts.EXPECTED, "river": paced.SOURCE.replace("Sunday","Saturday")}
EOS = MODELS["qwen3"].eos
LIMITS = {"three": (1, 3), "one": (1, 4), "bursts": (1, 4), "two": (2, 6), "mac": (None, 24)}
CANDIDATE = {"three": "paced", "one": "paced", "bursts": "paced", "two": "metered", "mac": "metered"}


def design(name):
    if name == "mac":
        return [(task,i,m) for task, modes in NATIVE.items() for i in (0,1)
                for m in (modes if not i else modes[::-1])]
    tasks, order = {"three": (["train"], bursts.order), "one": (paced.TASKS, paced.order), "bursts": (bursts.TASKS, bursts.order),
                    "two": (metered.PROMPTS, metered.order)}[name]
    return [(task,i,m) for task in tasks for i in (0,1) for m in order(task,i)]


def extract(path, name):
    lines = [re.sub(r"^\S+Z ", "", l) for l in path.read_text().splitlines()]
    hosts = [json.loads(l[5:]) for l in lines if l.startswith("HOST {")]
    if len(hosts) != 1:
        raise ValueError("need exactly one host")
    host = hosts[0]
    rows = [json.loads(l[6:]) for l in lines if l.startswith("REPLY {")]
    if name != "mac":
        for line in lines:
            limit = re.fullmatch(r"LIMITS \['(\d+)', '(\d+)'\] (\d+) (\d+)", line)
            if limit:
                a,b,c,d = map(int,limit.groups())
                host.update(cpu_quota=a, cpu_period=b, memory_max=c, swap_max=d)
            digest = re.fullmatch(r"([a-f0-9]{64})  (upstream|metered)",line)
            if digest:
                host[digest[2]+"_sha256"] = digest[1]
            if line.startswith("Model name:"):
                host["processor"] = line.split(":",1)[1].strip()
            if line.startswith("Cgroup memory peak "):
                host["peak_bytes"] = int(line.split()[-1])
    return dict(host=host, rows=rows)


def reconstruct(r, target):
    """Replay committed prefixes without the production meter or its update functions."""
    n, positions, pace, trace, spans = 1, 0, 1, [], []
    while n < len(target):
        # Each saved call earns one unit. Each additional position spends two.
        saved = n-1-len(trace)
        balance = 8+saved-2*(positions-(n-1))
        if balance < 0:
            raise ValueError("negative balance")
        cap = min(16, balance//2, 511-n)
        proposal = repair(r["input_ids"],target[:n],cap,min_score=8)
        if r["mode"] in ("paced","paced4"):
            proposal = proposal[:pace]
            proposal = proposal[:next((j for j,t in enumerate(proposal) if t in EOS),len(proposal))]
        positions += len(proposal)+1
        accepted = 0
        for guess, truth in zip(proposal,target[n:]):
            if guess != truth or truth in EOS or truth == -1:
                break
            accepted += 1
        trace.append([n,len(trace)+1,positions,balance])
        if proposal:
            spans.append(dict(at=n,drafted=len(proposal),accepted=accepted))
            pace = min(4 if r["mode"]=="paced4" else 16,2*pace) if accepted==len(proposal) else 1
        n += accepted+1
    work = audit(trace,len(target))
    if r["binary"] == "native":
        stats = r["lookup"]
        if (stats["spans"] != spans or stats["passes"] != work["calls"]
                or stats["positions"] != positions or stats["accepted"] != work["calls_saved"]):
            raise ValueError("native counters disagree with reconstructed calls")
    else:
        if trace != r["meter"]:
            raise ValueError("server trace and replay differ")
        if (positions-len(trace) != r["server"].get("draft_n",0)
                or work["calls_saved"] != r["server"].get("draft_n_accepted",0)):
            raise ValueError("draft count mismatch")
    return work


def offsets(tokenizer, ids, text):
    """Map ID arrivals to stable text prefixes for browser replay (UTF-16 indices).

    A token may end partway through a UTF-8 character. Only show text that agrees
    with the final decoded answer. Stop at a partial character until it resolves.
    """
    end = 0
    result = []
    for i in range(1,len(ids)+1):
        prefix = tokenizer.decode(ids[:i])
        if not prefix.startswith(text[:end]):
            raise ValueError("non-monotone text prefix")
        while end < min(len(prefix),len(text)) and prefix[end]==text[end]:
            end += 1
        result.append(len(text[:end].encode("utf-16-le"))//2)
    if end!=len(text):
        raise ValueError("missing final text")
    return result


def check_row(name, row, tokenizer, reviews, *, threads=None):
    task, mode, ids = row["task"], row["mode"], row["ids"]
    binary = "native" if name=="mac" else "upstream" if mode in metered.UPSTREAM | bursts.UPSTREAM else "patched"
    if row["binary"] != binary or row["size"] != "4B":
        raise ValueError("incorrect engine")
    expected = tokenizer.encode(MODELS["qwen3"].chat(PROMPTS[task]),add_special_tokens=False).ids
    if row["input_ids"] != expected or not ids or len(ids)>512 or tokenizer.decode(ids)!=row["output"]:
        raise ValueError("mismatched token stream")
    if row["stop"] not in ("eos","limit") or any(t in EOS for t in ids[:-1]):
        raise ValueError("invalid termination")
    if binary!="native":
        s = row["server"]
        if (row["threads"] != (threads or LIMITS[name][0]) or s["prompt_n"] != len(expected) or s.get("cache_n",0)
                or s["predicted_n"] != len(ids)+int(row["stop"]=="eos" and ids[-1] not in EOS)
                or (row["stop"]=="limit" and (len(ids)!=512 or ids[-1] in EOS))):
            raise ValueError("cache, threads or ID mismatch")
    elif (len(ids)<512) != (row["stop"]=="eos"):
        raise ValueError("native termination mismatch")
    stamps, elapsed = row["token_ms"], row["total_ms"]
    if (len(stamps)!=len(ids) or stamps[-1]>elapsed or elapsed<=0
            or not all(math.isfinite(v) and v>=0 for v in [*stamps,elapsed,row["load_s"]])):
        raise ValueError("invalid timing")
    for k,v in timing(stamps,elapsed).items():
        if row[k]!=v and (v is None or not math.isclose(row[k],v,rel_tol=1e-8)):
            raise ValueError("stale timing")
    gaps = [b-a for a,b in zip(stamps,stamps[1:])]
    length = len(ids)-int(ids[-1] in EOS)
    digest = hashlib.sha256(row["output"].encode()).hexdigest()
    correct = (row["output"].strip()==EXACT[task] if task in EXACT
               else reviews.get(digest,{}).get("pass") is True)
    if task == "code":
        row["examples"] = check_text(row["output"])
        correct = correct and row["examples"]["verified"]==row["examples"]["total"]==2
    if task == "guide":
        row["words"] = len(row["output"].split())
        correct = correct and row["words"]==190
    work = None
    if mode in METERED and row["stop"]=="eos":
        target = ids if ids[-1] in EOS else ids+[-1]
        work = reconstruct(row,target)
    elif mode not in METERED and row.get("meter"):
        raise ValueError("unexpected candidate instrumentation")
    row.update(content_tokens=length, digest=digest, correct=correct, work=work,
               text_ends=offsets(tokenizer,ids,row["output"]),
               eligible=row["stop"]=="eos" and 128<=length<=512,
               max_gap_ms=max(gaps,default=0), glance_ms=sum(g*g for g in gaps)/(2*sum(gaps)) if gaps else None)


def compare(name, cases, mode=None):
    candidate = next(r for r in cases if r["mode"]==(mode or CANDIDATE[name]))
    plain = next(r for r in cases if r["mode"]=="plain")
    controls = [r for r in cases if r["binary"]=="upstream" or r is plain]
    fastest = min(controls,key=lambda r:r["total_ms"])
    spec = min((r for r in controls if r is not plain),key=lambda r:r["total_ms"],default=None)
    required = [candidate, plain]+([spec] if spec else [])
    exact = all(r["ids"]==candidate["ids"] for r in required)
    quality = all(r["correct"] and r["eligible"] for r in required)
    result = dict(exact=exact, quality=quality, best=fastest["mode"], spec=spec["mode"] if spec else None,
                  faster=candidate["total_ms"]<fastest["total_ms"], digest=candidate["digest"])
    if mode=="paced4":
        normal = next(r for r in cases if r["mode"]=="paced")
        result["pause"] = candidate["max_gap_ms"]<min(500,normal["max_gap_ms"])
    return result


def outcome(name, rows, task, mode=None):
    reps = [compare(name,[r for r in rows if r["task"]==task and r["repeat"]==i],mode) for i in (0,1)]
    win = all(r["exact"] and r["quality"] and r["faster"] and r.get("pause",True) for r in reps)
    return dict(reps=reps,win=win and reps[0]["digest"]==reps[1]["digest"])


def report(sources, reviews, tok):
    studies = []
    for name, source in sources.items():
        host, rows = source["host"],source["rows"]
        cpu, ram = LIMITS[name]
        if cpu:
            if (host["system"]!="Linux" or host["cpu_period"]<=0 or host["cpu_quota"]!=cpu*host["cpu_period"]
                    or host["memory_max"]!=ram<<30 or host["swap_max"]!=0 or
                    host["upstream_sha256"]==host["metered_sha256"] or
                    not all(re.fullmatch("[a-f0-9]{64}",host[k+"_sha256"]) for k in ("upstream","metered"))):
                raise ValueError("invalid machine or binary pair")
        elif host["system"]!="Darwin" or host["ram"]!=ram<<30:
            raise ValueError("unexpected native machine")
        if [(r["task"],r["repeat"],r["mode"]) for r in rows]!=design(name):
            raise ValueError("incomplete or reordered comparisons")
        for r in rows:
            check_row(name,r,tok,reviews)
        results = {}
        for task in dict.fromkeys(r["task"] for r in rows):
            results[task] = outcome(name,rows,task)
            if name in ("three","bursts"):
                results[task]["short"] = outcome(name,rows,task,"paced4")
        studies.append(dict(name=name, candidate=CANDIDATE[name], host=host, rows=rows, results=results))
    return dict(studies=studies, reviews=reviews, prompts=PROMPTS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--reviews",type=Path)
    p.add_argument("--recheck",action="store_true")
    for name in LIMITS:
        p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    verify(args.tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(args.tokenizer))
    if args.recheck:
        original=json.loads(args.out.read_text())
        reviews=original["reviews"]
        sources={s["name"]:s for s in original["studies"]}
        if list(sources)!=list(LIMITS):
            raise ValueError("missing study")
    else:
        reviews=json.loads(args.reviews.read_text()) if args.reviews else {}
        sources={n:extract(getattr(args,n),n) for n in LIMITS if getattr(args,n)}
    if not sources:
        p.error("supply study logs")
    data=report(sources,reviews,tok)
    if args.recheck:
        if data!=json.loads(args.out.read_text()):
            raise ValueError("stale analysis")
    else:
        args.out.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
    for study in data["studies"]:
        print(study["name"],len(study["rows"]),{k:v["win"] for k,v in study["results"].items()})


if __name__=="__main__":
    main()
