"""Verify the device transfer pilot and derive the recorded comparisons."""
import argparse
import ast
import doctest
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.device import prices
from pagemoe.gguf import GGUF, MODELS_GGUF, verify
from research.device_replay import audit, gap_audit, fork_on_reserve, counterfactual, transplant
from research.device_trial import CONTROLS, EXPECTED, FIXED, RAM, TASKS, order
from research.pulse_report import extract
from research import wide_trial as wide

PROMPTS = {**TASKS, **wide.TASKS}
EDITS = {**EXPECTED, **wide.EXPECTED}


def read(path,run=None):
    entries=[re.sub(r"^\S+Z ","",l) for l in path.read_text().splitlines()]
    def data(tag):
        return [json.loads(l[len(tag)+1:]) for l in entries if l.startswith(tag+" {")]
    calibration,=data("CALIBRATION")
    if run:
        result=extract(path,run)
    else:
        host,=data("HOST")
        result=dict(host=host,rows=data("REPLY"))
    return dict(result,calibration=calibration)


def code_examples(text):
    """Parse literal calls only. Never evaluate a generated function."""
    block=re.fullmatch(r"```python\s*\n(.+?)\n```",text.strip(),re.S)
    if not block:
        return []
    cases=[]
    try:
        tree=ast.parse(block[1])
        func,=[f for f in tree.body if isinstance(f,ast.FunctionDef)]
        if func.name!="first_unique" or [a.arg for a in func.args.args]!=["items"]:
            return []
        examples=doctest.DocTestParser().get_examples(ast.get_docstring(func) or "")
        for e in examples:
            call=ast.parse(e.source,mode="eval").body
            printed=(isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                     and call.func.id=="print" and len(call.args)==1 and not call.keywords)
            if printed:
                call=call.args[0]
            is_none=(isinstance(call,ast.Compare) and len(call.ops)==1 and isinstance(call.ops[0],ast.Is)
                     and ast.literal_eval(call.comparators[0]) is None)
            if is_none:
                call=call.left
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                    and call.func.id=="first_unique" and len(call.args)==1 and not call.keywords):
                return []
            items=ast.literal_eval(call.args[0])
            if not isinstance(items,list) or not all(type(x) is str for x in items):
                return []
            value=next((x for x in items if items.count(x)==1),None)
            expected=(value is None) if is_none else value
            # A bare None does not print anything at the Python prompt.
            display=str(expected) if printed else "" if expected is None else repr(expected)
            ok=e.want==(display+"\n" if display else "")
            cases.append(("empty" if not items else "duplicates" if value is None else "unique") if ok else "wrong")
    except (SyntaxError,ValueError,TypeError,RecursionError,OverflowError):
        return []
    return cases


# Exact original records only. Short logs from other runs must still fail.
GAPS = {
    (151939988934,"device",1):123,
    (151957527211,"wide",0):135,
    (151957527351,"device",0):136,
}


def check(r,tok,price,reviews,native,workers=4,*,job=None):
    task=r["task"]
    ids=r["ids"]
    output=r["output"]
    spec=MODELS["qwen3-4b" if native else "qwen3"]
    expected=tok.encode(spec.chat(PROMPTS[task]),add_special_tokens=False).ids
    if (r["input_ids"]!=expected or not 2<=len(ids)<=512 or any(t in spec.eos for t in ids[:-1])
            or tok.decode(ids)!=output or r["stop"] not in ("limit","eos")
            or (r["stop"]=="limit" and len(ids)!=512)):
        raise ValueError("invalid prompt or output")
    stamps,total=r["token_ms"],r["total_ms"]
    if (len(stamps)!=len(ids) or total<stamps[-1] or
            not all(math.isfinite(v) and v>0 for v in [*stamps,total,r["load_s"]])):
        raise ValueError("invalid timing")
    for k,v in timing(stamps,total).items():
        if not math.isclose(r[k],v,rel_tol=1e-8):
            raise ValueError("stale metric")
    r["max_gap_ms"]=max(b-a for a,b in zip(stamps,stamps[1:]))
    answer=ids+([spec.eos[-1]] if r["stop"]=="eos" and ids[-1] not in spec.eos else [])
    m=r["mode"]
    controls=wide.CLEAN if task in wide.TASKS else CONTROLS
    if not native:
        server=r["server"]
        if (r["threads"]!=workers or server["predicted_n"]!=len(answer) or server["prompt_n"]!=len(expected)
                or server.get("cache_n",0) or r["binary"]!=("upstream" if m in controls else "metered")
                or (m=="plain" and server.get("draft_n",0)) or (m in ("stock1","stock2") and not server.get("draft_n"))):
            raise ValueError("invalid backend")
    if m in ("device","fixed","wide"):
        cost=price if m=="wide" else price[:5]
        if m=="fixed":
            cost=[p*price[0]//FIXED[0] for p in FIXED]
        holder=r["lookup"] if native else r
        trace=holder["wide" if m=="wide" else "device"]
        gap=GAPS.get((job,m,r["repeat"]))
        if gap:
            result=gap_audit(expected,answer,trace,cost,gap,server["draft_n"])
        else:
            result=audit(expected,answer,trace,cost)
        if native:
            if holder["prices_us"]!=price or holder["passes"]!=len(holder["device"]):
                raise ValueError("native prices or calls differ")
            offered,accepted=holder["drafted"],holder["accepted"]
        else:
            offered,accepted=server.get("draft_n",0),server.get("draft_n_accepted",0)
        if (offered,accepted)!=(result["offered"],result["accepted"]):
            raise ValueError("mismatched acceptance counts")
        r["audit"]=result
        if m in ("device","wide"):
            r["simulation"]=counterfactual(tuple(expected),tuple(answer),tuple(cost))
            if "gap" not in result:
                r["restart"]=fork_on_reserve(expected,answer,trace,cost)
            if result["estimated_us"]<r["simulation"]["safe_us"]:
                raise ValueError("lower bound violated")
    digest=hashlib.sha256(output.encode()).hexdigest()
    length=len(ids)-int(ids[-1] in spec.eos)
    if task in EDITS:
        correct=output.strip()==EDITS[task]
    else:
        correct=reviews.get(digest,{}).get("pass") is True
        if task=="code":
            r["examples"]=code_examples(output)
            correct=correct and sorted(r["examples"])==["duplicates","empty","unique"]
        else:
            r["words"]=len(output.split())
            correct=correct and 115<=r["words"]<=155 and "swap@example.com" in output
    r.update(correct=correct,digest=digest,eligible=128<=length<=512 and r["stop"]=="eos",content_tokens=length)


def outcome(rows,calibration,native):
    extended=any(r["mode"]=="wide" for r in rows)
    controls=wide.CLEAN if extended else CONTROLS
    reps=[]
    for i in (0,1):
        cases={r["mode"]:r for r in rows if r["repeat"]==i}
        device,plain=cases["wide" if extended else "device"],cases["plain"]
        stock=min([cases[k] for k in (("paced",) if native else controls[1:]) if k in cases],key=lambda r:r["total_ms"])
        best=min(plain,stock,key=lambda r:r["total_ms"])
        group=[device,plain,stock]
        savings=best["total_ms"]-device["total_ms"]
        reps.append(dict(best=best["mode"],spec=stock["mode"],saved_ms=savings,
                         faster=savings>0,exact=all(r["ids"]==device["ids"] for r in group),
                         quality=all(r["eligible"] and r["correct"] for r in group),
                         vs_plain=plain["total_ms"]/device["total_ms"],vs_spec=stock["total_ms"]/device["total_ms"],
                         including_setup_ms=min(r["load_s"]*1000+r["total_ms"] for r in
                            [cases[k] for k in (("plain","paced") if native else controls) if k in cases])-
                            (device["total_ms"]+device["load_s"]*1000)))
    d=[r for r in rows if r["mode"]==("wide" if extended else "device")]
    stable=d[0]["ids"]==d[1]["ids"]
    win=stable and all(r["faster"] and r["exact"] and r["quality"] for r in reps)
    margin=min(r["saved_ms"] for r in reps)
    return dict(reps=reps,stable=stable,win=win,
                amortize=math.ceil(calibration["total_s"]*1000/margin) if win else None)


def process(data,tok,reviews,*,extended=True,repeats=()):
    seen=set()
    digests=set()
    results=[]
    jobs=set()
    confirmations=[]
    trials=set()
    for idx,group in enumerate([*data,*repeats]):
        repeat=idx>=len(data)
        h,rows,cal=group["host"],group["rows"],group["calibration"]
        size=h["size"]
        native=size=="4B"
        long=h.get("task") in wide.TASKS
        if not 0<cal["total_s"]<36000:
            raise ValueError("bad calibration time")
        if native:
            if h["system"]!="Darwin" or h["tile"]!=32 or h["window_mib"]!=8:
                raise ValueError("unexpected native host")
            if len(cal["samples"])!=5 or any(len(x)!=5 or min(x)<=0 for x in cal["samples"]):
                raise ValueError("bad native measurement")
            cost=[statistics.median(x) for x in cal["samples"]]
        else:
            if (h["job"] in jobs or h["threads"]!=4 or h["cpu"][0]!=h["cpu"][1]*4 or h["cpu"][1]<=0
                    or h["memory"]!=RAM[size]<<30 or h["swap"]!=0 or h["system"]!="Linux"
                    or h["model_sha256"]!=MODELS_GGUF[size][-1] or h["upstream"]==h["metered"]
                    or any(h[k]!=h["builds"][k] for k in ("upstream","metered"))):
                raise ValueError("inconsistent deployment")
            jobs.add(h["job"])
            if not 0<cal["setup_s"]+cal["request_s"]<=cal["total_s"]:
                raise ValueError("bad device cost")
            cost=prices(cal["probe"],wide=long)
        if cost!=cal["prices_us"]:
            raise ValueError("wrong measured profile")
        tasks=tuple(TASKS) if native else (h["task"],)
        if set(r["task"] for r in rows)!=set(tasks):
            raise ValueError("wrong task set")
        for task in tasks:
            cells=trials if repeat else seen
            if (size,task) in cells:
                raise ValueError("duplicate task")
            cells.add((size,task))
            runs=[r for r in rows if r["task"]==task]
            def sequence(i):
                if native:
                    modes=["plain","device","paced"]
                    return modes[::-1] if i else modes
                return wide.order(task,i) if long else order(task,i)
            if [(r["size"],r["repeat"],r["mode"]) for r in runs]!=[
                    (size,i,m) for i in (0,1) for m in sequence(i)]:
                raise ValueError("incomplete comparison")
            for r in runs:
                check(r,tok,cost,reviews,native,job=h.get("job"))
                if task not in EDITS:
                    digests.add(r["digest"])
            destination=confirmations if repeat else results
            destination.append(dict(host=dict(h,task=task),calibration=cal,rows=runs,
                                result=outcome(runs,cal,native)))
    wanted={(size,t) for size in (*RAM,"4B") for t in TASKS}
    if extended:
        wanted.update((size,t) for size in RAM for t in wide.TASKS)
    if repeats and trials!={("14B","rename"),("32B-Q2","refactor")}:
        raise ValueError("wrong confirmation set")
    if seen!=wanted:
        raise ValueError("missing experiment")
    if digests!=set(reviews) or any(type(x.get("pass")) is not bool or not x.get("note") for x in reviews.values()):
        raise ValueError("missing or irrelevant answer review")
    for result in results:
        if result["host"]["size"]=="4B":
            continue
        home=tuple(result["calibration"]["prices_us"])
        for r in result["rows"]:
            if r["mode"]!=("wide" if len(home)==7 else "device"):
                continue
            ids=r["ids"]
            if r["stop"]=="eos" and ids[-1] not in MODELS["qwen3"].eos:
                ids=ids+[MODELS["qwen3"].eos[-1]]
            r["transfer_us"]={other["host"]["task"]:transplant(tuple(r["input_ids"]),tuple(ids),home,
                               tuple(other["calibration"]["prices_us"])) for other in results
                               if other["host"]["size"]==r["size"] and len(other["calibration"]["prices_us"])==len(home)}
            if r["transfer_us"][r["task"]]!=r["simulation"]["shadow_us"]:
                raise ValueError("identity transfer failed")
    return dict(repeats=sorted(confirmations,key=lambda s:s["host"]["size"]),
                studies=sorted(results,key=lambda s:(s["host"]["size"],s["host"]["task"])),
                reviews=reviews,prompts=PROMPTS if extended else TASKS,expected=EDITS if extended else EXPECTED,draft_sha256=GGUF[1][-1])


def unpack(raw):
    native=[s for s in raw["studies"] if s["host"]["size"]=="4B"]
    vm=[s for s in raw["studies"] if s["host"]["size"]!="4B"]
    if not native:
        raise ValueError("missing native data")
    h=native[0]["host"].copy()
    del h["task"]
    vm.append(dict(host=h,calibration=native[0]["calibration"],rows=[r for s in native for r in s["rows"]]))
    return vm


def local_report(group,tok,path):
    from research.cpu_dashboard import DOCS, standalone
    h,rows,cal=group["host"],group["rows"],group["calibration"]
    task=h["task"]
    extended=task in wide.TASKS
    sequence=wide.order if extended else order
    wanted=[(i,m) for i in (0,1) for m in sequence(task,i)
            if not (h["target_only"] and m in ("stock1","stock2"))]
    if [(r["repeat"],r["mode"]) for r in rows]!=wanted:
        raise ValueError("incomplete laptop run")
    price=prices(cal["probe"],wide=extended)
    if cal["prices_us"]!=price:
        raise ValueError("incorrect local prices")
    published=DOCS/"device.json"
    known=json.loads(published.read_text())["reviews"] if published.exists() else {}
    notes={}
    for r in rows:
        if r["task"]!=task or r["size"]!=h["size"]:
            raise ValueError("mixed measurements")
        check(r,tok,price,known,False,h["threads"])
        if task not in EDITS:
            notes[r["digest"]]=known.get(r["digest"],{"note":"No matching review. Inspect the answer locally."})
    from pagemoe.routes import choose
    decision=choose(rows)
    study=dict(group,result=outcome(rows,cal,False),decision=decision)
    data=dict(local=True,studies=[study],prompts={task:PROMPTS[task]},reviews=notes,expected=EDITS)
    page=standalone(data,name="device")
    with path.open("x",encoding="utf-8") as f:
        f.write(page)
    return decision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--logs",nargs="+",type=Path)
    p.add_argument("--repeat",nargs=2,action="append",metavar=("RUN","JOB_LOG"),default=[])
    p.add_argument("--wide-logs",nargs="+",type=Path)
    p.add_argument("--wide-run",type=int)
    p.add_argument("--run",type=int)
    p.add_argument("--native",type=Path)
    p.add_argument("--reviews",type=Path)
    a=p.parse_args()
    verify(a.tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(a.tokenizer))
    if a.logs:
        if not (a.run and a.native and a.reviews):
            p.error("also supply --run, --native and --reviews")
        source=[read(path,a.run) for path in a.logs]+[read(a.native)]
        if bool(a.wide_logs)!=bool(a.wide_run):
            p.error("use --wide-logs and --wide-run together")
        source.extend(read(path,a.wide_run) for path in a.wide_logs or [])
        data=process(source,tok,json.loads(a.reviews.read_text()),extended=bool(a.wide_logs),
                     repeats=[read(Path(path),int(run)) for run,path in a.repeat])
        a.output.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    else:
        raw=json.loads(a.output.read_text())
        data=process(unpack(raw),tok,raw["reviews"],extended="letter" in raw["prompts"],repeats=raw["repeats"])
        if data!=json.loads(a.output.read_text()):
            raise ValueError("stored result mismatch")
    for s in data["studies"]+data["repeats"]:
        print(s["host"]["size"],s["host"]["task"],len(s["rows"]),s["result"]["win"])


if __name__=="__main__":
    main()
