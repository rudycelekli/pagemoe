"""Rebuild Relay claims from response records and externally reviewed digests."""
import argparse
import ast
from copy import deepcopy
import inspect
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import time
import tokenize
from types import SimpleNamespace

from tokenizers import Tokenizer
from pagemoe.adapters import MODELS
from pagemoe.gguf import GGUF, verify
from research import ledger_audit, relay_audit, relay_components as component, relay_trial as main_trial
from research.cpu_dashboard import DOCS, standalone
from research.ledger_report import equal, read_local
from research.pair_report import validate_response
from research.pulse import RAM
from research.start_report import check_host, kernels
from research.stripe_report import parse

RUNS={49665335387:"743240dde79698b84d974cfd63c51ad9b285f21d",
      49665916268:"3845f51c6667c1508f3f3bca6d6173efa47b6420"}
PANEL,COMPONENT=RUNS
TASKS={**main_trial.TASKS,**component.TASKS}
CLOCKS=("first_id_ms","first_text_ms","wall_ms")
EXTRA=("id16_ms","early_ms","p95_gap_ms","max_gap_ms")
REFERENCES={"best":main_trial.CLEAN,**{m:(m,) for m in (*main_trial.CLEAN,"stripe")}}


def quality(task,text):
    if task!="gaps":
        low,high,address=(120,220,"visit@example.org") if task=="museum" else (125,205,"paths@example.org")
        words=len(text.split())
        return dict(words=words,ok=low<=words<=high and address in text)
    inputs=[([],0),([4,2,2,-1,8],5),([3,1,2],3)]
    examples=[]
    try:
        m=re.fullmatch(r"`{3}(?:python|py)?[ \t]*\n(.+?)\n`{3}",text.strip(),re.S|re.I)
        if not m:
            raise ValueError("need one fenced block")
        tree=ast.parse(m[1])
        fn,*rest=tree.body
        if (len(rest)!=3 or not isinstance(fn,ast.FunctionDef) or fn.name!="missing_pages" or
                [x.arg for x in fn.args.args]!=["pages","last"] or not ast.get_docstring(fn) or
                any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in ast.walk(tree)) or
                not any(t.type==tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(m[1]).readline))):
            raise ValueError("invalid signature or examples")
        for node in rest:
            if not isinstance(node,ast.Assert) or node.msg is not None:
                raise ValueError("expected assert")
            expr=node.test
            if not (isinstance(expr,ast.Compare) and len(expr.ops)==1 and isinstance(expr.ops[0],ast.Eq)):
                raise ValueError("expected equality")
            call,out=expr.left,expr.comparators[0]
            if isinstance(out,ast.Call):
                call,out=out,call
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id==fn.name):
                raise ValueError("expected direct call")
            kwargs={k.arg:ast.literal_eval(k.value) for k in call.keywords}
            if None in kwargs or len(kwargs)!=len(call.keywords):
                raise ValueError("invalid keywords")
            x,n=inspect.signature(lambda pages,last:None).bind(*map(ast.literal_eval,call.args),**kwargs).args
            y=ast.literal_eval(out)
            if ((x,n) not in inputs or type(n) is not int or not isinstance(y,list)
                    or not all(type(v) is int for v in x+y) or y!=[j for j in range(1,n+1) if j not in x]):
                raise ValueError("incorrect example")
            examples.append(inputs.index((x,n)))
    except (ValueError,SyntaxError,RecursionError,OverflowError,TypeError,tokenize.TokenError):
        return dict(examples=examples,ok=False)
    return dict(examples=examples,ok=sorted(examples)==[0,1,2])


def checked(r,h,tok,reviews):
    m=r["mode"]
    patched=m not in main_trial.CLEAN
    active=bool(r["server"].get("draft_n",0))
    validate_response(r,tok,h,TASKS,patched=patched,dispatched=patched and active)
    if r["server"].get("cache_n")!=0 or (m in ("stripe","stock1","stock2") and not active):
        raise ValueError("missing cache or draft accounting")
    if patched:
        kernels(h,r["tiles"],r.get("pair_bits",[]),True,paired=active)
        if r["stripe_bits"]!=sorted(set(r["stripe_bits"])) or not all(b in r["stripe_bits"] for b,_ in r["tiles"]):
            raise ValueError("missing tile evidence")
        if m=="stripe":
            if "relay" in r:
                raise ValueError("unexpected pacing")
            r["audit"]=ledger_audit.audit(dict(r,mode="always"))
        else:
            r["audit"]=relay_audit.audit(r)
    elif any(r.get(k) for k in ("relay","rounds","tiles","stripe_bits","decisions","audit")):
        raise ValueError("unexpected controller")
    if (not all(math.isfinite(r[k]) and r[k]>0 for k in
                ("files_ms","verify_ms","offset_ms","wall_ms","first_text_s"))
            or not r["verify_ms"]<=r["files_ms"]<=r["offset_ms"]+.001-r["load_s"]*1000
            or r["offset_ms"]+r["total_ms"]>r["wall_ms"]+.001
            or not r["first_ms"]<=r["first_text_s"]*1000<=r["total_ms"]):
        raise ValueError("inconsistent clocks")
    t=r["token_ms"]
    r["first_id_ms"]=r["offset_ms"]+t[0]
    r["first_text_ms"]=r["offset_ms"]+r["first_text_s"]*1000
    r["id16_ms"]=r["offset_ms"]+t[15] if len(t)>=16 else None
    r["early_ms"]=max(b-a for a,b in zip(t[:15],t[1:16])) if len(t)>=16 else None
    r["quality"]=quality(h["task"],r["output"])
    r["correct"]=r["quality"]["ok"] and reviews.get(r["digest"],{}).get("pass") is True


def identity(rows,refs):
    """A fixed answer can match at most the largest class of control transcripts."""
    by={}
    for r in rows:
        if r["mode"] in refs:
            key=tuple(r["ids"]),r["stop"]
            by.setdefault(key,[]).append([r["mode"],r["repeat"]])
    shortest=min(len(ids) for ids,stop in by)
    common=next((i for i in range(shortest) if len({ids[i] for ids,stop in by})>1),shortest)
    return dict(classes=list(by.values()),common_ids=common,largest=max(map(len,by.values())),
                controls=sum(map(len,by.values())),possible=len(by)==1)


def score(rows,refs,metric=None):
    pairs=[]
    for i in (0,1):
        by={r["mode"]:r for r in rows if r["repeat"]==i}
        a=by["relay"]
        group=[a]+[by[m] for m in refs]
        clocks=[k for k in (*CLOCKS,*EXTRA) if all(x[k] is not None for x in group)]
        best={k:min(refs,key=lambda m:by[m][k]) for k in clocks}
        gains={k:1-a[k]/by[best[k]][k] for k in clocks}
        pairs.append(dict(matched=all(equal(a,x) for x in group),
                          quality=all(x["correct"] and x["eligible"] for x in group),
                          best=best,gains=gains))
    a,b=[r for r in rows if r["mode"]=="relay"]
    stable=equal(a,b)
    valid=stable and all(p["matched"] and p["quality"] for p in pairs)
    floor=min(p["gains"].get(k,-1) for p in pairs for k in ((metric,) if metric else CLOCKS))
    return dict(stable=stable,pairs=pairs,win=valid and floor>0,practical=valid and floor>=.05)


def process(groups,tok,reviews,*,local=False,partial=False):
    groups=deepcopy(groups)
    keys,jobs,digests=set(),set(),set()
    for g in groups:
        h,rows=g["host"],g["rows"]
        check_host(h,local,runs=RUNS)
        size,task=h["size"],h["task"]
        secondary=task in component.TASKS
        trial=component if secondary else main_trial
        if task not in trial.TASKS or (size,task) in keys:
            raise ValueError("unknown or duplicate task")
        keys.add((size,task))
        if not local:
            if (h["job"] in jobs or h["run"]!=(COMPONENT if secondary else PANEL) or
                    not math.isfinite(h["precheck_s"]) or h["precheck_s"]<=0):
                raise ValueError("wrong source job")
            jobs.add(h["job"])
        if [(r["mode"],r["repeat"]) for r in rows]!=[
                (m,i) for i in (0,1) for m in trial.order(size,task,i)]:
            raise ValueError("wrong order")
        for r in rows:
            checked(r,h,tok,reviews)
            digests.add(r["digest"])
        if not secondary:
            g["control_identity"]=identity(rows,main_trial.CLEAN)
        if secondary:
            g["results"]={m:score(rows,[m],k) for m,k in
                           (("bulk","early_ms"),("fixed","early_ms"),("stripe","first_id_ms"),("persist","wall_ms"))}
        else:
            g["results"]={m:score(rows,refs) for m,refs in REFERENCES.items()}
    if local:
        if len(groups)!=1:
            raise ValueError("expected one local job")
    elif not partial and (keys!={(s,t) for s in RAM for t in TASKS} or set(reviews)!=digests):
        raise ValueError("incomplete study or reviews")
    used={k:reviews[k] for k in sorted(digests.intersection(reviews))}
    if any(type(v["pass"]) is not bool or not v["note"].strip() for v in used.values()):
        raise ValueError("invalid review")
    groups.sort(key=lambda g:(g["host"]["task"]=="trail",g["host"]["size"],g["host"]["task"]))
    return dict(local=local,studies=groups,prompts=TASKS,reviews=used,draft_sha256=GGUF[1][-1])


def summary(data):
    out={}
    for component_test in (False,True):
        studies=[g for g in data["studies"] if (g["host"]["task"]=="trail")==component_test]
        if not studies:
            continue
        cohort=out["components" if component_test else "panel"]={}
        for key in studies[0]["results"]:
            scores=[g["results"][key] for g in studies]
            pairs=[p for s in scores for p in s["pairs"]]
            result=cohort[key]=dict(n=len(pairs),jobs=len(scores),strict=sum(s["win"] for s in scores),
                practical=sum(s["practical"] for s in scores),matched=sum(p["matched"] for p in pairs),
                quality=sum(p["quality"] for p in pairs))
            for k in (*CLOCKS,*EXTRA):
                values=[p["gains"][k] for p in pairs if k in p["gains"]]
                result[k]=dict(n=len(values),faster=sum(v>0 for v in values),
                               median=median(values) if values else None)
    return out


def from_log(path,run):
    g=parse(path,run)
    pre,=re.findall(r"(?m)^(?:\S+Z )?RELAYCHECK (\S+)$",path.read_text())
    g["host"]["precheck_s"]=float(pre)
    return g


def fetch(url):
    """Retry transient transport failures without substituting another job."""
    for attempt in range(3):
        try:
            return subprocess.check_output(["gh","api",url],timeout=150)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==2:
                raise
            time.sleep(2**attempt)


def remote(studies,*,runs=RUNS):
    groups=[]
    for g in studies:
        h=g["host"]
        job=str(int(h["job"]))
        url="repos/rudycelekli/pagemoe/actions/jobs/"+job
        meta=json.loads(fetch(url))
        if (meta["run_id"]!=h["run"] or meta["head_sha"]!=runs[h["run"]] or meta["conclusion"]!="success"):
            raise ValueError("unexpected job")
        raw=fetch(url+"/logs").decode().replace("\r\n","\n")
        groups.append(from_log(SimpleNamespace(stem=job,name=job,read_text=lambda:raw),h["run"]))
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DOCS/"relay.json")
    p.add_argument("--tokenizer",type=Path,default=Path(".cache/gguf/tokenizer.json"))
    p.add_argument("--report",type=Path)
    source=p.add_mutually_exclusive_group()
    source.add_argument("--logs",type=Path)
    source.add_argument("--verify-jobs",action="store_true")
    source.add_argument("--local",type=Path)
    a=p.parse_args()
    verify(a.tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(a.tokenizer))
    if a.logs:
        groups=[from_log(f,int(f.parent.name)) for f in sorted(a.logs.glob("[0-9]*/[0-9]*.log"))]
        data=process(groups,tok,json.loads((a.logs/"reviews.json").read_text()))
        a.data.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    elif a.local:
        reviews=json.loads(a.data.read_text())["reviews"] if a.data.exists() else {}
        data=process([read_local(a.local,modes=main_trial.MODES)],tok,reviews,local=True)
    else:
        saved=json.loads(a.data.read_text())
        groups=saved["studies"]
        data=process(remote(groups) if a.verify_jobs else groups,tok,saved["reviews"])
        if data!=saved:
            raise ValueError("stale report or mismatched evidence")
    if a.report:
        with a.report.open("x",encoding="utf-8") as f:
            f.write(standalone(data,name="relay"))
    print(json.dumps(summary(data),indent=2))


if __name__=="__main__":
    main()
