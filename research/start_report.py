"""Verify the startup and resident trials and build an offline explorer."""
import argparse
import ast
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import tokenize
from types import SimpleNamespace

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import MODELS_GGUF, GGUF, verify
from research.cpu_dashboard import DOCS, standalone
from research.ledger_audit import audit
from research.ledger_report import equal, read_local
from research.pair_report import counts, validate_response
from research.pulse import RAM
from research.session_trial import sequence
from research.start_trial import ARMS, TASKS, order
from research.stripe_report import parse

RUNS = {49653065782:"d2bb95a9dfeaf013fb54e4eacc54d7f02cd5a0a0",
        49653759644:"cb0245f25664863a0ed186a871ae5a4ae5cb0429"}
FRESH, RESIDENT = RUNS
CLOCKS = ("first_id_ms","first_text_ms","elapsed_ms")
PAIRS = {"engine":("stripe",["draft"]), "loader":("draft",["serial"]),
         "combined":("stripe",["serial"]), "fastest":("stripe",["serial","draft","plain"])}


def review_checks(task,text):
    if task=="repair":
        n=len(text.split())
        return dict(words=n,ok=120<=n<=180 and "bikes@example.org" in text)
    # Check literal examples against an independent run-length implementation.
    # Never compile or run the generated program.
    import itertools
    want=[[],[-4],[3,3,1,3,3,3]]
    seen=[]
    try:
        m=re.fullmatch(r"`{3}(?:python|py)?[ \t]*\n(.+?)\n`{3}",text.strip(),re.S|re.I)
        if not m:
            raise ValueError("expected one code block")
        code=m[1]
        tree=ast.parse(code)
        fn,=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
        if (fn.name!="group_runs" or [p.arg for p in fn.args.args]!=["values"]
                or not ast.get_docstring(fn) or any(isinstance(t,(ast.Import,ast.ImportFrom)) for t in ast.walk(tree))
                or not any(t.type==tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(code).readline))):
            raise ValueError("missing signature, documentation or comment")
        for n in tree.body:
            if not isinstance(n,ast.Assert):
                continue
            expr=n.test
            if not (isinstance(expr,ast.Compare) and len(expr.ops)==1 and isinstance(expr.ops[0],ast.Eq)):
                raise ValueError("need equality")
            call,out=expr.left,expr.comparators[0]
            if isinstance(out,ast.Call):
                call,out=out,call
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                    and call.func.id=="group_runs" and len(call.args)+len(call.keywords)==1
                    and (not call.keywords or call.keywords[0].arg=="values")):
                raise ValueError("need literal arguments")
            x=ast.literal_eval(call.args[0] if call.args else call.keywords[0].value)
            y=ast.literal_eval(out)
            if (x not in want or not all(type(i) is int for i in x) or
                    y!=[(v,len(list(g))) for v,g in itertools.groupby(x)] or
                    not all(type(i) is int for pair in y for i in pair)):
                raise ValueError("incorrect example")
            seen.append(want.index(x))
    except (ValueError,TypeError,SyntaxError,RecursionError,OverflowError,tokenize.TokenError):
        return dict(examples=seen,ok=False)
    return dict(examples=seen,ok=sorted(seen)==[0,1,2])


def check_host(h,local,*,runs=RUNS):
    size=h["size"]
    builds=h["builds"]
    if (size not in RAM or h["model_sha256"]!=MODELS_GGUF[size][-1] or
            h["arch"].lower() not in ("x86_64","amd64") or not h["processor"] or
            not 1<=h["threads"]<=8 or set(builds)!={"upstream","metered"} or
            len(set(builds.values()))!=2 or not all(re.fullmatch("[a-f0-9]{64}",v) for v in builds.values())):
        raise ValueError("unexpected machine or build")
    if local:
        return
    q,p=h["cpu"]
    bits=[2,3,4,6]
    tiles=h["tile_parity"]
    if (h["run"] not in runs or h["job"]<=0 or h["threads"]!=2 or h["system"]!="Linux" or
            q!=2*p or p<=0 or h["swap"] or h["memory"]!=RAM[size]<<30 or
            not 0<h["peak_bytes"]<=h["memory"] or any(h[k]!=v for k,v in builds.items()) or
            any(h[k]!=bits*2 for k in ("parity_bits","stripe_parity")) or not tiles or
            tiles[-1][1] not in (0,1) or tiles!=[[b,path] for path in (0,tiles[-1][1]) for b in bits]):
        raise ValueError("missing build checks or wrong machine limits")


def kernels(h,tiles,pair,patched,*,paired=None):
    if paired is None:
        paired=patched
    if bool(pair)!=paired or bool(tiles)!=patched or not set(pair)<={2,3,4,6} or pair!=sorted(set(pair)):
        raise ValueError("unexpected pair or prompt kernel")
    if patched:
        vnni=h["tile_parity"][-1][1] if "tile_parity" in h else int(any(t[1]==1 for t in tiles))
        if (tiles!=sorted(tiles) or len(set(b for b,_ in tiles))!=len(tiles)
                or any(b not in (2,3,4,6) or path!=(1 if vnni else 2 if b in (2,4) else 0)
                       for b,path in tiles)):
            raise ValueError("bad tile path")


def checked(row,h,tok,reviews,*,resident=False,local=False):
    r=row
    patched=r["mode"]=="stripe"
    if resident:
        s=r["session"]
        r["load_s"]=s["setup_s"]
        r["offset_ms"]=1000*s["request_offset_s"]
        r["elapsed_ms"]=1000*s["elapsed_s"]
        r["first_text_s"]=s["first_text_s"]
        r["files_ms"]=s["files_s"]*1000
        if (s["mode"]!=r["mode"] or s["stop"]!=r["stop"] or s["tokens"]!=len(r["ids"]) or
                s["predictions"]!=r["server"]["predicted_n"] or s["pipeline_verify"] is not True or
                s["reused"] is not (s["index"]==2) or s["index"] not in (1,2) or
                (r["files_ms"]!=0 if s["reused"] else not r["files_ms"]>0) or
                not math.isclose(s["request_s"]*1000,r["total_ms"]) or
                not 0<s["first_id_s"]*1000<=r["token_ms"][0] or
                not all(math.isclose(s["elapsed_to_"+key+"_s"],s["request_offset_s"]+s["first_"+key+"_s"])
                        for key in ("id","text"))):
            raise ValueError("inconsistent resident trace")
        kernels(h,s["session_tiles"],s["session_pair_bits"],patched)
    else:
        if (ARMS[r["arm"]]!=(r["mode"],r["pipeline"]) or r["eviction"] is not (not local) or
                not 0<r["verify_ms"]<=r["files_ms"] or type(r["pipeline"]) is not bool):
            raise ValueError("inconsistent file verification")
        kernels(h,r.get("tiles",[]),r.get("pair_bits",[]),patched)
        if patched:
            if r.get("stripe_bits")!=sorted(set(r["stripe_bits"])) or not all(b in r["stripe_bits"] for b,_ in r["tiles"]):
                raise ValueError("missing stripe bits")
            r["audit"]=audit(dict(r,mode="always"))
        elif r.get("decisions") or r.get("rounds") or r.get("stripe_bits"):
            raise ValueError("unexpected decisions")
        expected=MODELS_GGUF[h["size"]][3]+MODELS["qwen3"].tokenizer[0]+(GGUF[1][3] if r["mode"]!="plain" else 0)
        if (r["read_bytes"] is not None if local else
                type(r["read_bytes"]) is not int or r["read_bytes"]<0):
            raise ValueError("missing storage accounting")
        r["read_fraction"]=None if local else r["read_bytes"]/expected
        r["elapsed_ms"]=r["wall_ms"]
    validate_response(r,tok,dict(h,task=r["task"]),TASKS,patched=patched,
                      dispatched=patched and not resident,reused=resident and s["reused"])
    if r["server"].get("cache_n")!=0:
        raise ValueError("missing or nonzero prompt cache count")
    if r["mode"]!="plain" and counts(r)[0]<=0:
        raise ValueError("missing drafts")
    if (not all(math.isfinite(x) for x in (r["offset_ms"],r["elapsed_ms"],r["files_ms"])) or
            r["offset_ms"]+.001<r["files_ms"]+1000*r["load_s"] or
            not r["token_ms"][0]<=r["first_text_s"]*1000<=r["total_ms"] or
            r["offset_ms"]+r["total_ms"]>r["elapsed_ms"]+.001):
        raise ValueError("impossible clock")
    r["first_id_ms"]=r["offset_ms"]+r["token_ms"][0]
    r["first_text_ms"]=r["offset_ms"]+1000*r["first_text_s"]
    r["quality"]=review_checks(r["task"],r["output"])
    r["correct"]=r["quality"]["ok"] and reviews.get(r["digest"],{}).get("pass") is True


def compare(a,refs):
    names=list(refs)
    clocks=CLOCKS+(("verify_ms",) if "verify_ms" in a else ())
    fastest={k:min(names,key=lambda n:refs[n][k]) for k in clocks}
    gains={k:1-a[k]/refs[fastest[k]][k] for k in clocks}
    all_rows=[a,*refs.values()]
    return dict(fastest=fastest,gains=gains,
                matched=all(equal(a,b) for b in refs.values()),
                work=all(counts(a)==counts(b) for b in refs.values() if b["mode"]!="plain"),
                quality=all(x["correct"] and x["eligible"] for x in all_rows),
                storage=all((x.get("read_fraction") or 0)>=.95 for x in all_rows))


def verdict(pairs,stable,extra=()):
    floor=min([o["gains"][k] for o in pairs for k in CLOCKS]+list(extra))
    valid=stable and all(o["matched"] and o["work"] and o["quality"] for o in pairs)
    return dict(pairs=pairs,stable=stable,win=valid and floor>0,practical=valid and floor>=.05)


def lead_from(candidate,controls):
    """First 1-based content position after which every prefix wins, ties lose."""
    if not controls or not all(equal(candidate,b) for b in controls):
        return None
    n=candidate["content_tokens"]
    for i in reversed(range(n)):
        benchmark=min(b["offset_ms"]+b["token_ms"][i] for b in controls)
        if candidate["offset_ms"]+candidate["token_ms"][i]>=benchmark:
            return i+2 if i+1<n else None
    return 1 if n else None


def fresh_result(rows):
    result={}
    for name,(candidate,controls) in PAIRS.items():
        pairs=[]
        for i in (0,1):
            by={r["arm"]:r for r in rows if r["repeat"]==i}
            refs={k:by[k] for k in controls}
            score=compare(by[candidate],refs)
            score["lead_from"]=lead_from(by[candidate],list(refs.values()))
            pairs.append(score)
        a,b=[r for r in rows if r["arm"]==candidate]
        result[name]=verdict(pairs,equal(a,b))
    return result


def session_result(rows):
    index={(r["task"],r["mode"],r["session"]["index"]):r for r in rows}
    paired=[]
    reuse={}
    for mode in ("stock1","stripe"):
        reuse[mode]=[compare(index[t,mode,2],{"first":index[t,mode,1]}) for t in TASKS]
    for slot in (1,2):
        paired.extend(compare(index[t,"stripe",slot],{"stock1":index[t,"stock1",slot]}) for t in TASKS)
    totals=[]
    for i in (0,1):
        elapsed={}
        for m in reuse:
            a,b=[r for r in rows if r["repeat"]==i and r["mode"]==m]
            total=a["session_wall_ms"]
            if (not math.isfinite(total) or total!=b["session_wall_ms"] or
                    total+.001<a["elapsed_ms"]+b["elapsed_ms"]):
                raise ValueError("invalid session duration")
            elapsed[m]=total
        totals.append(1-elapsed["stripe"]/elapsed["stock1"])
    stable=all(o["matched"] for both in reuse.values() for o in both)
    return dict(engine=verdict(paired,stable,totals),reuse=reuse,wall_gains=totals)


def process(groups,tok,reviews,*,local=False,partial=False):
    groups=deepcopy(groups)
    jobs=set()
    keys=set()
    seen=set()
    for g in groups:
        h,rows=g["host"],g["rows"]
        check_host(h,local)
        size=h["size"]
        resident="task" not in h if local else h["run"]==RESIDENT
        task=h.get("task")
        key=size,task
        if key in keys or (not local and h["job"] in jobs):
            raise ValueError("duplicate job")
        keys.add(key)
        jobs.add(h.get("job"))
        if resident:
            if task is not None or not math.isfinite(h["precheck_ms"]) or h["precheck_ms"]<=0:
                raise ValueError("invalid session metadata")
            expected=[(m,i,t,j) for m,i in sequence(size)
                      for j,t in enumerate(list(TASKS)[::-1 if i else 1],1)]
            got=[(r["mode"],r["repeat"],r["task"],r["session"]["index"]) for r in rows]
        else:
            if task not in TASKS:
                raise ValueError("unknown prompt")
            expected=[(arm,i,task) for i in (0,1) for arm in order(size,task,i)]
            got=[(r["arm"],r["repeat"],r["task"]) for r in rows]
        if got!=expected:
            raise ValueError("wrong tasks or order")
        for r in rows:
            checked(r,h,tok,reviews,resident=resident,local=local)
            seen.add(r["digest"])
        g["results"]=session_result(rows) if resident else fresh_result(rows)
    if local:
        if len(groups)!=1:
            raise ValueError("one local study required")
    elif not partial and (keys!={(s,t) for s in RAM for t in (*TASKS,None)} or set(reviews)!=seen):
        raise ValueError("incomplete suite or reviews")
    used={d:reviews[d] for d in sorted(seen.intersection(reviews))}
    if any(type(v["pass"]) is not bool or not v["note"].strip() for v in used.values()):
        raise ValueError("invalid review")
    groups.sort(key=lambda g:(g["host"].get("run",0),g["host"]["size"],g["host"].get("task")=="repair"))
    return dict(local=local,studies=groups,reviews=used,prompts=TASKS,draft_sha256=GGUF[1][-1])


def aggregate(pairs):
    def metric(k):
        values=[p["gains"][k] for p in pairs]
        return dict(faster=sum(v>0 for v in values),median=median(values))
    return dict(n=len(pairs),**{k:sum(p[k] for p in pairs) for k in ("matched","work","quality","storage")},
                **{k:metric(k) for k in pairs[0]["gains"]})


def summary(data):
    out={}
    for size in (*RAM,"overall"):
        groups=[g for g in data["studies"] if size=="overall" or g["host"]["size"]==size]
        fresh=[g["results"] for g in groups if "task" in g["host"]]
        sessions=[g["results"] for g in groups if "task" not in g["host"]]
        part={}
        if fresh:
            for name in PAIRS:
                part[name]=dict(**aggregate([p for r in fresh for p in r[name]["pairs"]]),
                                wins=sum(r[name]["win"] for r in fresh),
                                practical=sum(r[name]["practical"] for r in fresh))
        if sessions:
            for m in ("stock1","stripe"):
                part["reuse_"+m]=aggregate([p for r in sessions for p in r["reuse"][m]])
            for j,k in enumerate(("first","second")):
                part[k]=aggregate([p for r in sessions for p in r["engine"]["pairs"][2*j:2*j+2]])
            part["session_wins"]=sum(r["engine"]["win"] for r in sessions)
            part["total_savings"]=median(v for r in sessions for v in r["wall_gains"])
        if part:
            out[size]=part
    return out


def remote(studies):
    groups=[]
    for g in studies:
        h=g["host"]
        job=str(int(h["job"]))
        url="repos/rudycelekli/pagemoe/actions/jobs/"+job
        meta=json.loads(subprocess.check_output(["gh","api",url]))
        if (meta["run_id"]!=h["run"] or meta["head_sha"]!=RUNS[h["run"]] or meta["conclusion"]!="success"):
            raise ValueError("unexpected source job or revision")
        raw=subprocess.check_output(["gh","api",url+"/logs"]).decode().replace("\r\n","\n")
        groups.append(parse(SimpleNamespace(stem=job,name=job,read_text=lambda:raw),h["run"]))
    return groups


def collect(folder):
    return [parse(f,int(f.parent.name)) for f in sorted(folder.glob("[0-9]*/[0-9]*.log"))]


def local_report(records,tokenizer):
    verify(tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(tokenizer))
    reviews=json.loads((DOCS/"start.json").read_text())["reviews"]
    data=process([read_local(records,modes=ARMS)],tok,reviews,local=True)
    dest=records.with_suffix(".html")
    with dest.open("x",encoding="utf-8") as page:
        page.write(standalone(data,name="start"))
    return dest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DOCS/"start.json")
    parser.add_argument("--tokenizer",type=Path,default=Path(".cache/gguf/tokenizer.json"))
    parser.add_argument("--report",type=Path)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--logs",type=Path)
    source.add_argument("--verify-jobs",action="store_true")
    source.add_argument("--local",type=Path)
    args=parser.parse_args()
    verify(args.tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(args.tokenizer))
    if args.logs:
        data=process(collect(args.logs),tok,json.loads((args.logs/"reviews.json").read_text()))
        args.data.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    elif args.local:
        reviews=json.loads(args.data.read_text())["reviews"] if args.data.exists() else {}
        data=process([read_local(args.local,modes=ARMS)],tok,reviews,local=True)
    else:
        saved=json.loads(args.data.read_text())
        groups=saved["studies"]
        data=process(remote(groups) if args.verify_jobs else groups,tok,saved["reviews"])
        if data!=saved:
            raise ValueError("stale report or mismatched evidence")
    if args.report:
        with args.report.open("x",encoding="utf-8") as f:
            f.write(standalone(data,name="start"))
    print(json.dumps(summary(data),indent=2))


if __name__=="__main__":
    main()
