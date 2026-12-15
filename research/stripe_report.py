"""Rebuild the prompt-time study from job logs or the checked-in public trials."""
import argparse
import ast
from copy import deepcopy
import io
import inspect
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import tokenize

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import GGUF, MODELS_GGUF, STRIPE, verify
from research.cpu_dashboard import DOCS, standalone
from research.ledger_audit import audit
from research.ledger_report import equal, read_local
from research.pair_report import counts, trial_log, validate_response
from research.pulse import RAM
from research import panel_trial
from research.stripe_trial import CLEAN, MODES, TASKS, order

CLOCKS = ("first_id_ms","first_visible_ms","wall_ms")
ARMS = {"draft":("stripe",("stock1",)), "plain":("stripe-plain",("plain",)),
        "best":("stripe",CLEAN)}


def quality(task,text):
    if task=="garden":
        n = len(text.split())
        return dict(ok=100<=n<=150 and "garden@example.org" in text,words=n)
    # Literal example results are separate from review of the implementation.
    cases = set()
    checks = []
    try:
        m = re.fullmatch(r"\x60{3}python[ \t]*\n(.+?)\n\x60{3}",text.strip(),re.S)
        if not m:
            raise ValueError("expected Python block")
        tree = ast.parse(m[1])
        fn, = [n for n in tree.body if isinstance(n,ast.FunctionDef)]
        comments = any(t.type==tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(m[1]).readline))
        if (not comments or fn.name!="low_stock" or not ast.get_docstring(fn)
                or any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in ast.walk(tree))):
            raise ValueError("missing required structure")
        for node in tree.body:
            if not isinstance(node,ast.Assert):
                continue
            expr = node.test
            if not (isinstance(expr,ast.Compare) and len(expr.ops)==1 and isinstance(expr.ops[0],ast.Eq)
                    and isinstance(expr.left,ast.Call) and isinstance(expr.left.func,ast.Name)
                    and expr.left.func.id=="low_stock"):
                raise ValueError("unsupported assertion")
            # Bind literal arguments to the requested interface. Never call generated code.
            kw = {k.arg:ast.literal_eval(k.value) for k in expr.left.keywords}
            if None in kw or len(kw)!=len(expr.left.keywords) or (kw and
                    (fn.args.posonlyargs or [a.arg for a in fn.args.args]!=["counts","limit"])):
                raise ValueError("unexpected keyword arguments")
            signature = inspect.signature(lambda counts,limit: None)
            counts_in,limit = signature.bind(*map(ast.literal_eval,expr.left.args),**kw).args
            if (type(limit) is not int or not isinstance(counts_in,dict)
                    or not all(isinstance(k,str) and type(v) is int and v>=0 for k,v in counts_in.items())):
                raise ValueError("invalid example")
            pairs = [(n,k) for k,n in counts_in.items() if n<limit]
            expected = [k for n,k in sorted(pairs)]
            checks.append(expected==ast.literal_eval(expr.comparators[0]))
            if not counts_in:
                cases.add("empty")
            if limit in counts_in.values():
                cases.add("equal")
            if any(a==b and x>y for (a,x),(b,y) in itertools.combinations(pairs,2)):
                cases.add("tie")
    except (ValueError,TypeError,SyntaxError,RecursionError,tokenize.TokenError,OverflowError):
        return dict(ok=False,examples=checks,coverage=sorted(cases))
    return dict(ok=len(checks)>=3 and all(checks) and len(cases)==3,
                examples=checks,coverage=sorted(cases))


def check(r,tok,h,reviews,*,panel=False):
    m = r["mode"]
    validate_response(r,tok,h,TASKS,patched=m in STRIPE,dispatched=m=="stripe")
    bits = r.get("stripe_bits",[])
    if (bool(bits)!=(m in STRIPE) or sorted(set(bits))!=bits or not set(bits)<={2,3,4,6}
            or (m=="stripe-plain" and counts(r)!=(0,0))):
        raise ValueError("invalid kernel dispatch")
    tiles = r.get("tiles",[])
    if (m in STRIPE)!=(len(tiles)>0) or tiles!=sorted(tiles) or len({b for b,_ in tiles})!=len(tiles):
        raise ValueError("missing or duplicate tiled evidence")
    if tiles:
        routes = {path for _,path in tiles}
        if any(type(v) is not int for t in tiles for v in t) or not all(b in bits for b,_ in tiles):
            raise ValueError("invalid tile path")
        if panel or (2 in routes and "tile_parity" not in h):
            if 2 not in routes or any(path!=(2 if b in (2,4) else 0) for b,path in tiles):
                raise ValueError("missing AVX2 panel dispatch")
        elif (len(routes)!=1 or not routes<={0,1} or
                (h.get("tile_parity") and routes!={h["tile_parity"][-1][1]})):
            raise ValueError("inconsistent tile dispatch")
    if m=="stripe":
        r["audit"] = audit(dict(r,mode="always"))
    elif r.get("rounds") or "decisions" in r or "audit" in r:
        raise ValueError("unexpected trace")
    ready = r["files_ms"]+r["load_s"]*1000
    if (not all(math.isfinite(v) and v>0 for v in (r["files_ms"],r["first_text_s"],r["wall_ms"]))
            or not r["token_ms"][0]<=r["first_text_s"]*1000<=r["total_ms"] or ready+r["total_ms"]>r["wall_ms"]+.001):
        raise ValueError("inconsistent startup clock")
    r["first_id_ms"] = ready+r["token_ms"][0]
    r["first_visible_ms"] = ready+r["first_text_s"]*1000
    r["unassigned_ms"] = max(0,r["wall_ms"]-ready-r["total_ms"])
    r["quality"] = quality(h["task"],r["output"])
    r["correct"] = r["quality"]["ok"] and reviews.get(r["digest"],{}).get("pass") is True


def sustained_lead(a,baselines):
    """First ID beyond the final tie/loss, allowing adversarial startup overhead.

    Use only the common full trace. Do not assume an early stop would have
    generated the same sequence or taken the observed time.
    """
    if not all(equal(a,b) for b in baselines):
        return None
    def stamp(row,i):
        return row["files_ms"]+row["load_s"]*1000+row["token_ms"][i]
    n = a["content_tokens"]
    lead = [min(stamp(b,i) for b in baselines)-stamp(a,i)-a["unassigned_ms"] for i in range(n)]
    wall = min(b["wall_ms"] for b in baselines)-a["wall_ms"]
    last = max((j for j,d in enumerate(lead,1) if d<=0),default=0)
    return dict(from_id=last+1 if last<n and wall>0 else None,
                min_lead_ms=min(min(lead),wall),ahead=sum(d>0 for d in lead),content=n)


def compare(rows,arm):
    candidate,bases = ARMS[arm]
    ref = next(r for r in rows if r["mode"]==candidate and r["repeat"]==0)
    orders = []
    for i in (0,1):
        by = {r["mode"]:r for r in rows if r["repeat"]==i}
        a = by[candidate]
        required = [a]+[by[b] for b in bases]
        fastest = {k:min(bases,key=lambda b:by[b][k]) for k in (*CLOCKS,"first_ms")}
        gains = {k:1-a[k]/by[b][k] for k,b in fastest.items()}
        slack = min(.95*by[fastest[k]][k]-a[k]-(0 if k=="wall_ms" else a["unassigned_ms"])
                    for k in CLOCKS)
        orders.append(dict(fastest=fastest,gains=gains,slack_ms=slack,
                           matched=all(equal(a,x) for x in required),
                           stable=equal(ref,a),work=counts(a)==counts(by[bases[0]]) if len(bases)==1 else None,
                           quality=all(x["eligible"] and x["correct"] for x in required)))
    speed = min(o["gains"][k] for o in orders for k in CLOCKS)
    valid = all(o["matched"] and o["stable"] and o["quality"] and o["work"] is not False for o in orders)
    return dict(orders=orders,win=valid and speed>0,practical=valid and speed>=.05,
                robust=valid and all(o["slack_ms"]>=0 for o in orders))


def process(groups,tok,reviews,*,local=False,panel=False):
    sequence = panel_trial.sequence if panel else order
    arms = ("draft",) if panel else ARMS
    groups = deepcopy(groups)
    seen,jobs,keys,runs = set(),set(),set(),set()
    for g in groups:
        h,rows = g["host"],g["rows"]
        size,task = h["size"],h["task"]
        key = (h.get("run"),size,task)
        if (size not in RAM or task not in TASKS or key in keys or not h["processor"]
                or h["arch"].lower() not in ("x86_64","amd64") or not 1<=h["threads"]<=8
                or h["model_sha256"]!=MODELS_GGUF[size][-1] or set(h["builds"])!={"upstream","metered"}
                or len(set(h["builds"].values()))!=2
                or not all(re.fullmatch("[0-9a-f]{64}",v) for v in h["builds"].values())):
            raise ValueError("unexpected host")
        keys.add(key)
        if not local:
            quota,period = h["cpu"]
            if (h["system"]!="Linux" or h["threads"]!=2 or period<=0 or quota!=2*period
                    or h["swap"] or h["memory"]!=RAM[size]<<30 or not 0<h["peak_bytes"]<=h["memory"]
                    or h["job"] in jobs or h["job"]<=0 or h["run"]<=0
                    or any(h[k]!=v for k,v in h["builds"].items())
                    or any(h[k]!=[2,3,4,6]*2 for k in ("parity_bits","stripe_parity"))):
                raise ValueError("unexpected resources or parity evidence")
            if panel and (h.get("isa")!="avx2" or not math.isfinite(h["precondition_s"]) or h["precondition_s"]<=0):
                raise ValueError("missing AVX2 build or cache read")
            if not panel and ("isa" in h or "precondition_s" in h):
                raise ValueError("mixed experiments")
            parity = h["tile_parity"]
            if (not parity or parity[-1][1] not in (0,1) or
                    parity!=[[bit,flag] for flag in (0,parity[-1][1]) for bit in (2,3,4,6)]):
                raise ValueError("missing reference tile check")
            jobs.add(h["job"])
            runs.add(h["run"])
        if [(r["repeat"],r["mode"]) for r in rows]!=[(i,m) for i in (0,1) for m in sequence(size,task,i)]:
            raise ValueError("missing or reordered trial")
        for r in rows:
            check(r,tok,h,reviews,panel=panel)
            seen.add(r["digest"])
        g["results"] = {arm:compare(rows,arm) for arm in arms}
        for arm in arms:
            candidate,bases=ARMS[arm]
            for i,o in enumerate(g["results"][arm]["orders"]):
                by={r["mode"]:r for r in rows if r["repeat"]==i}
                o["lead"]=sustained_lead(by[candidate],[by[b] for b in bases])
    if ((local and len(groups)!=1) or (not local and
            (keys!=set(itertools.product(runs,RAM,TASKS)) or len(runs)!=(1 if panel else 2) or seen!=set(reviews)))):
        raise ValueError("missing tasks, mixed runs or incomplete reviews")
    used = {k:reviews[k] for k in sorted(seen & reviews.keys())}
    if any(type(r["pass"]) is not bool or not r["note"].strip() for r in used.values()):
        raise ValueError("invalid review")
    groups.sort(key=lambda g:(g["host"].get("run",0),g["host"]["size"],list(TASKS).index(g["host"]["task"])))
    return dict(panel=panel,studies=groups,prompts=TASKS,reviews=used,local=local,draft_sha256=GGUF[1][-1])


def repeat_check(studies):
    """Describe repeated wins without assuming identical generations across CPUs."""
    result = {}
    for size,task in itertools.product(RAM,TASKS):
        groups = [g for g in studies if (g["host"]["size"],g["host"]["task"])==(size,task)]
        if len(groups)!=2:
            raise ValueError("expected two jobs per task")
        for arm,(mode,_) in ARMS.items():
            rows = [r for g in groups for r in g["rows"] if r["mode"]==mode]
            result.setdefault(arm,[]).append(dict(size=size,task=task,
                repeat_win=all(g["results"][arm]["win"] for g in groups),
                identical_across_hosts=all(equal(rows[0],r) for r in rows[1:])))
    return result


def summary(studies):
    def aggregate(groups,arm):
        scores = [g["results"][arm] for g in groups]
        orders = [o for s in scores for o in s["orders"]]
        return dict(tasks=len(groups),wins=sum(s["win"] for s in scores),
                    practical=sum(s["practical"] for s in scores),robust=sum(s["robust"] for s in scores),
                    trials=len(orders),matched=sum(o["matched"] for o in orders),
                    work=sum(o["work"] is True for o in orders) if arm!="best" else None,
                    clocks={k:dict(faster=sum(o["gains"][k]>0 for o in orders),
                                   median=median(o["gains"][k] for o in orders))
                            for k in (*CLOCKS,"first_ms")})
    return {size:{a:aggregate(group,a) for a in studies[0]["results"]}
            for size in [*sorted({g["host"]["size"] for g in studies}),"overall"]
            if (group:=[g for g in studies if size=="overall" or size==g["host"]["size"]])}


def parse(path,run):
    g = trial_log(path,run)
    checks = re.findall(r"(?m)^(?:\S+Z )?STRIPETEST q(\d+) 2048 exact outputs$",path.read_text())
    g["host"]["stripe_parity"] = list(map(int,checks))
    g["host"]["tile_parity"] = [[int(b),int(v)] for b,v in re.findall(
        r"(?m)^(?:\S+Z )?TILETEST q(\d+) 128 slabs exact vnni=(\d)$",path.read_text())]
    content = path.read_text()
    flags = re.findall(r"(?m)^(?:\S+Z )?PANELBUILD avx2 fma f16c$",content)
    seconds = re.findall(r"(?m)^(?:\S+Z )?PRECONDITION (\S+)$",content)
    if flags or seconds:
        if len(flags)!=1 or len(seconds)!=1:
            raise ValueError("expected AVX2 build and one cache read")
        g["host"].update(isa="avx2",precondition_s=float(seconds[0]))
    return g


def remote(source):
    from types import SimpleNamespace
    groups = []
    for g in source["studies"]:
        h = g["host"]
        job = str(int(h["job"]))
        url = "repos/rudycelekli/pagemoe/actions/jobs/"+job
        meta = json.loads(subprocess.check_output(["gh","api",url]))
        revision = ("be5f8df3e084ba93a91e19ca56e9711a992b55a3" if source["panel"] else
                    "68a8b2b3eb44a72dbdc8ac4ecf2840b15465c320")
        if meta["run_id"]!=h["run"] or meta["conclusion"]!="success" or meta["head_sha"]!=revision:
            raise ValueError("unexpected job provenance")
        log = subprocess.check_output(["gh","api",url+"/logs"]).decode().replace("\r\n","\n")
        groups.append(parse(SimpleNamespace(stem=job,name=job,read_text=lambda:log),h["run"]))
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,default=Path(".cache/gguf/tokenizer.json"))
    p.add_argument("--data",type=Path)
    p.add_argument("--panel",action="store_true",help="AVX2 follow-up with two arms")
    p.add_argument("--report",type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--logs",type=Path)
    group.add_argument("--local",type=Path)
    group.add_argument("--verify-jobs",action="store_true")
    args = p.parse_args()
    if args.data is None:
        args.data = DOCS/("panel.json" if args.panel else "stripe.json")
    verify(args.tokenizer,*MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.logs:
        groups = [parse(f,int(f.parent.name)) for f in args.logs.glob("[0-9]*/[0-9]*.log")]
        data = process(groups,tok,json.loads((args.logs/"reviews.json").read_text()),panel=args.panel)
        args.data.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
    elif args.local:
        rev = json.loads(args.data.read_text())["reviews"] if args.data.exists() else {}
        modes = panel_trial.MODES if args.panel else MODES
        data = process([read_local(args.local,modes=modes)],tok,rev,local=True,panel=args.panel)
    else:
        source = json.loads(args.data.read_text())
        data = process(remote(source) if args.verify_jobs else source["studies"],tok,source["reviews"],panel=args.panel)
        if data!=source:
            raise ValueError("stale inputs or scores")
    if args.report:
        with args.report.open("x",encoding="utf-8") as f:
            f.write(standalone(data,name="stripe"))
    result = summary(data["studies"])
    if not data["local"] and not args.panel:
        result["replication"] = repeat_check(data["studies"])
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
