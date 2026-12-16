"""Separate post-failure diagnostic. Never feeds the primary scorecard."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from tokenizers import Tokenizer
from pagemoe.adapters import MODELS
from pagemoe.gguf import verify
from research.cpu_dashboard import DOCS
from research.ledger_report import equal
from research.relay_alignment import MODES,order
from research.relay_report import CLOCKS,check_host,checked,from_log,remote

RUN=49671287267
JOBS={RUN:"cdd36a08b70dfd1451f80abc8a5fb116b2e31a86"}


def divergence(a,b):
    if equal(a,b):
        return None
    return next((i for i,(x,y) in enumerate(zip(a["ids"],b["ids"]),1) if x!=y),
                min(len(a["ids"]),len(b["ids"]))+1)


def compare(rows):
    if len(rows)!=2*len(MODES):
        raise ValueError("incomplete diagnostic")
    result=[]
    for i in (0,1):
        by={r["mode"]:r for r in rows if r["repeat"]==i}
        a=by["relay-aligned"]
        b=by["stripe"]
        def positions(r):
            return [(e[0],e[4],rr[2]) for e,rr in zip(r["decisions"],r["rounds"])]
        upstream=[by["plain"],by["stock1"]]
        result.append(dict(
            divergence={k:divergence(a,r) for k,r in by.items() if r!=a},
            same_proposals=positions(a)==positions(b),
            faster_than_stripe={k:a[k]<b[k] for k in CLOCKS},
            second_gap_ms={k:r["token_ms"][1]-r["token_ms"][0] for k,r in by.items()},
            strict=all(a[k]<r[k] for r in upstream for k in CLOCKS) and
                   all(equal(a,r) and r["eligible"] and r["correct"] for r in [a,*upstream])))
    a,b=[r for r in rows if r["mode"]=="relay-aligned"]
    return dict(orders=result,strict=equal(a,b) and all(x["strict"] for x in result))


def process(source,tok,reviews,*,partial=False):
    g=deepcopy(source)
    h,rows=g["host"],g["rows"]
    check_host(h,False,runs=JOBS)
    if (h["size"]!="14B" or h["task"]!="trail" or not 0<h["precheck_s"]<3600 or
            [(x["mode"],x["repeat"]) for x in rows]!=[(m,i) for i in (0,1) for m in order("14B","trail",i)]):
        raise ValueError("wrong machine or order")
    used={}
    for r in rows:
        checked(r,h,tok,reviews)
        rev=reviews.get(r["digest"])
        if rev and type(rev["pass"]) is bool and rev["note"].strip():
            used[r["digest"]]=rev
        elif not partial:
            raise ValueError("missing diagnostic review")
    return dict(study=g,reviews=used,result=compare(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log",type=Path)
    p.add_argument("--reviews",type=Path)
    p.add_argument("--verify-jobs",action="store_true")
    p.add_argument("--tokenizer",type=Path,default=Path(".cache/gguf/tokenizer.json"))
    a=p.parse_args()
    verify(a.tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(a.tokenizer))
    path=DOCS/"relay-alignment.json"
    if a.log:
        data=process(from_log(a.log,RUN),tok,json.loads(a.reviews.read_text()))
        path.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    else:
        saved=json.loads(path.read_text())
        g=saved["study"]
        if a.verify_jobs:
            g,=remote([g],runs=JOBS)
        data=process(g,tok,saved["reviews"])
        if data!=saved:
            raise ValueError("stale diagnostic")
    print(json.dumps(data["result"],indent=2))


if __name__=="__main__":
    main()
