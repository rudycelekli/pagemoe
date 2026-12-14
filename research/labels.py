"""Ablate label visibility on CodeXGLUE references. No model execution."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.device import WIDTHS, prices
from pagemoe.gguf import verify
from pagemoe.horizon import PRIORS, proposal
from research import corpus
from research.device_replay import match, simulate, frontier
from research.guarded import SMALL

VALID = {
    "buggy": (2028309, "63920804021599530a0985dfc80b91bc030855b9"),
    "fixed": (1979872, "5f9520c8c2e2e0e138579fe054560aa53d580467"),
}
FEEDBACK = ("all", "decisions", "issued", "frozen")
COLUMNS = (*FEEDBACK, "plain", "cap1", "cap2", "cap4", "cap8", "oracle")


def valid(key):
    size, sha = VALID[key]
    with urllib.request.urlopen(corpus.URL+"valid.buggy-fixed."+key,timeout=90) as src:
        data = src.read(size+1)
    if len(data)!=size or hashlib.sha1(f"blob {size}\0".encode()+data).hexdigest()!=sha:
        raise ValueError("incorrect validation split")
    return data.decode().splitlines()


def records(tok, counts):
    prior = set(corpus.fetch("buggy"))
    prior.update(corpus.fetch("buggy",corpus.URL.replace("/medium/","/small/"),SMALL))
    seen = set()
    model = MODELS["qwen3"]
    old,new = valid("buggy"),valid("fixed")
    if len(old)!=len(new):
        raise ValueError("unpaired validation source")
    for line,(x,y) in enumerate(zip(old,new),1):
        counts["total"] += 1
        if x in prior:
            counts["overlap"] += 1
            continue
        if x in seen:
            counts["duplicate"] += 1
            continue
        seen.add(x)
        source = tok.encode(model.chat("Return only the corrected Java method.\n\n"+x),
                            add_special_tokens=False).ids
        target = tok.encode(y,add_special_tokens=False).ids
        if not 128<=len(target)<=511:
            counts["length"] += 1
            continue
        if len(source)+len(target)+1>1536:
            counts["context"] += 1
            continue
        counts["retained"] += 1
        yield line,source,target+[model.eos[-1]]


def prepare(source,target):
    # Outcomes are precomputed. Online decisions may access them only after
    # the corresponding committed tokens have arrived.
    events = [None]
    for n in range(1,len(target)):
        group,guess = proposal(source+target[:n],len(source),MODELS["qwen3"].eos)
        events.append((group,len(guess),match(guess,target,n)))
    return events


def schedule(events,cost,feedback):
    if feedback not in FEEDBACK:
        raise ValueError("unknown visibility")
    # Store selected visibility per origin. A label at depth j can first
    # affect a decision j tokens after its origin.
    visible = [0]*len(events)
    hits = [[0]*9 for _ in range(4)]
    seen = [[0]*9 for _ in range(4)]
    spent,previous,n = 0,0,1
    while n<len(events):
        if feedback!="frozen":
            for pos in range(previous+1,n+1):
                for start in range(max(1,pos-8),pos):
                    j = pos-start
                    if visible[start]>=j:
                        g,_,matched = events[start]
                        seen[g][j] += 1
                        hits[g][j] += matched>=j
                if feedback=="all":
                    visible[pos] = events[pos][1]
        g,count,_ = events[n]
        best,progress,best_progress = 0,10000,10000
        for a in range(1,5):
            if WIDTHS[a]>min(count,511-n):
                break
            for j in range(WIDTHS[a-1]+1,WIDTHS[a]+1):
                progress += (8*PRIORS[g][j-1]+10000*hits[g][j])//(8+seen[g][j])
            if (spent+cost[a]<=(n+4)*cost[0] and cost[a]*1000000<98*cost[0]*progress
                    and cost[a]*best_progress<cost[best]*progress):
                best,best_progress = a,progress
        if feedback=="decisions":
            visible[n] = count
        elif feedback=="issued":
            visible[n] = WIDTHS[best]
        spent += cost[best]
        previous,n = n,n+1+min(events[n][2],WIDTHS[best])
        if spent>(n+3)*cost[0]:
            raise ValueError("calibrated budget exceeded")
    return spent


def score(events,cost):
    totals = [schedule(events,cost,mode) for mode in FEEDBACK]
    dp = [0]*(len(events)+1)
    for n in range(len(events)-1,0,-1):
        _,count,matched = events[n]
        dp[n] = min(t+dp[n+1+min(w,matched)] for t,w in zip(cost,WIDTHS)
                    if w<=min(count,511-n))
    for last in range(5):
        n,paid = 1,0
        while n<len(events):
            _,count,matched = events[n]
            a = last
            while WIDTHS[a]>min(count,511-n):
                a -= 1
            paid += cost[a]
            n += 1+min(matched,WIDTHS[a])
        totals.append(paid)
    if dp[1]>min(totals):
        raise ValueError("oracle violation")
    return totals+[dp[1]]


def summary(rows,profiles):
    # Each row contains a line number, reference length, then a score vector per VM.
    values = np.array([r[2:] for r in rows],dtype=np.int64)
    if values.shape!=(len(rows),len(profiles),len(COLUMNS)) or np.min(values)<=0:
        raise ValueError("invalid measurements")
    def describe(x):
        return dict(mean_pct=float(np.mean(x)),better=int(np.sum(x>0)),
                    tied=int(np.sum(x==0)),worse=int(np.sum(x<0)))
    def contrast(base):
        return 100*(base-values[:,:,0])/base
    paired = contrast(values[:,:,2])
    by_input = paired.mean(axis=1)
    rng = np.random.default_rng(1432)
    draws = rng.choice(by_input,size=(2000,len(by_input))).mean(axis=1)
    interval = np.percentile(draws,[2.5,97.5]).tolist()
    caps = values[:,:,4:9].sum(axis=0).argmin(axis=1)+4
    baseline = values[:,np.arange(len(profiles)),caps]
    return dict(primary=dict(**describe(by_input),interval=interval,positive=interval[0]>0),
                by_profile=[describe(column) for column in paired.T],
                secondary={**{name:describe(contrast(values[:,:,i]).mean(axis=1))
                              for i,name in enumerate(COLUMNS) if i not in (0,2)},
                           "best_fixed":describe(contrast(baseline).mean(axis=1))},
                best_fixed=[COLUMNS[i] for i in caps])


def tables(db):
    profiles=[]
    for s in db["studies"]:
        h,cal=s["host"],s["calibration"]
        if h["size"]=="4B" or len(cal["prices_us"])!=5:
            continue
        cost=prices(cal["probe"])
        if cost!=cal["prices_us"]:
            raise ValueError("incorrect profile")
        profiles.append(dict(job=h["job"],size=h["size"],task=h["task"],prices_us=cost))
    if len(profiles)!=8 or len({p["job"] for p in profiles})!=8:
        raise ValueError("need eight original profiles")
    return sorted(profiles,key=lambda p:(p["size"],p["task"]))


def run(tok,profiles):
    counts=Counter()
    rows=[]
    for line,src,target in records(tok,counts):
        events=prepare(src,target)
        row=[line,len(target)-1]
        for p in profiles:
            cost=p["prices_us"]
            result=score(events,cost)
            if len(rows)%100==0:
                if (result[0]!=simulate(src,target,cost,shadow=True) or
                        result[2]!=simulate(src,target,cost,shadow=False) or
                        result[-1]!=frontier(src,target,cost)[0]):
                    raise ValueError("independent replay failed")
            row.append(result)
        rows.append(row)
        if len(rows)%250==0:
            print(len(rows),flush=True)
    return dict(simulated=True,revision=corpus.REV,counts=counts,profiles=profiles,
                columns=COLUMNS,results=summary(rows,profiles),rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--profiles",type=Path,default=Path("docs/device.json"))
    a=p.parse_args()
    verify(a.tokenizer,*MODELS["qwen3"].tokenizer)
    result=run(Tokenizer.from_file(str(a.tokenizer)),tables(json.loads(a.profiles.read_text())))
    with a.output.open("x") as f:
        f.write(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
    print(result["counts"],result["results"])


if __name__=="__main__":
    main()
