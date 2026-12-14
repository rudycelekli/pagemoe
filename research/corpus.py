"""Offline verification-work comparison on the CodeXGLUE medium test split."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import verify
from pagemoe.lookup import propose
from research.scope import replay

REV = "ac74a62802a0dd159b3258c78a2df8ad36cdf2b9"
URL = f"https://raw.githubusercontent.com/microsoft/CodeXGLUE/{REV}/Code-Code/code-refinement/data/medium/"
FILES = {
    "buggy": (2014594, "7c231e3f95ea8279e64139b3e3efc12e32bbbe87"),
    "fixed": (1970531, "cf2ffee0b5eeab124d286b196a9779c9aadaa030"),
}


def fetch(key, base=URL, files=FILES):
    size, digest = files[key]
    with urllib.request.urlopen(base+"test.buggy-fixed."+key, timeout=90) as src:
        data = src.read(size+1)
    if len(data)!=size or hashlib.sha1(f"blob {size}\0".encode()+data).hexdigest()!=digest:
        raise ValueError("unexpected CodeXGLUE Git blob")
    return data.decode().splitlines()


def lookup(source, target):
    cursor, passes, positions = 1, 0, 0
    while cursor <= len(target):
        draft = propose(source+target[:cursor], 31)
        passes += 1
        positions += len(draft)+1
        for guess in draft:
            if cursor == len(target) or target[cursor] != guess:
                break
            cursor += 1
        cursor += 1
    return [passes, positions]


def compare(rows, base):
    deltas = [r[base][0]-r["repair"][0] for r in rows]
    return dict(wins=sum(x>0 for x in deltas), ties=deltas.count(0),
                losses=sum(x<0 for x in deltas), saved=sum(deltas))


def summarize(rows):
    return dict(n=len(rows), passes={m:sum(r[m][0] for r in rows) for m in ("lookup","align","repair")},
                positions={m:sum(r[m][1] for r in rows) for m in ("lookup","align","repair")},
                vs_lookup=compare(rows,"lookup"), vs_align=compare(rows,"align"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    a=p.parse_args()
    verify(a.tokenizer,*MODELS["qwen3"].tokenizer)
    tok=Tokenizer.from_file(str(a.tokenizer))
    old,new=fetch("buggy"),fetch("fixed")
    if len(old)!=len(new):
        raise ValueError("unpaired test set")
    rows=[]
    for n,(x,y) in enumerate(zip(old,new),1):
        prompt=MODELS["qwen3"].chat("Return only the corrected Java method.\n\n"+x)
        source=tok.encode(prompt,add_special_tokens=False).ids
        target=tok.encode(y,add_special_tokens=False).ids
        rows.append(dict(line=n, prompt=len(source), length=len(target),
                         lookup=lookup(source,target), align=replay(source,target,32,False),
                         repair=replay(source,target,32,True)))
        if n%500==0:
            print(n,flush=True)
    data=dict(simulated=True, revision=REV, all=summarize(rows),
              sustained=summarize([r for r in rows if 128<=r["length"]<=512]))
    print(data,flush=True)
    a.output.write_text(json.dumps(dict(data, rows=rows),separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
