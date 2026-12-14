"""Prospective replay of a pathwise guard on a separate public split."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import verify
from pagemoe.guard import PassGuard
from pagemoe.lookup import propose, repair
from research import corpus
from research.scope import replay

SMALL = {
    "buggy": (809941, "fac9797d2c0550c7503f892f3df84fd651d89669"),
    "fixed": (739739, "92be93c053da4ae97e96ebd09f148b703166df72"),
}


def guarded(source, target, width=32, extra=None):
    guard = PassGuard(lambda prefix, k: propose(source+prefix, k), width, len(target)+width+1, extra)
    n, positions = 1, 0
    while n <= len(target):
        prefix = target[:n]
        guess = guard.choose(prefix, repair(source, prefix, width-1))
        positions += len(guess)+1
        for g, t in zip(guess,target[n:]):
            if g != t:
                break
            n += 1
        n += 1
    return [guard.actual, positions]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify(args.tokenizer,*MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    data = dict(simulated=True, revision=corpus.REV)
    for split, files in (("small",SMALL), ("medium",corpus.FILES)):
        base = corpus.URL.replace("/medium/", "/"+split+"/")
        before, after = (corpus.fetch(key, base, files) for key in ("buggy","fixed"))
        if len(before) != len(after):
            raise ValueError("unpaired records")
        rows = []
        for i,(x,y) in enumerate(zip(before,after),1):
            prompt=MODELS["qwen3"].chat("Return only the corrected Java method.\n\n"+x)
            source=tok.encode(prompt,add_special_tokens=False).ids
            target=tok.encode(y,add_special_tokens=False).ids
            rows.append(dict(line=i, length=len(target), lookup=corpus.lookup(source,target),
                             repair=replay(source,target,32,True), guarded=guarded(source,target),
                             bounded=guarded(source,target,extra=8)))
        print(split,len(rows),flush=True)
        data[split]=rows
    args.out.write_text(json.dumps(data,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
