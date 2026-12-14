"""JFLEG reference replay. Publish only counts and indices. No model call."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import verify
from pagemoe.guard import PassGuard
from pagemoe.lookup import propose, repair
from pagemoe.meter import Meter

REV = "ee06ff806a208aba815ac45313f4e750a48330a5"
FILES = {
    "src": (72684, "0e6b3ae7d5a2e7f673ee2b947b5fc65849a0b7ad"),
    "ref0": (73090, "5c3d5b022c71b99beaf22b6db754c6e61935c0ce"),
    "ref1": (73325, "178d42c6f8214e4ff461ab5246ba0f28d9f32be5"),
    "ref2": (73018, "b8b6d7311daad3e252a9722f375bb91d66477e19"),
    "ref3": (73365, "2de73d34d43b329e4e6f3491469fdbb501a48119"),
}
MODES = ("greedy", "guarded", "uncapped", "metered")


def fetch(key):
    size, digest = FILES[key]
    url = f"https://raw.githubusercontent.com/keisks/jfleg/{REV}/test/test.{key}"
    with urllib.request.urlopen(url, timeout=60) as src:
        data = src.read(size+1)
    if len(data) != size or hashlib.sha1(f"blob {size}\0".encode()+data).hexdigest() != digest:
        raise ValueError("incorrect test file")
    return data.decode().splitlines()


def replay(source, target, mode):
    """target includes terminal event. First ID from prefill, one correction/bonus per pass."""
    if not target or mode not in MODES:
        raise ValueError("missing transcript or unknown method")
    n, calls, positions, worst, drafts = 1, 0, 0, 0, 0
    guard = PassGuard(lambda prefix, k: propose(source+prefix, k), 32, 512, extra=8)
    meter = Meter()
    while n < len(target):
        prefix = target[:n]
        if mode == "guarded":
            guess = guard.choose(prefix, repair(source, prefix, 31))
        elif mode == "greedy":
            guess = []
        else:
            cap = meter.allowance(n) if mode == "metered" else 16
            guess = repair(source, prefix, cap, min_score=8)
            if mode == "metered":
                meter.issue(n, len(guess))
        drafts += bool(guess)
        calls += 1
        positions += 1+len(guess)
        for g, t in zip(guess, target[n:]):
            if g != t or t == -1:
                break
            n += 1
        n += 1
        worst = max(worst, calls+2*positions-3*(n-1))
        if mode == "metered" and worst > 8:
            raise ValueError("work bound violated")
    return [calls, positions, worst, drafts]


def summary(rows):
    result = {}
    for m in MODES:
        calls, positions, worst, drafts = zip(*(r[m] for r in rows))
        deltas = [r[m][0]+2*r[m][1]-3*r["length"] for r in rows]
        result[m] = dict(calls=sum(calls), positions=sum(positions), cost=sum(calls)+2*sum(positions),
                         worst=max(worst), violations=sum(w>8 for w in worst), abstain=drafts.count(0),
                         wins=sum(d<0 for d in deltas), ties=deltas.count(0), losses=sum(d>0 for d in deltas))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify(args.tokenizer, *MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    inputs = fetch("src")
    rows = []
    for ref in range(4):
        references = fetch(f"ref{ref}")
        if len(inputs) != len(references):
            raise ValueError("unpaired JFLEG split")
        for i, (x, y) in enumerate(zip(inputs, references), 1):
            prompt = MODELS["qwen3"].chat("Correct this sentence. Return only the corrected text.\n\n"+x)
            source = tok.encode(prompt, add_special_tokens=False).ids
            target = tok.encode(y, add_special_tokens=False).ids+[-1]
            if len(target)>512:
                raise ValueError("transcript exceeds horizon")
            row = dict(line=i, ref=ref, length=len(target)-1)
            for mode in MODES:
                row[mode] = replay(source, target, mode)
            rows.append(row)
    report = dict(revision=REV, simulated=True, sentences=len(inputs),
                  summaries=summary(rows), rows=rows)
    args.out.write_text(json.dumps(report, separators=(",", ":"))+"\n")
    print(len(inputs), len(rows), report["summaries"])


if __name__ == "__main__":
    main()
