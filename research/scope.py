"""Exhaustive counterfactual substitution replay. No model calls or latency predictions."""
import argparse
from itertools import product
import json
from pathlib import Path

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import verify
from pagemoe.lookup import repair
from research.repairs import CASES, prompt, reference


def replay(source, target, width, learn):
    """Start with one prefill token. Verify guesses up to rejection and take the bonus (possibly EOS)."""
    if not target or width < 1:
        raise ValueError("expected a nonempty transcript and positive width")
    emitted = passes = 1
    positions = 0
    # A pass starts from the last emitted token, so a transcript of n visible
    # tokens needs n predictions after prefill, including the EOS prediction.
    while True:
        draft = repair(source, target[:emitted], width-1, learn)
        positions += 1+len(draft)
        accepted = 0
        for guess, truth in zip(draft, target[emitted:]):
            if guess != truth:
                break
            accepted += 1
        emitted += 1+accepted
        if emitted > len(target):
            return [passes, positions]
        passes += 1


def sweep(tok, task):
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids
    source = ids(MODELS["qwen3"].chat(prompt(task)))
    old, new = ids(CASES[task][0]), ids(reference(task))
    diff = [i for i, (x, y) in enumerate(zip(old, new)) if x != y]
    if len(old) != len(new) or len(diff) != 8 or len({(old[i], new[i]) for i in diff}) != 1:
        raise ValueError("test requires eight occurrences of one single-token substitution")
    rows = []
    for bits in product((0, 1), repeat=len(diff)):
        target = old.copy()
        for i, change in zip(diff, bits):
            if change:
                target[i] = new[i]
        for width in (8, 16, 32, 49):
            rows.append(dict(mask="".join(map(str,bits)), width=width,
                             align=replay(source, target, width, False),
                             repair=replay(source, target, width, True)))
    return dict(positions=diff, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify(args.tokenizer, *MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    data = {k:sweep(tok,k) for k in ("visitor", "meeting")}
    args.out.write_text(json.dumps(dict(simulated=True, tasks=data), separators=(",", ":"))+"\n")
    for k, group in data.items():
        for width in (8,16,32,49):
            rows = [r for r in group["rows"] if r["width"] == width]
            delta = [r["align"][0]-r["repair"][0] for r in rows]
            print(k, width, "better/equal/worse", sum(d>0 for d in delta), delta.count(0),
                  sum(d<0 for d in delta), "range", min(delta), max(delta),
                  "all changed", rows[-1]["align"], rows[-1]["repair"])


if __name__ == "__main__":
    main()
