"""Recover censored draft labels using the small model only, off the critical path."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.qwen import Decoder
from research.breakeven import curve
from research.frontier import bounds


def teacher(draft, row):
    inputs, output = row["input_ids"], row["ids"]
    if draft.ids(row["prompt"]) != inputs or not output or len(inputs)+len(output) > 1024:
        raise ValueError("expected matching tokenizer and a short nonempty continuation")
    kv = draft.allocate(len(inputs)+len(output))
    scores = []
    for start in range(0, len(inputs), draft.tile):
        chunk = inputs[start:start+draft.tile]
        logits = draft._chunk(chunk, start, kv, start+len(chunk)==len(inputs))
    for i, truth in enumerate(output):
        if i:
            logits = draft.step(output[i-1], len(inputs)+i-1, kv, True)
        guess = int(logits.argmax())
        scores.append(dict(guess=guess, target=truth, eos=guess in draft.spec.eos,
                           probability=float(1/np.exp(logits-logits[guess]).sum())))
    # The first output came from prefill. Fuse tests it separately.
    mask = "".join("+" if r["guess"] == r["target"] else "-" for r in scores[1:])
    return dict(mask=mask, decisions=scores, first_match=scores[0]["guess"]==output[0],
                scans={str(d): bounds(mask, d)[0] for d in range(8)}, break_even=curve(mask))


def replay(root, rows):
    draft = Decoder(root, MODELS["qwen3"], tile=32, window_mib=4)
    try:
        return dict(draft=draft.spec.revision, machine=platform.machine(), system=platform.system(),
                    tasks={r["task"]: teacher(draft, r) for r in rows})
    finally:
        draft.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("draft", type=Path)
    p.add_argument("--source", type=Path, default=Path("docs/fusion.json"))
    args = p.parse_args()
    rows = json.loads(args.source.read_text())["rows"]
    print(json.dumps(replay(args.draft, [r for r in rows if not r["fuse"]]), indent=2, allow_nan=False))
