"""Matched, alternating CPU runs on public synthetic questions. No private inputs."""

import argparse
import json
import platform
import resource
import sys
import time

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.batch import batch, verify
from pagemoe.qwen import Decoder

DOCUMENT = (
    "Use only the note. Answer with one word.\n"
    "Note: Mira takes the blue train to Paris on Monday. She carries a red bag."
)
QUESTIONS = ["Where is Mira going?", "What color is her bag?", "Which day does she travel?"]
ANSWERS = ["Paris", "red", "Monday"]


def measure(model, rounds=2, count=8):
    prompts = [f"{DOCUMENT}\n\nQuestion: {q}" for q in QUESTIONS]
    list(model.generate("Hi", 2))
    rows = []
    for r in range(rounds):
        pair = {}
        for reuse in ([False, True] if r % 2 == 0 else [True, False]):
            label = "shared" if reuse else "independent"
            pair[label] = batch(model, prompts, count, reuse)
            print(model.spec.name, r, label, round(pair[label]["elapsed_ms"]), flush=True, file=sys.stderr)
        verify(pair["independent"], pair["shared"])
        if rows:
            verify(rows[0]["independent"], pair["independent"])
        rows.append(pair)
    return dict(document=DOCUMENT, questions=QUESTIONS, expected=ANSWERS, limit=count, trials=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fetch", action="store_true")
    src.add_argument("--directory")
    a = p.parse_args()
    spec = MODELS[a.model]
    t = time.perf_counter()
    m = Decoder(a.directory, spec, tile=0)  # Keep the historical prefix baseline.
    load = time.perf_counter() - t
    report = measure(m)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(
        model=spec.name, key=a.model, revision=spec.revision, checkpoint=spec.files,
        system=platform.system(), architecture=platform.machine(), python=platform.python_version(),
        numpy=np.__version__, source="fetch" if a.fetch else "local", load_seconds=load,
        peak_rss_bytes=peak * (1 if sys.platform == "darwin" else 1024), **report,
    ), indent=2))


if __name__ == "__main__":
    main()
