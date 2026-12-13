"""Paired, local comparison of the original packed kernel and tiled prompt processing."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np

from .adapters import MODELS
from .bench import trial
from .qwen import Decoder

PROMPTS = [
    "Write a Python function to add two numbers.",
    "A small library has a reading room and a garden. It opens at nine and closes at six. "
    "Write a short story about the last visitor of the day.",
]


def compare(model, rounds, count):
    reference = {}
    samples = []
    for tile in (0, 8):
        model.tile = tile
        trial(model, "Hi", 2)
    for r in range(rounds):
        for i, prompt in enumerate(PROMPTS):
            tokens = len(model.ids(prompt))
            for tile in ((0, 8) if (r + i) % 2 == 0 else (8, 0)):
                model.tile = tile
                row = trial(model, prompt, count)
                if len(row["ids"]) < 2 or reference.setdefault(i, row["ids"]) != row["ids"]:
                    raise ValueError(f"insufficient or mismatched output for prompt {i}")
                samples.append(dict(tile=tile, prompt=i, round=r, prompt_tokens=tokens, **row))
                print(f"{model.spec.name} · {i}/{r} · tile {tile} · "
                      f"{row['first_ms']:.0f} ms · {row['decode_tps']:.1f} tok/s",
                      file=sys.stderr, flush=True)
    medians = {
        label: {
            field: statistics.median(row[field] for row in samples if row["tile"] == width)
            for field in ("first_ms", "decode_tps", "total_ms", "p95_gap_ms")
        }
        for width, label in ((0, "original"), (8, "tiled"))
    }
    return dict(model=model.spec.name, revision=model.spec.revision, medians=medians, trials=samples,
                replay=replay_text(model.tokenizer, [reference[i] for i in range(len(PROMPTS))]))


def replay_text(tokenizer, outputs):
    # Preserve whole decoded prefixes so merged Unicode bytes render correctly.
    return [[tokenizer.decode(ids[:i]) for i in range(1, len(ids) + 1)] for ids in outputs]


def fingerprint():
    from . import _cpu
    import tokenizers

    h = hashlib.sha256(tokenizers.__version__.encode())
    for path in [Path(__file__).with_name(name) for name in
                 ("prefill.py", "bench.py", "qwen.py", "adapters.py", "core.py")] + [Path(_cpu.__file__)]:
        h.update(path.read_bytes())
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checkpoint(folder, key, settings, run):
    """Save completed models atomically. Never overwrite a different experiment."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (key + ".json")
    signature = digest([settings, key, MODELS[key].revision, fingerprint()])
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["signature"] != signature or digest(saved["report"]) != saved["digest"]:
            raise ValueError(f"stale or corrupt {path}, choose a fresh --resume directory")
        print(f"Reusing completed {key}", file=sys.stderr)
        return saved["report"]
    report = run()
    record = dict(signature=signature, report=report, digest=digest(report))
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        pending.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--cache", type=Path, default=Path(".cache"),
                        help="read existing verified CACHE/MODEL directories offline")
    parser.add_argument("--resume", type=Path, help="save and reuse completed models in this directory")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=12)
    args = parser.parse_args()
    if args.rounds < 1 or not 2 <= args.tokens <= 900:
        parser.error("use positive rounds and 2–900 output tokens")
    settings = dict(
        system=platform.system(), architecture=platform.machine(),
        python=platform.python_version(), numpy=np.__version__, prompts=PROMPTS,
        rounds=args.rounds, limit=args.tokens,
    )
    reports = {}
    for key in dict.fromkeys(args.models):
        def run():
            return compare(Decoder(args.cache / key, MODELS[key]), args.rounds, args.tokens)
        reports[key] = checkpoint(args.resume, key, settings, run) if args.resume else run()
    print(json.dumps(dict(**settings, reports=reports), indent=2))


if __name__ == "__main__":
    main()
