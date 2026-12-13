"""Six fixed, exact-answer tasks after freezing lookup behavior. Qwen3 only."""
import argparse
import json
import sys
from pathlib import Path

from pagemoe.bench import trial
from pagemoe.qwen import Decoder

TASKS = [
    ("reference", "Return only the reference number, exactly as shown.\n"
     "Order date: 2025-06-09\nReference: AB-8315-CX-4521-QZ-74\nStatus: complete",
     "AB-8315-CX-4521-QZ-74"),
    ("quote", "Quote the second sentence exactly, including the period. No quotation marks or commentary.\n"
     "The clock stopped. An orange kite floated above the empty railway station. Nobody saw it land.",
     "An orange kite floated above the empty railway station."),
    ("edit", "Replace 'Monday' with 'Friday'. Keep all other words and punctuation unchanged. "
     "Output only the revised sentence.\nThe community library opens on Monday at nine in the morning.",
     "The community library opens on Friday at nine in the morning."),
    ("sort", "Sort these numbers from smallest to largest. Return only the numbers separated by a comma "
     "and a space.\n31, 17, 42, 5, 26, 8", "5, 8, 17, 26, 31, 42"),
    ("arithmetic", "What is 37 plus 46? Reply with just the integer.", "83"),
    ("translation", "Translate 'Good morning' to Spanish. Give only the translation, no punctuation.",
     "Buenos días"),
]
MODES = ("mapped", "window", "lookup")
LIMIT = 32


def run(root):
    models = {"mapped": Decoder(root), "window": Decoder(root, window_mib=8)}
    rows = []
    try:
        for m in models.values():
            trial(m, "Hello", 2)
        for i, (key, prompt, expected) in enumerate(TASKS):
            results = {}
            offset = i % len(MODES)
            for name in MODES[offset:] + MODES[:offset]:
                m = models["mapped" if name == "mapped" else "window"]
                m.lookup = name == "lookup"
                before = m.window.bytes_read if m.window else None
                t = trial(m, prompt, LIMIT)
                results[name] = dict(**t, payload_bytes=m.window.bytes_read-before if m.window else None,
                                     stats=m.lookup_stats)
                print(key, name, int(t["total_ms"]), len(t["ids"]), file=sys.stderr, flush=True)
            ids = results["mapped"]["ids"]
            if any(r["ids"] != ids for r in results.values()):
                raise ValueError(f"decision mismatch on {key}")
            output = m.tokenizer.decode(ids)
            rows.append(dict(task=key, prompt=prompt, expected=expected, input_ids=m.ids(prompt),
                             output=output, exact=output.strip()==expected,
                             stop="eos" if len(ids)<LIMIT else "limit", modes=results))
        return dict(model=m.spec.name, revision=m.spec.revision, limit=LIMIT, window_mib=8, rows=rows)
    finally:
        for m in models.values():
            m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path(".cache/qwen3"))
    print(json.dumps(run(p.parse_args().directory), indent=2, ensure_ascii=False, allow_nan=False))
