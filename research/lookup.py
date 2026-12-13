"""Paired prompt lookup trials on pinned dense models, all local."""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.bench import trial
from pagemoe.qwen import Decoder

PROMPTS = {
    "extract": "Extract the shipping address exactly as written. Return only the address.\n"
               "Recipient: Morgan Lee\nAddress: 814 Cedar Lane, Apartment 3B, Portland, Oregon 97205\n"
               "Method: ground",
    "story": "Write a short bedtime story about a lighthouse that is afraid of the dark.",
}
LIMIT = 20


def check(pair):
    greedy, lookup = pair["greedy"], pair["lookup"]
    if not greedy["ids"] or greedy["ids"] != lookup["ids"]:
        raise ValueError("generated IDs differ")
    stats = lookup["stats"]
    stop = len(lookup["ids"]) < LIMIT
    if stats["passes"] + stats["accepted"] != len(lookup["ids"]) - 1 + int(stop):
        raise ValueError("inconsistent pass count")
    spans = stats["spans"]
    end = 0
    for span in spans:
        a, n, k = span["at"], span["drafted"], span["accepted"]
        if not (end < a and 0 <= k <= n <= 7 and n and a + k <= len(lookup["ids"])):
            raise ValueError("invalid proposal span")
        end = a+k
    if (len(spans) != stats["blocks"] or sum(s["accepted"] for s in spans) != stats["accepted"]
            or sum(s["drafted"] for s in spans) != stats["drafted"]
            or sum(s["accepted"] < s["drafted"] for s in spans) != stats["rejected"]):
        raise ValueError("invalid acceptance counts")
    # A rejected draft still reads its embedding. Count it even if the
    # proposal saved no target pass and total traffic went up.
    saved = stats["accepted"] * pair["pass_bytes"] - stats["drafted"] * pair["embedding_bytes"]
    if greedy["payload_bytes"] - lookup["payload_bytes"] != saved:
        raise ValueError("unaccounted weight payload")


def measure(root, key):
    m = Decoder(root / key, MODELS[key], window_mib=8)
    try:
        trial(m, "Hello", 2)
        samples = []
        embedding = sum(p[2] for p in m.window._parts("model.embed_tokens"))
        full = sum(rows*stride for name, (_, rows, stride) in m.window.matrices.items()
                   if m.spec.tied or not name.startswith("model.embed_tokens."))
        pass_bytes = full + embedding
        for r in range(2):
            for i, (task, prompt) in enumerate(PROMPTS.items()):
                pair = dict(task=task, round=r, input_ids=m.ids(prompt),
                            pass_bytes=pass_bytes, embedding_bytes=embedding)
                for mode in (["greedy", "lookup"] if (r+i)%2 == 0 else ["lookup", "greedy"]):
                    m.lookup = mode == "lookup"
                    before = m.window.stats()
                    row = trial(m, prompt, LIMIT)
                    after = m.window.stats()
                    pair[mode] = dict(**row, stats=m.lookup_stats,
                                      payload_bytes=after["payload_bytes"]-before["payload_bytes"],
                                      reads=after["read_calls"]-before["read_calls"])
                    print(key, task, r, mode, int(row["total_ms"]), len(row["ids"]),
                          (m.lookup_stats or {}).get("accepted",0), file=sys.stderr, flush=True)
                check(pair)
                if r and samples[i]["greedy"]["ids"] != pair["greedy"]["ids"]:
                    raise ValueError("non-repeatable output")
                ids = pair["greedy"]["ids"]
                pair["prefixes"] = [m.tokenizer.decode(ids[:n]) for n in range(1, len(ids)+1)]
                samples.append(pair)
        return dict(name=m.spec.name, revision=m.spec.revision, trials=samples,
                    capacity=m.window.capacity, peak_payload=m.window.peak)
    finally:
        m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    a = p.parse_args()
    import tokenizers

    reports = {key: measure(a.cache, key) for key in dict.fromkeys(a.models)}
    print(json.dumps(dict(system=platform.system(), architecture=platform.machine(),
                          python=platform.python_version(), numpy=np.__version__,
                          tokenizers=tokenizers.__version__, prompts=PROMPTS, limit=LIMIT,
                          reports=reports), indent=2, allow_nan=False))
