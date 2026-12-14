"""Native correction transfer. Same scripts, separate MLX 4-bit weights and native verifier."""
import argparse
import json
from pathlib import Path
import time

from pagemoe.adapters import MODELS
from pagemoe.bench import trial, process_usage
from pagemoe.qwen import Decoder
from research.repairs import CASES, prompt, reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--guard-study", action="store_true")
    args = p.parse_args()
    for j, task in enumerate(("visit",) if args.guard_study else CASES):
        order = ["lookup", "guarded", "repair"] if args.guard_study else ["lookup", "repair", "align"]
        order = order[j:]+order[:j]
        for i in range(2):
            for mode in (order if i == 0 else order[::-1]):
                print("Starting", task, i, mode, flush=True)
                t = time.perf_counter()
                model = Decoder(args.root, MODELS["qwen3-4b"], tile=32, window_mib=8, adaptive=True,
                                lookup=True if mode == "lookup" else mode)
                load = time.perf_counter()-t
                try:
                    row = trial(model, prompt(task), 512)
                    output = model.tokenizer.decode(row["ids"])
                    row.update(output=output, mode=mode, task=task, repeat=i, load_s=load,
                               input_ids=model.ids(prompt(task)), threads=None, size="4B", rounds=[],
                               task_check=output.strip() == reference(task), lookup=model.lookup_stats,
                               content_tokens=len(row["ids"]), eligible=128 <= len(row["ids"]) < 512,
                               stop="eos" if len(row["ids"]) < 512 else "limit", **process_usage())
                    print("REPLY", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
                finally:
                    model.close()


if __name__ == "__main__":
    main()
