"""Windowed native pilot. Keep timing and output separate from the GGUF run."""
import argparse
import json
from pathlib import Path
import platform
import time

import psutil

from pagemoe.adapters import MODELS
from pagemoe.bench import trial, process_usage
from pagemoe.qwen import Decoder
from research.metered import PROMPTS

NATIVE = {"train": ["plain", "metered", "guarded"], "code": ["metered", "plain"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print("HOST", json.dumps(dict(system=platform.system(), arch=platform.machine(),
                                  ram=psutil.virtual_memory().total, cpus=psutil.cpu_count())), flush=True)
    for task, modes in NATIVE.items():
        for repeat in range(2):
            for mode in modes if not repeat else reversed(modes):
                print("Starting", task, mode, repeat, flush=True)
                start = time.perf_counter()
                model = Decoder(args.root, MODELS["qwen3-4b"], tile=32, window_mib=8, adaptive=True,
                                lookup=False if mode == "plain" else mode)
                load = time.perf_counter()-start
                try:
                    row = trial(model, PROMPTS[task], 512)
                    row.update(binary="native", task=task, mode=mode, repeat=repeat, size="4B",
                               load_s=load, input_ids=model.ids(PROMPTS[task]),
                               output=model.tokenizer.decode(row["ids"]), lookup=model.lookup_stats,
                               stop="eos" if len(row["ids"]) < 512 else "limit", **process_usage())
                    print("REPLY", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
                finally:
                    model.close()


if __name__ == "__main__":
    main()
