"""Fixed, opt-in Amazon Ergo tile experiment. Only measurements leave the runner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from pagemoe.pages import FP4, scales, unpack
from pagemoe.storage import REV, Shard


def tiles():
    for layer in (7, 23, 39, 55):
        src = Shard(f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/"
                    f"model-{layer+2:05}-of-00065.safetensors", remote=True)
        prefix = f"layers.{layer}."
        for suffix in ("attention.wqkv.weight", "attention.wo.weight",
                       "feed_forward.shared_up_proj", "feed_forward.shared_down_proj"):
            name = prefix + suffix
            t = src.info[name]
            if t["dtype"] != "BF16" or t["shape"][1:] != [8192] or t["shape"][0] < 64:
                raise ValueError((name, t))
            raw = src.read(src.base + t["data_offsets"][0], 64*8192*2)
            yield name, raw, (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        for proj, width in (("up_proj", 8192), ("down_proj", 4096)):
            name = prefix + "feed_forward." + proj

            def read(key, n):
                t = src.info[key]
                if t["dtype"] != "U8" or t["shape"] != [256, 33554432//width, n]:
                    raise ValueError((key, t))
                start = src.base + t["data_offsets"][0] + 37*t["shape"][1]*n
                return src.read(start, 64*n)

            raw = read(name, width//2)
            exp = read(name+"_scale", width//32)
            codes = unpack(np.frombuffer(raw, "u1")).reshape(-1, 32)
            step = scales(np.frombuffer(exp, "u1"))
            yield name+".37", raw+exp, FP4[codes]*step[:, None]


def run():
    report = dict(revision=REV, wasm=sha256(Path("docs/codec.wasm").read_bytes()).hexdigest(),
                  node=subprocess.check_output(["node", "-v"], text=True).strip(), tiles={})
    for name, raw, tile in tiles():
        trials = json.loads(subprocess.check_output(["node", "research/codec.cjs"],
                            input=tile.astype("<f4", copy=False).tobytes()))
        report["tiles"][name] = dict(bytes=len(raw), weights=tile.size,
                                     sha256=sha256(raw).hexdigest(), trials=trials)
        print(name, [round(1-t["switch"]["nmse"]/t["pair"]["nmse"], 4) for t in trials], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", required=True, action="store_true")
    parser.add_argument("--record", required=True, type=Path)
    args = parser.parse_args()
    args.record.write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n")
