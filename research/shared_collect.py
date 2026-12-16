"""Collect three original BF16/F32 tensors for an offline shared-expert replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from pagemoe.storage import amazon
from pagemoe.suite import CASES
from .experts import KEY, routes, digest


def collect(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    prefix_file = root / "prefix.npz"
    if not prefix_file.exists():
        from pagemoe.prefix import prefix
        x, ids, n = prefix(list(CASES.values()))
        ends = np.cumsum(list(map(len, CASES.values()))) - 1
        with tempfile.NamedTemporaryFile(dir=root) as f:
            np.savez(f, x=x[ends], i=ids[ends], n=n)
            f.flush()
            os.link(f.name, prefix_file)
    routes(root)
    target = root / "shared.safetensors"
    if target.exists():
        raise FileExistsError(target)
    shard = amazon(3)
    info, chunks, size = {}, [], 0
    for key, dtype, shape in (("shared_up_proj","BF16",[8192,8192]),
                              ("shared_down_proj","BF16",[8192,8192]),
                              ("shared_expert_output_norm.scale","F32",[8192])):
        name = KEY + key
        t = shard.info[name]
        if t["shape"] != shape or t["dtype"] != dtype:
            raise ValueError("unexpected model layout")
        a, b = t["data_offsets"]
        info[name] = dict(dtype=dtype, shape=shape, data_offsets=[size, size+b-a])
        size += b-a
        for start in range(a,b,8 << 20):
            chunks.append((shard.base+start, min(8 << 20,b-start)))
    head = json.dumps(info).encode()
    head += b" " * (-len(head) % 8)
    with tempfile.NamedTemporaryFile(dir=root) as f, ThreadPoolExecutor(max_workers=3) as pool:
        f.write(len(head).to_bytes(8,"little"))
        f.write(head)
        for i in range(0,len(chunks),3):
            for chunk in pool.map(lambda part: shard.reader(shard.source,*part), chunks[i:i+3]):
                f.write(chunk)
            print(f.tell(), flush=True)
        f.flush()
        os.link(f.name, target)
    print(digest(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--fetch",action="store_true",required=True)
    collect(p.parse_args().directory)
