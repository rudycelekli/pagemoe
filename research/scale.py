"""Opt-in integration check for pinned Qwen3 checkpoints. Only public prompts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil
import tokenizers

from pagemoe.adapters import MODELS
from pagemoe.adaptive import cpu_limit
from pagemoe.bench import process_usage, trial
from pagemoe.qwen import Decoder
from pagemoe.resources import MIB, RESERVE, plan

PROMPT = "Count from one to five in English. Use words separated by commas."
LIMIT = 6


def download(spec, name, parent):
    size, digest = spec.files[name]
    path = parent/name
    h = hashlib.sha256()
    with path.open("xb") as dst:
        for start in range(0, size, 128*MIB):
            end = min(size, start+128*MIB)-1
            for attempt in range(4):
                try:
                    req = urllib.request.Request(spec.base+name, headers={"Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(req, timeout=120) as response:
                        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise ValueError("inconsistent range")
                        buf = response.read(end-start+1)
                        if len(buf) != end-start+1:
                            raise ValueError("incomplete range")
                    break
                except Exception:
                    if attempt == 3:
                        raise RuntimeError(f"download failed for {name} at byte {start}") from None
                    time.sleep(2**attempt)
            h.update(buf)
            dst.write(buf)
            del buf
    if h.hexdigest() != digest:
        raise ValueError(f"digest mismatch for {name}")
    print("verified", name, size, flush=True)


def install(spec, root, ram):
    # Explicitly opt into a temporary runner only. No edits to any existing cache.
    free = shutil.disk_usage(root).free - RESERVE
    space = min(shutil.disk_usage(ram).free - RESERVE, psutil.virtual_memory().available//2)
    jobs = []
    for name, (size, _) in sorted(spec.files.items(), key=lambda pair: -pair[1][0]):
        if size <= free:
            jobs.append((name, root))
            free -= size
        elif size <= space:
            jobs.append((name, ram))
            space -= size
        else:
            raise ValueError("insufficient temporary disk and shared memory")
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(download, spec, name, parent) for name, parent in jobs]
        for future in futures:
            future.result()
    for name, parent in jobs:
        if parent != root:
            (root/name).symlink_to(parent/name)
    return [name for name, parent in jobs if parent != root]


def run(key, root):
    spec = MODELS[key]
    info = plan(root, spec)
    begin = time.monotonic()
    m = Decoder(root, spec, auto=True)
    load = time.monotonic()-begin
    try:
        ids = m.ids(PROMPT)
        trials = []
        for label, tile in (("wide", info["tile"]), ("eight", 8)):
            if label == "eight":
                m.resources = None
            m.tile = tile
            from pagemoe.adaptive import AdaptiveReads
            from pagemoe import _cpu
            m.adaptive = AdaptiveReads(_cpu.MAX_READERS)
            from pagemoe.resources import memory_available
            available = memory_available()
            before = m.window.stats()
            disk_before = getattr(psutil.Process().io_counters(), "read_bytes", 0) if sys.platform == "linux" else None
            metrics = trial(m, PROMPT, LIMIT)
            after = m.window.stats()
            disk_read = None if disk_before is None else psutil.Process().io_counters().read_bytes-disk_before
            result = dict(mode=label, tile=m.tile, available=available, storage_read_bytes=disk_read, output=m.tokenizer.decode(metrics["ids"]),
                          payload_bytes=after["payload_bytes"]-before["payload_bytes"],
                          reads=after["read_calls"]-before["read_calls"],
                          peak_buffer_bytes=after["peak_payload_bytes"],
                          policy=m.adaptive.stats(), **metrics, **process_usage())
            trials.append(result)
            print("trial", label, result["ids"], result["output"], result["total_ms"], flush=True)
        if not trials[0]["ids"] or trials[0]["ids"] != trials[1]["ids"]:
            raise ValueError("token parity failed")
        from research.scale_reference import reference
        ref = reference(m.window, spec, ids, trials[0]["ids"])
        if ref != trials[0]["ids"]:
            raise ValueError(f"NumPy reference disagreed: {ref}")
        return dict(reference_ids=ref, model=key, revision=spec.revision, load_s=load, plan=info, prompt=PROMPT, limit=LIMIT, input_ids=ids,
                    trials=trials, python=platform.python_version(), os=platform.system(),
                    machine=platform.machine(), cpus=cpu_limit(), ram_bytes=psutil.virtual_memory().total,
                    numpy=np.__version__, tokenizers=tokenizers.__version__)
    finally:
        m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--ci-fetch", action="store_true")
    args = p.parse_args()
    if args.ci_fetch:
        if os.environ.get("GITHUB_ACTIONS") != "true":
            p.error("CI staging is for ephemeral Linux Actions runners only")
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory(dir="/dev/shm") as mem:
            root = Path(folder)
            print("disk, shared memory", shutil.disk_usage(root).free, shutil.disk_usage(mem).free, flush=True)
            start = time.monotonic()
            ram = install(MODELS[args.model], root, Path(mem))
            download_s = time.monotonic()-start
            print("staged", ram, download_s, flush=True)
            # Run inference in a fresh process to exclude downloader memory.
            import subprocess
            subprocess.run([sys.executable, "-m", "research.scale", args.model,
                            "--cache", str(root)], check=True,
                           env={**os.environ, "PAGEMOE_STAGED": "1"})
    else:
        staged = os.getenv("PAGEMOE_STAGED") == "1"
        report = run(args.model, args.cache if staged else args.cache/args.model)
        print("SCALE_RESULT", json.dumps(report, allow_nan=False, separators=(",", ":")), flush=True)
