"""Diagnose the cross-host reference difference. Only digests leave the runner."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from pagemoe.storage import Shard, fetch, REV
from research import compact_trial as trial


def signatures(data):
    return {(r["expert"], p["scenario"]): (r["hash"], p["output"])
            for r in data["rows"] for p in r["trials"]}


def measure(folder):
    import numpy as np
    from playwright.sync_api import sync_playwright
    from threadpoolctl import threadpool_info

    original = Shard.__init__
    downloaded = 0
    inputs = {}
    source = {}

    def cached(url, start, size):
        nonlocal downloaded
        key = sha256(f"{url}/{start}/{size}".encode()).hexdigest()
        path = folder/key
        if not path.exists():
            part = fetch(url, start, size)
            path.write_bytes(part)
            downloaded += len(part)
        else:
            part = path.read_bytes()
        if len(part) != size:
            raise ValueError("invalid range")
        source[key] = sha256(part).hexdigest()
        return part

    def init(shard, url, remote):
        original(shard, url, remote, reader=cached)

    def capture(prompts):
        h, ids, traffic = prefix(prompts)
        ends = np.cumsum([len(seq) for seq in prompts])-1
        for key, v in zip(trial.PROMPTS, h[ends]):
            inputs[key] = sha256(v.astype("<f4").tobytes()).hexdigest()
        return h, ids, traffic

    prefix = trial.prefix
    with patch.object(Shard, "__init__", init), patch.object(trial, "prefix", capture), sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        data = trial.run(browser, folder/"input.bin", "routed")
        browser.close()
    config = [{k: lib.get(k) for k in ("internal_api", "version", "num_threads", "architecture")}
              for lib in threadpool_info() if lib["user_api"] == "blas"]
    return dict(inputs=inputs, ranges=sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
                downloaded=downloaded, blas=config, trial=data)


def replay():
    controls = {name: json.loads(Path(f"results/{name}-routed.json").read_text()) for name in ("compact", "paired")}
    flags = set(Path("/proc/cpuinfo").read_text().split())
    if not {"avx512f", "avx512bw", "avx512dq", "avx512vl", "avx2", "fma"} <= flags:
        raise RuntimeError("Need an AVX512 host for both OpenBLAS paths")
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for core in ("native", "Haswell", "SkylakeX"):
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            env.pop("OPENBLAS_CORETYPE", None)
            if core != "native":
                env["OPENBLAS_CORETYPE"] = core
            target = Path(tmp)/"private.json"
            subprocess.run([sys.executable, "-m", "research.compact_replay", "--fetch",
                            "--child", "--record", str(target)], check=True, env=env)
            info = json.loads(target.read_bytes())
            data = info.pop("trial")
            if data["revision"] != REV or data["routes"] != controls["compact"]["routes"]:
                raise ValueError("different routes or revision")
            if core != "native" and (info["downloaded"] or info["ranges"] != rows["native"]["ranges"]):
                raise ValueError("different source ranges")
            actual = signatures(data)
            info.update(matches={}, browser=data["browser"], numpy=data["numpy"],
                        outputs={f"{k[0]}/{k[1]}": v[1] for k, v in actual.items()})
            for name, control in controls.items():
                ref = signatures(control)
                if len(actual) != 24 or actual.keys() != ref.keys() or any(actual[k][0] != ref[k][0] for k in ref):
                    raise ValueError("expert mismatch")
                info["matches"][name] = sum(actual[k] == ref[k] for k in ref)
            rows[core] = info
            print(core, info["blas"], info["matches"], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.record.parent) if args.child else replay()
    args.record.write_text(json.dumps(result, indent=2)+"\n")
