"""Hosted storage comparison. Only measurements and hashes may leave the browser trial."""
import argparse
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import tempfile
from threading import Thread

import numpy as np

from pagemoe.prefix import prefix
from pagemoe.storage import REV, Shard
from research.compact_trial import PROMPTS, inspect
from research.expert_trial import PARTS, split

LAYERS = tuple(range(4, 64, 4))
EXPERTS = (27, 154)
SEED = 58217
FILES = ("docs/window-core.mjs", "docs/window-store.mjs", "docs/window-worker.mjs",
         "docs/expert-window.wasm", "docs/expert-compact.mjs", "docs/expert.mjs",
         "research/window_browser.mjs", "research/window_trial.py",
         "integrations/live/window.rs", "integrations/live/lib.rs", "integrations/live/window.sh")


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def run(browser, root, study, sample=None):
    assets = root/"assets"
    assets.mkdir()
    for name in FILES:
        if name.endswith((".mjs", ".wasm")):
            shutil.copy(name, assets)
    (assets/"index.html").write_text('<input type="file">')
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=assets)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        page = browser.new_page()
        try:
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            return collect(page, root/"source.bin", study, sample)
        finally:
            page.close()
            server.shutdown()


def collect(page, path, study, sample):
    routed = study == "routed"
    if routed:
        h, ids, traffic = prefix(list(PROMPTS.values()))
        ends = np.cumsum([len(p) for p in PROMPTS.values()])-1
        vectors, routes = h[ends], ids[ends].tolist()
    else:
        vectors = np.random.default_rng(SEED).standard_normal((4, 8192)).astype("f")
        routes, traffic = [], 0
    rows = []
    for layer in (1,) if routed or sample else LAYERS:
        if not sample:
            shard = Shard(f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/"
                          f"model-{layer+2:05}-of-00065.safetensors", remote=True)
        tasks = [(i, e) for i, route in enumerate(routes) for e in route] if routed else [(0, e) for e in EXPERTS]
        for idx, expert in [(0, 40)] if sample else tasks:
            if sample:
                raw = sample.read_bytes()
            else:
                weights = [shard.get(f"layers.{layer}.feed_forward."+name, expert) for name in PARTS]
                raw = b"".join(a.tobytes() for group in split(weights) for a in group)
            path.write_bytes(raw)
            page.set_input_files("input", path)
            xs = vectors[idx:idx+1] if routed else vectors
            result = page.evaluate("""async cfg=>{
                const {bench}=await import('./window_browser.mjs');
                return bench(document.querySelector('input').files[0],cfg.x,cfg.ordinal,2);
            }""", dict(x=xs.tolist(), ordinal=len(rows)))
            if (result["build"]["raw"]["hash"] != sha256(raw).hexdigest()
                    or result["inputs"] != [sha256(x.astype("<f4").tobytes()).hexdigest() for x in xs]
                    or (not sample and result["build"]["compact"]["size"] != inspect(weights[2])["bytes"])):
                raise ValueError("source, input or layout mismatch")
            rows.append(dict(layer=layer, expert=expert, scenario=list(PROMPTS)[idx] if routed else "synthetic",
                             **result))
            print(layer, expert, len(rows), flush=True)
        if not sample:
            traffic += shard.bytes
    return dict(study=study, revision=REV, routes=routes, sourceBytes=traffic, rows=rows,
                code={name: sha256(Path(name).read_bytes()).hexdigest() for name in FILES})


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fetch", action="store_true")
    source.add_argument("--sample", type=Path)
    parser.add_argument("--study", choices=("depth", "routed"), default="depth")
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as folder:
        chrome = pw.chromium.launch(channel="chrome", headless=True)
        result = run(chrome, Path(folder), "sample" if args.sample else args.study, args.sample)
        result.update(browser=chrome.version, numpy=np.__version__)
        chrome.close()
    args.record.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
