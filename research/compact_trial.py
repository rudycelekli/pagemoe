"""New public prompts and a fixed, stratified depth check. Do not export weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from pagemoe.core import relu2
from pagemoe.pages import dense
from pagemoe.prefix import prefix
from pagemoe.storage import REV, Shard
from research.expert_trial import PARTS, split

# BOS followed by pinned tokenizer IDs. No private prompts.
PROMPTS = {
    "queue": [2, 41775, 508, 15757, 642, 1258, 61476, 539, 11912, 251334],
    "violin": [2, 251350, 217396, 1779, 508, 8131, 17179, 1224, 519, 4828, 251334],
    "sky": [2, 252665, 20342, 17691, 101344, 877, 3109, 1107, 68005, 624, 683, 730, 34316, 251434],
}
DEPTH = (2, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 63)
FRESH = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 62)
PAIRED = ("raw", "rawLate", "compact", "late", "paired")
MODES = ("raw", "column", "prune", "compact")
FILES = ("docs/expert-compact.mjs", "docs/expert-pair.wasm", "docs/expert.mjs",
         "integrations/live/lib.rs", "research/compact_browser.mjs", "research/compact_trial.py")


def inspect(d):
    # Work directly from the original bytes, independent of the JS converter.
    if d.dtype != np.uint8 or d.shape != (8192, 2048):
        raise ValueError("wrong down projection")
    lo = np.count_nonzero(d & 7, axis=0)
    hi = np.count_nonzero(d & 112, axis=0)
    count = np.stack((lo, hi), axis=1).ravel()
    n = int(np.count_nonzero(count))
    sizes = np.minimum(4096, 1024+(count[count > 0]+1)//2)
    pages = int(np.any(count.reshape(128, 32), axis=1).sum())
    header = 512+2*n
    return dict(removed=4096-n, sparse=int((sizes < 4096).sum()),
                bytes=header+4352*n+pages*8192+int(sizes.sum()))


def run(browser, path, study):
    depth, fresh = study != "routed", study == "fresh"
    page = browser.new_page()
    root = "http://localhost:41893/"
    page.route(root, lambda r: r.fulfill(content_type="text/html", body='<input type="file">'))
    for file in FILES:
        if file.endswith((".mjs", ".wasm")):
            page.route(root+Path(file).name, lambda r, req, file=file: r.fulfill(
                path=file, content_type="text/javascript" if file.endswith("mjs") else "application/wasm"))
    page.goto(root)
    if depth:
        # Synthetic dense input is clearly separated from routed requests.
        x = np.random.default_rng(43128 if fresh else 6771).standard_normal((1, 8192)).astype("f")
        routes, traffic = [], 0
    else:
        h, ids, traffic = prefix(list(PROMPTS.values()))
        ends = np.cumsum([len(p) for p in PROMPTS.values()])-1
        x, routes = h[ends], ids[ends].tolist()
    rows = []
    for layer in FRESH if fresh else DEPTH if depth else (1,):
        shard = Shard(f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/"
                      f"model-{layer+2:05}-of-00065.safetensors", remote=True)
        for expert in ([63, 204] if fresh else [11, 173] if depth else sorted(set(sum(routes, [])))):
            keys = [0] if depth else [i for i, route in enumerate(routes) if expert in route]
            u, s, d, t = [shard.get(f"layers.{layer}.feed_forward."+name, expert) for name in PARTS]
            expected = dense(relu2(dense(x[keys], u, s)), d, t)
            probes = [dict(scenario="synthetic" if depth else list(PROMPTS)[i],
                           x=x[i].tolist(), expected=v.tolist()) for i, v in zip(keys, expected)]
            raw = b"".join(a.tobytes() for group in split((u, s, d, t)) for a in group)
            path.write_bytes(raw)
            page.set_input_files("input", path)
            r = page.evaluate("""async config=>{
                const {measure}=await import('./compact_browser.mjs');
                const file=document.querySelector('input').files[0];
                return measure(config,new Uint8Array(await file.arrayBuffer()));
            }""", dict(probes=probes, ordinal=len(rows)))
            if r["hash"] != sha256(raw).hexdigest():
                raise ValueError("browser input mismatch")
            for k, v in inspect(d).items():
                if r["build"]["compact"][k] != v:
                    raise ValueError("inconsistent structural count")
            rows.append(dict(layer=layer, expert=expert, **r))
            print(layer, expert, r["build"]["compact"], flush=True)
        traffic += shard.bytes
    page.close()
    return dict(study=study, revision=REV, depth=depth, browser=browser.version, numpy=np.__version__,
                routes=routes, sourceBytes=traffic, rows=rows,
                code={f: sha256(Path(f).read_bytes()).hexdigest() for f in FILES})


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--study", choices=("routed", "depth", "fresh"), required=True)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as folder:
        chrome = pw.chromium.launch(channel="chrome", headless=True)
        result = run(chrome, Path(folder)/"input.bin", args.study)
        chrome.close()
    args.record.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
