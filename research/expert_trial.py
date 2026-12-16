"""Opt-in experiment on all routed experts at three layer-one positions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from pagemoe.core import norm, route
from pagemoe.prefix import prefix
from pagemoe.storage import REV, amazon
from pagemoe.suite import CASES
from research.expert_plan import codebooks, plans

TRAIN = (3, 77, 95, 117)
CALIBRATION = ("compiler", "python")
TEST = ("math", "spanish", "story")
KEY = "layers.1.feed_forward."
PARTS = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")


def load(shard, expert):
    arrays = [shard.get(KEY+k, expert) for k in PARTS]
    if any(a.dtype != np.uint8 or a.shape != shape for a, shape in zip(
            arrays, ((4096, 4096), (4096, 256), (8192, 2048), (8192, 128)))):
        raise ValueError("wrong projection layout")
    return arrays


def split(arrays):
    up, su, down, sd = arrays
    return [(up[j:j+32], su[j:j+32], down[:, j//2:j//2+16], sd[:, j//32:j//32+1])
            for j in range(0, len(up), 32)]


def hist(arrays):
    return np.stack([np.bincount(a.ravel(), minlength=256) for a in arrays])


def browser_page(browser):
    page = browser.new_page()
    root = "http://localhost:41893/"
    page.route(root, lambda r: r.fulfill(content_type="text/html", body='<input type="file">'))
    for file in ("docs/expert.mjs", "research/expert_browser.mjs"):
        page.route(root+Path(file).name, lambda r, req, file=file: r.fulfill(
            path=file, content_type="text/javascript"))
    page.goto(root)
    return page


def bench(page, path, pages, config):
    import zstandard
    raw = b"".join(a.tobytes() for p in pages for a in p)
    path.write_bytes(raw)
    page.set_input_files("input", path)
    result = page.evaluate("""async config=>{
        const {measure}=await import('./expert_browser.mjs');
        const file=document.querySelector('input').files[0];
        return measure(JSON.parse(config),new Uint8Array(await file.arrayBuffer()));
    }""", json.dumps(config, allow_nan=False))
    if result["hash"] != sha256(raw).hexdigest():
        raise ValueError("browser input hash mismatch")
    z = zstandard.ZstdCompressor(level=3)
    unzip = zstandard.ZstdDecompressor()
    size = 0
    for p in pages:
        buf = b"".join(a.tobytes() for a in p)
        stream = z.compress(buf)
        if unzip.decompress(stream) != buf:
            raise ValueError("zstd mismatch")
        size += len(stream)
    result["zstdBytes"] = size
    return result


def compare(y, ref):
    return dict(nmse=float(np.sum((y-ref)**2)/np.sum(ref**2)),
                cosine=float((ref @ y)/(np.linalg.norm(y)*np.linalg.norm(ref))))


def run(browser):
    h, ids, prefix_bytes = prefix([CASES[k] for k in CALIBRATION+TEST])
    end = np.cumsum([len(CASES[k]) for k in CALIBRATION+TEST])
    calibration = h[:end[1]]
    positions = end[2:]-1
    test = h[positions]
    shard = amazon(3)
    idx, prob = route(test, shard.get(KEY+"gate_kernel"), shard.get(KEY+"router_bias"), 8, np.sqrt(8))
    suite = json.loads(Path("docs/suite.json").read_text())
    for k, row in zip(TEST, idx):
        if set(row) != {r["expert"] for r in suite["rows"] if r["prompt"] == k}:
            raise ValueError("unexpected routes")
    if not np.array_equal(ids[positions], idx) or set(TRAIN).intersection(idx.ravel()):
        raise ValueError("invalid calibration split")
    counts = sum(hist(load(shard, expert)) for expert in TRAIN)
    books = codebooks(counts)
    print("Frozen dictionaries. Testing", np.unique(idx).size, "new experts", flush=True)
    # Short-lived local files only. No model or hidden activations in the report.
    results = {}
    sums = {k: {} for k in TEST}
    with tempfile.TemporaryDirectory() as folder:
        for expert in np.unique(idx).tolist():
            rows, slots = np.nonzero(idx == expert)
            arrays = load(shard, expert)
            pages = split(arrays)
            choices, expected = plans(pages, books, calibration, test[rows])
            probes = [dict(x=test[r].tolist(), expected=y.tolist(), scenario=TEST[r])
                      for r, y in zip(rows, expected)]
            config = dict(width=8192, groups=128, training=counts.tolist(), books=books,
                          plans=choices, local=hist(arrays).tolist(), probes=probes)
            page = browser_page(browser)
            trial = bench(page, Path(folder)/"source.bin", pages, config)
            page.close()
            trial["allocation"] = dict(Counter(f"{a}/{b}" for a, b in choices["adaptive"]))
            scale = shard.get(KEY+"expert_output_norm.scale", expert)
            for row, r, slot in zip(trial["results"], rows, slots):
                for arm, values in row.pop("vectors").items():
                    dest = sums[TEST[r]].setdefault(arm, np.zeros(8192, dtype="d"))
                    dest += norm(np.asarray(values), scale)*prob[r, slot]
            results[expert] = trial
            print(expert, trial["exactBytes"], trial["allocation"], flush=True)
    aggregate = {k: {arm: compare(y, data["raw"]) for arm, y in data.items() if arm != "raw"}
                 for k, data in sums.items()}
    return dict(revision=REV, browser=browser.version, numpy=np.__version__, training=TRAIN,
                calibration=CALIBRATION, calibrationRows=len(calibration), prefixBytes=prefix_bytes,
                shardBytes=shard.bytes, digest=shard.digest.hexdigest(), experts=results, routed=aggregate,
                code={file: sha256(Path(file).read_bytes()).hexdigest() for file in (
                    "docs/expert.mjs", "research/expert_browser.mjs", "research/expert_plan.py",
                    "research/expert_trial.py")})


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", required=True, action="store_true")
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(channel="chrome", headless=True)
        result = run(chrome)
        chrome.close()
    args.record.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
