"""Fresh public prompt prefill. Never export weights, hidden states or scale values."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import shutil
import tempfile
from threading import Thread

import numpy as np

from pagemoe.core import norm, relu2, route
from pagemoe.pages import dense
from pagemoe.prefix import prefix
from pagemoe.storage import REV, amazon
from research.expert_trial import KEY, load, split
from research.window_trial import Quiet

PROMPTS = {
    "repeat": [2,7995,508,11912,1366,623,7806,519,1218,11163,3080,539,508,1523,251336,677,4183,985,1638,3080,593,5883,251334],
    "seed": [2,3507,37986,251336,519,66138,622,8635,508,7259,703,996,3747,2011,251334,1053,12723,508,4501,549,949,2206,10878,251334],
    "merge": [2,7995,508,11912,1366,547,20792,1258,20514,15810,2171,10207,3593,3210,251334],
    "train": [2,1120,3545,8131,10069,21591,508,132102,251334,50206,539,519,46291,12942,519,7998,251334],
}
METHODS = ("token", "online", "group", "retain", "predict")
QUEUE = ("token", "group", "predict", "queue", "eager", "guided")
FILES = ("docs/fleet-queue.mjs", "docs/expert.mjs", "docs/expert-compact.mjs", "docs/window-core.mjs", "docs/expert-fleet.wasm",
         "docs/fleet-worker.mjs", "docs/fleet-pack.mjs", "docs/fleet-core.mjs", "docs/fleet-run.mjs",
         "integrations/live/lib.rs", "integrations/live/window.rs", "integrations/live/fleet.rs",
         "integrations/live/fleet.sh", "research/fleet_trial.py", "research/fleet_browser.mjs")


def collect(page, name, path):
    h, ids, traffic = prefix([PROMPTS[name]])
    s = amazon(3)
    idx, prob = route(h, s.get(KEY+"gate_kernel"), s.get(KEY+"router_bias"), 8, np.sqrt(8))
    if not np.array_equal(idx, ids):
        raise ValueError("routes changed")
    config = [dict(x=x.tolist(), ids=i.tolist(), p=p.tolist()) for x, i, p in zip(h, idx, prob)]
    inputs = page.evaluate("async cfg=>{window.test=await import('./fleet_browser.mjs');return test.init(cfg)}", config)
    if inputs != [sha256(x.astype("<f4").tobytes()).hexdigest() for x in h]:
        raise ValueError("input fingerprints differ")
    records, trials = [], []
    refs = np.zeros(h.shape, dtype="d")
    experts = sorted(set(idx.ravel().tolist()))
    print("Distinct experts", len(experts), flush=True)

    def fetch(expert):
        source = amazon(3)
        weights = load(source, expert)
        scale = source.get(KEY+"expert_output_norm.scale", expert)
        return weights, scale, source.bytes

    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {e: pool.submit(fetch, e) for e in experts[:3]}
        for j, e in enumerate(experts):
            weights, scale, size = pending.pop(e).result()
            if j+3 < len(experts):
                pending[experts[j+3]] = pool.submit(fetch, experts[j+3])
            traffic += size
            raw = b"".join(a.tobytes() for group in split(weights) for a in group)
            path.write_bytes(raw+scale.tobytes())
            page.set_input_files("input", path)
            record = page.evaluate("e=>test.add(e,document.querySelector('input').files[0])", e)
            if (record["rawHash"] != sha256(raw).hexdigest() or
                    record["scale"] != sha256(scale.tobytes()).hexdigest()):
                raise ValueError("weight digest mismatch")
            records.append(record)
            pos, ranks = np.nonzero(idx == e)
            u, su, d, sd = weights
            y = dense(relu2(dense(h[pos], u, su)), d, sd)
            refs[pos] += norm(y, scale)*prob[pos, ranks, None]
            print(j+1, e, record["size"], flush=True)
    order = {"merge": METHODS, "train": METHODS[2:]+METHODS[:2],
             "repeat": QUEUE, "seed": QUEUE[3:]+QUEUE[:3]}[name]
    for seq in (order, order[::-1]):
        results = {}
        for method in seq:
            results[method] = page.evaluate("m=>test.trial(m)", method)
            print(method, results[method]["total"], results[method]["stats"], flush=True)
        trials.append(results)
    data = page.evaluate("()=>test.finish()")
    predicted = np.asarray(data["reference"])
    errors = np.sum((predicted-refs)**2, axis=1)/np.sum(refs**2, axis=1)
    if not np.all(errors <= 1e-7):
        raise ValueError("independent mixture check failed")
    return dict(study=name, revision=REV, routes=idx.tolist(), sourceBytes=traffic+s.bytes,
                experts=records, inputs=inputs, outputs=data["outputs"], nmse=errors.tolist(), trials=trials,
                numpy=np.__version__, code={f: sha256(Path(f).read_bytes()).hexdigest() for f in FILES})


def main():
    from playwright.sync_api import sync_playwright
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=PROMPTS, required=True)
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--fetch", action="store_true", required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        root = Path(tmp)
        assets = root/"assets"
        assets.mkdir()
        for file in FILES:
            if file.endswith((".mjs", ".wasm")):
                shutil.copy(file, assets)
        (assets/"index.html").write_text('<input type="file">')
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=assets)) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            context = pw.chromium.launch_persistent_context(root/"profile", channel="chrome", headless=True)
            try:
                page = context.pages[0]
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                data = collect(page, args.study, root/"source.bin")
                data["browser"] = page.evaluate("navigator.userAgent")
            finally:
                context.close()
                server.shutdown()
    args.record.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
