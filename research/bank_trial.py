"""Follow-up exact-only trial. At no point persist any prompts or weights in artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from pagemoe.core import relu2
from pagemoe.pages import dense
from pagemoe.prefix import prefix
from pagemoe.storage import REV, amazon
from pagemoe.suite import CASES
from research.expert_trial import TRAIN, TEST, load, split, browser_page, bench


from research.select_trial import indexed_zstd


def run(browser):
    # Independent causal contexts, two tokens before each first study position.
    seqs = [CASES[k][:-2] for k in TEST]
    x, ids, prefix_bytes = prefix(seqs)
    ends = np.cumsum(list(map(len, seqs)))-1
    x, ids = x[ends], ids[ends]
    shard = amazon(3)
    results = {}
    print("route IDs", ids.tolist(), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        page = browser_page(browser)
        for key, path in (("expert-bank", "docs/expert-bank.mjs"),
                          ("expert_browser", "research/bank_browser.mjs")):
            page.route(f"http://localhost:41893/{key}.mjs", lambda r, req, path=path: r.fulfill(
                path=path, content_type="text/javascript"))
        for expert in TRAIN:
            bench(page, Path(directory)/"train.bin", split(load(shard, expert)),
                  dict(training=True, probes=[]))
        for expert in np.unique(ids).tolist():
            rows = np.where(np.any(ids == expert, axis=1))[0]
            u, s, d, t = load(shard, expert)
            ref = dense(relu2(dense(x[rows], u, s)), d, t)
            probes = [dict(x=x[i].tolist(), expected=y.tolist(), scenario=TEST[i])
                      for i, y in zip(rows, ref)]
            results[expert] = bench(page, Path(directory)/"input.bin", split((u, s, d, t)),
                                    dict(training=False, probes=probes))
            indexed_zstd(results[expert], split((u, s, d, t)))
            print(expert, results[expert]["stored"], flush=True)
        page.close()
    return dict(revision=REV, browser=browser.version, numpy=np.__version__, training=TRAIN,
                positions=ends.tolist(), routes=ids.tolist(), prefixBytes=prefix_bytes,
                shardBytes=shard.bytes, digest=shard.digest.hexdigest(), experts=results,
                code={f: sha256(Path(f).read_bytes()).hexdigest() for f in (
                    "docs/expert.mjs", "docs/expert-bank.mjs", "research/bank_browser.mjs", "research/bank_trial.py",
                    "research/select_trial.py", "research/expert_trial.py")})


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(channel="chrome", headless=True)
        result = run(chrome)
        chrome.close()
    args.record.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
