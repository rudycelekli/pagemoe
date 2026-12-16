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


def contexts(arrays):
    saved = []
    for codes, scales in zip(arrays[::2], arrays[1::2]):
        counts = np.zeros((16, 256), "i8")
        for offset in range(0, len(codes), 128):
            chunk = codes[offset:offset+128].reshape(-1, 16)
            group = scales[offset:offset+128].reshape(-1, 1).astype("i4") % 16
            counts += np.bincount((chunk+group*256).ravel(), minlength=4096).reshape(16, 256)
        saved.extend([counts, np.bincount(scales.ravel(), minlength=256)])
    return saved


def pooled(shard):
    fits = [contexts(load(shard, e)) for e in TRAIN]
    data = [sum(values) for values in zip(*fits)]
    for counts in data[::2]:
        counts[counts.sum(axis=1) < 4096] = counts.sum(axis=0)
    return [a.tolist() for a in data]


def indexed_zstd(result, pages):
    import zstandard
    z = zstandard.ZstdCompressor(level=3)
    reader = zstandard.ZstdDecompressor()
    def length(a):
        buf = a.tobytes()
        frame = z.compress(buf)
        if reader.decompress(frame) != buf:
            raise ValueError("frame mismatch")
        return min(len(frame), len(buf))

    sizes = []
    for u, s, d, t in pages:
        columns = d.reshape(-1, 16)
        sizes.append([length(u), length(s), length(t), *(length(col) for col in columns.T)])
    result["indexedZstd"] = 512 + sum(76+sum(row) for row in sizes)
    for probe in result["results"]:
        read = 512
        for mask, row in zip(probe.pop("masks"), sizes):
            read += 76 + row[0]+row[1] + (row[2] if mask else 0)
            read += sum(size for k, size in enumerate(row[3:]) if mask & (1 << k))
        probe["zstdRead"] = read


def run(browser):
    # Independent causal contexts, one token before each first study position.
    seqs = [CASES[k][:-1] for k in TEST]
    x, ids, prefix_bytes = prefix(seqs)
    ends = np.cumsum(list(map(len, seqs)))-1
    x, ids = x[ends], ids[ends]
    shard = amazon(3)
    training = pooled(shard)
    results = {}
    print("route IDs", ids.tolist(), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        for expert in np.unique(ids).tolist():
            rows = np.where(np.any(ids == expert, axis=1))[0]
            u, s, d, t = load(shard, expert)
            ref = dense(relu2(dense(x[rows], u, s)), d, t)
            probes = [dict(x=x[i].tolist(), expected=y.tolist(), scenario=TEST[i])
                      for i, y in zip(rows, ref)]
            page = browser_page(browser)
            for key, path in (("expert-select", "docs/expert-select.mjs"),
                              ("expert_browser", "research/select_browser.mjs")):
                page.route(f"http://localhost:41893/{key}.mjs", lambda r, req, path=path: r.fulfill(
                    path=path, content_type="text/javascript"))
            results[expert] = bench(page, Path(directory)/"input.bin", split((u, s, d, t)),
                                    dict(training=training, probes=probes))
            indexed_zstd(results[expert], split((u, s, d, t)))
            page.close()
            print(expert, results[expert]["stored"], flush=True)
    return dict(revision=REV, browser=browser.version, numpy=np.__version__, training=TRAIN,
                positions=ends.tolist(), routes=ids.tolist(), prefixBytes=prefix_bytes,
                shardBytes=shard.bytes, digest=shard.digest.hexdigest(), experts=results,
                code={f: sha256(Path(f).read_bytes()).hexdigest() for f in (
                    "docs/expert.mjs", "docs/expert-select.mjs", "research/select_browser.mjs",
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
