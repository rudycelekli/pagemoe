"""Reproducible real-weight probe. Only sends fixed, public Hugging Face range requests."""

import argparse
import json
import os
import platform
import sys
import tempfile
import time

import numpy as np

from .core import norm, relu2
from .pages import FP4, Pages, dense, scales, unpack
from .prefix import IDS, prefix
from .storage import BF_REV, REV, amazon


def cosine_sample(bf, name, expert, packed, scale):
    # Independent cross-check against the first eight input channels of the BF16 expert.
    t = bf.info[name]
    _, inputs, outputs = t["shape"]
    start = bf.base + t["data_offsets"][0] + expert * inputs * outputs * 2
    data = bf.read(start, 8 * outputs * 2)
    ref = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4").reshape(8, outputs).T
    approx = FP4[unpack(packed[:, :4])] * scales(scale[:, :1])

    def cosine(x):
        return float((x * ref).sum() / (np.linalg.norm(x) * np.linalg.norm(ref)))

    score = cosine(approx)
    swapped = cosine(approx.reshape(outputs, 4, 2)[:, :, ::-1].reshape(outputs, 8))
    if not (score > 0.90 and score > swapped + 0.2):
        raise ValueError(f"unverified MXFP4 layout {name}: {score} vs reversed {swapped}")
    return {"cosine": score, "swapped": swapped}


def measure(x, packed, scale, weight, repeats):
    with tempfile.TemporaryFile(buffering=0) as f, tempfile.TemporaryFile(buffering=0) as original:
        original.write(packed.tobytes())
        original.write(scale.tobytes())
        then = time.perf_counter()
        pages = Pages(f, packed, scale)
        pack_ms = 1000 * (time.perf_counter() - then)

        def baseline():
            original.seek(0)
            p = np.frombuffer(original.read(packed.nbytes), "u1").reshape(packed.shape)
            s = np.frombuffer(original.read(scale.nbytes), "u1").reshape(scale.shape)
            return dense(x, p, s), dict(bytes=pages.size, requests=2, channels=x.shape[1])

        expected = norm(baseline()[0], weight)
        strategies = {
            "original": baseline,
            "exact": lambda: pages.apply(x),
            "gap2": lambda: pages.apply(x, 2),
        }
        timings = {k: [] for k in strategies}
        results = {}
        for i in range(repeats + 1):
            order = list(strategies)
            start = i % len(order)
            for key in order[start:] + order[:start]:
                then = time.perf_counter()
                y, stats = strategies[key]()
                ms = 1000 * (time.perf_counter() - then)
                actual = norm(y, weight)
                err = float(np.max(np.abs(actual - expected)))
                np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-5)
                if i:
                    timings[key].append(round(ms, 3))
                results[key] = dict(**stats, max_abs_error=err)
        for key, values in timings.items():
            results[key].update(ms=values, median_ms=float(np.median(values)))
        return dict(pack_ms=round(pack_ms, 3), methods=results)


def experiment(h, ids, prefix_bytes, count, repeats, journal=None):
    mx, bf = amazon(3), amazon(3, True)
    key = "layers.1.feed_forward."
    rows = []
    # Freeze the cohort to the last position, independent of sparsity or timing.
    for expert in ids[-1, :count]:
        expert = int(expert)

        def pair(proj):
            return mx.get(key + proj, expert), mx.get(key + proj + "_scale", expert)

        up, us = pair("up_proj")
        down, ds = pair("down_proj")
        weight = mx.get(key + "expert_output_norm.scale", expert)
        up_check = cosine_sample(bf, key + "up_proj", expert, up, us)
        down_check = cosine_sample(bf, key + "down_proj", expert, down, ds)
        pos = np.flatnonzero(np.any(ids == expert, axis=1))
        activations = relu2(dense(h[pos], up, us))
        row = dict(
            expert=expert,
            positions=pos.tolist(),
            active_per_position=np.count_nonzero(activations, axis=1).tolist(),
            union=int(np.any(activations, axis=0).sum()),
            up_bytes=up.nbytes + us.nbytes,
            up_check=up_check,
            down_check=down_check,
            **measure(activations[-1:], down, ds, weight, repeats),
        )
        row["aligned_16k_groups"] = int(np.any(activations[-1].reshape(-1, 4), axis=1).sum())
        rows.append(row)
        if journal:
            print(json.dumps(row), file=journal, flush=True)
        print(f"expert {expert} verified", file=sys.stderr, flush=True)
    return dict(
        mx_revision=REV,
        bf_revision=BF_REV,
        input_ids=IDS,
        layer=1,
        platform=platform.machine(),
        numpy=np.__version__,
        python=platform.python_version(),
        blas_threads=os.getenv("VECLIB_MAXIMUM_THREADS"),
        prefix_bytes=int(prefix_bytes),
        expert_fetch_bytes=mx.bytes + bf.bytes,
        mx_probe_sha256=mx.digest.hexdigest(),
        bf_probe_sha256=bf.digest.hexdigest(),
        experts=rows,
    )


def main():
    p = argparse.ArgumentParser(
        description="Read ~2 GB of pinned public ranges into RAM, without saving weights."
    )
    p.add_argument("--experts", type=int, choices=range(1, 9), default=8)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--fetch", action="store_true", required=True, help="permit public checkpoint reads"
    )
    p.add_argument(
        "--journal", type=argparse.FileType("x"), help="new file for per-expert JSON lines"
    )
    args = p.parse_args()
    if args.repeats < 1:
        p.error("positive repeat count required")
    print(json.dumps(experiment(*prefix(), args.experts, args.repeats, args.journal), indent=2))


if __name__ == "__main__":
    main()
