"""Measure whole routed expert calls using the original packed MXFP4 layout."""

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from pagemoe.core import norm, relu2
from pagemoe.pages import ExpertMaps, Pages, dense, direct
from pagemoe.storage import REV, Shard
from pagemoe.suite import CASES
from .experts import KEY, PARTS, digest, routes

MODES = ("native", "mapped_dense", "direct", "reuse_dense", "reuse", "paged")


def measure(shard, x, pages, method, maps):
    def project(value, suffix):
        name = KEY + suffix
        if method == "native":
            return dense(value, shard.get(name, 0), shard.get(name + "_scale", 0), native=True)
        pair = maps.pair(name, 0, lambda _: shard)
        return direct(value, *pair, skip=suffix == "down_proj" and method in ("direct", "reuse"))

    start = time.perf_counter_ns()
    h = relu2(project(x, "up_proj"))
    middle = time.perf_counter_ns()
    if method == "paged":
        y, _ = pages.apply(h, native=True)
    else:
        y = project(h, "down_proj")
    y = norm(y, shard.get(KEY + PARTS[-1], 0))
    end = time.perf_counter_ns()
    return h, y, [(middle - start) / 1e6, (end - middle) / 1e6]


def summarize(rows):
    result = {}
    for mode in MODES:
        trials = [r["ms"][mode] for r in rows]
        medians = [statistics.median(a + b for a, b in pairs) for pairs in trials]
        result[mode] = dict(
            median_ms=statistics.median(medians),
            p95_ms=float(np.percentile(medians, 95)),
            up_ms=statistics.median(statistics.median(a for a, _ in pairs) for pairs in trials),
            down_ms=statistics.median(statistics.median(b for _, b in pairs) for pairs in trials),
        )
    return result


def benchmark(folder, journal, rounds):
    x, indices, active = routes(folder)
    rows, files = [], {}
    for expert in np.unique(indices).tolist():
        path = folder / f"{expert}.safetensors"
        files[expert] = digest(path)
        shard = Shard(path)
        matrices = [shard.get(KEY + part, 0) for part in PARTS]
        up, us, down, ds, weight = matrices
        with tempfile.TemporaryFile(buffering=0) as f:
            start = time.perf_counter_ns()
            pages = Pages(f, down, ds)
            pack_ms = (time.perf_counter_ns() - start) / 1e6
            for index in np.flatnonzero(np.any(indices == expert, axis=1)):
                prompt = list(CASES)[index]
                value = x[index:index+1]
                reference_h = relu2(dense(value, up, us))
                reference = norm(dense(reference_h, down, ds), weight)
                if np.flatnonzero(reference_h).tolist() != active[prompt, expert]:
                    raise ValueError("reference mask differs from the original suite")
                baseline_h = relu2(dense(value, up, us, native=True))
                baseline = norm(dense(baseline_h, down, ds, native=True), weight)
                retained = ExpertMaps(34 << 20)
                transient = ExpertMaps(0)
                timings = {k: [] for k in MODES}
                errors = {k: 0.0 for k in MODES}
                for r in range(rounds + 1):
                    offset = (r + len(rows)) % len(MODES)
                    for mode in MODES[offset:] + MODES[:offset]:
                        cache = retained if mode in ("reuse", "reuse_dense", "paged") else transient
                        h, y, pair = measure(shard, value, pages, mode, cache)
                        if not np.isfinite(y).all():
                            raise ArithmeticError("nonfinite output")
                        np.testing.assert_allclose(y, reference, atol=2e-4, rtol=2e-5, equal_nan=False)
                        if mode != "paged":
                            np.testing.assert_array_equal(h, baseline_h)
                            np.testing.assert_array_equal(y, baseline)
                        errors[mode] = max(errors[mode], float(np.max(np.abs(y - reference))))
                        if r:
                            timings[mode].append(pair)
                row = dict(prompt=prompt, expert=expert, active=int(np.count_nonzero(baseline_h)),
                           mask_equal=np.flatnonzero(baseline_h).tolist() == active[prompt, expert],
                           ms=timings, max_abs_error=errors, pack_ms=pack_ms)
                if retained.peak != 34 << 20 or retained.misses != 2 or transient.used:
                    raise ValueError("unexpected mapping retention")
                retained.close()
                rows.append(row)
                print(json.dumps(row), file=journal, flush=True)
                print(f"{len(rows)} / 40 · {expert} · {prompt}", file=sys.stderr, flush=True)
    return dict(revision=REV, layer=1, rounds=rounds, warmups=1, system=platform.system(),
                machine=platform.machine(), python=platform.python_version(), numpy=np.__version__,
                inputs=files, summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    a = parser.parse_args()
    if a.rounds < 1:
        parser.error("positive number of rounds required")
    with a.journal.open("x") as j:
        print(json.dumps(benchmark(a.folder, j, a.rounds), indent=2))
