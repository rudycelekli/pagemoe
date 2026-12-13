"""Replay the eight selected experts per position, varying mapping retention and grouping."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from pagemoe.core import norm, relu2
from pagemoe.pages import ExpertMaps, dense, direct
from pagemoe.storage import REV, Shard
from pagemoe.suite import CASES
from .experts import KEY, PARTS, digest, routes

BUDGETS = {"native": 0, "direct": 0, "one": 34, "eight": 272, "all": 1190, "grouped": 0}


def replay(x, ids, shards, mode, cache):
    hits, misses = cache.hits, cache.misses
    start = time.perf_counter_ns()
    chunks = [range(len(x))] if mode == "grouped" else [[i] for i in range(len(x))]
    outputs, ends = {}, []
    for chunk in chunks:
        for expert in np.unique(ids[chunk]).tolist():
            rows = [i for i in chunk if expert in ids[i]]
            shard = shards[expert]

            def project(value, suffix):
                name = KEY + suffix
                if mode == "native":
                    return dense(value, shard.get(name, 0), shard.get(name + "_scale", 0), native=True)
                # Slices have one row at index zero. Key the shared cache by the
                # original expert ID, just like a full local checkpoint.
                pair = cache.pair(name, expert, lambda _: shard)
                return direct(value, *pair, skip=suffix == "down_proj")

            h = relu2(project(x[rows], "up_proj"))
            y = norm(project(h, "down_proj"), shard.get(KEY + PARTS[-1], 0))
            for i, output in zip(rows, y):
                outputs[i, expert] = output
        ends.append(time.perf_counter_ns())
    return outputs, dict(ms=[(b-a)/1e6 for a, b in zip([start]+ends, ends)],
                         hits=cache.hits-hits, misses=cache.misses-misses)


class Slice(Shard):
    def __init__(self, folder, expert):
        self.expert = expert
        super().__init__(folder / f"{expert}.safetensors")

    def get(self, name, row, *, mapped=False):
        if row != (self.expert if mapped else 0):
            raise ValueError("wrong expert slice")
        return super().get(name, 0, mapped=mapped)


def benchmark(folder):
    x, ids, _ = routes(folder)
    recorded = json.loads((Path(__file__).resolve().parents[1] / "docs/direct.json").read_text())
    shards = {e: Slice(folder, e) for e in np.unique(ids).tolist()}
    if {str(e): digest(s.source) for e, s in shards.items()} != recorded["inputs"]:
        raise ValueError("expert file hashes differ from published slices")
    caches = {k: ExpertMaps(v << 20) for k, v in BUDGETS.items()}
    modes = list(caches)
    rows = []
    for r in range(7):
        offset = max(0, r-1)
        for mode in modes[offset:] + modes[:offset]:
            outputs, row = replay(x, ids, shards, mode, caches[mode])
            if not r and mode == "native":
                reference = outputs
            if len(outputs) != 40 or reference.keys() != outputs.keys():
                raise ValueError("incomplete trace")
            for key, out in outputs.items():
                if not np.isfinite(out).all():
                    raise ArithmeticError("nonfinite output")
                np.testing.assert_array_equal(reference[key], out)
            rows.append(dict(round=r, mode=mode, **row))
            print(r, mode, round(sum(row["ms"]), 2), row["hits"], file=sys.stderr, flush=True)
    for c in caches.values():
        c.close()
    medians = {k: statistics.median(sum(r["ms"]) for r in rows if r["round"] and r["mode"] == k)
               for k in modes}
    return dict(revision=REV, layer=1, prompts=list(CASES), budgets_mib=BUDGETS,
                median_pass_ms=medians, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(benchmark(p.parse_args().folder), indent=2))
