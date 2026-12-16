import itertools
import json
from pathlib import Path
import unittest

import numpy as np

from research.expert_plan import allocate, dictionary, codebooks, plans
from research.expert_trial import split, hist
from research.expert_report import render, study, selective


class ExpertTests(unittest.TestCase):
    def test_optimizer_against_exhaustive(self):
        cost = np.random.default_rng(11).random((3, 3, 3))
        for total in range(12, 25):
            plan = allocate(cost, total)
            self.assertEqual(sum(map(sum, plan)), total)
            expected = min(sum(cost[i, p[2*i], p[2*i+1]] for i in range(3))
                           for p in itertools.product(range(3), repeat=6) if sum(p) == total-12)
            self.assertAlmostEqual(sum(cost[i, a-2, b-2] for i, (a, b) in enumerate(plan)), expected)
        for value in (11, 25):
            with self.assertRaises(ValueError):
                allocate(cost, value)

    def test_test_inputs_cannot_steer_widths(self):
        rng = np.random.default_rng(81)
        arrays = [rng.integers(lo, hi, shape, dtype="u1") for shape, lo, hi in [
            ((64, 64), 0, 256), ((64, 4), 119, 124), ((128, 32), 0, 256), ((128, 2), 119, 124)]]
        books = codebooks(hist(arrays))
        x = rng.standard_normal((11, 128)).astype("f")
        a, _ = plans(split(arrays), books, x[:-1], x[-1:])
        b, _ = plans(split(arrays), books, x[:-1], -x[-1:])
        self.assertEqual(a, b)
        for arm in a.values():
            self.assertEqual(sum(map(sum, arm)), 12)
        with self.assertRaises(ValueError):
            dictionary(np.zeros(256), 2)

    def test_frozen_reports(self):
        render()
        first = json.loads(Path("results/expert-browser.json").read_bytes())
        self.assertEqual(study(first)["individualWins"], 23)
        first["experts"]["40"]["results"][0]["arms"]["adaptive"]["bytes"] -= 1
        with self.assertRaises(ValueError):
            study(first)
        follow = json.loads(Path("results/expert-select.json").read_bytes())
        follow["routes"][0][0] = follow["routes"][0][1]
        with self.assertRaises(ValueError):
            selective(follow)

    def test_nontraining_sensitivity(self):
        data = json.loads(Path("results/expert-bank.json").read_bytes())
        report = selective(data, bank=True)
        self.assertEqual(report["overlap"], [3])
        for k, route in report["cases"].items():
            self.assertLess(route["read"], route["zstdRead"])
            rows = [r for e, trial in data["experts"].items() if int(e) not in data["training"]
                    for r in trial["results"] if r["scenario"] == k]
            self.assertEqual(len(rows), 7 if k == "story" else 8)
            self.assertTrue(all(r["read"] < r["zstdRead"] for r in rows))
            self.assertLess(17408+sum(r["read"] for r in rows), sum(r["zstdRead"] for r in rows))
