import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pagemoe.engine import Ergo
from pagemoe.pages import ExpertMaps, dense, direct
from pagemoe.storage import Weights
from test_integration import checkpoint

try:
    from pagemoe import _cpu
except ImportError:
    _cpu = None


@unittest.skipUnless(_cpu, "requires a native extension")
class DirectTests(unittest.TestCase):
    def test_sparse_dense_and_dispatch(self):
        rng = np.random.default_rng(7777)
        p = rng.integers(0, 256, (521, 128), dtype="u1")
        s = rng.integers(118, 128, (521, 8), dtype="u1")
        # Include every nibble and both odd and even lanes, with shared scales.
        p[0] = np.arange(128, dtype="u1")
        x = rng.standard_normal((2, 256)).astype("f")
        for count in [0, 1, 2, 31, 32, 33, 128, 256]:
            selected = rng.choice(256, count, replace=False)
            z = np.zeros_like(x)
            z[:, selected] = x[:, selected]
            expected = dense(z, p, s)
            baseline = np.concatenate([dense(row[None], p[:-1], s[:-1], native=True) for row in z])
            for skip in [True, False]:
                got = direct(z, p, s, skip=skip)
                np.testing.assert_allclose(got, expected, atol=4e-5, rtol=1e-5)
                np.testing.assert_allclose(got[:, :-1], baseline, atol=4e-5, rtol=1e-5)
                np.testing.assert_array_equal(got, direct(z, p, s, skip=skip, parallel=False))

    def test_group_boundaries_and_order(self):
        p = np.full((3, 64), 0xA2, dtype="u1")  # +1 and -1
        s = np.array([[127, 127, 127, 127], [127, 126, 125, 124], [128, 128, 128, 128]], "u1")
        x = np.zeros((1, 128), "f")
        x[0, [0, 1, 4, 31, 32, 63, 96, 127]] = [2, 3, -4, 1, 2, -1, 4, -3]
        np.testing.assert_array_equal(direct(x, p, s), dense(x, p, s))
        np.testing.assert_array_equal(direct(x, p, s), direct(x, p, s, skip=False))

    def test_reject_bad_buffers_and_scales(self):
        for x, p, s in [
            (bytes(0), bytes(16), bytes(1)), (bytes(128), bytes(17), bytes(1)),
            (bytes(127), bytes(16), bytes(1)), (bytes(128), bytes(16), bytes(0)),
            (bytes(128), bytes(16), bytes([255])),
            (np.full(32, np.nan, "f"), bytes(16), bytes(1)),
            (np.full(32, np.inf, "f"), bytes(16), bytes(1)),
        ]:
            with self.assertRaises(ValueError):
                _cpu.direct(x, p, s)

    def test_local_generation_and_batched_continuation(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint(Path(d))
            prompts = [[2, 7], [2, 43, 6, 11], [2, 18, 1]]
            reference = Ergo(d, native=True)
            expected = [list(reference.generate(p, 5)) for p in prompts]
            for budget in [0, 1]:
                engine = Ergo(d, direct_mx=True, map_mib=budget)
                try:
                    self.assertEqual(engine.generate_many(prompts, 5), expected)
                    for prompt, answer in zip(prompts, expected):
                        self.assertEqual(list(engine.generate(prompt, 5)), answer)
                    self.assertEqual(engine.pages.written, 0)
                    self.assertGreater(sum(f.mapped_bytes for f in engine.weights.files.values()), 0)
                    self.assertEqual(engine.maps.hits > 0, bool(budget))
                    self.assertLessEqual(engine.maps.peak, budget << 20)
                finally:
                    engine.close()
                self.assertEqual(engine.maps.used, 0)
            with self.assertRaises(ValueError):
                Ergo(d, page_mib=1, map_mib=1)


class MappingTests(unittest.TestCase):
    def test_readonly_and_lru(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint(Path(d))
            w = Weights(d)
            key = "layers.0.feed_forward.down_proj"
            size = 32 * (16 + 1)
            cache = ExpertMaps(2 * size)
            for i in (0, 1, 0, 2):
                pair = cache.pair(key, i, w.shard)
                for suffix, view in zip(("", "_scale"), pair):
                    self.assertFalse(view.flags.writeable)
                    np.testing.assert_array_equal(view, w.get(key + suffix, i))
            self.assertEqual(list(cache.entries), [(key, 0), (key, 2)])
            self.assertEqual((cache.misses, cache.hits, cache.used, cache.hit_bytes), (3, 1, 2*size, size))
            self.assertEqual(w.shard(key).mapped_bytes, 3 * size)
            tiny = ExpertMaps(size - 1)
            tiny.pair(key, 1, w.shard)
            self.assertEqual(tiny.used, 0)
            with self.assertRaises(ValueError):
                ExpertMaps(-1)

    def test_mapping_guards(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint(Path(d))
            w = Weights(d)
            key = "layers.0.feed_forward.down_proj"
            s = w.shard(key)
            for args in [(key,), (key, 0, 2), (key, 3), ("layers.0.feed_forward.gate_kernel", 0)]:
                with self.assertRaises(ValueError):
                    s.get(*args, mapped=True)
            s.remote = True
            with self.assertRaises(ValueError):
                s.get(key, 0, mapped=True)
            s.remote = False
            Path(s.source).write_bytes(b"")
            with self.assertRaises(ValueError):
                s.get(key, 0, mapped=True)


class EvidenceTests(unittest.TestCase):
    def test_direct_trials_cover_pinned_routes(self):
        from research.direct import MODES, summarize
        from pagemoe.storage import REV

        docs = Path(__file__).resolve().parents[1] / "docs"
        data = json.loads((docs / "direct.json").read_text())
        suite = json.loads((docs / "suite.json").read_text())
        self.assertEqual(data["revision"], REV)
        expected = {(r["prompt"], r["expert"]): len(r["active"]) for r in suite["rows"]}
        self.assertEqual(len(data["rows"]), 40)
        self.assertEqual({(r["prompt"], r["expert"]): r["active"] for r in data["rows"]}, expected)
        self.assertEqual(set(data["inputs"]), {str(i) for _, i in expected})
        for row in data["rows"]:
            self.assertTrue(row["mask_equal"])
            for mode in MODES:
                self.assertLess(row["max_abs_error"][mode], 2e-4)
                trials = np.asarray(row["ms"][mode])
                self.assertEqual(trials.shape, (6, 2))
                self.assertTrue(np.isfinite(trials).all() and (trials > 0).all())
        for mode, metrics in summarize(data["rows"]).items():
            for key, value in metrics.items():
                self.assertAlmostEqual(data["summary"][mode][key], value)

    def test_replay_counts_evictions_and_warmups(self):
        import statistics
        from research.stream import BUDGETS
        from pagemoe.suite import CASES

        docs = Path(__file__).resolve().parents[1] / "docs"
        data = json.loads((docs / "stream.json").read_text())
        self.assertEqual(data["budgets_mib"], BUDGETS)
        self.assertEqual(data["prompts"], list(CASES))
        # Independently reconstruct the LRU using full expert pairs.
        source = json.loads((docs / "suite.json").read_text())
        route = [i for key in CASES for i in sorted(r["expert"] for r in source["rows"]
                                                    if r["prompt"] == key)]
        for mode, budget in BUDGETS.items():
            cache = []
            rows = [r for r in data["rows"] if r["mode"] == mode]
            self.assertEqual([r["round"] for r in rows], list(range(7)))
            for row in rows:
                self.assertEqual(len(row["ms"]), 1 if mode == "grouped" else 5)
                self.assertTrue(all(0 < t < float("inf") for t in row["ms"]))
                hits = misses = 0
                if mode != "native":
                    for i in sorted(set(route)) if mode == "grouped" else route:
                        if i in cache:
                            hits += 2
                            cache.remove(i)
                        else:
                            misses += 2
                        cache.append(i)
                        if len(cache) * 34 > budget:
                            cache.pop(0)
                self.assertEqual((row["hits"], row["misses"]), (hits, misses))
            self.assertAlmostEqual(statistics.median(sum(r["ms"]) for r in rows[1:]),
                                   data["median_pass_ms"][mode])
