import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pagemoe.__main__ import ollama, plan
from pagemoe.core import attend, route
from pagemoe.pages import PageCache, Pages, dense, scales, spans, unpack
from pagemoe.probe import measure
from pagemoe.storage import Shard, Weights, fetch


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(40)
        self.p = rng.integers(0, 256, (16, 64), dtype="u1")
        self.s = rng.integers(123, 129, (16, 4), dtype="u1")
        self.x = rng.normal(size=(3, 128)).astype("f")
        self.x[self.x < 1.2] = 0

    def test_layout(self):
        np.testing.assert_equal(unpack(np.array([0x21, 0xEF], "u1")), [1, 2, 15, 14])
        np.testing.assert_equal(scales(np.array([126, 127, 128], "u1")), [0.5, 1, 2])
        with self.assertRaises(ValueError):
            scales(np.array([255], "u1"))
        # The two output channels have distinct nibbles, signs and scales.
        p = np.full((2, 16), 0x12, dtype="u1")
        p[1] = 0x9A
        s = np.array([[127], [128]], "u1")
        h = np.ones((1, 32), "f")
        np.testing.assert_equal(dense(h, p, s), [[24, -48]])
        np.testing.assert_equal(Pages(io.BytesIO(), p, s).apply(h)[0], [[24, -48]])

    def test_batch_union_and_fragmentation(self):
        pages = Pages(io.BytesIO(), self.p, self.s)
        for gap in (0, 1, 2, 128):
            y, stats = pages.apply(self.x, gap)
            np.testing.assert_allclose(y, dense(self.x, self.p, self.s), atol=2e-5)
            self.assertLessEqual(stats["bytes"], pages.size)
            if not gap:
                active = np.count_nonzero(np.any(self.x, axis=0))
                self.assertEqual(stats["bytes"], active * 8 + self.s.nbytes)
        self.assertEqual(list(spans(np.array([1, 2, 5, 9]), 2)), [(1, 6), (9, 10)])

    def test_dead_and_nonfinite(self):
        pages = Pages(io.BytesIO(), self.p, self.s)
        y, stats = pages.apply(self.x * 0)
        self.assertFalse(y.any())
        self.assertEqual(stats["requests"], 0)
        self.x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pages.apply(self.x)

    def test_cache_budget_and_eviction(self):
        cache = PageCache(self.p.nbytes + self.s.nbytes)
        self.addCleanup(cache.close)
        y = cache.down(0, self.x, lambda: (self.p, self.s))
        np.testing.assert_allclose(cache.down(0, self.x, lambda: self.fail()), y, atol=2e-5)
        cache.down(1, self.x, lambda: (self.p, self.s))
        self.assertEqual(list(cache.entries), [1])
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.used, cache.budget)

    def test_corruption_fails_evaluator(self):
        with patch.object(Pages, "apply", return_value=(np.zeros((3, 16), "f"), {})):
            with self.assertRaises(AssertionError):
                measure(self.x, self.p, self.s, np.ones(16, "f"), 1)


class ModelTests(unittest.TestCase):
    def test_router_bias_is_selection_only(self):
        ids, p = route(np.ones((1, 1)), np.array([[1.0, 0.0, 0.0]]), np.array([-2.0, 0.0, 1.0]), 2, 2)
        np.testing.assert_equal(ids, [[2, 1]])
        np.testing.assert_equal(p, [[1, 1]])

    def test_incremental_attention(self):
        qkv = np.random.default_rng(0).normal(size=(12, 32)).astype("f")
        for window in [None, 4]:
            params = (np.ones(4, "f"), np.ones(4, "f"), 4, 2, 1e-12, window, 1e6)
            all_y, _ = attend(qkv, *params)
            past = None
            for i in range(len(qkv)):
                y, past = attend(qkv[i : i + 1], *params, past, i)
                np.testing.assert_allclose(y, all_y[i : i + 1], atol=1e-6)
                self.assertLessEqual(len(past[0]), window or i + 1)

    def test_memory_math(self):
        self.assertEqual(plan(4096, ".")["fp32_kv_bytes"], 704 * 2**20)
        with self.assertRaises(ValueError):
            plan(1048577, ".")

    def test_cloud_not_forwarded(self):
        with patch("http.client.HTTPConnection") as conn:
            r = conn.return_value.getresponse.return_value
            r.status = 200
            r.read.return_value = b'{"models":[]}'
            with self.assertRaises(ValueError):
                ollama("cloud-tag", "private", 4)
            self.assertEqual(conn.return_value.request.call_count, 1)


class StorageTests(unittest.TestCase):
    def test_fail_closed(self):
        with patch("urllib.request.urlopen") as open_url:
            response = open_url.return_value.__enter__.return_value
            response.status = 200
            with self.assertRaises(ValueError):
                fetch("https://example.org", 4, 4)
            response.read.assert_not_called()

    def test_bounds_and_shard_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "model.safetensors"
            head = json.dumps(
                {"x": {"shape": [2, 1], "data_offsets": [0, 4], "dtype": "BF16"}}
            ).encode()
            p.write_bytes(len(head).to_bytes(8, "little") + head + bytes([128, 63, 0, 64]))
            s = Shard(p)
            self.assertEqual(s.get("x", 1)[0], 2.0)
            with self.assertRaises(ValueError):
                s.get("x", -1)
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                Shard(p)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text(
                '{"weight_map":{"x":"../x.safetensors"}}'
            )
            with self.assertRaises(ValueError):
                Weights(root).get("x")
