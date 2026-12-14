import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.adaptive import AdaptiveReads
from pagemoe.qwen import Decoder, prepare
from pagemoe.resources import MIB, RESERVE, ResourcePolicy, SplitCache, distribute, plan
from pagemoe.window import WeightWindow
from test_prefill import fixture, _cpu
from test_window import write


class BudgetTests(unittest.TestCase):
    def test_pins(self):
        for size, count, total in ((8, 1, 4619257828), (14, 2, 8319321168), (32, 4, 18441273528)):
            spec = MODELS[f"qwen3-{size}b"]
            self.assertEqual(len(spec.weight_files), count)
            self.assertEqual(spec.weight_bytes + spec.tokenizer[0], total)
            self.assertFalse(spec.tied)
            self.assertEqual(len(spec.revision), 40)
            for _, digest in spec.files.values():
                self.assertEqual(len(bytes.fromhex(digest)), 32)

    def test_low_disk_no_download_and_no_writes(self):
        with tempfile.TemporaryDirectory() as d, patch("pagemoe.resources.volume", return_value=(1, 2048*MIB)), \
                patch("urllib.request.urlopen") as fetch:
            root = Path(d)/"model"
            spec = MODELS["qwen3-32b"]
            self.assertFalse(plan(root, spec, 4<<30)["fits_disk"])
            with self.assertRaisesRegex(ValueError, "reserve"):
                prepare(root, spec)
            self.assertFalse(root.exists())
            fetch.assert_not_called()

    def test_split_drives_and_fragments(self):
        self.assertEqual(distribute(dict(x=9, y=7, z=2), RESERVE+11, RESERVE+7),
                         dict(x=0, y=1, z=0))
        self.assertIsNone(distribute(dict(x=9), RESERVE+8, RESERVE+8))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = MODELS["qwen3-32b"]
            with self.assertRaisesRegex(ValueError, "different"):
                SplitCache(root/"a", root/"b", spec)
            with patch("pagemoe.resources.volume", side_effect=[(1, 13<<30), (2, 6<<30)]):
                layout = SplitCache(root/"a", root/"b", spec)
                self.assertTrue(layout.info["fits_disk"])
                self.assertEqual(len(layout.info["spill_files"]), 1)
                self.assertEqual((layout/layout.info["spill_files"][0]).parent, root/"b")

    def test_pressure_and_recovery(self):
        spec = MODELS["qwen3-32b"]
        with patch("pagemoe.resources.memory_available", side_effect=[4<<30, 400*MIB, 4<<30, 4<<30]), \
                patch("time.monotonic", side_effect=[10, 12, 13]):
            policy = ResourcePolicy(spec)
            self.assertEqual((policy.mib, policy.tile), (16, 64))
            with patch.object(WeightWindow, "resize") as change:
                policy.refresh(WeightWindow)
                self.assertEqual((policy.mib, policy.tile), (1, 64))
                policy.refresh(WeightWindow)
                self.assertEqual(policy.mib, 1)
                policy.refresh(WeightWindow, request=True)
                self.assertEqual((policy.mib, policy.tile, policy.changes), (16, 64, 2))
                self.assertEqual(change.call_count, 2)

    def test_ram_fetch_guard(self):
        with patch("pagemoe.resources.memory_available", return_value=2<<30), \
                patch("urllib.request.urlopen") as fetch:
            with self.assertRaisesRegex(ValueError, "insufficient estimated RAM"):
                Decoder(None, MODELS["qwen3-32b"])
            fetch.assert_not_called()


@unittest.skipUnless(_cpu, "needs native module")
class ScaleTests(unittest.TestCase):
    def test_wide_sums_equal_eight(self):
        rng = np.random.default_rng(44)
        for bits, half in ((4, False), (8, True)):
            x = rng.normal(size=(64, 128)).astype("f")
            p = rng.integers(0, 256, (521, bits*16), dtype="u1")
            s = rng.integers(0x3900, 0x3A00, (521, 2), dtype="<u2")
            b = rng.integers(0xbc00, 0xbd00, (521, 2), dtype="<u2")
            for n in (9, 15, 17, 24, 32, 57, 64):
                wider = _cpu.affine(x[:n], p, s, b, True, bits, half, n)
                parts = [x[i:min(i+8,n)] for i in range(0,n,8)]
                self.assertEqual(wider, b"".join(_cpu.affine(a, p, s, b, False, bits, half, len(a))
                                                 for a in parts))
                scalar = b"".join(_cpu.affine(a, p, s, b, False, bits, half, 0) for a in x[:n])
                self.assertEqual(wider, scalar)

    def test_cross_shard_projection_and_duplicate_detection(self):
        m = fixture()
        tokens = [i%64 for i in range(61)]
        kv = m.allocate(len(tokens))
        for i in range(0, len(tokens), 8):
            expected = m._chunk(tokens[i:i+8], i, kv, True)
        left = {k:v for k,v in m.w.items() if not k.endswith(".scales")}
        right = {k:v for k,v in m.w.items() if k.endswith(".scales")}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def stage(a, b):
                pieces = []
                for i, weights in enumerate([a,b], 1):
                    pieces.append(write(root, weights).weights)
                    (root/"model.safetensors").replace(root/f"model-{i:05d}-of-00002.safetensors")
                return replace(m.spec, weights=pieces[0], extra_shards=(pieces[1],))
            spec = stage(left, right)
            m.window = WeightWindow(root, spec, 1)
            try:
                m.w = m.window.vectors
                m.tile = 64
                m.adaptive = AdaptiveReads(_cpu.MAX_READERS)
                m.window.resize(2)
                actual_kv = m.allocate(len(tokens))
                actual = m._chunk(tokens, 0, actual_kv, True)
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
                np.testing.assert_allclose(actual_kv, kv, rtol=1e-5, atol=2e-6)
                self.assertLessEqual(m.window.peak, 2*MIB)
            finally:
                m.close()
            self.assertTrue(all(f.closed for f in m.window.files))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                WeightWindow(root, stage(left, left), 1)
            with self.assertRaisesRegex(ValueError, "corrupt"):
                WeightWindow(root, replace(spec, weights=(spec.weights[0], "0"*64)), 1)
