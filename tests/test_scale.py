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


class ScaleEvidenceTests(unittest.TestCase):
    @staticmethod
    def read(name):
        import json
        return json.loads((Path(__file__).resolve().parents[1]/name).read_text())

    def test_laptop_pairs(self):
        from pagemoe.bench import timing
        d = self.read("results/qwen3-8b-laptop.json")
        self.assertEqual(d["revision"], MODELS["qwen3-8b"].revision)
        self.assertEqual([r["tile"] for r in d["runs"]], [8,32,8,32,32,8,32,8])
        refs = {}
        for row in d["runs"]:
            ids = row["ids"]
            self.assertEqual(refs.setdefault(row["prompt"], ids), ids)
            self.assertEqual(len(row["token_ms"]), len(ids))
            metrics = timing(row["token_ms"], row["total_ms"])
            self.assertEqual(metrics["first_ms"], row["first_ms"])
            self.assertAlmostEqual(metrics["decode_tps"], row["decode_tps"])
        self.assertEqual([len(refs[i]) for i in range(2)], [1,16])

    def test_linux_runs(self):
        from pagemoe.bench import timing
        d = self.read("docs/scale.json")
        self.assertEqual(set(d), {"capital", "count"})
        for task, study in d.items():
            self.assertEqual(set(study["models"]), {"qwen3-8b", "qwen3-14b", "qwen3-32b"})
            for key, item in study["models"].items():
                spec = MODELS[key]
                self.assertEqual(item["revision"], spec.revision)
                self.assertEqual(item["plan"]["weight_bytes"], spec.weight_bytes)
                self.assertEqual(item["plan"]["shards"], len(spec.weight_files))
                self.assertEqual(item["plan"]["missing_bytes"], 0)
                self.assertEqual(item["model"], key)
                self.assertEqual(item["cpus"], 4)
                self.assertGreater(item["download_s"], 0)
                if key == "qwen3-32b":
                    self.assertGreater(spec.weight_bytes, item["ram_bytes"])
                a, b = item["trials"]
                self.assertGreaterEqual(a["tile"], len(item["input_ids"]))
                self.assertEqual(b["tile"], 8)
                self.assertLess(a["payload_bytes"], b["payload_bytes"])
                for row in (a, b):
                    self.assertEqual(row["ids"], item["reference_ids"])
                    self.assertEqual(len(row["ids"]), len(row["token_ms"]))
                    self.assertTrue(0 < row["peak_buffer_bytes"] <= item["plan"]["window_mib"]*MIB)
                    self.assertGreaterEqual(row["total_ms"], row["token_ms"][-1])
                    metrics = timing(row["token_ms"], row["total_ms"])
                    self.assertEqual(metrics["first_ms"], row["first_ms"])
                    self.assertAlmostEqual(metrics["decode_tps"], row["decode_tps"])
                    if task == "capital":
                        self.assertEqual(row["output"].rstrip("."), "Paris")
                    else:
                        self.assertEqual(len(row["ids"]), 6)
                        self.assertGreaterEqual(row["storage_read_bytes"], 0)


class DownloadTests(unittest.TestCase):
    def test_range_retry_and_truncation(self):
        import io
        from pagemoe.qwen import ranges

        def response(data, header):
            f = io.BytesIO(data)
            f.status = 206
            f.headers = {"Content-Range": header}
            return f

        with patch("time.sleep"), patch("urllib.request.urlopen", side_effect=[
            response(b"bad", "bytes 1-3/3"), response(b"x", "bytes 0-2/3"),
            response(b"abc", "bytes 0-2/3")
        ]) as req:
            self.assertEqual(list(ranges("https://example.org/model", 3)), [(0, b"abc")])
            self.assertEqual(req.call_count, 3)
        with patch("time.sleep"), patch("urllib.request.urlopen", side_effect=OSError):
            with self.assertRaisesRegex(ValueError, "byte 0"):
                list(ranges("https://example.org/model", 3))

    def test_disk_loss_stops_range(self):
        from pagemoe.qwen import ranges
        from types import SimpleNamespace

        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=RESERVE)), \
                patch("urllib.request.urlopen") as fetch:
            with self.assertRaisesRegex(ValueError, "disk space"):
                list(ranges("https://example.org/model", 100, destination=Path(".")))
            fetch.assert_not_called()

    def test_two_volumes_install_verify_and_reopen(self):
        import hashlib
        import io
        from pagemoe.qwen import checked

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            left, right = root/"primary", root/"secondary"
            body = b"abc"
            token = b"{}"
            spec = replace(MODELS["qwen3-14b"], weights=(3, hashlib.sha256(body).hexdigest()),
                           extra_shards=((3, hashlib.sha256(body).hexdigest()),),
                           tokenizer=(2, hashlib.sha256(token).hexdigest()))
            with patch("pagemoe.resources.volume", side_effect=[(1, RESERVE+5), (2, RESERVE+3)]):
                layout = SplitCache(left, right, spec)
            with patch("urllib.request.urlopen", side_effect=[io.BytesIO(token), io.BytesIO(body), io.BytesIO(body)]):
                prepare(layout, spec)
            self.assertEqual(sum(f.stat().st_size for f in left.iterdir()), 5)
            self.assertEqual(sum(f.stat().st_size for f in right.iterdir()), 3)
            with patch("pagemoe.resources.volume", side_effect=[(1, 0), (2, 0)]):
                reopened = SplitCache(left, right, spec)
            with patch("urllib.request.urlopen") as network:
                prepare(reopened, spec)
                network.assert_not_called()
            for name in spec.weight_files:
                with checked(name, reopened, spec) as data:
                    self.assertEqual(data[:], body)

    def test_low_memory_thresholds(self):
        from pagemoe.resources import settings
        spec = MODELS["qwen3-32b"]
        self.assertEqual(settings(256*MIB, spec.weight_bytes), (1, 8))
        self.assertEqual(settings(512*MIB, spec.weight_bytes), (2, 16))
        self.assertEqual(settings(1024*MIB, spec.weight_bytes), (4, 32))
        with patch("pagemoe.resources.memory_available", return_value=240*MIB):
            with self.assertRaisesRegex(ValueError, "256 MiB"):
                ResourcePolicy(spec)
