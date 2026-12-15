import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pagemoe.pages import Pages, dense
from pagemoe.qwen import decode_rows
from pagemoe.stream import Budget

try:
    from pagemoe import _cpu
except ImportError:
    _cpu = None


@unittest.skipUnless(_cpu, "optional CPU extension unavailable")
class KernelTests(unittest.TestCase):
    def test_sparse_scale_reads(self):
        rng = np.random.default_rng(777)
        p = rng.integers(0, 256, (128, 256), dtype="u1")
        s = rng.integers(118, 125, (128, 16), dtype="u1")
        f = io.BytesIO()
        f.write(b"prefix")
        pages = Pages(f, p, s)
        for count in (0, 1, 8, 32, 512):
            x = np.zeros((1, 512), "f")
            ids = rng.choice(512, count, replace=False)
            x[0, ids] = rng.standard_normal(count)
            baseline = dense(x, p, s)
            compiled = dense(x, p, s, native=True)
            y, stats = pages.apply(x, native=True)
            self.assertEqual(stats["bytes"], count * 64 + len(set(ids // 32)) * 128)
            for a in [y, compiled]:
                np.testing.assert_allclose(a, baseline, rtol=1e-5, atol=1e-5)

    def test_qwen_affine(self):
        rng = np.random.default_rng(8)
        p = rng.integers(0, 256, (32, 96), dtype="u1")
        s = rng.integers(0x3B00, 0x3D00, (32, 3), dtype="<u2")
        b = rng.integers(0xBD00, 0xBE00, (32, 3), dtype="<u2")
        x = rng.standard_normal(192).astype("f")
        ref = decode_rows(p, s, b) @ x
        got = np.frombuffer(_cpu.affine(x, p, s, b), "f")
        np.testing.assert_allclose(got, ref, atol=1e-5)

    def test_buffer_rejection(self):
        for size in (0, 4, 30, 65, 128):
            with self.assertRaises(ValueError):
                _cpu.project(bytes(size), bytes(1), bytes(1), 2, False)
            with self.assertRaises(ValueError):
                _cpu.affine(bytes(size), bytes(1), bytes(1), bytes(1))
        with self.assertRaises(ValueError):
            _cpu.project(bytes(128), bytes(32), bytes([255, 255]), 2, False)


class BudgetTests(unittest.TestCase):
    def test_cache_and_bound(self):
        with patch("urllib.request.urlopen") as mock:
            r = mock.return_value.__enter__.return_value
            r.status = 206
            r.headers = {"Content-Range": "bytes 0-3/10"}
            r.read.return_value = b"abcd"
            b = Budget(8, 4)
            for suffix in ["a", "a", "b"]:
                self.assertEqual(b.read("https://example.org/" + suffix, 0, 4), b"abcd")
            with self.assertRaises(ValueError):
                b.read("https://example.org/a", 0, 4)
            self.assertEqual(mock.call_count, 2)
            self.assertEqual((b.charged, b.hit_bytes, b.used), (8, 4, 4))

    def test_retry_must_reserve(self):
        with (
            patch("urllib.request.urlopen", side_effect=OSError("test")) as mock,
            patch("time.sleep"),
        ):
            with self.assertRaises(ValueError):
                Budget(7, 4).read("https://example.org/a", 0, 4)
            self.assertEqual(mock.call_count, 1)

    def test_report_consistency(self):
        p = Path(__file__).resolve().parents[1] / "docs/suite.json"
        data = json.loads(p.read_text())
        self.assertEqual(len(data["rows"]), 40)
        for key in data["cases"]:
            rows = [r for r in data["rows"] if r["prompt"] == key]
            self.assertEqual(len({r["expert"] for r in rows}), 8)
            for r in rows:
                ids = r["active"]
                self.assertEqual(ids, sorted(set(ids)))
                self.assertTrue(all(0 <= i < 4096 for i in ids))
                m = r["methods"]["paged_c"]
                self.assertEqual(m["bytes"], 4096 * len(ids) + 8192 * len({i // 32 for i in ids}))
                self.assertLess(m["max_abs_error"], 2e-4)


@unittest.skipUnless(_cpu, "requires C extension")
class ResearchTests(unittest.TestCase):
    def test_rans(self):
        from pagemoe.scale_codec import decode, encode, fit

        rng = np.random.default_rng(95)
        a = rng.integers(118, 123, size=8192, dtype="u1")
        table = fit(np.bincount(a, minlength=256))
        a[:256] = np.arange(256)
        record = encode(a, table)
        self.assertLess(len(record), len(a))
        self.assertEqual(decode(record, table, len(a)), bytes(a))
        for bad in (b"", record[:-1], record + b"x"):
            with self.assertRaises(ValueError):
                decode(bad, table, len(a))
        with self.assertRaises(ValueError):
            _cpu.codec(a, bytes(512), 8192, False)
        noise = rng.integers(0, 256, size=8192, dtype="u1")
        self.assertEqual(encode(noise, table), bytes(noise))

    def test_dispatch_matches(self):
        rng = np.random.default_rng(24)
        x = rng.normal(size=64).astype("f")
        p = rng.integers(256, size=(1031, 32), dtype="u1")
        s = np.full(1031, 0x3D80, dtype="<u2")
        self.assertEqual(_cpu.affine(x, p, s, s, True), _cpu.affine(x, p, s, s, False))

    def test_speed_report(self):
        from pagemoe.bench import timing

        self.assertEqual(timing([200, 300, 400], 405)["decode_tps"], 10)
        self.assertIsNone(timing([150], 151)["decode_tps"])
        with self.assertRaises(ValueError):
            timing([30, 30], 31)
        data = json.loads((Path(__file__).resolve().parents[1] / "docs/response.json").read_text())
        self.assertEqual(len(data["trials"]), 18)
        for row in data["trials"]:
            self.assertEqual(len(row["ids"]), 24)
            self.assertAlmostEqual(
                timing(row["token_ms"], row["total_ms"])["decode_tps"], row["decode_tps"]
            )
            peers = [item for item in data["trials"] if item["prompt"] == row["prompt"]]
            self.assertTrue(all(r["ids"] == row["ids"] for r in peers))

    def test_cache_installer(self):
        import hashlib

        from pagemoe import qwen
        from pagemoe.resources import RESERVE
        from types import SimpleNamespace

        spec = SimpleNamespace(base="https://example.org/", files={"bin": (3, hashlib.sha256(b"abc").hexdigest())})
        with tempfile.TemporaryDirectory() as d, patch("pagemoe.resources.volume") as volume:
            with patch("urllib.request.urlopen") as req:
                volume.return_value = (1, RESERVE+2)
                with self.assertRaisesRegex(ValueError, "512 MiB reserve"):
                    qwen.prepare(Path(d), spec)
                req.assert_not_called()
                volume.return_value = (1, RESERVE+3)
                req.return_value.__enter__.return_value.read.return_value = b"abc"
                qwen.prepare(Path(d), spec)
                qwen.prepare(Path(d), spec)
                req.assert_called_once()
                with qwen.checked("bin", d, spec) as data:
                    self.assertEqual(bytes(data), b"abc")
