import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.batch import batch, verify
from pagemoe.bench import timing
from pagemoe.prefill import checkpoint, compare
from pagemoe.qwen import Decoder, decode_rows

try:
    from pagemoe import _cpu
except ImportError:
    _cpu = None


def fixture():
    """Two layers so a look-ahead error in layer zero reaches layer one's KV."""
    m = Decoder.__new__(Decoder)
    m.spec = replace(MODELS["smol"], layers=2, dim=64, heads=2, kv=1)
    m.fp16 = True
    m.parallel = False
    m.tile = 8
    m.affine = _cpu.affine
    m.tokenizer = SimpleNamespace(decode=str)
    m.ids = lambda text: [ord(c) % 64 for c in text]
    m.w = {}
    rng = np.random.default_rng(193)

    def matrix(name, rows, width):
        m.w[name + ".weight"] = rng.integers(0, 256, (rows, width), dtype="u1")
        m.w[name + ".scales"] = np.full((rows, width // 64), 2**-10, "<f2")
        m.w[name + ".biases"] = np.full((rows, width // 64), -0.125, "<f2")

    matrix("model.embed_tokens", 64, 128)
    m.w["model.norm.weight"] = np.ones(128, "f")
    for i in range(2):
        prefix = f"model.layers.{i}."
        for key in ("input_layernorm", "post_attention_layernorm"):
            m.w[prefix + key + ".weight"] = np.ones(128, "f")
        for key in ("q", "k", "v", "o"):
            matrix(prefix + "self_attn." + key + "_proj", 64 if key in ("k", "v") else 128, 128)
        for key in ("up", "gate", "down"):
            matrix(prefix + "mlp." + key + "_proj", 128, 128)
    return m


@unittest.skipUnless(_cpu, "requires native extension")
class TileTests(unittest.TestCase):
    def test_packed_matrix_variants(self):
        rng = np.random.default_rng(99)
        x = rng.standard_normal((8, 192)).astype("f")
        for bits, half in [(4, False), (4, True), (8, True)]:
            # Uneven row partitioning, and all possible tail sizes.
            p = rng.integers(0, 256, (517, 192 * bits // 8), dtype="u1")
            s = rng.uniform(-0.005, 0.005, (517, 3)).astype("f")
            b = rng.uniform(-0.1, 0.1, (517, 3)).astype("f")
            if half:
                s, b = s.astype("<f2"), b.astype("<f2")
            else:
                s, b = [(a.view("<u4") >> 16).astype("<u2") for a in (s, b)]
            expected = x @ decode_rows(p, s, b, bits, half).T
            for n in range(1, 9):
                result = _cpu.affine(x[:n], p, s, b, True, bits, half, n)
                actual = np.frombuffer(result, "f").reshape(n, 517)
                np.testing.assert_allclose(actual, expected[:n], atol=3e-5, rtol=1e-5)

    def test_tile_buffer_bounds(self):
        for n, width in [(65, 64), (-1, 64), (3, 64), (8, 0), (4, 252), (2, 63)]:
            with self.assertRaises(ValueError):
                _cpu.affine(bytes(width * 4), bytes(32), bytes(2), bytes(2), False, 4, False, n)

    def test_causal_attention_and_nonzero_offset(self):
        m = fixture()
        ids = list(range(3, 14))
        expected = m.allocate(len(ids))
        m.tile = 0
        for pos, token in enumerate(ids):
            original = m.step(token, pos, expected, True)
        m.tile = 8
        actual = m.allocate(len(ids))
        actual.fill(np.nan)
        m._chunk(ids[:3], 0, actual, False)
        logits = m._chunk(ids[3:], 3, actual, True)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
        np.testing.assert_allclose(logits, original, rtol=1e-5, atol=2e-6)
        before = actual.copy()
        m._chunk(ids[3:-1] + [29], 3, actual, True)
        np.testing.assert_array_equal(actual[:, :, :-1], before[:, :, :-1])
        self.assertFalse(np.array_equal(actual[:, :, -1], before[:, :, -1]))

    def test_reuse_rewind_and_duplicate(self):
        m = fixture()
        prompts = ["one two three", "other", "one two", "one two three", "one two four"]
        m.tile = 0
        baseline = batch(m, prompts, 6, reuse=False)
        for width in range(1, 9):
            m.tile = width
            verify(baseline, batch(m, prompts, 6))


class EvaluationTests(unittest.TestCase):
    def test_mismatch_rejected(self):
        model = SimpleNamespace(ids=lambda p: [1])
        with patch("pagemoe.prefill.trial", side_effect=[
            {}, {}, {"ids": [1, 2], "first_ms": 2, "decode_tps": 5}, {"ids": [1, 3]}
        ]), patch("builtins.print"):
            model.spec = SimpleNamespace(name="test")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                compare(model, 1, 2)

    @patch("pagemoe.prefill.fingerprint", return_value="fixture")
    def test_resume_validates_content_settings_and_build(self, fingerprint):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def fail():
                self.fail("completed model should not run")
            settings = {"rounds": 2}
            checkpoint(root, "smol", settings, lambda: {"ok": True})
            self.assertEqual(checkpoint(root, "smol", settings, fail), {"ok": True})
            with self.assertRaises(ValueError):
                checkpoint(root, "smol", {"rounds": 3}, fail)
            fingerprint.return_value = "another build"
            with self.assertRaises(ValueError):
                checkpoint(root, "smol", settings, fail)
            fingerprint.return_value = "fixture"
            path = root / "smol.json"
            path.write_text(path.read_text().replace("true", "false"))
            with self.assertRaises(ValueError):
                checkpoint(root, "smol", settings, fail)

    def test_recorded_timings(self):
        data = json.loads((Path(__file__).resolve().parents[1] / "docs/prefill.json").read_text())
        self.assertEqual(set(data["reports"]), {"smol", "qwen25", "coder", "qwen3", "deepseek"})
        for key, record in data["reports"].items():
            self.assertEqual(record["revision"], MODELS[key].revision)
            pairs = {}
            for row in record["trials"]:
                self.assertEqual(len(row["ids"]), len(row["token_ms"]))
                self.assertGreaterEqual(len(row["ids"]), 2)
                metrics = timing(row["token_ms"], row["total_ms"])
                for field, value in metrics.items():
                    self.assertAlmostEqual(row[field], value)
                pair = pairs.setdefault((row["prompt"], row["round"]), {})
                self.assertNotIn(row["tile"], pair)
                pair[row["tile"]] = row["ids"]
            self.assertEqual(len(pairs), data["rounds"] * len(data["prompts"]))
            for pair in pairs.values():
                self.assertEqual(pair[0], pair[8])
            for label, width in (("original", 0), ("tiled", 8)):
                for field, observed in record["medians"][label].items():
                    values = [r[field] for r in record["trials"] if r["tile"] == width]
                    self.assertAlmostEqual(observed, np.median(values))
