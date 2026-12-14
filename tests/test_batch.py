import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.batch import batch, verify
from pagemoe.engine import Ergo
from pagemoe.pages import Pages, dense
from pagemoe.qwen import Decoder, decode_rows
from test_integration import checkpoint

try:
    from pagemoe import _cpu
except ImportError:
    _cpu = None


class Toy(Decoder):
    """Each prediction depends on the entire cache prefix and absolute position."""

    def __init__(self):
        self.spec = SimpleNamespace(eos=(0,))
        self.tokenizer = SimpleNamespace(decode=str)

    def ids(self, prompt):
        return list(map(ord, prompt))

    def allocate(self, length):
        return np.full(length, -99)

    def step(self, token, pos, kv, predict):
        kv[pos] = token
        if predict:
            return np.eye(17)[(sum(kv[:pos + 1]) + pos) % 17]


class BatchTests(unittest.TestCase):
    def test_duplicates_branches_and_shortening(self):
        prompts = ["red", "blue", "really", "red", "a", "re", "alphabet", "redder"]
        a = batch(Toy(), prompts, 6, False)
        b = batch(Toy(), prompts, 6)
        verify(a, b)
        self.assertGreater(b["reused"], 0)
        self.assertEqual(a["kv_bytes"], b["kv_bytes"])
        b["responses"][0]["generated"].append(-1)
        with self.assertRaises(ValueError):
            verify(a, b)

    def test_limits_and_special_tokens(self):
        for inputs in [[], [""], ["a", "b" * 1024]]:
            with self.assertRaises(ValueError):
                batch(Toy(), inputs, 1)
        for spec in MODELS.values():
            for value in (" ", "<|im_end|>", "<｜User｜>"):
                with self.assertRaises(ValueError):
                    spec.chat(value)

    def test_ergo_ragged_eos_sliding_window(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint(Path(d))
            model = Ergo(d, 1, native=bool(_cpu))
            self.addCleanup(model.pages.close)
            prompts = [[4, 6], [44], [12, 7, 9, 11, 8]]
            model.c["eos_token_id"] = int(model.forward(prompts[0]).argmax())
            a = [list(model.generate(ids, 6)) for ids in prompts]
            self.assertEqual(len(a[0]), 1)
            self.assertGreater(max(map(len, a)), 1)
            model.reset()
            self.assertEqual(model.generate_many(prompts, 6), a)
            self.assertEqual(model.position, 0)
            self.assertEqual(model.generate_many(prompts[::-1], 6), a[::-1])
            for invalid in [[], [[]], [[-1]], [[64]], [[1] * 20]]:
                with self.assertRaises(ValueError):
                    model.generate_many(invalid, 2)

    @unittest.skipUnless(_cpu, "requires C extension")
    def test_grouped_union(self):
        rng = np.random.default_rng(99)
        w = rng.integers(0, 256, (128, 64), dtype="u1")
        scales = rng.integers(118, 126, (128, 4), dtype="u1")
        x = np.zeros((3, 128), "f")
        x[0, [0, 3, 32]] = [1, -2, 4]
        x[2, [3, 35, 37]] = [-3, 2, 5]
        pages = Pages(io.BytesIO(), w, scales)
        got, stats = pages.apply(x, native=True)
        self.assertEqual(stats["bytes"], 5 * 64 + 2 * 128)
        np.testing.assert_array_equal(got, dense(x, w, scales))
        for ids in [bytes(0), bytes(3), b"\xff"*4]:
            with self.assertRaises(ValueError):
                _cpu.grouped(bytes(4), bytes(1), bytes(2), ids, 2)

    @unittest.skipUnless(_cpu, "requires C extension")
    def test_fp16_scales_and_invalid_bitwidths(self):
        rng = np.random.default_rng(75)
        x = rng.standard_normal(128).astype("f")
        s = np.array([[0.1, -0.03], [0, 2**-24]], "<f2")
        b = np.array([[-0.25, 0.5], [-1.5, 0]], "<f2")
        for bits in [4, 8]:
            packed = rng.integers(0, 256, (2, 16 * bits), dtype="u1")
            ref = decode_rows(packed, s, b, bits, True) @ x
            got = np.frombuffer(_cpu.affine(x, packed, s, b, False, bits, True), "f")
            np.testing.assert_allclose(got, ref, atol=1e-4)
        for bits in [0, 3, 16]:
            with self.assertRaises(ValueError):
                _cpu.affine(x, packed, s, b, False, bits, True)

    def test_reports(self):
        reports = json.loads((Path(__file__).resolve().parents[1] / "docs/models.json").read_text())
        self.assertEqual({m["key"] for m in reports}, {"smol", "qwen25", "coder", "qwen3", "deepseek"})
        for m in reports:
            spec = MODELS[m["key"]]
            self.assertEqual(m["reference"]["revision"], spec.revision)
            self.assertEqual(m["revision"], spec.revision)
            self.assertEqual(len(m["trials"]), 2)
            for ref in m["reference"]["results"]:
                self.assertLess(ref["max_logit_error"], 0.05)
                self.assertTrue(ref["tokens"])
            for trial in m["trials"]:
                a, b = trial["independent"], trial["shared"]
                verify(a, b)
                self.assertEqual(len(b["responses"]), 3)
                self.assertEqual(b["reused"], sum(r["reused"] for r in b["responses"]))
                self.assertGreater(b["reused"], 0)
                length = max(r["prompt_tokens"] for r in a["responses"]) + m["limit"]
                self.assertEqual(b["kv_bytes"], length * spec.kv_bytes)
