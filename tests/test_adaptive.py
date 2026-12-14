import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pagemoe.adaptive import AdaptiveReads, LayerPolicy, PromptReuse
from pagemoe.adapters import MODELS
from pagemoe.batch import batch, parallel_batch, verify
from pagemoe.qwen import Decoder, session
from pagemoe.window import WeightWindow
from test_prefill import fixture, _cpu
from test_window import write

ROOT = Path(__file__).resolve().parents[1]


def sample(policy, standard, parallel, count=6):
    for _ in range(count):
        policy.record(parallel if policy.next_mode() else standard)


class PolicyTests(unittest.TestCase):
    def test_opposite_phase_preferences_and_fallback(self):
        adaptive = AdaptiveReads(16, cpus=3)
        one, eight = (adaptive.for_width(i) for i in (1, 8))
        sample(one, 10, 5)
        sample(eight, 9, 15)
        self.assertEqual((one.chosen, eight.chosen), (3, 0))
        self.assertIsNone(AdaptiveReads(1, cpus=8).for_width(1))
        self.assertIsNone(AdaptiveReads(8, cpus=1).for_width(2))
        self.assertEqual(AdaptiveReads(16, cpus=32).parallel, 8)

    def test_intervention_and_recovery(self):
        p = LayerPolicy(8)
        sample(p, 10, 5)
        self.assertEqual(p.chosen, 8)
        sample(p, 10, 20, 3)
        self.assertEqual(p.reason, "slowdown")
        sample(p, 10, 20)
        self.assertEqual(p.chosen, 0)
        sample(p, 10, 5, 128)
        self.assertEqual(p.reason, "periodic")
        sample(p, 10, 5)
        self.assertEqual(p.chosen, 8)
        self.assertEqual(p.switches, 3)
        self.assertEqual(sum(p.counts.values()), 149)

    def test_margin_spike_and_memory_bound(self):
        p = LayerPolicy(4)
        sample(p, 10, 9.3)
        self.assertEqual(p.chosen, 0)
        p.record(1000)
        sample(p, 10, 9.3, 8)
        self.assertEqual(p.reviews, 1)
        sample(p, 10, 9.3, 5000)
        self.assertEqual(len(p.events), 12)
        for t in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                p.record(t)


@unittest.skipUnless(_cpu, "needs native CPU module")
class RuntimeTests(unittest.TestCase):
    def test_invalid_modes_before_loading(self):
        for settings in (dict(adaptive=True), dict(window_mib=1, adaptive=True, readers=1)):
            with self.assertRaises(ValueError):
                Decoder(Path("no-files-required"), **settings)

    def test_decisions_do_not_change_kv_logits_or_bytes(self):
        m = fixture()
        m.parallel = True
        rng = np.random.default_rng(144)
        # Force actual parallel splits in every MLP, including uneven tails.
        for i in range(m.spec.layers):
            for proj in ("gate", "up", "down"):
                prefix = f"model.layers.{i}.mlp.{proj}_proj."
                rows, width = (128, 576) if proj == "down" else (576, 128)
                m.w[prefix+"weight"] = rng.integers(0, 256, (rows, width), dtype="u1")
                m.w[prefix+"scales"] = np.full((rows, width//64), 2**-10, "<f2")
                m.w[prefix+"biases"] = np.full((rows, width//64), -0.125, "<f2")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m.window = WeightWindow(root, write(root, m.w), 1)
            m.w = m.window.vectors
            try:
                def evaluate():
                    kv = m.allocate(25)
                    outputs = []
                    before = m.window.bytes_read
                    for pos in range(0, 25, 5):
                        outputs.append(m._chunk([7]*5, pos, kv, True))
                    return np.array(outputs), kv, m.window.bytes_read - before

                baseline = evaluate()
                m.adaptive = AdaptiveReads(_cpu.MAX_READERS, cpus=8)
                optimized = evaluate()
                for left, right in zip(baseline, optimized):
                    np.testing.assert_array_equal(left, right)
                if _cpu.MAX_READERS >= 8:
                    self.assertGreaterEqual(m.adaptive.stats()["widths"]["5"]["parallel_layers"], 3)
                prompts = ["a cat", "a dog", "a horse"]
                verify(batch(m, prompts, 4, reuse=False), parallel_batch(m, prompts, 4, 2))
            finally:
                m.close()

    def test_prefix_boundaries_lookup_and_cancellation(self):
        m = fixture()
        m.lookup = True
        reuse = PromptReuse(m, 1)
        for prompt, common in (("abcdabcd", 0), ("abcdabcd", 7), ("abcd", 3),
                               ("abcdx", 4), ("xyz", 0), ("xyzxyzxyz", 3)):
            expected = list(m.generate(prompt, 6))
            self.assertEqual(list(reuse.generate(prompt, 6)), expected)
            self.assertEqual(reuse.reused, common)
        interrupted = reuse.generate("xy123", 6)
        next(interrupted)
        interrupted.close()
        self.assertFalse(reuse.previous)
        self.assertEqual(list(reuse.generate("xyz", 6)), list(m.generate("xyz", 6)))
        self.assertEqual(reuse.reused, 0)
        reuse.clear()
        self.assertIsNone(reuse.kv)

    def test_budget_overflow_and_clear(self):
        m = fixture()
        # Force the retention budget below a valid single request.
        reuse = PromptReuse(m, 1)
        self.assertLessEqual(reuse.capacity*m.spec.kv_bytes, 1 << 20)
        reuse.capacity = 9
        list(reuse.generate("abc", 4))
        self.assertIsNotNone(reuse.kv)
        self.assertEqual(list(reuse.generate("abcdef", 5)), list(m.generate("abcdef", 5)))
        self.assertIsNone(reuse.kv)
        self.assertFalse(reuse.previous)
        with patch("builtins.input", side_effect=["abc", "abcd", "/clear", "abc", "/quit"]), \
                patch("builtins.print") as out:
            session(m, 3, stats=True, reuse_mib=1)
        messages = [str(c.args[0]) for c in out.call_args_list]
        self.assertEqual(sum("0 prefix tokens reused" in s for s in messages), 2)
        self.assertTrue(any("3 prefix tokens reused" in s for s in messages))


class AdaptiveEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "docs/adaptive.json").read_text())

    def test_study(self):
        from research.adaptive import EXPECTED, LIMIT, PROMPTS, REUSE_MIB, validate

        self.assertEqual(self.data["prompts"], PROMPTS)
        self.assertEqual(self.data["expected"], EXPECTED)
        self.assertEqual(self.data["limit"], LIMIT)
        self.assertEqual(self.data["reuse_mib"], REUSE_MIB)
        self.assertEqual(set(self.data["reports"]), {"qwen3-4b", "deepseek"})
        for key, report in self.data["reports"].items():
            self.assertEqual(report["revision"], MODELS[key].revision)
            self.assertEqual(validate(report["processes"], MODELS[key]), report["ids_per_process"])

    def test_corrupt_experiment(self):
        from research.adaptive import validate

        for key, value in (("ids", [1]), ("reused", 100), ("first_ms", -1),
                           ("output", "wrong"), ("payload_bytes", 0)):
            rows = copy.deepcopy(self.data["reports"]["qwen3-4b"]["processes"])
            rows[5]["runs"][2][key] = value
            with self.assertRaises(ValueError):
                validate(rows, MODELS["qwen3-4b"])
        rows = copy.deepcopy(self.data["reports"]["deepseek"]["processes"])
        rows[2]["policy"]["widths"]["1"]["parallel_layers"] += 1
        with self.assertRaisesRegex(ValueError, "layer"):
            validate(rows, MODELS["deepseek"])

    def test_one_mib_check(self):
        row = json.loads((ROOT / "results/adaptive-1mib.json").read_text())
        self.assertEqual(row["revision"], MODELS["qwen3-4b"].revision)
        self.assertTrue(row["identical"])
        self.assertEqual(row["window"]["capacity_bytes"], 1 << 20)
        self.assertTrue(0 < row["window"]["peak_payload_bytes"] <= 1 << 20)
        self.assertEqual(row["responses"][0]["generated"], [44, 1561])
        self.assertEqual(row["responses"][0]["text"], "Mars")
        self.assertGreater(row["adaptive"]["widths"]["1"]["reviews"], 0)
