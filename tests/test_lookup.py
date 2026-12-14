import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pagemoe.batch import batch, verify
from pagemoe.lookup import decode, propose
from pagemoe.window import WeightWindow
from test_prefill import fixture, _cpu
from test_window import write


class Script:
    """One-based output tokens, with zero as EOS. Catch any stale rejected KV."""
    spec = SimpleNamespace(eos=(0,))
    tile = 8

    def __init__(self, prompt, script):
        self.prompt = list(prompt)
        self.script = list(script)

    def _chunk(self, tokens, start, kv, predict, *, greedy_rows):
        self.assert_prefix(start, kv)
        kv[start:start+len(tokens)] = tokens
        i = start-len(self.prompt)+1
        return (self.script + [0]*8)[i:i+len(tokens)]

    def step(self, token, pos, kv, predict):
        choice = self._chunk([token], pos, kv, predict, greedy_rows=True)[0]
        return np.eye(64)[choice]

    def assert_prefix(self, pos, kv):
        if kv[:pos] != (self.prompt+self.script)[:pos]:
            raise AssertionError("read stale speculative positions")


class LookupTests(unittest.TestCase):
    def test_consensus_length_and_overlap(self):
        self.assertEqual(propose([1, 2, 3, 4, 1, 2], 2), [3, 4])
        self.assertEqual(propose([1, 2, 3, 4, 1, 2, 3, 6, 1, 2], 5), [3])
        self.assertEqual(propose([1, 2, 3, 4, 1, 2, 5, 1, 2], 5), [])
        self.assertEqual(propose([1, 2, 3, 4, 1, 2, 5, 4, 1, 2], 2), [5, 4])
        self.assertEqual(propose([7, 8, 7, 8], 7), [7, 8])
        self.assertEqual(propose([2, 2], 7), [])
        self.assertEqual(propose([1, 2, 1, 2], 0), [])

    def test_every_rejection_depth_and_eos(self):
        for match in range(8):
            prompt = [9, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            for tail in ([11, 12, 13], [], [0, 12]):
                seq = [1]+list(range(2, 2+match))+tail
                for limit in (1, 2, 7, 8, 9, 15):
                    expected = seq[:seq.index(0)] if 0 in seq else seq
                    stats = dict(passes=0, drafted=0, accepted=0, rejected=0, blocks=0, spans=[])
                    kv = prompt + [-1]*limit
                    output = list(decode(Script(prompt, seq), prompt, limit, kv, seq[0], stats))
                    self.assertEqual(output, expected[:limit])
                    self.assertEqual(len(kv), len(prompt)+limit)
                    self.assertEqual(stats["passes"] + stats["accepted"],
                                     len(output) - int(len(output) == limit))
        self.assertEqual(list(decode(Script([], []), [], 3, [], 0, {})), [])

    def test_streamed_argmax_ties_tail_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tensors = {"h." + key: np.zeros((11, stride), dtype)
                       for key, stride, dtype in [("weight", 64, "u1"), ("scales", 1, "f"), ("biases", 1, "f")]}
            w = WeightWindow(root, write(root, tensors), 1)
            self.addCleanup(w.close)
            w.buffer = w.buffer[:4*68]  # three blocks, final one short
            scores = np.full((3, 11), -100, "f")
            scores[0, [3, 4, 10]] = -1
            scores[1, 10] = -2
            scores[2, 5] = -3

            def run():
                blocks = iter([scores[:, i:i+4].tobytes() for i in range(0, 11, 4)])
                return w.project("h", 3, lambda *args: next(blocks), top1=True)

            np.testing.assert_array_equal(run(), [3, 10, 5])
            for invalid in (np.inf, -np.inf, np.nan):
                scores[0, 8] = invalid
                with self.assertRaises(ArithmeticError):
                    run()

    @unittest.skipUnless(_cpu, "requires native extension")
    def test_rejected_kv_never_leaks_across_prefixes(self):
        m = fixture()
        prompts = ["alpha", "alphabet", "alpha", "z", "alpha beta"]
        baseline = batch(m, prompts, 10, reuse=False)
        with tempfile.TemporaryDirectory() as d:
            for streamed in (False, True):
                if streamed:
                    root = Path(d)
                    m.window = WeightWindow(root, write(root, m.w), 1)
                    m.w = m.window.vectors
                    self.addCleanup(m.close)
                m.lookup = True
                for width in (2, 4, 8):
                    m.tile = width
                    # Force speculative writes at every available position.
                    with patch("pagemoe.lookup.propose", side_effect=lambda h, n: [23]*n):
                        actual = batch(m, prompts, 10)
                    verify(baseline, actual)
                    self.assertTrue(any(r["lookup"]["rejected"] for r in actual["responses"]))


class EvidenceTests(unittest.TestCase):
    docs = Path(__file__).resolve().parents[1] / "docs"

    def test_paired_outputs_and_payload_identity(self):
        from pagemoe.adapters import MODELS
        from pagemoe.bench import timing
        from research.lookup import PROMPTS, LIMIT, check

        data = json.loads((self.docs / "lookup.json").read_text())
        self.assertEqual(data["prompts"], PROMPTS)
        self.assertEqual(data["limit"], LIMIT)
        self.assertEqual(data["reports"].keys(), {"smol", "qwen25", "coder", "qwen3", "deepseek"})
        for key, report in data["reports"].items():
            self.assertEqual(report["revision"], MODELS[key].revision)
            self.assertEqual(report["capacity"], 8 << 20)
            self.assertLessEqual(report["peak_payload"], report["capacity"])
            pairs = report["trials"]
            self.assertEqual([(x["task"], x["round"]) for x in pairs],
                             [(task, r) for r in (0, 1) for task in PROMPTS])
            for pair in pairs:
                check(pair)
                self.assertEqual(len(pair["prefixes"]), len(pair["lookup"]["ids"]))
                for name in ("greedy", "lookup"):
                    row = pair[name]
                    self.assertEqual(len(row["ids"]), len(row["token_ms"]))
                    self.assertLessEqual(row["token_ms"][-1], row["total_ms"])
                    for k, v in timing(row["token_ms"], row["total_ms"]).items():
                        self.assertAlmostEqual(v, row[k])
                # Corrupt one measured field at a time. The gate must reject all three.
                for field in ("ids", "payload_bytes", "stats"):
                    bad = copy.deepcopy(pair)
                    if field == "ids":
                        bad["lookup"]["ids"][0] += 1
                    elif field == "payload_bytes":
                        bad["lookup"][field] -= 1
                    else:
                        bad["lookup"]["stats"]["accepted"] += 1
                    with self.assertRaises(ValueError):
                        check(bad)

    def test_answer_grades_are_separate_from_parity(self):
        from research.lookup_tasks import TASKS, MODES, LIMIT

        data = json.loads((self.docs / "lookup-tasks.json").read_text())
        self.assertEqual(len(data["rows"]), len(TASKS))
        for (key, prompt, expected), row in zip(TASKS, data["rows"]):
            self.assertEqual((row["task"], row["prompt"], row["expected"]), (key, prompt, expected))
            self.assertEqual(row["exact"], row["output"].strip() == expected)
            ids = row["modes"]["mapped"]["ids"]
            for name in MODES:
                self.assertEqual(row["modes"][name]["ids"], ids)
            self.assertEqual(row["stop"], "eos" if len(ids) < LIMIT else "limit")


class RepairTests(unittest.TestCase):
    def test_transfer_and_rollback(self):
        from pagemoe.lookup import repair
        source = [1,2,3,4,5,6,7,8,3,10,11,12,13,14,3,16]
        observed = [1,2,23,4,5,6,7]
        self.assertEqual(repair(source, observed, 3), [8,23,10])
        self.assertEqual(repair(source, observed, 3, False), [8,3,10])
        observed += [8,3,10,11,12]
        self.assertEqual(repair(source, observed, 4), [13,14,3,16])
        self.assertEqual(repair([1,2,3,4,1,2,3,5],[1,2,3],3), [])

    def test_mistaken_transfer_does_not_override_target(self):
        prompt = [1,2,3,4,5,6,7,8,3,10,11,12,13,14,3,16]
        for alt in (0,3,23,29):
            seq = [1,2,23,4,5,6,7,8,alt,10,11,12,13,14,3,16]
            model = Script(prompt, seq)
            model.lookup = "repair"
            for cap in range(1,19):
                stats = dict(passes=0, drafted=0, accepted=0, rejected=0, blocks=0, spans=[])
                output = list(decode(model, prompt, cap, prompt+[-1]*cap, seq[0], stats))
                expected = seq[:seq.index(0)] if 0 in seq else seq
                self.assertEqual(output, expected[:cap])
