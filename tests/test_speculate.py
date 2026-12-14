import copy
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pagemoe.batch import batch, verify
from pagemoe.residency import Residency, MIB
from pagemoe.speculate import ScanCost, decode, worthwhile
from pagemoe.window import WeightWindow
from research.duel import compare, MODES, LIMIT
from test_lookup import Script
from test_prefill import fixture, _cpu
from test_window import write


class Draft:
    tile = 3
    spec = SimpleNamespace(eos=(0,))

    def __init__(self, picks, prompt, answer):
        self.picks = picks
        self.prompt = prompt
        self.answer = answer

    def allocate(self, n):
        self.kv = [-1]*n
        return self.kv

    def _chunk(self, chunk, start, kv, predict):
        # The first draft position after a correction must see only the
        # committed prefix. The draft can then condition on its own guesses.
        if start + len(chunk) > len(kv):
            raise AssertionError("draft overflow")
        kv[start:start+len(chunk)] = chunk
        i = start+len(chunk)-len(self.prompt)
        if not predict:
            return
        if i and kv[len(self.prompt)+i-1] == self.answer[i-1]:
            if kv[:len(self.prompt)+i] != self.prompt+self.answer[:i]:
                raise AssertionError("stale draft KV")
        logits = np.zeros(64, "f")
        logits[self.picks[i]] = 20
        return logits


class VerificationTests(unittest.TestCase):
    def test_rejection_at_every_depth_and_early_stop(self):
        prompt = [7]*11
        for limit in (1, 2, 3, 7, 11, 16):
            for rejection in range(1, 9):
                for eos in (1, 2, 5, 15, 17):
                    truth = list(range(1, eos)) + [0]*20
                    # After a bad guess, keep drafting incorrect IDs until a
                    # correction is provided. The next verified pass restarts.
                    target = Script(prompt, truth)
                    picks = truth.copy()
                    picks[rejection:] = [44]*(len(picks)-rejection)
                    target.draft = Draft(picks, prompt, truth)
                    target.draft_tokens = 7
                    target.window = target.scan_cost = None
                    stats = dict(passes=0, drafted=0, accepted=0, spans=[], draft_s=0)
                    kv = prompt+[-1]*limit
                    out = list(decode(target, prompt, limit, kv, truth[0], stats))
                    self.assertEqual(out, truth[:min(limit, eos-1)])
                    self.assertEqual(len(kv), len(prompt)+limit)
                    self.assertEqual(stats["accepted"]+stats["passes"], len(out)-int(len(out)==limit))

    def test_rate_rule_and_storage_discount(self):
        cost = ScanCost()
        for _ in range(64):
            cost.sample(100)
        cost.record(100, read=9, single=1, wide=3, width=5)
        cold, hot = cost.marginal(0), cost.marginal(6400)
        self.assertAlmostEqual(cold, .05)
        self.assertAlmostEqual(hot, .5)
        self.assertTrue(worthwhile(.3, 1, 1, 0, cold))
        self.assertFalse(worthwhile(.3, 1, 1, 0, hot))
        self.assertFalse(worthwhile(.5, .01, 2, 2, .1))

    @patch("pagemoe.residency.memory_available")
    def test_pressure_evicts_before_next_scan(self, available):
        r = Residency(3)
        available.return_value = 1024*MIB + 6*MIB
        r.refresh()
        self.assertEqual(r.budget, 2*MIB)
        data = bytearray(MIB)
        for i in range(4):
            r.admit(i, [data])
        data[0] = 99
        self.assertEqual(r.get(0)[0][0], 0)
        self.assertIsNone(r.get(3))
        self.assertEqual(r.saved, MIB)
        available.return_value = 256*MIB
        r.refresh()
        self.assertEqual((r.used, len(r.blocks), r.evicted), (0, 0, 2))

    @unittest.skipUnless(_cpu, "requires native extension")
    @patch("pagemoe.residency.memory_available", return_value=2048*MIB)
    def test_native_draft_and_cache(self, available):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            target, draft = fixture(), fixture()
            prompts = ["abcdefghi", "abcdeqq", "aaaa", "b", "abcdefghi"]
            expected = batch(target, prompts, 12)
            target.window = WeightWindow(path, write(path, target.w), 1)
            self.addCleanup(target.close)
            target.w = target.window.vectors
            if getattr(_cpu, "MAX_READERS", 0):
                target.readers = min(2, _cpu.MAX_READERS)
            for fixed in (True, False):
                target.accelerate(resident_mib=1, draft=draft, fixed=fixed)
                got = batch(target, prompts, 12)
                verify(expected, got)
                self.assertGreater(target.window.residency.hits, 0)
                stats = got["responses"][0]["speculation"]
                if fixed:
                    self.assertEqual(stats["accepted"], stats["drafted"])
                    self.assertGreater(stats["accepted"], 0)
                else:
                    self.assertGreater(stats["probes"]["samples"], 0)
                    self.assertGreater(stats["accepted"]+stats["cutoffs"], 0)
                target.window.resize(2)
                self.assertEqual(target.window.residency.used, 0)
            draft.spec = replace(draft.spec, tokenizer=(0, "bad"))
            with self.assertRaises(ValueError):
                target.accelerate(draft=draft)
            target.accelerate()
            self.assertIsNone(target.window.residency)
            self.assertIsNone(target.draft)

    def test_comparison_rejects_invalid_trials(self):
        rows = [dict(mode=m, input_ids=[1, 2], ids=[3]*LIMIT,
                     window={"residency": {"hits": 1}}) for m in MODES]
        self.assertTrue(compare(rows))
        for change in (dict(input_ids=[1]), dict(ids=[2]*LIMIT), dict(ids=[]), dict(mode="unknown")):
            broken = copy.deepcopy(rows)
            broken[1].update(change)
            with self.assertRaises(ValueError):
                compare(broken)
        rows[-1]["ids"][0] = 7
        self.assertFalse(compare(rows))

@unittest.skipUnless(_cpu, "requires native extension")
class FusedTests(unittest.TestCase):
    def test_prefill_boundaries_bonus_and_early_stop(self):
        target, draft = fixture(), fixture()
        for n in (1, 3, 7, 8, 9, 15, 16, 17):
            prompt = "x"*n
            for count in (1, 2, 7, 10):
                target.accelerate()
                target.tile = 16
                expected = list(target.generate(prompt, count))
                target.accelerate(draft=draft, fixed=True, draft_tokens=7, prefill=True)
                self.assertEqual(list(target.generate(prompt, count)), expected)
                stats = target.spec_stats
                k = min(count-1, (-n)%8)
                self.assertEqual(stats.get("prefill", {}).get("accepted", 0), k)
                self.assertEqual(stats["passes"]+stats["accepted"]+k, count-1)
        target.spec = replace(target.spec, eos=(expected[0],))
        draft.spec = target.spec
        self.assertEqual(list(target.generate(prompt, 8)), [])

    def test_fused_mismatches_and_reused_prefix(self):
        target, draft = fixture(), fixture()
        draft.w["model.embed_tokens.weight"] = np.flip(draft.w["model.embed_tokens.weight"], 0).copy()
        prompts = ["abcdef", "abcdeghij", "abcdeghik", "aa", "abcdeghik"]
        expected = batch(target, prompts, 12)
        target.accelerate(draft=draft, prefill=True)
        got = batch(target, prompts, 12)
        verify(expected, got)
        spans = [r["speculation"]["prefill"] for r in got["responses"] if "prefill" in r["speculation"]]
        self.assertTrue(any(s["accepted"] < s["drafted"] for s in spans))
