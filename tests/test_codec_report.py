import json
from pathlib import Path
import unittest

from research.codec_report import followup, render, summarize


class TestCodecReport(unittest.TestCase):
    def setUp(self):
        self.ergo = json.loads(Path("results/codec-ergo.json").read_bytes())
        self.chrome = json.loads(Path("results/codec-browser.json").read_bytes())

    def test_public_figures(self):
        render()
        stats, digests = summarize(self.ergo, self.chrome)
        self.assertEqual([r["wins"] for r in stats["tiles"]], [24]*3)
        self.assertEqual(stats["tiles"][0]["projected"], 20273069056)
        self.assertEqual(stats["browser"]["4-1"]["matched"], 39)
        data = json.loads(Path("results/codec-free.json").read_bytes())
        results = followup(data, digests)["formats"]
        self.assertEqual([r["matches"] for r in results.values()], [8, 1, 3])
        data["trials"][1]["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            followup(data, digests)

    def test_reject_unequal_budget(self):
        next(iter(self.ergo["tiles"].values()))["trials"][0]["pair"]["bytes"] += 1
        with self.assertRaises(ValueError):
            summarize(self.ergo, self.chrome)

    def test_reject_missing_or_shifted_trajectory(self):
        row = self.chrome["trials"][1]["rows"][2]
        row["ids"][0] += 1
        with self.assertRaises(ValueError):
            summarize(self.ergo, self.chrome)
        row["ids"][0] -= 1
        row["tokens"].pop()
        with self.assertRaises(ValueError):
            summarize(self.ergo, self.chrome)

    def test_half_scale_control(self):
        from statistics import mean
        control = json.loads(Path("results/codec-half.json").read_bytes())
        self.assertEqual(control["wasm"], "b3edd400d4ee4819b944f835ac1ba5b7b6eb3875ec330626183b472aeb9405cd")
        for k in ("browser", "platform", "engine", "prompts"):
            self.assertEqual(control[k], self.chrome[k])
        ref, half = control["trials"]
        normal = next(t for t in self.chrome["trials"] if (t["bits"], t["mode"]) == (4, 1))
        self.assertEqual((4, 1, normal["bytes"]), (half["bits"], half["mode"], half["bytes"]))
        self.assertNotEqual(normal["sha256"], half["sha256"])
        self.assertEqual(len(half["rows"]), 6)
        self.assertEqual(len(ref["rows"]), 6)
        hits, losses = [], []
        for r, h, orig in zip(ref["rows"], half["rows"], self.chrome["trials"][0]["rows"]):
            self.assertEqual(r["tokens"], orig["tokens"])
            self.assertEqual(h["ids"], orig["ids"])
            self.assertEqual(len(h["tokens"]), len(orig["tokens"]))
            self.assertEqual(len(h["nll"]), len(orig["tokens"]))
            hits.extend(a == b for a, b in zip(h["tokens"], orig["tokens"]))
            losses.extend(h["nll"])
        self.assertEqual(sum(hits), 42)
        self.assertAlmostEqual(mean(losses), 1.22477132)
