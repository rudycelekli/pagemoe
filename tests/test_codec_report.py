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
