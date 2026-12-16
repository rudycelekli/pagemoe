import json
import unittest
from research.pro_report import ROOT, analyze, generate
from research.pro_trial import vote, prompt


class ProTests(unittest.TestCase):
    def test_majority(self):
        a = [0.5, 0.3, 0.2]
        b = [0.1, 0.7, 0.2]
        c = [0.15, 0.05, 0.8]
        self.assertEqual(vote([a, a]), 0)
        self.assertEqual(vote([a, a, c]), 0)
        self.assertEqual(vote([a, b, b]), 1)
        self.assertEqual(vote([a, b, c]), 2)
        with self.assertRaises(ValueError):
            vote([a, b])
        self.assertIn("B. cat", prompt("Which?", ["bird", "cat", "dog"]))

    def test_pilot(self):
        self.assertEqual(generate()["n"], 70)
        data = json.loads((ROOT / "results/pro-pilot.json").read_bytes())
        row = data["decisions"][0]
        row["used"] = 5 - row["used"]
        with self.assertRaises(ValueError):
            analyze(data)
        row["used"] = 5 - row["used"]
        row["pred"] = (row["pred"] + 1) % row["n"]
        with self.assertRaises(ValueError):
            analyze(data)
