import copy
import json
from pathlib import Path
from unittest import TestCase
import numpy as np

from research.science_audit import BASE, grade, advice_screen, paired, report
from research.team_rank import shortlist
from research.transfer_screen import fit, predict


def trace(name):
    return json.loads((BASE / (name + ".json")).read_bytes())


class EvidenceTests(TestCase):
    def test_replay(self):
        checked = report()
        self.assertEqual(len(checked["official"]), 2)
        self.assertEqual(len(checked["synthetic"]), 5)

    def test_reject_swaps(self):
        raw = trace("tables-relay")
        for field, value in [
            ("revision", "old"),
            ("problem", "spin"),
            ("reward", False),
            ("records", []),
            ("selected", [0, 1]),
        ]:
            with self.assertRaises(ValueError):
                grade(dict(raw, **{field: value}), "tables", "relay")
        raw["submission"]["digest"] = "e" * 64
        with self.assertRaises(ValueError):
            grade(raw, "tables", "relay")

    def test_corrupt_advice(self):
        original, transfer = trace("advice"), trace("transfer")
        data = copy.deepcopy(original)
        data["rows"][0]["advice"] = "00"
        with self.assertRaises(ValueError):
            advice_screen(data, transfer)
        data = copy.deepcopy(original)
        data["rows"][1]["id"] = data["rows"][0]["id"]
        with self.assertRaises(ValueError):
            advice_screen(data, transfer)

    def test_no_target_donor_or_answer_needed(self):
        d = dict(
            category="other", id=1, n=3, calls=[{"scores": [0.2, 0.6, 0.2]}, {"scores": [0.4, 0.4, 0.2]}]
        )
        old = [d] * 65 + [dict(category="withheld")]
        item = dict(question="Which?", options=["one", "two", "three"])
        w = fit(old, {1: item}, "withheld")
        self.assertEqual(len(w), 28)
        self.assertEqual(len(predict(item, np.array([1.0, 2.0, 3.0]), w)), 2)
        self.assertEqual(fit(old[:-1], {1: item}, "withheld"), w)

    def test_pairing(self):
        rows = [dict(pred={"team": 1, "single": 0}, answer=1)] * 6
        self.assertEqual(paired(rows, "team", "single"), dict(fixes=6, harms=0, p=0.03125))
        self.assertEqual(paired(rows, "team", "team")["p"], 1)

    def test_invalid_input_before_loading(self):
        for opts in [[], None, ["one"] * 6, ["a", "b", "c", "d", "e", " a "]]:
            with self.assertRaises(ValueError):
                shortlist(Path("/unused"), dict(question="Test", options=opts))
