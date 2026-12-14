import copy
import json
from pathlib import Path
import unittest

from research.duel_report import validate


class ReportTests(unittest.TestCase):
    def test_committed_measurements(self):
        path = Path(__file__).resolve().parents[1]/"docs"/"duel.json"
        data = json.loads(path.read_text())
        self.assertEqual(set(data["tasks"]), {"count", "code", "paired-count"})
        for task, rows in data["tasks"].items():
            agree, proof = validate(task, rows)
            self.assertEqual(proof, data["frontier"][task])
            self.assertEqual(agree, data["agreement"][task])
            for key, val in (("first_ms", -1), ("decode_tps", 123), ("total_ms", 1),
                             ("task", "other"), ("token_ms", [1.0]*8)):
                broken = copy.deepcopy(rows)
                broken[0][key] = val
                with self.assertRaises(ValueError):
                    validate(task, broken)

    def test_frozen_prediction_and_transfer(self):
        from research.depth import validate as depth_check
        from research.fuse import validate as fusion_check
        from research.frontier import minimum

        root = Path(__file__).resolve().parents[1]/"docs"
        depth = json.loads((root/"depth.json").read_text())["rows"]
        fusion = json.loads((root/"fusion.json").read_text())["rows"]
        teacher = json.loads((root/"teacher.json").read_text())["tasks"]
        study = json.loads((root/"duel.json").read_text())
        depth_check(depth)
        fusion_check(fusion)
        for row in fusion:
            self.assertEqual(row["ids"], study["tasks"][row["task"]][0]["ids"])
            self.assertEqual(row["speculative"].get("prefill", {}).get("accepted", 0), 0)
        for row in depth:
            if row["task"] in teacher:
                trace = teacher[row["task"]]
                self.assertEqual([t["target"] for t in trace["decisions"]], row["ids"])
                self.assertEqual(trace["mask"], "".join(
                    "+" if t["target"] == t["guess"] else "-" for t in trace["decisions"][1:]))
                self.assertFalse(trace["first_match"])
                self.assertEqual(minimum(trace["mask"], row["depth"]), row["speculative"]["passes"])
            self.assertEqual(row["speculative"]["passes"], 7-row["depth"])
        self.assertLess(depth[0]["total_ms"], depth[1]["total_ms"])
        broken = copy.deepcopy(depth)
        broken[0]["ids"][0] += 1
        with self.assertRaises(ValueError):
            depth_check(broken)
