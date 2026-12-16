import json
from pathlib import Path
import unittest

from research.window_report import CAP, report, validate, summarize


class StorageStudy(unittest.TestCase):
    def test_coverage(self):
        result = report()
        self.assertEqual(json.dumps(result, indent=2, allow_nan=False)+"\n", Path("docs/window.json").read_text())
        self.assertEqual(result["depth"]["n"], 30)
        self.assertEqual(result["routed"]["n"], 24)
        for panel in result.values():
            for method, record in panel["arms"].items():
                self.assertLessEqual(record["memory"], CAP[method]*1048576)

    def test_corruption(self):
        for mutate in (
            lambda rows: rows.pop(),
            lambda rows: rows.reverse(),
            lambda rows: rows[1]["inputs"].reverse(),
            lambda rows: rows[0]["outputs"].pop(),
            lambda rows: rows[2]["trials"].reverse(),
            lambda rows: rows[0]["trials"][1]["rawSmall"].update(first=float("nan")),
            lambda rows: rows[0]["trials"][1]["serial"].update(memory=4*1048576),
            lambda rows: rows[0]["trials"][0]["windowed"]["bytes"].__setitem__(0, 0),
            lambda rows: rows[0]["trials"][1]["paired"].update(kept=0),
        ):
            d = json.loads(Path("results/window-depth.json").read_bytes())
            mutate(d["rows"])
            with self.assertRaises(ValueError):
                validate(d, "depth")

    def test_strongest_raw_control(self):
        rows = json.loads(Path("results/window-depth.json").read_bytes())["rows"][:2]
        for i, row in enumerate(rows):
            for trial in row["trials"]:
                trial["raw"]["first"] = 1+i*100
                trial["rawLate"]["first"] = 101-i*100
                trial["rawSmall"]["first"] = 49
                trial["windowed"]["first"] = 49
        summary = summarize(rows)
        self.assertEqual(summary["wins"], 0)
        self.assertEqual(summary["best"], "rawSmall")
        self.assertFalse(summary["passed"])
