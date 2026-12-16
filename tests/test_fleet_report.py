import json
from pathlib import Path
import unittest

from research.fleet_report import report, validate, summarize


def trial(name="merge"):
    return json.loads(Path(f"results/fleet-{name}.json").read_bytes())


class FleetTest(unittest.TestCase):
    def test_artifacts(self):
        data = report()
        self.assertEqual(json.dumps(data, indent=2, allow_nan=False)+"\n", Path("docs/fleet.json").read_text())
        self.assertEqual(len(data), 4)
        self.assertEqual(sum(len(x["routes"]) for x in data.values()), 79)
        self.assertFalse(data["merge"]["learned"])

    def test_corruption(self):
        for change in (
            lambda d: d["routes"][0].pop(),
            lambda d: d["trials"].reverse(),
            lambda d: d["inputs"].pop(),
            lambda d: d["outputs"].__setitem__(2, "invalid"),
            lambda d: d["experts"].pop(),
            lambda d: d["nmse"].__setitem__(0, 1e-3),
            lambda d: d["trials"][0]["group"].update(total=float("inf")),
            lambda d: d["trials"][0]["predict"]["trace"][0].update(forecast=255),
            lambda d: d["trials"][1]["online"]["stats"].update(memory=4*1048576),
        ):
            d = trial()
            change(d)
            with self.assertRaises(ValueError):
                validate(d, "merge")

    def test_accounting(self):
        for field in ("reads", "bytes", "saved", "wasted", "useful", "guesses", "scans", "projections"):
            d = trial()
            for step in d["trials"]:
                for stats in (step["predict"]["stats"], step["predict"]["trace"][-1]["stats"]):
                    stats[field] += 1
            with self.assertRaises(ValueError):
                validate(d, "merge")

    def test_gate_is_strict(self):
        d = trial("repeat")
        for step in d["trials"]:
            step["eager"]["total"] = step["group"]["total"]
            step["guided"]["stats"]["bytes"] = step["eager"]["stats"]["bytes"]
        result = summarize(d)
        self.assertFalse(result["primary"])
        self.assertFalse(result["learned"])
