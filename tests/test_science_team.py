import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.science_grade import export
from research.science_team import policy, rank


def record(name, order):
    p = [(6 - order.index(j)) / 21 for j in range(6)]
    return {"calls": {name: [{"scores": p}, {"scores": p[::-1]}]}}


class PortfolioTests(TestCase):
    def test_independent_choices(self):
        a = record("qwen3", [3, 1, 0, 2, 4, 5])
        b = record("qwen25", [3, 4, 1, 0, 2, 5])
        self.assertEqual(policy("relay", [a, b]), [3, 4])
        self.assertEqual(policy("qwen3", [a]), [3, 1])
        self.assertEqual(policy("fixed", []), [0, 1])
        with self.assertRaises(ValueError):
            policy("relay", [a])
        with self.assertRaises(ValueError):
            rank([{"scores": [float("nan")] * 6}] * 2)

    def test_fail_closed(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "job/trial/result.json"
            path.parent.mkdir(parents=True)
            for grade in [True, None, -1, 2, 0.5, 1]:
                path.write_text(
                    json.dumps(
                        {
                            "verifier_result": {"rewards": {"reward": grade}},
                            "agent_result": {
                                "metadata": {
                                    "problem": "spin",
                                    "arm": "fixed",
                                    "records": [],
                                    "selected": [0, 3],
                                }
                            },
                        }
                    )
                )
                with self.assertRaises(ValueError):
                    export(Path(folder), "spin", "fixed")
