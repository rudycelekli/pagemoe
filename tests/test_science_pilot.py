"""Failure and success must be distinguished from missing grader evidence."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.science_trial import export


class GradeTests(unittest.TestCase):
    def test_missing_grade_is_unscored(self):
        trial = dict(
            agent_result={
                "metadata": dict(
                    top3={"qwen3": ["a", "b", "c"], "coder": ["a", "b", "d"]},
                    choice="a",
                    validation={k: v for k, v in zip("abcd", [0.8, 0.7, 0.6, 0.5])},
                    digest="f" * 64,
                    seconds=1,
                )
            }
        )
        with TemporaryDirectory() as name, patch.dict("os.environ", GITHUB_SHA="0" * 40):
            folder = Path(name)
            file = folder / "job" / "trial" / "result.json"
            file.parent.mkdir(parents=True)
            for reward in (None, 0, 1, 2):
                trial["verifier_result"] = (
                    dict(rewards={"reward": reward}) if reward is not None else None
                )
                file.write_text(json.dumps(trial))
                if reward in (0, 1):
                    self.assertEqual(export(folder)["reward"], reward)
                else:
                    with self.assertRaises(ValueError):
                        export(folder)
            trial["exception_info"] = {"type": "timeout"}
            trial["verifier_result"] = dict(rewards={"reward": 1})
            file.write_text(json.dumps(trial))
            with self.assertRaises(ValueError):
                export(folder)

    def test_recorded_selection(self):
        from research.science_report import ROOT, analyze, generate

        self.assertEqual(generate()["reward"], 0)
        d = json.loads((ROOT / "results" / "harbor-science.json").read_bytes())
        c = json.loads((ROOT / "results" / "science-control.json").read_bytes())
        d["choice"] = min(d["validation"], key=d["validation"].get)
        with self.assertRaises(ValueError):
            analyze(d, c)
        d["choice"] = max(d["validation"], key=d["validation"].get)
        c["nullMax"].pop()
        with self.assertRaises(ValueError):
            analyze(d, c)
