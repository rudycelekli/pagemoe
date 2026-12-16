"""Synthetic feasibility tests, with no benchmark data."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from research.science_tables import OPTIONS, solve, submit


class ScienceTables(unittest.TestCase):
    def test_dispatch(self):
        self.assertEqual(len(set(OPTIONS)), 6)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "solver.py"
            for pair in ([], [0, 0], [1], [2, 3, 4], [-1, 3], [0, 6]):
                with self.assertRaises(ValueError):
                    submit(pair, file)
            self.assertFalse(file.exists())
            first = submit([2, 4], file)
            self.assertEqual(first["digest"], hashlib.sha256(file.read_bytes()).hexdigest())
            self.assertEqual(first["metric"], file.stat().st_size)
            self.assertLess(first["metric"], 512000)
            self.assertNotEqual(first["digest"], submit([4, 2], file)["digest"])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional scientific solver")
    def test_private_path_and_cumulative_feasibility(self):
        # p = a+b+f. To let p go up by 3, both a and b must be
        # private. Cell a must stay suppressed from its first release.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            program = folder / "renamed.py"
            submit([3, 5], program)
            (folder / "instance.json").write_text(
                json.dumps(
                    dict(schema_version=3, release_stages=[0, 1], cost_cap=9, stage_cost_caps=[2, 7])
                )
            )
            (folder / "cells.csv").write_text(
                "cell_id,value,lower_bound,upper_bound,suppression_cost,status,first_release_stage,lower_protection,upper_protection\n"
                "p,12,10,15,2,primary,1,2,3\n"
                "a,3,1,5,2,candidate,0,0,0\n"
                "b,5,4,6,3,candidate,1,0,0\n"
                "f,4,0,9,1,frozen,0,0,0\n"
            )
            (folder / "relations.csv").write_text(
                "first_release_stage,relation_id,cell_id,coefficient\n"
                "1,r,p,-1\n1,r,b,1\n1,r,a,1\n1,r,f,1\n"
            )
            out = folder / "out.csv"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(program),
                    "--instance-dir",
                    str(folder),
                    "--output-file",
                    str(out),
                ],
                cwd=folder,
                check=True,
                timeout=30,
            )
            with out.open() as stream:
                self.assertEqual(
                    list(csv.reader(stream)),
                    [
                        ["release_stage", "cell_id", "suppressed"],
                        ["0", "a", "1"],
                        ["0", "f", "0"],
                        ["1", "p", "1"],
                        ["1", "a", "1"],
                        ["1", "b", "1"],
                        ["1", "f", "0"],
                    ],
                )

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional scientific solver")
    def test_large_integer_centering_and_shared_witness(self):
        # Without subtracting integer centers first, these bounds collapse in float64.
        total = 2**61

        def row(name, value, cost, primary=False):
            return dict(
                cell_id=name,
                value=str(value),
                lower_bound=str(value - 1),
                upper_bound=str(value + 1),
                status="primary" if primary else "candidate",
                suppression_cost=cost,
                lower_protection=int(primary),
                upper_protection=int(primary),
            )

        cells = [row("x", total, 1, True), row("y", total, 1, True), row("s", total, 1), row("b", 0, 8)]
        rels = [
            dict(relation_id=p, cell_id=i, coefficient=k)
            for p in "xy"
            for i, k in [(p, -1), ("s", 1), ("b", 1)]
        ]
        for pair in ((0, 1), (2, 3), (4, 5)):
            self.assertEqual(
                solve(dict(schema_version=2, cost_cap=3), cells, rels, pair).tolist(),
                [True, True, True, False],
            )
