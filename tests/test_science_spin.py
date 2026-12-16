"""Independent synthetic Ising fixtures. No benchmark instances required."""

import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import random
import shutil
import tempfile
import unittest

from research import science_spin as spin


def cubic(side=4, frustrated=False):
    rng = random.Random(37)
    sites = side**3
    gauge = [rng.choice((-1, 1)) for _ in range(sites)]
    edges = []
    for i in range(sites):
        for step in (1, side, side**2):
            j = i + step if i // step % side != side - 1 else i - step * (side - 1)
            w = gauge[i] * gauge[j]
            if frustrated:
                w *= rng.choice((-3, -1, 1, 2))
            edges.append([i, j, w])
    return {"L": side, "N": sites, "edges": edges}


@unittest.skipUnless(shutil.which("g++"), "requires C++17 compiler")
class IsingTest(unittest.TestCase):
    def test_exact_and_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            binary = spin.compile_solver(folder)
            data = cubic()
            # One reversed weak edge forces a frustrated plaquette.
            data["edges"][0][2] *= -1
            energy, bound, _, certified = spin.solve(binary, data, [0, 5], budget=12)
            self.assertEqual(energy, -3 * data["N"] + 2)
            self.assertEqual(bound, energy)
            self.assertEqual(certified, 1)
            disorder = cubic(frustrated=True)
            for choices in ([0, 1, 2], [3, 4, 5]):
                energy, bound, spins, certified = spin.solve(binary, disorder, choices, budget=36)
                self.assertGreaterEqual(energy, bound)
                self.assertLess(energy, 0)
                self.assertEqual(certified, 0)
                self.assertEqual(set(spins), {-1, 1})
            with self.assertRaises(ValueError):
                spin.solve(binary, data, [0, 6])
            data["edges"][0][0] = -1
            with self.assertRaises(ValueError):
                spin.solve(binary, data, [0, 1])

    def test_serialization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "artifacts").mkdir()
            (root / "data").mkdir()
            for i in range(6):
                (root / "data" / f"instance_{i}.json").write_text(json.dumps(cubic()))
            with redirect_stdout(io.StringIO()) as capture:
                spin.main([1, 2], root)
            combined = b"".join((root / "artifacts" / f"spins_{i}.txt").read_bytes() for i in range(6))
            self.assertEqual(len(combined.split()), 6 * 64)
            self.assertEqual(
                json.loads(capture.getvalue()),
                dict(
                    metric=-3 * 64 * 6,
                    certifiedBeforeSearch=6,
                    digest=hashlib.sha256(combined).hexdigest(),
                ),
            )
