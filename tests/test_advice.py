import unittest
import numpy as np
from pagemoe.advice import encode, refine, request, resolve


class PrecisionTests(unittest.TestCase):
    def check(self, a, b):
        msg = encode(b)
        mask = request(a, msg)
        detail = refine(b, mask)
        self.assertEqual(resolve(a, msg, detail), int(np.argmax(np.add(a, b))))
        return len(detail)

    def test_saturation_ties_rounding_and_cancellation(self):
        self.assertEqual(self.check([1.0, 0.0], [0.0, 0.0]), 0)
        self.assertEqual(self.check([0.0, 0.0], [0.0, 0.0]), 16)
        self.check([-500.0, 0.0], [550.0, 20.0])
        self.check([10.0, 10.0, 10.0], [-18.0, -16.0, -17.0])
        self.check([1e90, 1e90], [1.0, 2.0])
        for x in [0.0625, -0.0625, 15.8125, -15.8125]:
            self.check([1.0, 1.0, 1.0], [np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)])
        rng = np.random.default_rng(19)
        for n in (1, 3, 6, 10, 64, 256):
            for scale in (0.001, 1, 50):
                for _ in range(20):
                    self.check(rng.normal(size=n), scale * rng.normal(size=n))

    def test_malformed_messages(self):
        for bad in ([float("nan")], [], [float("inf")], [1.0] * 257):
            with self.assertRaises(ValueError):
                encode(bad)
        with self.assertRaises(ValueError):
            refine([0.0, 1.0], bytes([128]))
        with self.assertRaises(ValueError):
            request([1.0], bytes([128]))
        for bad in (b"", np.array([1.0, 0.0], "<f8").tobytes()):
            with self.assertRaises(ValueError):
                resolve([1.0, 1.0], bytes(2), bad)
