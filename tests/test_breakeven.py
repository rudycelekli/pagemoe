import unittest
from fractions import Fraction
from itertools import product

from research.breakeven import extreme, threshold, robust_depth


def simulate(complete, depth):
    i = saved = work = 0
    while i < len(complete):
        k = min(depth, len(complete)-i-1)
        work += k
        a = 0
        for c in complete[i:i+k]:
            if c == "-":
                break
            a += 1
        saved += a
        i += a+1
    return saved, work


class BreakEvenTests(unittest.TestCase):
    def test_all_completions(self):
        for bits in product("+-?", repeat=5):
            mask = "".join(bits)
            versions = []
            for f in product("+-", repeat=mask.count("?")):
                fill = iter(f)
                versions.append("".join(next(fill) if c == "?" else c for c in bits))
            for depth in range(1, 8):
                pairs = [simulate(v, depth) for v in versions]
                for best, select in [(False, min), (True, max)]:
                    rate = select(Fraction(a, q) for a, q in pairs)
                    self.assertEqual(threshold(mask, depth, best=best), rate)
                    price = Fraction(2, 7)
                    a, q = extreme(mask, depth, price, best=best)
                    self.assertEqual(a-price*q, select(i-price*j for i, j in pairs))

    def test_lost_guesses_and_abstention(self):
        self.assertEqual(threshold("-++++", 4, best=True), Fraction(3, 7))
        self.assertEqual(robust_depth("?????", Fraction(1, 10)), (0, 0))
        self.assertEqual(robust_depth("+++++", Fraction(1, 2)), (4, 2))
        for bad in ("+", "A?", " "):
            with self.assertRaises(ValueError):
                threshold(bad, 1, best=True)
