from itertools import product
import unittest

from research.frontier import bounds, merge, minimum


def brute(mask, depth):
    # Independent shortest path over all legal accepted lengths.
    dp = [0]*(len(mask)+1)
    for i in reversed(range(len(mask))):
        ends = []
        for j in range(i, min(len(mask), i+depth+1)):
            ends.append(dp[j+1])
            if mask[j] == "-":
                break
        dp[i] = 1+min(ends)
    return dp[0]


class FrontierTests(unittest.TestCase):
    def test_complete_masks_against_dynamic_program(self):
        for n in range(10):
            for bits in product("+-", repeat=n):
                mask = "".join(bits)
                for d in range(8):
                    self.assertEqual(minimum(mask, d), brute(mask, d))

    def test_tight_bounds_against_all_completions(self):
        for bits in product("+-?", repeat=6):
            mask = "".join(bits)
            for d in (0, 1, 2, 5):
                costs = []
                for fill in product("+-", repeat=mask.count("?")):
                    choices = iter(fill)
                    complete = "".join(next(choices) if x == "?" else x for x in mask)
                    costs.append(brute(complete, d))
                self.assertEqual(bounds(mask, d), [min(costs), max(costs)])

    def test_observed_mismatch_and_censored_bonus(self):
        def row(k, a):
            spans = [dict(at=2, drafted=k, accepted=a)]
            spans.extend(dict(at=i+2, drafted=0, accepted=0) for i in range(a+1, 4))
            return dict(ids=[1,2,3,4,5], input_ids=[6,7], speculative=dict(
                spans=spans, passes=len(spans), accepted=a, drafted=k))
        self.assertEqual(merge([row(1, 1)]), "+???")
        self.assertEqual(merge([row(1, 1), row(3, 1)]), "+-??")
        with self.assertRaises(ValueError):
            merge([row(3, 2), row(3, 1)])
        bad = row(1, 1)
        bad["speculative"]["spans"][0]["at"] += 1
        with self.assertRaises(ValueError):
            merge([bad])
