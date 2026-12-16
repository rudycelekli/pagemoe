from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pagemoe.branch import branch_logits
from pagemoe.window import WeightWindow
from test_prefill import fixture, _cpu
from test_window import write


@unittest.skipUnless(_cpu, "requires native extension")
class BranchTests(unittest.TestCase):
    def test_identical_scores_and_isolated_tails(self):
        model = fixture()
        common = list(range(19))
        for sequences in (
            [common, common, common[:16], common + [8, 9], common[:16] + [23] * 15],
            [[1], [2, 3], common, [4] * 17],
            [common],
        ):
            truths = []
            for tokens in sequences:
                kv = model.allocate(len(tokens))
                for pos in range(0, len(tokens), model.tile):
                    truth = model._chunk(tokens[pos : pos + model.tile], pos, kv, True)
                truths.append(truth)
            with TemporaryDirectory() as tmp:
                m = fixture()
                m.window = WeightWindow(Path(tmp), write(Path(tmp), m.w), 1)
                m.w = m.window.vectors
                try:
                    for reader in (model, m):
                        got, stats = branch_logits(reader, sequences)
                        np.testing.assert_array_equal(got, truths)
                        self.assertEqual(
                            stats["kvBytes"], model.allocate(max(map(len, sequences))).nbytes // 2
                        )
                        if len(sequences) == 5:
                            self.assertEqual(stats["sharedTokens"], 8)
                    scores, _ = branch_logits(m, sequences, labels=[7, 0, 63])
                    np.testing.assert_array_equal(scores, np.array(truths)[:, [7, 0, 63]])
                    self.assertIsNone(m.window.residency)
                    with (
                        patch.object(m, "_chunk", side_effect=ValueError),
                        self.assertRaises(ValueError),
                    ):
                        branch_logits(m, sequences)
                    self.assertIsNone(m.window.residency)
                finally:
                    m.close()

    def test_bounds(self):
        for seq in ([], [[]], [[1]] * 33, [[1] * 16385]):
            with self.assertRaises(ValueError):
                branch_logits(fixture(), seq)
