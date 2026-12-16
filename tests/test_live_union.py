import tempfile
import unittest

import numpy as np

from pagemoe.pages import Pages

try:
    from pagemoe import _cpu
except ImportError:
    _cpu = None


@unittest.skipUnless(hasattr(_cpu, 'union_down'), 'requires native extension')
class LiveUnion(unittest.TestCase):
    def test_mapping_and_lane_overlap(self):
        rng = np.random.default_rng(4551)
        with tempfile.TemporaryFile(buffering=0) as f:
            f.write(b'prefix')
            p = Pages(f, rng.integers(0, 256, (96, 64), dtype='u1'),
                      rng.integers(115, 132, (96, 4), dtype='u1'))
            for n in [1, 2, 5]:
                for frac in [0, .01, .2, 1]:
                    x = rng.normal(size=(n, 128)).astype('f')
                    x[rng.random(x.shape) >= frac] = 0
                    if frac:
                        x[:, 31] = 1
                    baseline, cost = p.apply(x, native=True)
                    for flag in [False, True]:
                        y, stats = p.apply_mapped(x, flag)
                        self.assertEqual(y.tobytes(), baseline.tobytes())
                        self.assertEqual(cost['bytes'], stats['bytes'])
                        self.assertEqual(cost['channels'], stats['channels'])

    def test_invalid_storage(self):
        x = np.ones((2, 32), 'f')
        data = bytes(34)
        for buf, w, n in [(data, 1, 32), (data, 2, 0), (data[:-1], 2, 32),
                          (data, 2**60, 32), (bytes([255])*34, 2, 32)]:
            with self.assertRaises(ValueError):
                _cpu.union_down(x, buf, w, n, True)
        x[0, 2] = np.nan
        with self.assertRaises(ValueError):
            _cpu.union_down(x, data, 2, 32, False)
