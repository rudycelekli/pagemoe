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

    def test_tile_boundaries(self):
        import io
        rng = np.random.default_rng(775)
        for width in [2, 64, 126, 128, 130, 512]:
            for channels in [32, 64, 192]:
                p = rng.integers(0, 256, (width, channels//2), dtype='u1')
                s = rng.integers(0, 255, (width, channels//32), dtype='u1')
                a, b = io.BytesIO(), io.BytesIO()
                Pages(a, p, s)
                Pages(b, p, s, tiled=True)
                self.assertEqual(a.getvalue(), b.getvalue())
        for buf, scale, rows in [(b'', b'', 2), (bytes(32), bytes([255, 1]), 2),
                                 (bytes(32), bytes(2), 3), (bytes(32), bytes(1), 2)]:
            with self.assertRaises(ValueError):
                _cpu.transpose_pages(buf, scale, rows)

    def test_autoregressive_reuse(self):
        from pathlib import Path
        from test_integration import checkpoint
        from pagemoe.engine import Ergo
        with tempfile.TemporaryDirectory() as folder:
            checkpoint(Path(folder))
            base = Ergo(folder, 1, native=True)
            fused = Ergo(folder, 1, native=True, mapped_pages=True)
            try:
                for ids in ([2, 3, 15], [1], [9], [4, 2], [13], [17]):
                    self.assertEqual(base.forward(ids).tobytes(), fused.forward(ids).tobytes())
                self.assertGreater(fused.pages.hits, 0)
                self.assertEqual(base.pages.read, fused.pages.read)
                with self.assertRaises(ValueError):
                    Ergo(folder, 1, mapped_pages=True)
            finally:
                base.close()
                fused.close()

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
