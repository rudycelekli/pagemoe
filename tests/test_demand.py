import io
import unittest

import numpy as np
from pagemoe.demand import DemandPages
from pagemoe.pages import Pages

try:
    from pagemoe import _cpu
except ImportError:
    _cpu = None


@unittest.skipUnless(hasattr(_cpu, 'transpose_live'), 'requires native extension')
class TestDemand(unittest.TestCase):
    def test_online_capacity_and_exact_output(self):
        rng = np.random.default_rng(101)
        for width in (2, 126, 128, 130, 514):
            packed = rng.integers(0, 256, (width, 128), dtype='u1')
            scale = rng.integers(114, 130, (width, 8), dtype='u1')
            pages = Pages(io.BytesIO(), packed, scale)
            for cap in (0, 5*width, 512*width):
                live = DemandPages(packed, scale, cap)
                for active in ([], [0, 31, 32, 255], [32, 255], [30], range(256), [2, 3]):
                    x = np.zeros((2, 256), 'f')
                    x[0, active] = rng.normal(size=len(active))
                    x[1, active[::2]] = .01
                    y, stats = live.apply(x)
                    self.assertEqual(y.tobytes(), pages.apply(x, native=True)[0].tobytes())
                    self.assertLessEqual(stats['retained'], cap)
                    if len(active)==2 and cap==512*width:
                        self.assertEqual(stats['formed'], 0)

    def test_admission_and_misses(self):
        rng = np.random.default_rng(156)
        p = rng.integers(0,256,(514,128),dtype='u1')
        s = rng.integers(98,144,(514,8),dtype='u1')
        pages = Pages(io.BytesIO(),p,s)
        cache = DemandPages(p,s,8192)
        for ids, path in [([3,9], 'bypass'), ([3,9], 'build'), ([9], 'hit'),
                          ([1], 'bypass'), ([2], 'bypass'), ([2], 'build'),
                          (range(256),'bypass'), (range(256),'bypass')]:
            x = np.zeros((3,256),'f')
            x[0,ids] = rng.normal(size=len(ids))
            x[1,ids[::2]] = 1
            y, stats = cache.apply(x,adaptive=True)
            self.assertEqual(y.tobytes(), pages.apply(x,native=True)[0].tobytes())
            self.assertEqual(path,'bypass' if stats.get('bypass') else 'build' if stats['formed'] else 'hit')
        with self.assertRaises(ValueError):
            _cpu.ordered_down(x,p,s,0)

    def test_model_pool_and_cache_pressure(self):
        import tempfile
        from pathlib import Path
        from pagemoe.demand import DemandPool
        from pagemoe.engine import Ergo
        from test_integration import checkpoint
        p = np.full((64, 16), 19, 'u1')
        s = np.full((64, 1), 127, 'u1')
        pool = DemandPool(p.nbytes+s.nbytes)
        for key in [1,1,1,2,2,2,1]:
            pool.down(key, np.ones((1,32),'f'), (p,s))
            self.assertLessEqual(pool.used, pool.budget)
        self.assertEqual(pool.hits,2)
        self.assertEqual(len(pool.entries),1)
        with tempfile.TemporaryDirectory() as d:
            checkpoint(Path(d))
            ordered = Ergo(d, ordered_down=True)
            admitted = Ergo(d, demand_mib=1)
            try:
                for _ in range(4):
                    ordered.reset()
                    admitted.reset()
                    for ids in [[2,4,8],[5],[3],[1]]:
                        a = ordered.forward(ids)
                        b = admitted.forward(ids)
                        self.assertEqual(a.tobytes(),b.tobytes())
                self.assertGreater(admitted.demand.bypasses,0)
                self.assertLessEqual(admitted.demand.peak,1<<20)
            finally:
                ordered.close()
                admitted.close()
            self.assertFalse(admitted.demand.entries)
            self.assertFalse(admitted.demand.history)

    def test_invalid_select(self):
        ids = lambda v: np.array(v, 'u4')
        for i,g in [([32],[0]), ([4],[1]), ([1,1],[0]), ([6,4],[0]), ([],[0])]:
            with self.assertRaises(ValueError):
                _cpu.transpose_live(bytes(32), bytes(2), ids(i), ids(g), 2)
