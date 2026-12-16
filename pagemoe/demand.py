"""Live MXFP4 working sets for immutable original weight pairs."""
import numpy as np


class DemandPages:
    """Cache a sorted superset of recently active channels. Never cache outputs.

    The byte cap covers retained transformed weights. Source mappings, indices
    and temporary allocations are separate. Rebuild when a new channel appears.
    """
    def __init__(self, packed, scale, budget):
        if packed.ndim != 2 or packed.dtype != np.uint8 or scale.dtype != np.uint8:
            raise ValueError("expected byte tensors")
        self.width, half = packed.shape
        self.channels = 2*half
        if (not half or not self.width or self.width%2 or half%16 or
                scale.shape != (self.width, half//16) or type(budget) is not int or budget < 0):
            raise ValueError("invalid live page dimensions or budget")
        self.weights = np.ascontiguousarray(packed), np.ascontiguousarray(scale)
        self.budget = budget
        self.ids = np.empty(0, 'u4')
        self.cached = None

    def cost(self, ids):
        return len(ids)*(self.width//2) + self.width*len(np.unique(ids//32))

    def ordered(self, x):
        from . import _cpu
        if x.ndim != 2 or not len(x) or x.shape[1] != self.channels:
            raise ValueError("invalid activation shape")
        raw = _cpu.ordered_down(np.ascontiguousarray(x, "f"), *self.weights, self.channels)
        return np.frombuffer(raw, "f").reshape(len(x), self.width)

    def apply(self, x, *, adaptive=False):
        from . import _cpu
        if x.ndim != 2 or not len(x) or x.shape[1] != self.channels:
            raise ValueError("invalid activation shape")
        x = np.ascontiguousarray(x, 'f')
        if not np.isfinite(x).all():
            raise ValueError("invalid activation")
        active = np.flatnonzero(np.any(x!=0, axis=0)).astype('u4')
        plan = self.cached
        formed = 0
        if not len(active):
            y = np.zeros((len(x), self.width), 'f')
        else:
            ids = np.union1d(self.ids, active)
            if len(ids) > len(self.ids) and adaptive:
                previous = getattr(self, "_previous", None)
                self._previous = active
                if not np.array_equal(previous, active) or self.cost(active)>self.budget:
                    return self.ordered(x), dict(active=len(active), formed=0, bypass=True,
                        retained=sum(map(len,self.cached[:2])) if self.cached else 0)
            if len(ids) > len(self.ids):
                if adaptive or self.cost(ids) > self.budget:
                    ids = active
                groups, order = np.unique(ids//32, return_inverse=True)
                data = _cpu.transpose_live(*self.weights, ids, groups, self.width)
                split = len(ids)*(self.width//2)
                plan = memoryview(data)[:split], memoryview(data)[split:], order.astype('u4')
                formed = len(data)
                if formed <= self.budget:
                    self.ids, self.cached = ids, plan
            else:
                ids = self.ids
            raw = _cpu.grouped(np.ascontiguousarray(x[:, ids]), *plan, self.width)
            y = np.frombuffer(raw, 'f').reshape(len(x), self.width)
        return y, dict(active=len(active), formed=formed,
                       retained=sum(map(len, self.cached[:2])) if self.cached else 0)


class DemandPool:
    """Per-model LRU. Keep transformed bytes and channel IDs, never source mappings."""
    def __init__(self, budget):
        from collections import OrderedDict
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid demand budget")
        self.budget = budget
        self.entries = OrderedDict()
        self.history = OrderedDict()
        self.used = self.peak = self.builds = self.hits = self.bypasses = 0

    def down(self, key, x, pair, *, immediate=False):
        stage = DemandPages(*pair, min(self.budget, 4 << 20))
        if not self.budget:
            return stage.ordered(x)
        old = self.entries.pop(key, None)
        if old:
            stage.ids, stage.cached, size = old
            self.used -= size
        stage._previous = self.history.pop(key, None)
        y, stats = stage.apply(x, adaptive=not immediate)
        if stage._previous is not None:
            self.history[key] = stage._previous
            if len(self.history) > 4096:
                self.history.popitem(last=False)
        if stats.get('bypass'):
            self.bypasses += 1
        elif stats['formed']:
            self.builds += 1
        elif stats['active']:
            self.hits += 1
        size = stats['retained']
        if size:
            while self.used + size > self.budget:
                _, victim = self.entries.popitem(last=False)
                self.used -= victim[2]
            self.entries[key] = stage.ids, stage.cached, size
            self.used += size
            self.peak = max(self.peak, self.used)
        return y

    def close(self):
        self.entries.clear()
        self.history.clear()
        self.used = 0
