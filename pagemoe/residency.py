"""Bounded packed blocks for cyclic scans. Ordinary RAM, never mlock."""
from .resources import MIB, memory_available


class Residency:
    def __init__(self, mib):
        if type(mib) is not int or mib < 1:
            raise ValueError("residency needs a positive MiB ceiling")
        self.limit = mib * MIB
        self.blocks = {}
        self.used = self.peak = self.hits = self.saved = self.evicted = 0
        self.budget = 0

    def refresh(self):
        # Count our own cache once. Grow to at most 1/3 of spare memory
        # after reserving 1 GiB. Under pressure release the newest blocks first.
        room = max(0, memory_available() + self.used - 1024*MIB)
        self.budget = min(self.limit, room//3)
        while self.used > self.budget:
            _, data = self.blocks.popitem()
            self.used -= sum(map(len, data))
            self.evicted += 1

    def get(self, key):
        data = self.blocks.get(key)
        if data is not None:
            self.hits += 1
            self.saved += sum(map(len, data))
        return data

    def admit(self, key, views):
        # LRU would evict the previous pass just before its first reuse.
        # Freeze admitted blocks until pressure or a change in block geometry.
        size = sum(map(len, views))
        if size + self.used <= self.budget:
            try:
                self.blocks[key] = tuple(bytes(view) for view in views)
            except MemoryError:
                self.clear()
                return
            self.used += size
            self.peak = max(self.used, self.peak)

    def clear(self):
        self.evicted += len(self.blocks)
        self.blocks.clear()
        self.budget = self.used = 0

    def stats(self):
        return dict(limit_bytes=self.limit, budget_bytes=self.budget, held_bytes=self.used,
                    peak_bytes=self.peak, hits=self.hits, bypassed_bytes=self.saved, evicted=self.evicted)
