"""Adjust I/O concurrency during real forward passes, without replay or extra reads."""
import math
import os
import statistics
from collections import deque


def cpu_limit():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


class LayerPolicy:
    """Compare equal-shaped transformer layers in alternating order for one tile width."""

    def __init__(self, parallel):
        self.parallel = parallel
        self.chosen = 0
        self.counts = {0: 0, parallel: 0}
        self.recent = deque(maxlen=4)
        self.events = deque(maxlen=12)
        self.switches = self.reviews = 0
        self._probe("start")

    def _probe(self, reason):
        self.reason = reason
        self.samples = {0: [], self.parallel: []}
        self.index = 0
        self.recent.clear()
        self.age = 0

    def next_mode(self):
        if self.index < 6:
            return self.parallel if self.index in (1, 2, 5) else 0
        return self.chosen

    def record(self, ms):
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError("layer timing must be positive and finite")
        mode = self.next_mode()
        self.counts[mode] += 1
        if self.index < 6:
            self.samples[mode].append(ms)
            self.index += 1
            if self.index == 6:
                med = {k: statistics.median(v) for k, v in self.samples.items()}
                other = self.parallel if self.chosen == 0 else 0
                if med[other] < 0.92 * med[self.chosen]:
                    self.chosen = other
                    self.switches += 1
                self.reference = med[self.chosen]
                self.reviews += 1
                self.events.append(dict(layer=sum(self.counts.values()), reason=self.reason,
                                        standard_ms=med[0], parallel_ms=med[self.parallel],
                                        chosen=self.chosen))
            return
        self.age += 1
        self.recent.append(ms)
        if sum(t > 1.4 * self.reference for t in self.recent) >= 3:
            self._probe("slowdown")
        elif self.age >= 128:
            self._probe("periodic")

    def stats(self):
        return dict(chosen=self.chosen, standard_layers=self.counts[0],
                    parallel_layers=self.counts[self.parallel], reviews=self.reviews,
                    switches=self.switches, recent=list(self.events))


class AdaptiveReads:
    def __init__(self, max_readers, cpus=None):
        limit = min(8, max_readers, cpu_limit() if cpus is None else cpus)
        self.parallel = limit if limit >= 2 else 0
        self.policies = {}

    def for_width(self, width):
        if not self.parallel:
            return None
        if width not in self.policies:
            self.policies[width] = LayerPolicy(self.parallel)
        return self.policies[width]

    def stats(self):
        return dict(max_readers=self.parallel,
                    widths={str(k): v.stats() for k, v in sorted(self.policies.items())})


class PromptReuse:
    """One user, one decoder, one bounded in-memory KV allocation. No text on disk."""

    def __init__(self, model, mib):
        if type(mib) is not int or mib <= 0:
            raise ValueError("use a positive KV reuse budget in MiB")
        self.model = model
        self.capacity = min(1024, (mib << 20) // model.spec.kv_bytes)
        if self.capacity < 1:
            raise ValueError("reuse budget too small for one KV position")
        self.clear()

    def clear(self):
        self.previous = ()
        self.kv = None
        self.reused = 0

    def generate(self, prompt, count):
        ids = self.model.ids(prompt)
        total = len(ids) + count
        if not ids or count < 1 or total > 1024:
            raise ValueError("use a combined prompt and output length of at most 1024 tokens")
        if total > self.capacity:
            self.clear()
            yield from self.model.continue_ids(ids, count, self.model.allocate(total), 0)
            return
        if self.kv is None:
            self.kv = self.model.allocate(self.capacity)
        start = 0
        for old, new in zip(self.previous, ids[:-1]):
            if old != new:
                break
            start += 1
        # Until successful completion the old prefix is no longer safe to reuse.
        self.previous = ()
        self.reused = start
        yield from self.model.continue_ids(ids, count, self.kv, start)
        self.previous = tuple(ids)
