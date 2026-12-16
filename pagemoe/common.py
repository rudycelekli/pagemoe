"""Local Ergo BF16 reads. No changes to the checkpoint or multiplication shapes."""

import numpy as np

from .resources import MIB


def intervals(mask, cap):
    """Minimum row payload covering a Boolean mask with at most cap intervals.

    Zero cap means unlimited. The outer boundaries must cover the first and
    last active rows. Each additional read can omit one internal gap. Omit
    the largest gaps first, breaking ties toward lower row numbers.
    """
    if type(cap) is not int or cap < 0:
        raise ValueError("invalid read cap")
    rows = np.flatnonzero(mask)
    if not rows.size:
        return []
    gaps = np.diff(rows) - 1
    cuts = np.flatnonzero(gaps)
    if cap and len(cuts) >= cap:
        cuts = np.sort(cuts[np.argsort(-gaps[cuts], kind="stable")[:cap-1]])
    starts = [int(rows[0]), *rows[cuts+1].tolist()]
    stops = [*(rows[cuts]+1).tolist(), int(rows[-1])+1]
    return list(zip(starts, stops))


class CommonWeights:
    """Freeze a prefix for repeated scans. Use a separate read budget for sparse rows."""
    def __init__(self, limit=0, *, packed=True, reads=None):
        if type(limit) is not int or limit < 0 or (reads is not None and
                (type(reads) is not int or reads < 0)):
            raise ValueError("cache bytes and tile read cap must be nonnegative")
        self.limit, self.packed, self.reads = limit, packed, reads
        if limit:
            from . import _cpu
            self.encode = _cpu.pack_bf16 if packed else bytes
            self.expand = _cpu.expand_bf16
        self.blocks = {}
        self.budget = limit
        self.used = self.peak = self.reused = self.skipped = self.requests = self.payload = 0
        self.covered = 0

    def refresh(self):
        if self.limit:
            from .resources import memory_available
            self.budget = min(self.limit, max(0, memory_available()+self.used-1024*MIB)//3)
            while self.used > self.budget:
                _, (blob, raw) = self.blocks.popitem()
                self.used -= len(blob)
                self.covered -= raw

    def close(self):
        self.blocks.clear()
        self.covered = self.used = 0

    def stats(self):
        return dict(limit_bytes=self.limit, budget_bytes=self.budget, cache_bytes=self.used,
                    peak_cache_bytes=self.peak, covered_bytes=self.covered,
                    cache_hit_bytes=self.reused, skipped_bytes=self.skipped,
                    read_bytes=self.payload, reads=self.requests, reads_per_tile=self.reads,
                    packed=self.packed and bool(self.limit))

    def tile(self, shard, name, start, end, cols, inputs=None):
        # Only untransposed shared down has one source row per activation.
        # Its input may contain multiple tokens. Keep every row used by any.
        stride = 2*cols
        size = (end-start)*stride
        a = shard.base + shard.info[name]["data_offsets"][0] + start*stride

        def read(offset, length):
            raw = shard.read(a+offset, length)
            self.payload += length
            self.requests += 1
            return raw

        if inputs is not None and self.reads is not None:
            if not np.isfinite(inputs).all():
                raise ValueError("nonfinite activation")
            spans = intervals(np.any(inputs != 0, axis=0), self.reads)
            # Keep the same shapes, row positions and reduction order as dense.
            out = np.zeros((end-start,cols), dtype="<u4")
            saved = size
            for lo,hi in spans:
                length = (hi-lo)*stride
                raw = read(lo*stride,length)
                # Leave untouched rows backed by calloc's zero pages.
                np.left_shift(np.frombuffer(raw,"<u2").reshape(-1,cols), 16,
                              out=out[lo:hi], dtype=np.uint32)
                saved -= length
            self.skipped += saved
            return out.view("<f4")

        # One contiguous miss per tile. Compress only while filling the cache.
        # Cache keys are private to a single read-only checkpoint instance.
        out = np.empty(size//2,dtype="<u4")
        offset = 0
        while offset < size:
            entry = self.blocks.get((name,start,offset))
            if entry is None:
                break
            blob, n = entry
            self.expand(blob, n//2, out[offset//2:(offset+n)//2])
            offset += n
            self.reused += n
        if offset < size:
            src = read(offset,size-offset)
            np.left_shift(np.frombuffer(src,"<u2"), 16, out=out[offset//2:], dtype=np.uint32)
            for pos in range(offset,size,2*MIB):
                n = min(2*MIB,size-pos)
                room = self.budget-self.used
                if room < (n*3//4 if self.packed else n):
                    break
                blob = self.encode(src[pos-offset:pos-offset+n])
                if len(blob) > room:
                    break
                self.blocks[name,start,pos] = (blob,n)
                self.used += len(blob)
                self.covered += n
                self.peak = max(self.peak,self.used)
        return out.view("<f4").reshape(-1,cols)
