"""Lossless rearrangement of MXFP4 codes. No requantization or predicted masks."""

import tempfile
from collections import OrderedDict

import numpy as np

FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype="f")


def unpack(data):
    codes = np.empty(data.shape[:-1] + (data.shape[-1] * 2,), "u1")
    codes[..., ::2] = data & 15
    codes[..., 1::2] = data >> 4
    return codes


def scales(raw):
    if np.any(raw == 255):
        raise ValueError("invalid E8M0 scale")
    return np.ldexp(np.ones(raw.shape, "f"), raw.astype("i") - 127)


def kernel(x, packed, scale, width, sparse):
    from . import _cpu

    if packed.dtype != np.uint8 or scale.dtype != np.uint8:
        raise ValueError("packed data and scales must be uint8")
    data = _cpu.project(
        np.ascontiguousarray(x, np.float32),
        np.ascontiguousarray(packed),
        np.ascontiguousarray(scale),
        width,
        sparse,
    )
    return np.frombuffer(data, dtype=np.float32).reshape(1, width)


def direct(x, packed, scale, *, skip=True, parallel=True):
    """Multiply against original MXFP4 rows without staging another layout."""
    from . import _cpu

    if (x.ndim != 2 or not len(x) or packed.ndim != 2 or packed.dtype != np.uint8
            or scale.dtype != np.uint8 or x.shape[1] != packed.shape[1] * 2
            or scale.shape != (len(packed), x.shape[1] // 32)
            or not packed.flags.c_contiguous or not scale.flags.c_contiguous):
        raise ValueError("invalid direct MXFP4 matrices")

    def one(row):
        data = _cpu.direct(np.ascontiguousarray(row, "f"), packed, scale, skip, parallel)
        return np.frombuffer(data, "f")

    if len(x) == 1:
        return one(x[0])[None, :]
    return np.stack([one(row) for row in x])


def dense(x, packed, scale, tile=256, native=False):
    """Multiply by the original [output, packed input] tensor in bounded tiles."""
    if packed.shape != (len(scale), x.shape[-1] // 2) or scale.shape[1] * 32 != x.shape[-1]:
        raise ValueError("incompatible MXFP4 matrix")
    if native and len(x) == 1:
        return kernel(x, packed, scale, len(packed), False)
    out = np.empty((len(x), len(packed)), "f")
    for start in range(0, len(packed), tile):
        sl = slice(start, start + tile)
        w = FP4[unpack(packed[sl])]
        w.reshape(len(w), -1, 32)[:] *= scales(scale[sl])[..., None]
        out[:, sl] = x @ w.T
    return out


def spans(rows, gap=0):
    """Join gaps when reading the extra bytes costs less than another request."""
    if gap < 0:
        raise ValueError("negative gap")
    if len(rows):
        for block in np.split(rows, np.flatnonzero(np.diff(rows) > gap + 1) + 1):
            yield int(block[0]), int(block[-1] + 1)


class Pages:
    def __init__(self, file, packed, scale, *, tiled=False):
        self.file = file
        self.base = file.tell()
        self.width, half = packed.shape
        self.channels = 2 * half
        self.stride = self.width // 2
        if self.width % 2 or scale.shape != (self.width, self.channels // 32) or self.channels % 32:
            raise ValueError("expected even output width and 32-channel groups")
        if tiled:
            from . import _cpu
            if packed.dtype != np.uint8 or scale.dtype != np.uint8:
                raise ValueError("expected byte tensors")
            raw = _cpu.transpose_pages(np.ascontiguousarray(packed), np.ascontiguousarray(scale), self.width)
            if file.write(raw) != len(raw):
                raise OSError("short page write")
            file.flush()
            self.size = len(raw)
            return
        if np.any(scale == 255):
            raise ValueError("invalid E8M0 scale")
        # Transpose pairs of output rows as nibbles. For Ergo one row is 4096 bytes.
        codes = unpack(packed)
        for data in ((codes[::2] | (codes[1::2] << 4)).T.copy(), scale.T.copy()):
            if file.write(data) != data.nbytes:
                raise OSError("short page write")
        file.flush()
        self.size = file.tell() - self.base

    def apply_mapped(self, x, table=False):
        """Recompute live channels for each new input on a trusted, stable file."""
        from . import _cpu

        if x.ndim != 2 or x.shape[1] != self.channels or not len(x):
            raise ValueError("invalid activations")
        view = np.memmap(self.file, mode="r", dtype="u1", offset=self.base, shape=(self.size,))
        data, live, groups = _cpu.union_down(np.ascontiguousarray(x, "f"), view,
                                             self.width, self.channels, table)
        out = np.frombuffer(data, "f").reshape(len(x), self.width)
        return out, dict(bytes=live*self.stride+groups*self.width, channels=live, groups=groups)

    def apply(self, x, gap=0, native=False):
        if x.ndim != 2 or x.shape[1] != self.channels or not np.isfinite(x).all():
            raise ValueError("invalid activations")
        active = np.flatnonzero(np.any(x != 0, axis=0))
        out = np.zeros((len(x), self.width), "f")
        reads = 0
        total = 0

        def read(offset, n):
            nonlocal reads, total
            self.file.seek(self.base + offset)
            raw = self.file.read(n)
            if len(raw) != n:
                raise ValueError("truncated pages")
            reads += 1
            total += n
            return np.frombuffer(raw, "u1")

        if len(active):
            scale_start = self.stride * self.channels
            if native:
                # Fetch each needed group once, then align with the active-channel order.
                groups, order = np.unique(active // 32, return_inverse=True)
                table = np.empty((len(groups), self.width), "u1")
                i = 0
                for a, b in spans(groups):
                    raw = read(scale_start + a * self.width, (b - a) * self.width)
                    table[i : i + b - a] = raw.reshape(-1, self.width)
                    i += b - a
            else:
                scale = scales(
                    read(scale_start, self.width * self.channels // 32).reshape(-1, self.width)
                )
            # Coalescing changes only I/O. Arithmetic always visits active rows in order.
            blocks = np.empty((len(active), self.stride), "u1")
            offset = 0
            for a, b in spans(active, gap):
                block = read(a * self.stride, (b - a) * self.stride).reshape(-1, self.stride)
                end = np.searchsorted(active, b) if gap else offset + b - a
                blocks[offset:end] = block[active[offset:end] - a] if gap else block
                offset = end
            if native:
                from . import _cpu

                data = _cpu.grouped(
                    np.ascontiguousarray(x[:, active], "f"), blocks, table,
                    np.ascontiguousarray(order, "<u4"), self.width,
                )
                out = np.frombuffer(data, "f").reshape(len(x), self.width)
                return out, dict(bytes=total, requests=reads, channels=len(active))
            for i in range(0, len(active), 128):
                rows = active[i : i + 128]
                w = FP4[unpack(blocks[i : i + 128])]
                w *= scale[rows // 32]
                out += x[:, rows] @ w
        return out, dict(bytes=total, requests=reads, channels=len(active))


class PageCache:
    """Session-private, bounded, temporary. The source checkpoint remains read-only."""

    def __init__(self, budget, native=False, mapped=False):
        if mapped and (not native or not budget):
            raise ValueError("mapped pages require native execution and a positive page cache")
        self.mapped = mapped
        self.native = native
        self.budget = budget
        self.entries = OrderedDict()
        self.file = None
        self.slot = None
        self.used = self.hits = self.read = self.written = 0

    def down(self, key, x, loader):
        if key in self.entries:
            entry = self.entries[key]
            self.entries.move_to_end(key)
            self.hits += 1
            y, stats = entry.apply_mapped(x) if self.mapped else entry.apply(x, native=self.native)
            self.read += stats["bytes"]
            return y
        packed, scale = loader()
        size = packed.nbytes + scale.nbytes
        # All down projections in the supported architecture are the same size.
        # Reuse slots in one file and bound cumulative writes to two cache fills.
        if size <= self.budget and self.written + size <= 2 * self.budget:
            if self.file is None:
                self.file = tempfile.TemporaryFile(buffering=0)
                self.slot = size
            if size != self.slot:
                raise ValueError("variable cache slot size")
            if self.used + size > self.budget:
                _, old = self.entries.popitem(last=False)
                self.used -= old.size
                self.file.seek(old.base)
            else:
                self.file.seek(self.used)
            self.entries[key] = Pages(self.file, packed, scale, tiled=self.mapped)
            self.used += size
            self.written += size
        return dense(x, packed, scale, native=self.native)

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
        self.entries.clear()
        self.used = 0


class ExpertMaps:
    """LRU of pairs of read-only original expert views, charged by tensor payload."""

    def __init__(self, budget):
        if budget < 0:
            raise ValueError("mapping budget cannot be negative")
        self.budget = budget
        self.entries = OrderedDict()
        self.used = self.peak = self.hits = self.misses = self.hit_bytes = 0

    def pair(self, name, expert, shard):
        key = name, int(expert)
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            pair, size = self.entries[key]
            self.hit_bytes += size
            return pair
        self.misses += 1
        pair = tuple(shard(k).get(k, int(expert), mapped=True) for k in (name, name + "_scale"))
        size = sum(a.nbytes for a in pair)
        if size <= self.budget:
            while self.used + size > self.budget:
                _, (_, old_size) = self.entries.popitem(last=False)
                self.used -= old_size
            self.entries[key] = pair, size
            self.used += size
            self.peak = max(self.used, self.peak)
        return pair

    def close(self):
        self.entries.clear()
        self.used = 0
