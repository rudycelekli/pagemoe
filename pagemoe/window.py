"""Stream packed affine rows through a fixed buffer on a single decoder."""

import hashlib
import json
import os
import time

import numpy as np

from .resources import local_file


class WeightWindow:
    """Read verified local weights without mapping the entire checkpoint.

    Projections consume borrowed views synchronously. Only the output may
    survive the next refill. A decoder and its file cursor are single-user.
    """

    def __init__(self, root, spec, mib):
        if root is None or type(mib) is not int or mib < 1:
            raise ValueError("a positive weight window needs a local checkpoint")
        shards = getattr(spec, "weight_files", {"model.safetensors": spec.weights})
        self.residency = None
        self.capacity = min(max(v[0] for v in shards.values()), mib << 20)
        self.max_capacity = self.capacity
        self.buffer = memoryview(bytearray(self.capacity))
        self.bytes_read = self.reads = self.peak = 0
        self.vectors = {}
        self.matrices = {}
        self.files = []
        try:
            for name, (size, digest) in shards.items():
                self.file = local_file(root, name).open("rb", buffering=0)
                self.files.append(self.file)
                if os.fstat(self.file.fileno()).st_size != size:
                    raise ValueError(f"wrong checkpoint size for {name}")
                h = hashlib.sha256()
                while True:
                    n = self.file.readinto(self.buffer)
                    if not n:
                        break
                    h.update(self.buffer[:n])
                if h.hexdigest() != digest:
                    raise ValueError(f"wrong revision or corrupt {name}")
                self._index(size, spec.arch != "qwen3")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.residency:
            self.residency.clear()
        for file in self.files:
            file.close()
        self.buffer.release()

    def resize(self, mib):
        if type(mib) is not int or not 1 <= mib <= 16:
            raise ValueError("automatic buffer must be 1–16 MiB")
        if self.residency:
            self.residency.clear()
        new = memoryview(bytearray(mib << 20))
        self.buffer.release()
        self.buffer = new
        self.capacity = len(new)
        self.max_capacity = max(self.max_capacity, self.capacity)

    def _index(self, size, fp16):
        self.file.seek(0)
        n = int.from_bytes(self.file.read(8), "little")
        if not 2 <= n <= min(size - 8, 1 << 20):
            raise ValueError("invalid checkpoint header")
        for key, t in json.loads(self.file.read(n)).items():
            if key == "__metadata__":
                continue
            if key in self.matrices or key in self.vectors:
                raise ValueError(f"duplicate tensor across shards: {key}")
            a, b = t["data_offsets"]
            shape, dtype = t["shape"], t["dtype"]
            if dtype not in ("U32", "F16" if fp16 else "BF16") or len(shape) not in (1, 2):
                raise ValueError(f"unsupported tensor {key}")
            rows = shape[0]
            stride = (4 if dtype == "U32" else 2) * (shape[1] if len(shape) == 2 else 1)
            if rows <= 0 or stride <= 0 or b-a != rows*stride or a < 0 or 8+n+b > size:
                raise ValueError(f"invalid bounds for {key}")
            offset = 8 + n + a
            if len(shape) == 1:
                if dtype == "U32":
                    raise ValueError("packed vector")
                self.file.seek(offset)
                v = np.frombuffer(self.file.read(b-a), "<f2" if fp16 else "<u2", count=rows)
                self.vectors[key] = v.astype("f") if fp16 else (v.astype("<u4") << 16).view("<f4")
            else:
                self.matrices[key] = offset, rows, stride, self.file

    def _parts(self, name):
        parts = tuple(self.matrices[name + "." + k] for k in ("weight", "scales", "biases"))
        if len({p[1] for p in parts}) != 1 or parts[1][2] != parts[2][2]:
            raise ValueError("inconsistent affine rows")
        return parts

    def _read(self, parts, first, count):
        used = 0
        views = []
        for offset, rows, stride, file in parts:
            end = used + count * stride
            if first < 0 or count < 1 or first + count > rows or end > len(self.buffer):
                raise ValueError("row or weight window overflow")
            view = self.buffer[used:end]
            file.seek(offset + first * stride)
            if file.readinto(view) != len(view):
                raise ValueError("short weight read")
            self.reads += 1
            self.bytes_read += len(view)
            views.append(view)
            used = end
        self.peak = max(self.peak, used)
        return views

    def embeddings(self, indices):
        parts = self._parts("model.embed_tokens")
        result = [np.empty((len(indices), stride // dtype.itemsize), dtype)
                  for (_, _, stride, _), dtype in zip(parts, map(np.dtype, ("u1", "<u2", "<u2")))]
        for i, index in enumerate(indices):
            for array, view in zip(result, self._read(parts, int(index), 1)):
                array[i] = np.frombuffer(view, array.dtype)
        return result

    def project(self, name, batch, apply, *, top1=False, reader=None, probe=None):
        parts = self._parts(name)
        # One projection may cross a shard boundary. Read its three components
        # from their owning files before handing the block to the same kernel.
        if reader and len({p[3] for p in parts}) > 1:
            reader = None
        rows = parts[0][1]
        row_bytes = sum(p[2] for p in parts)
        block = len(self.buffer) // row_bytes
        if not block:
            raise ValueError("weight window too small for one row")

        def project_rows(start, n):
            size = n*row_bytes
            cache = self.residency
            key = (name, start, n)
            sample = probe and probe[0].sample(size)
            if cache:
                saved = cache.get(key)
                if saved is not None:
                    if sample:
                        probe[1](saved, size, 0.)
                    return apply(*saved)
            # Probe the first prefill only. Reuse exactly the same packed
            # bytes for narrow and wide compute timings, never reread them.
            if sample or reader is None:
                if sample:
                    begin = time.perf_counter()
                views = self._read(parts, start, n)
                if sample:
                    probe[1](views, size, time.perf_counter()-begin)
                data = apply(*views)
            else:
                data, calls = reader(parts, start, n)
                self.bytes_read += size
                self.peak = max(self.peak, size)
                self.reads += calls
                if cache and size + cache.used <= cache.budget:
                    a, b = n*parts[0][2], n*parts[1][2]
                    views = self.buffer[:a], self.buffer[a:a+b], self.buffer[a+b:size]
            if cache and size + cache.used <= cache.budget:
                cache.admit(key, views)
            return data

        if top1:
            # Keep only the best score and vocabulary index per proposal.
            # Strict comparison preserves argmax's earliest index across blocks.
            best = np.full(batch, -np.inf, "f")
            ids = np.zeros(batch, dtype=np.intp)
            lanes = np.arange(batch)
            for start in range(0, rows, block):
                n = min(block, rows-start)
                data = project_rows(start, n)
                scores = np.frombuffer(data, "f").reshape(batch, n)
                if not np.isfinite(scores).all():
                    raise ArithmeticError("nonfinite logits")
                local = scores.argmax(axis=1)
                values = scores[lanes, local]
                update = values > best
                ids[update] = start + local[update]
                best[update] = values[update]
                del scores, data
            return ids
        if block >= rows:
            return np.frombuffer(project_rows(0, rows), "f")
        output = np.empty((batch, rows), "f")
        for start in range(0, rows, block):
            n = min(block, rows-start)
            data = project_rows(start, n)
            output[:, start:start+n] = np.frombuffer(data, "f").reshape(batch, n)
        return output.ravel()

    def stats(self):
        return dict(capacity_bytes=self.max_capacity, current_capacity_bytes=self.capacity, peak_payload_bytes=self.peak,
                    payload_bytes=self.bytes_read, read_calls=self.reads,
                    **({"residency": self.residency.stats()} if self.residency else {}))
