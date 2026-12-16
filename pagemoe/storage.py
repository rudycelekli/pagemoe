"""Read only the requested rows of a local shard or a pinned public research slice."""

import hashlib
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

REV = "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
BF_REV = "173c7520f36aca27fd694aeb5835c42b1a182827"
TYPES = {"F32": "<f4", "BF16": "<u2", "U8": "u1"}


def unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def fetch(url, start, size, reserve=None):
    end = start + size - 1
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(3):
        if reserve:
            reserve(size)
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                content_range = r.headers.get("Content-Range", "")
                if r.status != 206 or not re.fullmatch(f"bytes {start}-{end}/[0-9]+", content_range):
                    raise ValueError("server did not honor the requested byte range")
                data = r.read(size)
                if len(data) != size:
                    raise OSError("short range response")
                return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


class Shard:
    types = TYPES

    def __init__(self, source, remote=False, reader=fetch):
        self.reader = reader
        self.source = source
        self.remote = remote
        self.bytes = 0
        self.mapped_bytes = 0
        self.digest = hashlib.sha256()
        head = self.read(0, 8)
        n = int.from_bytes(head, "little")
        if not 2 <= n <= 16 << 20:
            raise ValueError("invalid header size")
        self.base = n + 8
        self.info = json.loads(self.read(8, n), object_pairs_hook=unique)
        self.info.pop("__metadata__", None)
        intervals = []
        for t in self.info.values():
            shape = t["shape"]
            if not shape or not all(type(i) is int and i > 0 for i in shape):
                raise ValueError("invalid shape")
            a, b = t["data_offsets"]
            if a < 0 or b - a != math.prod(shape) * np.dtype(self.types[t["dtype"]]).itemsize:
                raise ValueError("bad tensor bounds")
            intervals.append((a, b))
        pos = 0
        for a, b in sorted(intervals):
            if a != pos:
                raise ValueError("noncontiguous or overlapping tensors")
            pos = b
        if not remote and os.stat(source).st_size != pos + self.base:
            raise ValueError("incomplete shard")

    def read(self, start, size):
        if self.remote:
            data = self.reader(self.source, start, size)
            self.digest.update(data)
        else:
            with open(self.source, "rb", buffering=0) as f:
                f.seek(start)
                data = f.read(size)
                if len(data) != size:
                    raise ValueError("incomplete read")
        self.bytes += size
        return data

    def get(self, name, row=None, count=1, *, mapped=False):
        t = self.info[name]
        a, b = t["data_offsets"]
        shape = t["shape"]
        if row is not None:
            if not (0 <= row and count > 0 and row + count <= shape[0]):
                raise ValueError(f"row outside {name}")
            row = int(row)
            stride = (b - a) // shape[0]
            a += row * stride
            b = a + count * stride
            shape = ([count] if count != 1 else []) + shape[1:]
        if mapped:
            if self.remote or t["dtype"] != "U8" or row is None or count != 1:
                raise ValueError("mapping requires a local U8 expert slice")
            # Map only this expert. A read-only view keeps its mapping alive until
            # the last array reference is released. No persistent shard mapping.
            with open(self.source, "rb") as f:
                if os.fstat(f.fileno()).st_size < self.base + b:
                    raise ValueError("truncated mapped slice")
                view = np.memmap(f, dtype="u1", mode="r", offset=self.base + a, shape=tuple(shape))
            self.mapped_bytes += b - a
            return view
        x = np.frombuffer(self.read(self.base + a, b - a), self.types[t["dtype"]]).reshape(shape)
        if t["dtype"] == "BF16":
            return (x.astype("<u4") << 16).view("<f4")
        return x


def amazon(index, bf16=False):
    if index not in (1, 2, 3):
        raise ValueError("public probe is restricted to the first three shards")
    repo, rev = ("Ergo-bf16", BF_REV) if bf16 else ("Ergo", REV)
    url = f"https://huggingface.co/Amazon-FMR/{repo}/resolve/{rev}/model-{index:05}-of-00065.safetensors"
    return Shard(url, remote=True)


class Weights:
    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads((self.root / "config.json").read_text(), object_pairs_hook=unique)
        index = self.root / "model.safetensors.index.json"
        self.files = {}
        self.index = (
            json.loads(index.read_text(), object_pairs_hook=unique)["weight_map"]
            if index.exists()
            else None
        )

    def open_shard(self, filename):
        return Shard(self.root / filename)

    def shard(self, name):
        filename = self.index[name] if self.index is not None else "model.safetensors"
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.safetensors", filename):
            raise ValueError("invalid shard name")
        if filename not in self.files:
            self.files[filename] = self.open_shard(filename)
        return self.files[filename]

    def get(self, name, *args):
        return self.shard(name).get(name, *args)
