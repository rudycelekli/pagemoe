"""A local two-family classifier. Input is the pooled Ergo state before routed layer one."""

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from .bridge import Expert, Int8, augment, choose, dispatch, ridge, unit


@dataclass(frozen=True)
class Family:
    numbers: np.ndarray
    router: np.ndarray
    bias: np.ndarray
    experts: list

    def project(self, z):
        ids, _ = choose(z, self.router, self.bias)
        return unit(dispatch(z, ids, self.experts)), self.numbers[ids]


@dataclass(frozen=True)
class Readout:
    center: np.ndarray
    weight: np.ndarray

    @classmethod
    def fit(cls, x, y):
        center = x.mean(0)
        return cls(center, ridge(unit(x - center), y, 0.1))

    def __call__(self, x):
        return unit(x - self.center) @ self.weight


@dataclass(frozen=True)
class Portable:
    encoder: np.ndarray
    families: tuple
    heads: tuple
    weights: np.ndarray

    def predict(self, host):
        if host.ndim != 2 or host.shape[1] + 1 != len(self.encoder) or not np.isfinite(host).all():
            raise ValueError("invalid host input")
        scores = self.weights[0] * self.heads[0](host)
        routes = {}
        z = augment(host) @ self.encoder
        for name, family, head, w in zip(
            ("ergo", "kimi"), self.families, self.heads[1:], self.weights[1:]
        ):
            if w:
                feature, ids = family.project(z)
                routes[name] = ids
                scores += w * head(feature)
        return scores, routes

    def arrays(self):
        parts = {"encoder": self.encoder, "weights": self.weights}
        for j, h in enumerate(self.heads):
            parts[f"center{j}"] = h.center
            parts[f"head{j}"] = h.weight
        for j, family in enumerate(self.families):
            for name in ("numbers", "router", "bias"):
                parts[f"{j}_{name}"] = getattr(family, name)
            for k, e in enumerate(family.experts):
                for key in ("up", "down", "gate"):
                    q = getattr(e, key)
                    if q is not None:
                        parts[f"{j}_{k}_{key}"] = q.codes
                        parts[f"{j}_{k}_{key}_scale"] = q.scale
        return parts

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez(f, **self.arrays())

    @classmethod
    def load(cls, path):
        """Load a locally compiled v1 (Ergo 8192, rank 64, four experts/family) bank."""
        with ZipFile(path) as archive:
            files = archive.infolist()
            if (
                len(files) != 54
                or len(set(archive.namelist())) != 54
                or sum(info.file_size for info in files) > 12 << 20
            ):
                raise ValueError("unexpected archive size")
        with np.load(path, allow_pickle=False) as raw:

            def get(name, shape, dtype="f"):
                x = raw[name]
                if x.shape != shape or x.dtype != np.dtype(dtype) or not np.isfinite(x).all():
                    raise ValueError(f"invalid {name}")
                return x

            encoder = get("encoder", (8193, 65))
            weights = get("weights", (3,))
            if min(weights) < 0 or not np.isclose(weights.sum(), 1):
                raise ValueError("invalid mix")
            heads = tuple(
                Readout(get(f"center{j}", (d,)), get(f"head{j}", (d, 4)))
                for j, d in enumerate((8192, 64, 64))
            )
            families = []
            for j, width in enumerate((4096, 2048)):
                experts = []
                for k in range(4):

                    def projection(key, m, n):
                        name = f"{j}_{k}_{key}"
                        scales = get(name + "_scale", (m, 1))
                        if np.any(scales <= 0):
                            raise ValueError("invalid scales")
                        return Int8(get(name, (m, n), "i1"), scales)

                    experts.append(
                        Expert(
                            projection("up", 65, width),
                            projection("down", width, 64),
                            projection("gate", 65, width) if j else None,
                        )
                    )
                ids = get(f"{j}_numbers", (4,), "i4")
                if len(set(ids)) != 4 or min(ids) < 0 or max(ids) >= (384 if j else 256):
                    raise ValueError("invalid expert ids")
                families.append(
                    Family(ids, get(f"{j}_router", (65, 4)), get(f"{j}_bias", (4,)), experts)
                )
            return cls(encoder, tuple(families), heads, weights)
