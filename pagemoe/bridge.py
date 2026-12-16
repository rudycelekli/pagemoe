"""Experimental cross-model expert translation. This is a lossy feature path."""

from dataclasses import dataclass

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-20)


def ridge(x, y, penalty=0.01):
    """Relative regularization per nonzero dimension. No intercept added."""
    if x.ndim != 2 or y.ndim != 2 or not len(x) or len(x) != len(y) or penalty <= 0:
        raise ValueError("invalid paired examples")
    a = x.astype("d")
    dual = len(a) <= a.shape[1]
    g = a @ a.T if dual else a.T @ a
    g.flat[:: len(g) + 1] += max(penalty * np.trace(g) / len(g), 1e-12)
    return (a.T @ np.linalg.solve(g, y) if dual else np.linalg.solve(g, a.T @ y)).astype("f")


def coordinates(train, rank):
    """Affine encoder with whitened train-set principal components and bias."""
    if not 0 < rank < min(train.shape):
        raise ValueError("rank outside training dimensions")
    mu = train.mean(axis=0, dtype="d")
    x = train - mu
    values, vectors = np.linalg.eigh(x @ x.T)
    if values[-rank] <= values[-1] * 1e-10:
        raise ValueError("insufficient independent examples")
    w = x.T @ vectors[:, -rank:] * np.sqrt(len(train)) / values[-rank:]
    return affine_matrix(w, mu)


def affine_matrix(w, mu):
    matrix = np.zeros((len(mu) + 1, w.shape[1] + 1), "f")
    matrix[:-1, :-1] = w
    matrix[-1, :-1] = -mu @ w
    matrix[-1, -1] = 1
    return matrix


def augment(x):
    return np.column_stack((x, np.ones(len(x), "f")))


def activate(x, gate):
    if gate is None:
        return np.maximum(x, 0) ** 2
    return x * (gate * np.exp(-np.logaddexp(0, -gate)))


@dataclass(frozen=True)
class Int8:
    codes: np.ndarray
    scale: np.ndarray

    @classmethod
    def pack(cls, x):
        if not np.isfinite(x).all():
            raise ValueError("nonfinite weights")
        scale = np.max(abs(x), axis=1, keepdims=True) / 127
        scale[scale == 0] = 1
        return cls(np.rint(x / scale).clip(-127, 127).astype("i1"), scale.astype("f"))

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scale.nbytes

    def __rmatmul__(self, x):
        return x @ (self.codes * self.scale)

    __array_priority__ = 1000


@dataclass(frozen=True)
class Expert:
    up: object
    down: object
    gate: object = None

    def __call__(self, z):
        return activate(z @ self.up, None if self.gate is None else z @ self.gate) @ self.down

    def pack(self):
        return Expert(
            Int8.pack(self.up), Int8.pack(self.down), None if self.gate is None else Int8.pack(self.gate)
        )

    @property
    def nbytes(self):
        return self.up.nbytes + self.down.nbytes + (0 if self.gate is None else self.gate.nbytes)


def fold(a, b, up, down, gate=None):
    """Fuse native input and output translations around the original nonlinearity."""
    if down.T.shape != up.shape or (gate is not None and gate.shape != up.shape):
        raise ValueError("mismatched native dimensions")
    return Expert(a @ up.T, down.T @ b, None if gate is None else a @ gate.T)


def choose(z, router, bias):
    logits = z @ router
    scores = np.exp(-np.logaddexp(0, -logits)) + bias
    if scores.shape != logits.shape or not np.isfinite(scores).all():
        raise ValueError("invalid router")
    ids = scores.argmax(axis=1)
    return ids, scores[np.arange(len(z)), ids, None]


def dispatch(z, ids, bank):
    """Execute only requested experts, grouping and restoring original row order."""
    if (
        ids.shape != (len(z),)
        or ids.dtype.kind not in "iu"
        or not len(z)
        or ids.min() < 0
        or ids.max() >= len(bank)
    ):
        raise ValueError("invalid assignments")
    out = np.empty(
        (
            len(z),
            bank[0].down.codes.shape[1] if isinstance(bank[0].down, Int8) else bank[0].down.shape[1],
        ),
        "f",
    )
    for index in np.unique(ids):
        rows = ids == index
        out[rows] = bank[index](z[rows])
    if not np.isfinite(out).all():
        raise ValueError("invalid expert output")
    return out
