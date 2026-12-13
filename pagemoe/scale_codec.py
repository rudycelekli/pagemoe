"""Experimental independent E8M0 scale records for routed MXFP4 matrices."""

import numpy as np

from . import _cpu


def fit(histogram):
    counts = np.asarray(histogram, dtype=np.float64)
    if (
        counts.shape != (256,)
        or not np.isfinite(counts).all()
        or counts.min() < 0
        or not counts.sum()
    ):
        raise ValueError("expected 256 nonnegative counts")
    # Largest remainder quantization, reserving one count for each unseen symbol.
    target = counts / counts.sum() * (16384 - 256)
    quant = np.floor(target).astype("<u2") + 1
    missing = 16384 - int(quant.sum())
    quant[np.argsort(quant - target, kind="stable")[:missing]] += 1
    return quant.astype("<u2").tobytes()


def encode(row, model):
    raw = bytes(row)
    packed = _cpu.codec(raw, model, len(raw), False)
    return packed if len(packed) < len(raw) else raw


def decode(blob, model, width):
    if len(blob) == width:
        return blob
    return _cpu.codec(blob, model, width, True)
