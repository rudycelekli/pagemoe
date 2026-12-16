"""Exact top choice for the sum of two float64 score vectors over a byte channel.

The donor retains its scores until the receiver returns a little-endian bit mask.
Only entries that could still win need an eight-byte refinement. No weights or
text need to be retained by either endpoint after scoring.
"""

import numpy as np


def _scores(values):
    v = np.asarray(values, dtype="<f8")
    if v.ndim != 1 or not 1 <= len(v) <= 256 or not np.isfinite(v).all() or (np.abs(v) > 1e100).any():
        raise ValueError("expected 1 to 256 finite scores of bounded magnitude")
    return v


def encode(donor):
    return np.clip(np.rint(_scores(donor) * 8), -127, 127).astype("i1").tobytes()


def _possible(receiver, message):
    a = _scores(receiver)
    q = np.frombuffer(message, dtype="i1").astype("d")
    if len(q) != len(a) or (q == -128).any():
        raise ValueError("invalid advice")
    # Round-to-nearest intervals include both endpoints. Clipped tails
    # are open-ended. Keep every possible tie for argmax's first-index rule.
    lower = np.where(q == -127, -np.inf, (q - 0.5) / 8)
    upper = np.where(q == 127, np.inf, (q + 0.5) / 8)
    return a + upper >= (a + lower).max()


def request(receiver, message):
    possible = _possible(receiver, message)
    if possible.sum() == 1:
        possible[:] = False
    return np.packbits(possible, bitorder="little").tobytes()


def refine(donor, mask):
    b = _scores(donor)
    bits = np.unpackbits(np.frombuffer(mask, "u1"), bitorder="little")
    if len(mask) != (len(b) + 7) // 8 or bits[len(b) :].any():
        raise ValueError("invalid request mask")
    return b[bits[: len(b)].astype(bool)].tobytes()


def resolve(receiver, message, detail):
    a = _scores(receiver)
    choices = np.flatnonzero(_possible(a, message))
    if len(choices) == 1:
        if detail:
            raise ValueError("unexpected detail")
        return int(choices[0])
    values = _scores(np.frombuffer(detail, "<f8"))
    if len(values) != len(choices) or encode(values) != np.frombuffer(message, "i1")[choices].tobytes():
        raise ValueError("refinement inconsistent with original advice")
    return int(choices[np.argmax(a[choices] + values)])
