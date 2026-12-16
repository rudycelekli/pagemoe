"""Exact final-position scoring of related prompts with a single layer of KV."""

import numpy as np

from .core import norm
from .residency import Residency


def branch_logits(model, sequences, *, resident_mib=12, labels=None):
    """Share complete prefix tiles, then overwrite the private tail for each branch.

    This is a scoring pass only. It leaves no autoregressive cache. Fresh layer
    weights can stay warm across all branches, including disjoint requests.
    """
    ids = [list(s) for s in sequences]
    tile = model.tile
    if not tile or not ids or any(not s for s in ids):
        raise ValueError("need nonempty token sequences and a positive tile width")
    if len(ids) > 32 or sum(map(len, ids)) > 16384:
        raise ValueError("split large batches before scoring")
    if model.window and model.window.residency:
        raise ValueError("requires a dedicated decoder with no existing residency")
    if labels is not None:
        if not model.spec.tied or not model.window:
            raise ValueError("restricted scoring needs a tied, windowed output head")
        labels = list(labels)
        if not labels or len(labels) > 256 or any(type(i) is not int or i < 0 for i in labels):
            raise ValueError("expected one to 256 nonnegative label ids")
    common = 0
    for group in zip(*ids):
        if min(group) != max(group):
            break
        common += 1
    # One private tile is always left for each final position, even for duplicates.
    split = min(common, min(map(len, ids)) - 1) // tile * tile
    parts = [(0, ids[0][:split])] + [(split, s[split:]) for s in ids]
    blocks = [
        [
            (pos, seq[pos - offset : pos - offset + tile], None)
            for pos in range(offset, offset + len(seq), tile)
        ]
        for offset, seq in parts
    ]
    c = model.spec
    cache = np.empty((1, 2, max(map(len, ids)), c.kv, c.dim), "f")
    keep = Residency(resident_mib) if model.window and resident_mib else None
    if keep:
        model.window.residency = keep
    try:
        for layer in range(c.layers):
            if keep:
                keep.clear()
            for branch in blocks:
                for j, (pos, tokens, h) in enumerate(branch):
                    value = model._chunk(tokens, pos, cache, False, layer=layer, hidden=h)
                    branch[j] = (pos, tokens, value)
    finally:
        if keep:
            keep.clear()
            model.window.residency = None
    head = "model.embed_tokens" if c.tied else "lm_head"
    selected = model.window.embeddings(labels) if labels is not None else None
    logits = []
    for branch in blocks[1:]:
        final = norm(branch[-1][2][-1], model.w["model.norm.weight"], c.eps)
        if selected is None:
            logits.append(model.linear(final, head))
        else:
            packed = model.affine(final, *selected, model.parallel, c.bits, model.fp16, 1)
            logits.append(np.frombuffer(packed, "f"))
    if not all(np.isfinite(v).all() for v in logits):
        raise ArithmeticError("nonfinite logits")
    return logits, dict(
        kvBytes=cache.nbytes,
        sharedTokens=split,
        savedTokens=split * (len(ids) - 1),
        packedPeak=keep.peak if keep else 0,
    )
