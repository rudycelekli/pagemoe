"""Learn shared FP4 pair dictionaries, then allocate precision across coupled projections."""
import numpy as np

from pagemoe.core import relu2
from pagemoe.pages import FP4, scales

PAIRS = np.stack([np.tile(FP4, 16), np.repeat(FP4, 16)], axis=1).astype(np.float64)


def dictionary(counts, bits):
    """Weighted k-medoids over the 256 possible input bytes. Store only FP4 pairs."""
    counts = np.asarray(counts, dtype=np.float64)
    if (bits not in (2, 3) or counts.shape != (256,) or not np.isfinite(counts).all()
            or np.any(counts < 0) or counts.sum() <= 0):
        raise ValueError("invalid histogram")
    distance = ((PAIRS[:, None] - PAIRS[None, :])**2).sum(axis=2)
    # Deterministic weighted farthest-first, followed by discrete Lloyd steps.
    ids = [int(np.argmax(counts))]
    best = distance[:, ids[0]]
    for _ in range(4**bits - 1):
        ids.append(int(np.argmax(best * counts)))
        best = np.minimum(best, distance[:, ids[-1]])
    for _ in range(12):
        assignment = np.argmin(distance[:, ids], axis=1)
        updated = ids.copy()
        for i in range(len(ids)):
            members = np.flatnonzero(assignment == i)
            if len(members) and counts[members].sum():
                updated[i] = int(np.argmin(counts[members] @ distance[members]))
        if updated == ids:
            break
        ids = updated
    return dict(pairs=ids, map=np.argmin(distance[:, ids], axis=1).tolist())


def codebooks(histograms):
    return [{b: dictionary(histograms[i], b) for b in (2, 3)} for i in (0, 2)]


def allocate(cost, total):
    """Exact DP for the additive page surrogate under an exact integer byte budget."""
    cost = np.asarray(cost)
    if (cost.ndim != 3 or cost.shape[1:] != (3, 3) or not len(cost)
            or not np.isfinite(cost).all() or not 4*len(cost) <= total <= 8*len(cost)):
        raise ValueError("invalid costs or budget")
    budget = total - len(cost)*4
    prev = np.full(budget+1, np.inf)
    prev[0] = 0
    choices = []
    for block in cost:
        options = np.full((9, budget+1), np.inf)
        for i in range(3):
            for j in range(3):
                shift = i+j
                if shift <= budget:
                    options[3*i+j, shift:] = prev[:budget+1-shift] + block[i, j]
        choices.append(options.argmin(axis=0))
        prev = options.min(axis=0)
    result = []
    for ids in reversed(choices):
        i, j = divmod(int(ids[budget]), 3)
        result.append([2+i, 2+j])
        budget -= i+j
    return result[::-1]


def expand(data, exp, book, bits):
    if bits != 4:
        pair = book[bits]
        lut = np.array(pair["pairs"], "u1")[pair["map"]]
        data = lut[data]
    values = PAIRS.astype("f")[data].reshape(len(data), -1, 32)
    values *= scales(exp)[:, :, None]
    return values.reshape(len(data), -1)


def plans(pages, books, calibration, test):
    """The allocator never sees test inputs. Compute the reference separately."""
    n = calibration.shape[1]
    costs = np.zeros((len(pages), 3, 3))
    expected = np.zeros((len(test), n), dtype=np.float64)
    for index, (u, s, d, t) in enumerate(pages):
        up = [expand(u, s, books[0], b) for b in (2, 3, 4)]
        down = [expand(d, t, books[1], b) for b in (2, 3, 4)]
        # The loss is the squared error of this page's actual nonlinear output.
        # Use its 32x32 Gram matrices to avoid nine large output temporaries.
        activations = [relu2(calibration @ w.T).astype('d') for w in up]
        truth = activations[-1]
        for j, w in enumerate(down):
            gram = (w.T @ w).astype("d")
            cross = (w.T @ down[-1]).astype("d")
            for i, a in enumerate(activations):
                costs[index, i, j] = ((a @ gram)*a - 2*(a @ cross)*truth).sum()
        costs[index] -= costs[index, 2, 2]
        expected += relu2(test @ up[-1].T) @ down[-1].T
    count = len(pages)
    adaptive = allocate(costs, 6*count)
    return dict(fixed=[[3, 3]]*count, protect_up=[[4, 2]]*count,
                protect_down=[[2, 4]]*count, adaptive=adaptive,
                rotated=adaptive[count//2:]+adaptive[:count//2]), expected
