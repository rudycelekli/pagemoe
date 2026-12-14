"""Reconstruct block boundaries without accessing weights or server claims."""
from pagemoe.adapters import MODELS
from pagemoe.guard import PassGuard
from pagemoe.lookup import propose, repair


def upstream(history, k):
    """Match the exact boundaries of b13171 common_ngram_simple_draft for N=3, M=48."""
    end = len(history)-1
    if end <= 52:
        return []
    key = history[-3:]
    for j in range(end-4, 0, -1):
        if history[j:j+3] == key:
            if end-j-3 < 3:
                return []
            return history[j+3:min(end,j+3+k)]
    return []


def simulate(source, target, native, guarded):
    width = 32 if native else 49
    base = propose if native else upstream

    def baseline(prefix, k):
        return base(source+prefix, k)

    shadow = PassGuard(baseline, width, 512, extra=8)
    n, positions, trace = 1, 0, []
    while n < len(target):
        prefix = target[:n]
        k = min(width, 512-n)-1
        guess = (shadow.choose(prefix, repair(source, prefix, k)) if guarded else baseline(prefix, k))
        positions += len(guess)+1
        trace.append([n, len(trace)+1, positions, shadow.virtual])
        for pred, truth in zip(guess,target[n:]):
            if pred != truth or truth in MODELS["qwen3"].eos:
                break
            n += 1
        n += 1
    return trace


def check_guard(row):
    native = "lookup" in row
    target = row["ids"].copy()
    if row["stop"] == "eos" and target[-1] not in MODELS["qwen3"].eos:
        target.append(-1)
    base = simulate(row["input_ids"],target,native,False)
    measured = simulate(row["input_ids"],target,native,True)
    if not base or not measured:
        raise ValueError("expected completed guarded passes")
    if native:
        if (row["lookup"]["passes"], row["lookup"]["positions"]) != (len(measured), measured[-1][2]):
            raise ValueError("native guard replay mismatch")
    elif [r[:4] for r in row["guard"]] != measured or any(r[4]<0 for r in row["guard"]):
        raise ValueError("guard trace differs from independent lookup replay")
    if len(measured)>len(base) or measured[-1][2]>base[-1][2]+8:
        raise ValueError("guard violated")
    return dict(baseline_calls=len(base), baseline_positions=base[-1][2],
                calls=len(measured), positions=measured[-1][2])
