"""Sharp fixed-depth break-even bounds under a linear scan cost model.

The graph describes greedy, fixed-horizon decoding. Each accepted prefix is
followed by a correction or a bonus. A rejected suffix still costs work.
"""
from fractions import Fraction


def transitions(mask, depth, i):
    # k guesses plus room for the correction/bonus. Stop at the first
    # definite mismatch. An unknown can terminate OR extend this scan.
    k = min(depth, len(mask)-i-1)
    for j in range(i, i+k+1):
        if j == i+k or mask[j] != "+":
            yield j+1, k
        if mask[j] == "-":
            break


def extreme(mask, depth, price, *, best):
    """Return (saved scans, proposed IDs) minimizing/maximizing net savings."""
    if not 1 <= depth <= 7 or len(mask) < 2 or set(mask)-set("+-?"):
        raise ValueError("need depth 1..7 and at least two transitions")
    price = Fraction(price)
    if price < 0:
        raise ValueError("negative marginal cost")
    choose = max if best else min
    # Each edge covers disjoint labels. Its successor cannot depend on any
    # unobserved guesses following a rejection, since the cursor rewinds.
    dp = [(0, 0)]*(len(mask)+1)
    for i in range(len(mask)-1, -1, -1):
        edges = ((j-i-1 + dp[j][0], k + dp[j][1])
                 for j, k in transitions(mask, depth, i))
        dp[i] = choose(edges, key=lambda pair: pair[0]*price.denominator - pair[1]*price.numerator)
    return dp[0]


def threshold(mask, depth, *, best):
    """Exact fractional optimization. Every path has at least one guess."""
    rate = Fraction(0)
    while True:
        saved, proposed = extreme(mask, depth, rate, best=best)
        updated = Fraction(saved, proposed)
        if updated == rate:
            return updated
        rate = updated


def curve(mask):
    return {str(d): [str(threshold(mask, d, best=b)) for b in (False, True)]
            for d in range(1, 8)}


def robust_depth(mask, price):
    """Ex-post maximin choice, including depth zero. Ties prefer less work."""
    price = Fraction(price)
    candidates = [(Fraction(0), 0)]
    for d in range(1, 8):
        saved, proposed = extreme(mask, d, price, best=False)
        candidates.append((saved-price*proposed, -d))
    gain, negative_depth = max(candidates)
    return -negative_depth, gain
