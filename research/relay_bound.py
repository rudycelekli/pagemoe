"""Offline scheduling bound. Costs are positive integer microseconds, not a latency guarantee."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Schedule:
    cost: int
    widths: tuple


def optimal(backlog,prices,single,pair,gap):
    """Minimum cost through the first paired step with a per-step gap ceiling.

    A nonterminal slice of width w reduces backlog by w-1, since the target
    advances. Only the terminal slice may have a partial tile. None = infeasible.
    """
    values=[backlog,single,pair,gap,*prices.keys(),*prices.values()]
    if not all(type(v) is int and v>0 for v in values) or backlog>1536 or any(w>128 for w in prices):
        raise ValueError("expected a bounded positive integer price table")
    widths=[w for w in prices if w%16==0]
    best=[None]
    for d in range(1,backlog+1):
        choices=[]
        if d in prices and prices[d]+pair<=gap:
            choices.append(Schedule(prices[d]+pair,(d,)))
        for w in widths:
            if w<d and single+prices[w]<=gap:
                suffix=best[d-w+1]
                if suffix:
                    choices.append(Schedule(prices[w]+single+suffix.cost,(w,*suffix.widths)))
        best.append(min(choices,key=lambda s:(s.cost,len(s.widths),s.widths),default=None))
    return best[backlog]


def slice_errors(events):
    """Check predictions against realized draft work without inferring untried times."""
    slices=[e for e in events if e[4] and e[3]]
    return dict(
        observed=len(slices),over_budget=sum(5*e[5]>3*e[3] for e in slices),
        after_first=sum(5*e[5]>3*e[3] for e in slices[1:]),
        peak_ratio=max((e[5]/e[3] for e in slices),default=None))
