"""Independent decoding trace checks and fixed-transcript interventions."""
from collections import Counter
from functools import lru_cache

from pagemoe.device import WIDTHS, WIDE
from pagemoe.horizon import Horizon, proposal


def match(guess,answer,n):
    for i,t in enumerate(guess):
        if n+i>=len(answer) or answer[n+i]!=t:
            return i
    return len(guess)


def audit(prompt,answer,events,price,*,limit=512):
    """Answer includes the terminal marker. No guesses contain a Qwen stop ID."""
    if not events or events[0][0]!=1:
        raise ValueError("missing initial decision")
    policy = Horizon(price,len(prompt))
    n = 1
    accepted = offered = 0
    excess = []
    for at,elapsed,group,count,credit,width in events:
        if n!=at or n>=len(answer) or elapsed<0:
            raise ValueError("committed prefix mismatch")
        guess = policy.advance(prompt+answer[:n],min(policy.widths[-1],limit-n-1),elapsed)
        if policy.trace[-1]!=[at,elapsed,group,count,credit,width]:
            raise ValueError(f"unreproducible decision at {at}")
        got = match(guess,answer,n)
        n += 1+got
        accepted += got
        offered += width
        excess.append(policy.spent-(n-1)*price[0])
    # b13171 can bypass the speculative subsystem for the last capped ID.
    tail = int(n==limit-1 and len(answer)==limit)
    if n+tail!=len(answer) or max(excess)>4*price[0]:
        raise ValueError("incomplete decision coverage or bound violation")
    return dict(widths=dict(Counter(str(e[-1]) for e in events)),offered=offered,accepted=accepted,
                hidden_origins=policy.hidden,labels=sum(policy.trials.values()),ordinary_tail=tail,
                max_excess_us=max(excess),estimated_us=policy.spent+tail*price[0])


def frontier(prompt,answer,price):
    """Exact credit-constrained oracle and smallest reserve attaining the free optimum.

    At the same prefix a cheaper feasible path has at least as much remaining
    credit. For the unrestricted optimum, break ties by smaller required reserve.
    No future edge depends on prior actions under the fixed-transcript model.
    """
    widths = WIDE if len(price)==7 else WIDTHS
    end = len(answer)
    best = {1:(0,0)}
    safe = {1:0}
    for n in range(1,end):
        _,guess=proposal(prompt+answer[:n],len(prompt),(151643,151645),widths[-1])
        got=match(guess,answer,n)
        paid,reserve=best[n]
        for width,cost in zip(widths,price):
            if width>min(len(guess),511-n):
                break
            dst=n+1+min(width,got)
            path=(paid+cost,max(reserve,paid+cost-n*price[0]))
            if dst not in best or path<best[dst]:
                best[dst]=path
            # The width must be affordable even if no guess matches.
            fee=safe[n]+cost
            if fee<=(n+4)*price[0] and (dst not in safe or fee<safe[dst]):
                safe[dst]=fee
    return best[end][0],safe[end],best[end][1]


def oracle(prompt,answer,price):
    return frontier(prompt,answer,price)[0]


def simulate(prompt,answer,price,*,shadow,reserve=False):
    clock = Horizon(price,len(prompt),shadow=shadow,reserve=reserve)
    n,elapsed = 1,0
    while n<len(answer):
        guess = clock.advance(prompt+answer[:n],min(clock.widths[-1],511-n),elapsed)
        n += 1+match(guess,answer,n)
        elapsed = price[clock.last]
    return clock.spent


@lru_cache(maxsize=64)
def counterfactual(prompt,answer,price):
    prompt,answer = list(prompt),list(answer)
    low,safe,reserve = frontier(prompt,answer,price)
    full = simulate(prompt,answer,price,shadow=True)
    chosen = simulate(prompt,answer,price,shadow=False)
    retry = simulate(prompt,answer,price,shadow=True,reserve=True)
    plain = (len(answer)-1)*price[0]
    if not low<=safe<=min(full,chosen,retry,plain) or max(full,chosen,retry)>plain+4*price[0]:
        raise ValueError("invalid offline bounds")
    return dict(plain_us=plain,oracle_us=low,safe_us=safe,reserve_us=reserve,
                shadow_us=full,chosen_only_us=chosen,retry_us=retry)


@lru_cache(maxsize=128)
def transplant(prompt,answer,home,foreign):
    """Intervention only. Use foreign prices, evaluate issued work at home prices.

    The foreign profile supplies both estimates and virtual elapsed times to isolate
    price-table differences. No made-up wall latency is used in a measured outcome.
    """
    clock=Horizon(foreign,len(prompt))
    cost=elapsed=0
    n=1
    while n<len(answer):
        guess=clock.advance(list(prompt+answer[:n]),min(clock.widths[-1],511-n),elapsed)
        cost+=home[clock.last]
        elapsed=foreign[clock.last]
        n+=1+match(guess,answer,n)
    return cost


def gap_audit(prompt, answer, events, price, at, offered):
    """Bound a single absent interval without changing any recorded measurement.

    The number of proposals is independently counted by the server. Only
    the previous width's live cost varies with the missing sample. Once all
    earlier actions are fixed, the cost is nondecreasing and every rival
    score is fixed. Replaying the same actions thus restricts the possible
    *clipped* samples to one interval. Reject incompatible suffixes.
    """
    if not events or [r[0] for r in events]!=sorted({r[0] for r in events}):
        raise ValueError("invalid record order")
    i = sum(e[0]<at for e in events)
    if not 0<i<len(events) or events[i][0]==at:
        raise ValueError("expected one interior gap")
    widths = WIDE if len(price)==7 else WIDTHS
    previous = events[i-1][5]
    missing = offered-sum(e[5] for e in events)
    if not previous or missing not in widths:
        raise ValueError("unsupported missing step")
    base = price[widths.index(previous)]
    rows = events[:i]+[[at,None,None,None,None,missing]]+events[i:]

    def compare(sample):
        c = Horizon(price,len(prompt))
        n = 1
        for j,row in enumerate(rows):
            if row[0]!=n or n>=len(answer):
                raise ValueError("unexplained jump")
            guess = c.advance(prompt+answer[:n],min(widths[-1],511-n),sample if j==i else row[1])
            if j!=i and c.trace[-1][:5]!=row[:5]:
                raise ValueError("inconsistent recorded fields")
            if len(guess)!=row[5]:
                if j>=i and len(guess)==previous:
                    return -1
                if j>=i and row[5]==previous:
                    return 1
                raise ValueError("inconsistent action")
            n += 1+match(guess,answer,n)
        return 0

    def boundary(threshold):
        low,high = max(1,base//2),2*base+1
        while low<high:
            mid = (low+high)//2
            if compare(mid)<threshold:
                low = mid+1
            else:
                high = mid
        return low

    lo,hi = boundary(0),boundary(1)-1
    if lo>hi or compare(lo)!=0 or compare(hi)!=0:
        raise ValueError("no compatible elapsed time")
    group,guess = proposal(prompt+answer[:at],len(prompt),(151643,151645),widths[-1])
    credit = (at+3)*price[0]-sum(price[widths.index(r[5])] for r in events[:i])
    rows[i] = [at,lo,group,len(guess),credit,missing]
    stats = audit(prompt,answer,rows,price)
    stats["gap"] = dict(index=i,derived=[at,None,group,len(guess),credit,missing],
                        compatible_clipped_us=[lo,hi])
    return stats


def fork_on_reserve(prompt,answer,events,price):
    """Replay the same clock to first divergence. Use table costs thereafter."""
    normal=Horizon(price,len(prompt))
    retry=Horizon(price,len(prompt),reserve=True)
    for at,elapsed,*_ in events:
        cap=min(normal.widths[-1],511-at)
        old=normal.advance(prompt+answer[:at],cap,elapsed)
        new=retry.advance(prompt+answer[:at],cap,elapsed)
        if old==new:
            continue

        def finish(c,guess):
            n=at
            while True:
                n+=1+match(guess,answer,n)
                if n==len(answer):
                    return c.spent
                guess=c.advance(prompt+answer[:n],min(c.widths[-1],511-n),price[c.last])

        return dict(at=at,old=len(old),new=len(new),reserve_us=retry.reserve,
                    standard_us=finish(normal,old),retry_us=finish(retry,new))
    return None
