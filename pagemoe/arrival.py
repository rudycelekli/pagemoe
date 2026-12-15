"""Conservative streaming comparisons from complete single-request CPU traces."""
import math


def elapsed_bounds(row):
    """Bound time to each content ID by allocating unclassified overhead last or first."""
    setup = row["files_ms"] + 1000*row["load_s"]
    upper = row["wall_ms"] - row["total_ms"]
    n = row["content_tokens"]
    stamps = row["token_ms"]
    if (not 0<n<=len(stamps)==len(row["ids"])
            or not all(math.isfinite(v) and v>0 for v in
                       [row["files_ms"],row["load_s"],row["total_ms"],row["wall_ms"],*stamps])
            or any(b<=a for a,b in zip(stamps,stamps[1:]))
            or stamps[-1]>row["total_ms"] or upper<setup-.001):
        raise ValueError("inconsistent arrival times")
    return [(setup+s, max(upper,setup)+s) for s in stamps[:n]]


def sustained(candidate, control, *, start=128, margin=.05):
    """Worst-case lead over all identical stops including complete process exit.

    None means that outputs or stop conditions differ. Quality is reported
    separately. Positive slack tolerates this many ms of extra candidate setup.
    """
    if type(start) is not int or start<1 or not 0<=margin<1:
        raise ValueError("invalid stopping rule")
    if any(candidate[k]!=control[k] for k in
           ("input_ids","ids","size","task","threads","repeat","content_tokens","stop")):
        return None
    a,b = map(elapsed_bounds,(candidate,control))
    n = len(a)
    if n<start:
        return None
    # Exit has no uncertainty because both wall clocks include shutdown.
    slack = [(1-margin)*y[0]-x[1] for x,y in zip(a,b)]
    slack.append((1-margin)*control["wall_ms"]-candidate["wall_ms"])
    last = max((i for i,v in enumerate(slack,1) if v<0),default=0)
    worst = min(range(start-1,n+1),key=slack.__getitem__)
    return dict(from_token=last+1 if last<n else None,
                slack_ms=slack[worst],limiting_stop=worst+1 if worst<n else "exit",
                qualified=all(r["correct"] and r["eligible"] for r in (candidate,control)))


def transfer(rows, mode="always", control="stock1", **rule):
    """Select from the first order, then independently check the reverse order."""
    def one(m,i):
        r, = (r for r in rows if r["repeat"]==i and r["mode"]==m)
        return r
    def passes(test):
        return bool(test and test["qualified"] and test["slack_ms"]>=0)
    first = sustained(one(mode,0),one(control,0),**rule)
    use = passes(first)
    second = sustained(one(mode,1),one(control,1),**rule)
    stable = one(mode,0)["ids"]==one(mode,1)["ids"]
    return dict(orders=[first,second],selected=use,
                repeated=use and stable and passes(second))
