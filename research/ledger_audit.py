"""Independent integer replay of one-token verification and sharp path bounds."""
from research.pulse_audit import terminal_tail


def matching(edges, missing):
    """Maximum number of disjoint length-two hits on a path in linear time."""
    end = count = 0
    for i, edge in enumerate(edges):
        if i >= end and (missing if edge is None else edge):
            count += 1
            end = i+2
    return count


def interval(edges):
    return [matching(edges, False), matching(edges, True)]


def regret(bounds, attempts, hits, price):
    """Fixed unit value per successful pair, price per offer. No wall-clock units."""
    if not (0 <= hits <= attempts and hits <= bounds[0] <= bounds[1] and price >= 0):
        raise ValueError("impossible ledger")
    return [max(0,1-price)*optimum - (hits-price*attempts) for optimum in bounds]


def update(mean, sample):
    if not mean:
        return sample
    diff = min(2*mean, max(1, mean//2, sample))-mean
    # Signed division in the C++ controller truncates toward zero.
    return mean + (abs(diff)//8 if diff >= 0 else -(abs(diff)//8))


def audit(row):
    events, rounds = row["decisions"], row["rounds"]
    mode = row["mode"]
    base, ids = len(row["input_ids"]), row["ids"]
    if mode not in ("ledger","censored","always") or len(events)<2 or events[0][0]!=base:
        raise ValueError("invalid ledger start")
    n = events[-1][0] - base
    if not 1 <= n < len(ids):
        raise ValueError("impossible final position")
    full, hidden = [None]*(n-1), [None]*(n-1)
    verify, draft = [0,0], [0,0,0]
    trials, hits = [[0]*8 for _ in range(2)], [[0]*8 for _ in range(2)]
    errors = [0,0]
    declined = virtual = changed = offers = accepted = 0
    last_hit = 0
    for i,event in enumerate(events):
        pos,debt,elapsed,cost,candidate,q,actual,threshold,action = event
        if (not all(type(x) is int for x in event) or not 0 <= q <= 1000000
                or not 0 <= candidate < 151936 or not 1 <= cost <= 1500000000
                or action not in (0,1) or not 0 <= debt <= 2 or (not i and (debt or elapsed))):
            raise ValueError("invalid ledger observation")
        if i:
            prev = events[i-1]
            if (debt != pos-prev[0] or not 1 <= debt <= 1+prev[-1]
                    or not prev[3] <= elapsed <= 1500000000):
                raise ValueError("discontinuous ledger trace")
            verify[prev[-1]] = update(verify[prev[-1]], max(1,elapsed-prev[3]))
        draft[debt] = update(draft[debt], cost)
        d1 = draft[1] or draft[0]
        value = max(1,verify[0]+2*d1-(draft[2] or d1))
        cutoff = min(1000001,max(0,(verify[1]-verify[0])*1000000//value))
        b = min(q//125000,7)
        prob = [(4*q+1000000*hits[k][b])//(4+trials[k][b]) for k in (0,1)]
        forced = i<4 or i%32<2
        choice = [int(i%2==0 if forced else p>=cutoff) for p in prob]
        variant = int(mode=="censored")
        if (threshold!=cutoff or actual!=prob[variant] or
                action!=(1 if mode=="always" else choice[variant])):
            raise ValueError("decision differs from pre-outcome replay")
        if action:
            if offers >= len(rounds):
                raise ValueError("missing accepted-count record")
            model, copied, a, owed, duration, verification = rounds[offers]
            if (model!=1 or copied or owed!=debt or a not in (0,1)
                    or duration<0 or verification<=0):
                raise ValueError("bad backend round")
            accepted += a
            offers += 1
            last_hit = a
        else:
            last_hit = 0
        if i==len(events)-1:
            break  # right censored, no next decision
        j = pos-base
        if not 0 <= j < n or j+1 >= len(ids):
            raise ValueError("position outside transcript")
        hit = int(ids[j+1]==candidate)
        if ((action and hit!=last_hit) or events[i+1][0] != pos+1+last_hit):
            raise ValueError("token, acceptance and position disagree")
        if j < n-1:
            full[j] = hit
            if action:
                hidden[j] = hit
        changed += int(choice[0]!=choice[1])
        declined += 1-action
        virtual += (1-action)*hit
        for k in (0,1):
            errors[k] += (prob[k]-1000000*hit)**2
            if not k or action:
                trials[k][b] += 1
                hits[k][b] += hit
    if (offers!=len(rounds) or offers!=row["server"].get("draft_n",0)
            or accepted!=row["server"].get("draft_n_accepted",0)):
        raise ValueError("wrong number of draft tokens")
    tail = terminal_tail(row,1+len(events)+accepted,last_hit)
    if n+1 < len(ids) and events[-1][-1] and int(ids[n+1]==events[-1][4])!=last_hit:
        raise ValueError("final candidate mismatch")
    lower, upper = interval(full)
    old = interval(hidden)
    if not accepted-last_hit <= old[0] <= lower <= upper <= old[1]:
        raise ValueError("impossible matching")
    return dict(steps=len(events)-1,positions=n,offered=offers-events[-1][-1],accepted=accepted-last_hit,
                declined=declined,virtual_hits=virtual,changed=changed,all_labels=[lower,upper],
                offered_only=old,brier=[e/(1e12*(len(events)-1)) for e in errors],tail=tail)


def consistency(rows):
    """First observation per action for a prefix and candidate, within one job."""
    observed = {}
    for r in rows:
        base = len(r["input_ids"])
        for e in r.get("decisions",[])[:-1]:
            j = e[0]-base+1
            key = (tuple(r["ids"][:j]),e[4])
            observed.setdefault(key,{}).setdefault(e[-1],r["ids"][j])
    paired = [(k[1],v[0],v[1]) for k,v in observed.items() if len(v)==2]
    return dict(overlap=len(paired),different_ids=sum(a!=b for _,a,b in paired),
                different_hits=sum((x==a)!=(x==b) for x,a,b in paired))
