"""Replay the CPU controller from scalar observations, independently of C++."""
import ast
from collections import Counter
import doctest
import re

from pagemoe.adapters import MODELS


def allowance(base,slope,probabilities):
    """Largest estimated replay price in microseconds that leaves a useful width.

    A tied pause ceiling is permitted. A tied throughput hurdle is rejected.
    Negative limits mean even free replay cannot make the width competitive.
    """
    cumulative = 0.
    limits = []
    for k,prefix_mass in enumerate(probabilities,1):
        cumulative += prefix_mass
        fixed = base+k*slope
        limits.append(min(2.8*base, .98*base*(1+cumulative))-fixed)
    return max(limits)


def last_affordable_percent(base,slope,mass,replay):
    """A frozen, one-decision intervention. Keep all other state unchanged."""
    def affordable(percent):
        gain = 1.
        for k,p in enumerate(mass,1):
            gain += p
            cost = base+k*slope+replay*percent/100
            if cost<=2.8*base and cost/gain<.98*base:
                return True
        return False
    lo,hi = -1,101
    while hi-lo>1:
        middle = (lo+hi)//2
        if affordable(middle):
            lo = middle
        else:
            hi = middle
    return lo


def decisions(events, rounds):
    """Reproduce decisions before observing the next prefix or acceptance."""
    base = slope = replay = 0.
    probes = idle = consecutive = 0
    hits = [0.]*4
    trials = [0.]*4
    j = 0
    states = []
    for i,(pos,debt,elapsed,depth) in enumerate(events):
        if i:
            prev,old_debt,_,k = events[i-1]
            accepted = pos-prev-1
            if not (0 <= accepted <= k) or elapsed <= 0:
                raise ValueError("invalid prefix advance or interval")
            if k:
                _,_,actual,_,draft_us,_ = rounds[j-1]
                if actual!=accepted:
                    raise ValueError("acceptance and committed IDs disagree")
                sample = draft_us/(k+old_debt)
                replay = .8*replay+.2*sample if replay else sample
                for b in range(min(k,accepted+1)):
                    trials[b] = .9*trials[b]+1
                    hits[b] = .9*hits[b]+int(b<accepted)
                step = min(2*base,max(0.,elapsed-base-replay*old_debt)/k)
                slope = .75*slope+.25*step if probes else step
                probes += 1
                consecutive += 1
                idle = 0
            else:
                base = .75*base+.25*elapsed if base else elapsed
                consecutive = 0
                idle += 1
        elif elapsed!=0 or debt!=0:
            raise ValueError("unexpected initial state")
        expected = 0
        reason = "calibrate" if i<3 else "refresh"
        limit = None
        if i>=3 and consecutive<16:
            if probes<2:
                expected = 2
                reason = "probe"
            else:
                mass = []
                best, survival, gain = base*.98, 1., 1.
                for k in range(1,5):
                    survival *= (hits[k-1]+2.1)/(trials[k-1]+3)
                    mass.append(survival)
                    gain += survival
                    cost = base+k*slope+debt*replay
                    if cost<=2.8*base and cost/gain<best:
                        best, expected = cost/gain, k
                limit = allowance(base,slope,mass)
                reason = "draft" if expected else "debt" if limit>0 else "price"
                if not expected and idle>=20 and debt*replay<.8*base and slope<base:
                    expected = 1
                    reason = "retry"
        state = dict(reason=reason,base_us=round(base),step_us=round(slope),
                           replay_us=round(replay*debt),allowance_us=None if limit is None else round(limit))
        if reason=="debt":
            state["affordable_pct"] = last_affordable_percent(base,slope,mass,debt*replay)
        states.append(state)
        if expected!=depth or debt<0:
            raise ValueError(f"depth mismatch on round {i}")
        if depth:
            if j>=len(rounds):
                raise ValueError("missing draft round")
            width,copied,actual,owed,draft_us,verify_us = rounds[j]
            j += 1
            if (width!=min(depth,511-(pos-events[0][0]+1)) or copied or debt!=owed or
                    not 0<=actual<=width or draft_us<0 or verify_us<=0):
                raise ValueError("inconsistent draft round")
        if i:
            # A nonempty draft caught up through the previous input, then was rewound.
            # A skipped call retained no new draft keys.
            if debt!=pos-prev+(0 if events[i-1][3] else old_debt):
                raise ValueError("draft replay mismatch")
    if j!=len(rounds):
        raise ValueError("unused draft round")
    return dict(states=states,widths=dict(sorted(Counter(str(e[3]) for e in events).items())),
                calls=len(events),plain_calls=len(events)-j,probes=probes,
                max_debt=max(e[1] for e in events))


def terminal_tail(row, verified, last_accepted):
    # b13171 counts the whole block in n_draft_accepted before process_token
    # stops at EOS. An accepted EOS can suppress the bonus (and later guesses).
    emitted = row["server"]["predicted_n"]
    tail = verified-emitted
    if tail==0:
        return 0
    if (0<tail<=last_accepted and row.get("stop")=="eos" and len(row["ids"])==emitted
            and row["ids"][-1] in MODELS["qwen3"].eos):
        return tail
    raise ValueError("final verification block and emitted IDs disagree")


def audit(row):
    events = row["pulse"]
    rounds = row["rounds"]
    if not events or events[0][0]!=len(row["input_ids"]):
        raise ValueError("missing start of trace")
    audit = decisions(events,rounds)
    last = events[-1]
    accepted = rounds[-1][2] if last[3] else 0
    predicted = last[0]-events[0][0]+2+accepted
    server = row["server"]
    audit["unemitted_tail"] = terminal_tail(row,predicted,accepted)
    if (sum(r[0] for r in rounds)!=server.get("draft_n",0)
            or sum(r[2] for r in rounds)!=server.get("draft_n_accepted",0)):
        raise ValueError("inconsistent final statistics")
    return audit


def intervals(node):
    if not isinstance(node,ast.List) or len(node.elts)>64:
        raise ValueError("need a list")
    values = []
    for pair in node.elts:
        if not isinstance(pair,ast.Tuple) or len(pair.elts)!=2:
            raise ValueError("need interval tuples")
        a,b = map(ast.literal_eval,pair.elts)
        if type(a)!=int or type(b)!=int or a>b:
            raise ValueError("invalid interval")
        values.append((a,b))
    return values


def oracle(pairs):
    # Sweep left endpoints before right endpoints at a tie.
    result = []
    live = 0
    for value,step in sorted((x,s) for a,b in pairs for x,s in ((a,-1),(b,1))):
        if not live:
            start = value
        live -= step
        if not live:
            result.append((start,value))
    return result


def code_check(text):
    """No generated code is imported, evaluated or executed."""
    result = dict(syntax=False,examples=0,correct=0,unsorted_overlap=False,touching=False,separate=False)
    match = re.fullmatch(r"```python\s*\n(.+?)\n```",text.strip(),re.S)
    if not match or len(text)>12000:
        return result
    try:
        tree = ast.parse(match[1])
        functions = [n for n in tree.body if isinstance(n,ast.FunctionDef)]
        if len(functions)!=1 or functions[0].name!="merge_ranges":
            return result
        result["syntax"] = True
        examples = doctest.DocTestParser().get_examples(ast.get_docstring(functions[0]) or "")
        result["examples"] = len(examples)
        overlaps,touches = set(),set()
        for index,example in enumerate(examples):
            call = ast.parse(example.source,mode="eval").body
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                    and call.func.id=="merge_ranges" and len(call.args)==1 and not call.keywords):
                continue
            pairs = intervals(call.args[0])
            answer = intervals(ast.parse(example.want,mode="eval").body)
            if oracle(pairs)!=answer:
                continue
            result["correct"] += 1
            for i,(a,b) in enumerate(pairs):
                for c,d in pairs[i+1:]:
                    if b==c or d==a:
                        touches.add(index)
                    if pairs!=sorted(pairs) and max(a,c)<min(b,d):
                        overlaps.add(index)
        result.update(touching=bool(touches),unsorted_overlap=bool(overlaps),
                      separate=any(x!=y for x in overlaps for y in touches))
    except (SyntaxError,ValueError,TypeError,RecursionError,OverflowError):
        pass
    return result


def screen_audit(row):
    """Check offer thresholds before consuming the current outcome."""
    events,rounds = row["screen"],row["rounds"]
    if not events or events[0][0]!=len(row["input_ids"]):
        raise ValueError("missing screen prefix")
    prices = [0.,0.]
    j = 0
    for i,(pos,debt,elapsed,confidence,threshold,offer) in enumerate(events):
        if i:
            prev=events[i-1]
            paid=prev[-1]
            if (elapsed<=0 or debt!=pos-prev[0] or not 1<=debt<=1+paid
                    or (paid and rounds[j-1][2]!=debt-1)):
                raise ValueError("invalid screen transition")
            prices[paid] = .875*prices[paid]+.125*elapsed if prices[paid] else elapsed
        elif debt or elapsed:
            raise ValueError("invalid initial screen state")
        price = prices[1]/prices[0]-1 if all(prices) else .65
        expected = int(1e6*min(.96,max(.55,price+.08)))
        if threshold!=expected or not 0<=confidence<=1000000 or offer!=int(confidence>=threshold):
            raise ValueError("invalid verification choice")
        if offer:
            if (j>=len(rounds) or rounds[j][:2]!=[1,0] or rounds[j][3]!=debt or rounds[j][2] not in (0,1)
                    or rounds[j][4]<0 or rounds[j][5]<=0):
                raise ValueError("invalid screen round")
            j += 1
    accepted = sum(r[2] for r in rounds)
    if (j!=len(rounds) or j!=row["server"].get("draft_n",0) or
            accepted!=row["server"].get("draft_n_accepted",0)):
        raise ValueError("invalid screen totals")
    tail = terminal_tail(row,1+len(events)+accepted,rounds[-1][2] if events[-1][-1] else 0)
    return dict(calls=len(events),plain_calls=len(events)-j,accepted=accepted,unemitted_tail=tail)
