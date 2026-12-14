"""Native target-only controller and executable specification for the C++ policy."""
from collections import Counter
import statistics
import time

from .device import WIDTHS, WIDE

PRIORS = (
    (6200,4900,4000,3200,2600,2100,1700,1400),
    (9700,9500,9300,9100,8900,8700,8500,8300),
    (5500,4200,3200,2400,1800,1400,1100,900),
    (8800,8000,7300,6600,6000,5400,4900,4400),
)


def prior(group,j):
    return PRIORS[group][j-1] if j<=8 else max(0,PRIORS[group][-1]-200*(j-8))


def proposal(history,source,eos,maximum=8):
    """Use the strongest suffix, breaking ties toward the earliest support."""
    best,cursor = 2,None
    n = len(history)
    for end in range(3,n):
        if source<=end<source+3:
            continue
        errors = score = 0
        for j in range(1,min(end,n-source,24)+1):
            if history[-j]==history[end-j]:
                score += 1
            elif errors or end>=source:
                break
            else:
                errors = 1
                score -= 2
        if score>best:
            best,cursor = score,end
    if cursor is None:
        return 0,[]
    group = 2*int(cursor>=source)+int(best>=8)
    rules = {}
    if group==1:
        for j in range(3,min(cursor-2,n-source-2)+1):
            if all(history[cursor-j+k]==history[-j+k] for k in (-2,-1,1,2)):
                key = history[cursor-j]
                if rules.setdefault(key,history[-j])!=history[-j]:
                    rules[key] = key
    guesses = []
    for token in history[cursor:min(cursor+maximum,source if cursor<source else n)]:
        token = rules.get(token,token)
        if token in eos:
            break
        guesses.append(token)
    return group,guesses


def restart_credit(prices):
    """Premium of the cheapest width worth using on a perfect match."""
    return min((max(0,p-prices[0]) for w,p in zip(WIDE,prices)
                if w and p*100<98*(1+w)*prices[0]),default=0)


class Horizon:
    def __init__(self,prices,source,eos=(151643,151645),*,shadow=True,reserve=False):
        if len(prices) not in (5,7) or any(type(p) is not int or p<=0 for p in prices):
            raise ValueError("five or seven positive microsecond prices required")
        self.widths = WIDE if len(prices)==7 else WIDTHS
        self.price = list(prices)
        self.live = list(prices)
        self.reserve = restart_credit(prices) if reserve else 0
        self.source,self.eos,self.shadow = source,eos,shadow
        self.hits,self.trials = Counter(),Counter()
        self.pending = []
        self.spent = self.previous = self.last = self.hidden = 0
        self.trace = []

    def advance(self,history,cap,elapsed):
        n = len(history)-self.source
        if not (1<=n-self.previous<=1+self.widths[self.last] and
                (elapsed>0 if self.previous else elapsed==0)):
            raise ValueError("invalid prefix transition")
        if self.previous:
            i = self.last
            observed = min(2*self.price[i],max(self.price[i]//2,elapsed))
            self.live[i] = (7*self.live[i]+observed)//8
        # A label at horizon j matures only after j more IDs are known.
        # Index each pending origin by its offset into the committed output.
        for origin in range(self.previous+1,n+1):
            mature = []
            for start,g,draft in self.pending:
                depth = origin-start
                observed = history[self.source+start:self.source+origin]
                self.trials[g,depth] += 1
                self.hits[g,depth] += int(observed==draft[:depth])
                if depth<len(draft):
                    mature.append((start,g,draft))
            self.pending = mature
            if self.shadow or origin==n:
                group,guess = proposal(history[:self.source+origin],self.source,self.eos,self.widths[-1])
                if guess and self.shadow:
                    self.pending.append((origin,group,guess))
                    self.hidden += int(origin!=n)
        credit = (n+3)*self.price[0]-self.spent
        if credit<0:
            raise ValueError("negative time budget")
        best,gain = 0,10000
        for a,w in enumerate(self.widths[1:],1):
            if w>min(cap,len(guess)):
                break
            floor = 0 if group==1 else self.reserve
            if self.price[a]+floor>credit+self.price[0]:
                continue
            progress = 10000+sum((8*prior(group,j)+10000*self.hits[group,j])
                                  //(8+self.trials[group,j]) for j in range(1,w+1))
            if (self.live[a]*1000000<98*self.live[0]*progress and
                    self.live[a]*gain<self.live[best]*progress):
                best,gain = a,progress
        if guess and not self.shadow:
            # Only the chosen prefix receives labels in this ablation.
            if best:
                self.pending.append((n,group,guess[:self.widths[best]]))
        self.previous,self.last = n,best
        self.spent += self.price[best]
        self.trace.append([n,elapsed,group,len(guess),credit,self.widths[best]])
        return guess[:self.widths[best]]


def native_prices(model):
    """Separate synthetic KV. CPU compute only. Retain no calibration text."""
    samples = [[] for _ in WIDTHS]
    kv = model.allocate(112)
    offset = 0
    for cycle in range(5):
        for j in range(5):
            a = (j+2*cycle)%5
            w = WIDTHS[a]
            if w>=model.tile:
                continue
            begin = time.perf_counter_ns()
            if w:
                model._chunk([0]*(w+1),offset,kv,True,greedy_rows=True)
            else:
                model.step(0,offset,kv,True).argmax()
            samples[a].append(max(1,(time.perf_counter_ns()-begin)//1000))
            offset += w+1
    return [statistics.median(s) if s else 600000000 for s in samples],samples
