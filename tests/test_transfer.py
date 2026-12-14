from itertools import product
import unittest

from pagemoe.device import WIDTHS
from pagemoe.horizon import Horizon, proposal
from research.device_replay import audit, match, frontier, simulate
from research.device_report import code_examples, outcome

COST=[100,115,120,155,182]


class TransferTests(unittest.TestCase):
    def test_independence_of_call_boundaries(self):
        # The same prefix is reached by two different partitions into verifier calls.
        source=[1,2,3,4,5,6]*9
        output=source[:24]+[3,3,2,1]+source[28:]
        def track(cost):
            c=Horizon(cost,len(source))
            n=1
            while True:
                guesses=c.advance(source+output[:n],len(output)-n-1,0 if n==1 else cost[c.last])
                if n==len(output):
                    return c
                n+=1+match(guesses,output,n)
        a,b=track(COST),track([100,300,500,900,1800])
        self.assertNotEqual(a.trace,b.trace)
        self.assertEqual(a.hits,b.hits)
        self.assertEqual(a.trials,b.trials)
        self.assertEqual(a.pending,b.pending)

    def test_restart_after_weak_miss(self):
        from pagemoe.horizon import restart_credit
        self.assertEqual(restart_credit([100,250,330,520,950]),0)
        price=[228805,521746,643326,887849,944328,1369345,1771607]
        self.assertEqual(restart_credit(price),414521)
        source=list(range(80))
        clock=Horizon(price,len(source),reserve=True)
        n=1
        answer=source[:20]+[88]+source[21:]+[151645]
        while n<len(answer):
            g=clock.advance(source+answer[:n],32,0 if n==1 else price[clock.last])
            _,_,group,_,credit,w=clock.trace[-1]
            if group!=1 and w:
                self.assertGreaterEqual(credit+price[0]-price[clock.last],clock.reserve)
            n+=1+match(g,answer,n)
        self.assertTrue(any(e[-1] for e in clock.trace))

    def test_oracle_by_enumeration(self):
        source=[1,1,1,1,1,2,1,1,1,2]
        for prefix in product((1,2),repeat=6):
            answer=[1,1,1,*prefix,151645]
            def paths(n,paid=0,reserve=0):
                if n==len(answer):
                    yield paid,reserve
                    return
                _,guess=proposal(source+answer[:n],len(source),(151645,))
                for w,t in zip(WIDTHS,COST):
                    if w>len(guess):
                        break
                    yield from paths(n+1+match(guess[:w],answer,n),paid+t,max(reserve,paid+t-n*COST[0]))
            choices=list(paths(1))
            expected,reserve=min(choices)
            safe=min(t for t,b in choices if b<=4*COST[0])
            self.assertEqual(frontier(source,answer,COST),(expected,safe,reserve))
            for shadow in [True,False]:
                value=simulate(source,answer,COST,shadow=shadow)
                self.assertGreaterEqual(value,expected)
                self.assertLessEqual(value,(len(answer)+3)*COST[0])

    def test_reserve_can_cost_progress(self):
        source=list(range(15))
        answer=source+[151645]
        # An eight-token block is profitable but its worst-case cost exceeds the reserve.
        best,safe,reserve=frontier(source,answer,[100,300,500,700,650])
        self.assertLess(best,safe)
        self.assertEqual(reserve,550)
        self.assertEqual(safe,1500)

    def test_corrupt_trace(self):
        source=[1,2,3,4,5,6,7,8,9]*4
        answer=source+[151645]
        c=Horizon(COST,len(source))
        n=1
        while n<len(answer):
            g=c.advance(source+answer[:n],8,0 if n==1 else COST[c.last])
            n+=1+match(g,answer,n)
        self.assertGreater(audit(source,answer,c.trace,COST)["accepted"],0)
        for field in range(6):
            trace=[r[:] for r in c.trace]
            trace[1][field]=-1
            with self.assertRaises(ValueError):
                audit(source,answer,trace,COST)
        with self.assertRaises(ValueError):
            audit(source,answer,c.trace[:-1],COST)

    def test_doctest_display(self):
        text='''```python
def first_unique(items):
    """
    >>> first_unique(['z', '', 'z'])
    ''
    >>> first_unique(['a','a']) is None
    True
    >>> first_unique([])
    """
    raise RuntimeError()
```'''
        self.assertEqual(code_examples(text),["unique","duplicates","empty"])
        self.assertEqual(code_examples(text.replace("([])","([])\n    None"))[-1],"wrong")
        self.assertEqual(code_examples(text.replace("([])","(danger())")),[])
        shown=text.replace("first_unique([])", "print(first_unique([]))\n    None")
        self.assertEqual(code_examples(shown)[-1],"empty")
        self.assertEqual(code_examples(text.replace("True","1"))[1],"wrong")

    def test_no_win_without_equal_tokens_and_quality(self):
        rows=[dict(mode=m,repeat=i,correct=True,eligible=True,ids=[2],total_ms=t,load_s=1)
              for i in (0,1) for m,t in dict(plain=11,device=9,stock1=12,stock2=14,lookup8=13,lookup24=16).items()]
        self.assertEqual(outcome(rows,{"total_s":1},False)["amortize"],500)
        for i,change in ((0,dict(ids=[5])),(2,dict(eligible=False)),(7,dict(correct=False)),(11,dict(total_ms=8))):
            trial=rows[:]
            trial[i]=dict(trial[i],**change)
            self.assertIsNone(outcome(trial,{"total_s":1},False)["amortize"])
