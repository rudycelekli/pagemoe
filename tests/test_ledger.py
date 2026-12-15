from copy import deepcopy
from itertools import product
from pathlib import Path
import subprocess
import tempfile
import unittest

from research.ledger_audit import audit, interval, regret
from research.ledger_trial import MODES, TASKS, RAM, order


class Ledger(unittest.TestCase):
    def test_order(self):
        for size in RAM:
            for task in TASKS:
                seq = order(size,task,0)
                self.assertCountEqual(seq,MODES)
                self.assertEqual(seq[::-1],order(size,task,1))

    def test_exact_bounds(self):
        # Enumerate every completion and every feasible placement independently.
        for n in range(7):
            feasible = [s for s in product((0,1),repeat=n) if not any(a*b for a,b in zip(s,s[1:]))]
            for edges in product((0,1,None),repeat=n):
                values = []
                for fill in product((0,1),repeat=edges.count(None)):
                    fill = iter(fill)
                    complete = [e if e is not None else next(fill) for e in edges]
                    values.append(max(sum(s) for s in feasible if all(a<=b for a,b in zip(s,complete))))
                self.assertEqual(interval(edges),[min(values),max(values)])
        self.assertEqual(regret([2,3],3,1,.5),[1.5,2])
        with self.assertRaises(ValueError):
            regret([2,3],3,3,.1)

    def test_cost_identity(self):
        # Exact boundary correction for static costs. First debt zero.
        for steps in product((0,1,2),repeat=6):  # skip / miss / hit
            d0,d1,d2,single,pair = 200,70,85,500,795
            debt = tokens = elapsed = 0
            for step in steps:
                elapsed += (d0,d1,d2)[debt] + (pair if step else single)
                debt = 1+int(step==2)
                tokens += debt
            corrected = elapsed-d0+d1+(d2-d1)*int(steps[-1]==2)
            expected = ((single+d1)*tokens + (pair-single)*sum(x>0 for x in steps)
                        - (single+2*d1-d2)*steps.count(2))
            self.assertEqual(corrected,expected)

    def test_cpp_replay(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d)/"test"
            subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror",
                            str(Path(__file__).with_name("ledger.cpp")),"-o",str(exe)],check=True)
            choices=[]
            for price in (250,880):
                for variant,mode in enumerate(("ledger","censored","always","ledger")):
                    proc = subprocess.run([str(exe),str(price),str(variant)],capture_output=True,text=True,check=True)
                    events = [list(map(int,l.split()[1:])) for l in proc.stderr.splitlines() if l]
                    rounds = [list(map(int,l.split())) for l in proc.stdout.splitlines()]
                    n = sum(r[2] for r in rounds)
                    count = 1+len(events)+n
                    row = dict(mode=mode,decisions=events,rounds=rounds,input_ids=[2]*6,
                               ids=list(range(100,100+count)),stop="eos",
                               server=dict(draft_n=len(rounds),draft_n_accepted=n,predicted_n=count))
                    stats = audit(row)
                    if variant==0:
                        choices.append(stats["offered"])
                    if variant==2:
                        self.assertEqual(stats["declined"],0)
                    if variant==0 and price==250:
                        self.assertGreater(stats["changed"],0)
                        self.assertGreater(stats["virtual_hits"],0)
                        for k in range(9):
                            bad = deepcopy(row)
                            bad["decisions"][5][k]=-1
                            with self.assertRaises(ValueError):
                                audit(bad)
                        for key in ("decisions","rounds"):
                            bad = deepcopy(row)
                            bad[key].pop()
                            with self.assertRaises(ValueError):
                                audit(bad)
            self.assertGreater(choices[0],choices[1])


class Laptop(unittest.TestCase):
    def test_hardware_check(self):
        from unittest.mock import patch
        from research.ledger_laptop import preflight
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("platform.machine",return_value="arm64"), \
                 patch("research.ledger_laptop.memory_available",return_value=1<<30), \
                 patch("pagemoe.resources.volume",return_value=(1,8<<30)):
                state = preflight(root,root,"14B")
                self.assertEqual(len(state["checks"]),5)
                self.assertEqual(list(root.iterdir()),[])

    def test_static_checks(self):
        from research.ledger_quality import inspect
        code = """```python
def balances(entries):
    "Doc."
    raise RuntimeError  # never executed
assert balances([]) == {}
assert balances([("X",1),("X",-1)]) == {"X":0}
assert balances([("Z",-2)]) == {"Z":-2}
```"""
        self.assertTrue(inspect("balances",code)["ok"])
        self.assertFalse(inspect("balances",code.replace("Z\":-2","Z\":2"))["ok"])
        self.assertFalse(inspect("balances",code.replace("[]","eval('1')"))["ok"])
        self.assertFalse(inspect("move","clay@example.org "*129)["ok"])
        self.assertTrue(inspect("move","clay@example.org "*130)["ok"])
        self.assertFalse(inspect("backup","clay@example.org "*150)["ok"])
        self.assertFalse(inspect("backup","notes@example.org "*161)["ok"])
        code = """```python
def batches(items,size):
    "Doc."
    pass  # excluded from testing, logic requires review
assert batches([],1) == []
assert batches([1,2],2) == [[1,2]]
assert batches([1,2,3],2) == [[1,2],[3]]
```"""
        self.assertTrue(inspect("batches",code)["ok"])
        self.assertEqual(inspect("batches",code.replace("[1,2,3]","[1,2]"))["missing"],["short"])

    def test_same_binary(self):
        from research.ledger_trial import measure
        from unittest.mock import patch
        def run(mode, observed):
            def backend(command,policy,prompt,limit,emit,*,capture,public_trial):
                observed.append((command,policy))
                capture["token_ms"]=[100,120]
                return dict(stop="eos",setup_s=1.,first_text_s=.1,request_s=.2)
            with patch("research.ledger_trial.serve",side_effect=backend), \
                 patch("research.ledger_trial.Tokenizer"),patch("research.ledger_trial.checkpoint"):
                measure({"metered":"build","upstream":"clean"},Path("."),"14B","batches",2,mode,0)
        observed=[]
        for mode in ("off","pair","stock1","ledger","always","censored"):
            run(mode,observed)
        self.assertEqual(len({tuple(cmd[1:]) for cmd,_ in observed}),1)
        self.assertEqual([cmd[0] for cmd,_ in observed],["build","build","clean","build","build","build"])
        self.assertEqual([policy for _,policy in observed],["stock","pair","stock","ledger","always","censored"])
