from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from research.relay_audit import replay
from research.relay_trial import order,MODES,TASKS
from research.relay_components import order as components,MODES as variants


class RelayReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.exe=Path(folder.name)/"relay"
        subprocess.run(["c++","-std=c++17","tests/relay.cpp","-o",str(cls.exe)],check=True)

    def run_controller(self,price,paired,mode="relay",length=191):
        variant=["relay","bulk","fixed","persist"].index(mode)
        data=subprocess.check_output([self.exe,str(price),str(paired),str(variant),str(length)],text=True)
        events=[list(map(int,line.split())) for line in data.splitlines()]
        return replay(events,length,mode),events

    def test_alignment(self):
        rows=[[191,0,0,0,191,302,1],[192,191,521,0,0,0,1],[194,192,319,0,0,0,1]]
        r=replay(rows,191,"relay-aligned")
        self.assertEqual(r["first_offset"],0)
        self.assertEqual(r["widths"],[191])
        with self.assertRaises(ValueError):
            replay(rows,191)
        rows[0][4]=190
        with self.assertRaises(ValueError):
            replay(rows,191,"relay-aligned")

    def test_device_intervention(self):
        fast,_=self.run_controller(1,800)
        slow,_=self.run_controller(100,800)
        self.assertEqual(fast["widths"][1],128)
        self.assertEqual(slow["widths"][1],16)
        self.assertLess(fast["first_offset"],slow["first_offset"])
        for mode in ("relay","fixed","bulk","persist"):
            r,_=self.run_controller(12,1300,mode)
            self.assertEqual(sum(r["widths"]),191+r["first_offset"])
            self.assertEqual(r["retired_offset"] is None,mode=="persist")
            if mode=="fixed":
                self.assertEqual(set(r["widths"][:-1]),{32})
            if mode=="bulk":
                self.assertEqual(r["widths"],[194])

    def test_strict_thresholds(self):
        for cost,n in [(1050,None),(1051,24),(1200,24),(1201,12)]:
            r,_=self.run_controller(9,cost)
            self.assertEqual(r["retired_offset"],None if n is None else n+r["first_offset"])

    def test_reject_impossible_decisions(self):
        _,events=self.run_controller(12,1300)
        for i,k in [(0,0),(0,1),(0,2),(2,6),(3,3),(3,4),(10,0),(10,1),(10,6),(-1,6)]:
            copy=deepcopy(events)
            copy[i][k]+=1
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                replay(copy,191)
        events[3][5]=0
        with self.assertRaises(ValueError):
            replay(events,191)

    def test_orders(self):
        for f,arms,tasks in ((components,variants,["trail"]),(order,MODES,TASKS)):
            for size in ("14B","32B-Q2"):
                for t in tasks:
                    seq=f(size,t,0)
                    self.assertEqual(set(seq),set(arms))
                    self.assertEqual(seq,f(size,t,1)[::-1])

    def test_nonexecuting_examples(self):
        from research.relay_report import quality
        src='''```python
def missing_pages(pages, last):
    """Test case."""
    raise RuntimeError # review must still catch bad bodies
assert missing_pages([],0)==[]
assert [1,3,5]==missing_pages([4,2,2,-1,8],last=5)
assert missing_pages(last=3,pages=[3,1,2])==[]
```'''
        self.assertTrue(quality("gaps",src)["ok"])
        for bad in ("[True,3,5]","[1,3]","[1,3,5.0]","[int(1),3,5]"):
            self.assertFalse(quality("gaps",src.replace("[1,3,5]",bad))["ok"])
        for task,email,low,high in (("museum","visit",120,220),("trail","paths",125,205)):
            for n in (low-1,low,high,high+1):
                r=quality(task,email+"@example.org "+"word "*(n-1))
                self.assertEqual(r["ok"],low<=n<=high)

    def test_strongest_each_clock(self):
        from research.relay_report import score,CLOCKS,EXTRA
        rows=[]
        for i in (0,1):
            for mode in ("relay","plain","stock1"):
                rows.append(dict(repeat=i,mode=mode,ids=[3,5],stop="eos",eligible=True,correct=True,
                                 **{k:(50 if mode=="relay" else 100) for k in (*CLOCKS,*EXTRA)}))
        refs=["plain","stock1"]
        self.assertTrue(score(rows,refs)["practical"])
        for key,val in [("ids",[3,6]),("eligible",False),("stop","limit"),("correct",False),
                        *[(k,50) for k in CLOCKS]]:
            for j in [0,2,4]:
                trial=deepcopy(rows)
                trial[j][key]=val if j else (100 if key in CLOCKS else val)
                self.assertFalse(score(trial,refs)["win"])
        rows[1]["early_ms"]=40
        self.assertFalse(score(rows,refs,"early_ms")["win"])
        self.assertTrue(score(rows,refs)["win"])

    def test_bound_against_exhaustive_schedules(self):
        from research.relay_bound import optimal
        def paths(d):
            if d<=128:
                yield (d,)
            for w in range(16,min(d,129),16):
                for rest in paths(d-w+1):
                    yield (w,*rest)
        for scale in (0,1):
            prices={w:17+w*3+scale*((w*17)%23) for w in range(1,129)}
            for d in (*range(1,96),129,144):
                schedules=list(paths(d))
                for gap in (95,159,237,700):
                    options=[]
                    for path in schedules:
                        times=[prices[w]+(30 if i<len(path)-1 else 53) for i,w in enumerate(path)]
                        if max(times)<=gap:
                            options.append((sum(times),len(path),path))
                    expected=min(options,default=None)
                    best=optimal(d,prices,30,53,gap)
                    self.assertEqual(expected,None if best is None else (best.cost,len(best.widths),best.widths))
        self.assertIsNone(optimal(140,{32:30},10,12,100))
        with self.assertRaises(ValueError):
            optimal(5,{1:0},10,11,100)

    def test_control_identity_bound(self):
        from research.relay_report import identity
        rows=[dict(mode=m,repeat=i,ids=[3,5],stop="eos") for m in ("plain","stock1") for i in range(2)]
        refs=["plain","stock1"]
        self.assertTrue(identity(rows,refs)["possible"])
        rows[0]["stop"]="limit"
        r=identity(rows,refs)
        self.assertFalse(r["possible"])
        self.assertEqual(r["largest"],3)
        self.assertEqual(r["common_ids"],2)
        rows[1]["ids"]=[3,7]
        r=identity(rows,refs)
        self.assertEqual(r["largest"],2)
        self.assertEqual(r["common_ids"],1)
