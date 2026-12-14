import argparse
import copy
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from pagemoe.gguf_fit import estimate,threads
from pagemoe.gguf import MODELS_GGUF,gguf_base,gguf_name,flags,configure
from research.pulse_audit import decisions,code_check,oracle,screen_audit,allowance,terminal_tail,last_affordable_percent
from research.pulse_report import comparison


class Hardware(unittest.TestCase):
    def test_timing_intervention(self):
        with tempfile.TemporaryDirectory() as d:
            exe=Path(d)/"probe"
            subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror",
                            str(Path(__file__).with_name("pulse.cpp")),"-o",str(exe)],check=True)
            log=subprocess.run([str(exe),"0"],text=True,capture_output=True,check=True).stderr
            trace=[list(map(int,l.split()[1:])) for l in log.splitlines() if l.startswith("PMSCREEN")]
            row=dict(input_ids=[0]*22,screen=trace,rounds=[[1,0,1,1,50,100],[1,0,0,1,50,100]],
                     server=dict(draft_n=2,draft_n_accepted=1,predicted_n=6))
            self.assertEqual(screen_audit(row),dict(calls=4,plain_calls=2,accepted=1,unemitted_tail=0))
            for field in range(6):
                bad=copy.deepcopy(row)
                bad["screen"][1][field]=-1
                with self.assertRaises(ValueError):
                    screen_audit(bad)
            stats=[]
            for price in (80,1500):
                lines=subprocess.run([str(exe),str(price)],text=True,capture_output=True,check=True).stderr.splitlines()
                def rows(prefix):
                    return [list(map(int,l.split()[1:])) for l in lines if l.startswith(prefix)]
                events,rounds=rows("PMPULSE"),rows("PMROUND")
                stats.append(decisions(events,rounds))
                for field in range(4):
                    corrupt=copy.deepcopy(events)
                    corrupt[3][field]=-1
                    with self.assertRaises(ValueError):
                        decisions(corrupt,rounds)
                with self.assertRaises(ValueError):
                    decisions(events,rounds[:-1])
            self.assertGreater(stats[0]["widths"]["4"],30)
            self.assertEqual(stats[1]["plain_calls"],46)

    def test_default_uses_admission(self):
        parser=argparse.ArgumentParser()
        configure(parser)
        args=["--binary","backend/metered","--directory","models"]
        self.assertEqual(parser.parse_args(args).mode,"auto")
        self.assertEqual(parser.parse_args(args+["--mode","adaptive"]).mode,"adaptive")

    def test_budget_and_threads(self):
        with tempfile.TemporaryDirectory() as folder, patch("pagemoe.resources.volume",return_value=(1,24<<30)):
            root=Path(folder)
            self.assertIsNone(estimate(root,"32B",12<<30)["mode"])
            self.assertEqual(estimate(root,"14B",11<<30)["mode"],"plain")
            with patch("pathlib.Path.is_file",return_value=True):
                self.assertEqual(estimate(root,"14B",11<<30)["mode"],"pulse")
                self.assertEqual(estimate(root,"14B",11<<30,16)["mode"],"plain")
            with patch("pagemoe.resources.volume",return_value=(1,4<<30)):
                self.assertFalse(estimate(root,"14B",20<<30)["fits_target"])
        with patch("pagemoe.gguf_fit.cpu_limit",return_value=8),patch.object(Path,"read_text",return_value="190000 100000"):
            self.assertEqual(threads(),1)

    def test_quantization_identity(self):
        q2=MODELS_GGUF["32B-Q2"]
        self.assertIn("unsloth/",gguf_base(q2))
        self.assertEqual(gguf_name(q2),"Qwen3-32B-Q2_K.gguf")
        self.assertIn("Qwen/",gguf_base(MODELS_GGUF["14B"]))
        for size in ["14B","32B-Q2"]:
            for mode in ("plain","pulse","screen","stock1","stock2","stock5","adaptive"):
                cmd=flags(Path("."),size,mode,4)
                self.assertEqual(cmd[1],gguf_name(MODELS_GGUF[size]))
                self.assertEqual("-md" in cmd,mode!="plain")


class Checks(unittest.TestCase):
    def test_allowance(self):
        self.assertAlmostEqual(allowance(100,40,[.50]),7.)
        self.assertEqual(last_affordable_percent(100,40,[.50],10),69)
        self.assertEqual(last_affordable_percent(100,70,[.50,.25],10),-1)
        self.assertEqual(last_affordable_percent(100,5,[1.,1.,1.],200),85)
        self.assertLess(allowance(100,70,[.50,.25]),0.)
        self.assertAlmostEqual(allowance(100,5,[1.,1.,1.]),170.)

    def test_accepted_end_marker(self):
        row=dict(server=dict(predicted_n=3),ids=[1,2,151645],stop="eos")
        self.assertEqual(terminal_tail(row,4,1),1)
        for total,accepted in ((4,0),(5,1),(2,2)):
            with self.assertRaises(ValueError):
                terminal_tail(row,total,accepted)
        for bad in (dict(ids=[1,2,3]),dict(stop="limit"),dict(ids=[1,151645])):
            with self.assertRaises(ValueError):
                terminal_tail(dict(row,**bad),4,1)

    def test_oracle(self):
        self.assertEqual(oracle([(6,7),(2,4),(4,5),(1,3),(7,7)]),[(1,5),(6,7)])
        self.assertEqual(oracle([]),[])
        text='''```python
def merge_ranges(ranges):
    """
    >>> merge_ranges([(3,6),(1,4)])
    [(1,6)]
    >>> merge_ranges([(1,2),(2,4)])
    [(1,4)]
    """
    raise RuntimeError()
```'''
        self.assertEqual(code_check(text)["correct"],2)
        self.assertTrue(code_check(text)["separate"])
        shared = text.replace("(3,6),(1,4)","(1,4),(3,6)").replace("(1,2),(2,4)","(2,4),(1,2),(1,3)")
        self.assertTrue(code_check(shared)["unsorted_overlap"])
        self.assertTrue(code_check(shared)["touching"])
        self.assertFalse(code_check(shared)["separate"])
        self.assertEqual(code_check(text.replace("(1,6)","(1,8)"))["correct"],1)
        self.assertEqual(code_check(text.replace(">>> merge_ranges",">>> exit"))["correct"],0)

    def test_gate(self):
        rows=[dict(mode=m,repeat=i,digest="x",ids=[1],eligible=True,correct=True,total_ms=t)
              for i in range(2) for m,t in (("plain",12),("stock2",14),("stock5",16),("pulse",11))]
        self.assertTrue(comparison(rows)["win"])
        for index,change in ((0,dict(total_ms=10)),(1,dict(ids=[2])),(1,dict(correct=False)),
                             (7,dict(digest="y")),(6,dict(total_ms=10)),(7,dict(eligible=False))):
            modified=copy.deepcopy(rows)
            modified[index].update(change)
            self.assertFalse(comparison(modified)["win"])
