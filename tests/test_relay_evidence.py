from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from pagemoe.adapters import MODELS
from research import readiness,relay_diagnostic
from research.cpu_dashboard import DOCS,standalone
from research.relay_report import TASKS,process,summary


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=json.loads((DOCS/"relay.json").read_text())
        cls.diagnostic=json.loads((DOCS/"relay-alignment.json").read_text())
        prompts,outputs={},{}
        for g in [*cls.db["studies"],cls.diagnostic["study"]]:
            for r in g["rows"]:
                text=MODELS["qwen3"].chat(TASKS[r["task"]])
                if (prompts.setdefault(text,r["input_ids"])!=r["input_ids"] or
                        outputs.setdefault(tuple(r["ids"]),r["output"])!=r["output"]):
                    raise ValueError("inconsistent encoding")
        # CI is offline. The full command checks the real tokenizer digest and source logs.
        cls.tok=SimpleNamespace(encode=lambda text,**kw:SimpleNamespace(ids=prompts[text]),
                                decode=lambda ids:outputs[tuple(ids)])

    def test_replay(self):
        db=process(self.db["studies"],self.tok,self.db["reviews"])
        self.assertEqual(db,self.db)
        stats=summary(db)
        self.assertEqual(stats["panel"]["best"]["n"],8)
        self.assertEqual(stats["components"]["bulk"]["n"],4)
        best=stats["panel"]["best"]
        self.assertEqual((best["strict"],best["matched"],best["quality"]),(0,0,0))
        self.assertEqual(stats["panel"]["stock1"]["matched"],6)
        self.assertEqual(stats["components"]["bulk"]["matched"],0)
        for key,count,percent in [("first_id_ms",6,3.0),("first_text_ms",6,3.0),
                                  ("wall_ms",6,15.9),("early_ms",0,-66.1)]:
            self.assertEqual(best[key]["faster"],count)
            self.assertEqual(round(100*best[key]["median"],1),percent)
        self.assertEqual([g["control_identity"]["largest"] for g in db["studies"][:4]],[4]*4)
        self.assertEqual(sum(len(g["rows"]) for g in db["studies"]),68)
        self.assertEqual(readiness.snapshot(db),json.loads(readiness.CHECKPOINT.read_text()))
        d=self.diagnostic
        self.assertEqual(relay_diagnostic.process(d["study"],self.tok,d["reviews"]),d)

    def test_reject_tampering(self):
        for case in ("cursor","duration","shift","offer","timing","host","order","cache","count",
                     "clock","mode","review","panel","candidate","post","tail","kernel","log","build"):
            db=deepcopy(self.db)
            g=db["studies"][0]
            r=next(x for x in g["rows"] if x["mode"]=="relay")
            if case=="cursor":r["relay"][4][1]+=1
            if case=="duration":r["relay"][3][5]=0
            if case=="shift":r["relay"][3][4]+=1
            if case=="offer":r["relay"][0][-1]=1
            if case=="timing":r["first_text_s"]=0
            if case=="host":g["host"]["threads"]=4
            if case=="order":g["rows"].reverse()
            if case=="cache":r["server"]["cache_n"]=1
            if case=="count":r["server"]["draft_n"]+=1
            if case=="clock":r["wall_ms"]=r["total_ms"]
            if case=="mode":r["mode"]="stripe"
            if case=="review":db["reviews"].pop(r["digest"])
            if case=="panel":db["studies"].pop()
            if case=="candidate":r["decisions"][0][4]=-1
            if case=="post":r["decisions"][0][6]+=1
            if case=="tail":r["rounds"].pop()
            if case=="kernel":r["tiles"]=[]
            if case=="log":r["relay"].pop()
            if case=="build":g["host"]["upstream"]="0"*64
            with self.subTest(case=case),self.assertRaises(ValueError):
                process(db["studies"],self.tok,db["reviews"])

    def test_gates(self):
        report=readiness.snapshot(self.db)
        evidence=deepcopy(report["evidence"])
        evidence["prospective"]=None
        withheld=readiness.decision(self.db,evidence)
        self.assertEqual(withheld["tracks"]["NeurIPS readiness"]["score"],6)
        self.assertEqual(report["tracks"]["Weak-laptop validation"]["score"],4)
        with self.assertRaises(ValueError):
            readiness.gates(dict(self.db,local=True))
        with self.assertRaises(ValueError):
            readiness.gates(dict(self.db,studies=self.db["studies"][:-1]))
        with self.assertRaises(ValueError):
            readiness.decision(self.db,dict(evidence,bonus=True))

    def test_private_report(self):
        db=process(self.db["studies"][:1],self.tok,{},local=True)
        self.assertFalse(db["studies"][0]["results"]["best"]["win"])
        db["studies"][0]["rows"][0]["output"]="</script><script>unsafe()</script>"
        html=standalone(db,name="relay")
        self.assertNotIn("fetch(",html)
        self.assertNotIn("</script><script>",html)

    def test_sensitivity(self):
        from research.relay_sensitivity import sensitivity,render,TABLE
        cells={("14B","gaps"):[1,9],("14B","museum"):[2,3],
               ("32B-Q2","gaps"):[4,5],("32B-Q2","museum"):[-1,0]}
        s=sensitivity(cells)
        self.assertEqual(s["median"],2.5)
        self.assertEqual(s["faster"],3)
        self.assertEqual(s["job"],(1.5,3.5))
        self.assertEqual(s["task"],(1,4.5))
        self.assertEqual(s["model"],(2,2.5))
        cells.pop(("14B","gaps"))
        with self.assertRaises(ValueError):
            sensitivity(cells)
        self.assertEqual(render(self.db),TABLE.read_text())

    def test_second_reading(self):
        from research.relay_review import packet,compare
        items=packet(self.db)
        self.assertEqual(len(items),len(self.db["reviews"]))
        for item in items:
            self.assertEqual(set(item),{"answer","prompt","requirements","verdict","reason"})
        with self.assertRaises(ValueError):
            compare(self.db,items)
        for item in items:
            item.update(verdict=False,reason="synthetic test")
        report=compare(self.db,items)
        self.assertEqual(report["disagreements"],sorted(
            k for k,v in self.db["reviews"].items() if v["pass"]))
        for invalid in [items[1:],items[1:]+[items[1]],*[items[1:]+[dict(items[0],**change)]
                        for change in [dict(prompt="changed"),dict(answer="changed"),dict(verdict=1),
                                       dict(requirements="changed"),dict(reason=" ")]]]:
            with self.assertRaises(ValueError):
                compare(self.db,invalid)
        with self.assertRaises(ValueError):
            packet(dict(self.db,local=True))
