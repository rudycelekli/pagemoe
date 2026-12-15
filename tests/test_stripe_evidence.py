"""Offline cross-checks of public records. Full text verification uses the pinned tokenizer."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from pagemoe.adapters import MODELS
from research.cpu_dashboard import DOCS, standalone
from research.stripe_report import MODES, process, read_local, summary, repeat_check


class StripeEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DOCS/"stripe.json").read_text())
        cls.panel = json.loads((DOCS/"panel.json").read_text())
        prompts, outputs = {}, {}
        for group in cls.data["studies"]+cls.panel["studies"]:
            for r in group["rows"]:
                text = MODELS["qwen3"].chat(cls.data["prompts"][r["task"]])
                if (prompts.setdefault(text,r["input_ids"]) != r["input_ids"]
                        or outputs.setdefault(tuple(r["ids"]),r["output"]) != r["output"]):
                    raise ValueError("inconsistent token record")
        cls.tok = SimpleNamespace(encode=lambda text,**kw:SimpleNamespace(ids=prompts[text]),
                                  decode=lambda ids:outputs[tuple(ids)])

    def test_replay(self):
        groups = self.data["studies"]
        self.assertEqual(self.data,process(groups,self.tok,self.data["reviews"]))
        totals = summary(groups)["overall"]
        for score in totals.values():
            self.assertEqual((score["tasks"],score["trials"]),(8,16))
            self.assertLessEqual(score["robust"],score["practical"])
            self.assertLessEqual(score["practical"],score["wins"])
        self.assertEqual(len(repeat_check(groups)["draft"]),4)
        with self.assertRaises(ValueError):
            process(groups[:-1],self.tok,self.data["reviews"])
        with self.assertRaises(ValueError):
            process(groups,self.tok,{})

    def test_reject_edits(self):
        groups = self.data["studies"]
        for failure in ("wall","text","ids","cpu","order","kernel","files","job","pair","trace",
                        "round","count","tiles","reference","path","binary","time"):
            g = deepcopy(groups[0])
            h = g["host"]
            r = next(r for r in g["rows"] if r["mode"]=="stripe")
            if failure=="wall":
                r["wall_ms"]=r["total_ms"]
            elif failure=="text":
                r["first_text_s"]=r["total_ms"]
            elif failure=="ids":
                r["ids"][0]=-1
            elif failure=="cpu":
                h["cpu"]=[400000,100000]
            elif failure=="order":
                g["rows"].reverse()
            elif failure=="kernel":
                r["stripe_bits"]=[]
            elif failure=="files":
                r["files_ms"]=float("nan")
            elif failure=="job":
                h["job"]=groups[1]["host"]["job"]
            elif failure=="pair":
                r["pair_bits"]=[]
            elif failure=="trace":
                r["decisions"][10][6]+=1
            elif failure=="round":
                r["rounds"].pop(0)
            elif failure=="count":
                r["server"]["draft_n"]+=1
            elif failure=="tiles":
                r["tiles"]=[]
            elif failure=="reference":
                h["tile_parity"].pop()
            elif failure=="path":
                r["tiles"][0][1]^=1
            elif failure=="binary":
                r["binary"]="upstream"
            else:
                r["token_ms"][0]+=100
            with self.subTest(failure=failure),self.assertRaises(ValueError):
                process([g,*groups[1:]],self.tok,self.data["reviews"])

    def test_local(self):
        g = deepcopy(self.data["studies"][0])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"local.jsonl"
            entries = [["HOST",g["host"]]]+[["REPLY",r] for r in g["rows"]]
            path.write_text("".join(json.dumps(e)+"\n" for e in entries))
            with self.assertRaises(ValueError):
                read_local(path,modes=MODES)
            with path.open("a") as f:
                f.write('["COMPLETE",10]\n')
            checked=process([read_local(path,modes=MODES)],self.tok,{},local=True)
            self.assertFalse(checked["studies"][0]["results"]["draft"]["win"])
            checked["studies"][0]["rows"][0]["output"]="</script><script>alert(1)</script>"
            html = standalone(checked,name="stripe")
            self.assertNotIn("fetch(",html)
            self.assertNotIn("</script><script>",html)

    def test_panel(self):
        groups = self.panel["studies"]
        self.assertEqual(self.panel,process(groups,self.tok,self.panel["reviews"],panel=True))
        totals = summary(groups)["overall"]
        self.assertEqual(set(totals),{"draft"})
        self.assertEqual(totals["draft"]["trials"],8)
        for failure in ("build","time","kernel","mix"):
            g=deepcopy(groups[0])
            if failure=="time":
                g["host"]["precondition_s"]=0
            elif failure=="kernel":
                r=next(r for r in g["rows"] if r["mode"]=="stripe")
                r["tiles"]=[[b,0] for b,_ in r["tiles"]]
            elif failure=="mix":
                g=self.data["studies"][0]
            else:
                g["host"]["isa"]="native"
            with self.subTest(failure=failure),self.assertRaises(ValueError):
                process([g,*groups[1:]],self.tok,self.panel["reviews"],panel=True)

    def test_published_counts(self):
        def score(data,arm):
            a=summary(data["studies"])["overall"][arm]
            return (a["matched"],a["clocks"]["first_id_ms"]["faster"],
                    a["clocks"]["first_visible_ms"]["faster"],a["clocks"]["wall_ms"]["faster"],
                    a["wins"],a["practical"])
        self.assertEqual(score(self.panel,"draft"),(8,8,8,8,2,2))
        self.assertEqual(score(self.data,"draft"),(16,14,14,16,4,3))
        self.assertEqual(score(self.data,"plain"),(16,16,16,16,4,0))
        self.assertEqual(score(self.data,"best"),(12,8,8,13,2,2))
        leads=[o["lead"] for g in self.panel["studies"] for o in g["results"]["draft"]["orders"]]
        self.assertTrue(all(v["from_id"]==1 and v["min_lead_ms"]>0 for v in leads))
        self.assertEqual(sum(v["ahead"] for v in leads),1376)
        matches=[(s["size"],s["task"]) for s in repeat_check(self.data["studies"])["best"]
                 if s["repeat_win"] and s["identical_across_hosts"]]
        self.assertEqual(matches,[("32B-Q2","inventory")])
