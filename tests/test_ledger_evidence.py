"""Offline cross-checks of public records. Full text verification uses the pinned tokenizer."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from pagemoe.adapters import MODELS
from research.cpu_dashboard import DOCS, standalone
from research.ledger_report import process, read_local


class LedgerEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DOCS/"ledger.json").read_text())
        prompts, outputs = {}, {}
        for group in cls.data["studies"]+[cls.data["replica"]]:
            for r in group["rows"]:
                text = MODELS["qwen3"].chat(cls.data["prompts"][r["task"]])
                if (prompts.setdefault(text,r["input_ids"]) != r["input_ids"]
                        or outputs.setdefault(tuple(r["ids"]),r["output"]) != r["output"]):
                    raise ValueError("inconsistent token record")
        cls.tok = SimpleNamespace(encode=lambda text,**kw:SimpleNamespace(ids=prompts[text]),
                                  decode=lambda ids:outputs[tuple(ids)])

    def test_replay(self):
        rows = [r for g in self.data["studies"] for r in g["rows"]]
        self.assertEqual(len(rows),160)
        self.assertEqual(sum("audit" in r for r in rows),48)
        self.assertEqual(self.data,process(self.data["studies"],self.tok,self.data["reviews"],replica=self.data["replica"]))

    def test_aggregate_and_route(self):
        from research.ledger_summary import summary
        from research.ledger_report import compare, local_route
        from pagemoe.routes import LEDGER_TASKS
        self.assertEqual(set(LEDGER_TASKS),set(self.data["prompts"]))
        totals = summary(self.data)["overall"]
        self.assertEqual(totals["always"]["comparisons"]["stock1"]["matched_work"],16)
        self.assertEqual(totals["arrival"]["qualified_repeats"],4)
        self.assertEqual(totals["diagnostics"]["all_labels"]["width"],60)
        self.assertEqual(totals["diagnostics"]["offered_only"]["width"],123)
        self.assertTrue(all(g["route"]["mode"]=="plain" for g in self.data["studies"]))
        # Synthetic intervention on the clock only, then invalidate a prefix.
        rows = deepcopy(self.data["studies"][0]["rows"])
        def choose():
            return local_route(rows,{m:compare(rows,m) for m in ("ledger","always")})["mode"]
        for r in rows:
            if r["mode"]=="always":
                for key in ("files_ms","load_s","wall_ms","total_ms"):
                    r[key] *= .5
                r["token_ms"]=[x*.5 for x in r["token_ms"]]
        self.assertEqual(choose(),"always")
        target = next(r for r in rows if r["mode"]=="always")
        target["wall_ms"] *= 1.8
        self.assertEqual(choose(),"plain")
        target["wall_ms"] /= 1.8
        target["correct"]=False
        self.assertEqual(choose(),"plain")

    def test_corrupt_inputs(self):
        studies = self.data["studies"]
        for failure in ("wall","cpu","posterior","order","kernel","file_cost","job","threads","count","round"):
            g = deepcopy(studies[0])
            r = next(r for r in g["rows"] if r["mode"]=="ledger")
            if failure=="wall":
                r["wall_ms"]=r["total_ms"]
            elif failure=="cpu":
                g["host"]["cpu"]=[400000,100000]
            elif failure=="posterior":
                r["decisions"][10][6]+=1
            elif failure=="order":
                g["rows"].reverse()
            elif failure=="kernel":
                r["pair_bits"]=[]
            elif failure=="file_cost":
                r["files_ms"]=float("nan")
            elif failure=="job":
                g["host"]["job"]=studies[1]["host"]["job"]
            elif failure=="threads":
                r["threads"]=1
            elif failure=="count":
                r["server"]["draft_n"]+=1
            else:
                r["rounds"].pop(0)
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                process([g,*studies[1:]],self.tok,self.data["reviews"],replica=self.data["replica"])

    def test_local(self):
        g = deepcopy(self.data["studies"][0])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"local.jsonl"
            entries = [["HOST",g["host"]]]+[["REPLY",r] for r in g["rows"]]
            path.write_text("".join(json.dumps(e)+"\n" for e in entries))
            with self.assertRaises(ValueError):
                read_local(path)
            with path.open("a") as f:
                f.write('["COMPLETE",20]\n')
            checked=process([read_local(path)],self.tok,{},local=True)
            self.assertFalse(checked["studies"][0]["results"]["ledger"]["win"])
            checked["studies"][0]["rows"][0]["output"]="</script><script>alert(1)</script>"
            html = standalone(checked,name="ledger")
            self.assertNotIn("fetch(",html)
            self.assertNotIn("</script><script>",html)
