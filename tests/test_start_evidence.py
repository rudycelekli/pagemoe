import json
from copy import deepcopy
from types import SimpleNamespace
import unittest

from pagemoe.adapters import MODELS
from research.cpu_dashboard import DOCS, standalone
from research.start_report import process, summary


class StartEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=json.loads((DOCS/"start.json").read_text())
        prompts,outputs={},{}
        for g in cls.db["studies"]:
            for r in g["rows"]:
                text=MODELS["qwen3"].chat(cls.db["prompts"][r["task"]])
                if (prompts.setdefault(text,r["input_ids"])!=r["input_ids"] or
                        outputs.setdefault(tuple(r["ids"]),r["output"])!=r["output"]):
                    raise ValueError("inconsistent encoding")
        cls.tok=SimpleNamespace(encode=lambda text,**kw:SimpleNamespace(ids=prompts[text]),
                                decode=lambda ids:outputs[tuple(ids)])

    def test_rebuild(self):
        data=process(self.db["studies"],self.tok,self.db["reviews"])
        self.assertEqual(data,self.db)
        totals=summary(data)["overall"]
        self.assertEqual(len(data["studies"]),6)
        self.assertEqual(sum(len(g["rows"]) for g in data["studies"]),48)
        self.assertEqual(totals["engine"]["n"],8)
        self.assertEqual(totals["second"]["n"],4)
        self.assertEqual(totals["reuse_stripe"]["n"],4)
        self.assertEqual(totals["engine"]["wins"],2)
        self.assertEqual(totals["session_wins"],1)
        for key,n,first,finish,saving in (("engine",8,7,8,15.1),("fastest",8,4,8,13.2),
                                          ("second",4,4,4,23.1)):
            cohort=totals[key]
            self.assertEqual(cohort["matched"],n)
            self.assertEqual(cohort["work"],n)
            self.assertEqual(cohort["first_id_ms"]["faster"],first)
            self.assertEqual(cohort["elapsed_ms"]["faster"],finish)
            self.assertEqual(round(100*cohort["elapsed_ms"]["median"],1),saving)
        self.assertEqual(totals["fastest"]["wins"],0)
        self.assertEqual(totals["fastest"]["storage"],8)
        self.assertEqual(totals["second"]["quality"],3)
        self.assertEqual(round(100*totals["second"]["first_id_ms"]["median"],1),9.1)
        self.assertEqual([p["lead_from"] for g in data["studies"] if "task" in g["host"]
                          for p in g["results"]["fastest"]["pairs"]],[9,9,1,16,53,1,1,1])
        replies={}
        for g in data["studies"]:
            for r in g["rows"]:
                replies.setdefault((r["size"],r["task"]),set()).add((tuple(r["ids"]),r["stop"]))
        self.assertEqual([len(v) for v in replies.values()],[1]*4)
        with self.assertRaises(ValueError):
            process(self.db["studies"][:-1],self.tok,self.db["reviews"])

    def test_reject_invalid_measurements(self):
        for case in ("counter","stage","offset","session","warm","reorder","cache","draft","pair",
                     "parity","reuse","thread","file","wall","stop","arm","verify","evict","unknown"):
            groups=deepcopy(self.db["studies"])
            g=groups[0]
            r=next(x for x in g["rows"] if x["arm"]=="stripe")
            s=next(x for x in groups[-1]["rows"] if x["mode"]=="stripe" and x["session"]["reused"])
            if case=="counter":r["read_bytes"]=-1
            if case=="stage":r["verify_ms"]=r["offset_ms"]+1
            if case=="offset":r["offset_ms"]=0
            if case=="session":s["session"]["index"]=1
            if case=="warm":s["session"]["files_s"]=1
            if case=="reorder":g["rows"].reverse()
            if case=="cache":s["server"]["cache_n"]=12
            if case=="unknown":s["server"].pop("cache_n")
            if case=="draft":s["server"]["draft_n"]=0
            if case=="pair":s["session"]["session_pair_bits"]=[]
            if case=="parity":g["host"]["tile_parity"].pop()
            if case=="reuse":s["session"]["reused"]=False
            if case=="thread":g["host"]["threads"]=1
            if case=="file":r["files_ms"]=float("nan")
            if case=="wall":s["session_wall_ms"]=1
            if case=="stop":r["stop"]="bad"
            if case=="arm":r["arm"]="serial"
            if case=="verify":r["pipeline"]=False
            if case=="evict":r["eviction"]=False
            with self.subTest(case=case),self.assertRaises(ValueError):
                process(groups,self.tok,self.db["reviews"])

    def test_offline(self):
        g=deepcopy(self.db["studies"][0])
        for r in g["rows"]:
            r.update(eviction=False,read_bytes=None)
        data=process([g],self.tok,{},local=True)
        self.assertFalse(data["studies"][0]["results"]["engine"]["win"])
        data["studies"][0]["rows"][0]["output"]="</script><script>unsafe()</script>"
        html=standalone(data,name="start")
        self.assertNotIn("fetch(",html)
        self.assertNotIn("</script><script>",html)

    def test_laptop_replication(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from research import session_laptop as lab
        from research.ledger_report import read_local
        from research.start_report import ARMS,local_report
        g=self.db["studies"][-1]
        size=g["host"]["size"]
        def replay(bins,root,model,mode,repeat):
            self.assertEqual(model,size)
            return [r for r in g["rows"] if r["mode"]==mode and r["repeat"]==repeat]
        with TemporaryDirectory() as d, redirect_stdout(StringIO()), \
                patch.object(lab,"checkpoint"),patch.object(lab,"run",side_effect=replay) as trial, \
                patch.object(lab,"sample",return_value=dict(available_bytes=2**35)), \
                patch.object(lab.platform,"machine",return_value="x86_64"), \
                patch.object(lab,"estimate",return_value=dict(fits_pair=True)) as fit:
            root=Path(d)
            for binary in ("upstream","metered"):
                (root/binary).write_text(binary)
            path=root/"experiment.jsonl"
            lab.collect(root,root,size,path)
            self.assertEqual(trial.call_count,4)
            self.assertEqual(fit.call_count,4)
            self.assertEqual(len(read_local(path,modes=ARMS)["rows"]),8)
            with patch("research.start_report.verify"),patch("research.start_report.Tokenizer") as tok:
                tok.from_file.return_value=self.tok
                report=local_report(path,root/"tokenizer.json")
                self.assertNotIn("fetch(",report.read_text())
                with self.assertRaises(FileExistsError):
                    local_report(path,root/"tokenizer.json")
            with self.assertRaises(FileExistsError):
                lab.collect(root,root,size,path)
            fit.return_value=dict(fits_pair=False)
            path=root/"interrupted.jsonl"
            with self.assertRaisesRegex(ValueError,"headroom"):
                lab.collect(root,root,size,path)
            with self.assertRaisesRegex(ValueError,"incomplete"):
                read_local(path,modes=ARMS)
            self.assertEqual(trial.call_count,4)
