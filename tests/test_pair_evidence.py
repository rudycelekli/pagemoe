"""Offline evidence checks. Run research.pair_report with the actual pinned tokenizer separately."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from pagemoe.adapters import MODELS
from research.cpu_dashboard import DOCS, standalone
from research.pair_report import local_report, process


class PairEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DOCS/"pair.json").read_text())
        prompts, outputs = {}, {}
        for group in cls.data["studies"]+[cls.data["repeat"]]:
            for r in group["rows"]:
                text = MODELS["qwen3"].chat(cls.data["prompts"][r["task"]])
                if (prompts.setdefault(text,r["input_ids"]) != r["input_ids"]
                        or outputs.setdefault(tuple(r["ids"]),r["output"]) != r["output"]):
                    raise ValueError("different text for same tokens")
        cls.tok = SimpleNamespace(encode=lambda text,**kw: SimpleNamespace(ids=prompts[text]),
                                  decode=lambda ids: outputs[tuple(ids)])

    def test_replay(self):
        self.assertEqual(sum(len(g["rows"]) for g in self.data["studies"]),96)
        self.assertEqual(self.data,process(self.data["studies"], self.tok, self.data["reviews"], repeat=self.data["repeat"]))

    def test_corrupt_input(self):
        studies = self.data["studies"]
        repeat = deepcopy(self.data["repeat"])
        repeat["host"]["job"] = studies[0]["host"]["job"]
        with self.assertRaises(ValueError):
            process(studies,self.tok,self.data["reviews"],repeat=repeat)
        with self.assertRaises(ValueError):
            process(studies[:-1],self.tok,self.data["reviews"])
        with self.assertRaises(ValueError):
            process(studies,self.tok,{})
        for failure in ["clock","peak","swap","count","cache","order","dispatch","binary","digest","metric"]:
            group = deepcopy(studies[0])
            h = group["host"]
            r = next(r for r in group["rows"] if r["mode"]=="pair")
            if failure == "clock":
                r["token_ms"][1]=r["token_ms"][0]
            elif failure == "peak":
                h["peak_bytes"]=0
            elif failure == "swap":
                h["swap"]=1024
            elif failure == "count":
                r["server"]["draft_n_accepted"]=9999
            elif failure == "cache":
                r["server"]["cache_n"]=1
            elif failure == "order":
                group["rows"].reverse()
            elif failure == "dispatch":
                r["pair_bits"]=[]
            elif failure == "binary":
                r["binary"]="upstream"
            elif failure == "digest":
                h["metered"]=h["upstream"]
            else:
                r["first_ms"]+=1
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                process([group,*studies[1:]],self.tok,self.data["reviews"])

    def test_private_report(self):
        group = self.data["studies"][0]
        data = process([group],self.tok,{},local=True)
        self.assertEqual(data["studies"][0]["transfer"]["route"]["mode"],"plain")
        data["studies"][0]["rows"][0]["output"] = "</script><script>alert(1)</script>"
        page = standalone(data,name="pair")
        self.assertNotIn("</script><script>",page)
        self.assertNotIn("fetch(",page)
        with TemporaryDirectory() as d:
            path=Path(d)/"report.html"
            self.assertEqual(local_report(group,self.tok,path),group["transfer"]["route"])
            with self.assertRaises(FileExistsError):
                local_report(group,self.tok,path)
