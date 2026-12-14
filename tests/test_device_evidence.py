"""Offline replay. Use the study verifier separately for actual tokenizer checks."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from pagemoe.adapters import MODELS
from pagemoe.routes import choose
from research.cpu_dashboard import DOCS, standalone
from research.device_report import process, unpack, local_report


class RecordedDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=json.loads((DOCS/"device.json").read_text())
        inputs,outputs={},{}
        for s in cls.db["studies"]+cls.db["repeats"]:
            for r in s["rows"]:
                model=MODELS["qwen3-4b" if r["size"]=="4B" else "qwen3"]
                prompt=model.chat(cls.db["prompts"][r["task"]])
                if (inputs.setdefault(prompt,r["input_ids"])!=r["input_ids"] or
                        outputs.setdefault(tuple(r["ids"]),r["output"])!=r["output"] or
                        sha256(r["output"].encode()).hexdigest()!=r["digest"]):
                    raise ValueError("inconsistent recorded text")
        cls.tok=SimpleNamespace(encode=lambda text,**kw:SimpleNamespace(ids=inputs[text]),
                                decode=lambda ids:outputs[tuple(ids)])

    def test_complete_replay(self):
        self.assertEqual(sum(len(s["rows"]) for s in self.db["studies"]),216)
        self.assertTrue(any(s["result"]["win"] for s in self.db["studies"]))
        self.assertTrue(any(not s["result"]["win"] for s in self.db["studies"]))
        self.assertEqual(sum(len(s["rows"]) for s in self.db["repeats"]),34)
        self.assertEqual(process(unpack(deepcopy(self.db)),self.tok,self.db["reviews"],
                                 repeats=deepcopy(self.db["repeats"])),self.db)

    def test_tampering(self):
        data=unpack(deepcopy(self.db))
        for mutate in ("order","first","price","binary"):
            group=deepcopy(data[0])
            if mutate=="order":
                group["rows"].reverse()
            elif mutate=="price":
                group["calibration"]["prices_us"][1]+=1
            elif mutate=="binary":
                group["host"]["metered"]=group["host"]["upstream"]
            else:
                group["rows"][0]["first_ms"]+=100
            with self.assertRaises(ValueError):
                process([group,*data[1:]],self.tok,self.db["reviews"])

    def test_absent_measurements_stay_absent(self):
        from research.device_replay import audit, gap_audit
        gaps=[]
        for s in self.db["studies"]:
            for r in s["rows"]:
                if "gap" not in r.get("audit",{}):
                    continue
                gap=r["audit"]["gap"]
                gaps.append((s["host"]["job"],gap["derived"][0]))
                self.assertIsNone(gap["derived"][1])
                args=(r["input_ids"],r["ids"],r[r["mode"]],s["calibration"]["prices_us"])
                with self.assertRaises(ValueError):
                    audit(*args)
                with self.assertRaises(ValueError):
                    gap_audit(*args,gap["derived"][0],r["server"]["draft_n"]+100)
        self.assertEqual(sorted(gaps),[(151939988934,123),(151957527211,135),(151957527351,136)])

    def test_portable_reports(self):
        with tempfile.TemporaryDirectory() as d:
            for task in ("revision","letter"):
                group=deepcopy(next(s for s in self.db["studies"]
                    if s["host"]["task"]==task and s["host"]["size"]=="14B"))
                group["host"]["target_only"]=True
                group["rows"]=[r for r in group["rows"] if r["mode"] not in ("stock1","stock2")]
                path=Path(d)/(task+".html")
                self.assertEqual(local_report(group,self.tok,path),choose(group["rows"]))
                self.assertNotIn('fetch("./device.json")',path.read_text())
                with self.assertRaises(FileExistsError):
                    local_report(group,self.tok,path)
                group["rows"].pop()
                with self.assertRaises(ValueError):
                    local_report(group,self.tok,path)
        text=standalone({"text":"</script><script>alert(1)</script>"},"device")
        self.assertEqual(text.count("</script>"),1)
