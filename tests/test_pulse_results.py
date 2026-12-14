"""Model-free checks for published trials, including incorrect completions."""
import copy
import hashlib
import json
import unittest
from unittest.mock import Mock

from pagemoe.adapters import MODELS
from pagemoe.gguf import GGUF
from research.cpu_dashboard import DOCS, reconstruct, standalone
from research.pulse_audit import audit, screen_audit
from research.pulse_report import report


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DOCS/"pulse.json").read_text())

    def test_replay(self):
        # A replay dictionary checks internal consistency only. Use pulse_report
        # with the pinned tokenizer to verify the actual encoding independently.
        data = self.data
        self.assertEqual(len(data["studies"]),7)
        tok = Mock()
        outputs,inputs = {},{}
        for s in data["studies"]:
            for r in s["rows"]:
                key = MODELS["qwen3"].chat(data["prompts"][r["task"]])
                self.assertEqual(inputs.setdefault(key,r["input_ids"]),r["input_ids"])
                self.assertEqual(outputs.setdefault(tuple(r["ids"]),r["output"]),r["output"])
                self.assertEqual(hashlib.sha256(r["output"].encode()).hexdigest(),r["digest"])
                review = data["reviews"][r["digest"]]
                self.assertIs(type(review["pass"]),bool)
                self.assertTrue(review["note"].strip())
                if r["mode"] in ("pulse","screen"):
                    audit_fn = audit if r["mode"]=="pulse" else screen_audit
                    self.assertEqual(audit_fn(r),r["audit"])
                    bad = copy.deepcopy(r)
                    bad["server"]["draft_n_accepted"] += 1
                    with self.assertRaises(ValueError):
                        audit_fn(bad)
        tok.encode.side_effect=lambda text,**kwargs:Mock(ids=inputs[text])
        tok.decode.side_effect=lambda ids:outputs[tuple(ids)]
        studies = copy.deepcopy(data["studies"])
        from unittest.mock import patch
        offsets = {tuple(r["ids"]):r["text_ends"] for s in studies for r in s["rows"]}
        with patch("research.pulse_report.offsets",side_effect=lambda t,ids,text:offsets[tuple(ids)]):
            self.assertEqual(report(studies,tok,data["reviews"]),data)
            with self.assertRaises(ValueError):
                report(studies[:-1],tok,data["reviews"])
            with self.assertRaises(ValueError):
                report(studies,tok,{})
            for study in studies:
                h = study["host"]
                host = dict(h,system="Linux",ram=h["host_ram"],threads=4,
                            method=study["candidate"],draft_sha256=GGUF[1][-1])
                rows = [dict(type="HOST",data=host)]+[dict(type="REPLY",data=r) for r in study["rows"]]
                rows.append(dict(type="RESULT",data={"win":not study["result"]["win"]}))
                local = reconstruct(rows,tok,data["reviews"])
                self.assertEqual(local["studies"][0]["result"],study["result"])
                self.assertFalse(reconstruct(rows,tok,{})["studies"][0]["result"]["win"])
                for malformed in (rows[:-1],rows[:1]+rows[1:11][::-1]+rows[-1:]):
                    with self.assertRaises(ValueError):
                        reconstruct(malformed,tok,{})
            studies[0]["rows"][0]["first_ms"] += 500
            with self.assertRaises(ValueError):
                report(studies,tok,data["reviews"])

    def test_static_document(self):
        html = standalone({"output":"</script><script>alert('test')</script>"})
        self.assertEqual(html.count("</script>"),1)
        self.assertNotIn('fetch("./pulse.json")',html)
        self.assertNotIn('<script src=',html)
