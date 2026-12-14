import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pagemoe.bench import timing
from research.repairs import ORDER, reference
from research.sustained_report import audit, compare, parse, study


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(mode=m, task="visitor", eligible=True, task_check=True, ids=[1], digest="d",
                          total_ms=10 if m=="repair" else 11 if m=="lookup48" else 20) for m in ORDER]

    def test_fastest_control_and_ablation(self):
        check = compare(self.rows, ORDER, {})
        self.assertTrue(check["pass_gate"])
        self.assertEqual(check["fastest"], "lookup48")
        self.assertEqual(check["alignment_ratio"], 2)
        self.rows[-2]["total_ms"] = 9
        self.assertFalse(compare(self.rows, ORDER, {})["pass_gate"])

    def test_fail_closed(self):
        for change in (dict(ids=[2]), dict(task_check=False), dict(eligible=False)):
            rows = copy.deepcopy(self.rows)
            rows[-1].update(change)
            self.assertFalse(compare(rows, ORDER, {})["pass_gate"])
        self.assertFalse(compare(self.rows[:-1], ORDER, {})["pass_gate"])
        for r in self.rows:
            r.update(task="guide", mode={"repair":"adaptive","align":"splice"}.get(r["mode"],r["mode"]))
        modes = [r["mode"] for r in self.rows]
        self.assertFalse(compare(self.rows, modes, {})["pass_gate"])
        self.assertTrue(compare(self.rows, modes, {"d":{"pass":True}})["pass_gate"])

    def test_quotas_and_order(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"job"
            for quota in (200000,300000):
                path.write_text(f"stamp LIMITS ['{quota}', '100000'] 6442450944 0\nstamp HOST {{}}\n")
                if quota == 200000:
                    self.assertEqual(parse(path,"repairs")[0]["memory_limit"],6<<30)
                else:
                    with self.assertRaises(ValueError):
                        parse(path,"repairs")
        with self.assertRaisesRegex(ValueError, "order"):
            study("laptop", {"system":"Darwin"}, [dict(task="memo", repeat=0, size="4B",
                                                        threads=4, mode="adaptive")], None, {})

    def test_recompute(self):
        text = reference("visitor")
        tok = SimpleNamespace(encode=lambda *a,**kw: SimpleNamespace(ids=[7]), decode=lambda ids:text)
        stamps = [1,101]+list(range(102,228))
        r = dict(mode="lookup24", task="visitor", input_ids=[7], ids=[1]*128, output=text,
                 token_ms=stamps, load_s=0, stop="eos", rounds=[], eligible=True, task_check=True,
                 server=dict(prompt_n=1, predicted_n=128), content_tokens=128, **timing(stamps,228))
        audit(r,tok)
        self.assertGreater(r["glance_ms"], r["p95_gap_ms"])
        self.assertEqual(r["max_gap_ms"], 100)
        for change in (dict(input_ids=[9]), dict(total_ms=0), dict(eligible=False),
                       dict(output=text+"!"), dict(decode_tps=9000), dict(mode="repair"),
                       dict(server=dict(prompt_n=1,predicted_n=128,cache_n=1))):
            with self.assertRaises(ValueError):
                audit(dict(r,**change),tok)
