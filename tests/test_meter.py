import json
import random
from pathlib import Path
import unittest

from pagemoe.meter import Meter, Pace, audit
from pagemoe.lookup import decode
from research.metered_replay import summary
from test_lookup import Script


class MeterTests(unittest.TestCase):
    def test_maximal_affordable_width(self):
        def branch(n, trace, positions):
            calls = len(trace)
            available = 8+3*(n-1)-calls-2*positions
            self.assertGreaterEqual(available, 0)
            a = audit(trace,n)
            self.assertEqual(a["score_delta"],8-available)
            if n>=9:
                return
            k = min(16,available//2)
            # One extra guess and an immediate mismatch would exceed the bound.
            self.assertGreater(calls+1+2*(positions+k+2)-3*n,8)
            for g in {0,k}:
                block = [n,calls+1,positions+g+1,available]
                for advanced in range(1,g+2):
                    branch(n+advanced,trace+[block],block[2])
        branch(1,[],0)

    def test_random_boundaries(self):
        rng = random.Random(77)
        for _ in range(400):
            m = Meter()
            n, trace = 1, []
            for i in range(80):
                g = rng.randint(0,m.allowance(n))
                credit = 8+3*(n-1)-m.calls-2*m.positions
                m.issue(n,g)
                trace.append([n,i+1,m.positions,credit])
                n += rng.randint(1,1+g)
            self.assertLessEqual(audit(trace,n)["peak_excess"],8)

    def test_no_future_credit(self):
        m = Meter()
        with self.assertRaises(ValueError):
            m.issue(1,5)
        m.issue(1,4)
        self.assertEqual(m.allowance(2),0)
        with self.assertRaises(ValueError):
            m.issue(2,1)
        for trace, end in (([],2), ([[1,1,6,8]],2), ([[1,1,3,9]],2), ([[1,1,5,8]],7),
                           ([[1,1,2,8],[3,3,4,9]],4), ([[1,1,2,8],[2,2,7,6]],3)):
            with self.assertRaises(ValueError):
                audit(trace,end)

    def test_pacing(self):
        p = Pace([0])
        self.assertEqual(p.select(1,[3,4]),[3])
        self.assertEqual(p.select(3,[5,6,7]),[5,6])
        self.assertEqual(p.select(6,[7,8,0,9]),[7,8])
        self.assertEqual(p.select(7,[1,2,3]),[1])

    def test_decoder_preserves_target(self):
        src = list(range(1,38))
        for at in (0,8,9,11,19,34):
            for mode in ("metered","paced"):
                for limit in (9,17,32,44):
                    script = src.copy()
                    script[at] = 42
                    m = Script(src,script)
                    m.lookup = mode
                    stats = dict(passes=0,blocks=0,drafted=0,accepted=0,rejected=0,spans=[])
                    ids = list(decode(m,src,limit,src+[-1]*limit,script[0],stats))
                    self.assertEqual(ids,script[:limit])
                    plain = min(limit-1,len(script))
                    self.assertLessEqual(stats["passes"]+2*stats["positions"],3*plain+8)

    def test_every_replay(self):
        for name, count in (("dev",754),("replay",747)):
            path = Path(__file__).resolve().parents[1]/"docs"/f"metered-{name}.json"
            data = json.loads(path.read_text())
            rows = data["rows"]
            self.assertTrue(data["simulated"])
            self.assertEqual(data["summaries"],summary(rows))
            self.assertEqual([(r["ref"],r["line"]) for r in rows],
                             [(j,i+1) for j in range(4) for i in range(count)])
            for r in rows:
                n = r["length"]
                self.assertEqual(r["greedy"][:2],[n,n])
                for mode in ("metered","clipped","paced"):
                    calls, positions, worst, drafts = r[mode]
                    self.assertLessEqual(drafts,calls)
                    self.assertLessEqual(calls,n)
                    self.assertGreaterEqual(positions,n)
                    self.assertLessEqual(calls+2*positions-3*n,worst)
                    self.assertLessEqual(worst,8)


class ExampleTests(unittest.TestCase):
    def test_arithmetic_and_unsupported_expressions(self):
        from research.example_checks import check_text
        old = json.loads((Path(__file__).resolve().parents[1]/"docs/sustained.json").read_text())
        code = next(r["output"] for s in old["studies"] for r in s["rows"]
                    if r["task"]=="code" and r["mode"]=="adaptive")
        self.assertEqual(check_text(code),dict(total=2,verified=1,incorrect=1,unsupported=0))
        altered = code.replace(">>> moving_average(",">>> exit(")
        self.assertEqual(check_text(altered)["unsupported"],2)
        self.assertEqual(check_text("not a program")["total"],0)


class VerificationTests(unittest.TestCase):
    def test_replay_rejects_missing_or_mutated_counters(self):
        from research.metered_report import reconstruct
        target = [9, 10, -1]
        row = dict(binary="patched", input_ids=[1,2,3], mode="metered",
                   meter=[[1,1,1,8],[2,2,2,8]], server={})
        self.assertEqual(reconstruct(row, target)["calls"],2)
        with self.assertRaises(ValueError):
            reconstruct(dict(row,meter=[]),target)
        with self.assertRaises(ValueError):
            reconstruct(dict(row,server={"draft_n":1}),target)

    def test_review_cannot_certify_wrong_example(self):
        from research.metered_report import check_row
        import hashlib
        from types import SimpleNamespace
        original = json.loads((Path(__file__).resolve().parents[1]/"docs/sustained.json").read_text())
        r = next(r for s in original["studies"] for r in s["rows"]
                 if r["task"]=="code" and r["mode"]=="adaptive")
        r.update(mode="plain",binary="upstream")
        tok = SimpleNamespace(encode=lambda *args,**kw:SimpleNamespace(ids=r["input_ids"]),
                              decode=lambda ids:r["output"])
        check_row("two",r,tok,{hashlib.sha256(r["output"].encode()).hexdigest():{"pass":True}})
        self.assertFalse(r["correct"])
        r["server"]["cache_n"] = 1
        with self.assertRaises(ValueError):
            check_row("two",r,tok,{})

    def test_replay_waits_for_unicode(self):
        from research.metered_report import offsets
        from types import SimpleNamespace
        tok = SimpleNamespace(decode=lambda ids: ["A","A�","A🚂","A🚂!"][len(ids)-1])
        self.assertEqual(offsets(tok,[1,2,3,4],"A🚂!"),[1,1,3,4])

    def test_bootstrap_keeps_groups(self):
        from research.work_sensitivity import interval
        data = dict(sentences=2,rows=[dict(line=i,ref=j,length=i,x=[i,i])
                                     for j in range(4) for i in (1,2)])
        self.assertEqual(interval(data,"x",10)["lower_pct"],0)
        data["rows"].pop()
        with self.assertRaises(ValueError):
            interval(data,"x",10)


class PublishedTests(unittest.TestCase):
    def setUp(self):
        self.records = json.loads((Path(__file__).resolve().parents[1]/"docs/metered.json").read_text())

    def test_complete_design_and_replay(self):
        from research.metered_report import LIMITS, design, outcome, reconstruct, EOS, METERED
        self.assertEqual([s["name"] for s in self.records["studies"]],list(LIMITS))
        for study in self.records["studies"]:
            rows, name = study["rows"], study["name"]
            self.assertEqual([(r["task"],r["repeat"],r["mode"]) for r in rows],design(name))
            for task, result in study["results"].items():
                expected = outcome(name,rows,task)
                if name in ("three","bursts"):
                    expected["short"] = outcome(name,rows,task,"paced4")
                self.assertEqual(result,expected)
            for row in rows:
                ends = row["text_ends"]
                self.assertEqual(len(ends),len(row["ids"]))
                self.assertEqual(ends,sorted(ends))
                self.assertEqual(ends[-1],len(row["output"].encode("utf-16-le"))//2)
                if row["mode"] in METERED and row["stop"]=="eos":
                    ids = row["ids"]
                    self.assertEqual(row["work"],reconstruct(row,ids if ids[-1] in EOS else ids+[-1]))
                else:
                    self.assertIsNone(row["work"])

    def test_any_faster_control_or_id_change_vetoes_win(self):
        from research.metered_report import outcome
        rows = next(s["rows"] for s in self.records["studies"] if s["name"]=="one")
        self.assertTrue(outcome("one",rows,"river")["win"])
        candidate = next(r for r in rows if r["task"]=="river" and r["mode"]=="paced")
        for k,bad in (("ids",[1]),("total_ms",999999),("digest","different"),
                      ("correct",False),("eligible",False)):
            modified = [dict(r,**{k:bad}) if r is candidate else r for r in rows]
            self.assertFalse(outcome("one",modified,"river")["win"])
        controls = [dict(r,total_ms=1) if r["mode"]=="plain" else r for r in rows]
        self.assertFalse(outcome("one",controls,"river")["win"])

    def test_short_burst_requires_both_pause_constraints(self):
        from research.metered_report import outcome
        rows = next(s["rows"] for s in self.records["studies"] if s["name"]=="one")
        rows = rows+[dict(r,mode="paced4",max_gap_ms=499) for r in rows if r["mode"]=="paced"]
        self.assertTrue(outcome("one",rows,"river","paced4")["win"])
        for m,gap in (("paced4",500),("paced",498)):
            modified = [dict(r,max_gap_ms=gap) if r["mode"]==m and r["repeat"]==1 else r for r in rows]
            self.assertFalse(outcome("one",modified,"river","paced4")["win"])
