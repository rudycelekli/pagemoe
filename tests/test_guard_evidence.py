"""Independent accounting on every published public-corpus record."""
import json
from pathlib import Path
import unittest

from research.corpus import summarize
from research.guard_audit import upstream
from research.scope import replay


class PublishedAccounting(unittest.TestCase):
    def test_work(self):
        folder=Path(__file__).resolve().parents[1]/"docs"
        data=json.loads((folder/"guarded.json").read_text())
        dev=json.loads((folder/"corpus.json").read_text())
        self.assertTrue(data["simulated"] and dev["simulated"])
        self.assertEqual(dev["revision"],data["revision"])
        self.assertEqual(dev["all"],summarize(dev["rows"]))
        self.assertEqual(dev["sustained"],summarize([r for r in dev["rows"] if 128<=r["length"]<=512]))
        for split,n in (("small",5835),("medium",6545)):
            rows=data[split]
            self.assertEqual(len(rows),n)
            for i,r in enumerate(rows,1):
                self.assertEqual(i,r["line"])
                self.assertLessEqual(r["guarded"][0],r["lookup"][0])
                self.assertLessEqual(r["bounded"][0],r["lookup"][0])
                self.assertLessEqual(r["bounded"][1],r["lookup"][1]+8)
                if split=="medium":
                    for k in ("line","length","lookup","repair"):
                        self.assertEqual(r[k],dev["rows"][i-1][k])

    def test_upstream(self):
        source=list(range(80))
        self.assertEqual(upstream(source+[1,2,3],48),source[4:52])
        self.assertEqual(upstream(source+[0,1,2],48),[])
        self.assertEqual(upstream(source[:40]+[1,2,3],48),[])
        self.assertEqual(upstream(source+[1,2,3,11,12,13,1,2,3],5),[11,12,13,1,2])

    def test_final_bonus(self):
        self.assertEqual(replay([1,2,3],[4],32,True),[1,1])
        self.assertEqual(replay([1,2,3],[4,5,6],1,True),[3,3])
