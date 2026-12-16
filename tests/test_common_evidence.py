import json
import unittest

from research import ergo_report,shared


class SharedEvidence(unittest.TestCase):
    def test_published_claims(self):
        db=ergo_report.report()
        self.assertEqual(db,json.loads(ergo_report.FILE.read_text()))
        self.assertFalse(db["same_input_bits"])
        for run in ("shared","followup"):
            for group in db[run]["summary"].values():
                for stats in group.values():
                    self.assertAlmostEqual(stats["reused_mib"]+stats["skipped_mib"]+
                                           stats["mean_warm_mib"],256)
        cases=db["followup"]["summary"]["single"]
        p,r=cases["packed128"],cases["raw128"]
        self.assertEqual(round(p["mean_warm_mib"],2),53.66)
        self.assertEqual(round(p["warm_ms"],2),115.50)
        self.assertLess(p["warm_ms"],r["warm_ms"])
        self.assertGreater(p["all_ms"],r["all_ms"])
        self.assertEqual(round(cases["dense"]["warm_ms"],2),309.75)
        self.assertEqual(round(100*db["attention"]["summary"]["attention"]["packed"]["savings"],2),24.97)

    def test_reject_changed_evidence(self):
        path=ergo_report.ROOT/"results/ergo-followup.json"
        for key,value in (("lap",0),("ns",0),("reads",700),("payload",1),("output","changed"),
                          ("reused",0),("held",0),("skipped",0)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                db=json.loads(path.read_text())
                db["runs"]["compiler"]["trials"]["packed128"][1][key]=value
                shared.summary(db)
