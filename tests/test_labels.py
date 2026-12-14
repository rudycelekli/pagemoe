import json
from pathlib import Path
import random
import unittest

from research.device_replay import frontier, simulate
from research.labels import COLUMNS, prepare, score, summary, tables


class LabelTests(unittest.TestCase):
    def test_policy_matches_online_and_lower_bound(self):
        rand=random.Random(1432)
        for _ in range(15):
            source=[rand.randrange(7) for _ in range(60)]
            answer=source+[151645]
            for _ in range(6):
                answer[rand.randrange(len(source))]=rand.randrange(7)
            events=prepare(source,answer)
            for price in ([100,120,135,150,170],[100,200,300,450,610],[100,199,295,310,240]):
                r=score(events,price)
                self.assertEqual(r[0],simulate(source,answer,price,shadow=True))
                self.assertEqual(r[2],simulate(source,answer,price,shadow=False))
                self.assertEqual(r[-1],frontier(source,answer,price)[0])
                self.assertEqual(r[4],len(source)*price[0])
                self.assertLessEqual(max(r[:4]),(len(source)+4)*price[0])

    def test_sign_is_paired_by_source(self):
        rows=[[i,128,[value,100,100,100,100,100,100,100,100,50],
                     [value,100,100,100,100,100,100,100,100,50]] for i,value in enumerate([60,100,110])]
        result=summary(rows,[None,None])
        for key,v in dict(better=1,tied=1,worse=1,mean_pct=10,positive=False).items():
            self.assertEqual(result["primary"][key],v)

    def test_recorded_costs(self):
        docs=Path(__file__).resolve().parents[1]/"docs"
        data=json.loads((docs/"labels.json").read_text())
        self.assertIs(data["simulated"],True)
        self.assertEqual(data["columns"],list(COLUMNS))
        profiles=tables(json.loads((docs/"device.json").read_text()))
        self.assertEqual(profiles,data["profiles"])
        self.assertEqual(len(set(row[0] for row in data["rows"])),data["counts"]["retained"])
        for line,length,*runs in data["rows"]:
            self.assertTrue(1<=line<=data["counts"]["total"])
            self.assertTrue(128<=length<=511)
            for p,run in zip(profiles,runs):
                step=p["prices_us"][0]
                self.assertEqual(run[4],length*step)
                self.assertLessEqual(max(run[:4]),(length+4)*step)
                self.assertEqual(min(run),run[-1])
        # Compare derived values to a precision portable across NumPy versions.
        def normalized(x):
            if isinstance(x,dict):
                return {k:normalized(v) for k,v in x.items()}
            if isinstance(x,list):
                return [normalized(v) for v in x]
            return round(x,9) if type(x) is float else x
        self.assertEqual(normalized(summary(data["rows"],profiles)),normalized(data["results"]))
