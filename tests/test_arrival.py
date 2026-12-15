import itertools
import unittest

from pagemoe.arrival import sustained, transfer


def row(mode="always", repeat=0, *, stamps=(5,10,15,20), extra=0):
    return dict(mode=mode,repeat=repeat,size="14B",task="move",threads=2,
                files_ms=2,load_s=.003,total_ms=stamps[-1]+1,wall_ms=stamps[-1]+6+extra,
                input_ids=[99],ids=list(range(4)),token_ms=list(stamps),
                stop="eos",content_tokens=4,correct=True,eligible=True)


class Arrival(unittest.TestCase):
    def test_all_overhead_allocations(self):
        a,b = row(extra=2),row("stock1",stamps=(10,11,21,24),extra=3)
        for k in range(1,5):
            # Allocate arbitrary integer shares of the unclassified wall clock
            # to startup vs shutdown. Compare every possible common stopping time.
            for margin in (0,.05,.2):
                result = sustained(a,b,start=k,margin=margin)
                possibilities = [(1-margin)*(5+y+b["token_ms"][i])-(5+x+a["token_ms"][i])
                                 for x,y,i in itertools.product(range(3),range(4),range(k-1,4))]
                possibilities.append((1-margin)*b["wall_ms"]-a["wall_ms"])
                self.assertAlmostEqual(result["slack_ms"],min(possibilities))
        self.assertEqual(sustained(a,b,start=1,margin=0)["from_token"],3)
        self.assertEqual(sustained(a,b,start=1,margin=0)["limiting_stop"],2)
        self.assertIsNone(sustained(a,b,start=1,margin=.3)["from_token"])
        self.assertIsNone(sustained(a,b,start=5))

    def test_missing_and_invalid(self):
        for change in (dict(ids=[0,1,2,8]),dict(input_ids=[]),dict(stop="limit"),dict(threads=1)):
            self.assertIsNone(sustained(row(),{**row(),**change},start=1))
        for change in (dict(token_ms=[5,5,6,7]),dict(files_ms=float("nan")),dict(wall_ms=25)):
            with self.assertRaises(ValueError):
                sustained(row(),{**row(),**change},start=1)

    def test_selection_cannot_see_second_order(self):
        rows = [r for i in (0,1) for r in [row(repeat=i),row("stock1",i,stamps=(10,20,30,40))]]
        self.assertTrue(transfer(rows,start=1)["repeated"])
        rows[2]["correct"]=False
        self.assertTrue(transfer(rows,start=1)["selected"])
        self.assertFalse(transfer(rows,start=1)["repeated"])
        rows[0]["correct"]=False
        self.assertFalse(transfer(rows,start=1)["selected"])
