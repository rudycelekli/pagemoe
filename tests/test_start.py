import unittest
from research.start_trial import ARMS, TASKS, order
from research.start_report import compare,lead_from,review_checks,verdict
from research.pulse import RAM


class StartupTests(unittest.TestCase):
    def test_sustained_lead(self):
        a=dict(ids=[1,2,3,4,5],stop="eos",content_tokens=4,offset_ms=2,token_ms=[2,4,6,8,10])
        # Controls trade places. A tie at 3 breaks the streak. EOS is excluded.
        b=dict(a,offset_ms=0,token_ms=[1,7,9,11,11])
        c=dict(a,offset_ms=0,token_ms=[5,7,8,12,12])
        self.assertEqual(lead_from(a,[b]),2)
        self.assertEqual(lead_from(a,[b,c]),4)
        self.assertEqual(lead_from(a,[dict(b,offset_ms=4)]),1)
        self.assertIsNone(lead_from(a,[a]))
        self.assertIsNone(lead_from(a,[dict(c,ids=[1,2,3,5,6])]))

    def test_orders(self):
        starts=[]
        for size in RAM:
            for task in TASKS:
                a,b=[order(size,task,i) for i in range(2)]
                self.assertEqual(set(a),set(ARMS))
                self.assertEqual(a,b[::-1])
                starts.append(a[0])
        self.assertEqual(set(starts),set(ARMS))

    def test_oracle(self):
        fence=chr(96)*3
        src=fence+'''python
def group_runs(values):
    """Linear time, linear output."""
    raise RuntimeError  # deliberately invalid body must be reviewed separately
assert group_runs([])==[]
assert group_runs(values=[-4])==[(-4,1)]
assert group_runs([3,3,1,3,3,3])==[(3,2),(1,1),(3,3)]
'''+fence
        self.assertTrue(review_checks("runs",src)["ok"])
        for bad in ("(1,True)","(1,2)","(1,int(1))"):
            self.assertFalse(review_checks("runs",src.replace("(1,1)",bad))["ok"])
        self.assertFalse(review_checks("runs",src.replace("[-4]","eval('[-4]')"))["ok"])
        for n in (119,120,180,181):
            result=review_checks("repair","bikes@example.org "+"word "*(n-1))
            self.assertEqual(result["ok"],120<=n<=180)

    def test_no_averaging_away_losses(self):
        a=dict(mode="stripe",ids=[1,2],stop="eos",server=dict(draft_n=5,draft_n_accepted=2),
               eligible=True,correct=True,read_fraction=1,verify_ms=8,first_id_ms=12,
               first_text_ms=14,elapsed_ms=30)
        draft=dict(a,mode="stock1",verify_ms=7,first_id_ms=20,first_text_ms=22,elapsed_ms=35)
        plain=dict(draft,mode="plain",server={})
        good=compare(a,dict(draft=draft,plain=plain))
        self.assertTrue(verdict([good,good],True)["practical"])
        for kw in (dict(ids=[1,3]),dict(stop="limit"),dict(first_text_ms=13),dict(first_id_ms=12),
                   dict(elapsed_ms=28),dict(correct=False),dict(eligible=False)):
            other=compare(a,dict(draft=draft,plain=dict(plain,**kw)))
            self.assertFalse(verdict([good,other],True)["win"])
        self.assertFalse(verdict([good,good],False)["win"])
        self.assertFalse(verdict([good,good],True,[-.01])["win"])
        self.assertFalse(compare(a,dict(draft=dict(draft,server={ })))["work"])
        self.assertFalse(compare(a,dict(draft=dict(draft,read_fraction=.949)))["storage"])
