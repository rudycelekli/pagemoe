import argparse
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pagemoe.gguf import ask, configure, flags, require_pair, stream_reply
from research.stripe_trial import MODES, order
from research.stripe_report import compare, quality


class Stripe(unittest.TestCase):
    def test_stream(self):
        events = [dict(tokens=[4],content=""),dict(tokens=[5],content="text",stop=True,
                  timings=dict(predicted_n=2,prompt_n=2,cache_n=0),stop_type="eos")]
        stream = BytesIO(b"".join(b"data: "+json.dumps(e).encode()+b"\n" for e in events))
        with patch("pagemoe.gguf.time.monotonic",side_effect=[6,9]):
            stats = stream_reply(stream,2,8,lambda _:None,5)
        self.assertEqual((stats["first_id_s"],stats["first_text_s"]),(1,4))

    def test_startup_and_flags(self):
        parser=argparse.ArgumentParser()
        configure(parser)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            binary=root/"metered"
            binary.write_bytes(b"PMPAIR %d PMLEDGER ")
            binary.chmod(0o700)
            with patch("platform.machine",return_value="x86_64"),patch("platform.system",return_value="Linux"), \
                 patch("pathlib.Path.read_text",return_value="flags : avx2 f16c fma"), \
                 self.assertRaisesRegex(ValueError,"four-column"):
                require_pair(binary,stripe=True)
            def run(mode,fits,free):
                args=parser.parse_args(["--binary",str(binary),"--directory",d,"--size","14B","--threads","2",
                                        "--mode",mode,"--download","help"])
                plan=dict(mode="plain",fits_pair=fits,target_budget_bytes=2,with_draft_budget_bytes=5)
                stats=dict(first_id_s=1.,first_text_s=2.,setup_s=3.)
                err=StringIO()
                with patch("pagemoe.gguf.require_pair") as check,patch("pagemoe.gguf.checkpoint",return_value=binary) as ck, \
                     patch("tokenizers.Tokenizer") as tok,patch("pagemoe.gguf.serve",return_value=stats) as serve, \
                     patch("pagemoe.resources.memory_available",side_effect=[10,free]), \
                     patch("pagemoe.gguf_fit.estimate",return_value=plan),redirect_stderr(err),redirect_stdout(StringIO()):
                    tok.from_file.return_value.encode.return_value.ids=[1]*5
                    ask(args)
                    draft = mode in ("stripe","relay")
                    check.assert_called_once_with(binary,ledger=draft,stripe=True,relay=mode=="relay")
                    self.assertEqual(serve.call_args.args[1],mode)
                    self.assertEqual(ck.call_args.args[2],draft)
                    self.assertFalse(serve.call_args.kwargs.get("public_trial"))
                    self.assertEqual(serve.call_args.args[0][1:],flags(root.resolve(),"14B","stock1" if draft else "plain",2))
                    row=json.loads(err.getvalue().splitlines()[-1])
                    self.assertAlmostEqual(row["elapsed_to_text_s"]-row["elapsed_to_id_s"],1.)
            run("stripe-plain",False,3)
            run("relay",True,6)
            with self.assertRaisesRegex(ValueError,"headroom"):
                run("relay",False,3)
            run("stripe",True,6)
            with self.assertRaisesRegex(ValueError,"headroom"):
                run("stripe",False,3)
            with self.assertRaisesRegex(ValueError,"fell"):
                run("stripe",True,3)
            with self.assertRaisesRegex(ValueError,"fell"):
                run("stripe-plain",True,1)

    def test_independent_clocks_and_parity(self):
        rows = []
        for i in range(2):
            for m in order("14B","inventory",i):
                t = 80 if m.startswith("stripe") else 100
                rows.append(dict(mode=m,repeat=i,ids=[0,1],stop="eos",eligible=True,correct=True,
                                 server=dict(draft_n=1,draft_n_accepted=0),unassigned_ms=1,
                                 first_id_ms=t,first_visible_ms=t+1,wall_ms=t+10,first_ms=t-10))
        self.assertEqual(len(rows),2*len(MODES))
        self.assertTrue(compare(rows,"draft")["robust"])
        for key,value in (("first_id_ms",100),("first_visible_ms",110),("wall_ms",110),
                          ("correct",False),("ids",[0,2]),("eligible",False),("stop","limit")):
            modified=deepcopy(rows)
            next(r for r in modified if r["mode"]=="stripe" and r["repeat"])[key]=value
            self.assertFalse(compare(modified,"draft")["win"])
        next(r for r in rows if r["mode"]=="stock2")["first_visible_ms"]=70
        self.assertFalse(compare(rows,"best")["win"])
        self.assertTrue(compare(rows,"draft")["practical"])
        candidate=next(r for r in rows if r["mode"]=="stripe")
        candidate["unassigned_ms"]=20
        self.assertFalse(compare(rows,"draft")["robust"])
        self.assertTrue(compare(rows,"draft")["win"])
        candidate["server"]["draft_n"]=2
        self.assertFalse(compare(rows,"draft")["win"])

    def test_examples(self):
        fence=chr(96)*3
        text=fence+'''python
def low_stock(counts, limit):
    "Example."
    raise RuntimeError  # logic needs review, never run
assert low_stock({},2)==[]
assert low_stock({"A":2},2)==[]
assert low_stock({"B":1,"A":1},3)==["A","B"]
'''+fence
        self.assertTrue(quality("inventory",text)["ok"])
        self.assertTrue(quality("inventory",text.replace('{},2','limit=2,counts={}'))["ok"])
        for bad in ('{},upper=2','{},limit=2,limit=2','{},2,limit=2','{},limit=int("2")','{},**{"limit":2}'):
            self.assertFalse(quality("inventory",text.replace('{},2',bad))["ok"])
        self.assertFalse(quality("inventory",text.replace('["A","B"]','["B","A"]'))["ok"])
        self.assertFalse(quality("inventory",text.replace('"B":1','"B":2'))["ok"])
        self.assertFalse(quality("inventory",text.replace('{}','eval("1")'))["ok"])
        self.assertTrue(quality("garden","garden@example.org "*100)["ok"])
        self.assertFalse(quality("garden","garden@example.org "*151)["ok"])

    def test_sustained_lead(self):
        from research.stripe_report import sustained_lead
        a=dict(files_ms=1,load_s=.001,token_ms=[1,2,3,4],wall_ms=10,content_tokens=4,
               ids=[0,1,2,3],stop="eos",unassigned_ms=1)
        b=dict(a,token_ms=[3,4,5,6],wall_ms=12)
        c=dict(b,token_ms=[2,3.5,4,6])
        self.assertEqual(sustained_lead(a,[b])["from_id"],1)
        self.assertEqual(sustained_lead(a,[b,c]),dict(from_id=4,min_lead_ms=0,ahead=2,content=4))
        self.assertIsNone(sustained_lead(a,[dict(c,stop="limit")]))
        self.assertIsNone(sustained_lead(a,[dict(c,wall_ms=10)])["from_id"])
        self.assertIsNone(sustained_lead(a,[dict(c,token_ms=[2,3,4,5])])["from_id"])
