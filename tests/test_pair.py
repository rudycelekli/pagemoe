import argparse
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pagemoe.gguf import ask, configure, flags, require_pair
from pagemoe.pair_route import replay, charge_verification
from pagemoe.routes import recall, remember
from research.pair_report import assertions, compare, oracle


class KernelStudy(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(mode=m, size="14B", task="clinic", repeat=i, correct=True, eligible=True,
                 ids=[1]*200, content_tokens=200, load_s=.01, total_ms=cost*201, stop="eos",
                 token_ms=[cost*j for j in range(1,201)], server=dict(draft_n=130, draft_n_accepted=80))
            for i in [0,1] for m,cost in (("plain",10),("pair",9),("stock1",12),("stock2",10),
                                         ("lookup8",11),("lookup24",10))]

    def test_rules(self):
        self.assertTrue(compare(self.rows)["practical"])
        self.assertEqual(replay(self.rows)["route"]["mode"],"pair")
        self.rows[1]["load_s"] = .10
        decision = replay(self.rows)
        self.assertEqual(decision["first"]["position"],128)
        self.assertEqual(decision["results"]["prefix"]["mode"],"plain")
        self.assertEqual(decision["results"]["finish"]["mode"],"pair")
        self.assertEqual(decision["route"]["mode"],"plain")
        self.assertTrue(compare(self.rows)["win"])  # setup is separate in the primary comparison
        self.rows[1]["correct"] = False
        self.assertFalse(compare(self.rows)["win"])
        self.assertEqual(replay(self.rows)["results"]["acceptance"]["mode"],"plain")

    def test_file_cost_boundary(self):
        transfer = replay(self.rows)
        budget = transfer["first"]["budget_ms"]
        self.assertAlmostEqual(budget, .95*(1280+10)-(1152+10))
        self.assertEqual(charge_verification(transfer,100,budget-5)["mode"],"pair")
        self.assertEqual(charge_verification(transfer,100,budget-4.9)["mode"],"plain")
        self.assertEqual(transfer["route"]["mode"],"pair")
        with self.assertRaises(ValueError):
            charge_verification(transfer,0,float("nan"))

    def test_no_future_information(self):
        self.rows[7]["load_s"] = 50
        self.rows[7]["correct"] = False
        data = replay(self.rows)
        for item in data["results"].values():
            self.assertEqual(item["mode"],"pair")
            self.assertFalse(item["valid"])
            self.assertLess(item["saved_ms"],0)
        self.assertEqual(data["route"]["mode"],"plain")
        with self.assertRaises(ValueError):
            replay(self.rows+self.rows[:1])

    def test_strongest_control_and_equal_work(self):
        self.rows[-1]["total_ms"] = self.rows[7]["total_ms"]
        self.assertFalse(compare(self.rows)["win"])
        self.assertTrue(compare(self.rows)["cheaper"])
        self.rows[7]["server"]["draft_n_accepted"] += 1
        self.assertFalse(compare(self.rows)["cheaper"])
        self.rows[-1]["total_ms"] += 5
        self.assertTrue(compare(self.rows)["win"])
        self.assertFalse(compare(self.rows)["practical"])
        self.rows[-1]["ids"] = [123]*200
        self.assertFalse(compare(self.rows)["win"])

    def test_literal_oracles(self):
        self.assertEqual(oracle("unique",[" ß ","ss","  ","Ab","AB"]),["ß","Ab"])
        self.assertEqual(oracle("streak",[-1,-1,2,3,3,3]),3)
        self.assertEqual(oracle("streak",[]),0)
        text = '```python\ndef longest_run(values):\n    "Doc."\n    raise RuntimeError\nassert longest_run([]) == {}\n```'
        self.assertEqual(assertions("streak",text.format("0")),[True])
        self.assertEqual(assertions("streak",text.format("False")),[False])
        self.assertEqual(assertions("streak",text.format("exec('raise RuntimeError')")),[])

    def test_mislabelled_assertion(self):
        text = '```python\ndef longest_run(values):\n    "Doc."\n    pass\nassert longest_run([5,3,3,3,4]) == 3 # ends at last\n```'
        seen = set()
        self.assertEqual(assertions("streak",text,coverage=seen),[True])
        self.assertNotIn("trailing",seen)
        self.assertEqual(assertions("streak",text.replace(",4]","]"),coverage=seen),[True])
        self.assertIn("trailing",seen)

    def test_cost_split(self):
        from pagemoe.gguf import checkpoint
        with tempfile.TemporaryDirectory() as d, patch("pagemoe.gguf.verify"), \
             patch("pathlib.Path.exists",return_value=True), \
             patch("pagemoe.gguf.time.monotonic",side_effect=[1,3,3,4]):
            cost = {}
            checkpoint(Path(d),"14B",True,None,False,durations=cost)
            self.assertEqual(cost,dict(shared_ms=2000,extra_ms=1000))

    def test_build_and_cpu(self):
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d)/"server"
            binary.write_bytes(b"old")
            with patch("platform.machine",return_value="arm64"), self.assertRaisesRegex(ValueError,"x86"):
                require_pair(binary)
            with patch("platform.machine",return_value="x86_64"), patch("platform.system",return_value="Linux"), \
                 patch("pathlib.Path.read_text",return_value="flags : avx2 f16c fma") as cpu:
                with self.assertRaisesRegex(ValueError,"metered"):
                    require_pair(binary)
                binary.write_bytes(b"PMPAIR %d")
                require_pair(binary)
                with self.assertRaisesRegex(ValueError,"rebuild"):
                    require_pair(binary,ledger=True)
                binary.write_bytes(b"PMPAIR %d PMLEDGER ")
                require_pair(binary,ledger=True)
                cpu.return_value += "\nflags : avx2"
                with self.assertRaisesRegex(ValueError,"F16C"):
                    require_pair(binary)
        self.assertEqual(flags(Path("."),"32B-Q2","stock1",4),flags(Path("."),"32B-Q2","pair",4))

    def test_route_and_fallback(self):
        parser=argparse.ArgumentParser()
        configure(parser)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            binary=root/"server"
            binary.write_bytes(b"test")
            binary.chmod(0o700)
            data=replay(self.rows)["route"]
            profile=remember(root,binary,"14B",2,"clinic",[],data)
            self.assertNotIn("token_ms",profile.read_text())
            self.assertEqual(recall(root,binary,"14B",2,"clinic")["mode"],"pair")
            self.assertIsNone(recall(root,binary,"14B",3,"clinic"))
            with self.assertRaises(ValueError):
                remember(root,binary,"14B",2,"revision",[],data)
            def run(mode="auto",fits=True,cached=True,free=10,task="clinic",limit=512):
                args=parser.parse_args(["--binary",str(binary),"--directory",d,"--size","14B","--threads","2",
                                        "--mode",mode,"--download","hi"]+(["--workload",task,"--tokens",str(limit)] if mode=="auto" else []))
                estimate=dict(fits_pair=fits,mode="pulse" if cached else "plain",
                              target_budget_bytes=2,with_draft_budget_bytes=5)
                with patch("pagemoe.gguf.require_pair") as check,patch("pagemoe.gguf.checkpoint",return_value=binary) as ck, \
                     patch("tokenizers.Tokenizer") as tok,patch("pagemoe.gguf.serve",return_value={}) as serve, \
                     patch("pagemoe.resources.memory_available",side_effect=[10,free]), \
                     patch("pagemoe.gguf_fit.estimate",return_value=estimate),redirect_stderr(StringIO()),redirect_stdout(StringIO()):
                    tok.from_file.return_value.encode.return_value.ids=[4]
                    ask(args)
                    self.assertEqual("-md" in serve.call_args.args[0],args.mode in ("pair","always","ledger"))
                    if args.mode in ("ledger","always"):
                        check.assert_called_once_with(binary,ledger=True)
                        self.assertEqual(serve.call_args.args[1],args.mode)
                        self.assertEqual(serve.call_args.args[0][1:],flags(root.resolve(),"14B","stock1",2))
                        self.assertFalse(serve.call_args.kwargs.get("public_trial"))
                    if not cached:
                        self.assertFalse(ck.call_args.args[2])
                    return args.mode
            self.assertEqual(run(),"pair")
            self.assertEqual(run(cached=False),"plain")
            self.assertEqual(run(fits=False),"plain")
            self.assertEqual(run(free=3),"plain")
            for mode in ("always","ledger"):
                record=remember(root,binary,"14B",2,"batches",[],dict(mode=mode,margin=.09))
                self.assertNotIn("token_ms",record.read_text())
                self.assertEqual(run(task="batches"),mode)
                self.assertEqual(run(task="batches",limit=127),"plain")
                self.assertEqual(run(task="batches",cached=False),"plain")
                self.assertEqual(run(task="batches",free=3),"plain")
                self.assertEqual(run(task="balances"),"plain")
                with self.assertRaises(ValueError):
                    remember(root,binary,"14B",2,"clinic",[],dict(mode=mode,margin=.09))
            for mode in ("pair","ledger","always"):
                self.assertEqual(run(mode),mode)
                with self.assertRaisesRegex(ValueError,"headroom"):
                    run(mode,fits=False)
                with self.assertRaisesRegex(ValueError,"fell"):
                    run(mode,free=3)
