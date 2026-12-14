import argparse
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from pagemoe.device import prices, WIDE, TTL
from pagemoe.gguf import ask, configure
from pagemoe.routes import choose, recall, remember


class RouteTests(unittest.TestCase):
    def test_long_probe(self):
        trace=[]
        for i in range(36):
            w=WIDE[(i%7+2*(i//7))%7] if i<35 else 0
            trace.append([i+1,100+trace[-1][-1] if i else 0,w])
        self.assertEqual(prices(trace,wide=True),[100+x for x in WIDE])
        with self.assertRaises(ValueError):
            prices(trace)
        trace[-2][-1]=99
        with self.assertRaises(ValueError):
            prices(trace,wide=True)

    def test_require_repeated_margin(self):
        rows=[dict(task="code",size="14B",mode=m,repeat=i,total_ms=v[i],
                   eligible=True,correct=True,ids=[1],load_s=.01)
              for m,v in dict(plain=[90,90],device=[80,80],paced=[1,81],stock2=[1,1]).items()
              for i in (0,1)]
        self.assertEqual(choose(rows),dict(mode="device",margin=.10,saved_ms=10))
        rows[3]["load_s"]=.019
        self.assertEqual(choose(rows)["mode"],"paced")
        rows[5]["ids"]=[2]
        self.assertEqual(choose(rows)["mode"],"plain")
        rows[5]["ids"]=[1]
        for key in ("eligible","correct"):
            rows[0][key]=False
            self.assertEqual(choose(rows)["mode"],"plain")
            rows[0][key]=True
        with self.assertRaises(ValueError):
            choose(rows+rows[:1])

    def test_local_route(self):
        parser=argparse.ArgumentParser()
        configure(parser)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            binary=root/"server"
            binary.write_bytes(b"test")
            binary.chmod(0o700)
            def run(tokens,task="revision"):
                args=parser.parse_args(["--binary",str(binary),"--directory",d,
                      "--size","14B","--threads","2","--workload",task,
                      "--tokens",str(tokens),"private text"])
                with patch("pagemoe.gguf.checkpoint",return_value=binary) as ck, \
                     patch("tokenizers.Tokenizer") as tok, patch("pagemoe.gguf.serve",return_value={}) as serve, \
                     patch("pagemoe.resources.memory_available",return_value=64<<30), \
                     patch("pagemoe.gguf_fit.estimate",return_value=dict(mode="pulse",target_budget_bytes=1)), \
                     redirect_stderr(StringIO()),redirect_stdout(StringIO()):
                    tok.from_file.return_value.encode.return_value.ids=[4]
                    ask(args)
                    self.assertFalse(ck.call_args.args[2])
                    self.assertNotIn("-md",serve.call_args.args[0])
                    return args.mode
            self.assertEqual(run(512),"plain")
            for mode in ("paced","lookup24","device"):
                f=remember(root,binary,"14B",2,"revision",[100]*5,dict(mode=mode,margin=.12))
                self.assertEqual(run(512),mode)
                self.assertNotIn("private text",f.read_text())
                self.assertEqual(run(64),"plain")
                self.assertIsNone(recall(root,binary,"14B",2,"writing"))
            remember(root,binary,"14B",2,"letter",[100]*7,dict(mode="wide",margin=.20))
            self.assertEqual(run(512,"letter"),"wide")
            record=json.loads(f.read_text())
            for patch_data in (dict(mode="pulse"),dict(created=int(time.time())-TTL),
                               dict(prices_us=[True]*5),dict(margin=.01)):
                f.write_text(json.dumps(dict(record,**patch_data)))
                self.assertEqual(run(512),"plain")
