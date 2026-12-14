import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time
import unittest

from pagemoe.device import WIDTHS, TTL, identify, load, save, prices
from pagemoe.horizon import Horizon, proposal


class DeviceTests(unittest.TestCase):
    def test_schedule(self):
        trace=[]
        for i in range(26):
            w = WIDTHS[(i%5+2*(i//5))%5] if i<25 else 0
            trace.append([i+1,100+trace[-1][2] if i else 0,w])
        self.assertEqual(prices(trace),[100,101,102,104,108])
        for j in range(3):
            copy=[r[:] for r in trace]
            copy[7][j]=-1
            with self.assertRaises(ValueError):
                prices(copy)
        with self.assertRaises(ValueError):
            prices(trace[:-1])

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            binary=root/"server"
            binary.write_bytes(b"build A")
            key=identify(binary,"14B",2)
            now=int(time.time())
            data=dict(version=1,device=key,created=now,prices_us=[101,123,125,166,200])
            path=save(root,data)
            self.assertEqual(path.stat().st_mode&0o077,0)
            self.assertEqual(load(root,binary,"14B",2),data["prices_us"])
            self.assertIsNone(load(root,binary,"32B-Q2",2))
            self.assertIsNone(load(root,binary,"14B",1))
            for bad in ({"created":now-TTL},{"created":now+3600},{"prices_us":[True]*5},
                        {"device":"wrong"},{"version":2},{"prices_us":[1]*4},{"prices_us":[0]*5}):
                path.write_text(json.dumps(dict(data,**bad)))
                self.assertIsNone(load(root,binary,"14B",2))
            path.write_text("{")
            self.assertIsNone(load(root,binary,"14B",2))
            save(root,data)
            binary.write_bytes(b"build B")
            self.assertIsNone(load(root,binary,"14B",2))

    def test_correspondence(self):
        with tempfile.TemporaryDirectory() as d:
            exe=Path(d)/"run"
            subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror",
                            str(Path(__file__).with_name("device.cpp")),"-o",str(exe)],check=True)
            rng=random.Random(198)
            source=[rng.randrange(1,14) for _ in range(140)]
            output=source[:60]+source[10:40]+source[40:]+source+[151645]
            output[15]=60
            output[88:94]=[70,71,72,71,72,71]
            for prices_us,reserve in (([1000,1100,1200,1400,1800],False),
                                      ([1000,2050,3200,5200,9800],False),
                                      ([1000,1100,1200,1400,1800,2100,2400],False),
                                      ([1000,2200,2800,4100,4200,7700,9100],True)):
                clock=Horizon(prices_us,len(source),reserve=reserve)
                rows,issued=[],[]
                n=1
                while n<len(output):
                    h=source+output[:n]
                    remaining=len(output)-n-1
                    elapsed=rng.randrange(700,5000) if rows else 0
                    rows.append(" ".join(map(str,[elapsed,remaining,*h])))
                    draft=clock.advance(h,remaining,elapsed)
                    issued.append(draft)
                    for t in draft:
                        if t!=output[n]:
                            break
                        n+=1
                    n+=1
                    self.assertLessEqual(clock.spent,(n-1+4)*prices_us[0])
                env=dict(os.environ,PAGEMOE_POLICY="wide" if len(prices_us)==7 else "device",PAGEMOE_PRICES=",".join(map(str,prices_us)))
                env["PAGEMOE_RESERVE"]=str(int(reserve))
                result=subprocess.run([str(exe)],text=True,check=True,capture_output=True,
                                      input="\n".join([str(len(source)),*rows])+"\n",env=env)
                self.assertEqual([list(map(int,l.split())) for l in result.stdout.splitlines()],issued)
                self.assertEqual([list(map(int,l.split()[1:])) for l in result.stderr.splitlines()],clock.trace)
                if len(prices_us)==7 and not reserve:
                    self.assertIn(32,[r[-1] for r in clock.trace])
                if prices_us[1]==1100:
                    self.assertGreater(clock.hidden,50)
                    self.assertLess(len(rows),len(output)*.65)
                self.assertGreater(sum(clock.trials.values()),len(output))

    def test_price_and_label_interventions(self):
        source=list(range(50))
        def replay(prices,shadow=True):
            clock=Horizon(prices,50,shadow=shadow)
            for i in range(1,42):
                clock.advance(source+source[:i],8,0 if i==1 else prices[clock.last])
            return clock
        slow=replay([1000,3000,4000,6000,10000])
        self.assertTrue(all(not r[-1] for r in slow.trace))
        self.assertTrue(slow.hits)
        self.assertFalse(replay(slow.price,False).hits)
        self.assertTrue(any(r[-1]==8 for r in replay([1000,1100,1200,1400,1800]).trace))
        self.assertEqual(proposal([1,2,3,151645,6,1,2,3],5,(151645,))[1],[])
