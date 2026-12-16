import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pagemoe.__main__ import ergo_traffic
from pagemoe.common import CommonWeights, intervals
from pagemoe.engine import Ergo
from pagemoe.storage import Shard
from test_integration import checkpoint

try:
    from pagemoe import _cpu
except ImportError:
    _cpu = None


class ReadTests(unittest.TestCase):
    def test_minimum_against_enumeration(self):
        for n in range(8):
            for mask in itertools.product((False,True),repeat=n):
                need=[i for i,v in enumerate(mask) if v]
                for cap in (0,1,2,3,4):
                    spans=intervals(mask,cap)
                    self.assertTrue(all(any(a<=i<b for a,b in spans) for i in need))
                    self.assertTrue(not cap or len(spans)<=cap)
                    costs=[]
                    for k in range(min(cap or n,len(need))):
                        for cuts in itertools.combinations(range(1,len(need)),k):
                            costs.append(sum(need[b-1]-need[a]+1 for a,b in
                                             zip((0,*cuts),(*cuts,len(need)))))
                    self.assertEqual(sum(b-a for a,b in spans),min(costs,default=0))
        with self.assertRaises(ValueError):
            intervals([True],-1)

    def test_payload(self):
        self.assertEqual(ergo_traffic()["one_position_bytes"],1375929344+63*860325888+2**32+65536)

    @unittest.skipUnless(_cpu,"needs extension")
    def test_codec(self):
        for x in [np.arange(65536,dtype="<u2"),np.zeros(1,dtype="<u2"),
                  np.array([0,128,65535,0,32768,1,127]*291,dtype="<u2"),
                  np.arange(2**20,dtype="<u2")%2048]:
            raw=x.tobytes()
            blob=_cpu.pack_bf16(raw)
            self.assertLessEqual(len(blob),len(raw))
            expected=(x.astype("=u4")<<16).tobytes()
            self.assertEqual(_cpu.expand_bf16(blob,len(x)),expected)
            target=np.empty(len(x),dtype="u4")
            self.assertIsNone(_cpu.expand_bf16(blob,len(x),target))
            self.assertEqual(target.tobytes(),expected)
            with self.assertRaises(ValueError):
                _cpu.expand_bf16(blob,len(x),target[:-1])
            with self.assertRaises(TypeError):
                _cpu.expand_bf16(blob,len(x),expected)
        self.assertLess(len(blob),len(raw))
        for bad in [b'',b'1',bytes(2**21+2)]:
            with self.assertRaises(ValueError):
                _cpu.pack_bf16(bad)
        for bad in [blob[:-1],bytes([255])+blob[1:],blob+b'\xff'*4]:
            with self.assertRaises(ValueError):
                _cpu.expand_bf16(bad,len(x))

    @unittest.skipUnless(_cpu,"needs extension")
    def test_block_coverage(self):
        class Fake:
            base=0
            info={"matrix":{"data_offsets":[0,8<<20]}}
            def read(self,a,n):
                return b"\x80\x3f"*(n//2)
        f=Fake()
        for packed, covered in ((False,4),(True,6)):
            common=CommonWeights(5<<20,packed=packed)
            for i in range(3):
                arr=common.tile(f,"matrix",0,1024,4096)
                self.assertTrue((arr==1).all())
                self.assertEqual(common.covered,covered<<20)
                self.assertEqual(common.reused,i*(covered<<20))
                self.assertLessEqual(common.used,common.budget)
            with patch("pagemoe.resources.memory_available",return_value=0):
                common.refresh()
                self.assertFalse(common.blocks)
                self.assertEqual(common.used,0)

    def test_mask_union(self):
        class Fake:
            base=0
            info={"matrix":{"data_offsets":[0,256]}}
            def read(self,a,n):
                return b"\x80\x3f"*(n//2)
        x=np.zeros((2,16),dtype="f")
        for cap in (0,1,3):
            cache=CommonWeights(reads=cap)
            self.assertFalse(cache.tile(Fake(),"matrix",0,16,8,x*0).any())
            x[0,[0,7]]=1
            x[1,[9,13]]=2
            w=cache.tile(Fake(),"matrix",0,16,8,x)
            np.testing.assert_equal(x@w,x@np.ones_like(w))
            self.assertEqual(cache.requests,min(cap or 4,4))
            self.assertEqual(cache.payload+cache.skipped,512)
        x[0,2]=np.nan
        with self.assertRaises(ValueError):
            cache.tile(Fake(),"matrix",0,16,8,x)

    @unittest.skipUnless(_cpu,"needs extension")
    def test_sharded_generation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            checkpoint(root)
            path=root/"weights-1.safetensors"
            shard=Shard(path)
            header={}
            payload=bytearray()
            for name,info in shard.info.items():
                v=shard.get(name)
                dtype=info["dtype"]
                if v.ndim==2 and ("shared_" in name or "attention." in name):
                    v=(v.view("<u4")>>16).astype("<u2")
                    dtype="BF16"
                start=len(payload)
                payload.extend(v.tobytes())
                header[name]=dict(dtype=dtype,shape=v.shape,data_offsets=[start,len(payload)])
            head=json.dumps(header).encode()
            path.write_bytes(len(head).to_bytes(8,"little")+head+payload)
            reference=Ergo(root)
            self.addCleanup(reference.close)
            inputs=[[2,10],[4,5,7]]
            expected=reference.generate_many(inputs,7)
            for raw,cap in [(True,None),(False,0),(False,2)]:
                model=Ergo(root,common_mib=1,common_raw=raw,shared_reads=cap)
                self.addCleanup(model.close)
                with patch("pagemoe.resources.memory_available",return_value=4<<30):
                    self.assertEqual(model.generate_many(inputs,7),expected)
                    self.assertEqual(model.generate_many(inputs,7),expected)
                self.assertGreater(model.common.reused,0)
                if cap==0:
                    self.assertGreater(model.common.skipped,0)
