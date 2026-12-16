import copy
import io
import json
from pathlib import Path
import unittest

import numpy as np

from research.chain_pack import Writer, compact
from research.union_report import demand, live, report, summary


def load(name):
    return json.loads(Path(f'results/union-{name}.json').read_text())


class Union(unittest.TestCase):
    def test_remove_pairs_preserve_order(self):
        u = np.arange(32,dtype='u1')[:,None]*np.ones((32,4096),'u1')
        s = u[:,:256]
        d = np.full((8192,16),0x12,'u1')
        t = np.full((8192,1),127,'u1')
        active = np.zeros(32,bool)
        self.assertEqual(compact((u,s,d,t),active)[0], bytes(4))
        active[[0,15,31]] = True
        head, scales, cols = compact((u,s,d,t),active)
        self.assertEqual(int.from_bytes(head[:4],'little'), 1+2**15+2**31)
        self.assertEqual(head[10:], u[active].tobytes())
        self.assertEqual(scales.tobytes(), s[active].tobytes()+t.tobytes())
        self.assertEqual(cols, bytes([0x22])*4096 + bytes([0x11])*8192)
        original = Writer(io.BytesIO(), False, grouped=True)
        original.mirror = Writer(io.BytesIO(), False, grouped=True)
        original.put('1.e21', b'only original')
        original.put('1.feed_forward.expert_output_norm.scale21', b'both')
        self.assertEqual(original.mirror.f.getvalue(),b'both')

    def test_rebuild(self):
        self.assertEqual(report(), json.loads(Path('docs/union.json').read_text()))

    def test_reject_corruption(self):
        original = load('spanish')
        for key in ('hash', 'rank', 'wasm', 'bytes', 'incomplete', 'wrong_input'):
            d = copy.deepcopy(original)
            rows = d['trials']['chrome']
            forecast = next(r for r in rows if r['arm']=='forecast')
            if key=='hash':
                rows[0]['checkpoints'][-1]['hashes'][0]='0'*64
            elif key=='rank':
                forecast['stats']['predictions'][0]['rank'] += 1
            elif key=='incomplete':
                rows.pop()
            elif key=='wrong_input':
                d['ids'][1] += 1
            else:
                forecast['stats'][key] += 1
            with self.assertRaises(ValueError):
                summary(d, 'spanish')
        data = load('tile')
        data['experts'][0]['rows'][1]['hash'] = '0'*64
        with self.assertRaises(ValueError):
            live(data)
        data = load('demand')
        data['experts'][0]['stream']['rows'][0]['retained'] = 10 << 20
        with self.assertRaises(ValueError):
            demand(data,load('live'))
