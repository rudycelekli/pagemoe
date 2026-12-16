import copy
import io
import json
from pathlib import Path
import struct
import unittest

import numpy as np

from research.chain_pack import Writer, bf16, compact, encode
from research.chain_report import report, summarize


class Chain(unittest.TestCase):
    def test_python_bf16_roundtrip(self):
        words = np.arange(65536, dtype='u2')
        buf = np.frombuffer(bf16(words), 'u1')
        n = len(words)
        ids = buf[15+n:15+n+n//2]
        codes = np.stack([ids & 15, ids >> 4], axis=1).ravel()
        exp = buf[codes].astype('u2')
        exp[codes == 15] = buf[15+n+n//2:]
        v = buf[15:15+n].astype('u2')
        restored = ((v & 128) << 8) | (v & 127) | (exp << 7)
        np.testing.assert_array_equal(restored, words)

    def test_literal_scales_and_sparse_columns(self):
        data = [np.zeros(s, 'u1') for s in [(32,4096), (32,256), (8192,16), (8192,1)]]
        self.assertEqual(compact(data)[0], bytes(4))
        data[2][:3, 0] = [0x13, 0x08, 0x0a]
        data[1][0, 0] = 52
        data[3][0, 0] = 78
        head, scales, cols = compact(data)
        self.assertEqual(struct.unpack('<IHH', head[:8]), (3, 1025, 1025))
        self.assertEqual(cols[0], 5)
        self.assertEqual(cols[1024], 0xa3)
        self.assertEqual(cols[1025], 1)
        self.assertEqual(cols[-1], 1)
        packed = encode(scales, np.arange(15))
        self.assertEqual(packed[0], 15)
        self.assertEqual(packed[len(scales)//2:], bytes([52, 78]))

    def test_raw_fallback(self):
        rng = np.random.default_rng(4)
        words = rng.integers(0, 65536, 262144, dtype='u2')
        output = io.BytesIO()
        writer = Writer(output, False)
        writer.matrix('example', words)
        self.assertEqual(output.getvalue(), words.tobytes())
        self.assertEqual(writer.files['example'][0][-1], 0)
        with self.assertRaises(ValueError):
            writer.put('bad', bytes(524289))

    def test_report(self):
        self.assertEqual(json.loads(Path('docs/chain.json').read_text()), report())

    def test_tamper(self):
        d = json.loads(Path('results/chain-repeat.json').read_text())
        for field, value in [('wasm', (3<<20)+1), ('scans', 1), ('bytes', 1)]:
            bad = copy.deepcopy(d)
            bad['trials']['node'][0]['stats'][field] = value
            with self.assertRaises(ValueError):
                summarize(bad, 'repeat')
        for field, value in [('hashes', ['1'*64]*5), ('routes', [[1]*8]*5)]:
            bad = copy.deepcopy(d)
            bad['trials']['chrome'][1]['checkpoints'][2][field] = value
            with self.assertRaises(ValueError):
                summarize(bad, 'repeat')
        for err in [1e-7, float('nan'), -0.01]:
            bad = copy.deepcopy(d)
            bad['nmse'][1][0] = err
            with self.assertRaises(ValueError):
                summarize(bad, 'repeat')
        d['trials']['node'].pop()
        with self.assertRaises(ValueError):
            summarize(d, 'repeat')
