import copy
import io
import json
from hashlib import sha256
from pathlib import Path
import unittest

from research.adaptive_report import report, summarize
from research.chain_pack import Writer


class DeviceTests(unittest.TestCase):
    def test_group_limits_and_digest(self):
        file = io.BytesIO()
        writer = Writer(file, False, grouped=True)
        for key in ['x','x','x','y','y']:
            writer.put(key, bytes([len(writer.files)])*524288)
        writer.flush()
        self.assertEqual(list(writer.groups), ['0', str(3*524288)])
        for offset, (count, size, digest) in writer.groups.items():
            start = int(offset)
            self.assertEqual(count, 2)
            self.assertEqual(size, 1048576)
            self.assertEqual(digest, sha256(file.getvalue()[start:start+size]).hexdigest())

    def test_report(self):
        result = report()
        self.assertEqual(result, json.loads(Path('docs/adaptive-ergo.json').read_text()))
        self.assertTrue(all(result[k][h]['kernel'] > 0 for k in ['math','spanish'] for h in ['chrome','node']))
        self.assertFalse(result['story']['chrome']['changed'])
        self.assertEqual(result['compiler']['depth'], 8)

    def test_controller_evidence(self):
        data = json.loads(Path('results/adaptive-math.json').read_text())
        for field, val in [('bytes',0), ('packed',False), ('queue',False), ('ms',1e9)]:
            d = copy.deepcopy(data)
            r = next(r for r in d['trials']['chrome'] if r['method']=='auto')
            r['policy'][field] = val
            with self.assertRaises(ValueError):
                summarize(d, 'math')
        bad = copy.deepcopy(data)
        bad['trials']['chrome'][0]['checkpoints'][3]['hashes'][0]='0'*64
        with self.assertRaises(ValueError):
            summarize(bad, 'math')
        bad = copy.deepcopy(data)
        bad['trials']['node'].pop()
        with self.assertRaises(ValueError):
            summarize(bad, 'math')

    def test_no_transfer_leakage(self):
        data = json.loads(Path('results/adaptive-transfer.json').read_text())
        prior = {h:data['calibrate']['trials'][h][0]['policy']['choices'] for h in ['chrome','node']}
        prior['node']['queue']['pairs'][0][0] *= 1.01
        with self.assertRaises(ValueError):
            summarize(data['story'], 'story', prior)
