import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.window import WeightWindow
from test_prefill import _cpu, fixture
from test_window import write

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(getattr(_cpu, "MAX_READERS", 0), "requires native positional reads")
class ReadTests(unittest.TestCase):
    def test_unaligned_offsets_remainder_and_cursor(self):
        rng = np.random.default_rng(92)
        width = 128
        for rows, bits, fp16 in ((513, 4, False), (107, 4, True), (3, 8, True), (523, 8, True)):
            p = rng.integers(0, 256, (rows, width*bits//8), "u1")
            s = rng.integers(0x3800, 0x3a00, (rows, 2), "<u2")
            b = rng.integers(0xbc00, 0xbf00, (rows, 2), "<u2")
            with tempfile.TemporaryFile(buffering=0) as f:
                offsets = []
                for data in (p, s, b):
                    f.write(b"odd")
                    offsets.append(f.tell())
                    f.write(data.tobytes())
                f.seek(1)
                size = p.nbytes+s.nbytes+b.nbytes
                for tile in (0, 1, 3, 8, 9, 31, 64):
                    x = rng.standard_normal((tile or 1, width)).astype("f")
                    x[0, ::2] = 0
                    expected = _cpu.affine(x, p, s, b, False, bits, fp16, tile)
                    for n in sorted({1, min(8, _cpu.MAX_READERS), _cpu.MAX_READERS}):
                        buf = bytearray(size+16)
                        buf[size:] = b"x"*16
                        got = _cpu.read_affine(x, buf, f.fileno(), rows, *offsets, bits, fp16, tile, n)
                        self.assertEqual(got, expected)
                        self.assertEqual(buf[:size], p.tobytes()+s.tobytes()+b.tobytes())
                        self.assertEqual(buf[size:], b"x"*16)
                        self.assertEqual(f.tell(), 1)

    def test_range_failures(self):
        with tempfile.TemporaryFile(buffering=0) as f:
            f.write(bytes(36))
            args = [bytes(256), bytearray(36), f.fileno(), 1, 0, 32, 34, 4, True, 1, 1]
            for i, value in ((0,bytes(255)), (1,bytearray(35)), (2,-1), (3,0), (3,2**62),
                             (4,-1), (5,2**63-1), (6,-2), (7,2), (9,65), (10,0), (10,17)):
                bad = args.copy()
                bad[i] = value
                with self.assertRaises(ValueError):
                    _cpu.read_affine(*bad)
            overlapping = bytearray(256)
            with self.assertRaises(ValueError):
                _cpu.read_affine(overlapping, overlapping, *args[2:])
            f.truncate(35)
            with self.assertRaises(OSError):
                _cpu.read_affine(*args)

    def test_bounded_window_multi_tile_and_top1(self):
        m = fixture()
        rng = np.random.default_rng(888)
        m.w["lm_head.weight"] = rng.integers(0, 256, (8079, 128), dtype="u1")
        m.w["lm_head.scales"] = np.full((8079, 2), 0.016, "<f2")
        m.w["lm_head.biases"] = np.full((8079, 2), -1.8, "<f2")
        x = rng.standard_normal((4, 128)).astype("f")
        x[0] = 0
        expected = m.linear(x, "lm_head")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m.window = WeightWindow(root, write(root, m.w), 1)
            m.w = m.window.vectors
            m.parallel = True
            m.readers = min(8, _cpu.MAX_READERS)
            try:
                np.testing.assert_array_equal(m.linear(x, "lm_head"), expected)
                np.testing.assert_array_equal(m.linear(x, "lm_head", top1=True), expected.argmax(axis=1))
                self.assertEqual(m.window.reads, 6*(m.readers+1))
                self.assertEqual(m.window.bytes_read, 2*8079*136)
                self.assertLessEqual(m.window.peak, 1 << 20)
            finally:
                m.close()


class AdapterTests(unittest.TestCase):
    def test_qwen3_4b_reference(self):
        d = json.loads((ROOT / "results/qwen3-4b-reference.json").read_text())
        spec = MODELS["qwen3-4b"]
        self.assertEqual((d["model"], d["revision"]), (spec.name, spec.revision))
        self.assertEqual(len(d["results"]), 2)
        self.assertEqual(sum(len(r["tokens"]) for r in d["results"]), 9)
        for r in d["results"]:
            self.assertLess(r["max_logit_error"], 0.05)
            self.assertTrue(r["tokens"])


class ReaderEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = json.loads((ROOT / "docs/readers.json").read_text())

    def test_all_six(self):
        from pagemoe.readers import LIMIT, PROMPTS, recommend, summarize, validate

        self.assertEqual(self.study["prompts"], PROMPTS)
        self.assertEqual(self.study["limit"], LIMIT)
        self.assertFalse(self.study["lookup"])
        reports = self.study["reports"]
        self.assertEqual(set(reports), {"smol", "qwen25", "coder", "qwen3", "deepseek", "qwen3-4b"})
        wins = ids = 0
        for key, report in reports.items():
            self.assertEqual(report["revision"], MODELS[key].revision)
            self.assertEqual(report["name"], MODELS[key].name)
            ps = report["processes"]
            self.assertEqual(validate(ps), report["paired_ids"])
            ids += report["paired_ids"]
            for mode, readers in (("parallel", 8), ("standard", 0)):
                measured = summarize(ps, readers)
                self.assertEqual(measured.keys(), report[mode].keys())
                for field, value in measured.items():
                    # Floating-point summation can round differently across Python versions.
                    if field in ("total_ms", "decode_tps"):
                        self.assertAlmostEqual(value, report[mode][field], delta=1e-9)
                    else:
                        self.assertEqual(value, report[mode][field])
            self.assertGreater(report["parallel"]["read_calls"], report["standard"]["read_calls"])
            decision = recommend(ps)
            wins += decision["faster_pairs"]
            self.assertEqual(decision["readers"], 0 if key == "qwen3-4b" else 8)
        self.assertEqual((wins, ids), (23, 404))

    def test_corrupt_trials_are_never_recommended(self):
        from pagemoe.readers import recommend

        for field, bad in (("ids", [1]), ("output", "changed"), ("stop", "invalid"),
                           ("payload_bytes", 1), ("reads", 0), ("first_ms", 0),
                           ("total_ms", float("nan")), ("token_ms", [])):
            with self.subTest(field=field):
                ps = copy.deepcopy(self.study["reports"]["smol"]["processes"])
                ps[1]["runs"][0][field] = bad
                with self.assertRaises(ValueError):
                    recommend(ps)

    def test_late_first_token_blocks_an_overall_win(self):
        from pagemoe.readers import recommend

        ps = copy.deepcopy(self.study["reports"]["smol"]["processes"])
        for p in ps:
            for r in p["runs"]:
                first = 111 if p["readers"] else 100
                stamps = [first + i for i in range(len(r["ids"]))]
                r.update(token_ms=stamps, **timing(stamps, 150 if p["readers"] else 200))
        result = recommend(ps)
        self.assertEqual(result["faster_pairs"], 4)
        self.assertEqual(result["readers"], 0)
        self.assertEqual(len(result["reasons"]), 1)
