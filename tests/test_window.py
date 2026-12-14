import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pagemoe.batch import batch
from pagemoe.window import WeightWindow
from research.memory import validate
from test_prefill import fixture, _cpu


def write(root, tensors):
    header, data = {}, bytearray()
    for key, a in tensors.items():
        packed = a.dtype == np.uint8
        shape = list(a.shape)
        if packed:
            shape[1] //= 4
        buf = a.tobytes() if packed else a.astype("<f2").tobytes()
        header[key] = dict(shape=shape, dtype="U32" if packed else "F16",
                           data_offsets=[len(data), len(data)+len(buf)])
        data += buf
    info = json.dumps(header).encode()
    raw = len(info).to_bytes(8, "little") + info + data
    (root / "model.safetensors").write_bytes(raw)
    return SimpleNamespace(arch="llama", weights=(len(raw), hashlib.sha256(raw).hexdigest()))


class WindowTests(unittest.TestCase):
    def test_no_partial_reads_or_invalid_indices(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / "model.safetensors"
            tensors = {"model.embed_tokens." + k: np.zeros((4, width), dtype)
                       for k, width, dtype in [("weight", 64, "u1"), ("scales", 1, "f"), ("biases", 1, "f")]}
            spec = write(root, tensors)
            for size in (0, -1, 1.5):
                with self.assertRaises(ValueError):
                    WeightWindow(root, spec, size)
            w = WeightWindow(root, spec, 1)
            try:
                for index in (-1, 4):
                    with self.assertRaises(ValueError):
                        w.embeddings([index])
                file.write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "short"):
                    w.embeddings([0])
            finally:
                w.close()
            with self.assertRaisesRegex(ValueError, "size"):
                WeightWindow(root, spec, 1)
            file.write_bytes(bytes(spec.weights[0]))
            with self.assertRaisesRegex(ValueError, "corrupt"):
                WeightWindow(root, spec, 1)

    @unittest.skipUnless(_cpu, "requires native extension")
    def test_split_matrix_tile_tail_and_repeated_embeddings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m = fixture()
            rng = np.random.default_rng(4)
            m.w["lm_head.weight"] = rng.integers(0, 256, (8261, 128), dtype="u1")
            m.w["lm_head.scales"] = np.full((8261, 2), 0.003, "<f2")
            m.w["lm_head.biases"] = np.full((8261, 2), -0.125, "<f2")
            x = rng.standard_normal((8, 128)).astype("f")
            expected = m.linear(x, "lm_head")
            prompts = ["ababababa", "ababababab", "aaaa", "ababababa"]
            baseline = batch(m, prompts, 7)
            spec = write(root, m.w)
            w = m.window = WeightWindow(root, spec, 1)
            m.w = w.vectors
            try:
                np.testing.assert_array_equal(expected, m.linear(x, "lm_head"))
                self.assertEqual(w.reads, 6)
                for tile in (0, 1, 8):
                    m.tile = tile
                    actual = batch(m, prompts, 7)
                    self.assertEqual([r["generated"] for r in baseline["responses"]],
                                     [r["generated"] for r in actual["responses"]])
                self.assertLessEqual(w.peak, 1 << 20)
                self.assertGreater(w.bytes_read, w.peak)
            finally:
                m.close()
            self.assertTrue(w.file.closed)

    def test_reject_broken_candidates(self):
        runs = [dict(window_mib=size, trials=[
            dict(prompt=i, input_ids=[9], ids=[i], token_ms=[10.0], stop="eos") for i in range(2)
        ], window=dict(peak_payload_bytes=2048, capacity_bytes=size << 20) if size else None)
                for size in (0, 8)]
        self.assertEqual(validate(runs, 1, 8), 2)
        for field, value in [("ids", [8]), ("input_ids", [0]), ("stop", "limit"), ("token_ms", []), ("token_ms", [-1.0])]:
            broken = copy.deepcopy(runs)
            broken[1]["trials"][0][field] = value
            with self.assertRaises(ValueError):
                validate(broken, 1, 8)
        runs[1]["window"]["peak_payload_bytes"] = 1 << 24
        with self.assertRaises(ValueError):
            validate(runs, 1, 8)


@unittest.skipUnless(_cpu, "requires native extension")
class LaneTests(unittest.TestCase):
    def test_reorder_prefix_duplicates_ragged_groups_and_eos(self):
        from pagemoe.batch import parallel_batch, verify
        from dataclasses import replace

        m = fixture()
        base = ["common abc", "x", "common a", "common abc", "common", "xyz", "y", "123456789", "xx"]
        first = batch(m, base, 6, False)
        stop = first["responses"][0]["generated"][0]
        m.spec = replace(m.spec, eos=(stop,))
        expected = batch(m, base, 6, False)
        self.assertFalse(expected["responses"][0]["generated"])
        self.assertTrue(any(r["generated"] for r in expected["responses"]))
        for width in range(2, 9):
            m.tile = width
            trial = parallel_batch(m, base, 6, width)
            verify(expected, trial)
            self.assertLessEqual(trial["kv_bytes"], width * expected["kv_bytes"])
        for lanes in (1, 9):
            with self.assertRaises(ValueError):
                parallel_batch(m, base, 6, lanes)

    def test_private_attention_spans_and_logits(self):
        m = fixture()
        prompts = [[1, 2, 3, 4], [4], [6, 1]]
        actual, expected, logits = [], [], []
        for sequence in prompts:
            cache = m.allocate(5)
            cache.fill(np.nan)
            for pos, token in enumerate(sequence):
                if pos == len(sequence)-1:
                    actual.append(cache.copy())
                scores = m.step(token, pos, cache, True)
            expected.append(cache)
            logits.append(scores)
        tokens = [seq[-1] for seq in prompts]
        positions = [len(seq)-1 for seq in prompts]
        scores = m.step_many(tokens, positions, actual)
        # As in the prompt tiling test, batch-shaped floating-point operations
        # can round differently across platforms. Decisions must match exactly.
        np.testing.assert_allclose(scores, logits, rtol=1e-5, atol=2e-6)
        np.testing.assert_array_equal(scores.argmax(axis=1), np.argmax(logits, axis=1))
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6, equal_nan=True)
        # Changing a different lane must have no numerical effect at all.
        rerun = m.step_many([tokens[0]+1, *tokens[1:]], positions, actual)
        np.testing.assert_array_equal(rerun[1:], scores[1:])
        self.assertFalse(np.array_equal(rerun[0], scores[0]))
        for invalid in ([0, 0, -1], [1, 5, 3], [0]):
            with self.assertRaises(ValueError):
                m.step_many(tokens, invalid, actual)
        with self.assertRaises(ValueError):
            m.step_many(tokens, positions, [actual[0]]*3)


class MemoryEvidenceTests(unittest.TestCase):
    def test_replay(self):
        from pagemoe.adapters import MODELS
        from research.memory import summary, PROMPTS, LIMIT

        docs = Path(__file__).resolve().parents[1] / "docs"
        data = json.loads((docs / "memory.json").read_text())
        self.assertEqual(data["prompts"], PROMPTS)
        self.assertEqual(data["limit"], LIMIT)
        self.assertEqual(data["reports"].keys(), {"smol", "qwen25", "coder", "qwen3", "deepseek"})
        for key, report in data["reports"].items():
            self.assertEqual(report["revision"], MODELS[key].revision)
            runs = report["runs"]
            self.assertEqual(report["paired_ids"], validate(runs, data["rounds"], data["window_mib"]))
            for name, size in (("mapped", 0), ("streamed", data["window_mib"])):
                for k, v in summary(runs, size).items():
                    self.assertAlmostEqual(report[name][k], v)

    def test_lane_evidence(self):
        from pagemoe.adapters import MODELS
        from research.lanes import LIMIT, PROMPTS

        docs = Path(__file__).resolve().parents[1] / "docs"
        data = json.loads((docs / "lanes.json").read_text())
        self.assertEqual(data["prompts"], PROMPTS)
        self.assertEqual(data["limit"], LIMIT)
        self.assertEqual(data["reports"].keys(), {"smol", "qwen25", "coder", "qwen3", "deepseek"})
        for key, report in data["reports"].items():
            spec = MODELS[key]
            self.assertEqual(report["revision"], spec.revision)
            lengths = [len(s)+LIMIT for s in report["inputs"]]
            self.assertEqual(len(lengths), 4)
            self.assertEqual(len(report["trials"]), 2)
            reference = report["trials"][0]["1"]["output"]
            self.assertEqual(len(reference), 4)
            self.assertTrue(all(0 < len(seq) <= LIMIT for seq in reference))
            for pair in report["trials"]:
                for mode, fn in (("1", max), ("4", sum)):
                    self.assertEqual(pair[mode]["output"], reference)
                    self.assertEqual(pair[mode]["kv_bytes"], fn(lengths) * spec.kv_bytes)
                    self.assertGreater(pair[mode]["ms"], 0)
                    self.assertGreater(pair[mode]["reads"], 0)
                    self.assertGreater(pair[mode]["payload_bytes"], 0)
