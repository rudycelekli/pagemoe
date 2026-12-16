import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import redirect_stderr
import io

import numpy as np
from pagemoe.bridge import Expert, Int8, activate, augment, choose, coordinates, dispatch, fold, ridge
from pagemoe.portable import Family, Portable, Readout
from pagemoe.online import Online, shared_tile, main, bounded_reader
from pagemoe.stream import Budget
from research.foreign import e4m3, attention
from research.portable_trial import calibrate
from research.online_report import read, bridge, online, pair


class Translation(unittest.TestCase):
    def test_equivalence(self):
        rng = np.random.default_rng(42)

        def draw(m, n):
            return rng.normal(size=(m, n)).astype("f")

        a, b, z, up, down = draw(4, 13), draw(13, 3), draw(12, 4), draw(5, 13), draw(13, 5)
        for g in [None, draw(5, 13)]:
            x = z @ a
            explicit = activate(x @ up.T, None if g is None else x @ g.T) @ down.T @ b
            item = fold(a, b, up, down, g)
            np.testing.assert_allclose(item(z), explicit, atol=0.001, rtol=0.0001)
            self.assertLess(np.linalg.norm(item.pack()(z) - explicit) / np.linalg.norm(explicit), 0.05)
        with self.assertRaises(ValueError):
            fold(a, b, up, down.T)

    def test_center_and_recover(self):
        x = np.random.default_rng(6).normal(size=(48, 12)).astype("f")
        z = augment(x) @ coordinates(x, 5)
        np.testing.assert_allclose(z.T @ z / 48, np.eye(6), atol=1e-5)
        for f in (z, x.T):
            np.testing.assert_allclose(f @ ridge(f, f, 1e-7), f, atol=1e-5)
        with self.assertRaises(ValueError):
            coordinates(x * 0, 3)

    def test_routing(self):
        z = np.eye(3, dtype="f")
        ids, _ = choose(z, z[:, [1, 0, 2]], np.zeros(3))
        np.testing.assert_equal(ids, [1, 0, 2])
        bank = [Expert(z, z * (k + 1)) for k in range(3)]
        np.testing.assert_equal(dispatch(z, ids, bank), np.diag([2, 1, 3]))
        with self.assertRaises(ValueError):
            dispatch(z, -ids, bank)
        np.testing.assert_equal(z @ Int8.pack(z * 0), z * 0)
        with self.assertRaises(ValueError):
            Int8.pack(np.array([[np.nan]]))

    def test_fp8_and_causality(self):
        lut = e4m3()
        np.testing.assert_equal(
            lut[[0, 1, 8, 56, 126, 184, 254]], [0, 1 / 512, 1 / 64, 1, 448, -1, -448]
        )
        self.assertTrue(np.isnan(lut[[127, 255]]).all())
        rng = np.random.default_rng(9)
        q, k, r, v = [
            rng.normal(size=(2, h, d)).astype("f") for h, d in [(64, 192), (64, 128), (1, 64), (64, 128)]
        ]
        np.testing.assert_equal(attention(q, k, r, v)[0], v[0].ravel())

    def test_bank(self):
        rng = np.random.default_rng(3)

        def draw(m, n):
            return rng.normal(0, 0.05, (m, n)).astype("f")

        def weight(m, n):
            return Int8.pack(draw(m, n))

        families = []
        for w in (4096, 2048):
            e = Expert(weight(65, w), weight(w, 64), weight(65, w) if w == 2048 else None)
            families.append(Family(np.arange(4, dtype="i4"), draw(65, 4), np.zeros(4, "f"), [e] * 4))
        heads = [Readout(np.zeros(d, "f"), draw(d, 4)) for d in (8192, 64, 64)]
        x = draw(5, 8192)
        model = Portable(draw(8193, 65), families, heads, np.array([0.5, 0.25, 0.25], "f"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bank.npz"
            model.save(path)
            restored = Portable.load(path)
            base = restored.heads[0](x)
            skip, ids = restored.selective(x, 0)
            np.testing.assert_equal(skip, base)
            self.assertFalse(ids)
            all_rows, _ = restored.selective(x, 1e9)
            top = np.sort(base, axis=1)
            cutoff = float(np.median(top[:, -1] - top[:, -2]))
            mixed, routes = restored.selective(x, cutoff)
            mask = routes["kimi"] >= 0
            self.assertEqual(int(mask.sum()), 3)
            np.testing.assert_equal(mixed[~mask], base[~mask])
            np.testing.assert_allclose(mixed[mask], all_rows[mask], rtol=0.001, atol=0.0001)
            np.testing.assert_equal(restored.predict(x)[0], model.predict(x)[0])
            with self.assertRaises(FileExistsError):
                model.save(path)
            broken = Path(folder) / "bad.npz"
            np.savez(broken, weights=[0, 0, 1])
            with self.assertRaises(ValueError):
                Portable.load(broken)
        w = calibrate([draw(40, 4) for _ in range(3)], np.eye(4)[np.arange(40) % 4])
        self.assertAlmostEqual(float(w.sum()), 1, places=5)
        self.assertTrue((w >= 0).all())


class Materialization(unittest.TestCase):
    def test_local_cli_dense_block(self):
        import json
        from contextlib import redirect_stdout

        # Small deterministic BF16 shard with the real 64:8 attention layout.
        rng = np.random.default_rng(43)
        head = {}
        payload = bytearray()

        def add(name, shape):
            start = len(payload)
            v = rng.normal(0, 0.2, shape).astype("<f4")
            payload.extend((v.view("<u4") >> 16).astype("<u2").tobytes())
            head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, len(payload)]}

        add("tok_embeddings.weight", (4, 128))
        for name in [
            "attention_norm.weight",
            "post_attention_norm.weight",
            "post_attention_residual.scale",
            "ffn_norm.weight",
            "post_ffn_norm.weight",
            "post_ffn_residual.scale",
        ]:
            add("layers.0." + name, (128,))
        for key in ["q_norm", "k_norm"]:
            add("layers.0.attention." + key + ".weight", (2,))
        for key, shape in [
            ("attention.wqkv", (160, 128)),
            ("attention.wo", (128, 128)),
            ("feed_forward.up", (32, 128)),
            ("feed_forward.down", (128, 32)),
        ]:
            add("layers.0." + key + ".weight", shape)
        header = json.dumps(head).encode()
        with TemporaryDirectory() as folder, patch("urllib.request.urlopen") as fetch:
            root = Path(folder)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors").write_bytes(
                len(header).to_bytes(8, "little") + header + payload
            )
            result = io.StringIO()
            with redirect_stdout(result), redirect_stderr(io.StringIO()):
                main(["--root", folder, "--ids", "2", "1", "--depth", "1", "--verify"])
            record = json.loads(result.getvalue())
            self.assertTrue(record["verified"])
            self.assertEqual(record["positions"], 2)
            self.assertEqual(record["reservedBytes"], 0)
            fetch.assert_not_called()

    def test_no_false_savings(self):
        d = read("calls-margin")
        bridge(d, True, True)
        d["policy"]["requested"] = [False] * len(d["labels"])
        with self.assertRaises(ValueError):
            bridge(d, True, True)

    def test_skip(self):
        x = np.zeros((2, 8), "f")
        x[0, 0] = 1
        x[1, 5] = 2
        raw = (np.arange(32, dtype="f").view("u4") >> 16).astype("<u2").tobytes()
        reference, _ = shared_tile(raw, x, False)
        sparse, skipped = shared_tile(raw, x, True)
        np.testing.assert_equal(x @ sparse, x @ reference)
        self.assertEqual(skipped, 48)
        x[:, 1:4] = 1
        self.assertEqual(shared_tile(raw, x, True)[1], 0)

    def test_no_implicit_network(self):
        with patch("urllib.request.urlopen") as call:
            with self.assertRaises(ValueError):
                Online()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--fetch", "--ids", "2"])
            with self.assertRaises(ValueError):
                bounded_reader(Budget(10, 0))("https://example.invalid", 0, 11)
            for ids, d in [([], 1), ([2] * 513, 2), ([2], 33), ([-1], 1), ([True], 2)]:
                with self.assertRaises(ValueError):
                    Online(reader=call).forward(ids, d)
            call.assert_not_called()

    def test_detect_corruption(self):
        d = read("online-code")
        online(d, "code")
        d["steps"][1]["hashes"]["live"][3] = "0" * 64
        with self.assertRaises(ValueError):
            online(d, "code")
        d = read("online-french")
        d["steps"][2]["routes"]["ordered"][0].reverse()
        with self.assertRaises(ValueError):
            online(d, "french")
        d = read("hybrid-bridge")
        bridge(d, False)
        d["predictions"]["mixture"].pop()
        with self.assertRaises(ValueError):
            bridge(d, False)
        self.assertEqual(pair([1] * 5, [0] * 5, [1] * 5), dict(wins=5, losses=0, p=0.0625))
