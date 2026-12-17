import unittest
from tools.check_release import validate


class ReleaseChecks(unittest.TestCase):
    def test_unreviewed(self):
        for path in (
            "notes.md",
            "docs/.env.test.json",
            "docs/Private/a.py",
            "results/weights/x.json",
            "tests/r.npy",
            "docs/a.gguf",
            "research/secret.zip",
            "docs/logs/output.md",
        ):
            with self.subTest(path=path):
                self.assertTrue(validate(path, b"ok", "100644"))

    def test_content(self):
        for payload in (
            b"\x00",
            b"\xff",
            b"ghp_" + b"z" * 36,
            b"/" + b"Users" + b"/sample/src",
            b"version https://git-lfs.github.com/spec/v1",
        ):
            self.assertTrue(validate("research/ok.py", payload, "100644"))
        self.assertTrue(validate("docs/a.wasm", b"invalid", "100755"))
        self.assertTrue(validate("docs/a.py", b"ok", "120000"))
        self.assertIsNone(validate("docs/a.wasm", b"\0asm\1\0\0\0", "100755"))
        self.assertIsNone(validate("research/ok.py", b"print(123)", "100644"))


class HistoricalPins(unittest.TestCase):
    def test_pins(self):
        from unittest.mock import patch
        from research.release_assets import historical_digest, PINS

        for path, (old, new) in PINS.items():
            self.assertNotEqual(old, new)
            self.assertEqual(historical_digest(path), old)
            with patch("pathlib.Path.read_bytes", return_value=b"changed"):
                with self.assertRaises(ValueError):
                    historical_digest(path)
