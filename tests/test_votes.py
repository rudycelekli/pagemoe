import unittest
import json

import numpy as np
from pagemoe.votes import pack, unpack, classify, words
from research.vote_trial import blend, project, FIT, CAL
from research.vote_report import ROOT, analyze, generate, SOURCES


class VoteTests(unittest.TestCase):
    def test_codec_and_abstain(self):
        votes = {"green": (-10, 1, 3, 4), "gold": (0, -128, 1, 0)}
        buf = pack(votes)
        self.assertEqual(unpack(buf), votes)
        self.assertEqual(classify(votes, "green")["topic"], "Science/Technology")
        self.assertIsNone(classify(votes, "green gold")["topic"])
        self.assertIsNone(classify(votes, "no words")["topic"])
        for broken in [
            b"",
            b"PMV0" + buf[4:],
            buf[:-1],
            buf + b"X",
            b"PMV1\0\0",
            buf[:6] + b"\xff" + buf[7:],
        ]:
            with self.assertRaises(ValueError):
                unpack(broken)
        with self.assertRaises(ValueError):
            pack({"CAT": (1, 2, 3, 4)})

    def test_words(self):
        self.assertEqual(words("Hello, HELLO. 32 x aZ"), ["hello", "az"])
        self.assertEqual(words("red " * 32 + "blue"), ["red"])

    def test_input_isolation(self):
        rng = np.random.default_rng(7)
        rows = [rng.integers(0, 32, size=8).tolist() for _ in range(FIT + CAL + 16)]
        x = rng.normal(size=(32, 24)).astype("f")
        y = rng.integers(0, 4, size=len(rows))

        def learn(rows, y):
            votes, _ = project(x.copy(), rows, np.eye(4)[y[:FIT]] - 0.25, np.ones(32))
            return blend([votes, votes * 2], rows, y, np.arange(32) > 15)

        a, w = learn(rows, y)
        y[-16:] = (y[-16:] + 1) % 4
        rows[-16:] = [[0]] * 16
        b, z = learn(rows, y)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(w, z)

    def test_record(self):
        generate()
        d = json.loads((ROOT / "results/votes-hosted.json").read_bytes())
        d["js"]["predictions"][0] = (d["predictions"]["int8"][0] + 1) % 4
        with self.assertRaises(ValueError):
            analyze(d, SOURCES)
        d["js"]["predictions"] = d["predictions"]["int8"]
        d["predictions"]["words"].pop()
        with self.assertRaises(ValueError):
            analyze(d, SOURCES)
