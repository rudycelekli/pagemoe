from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pagemoe.gguf import LOOKUP, checkpoint, flags, stream_reply


class AdapterTests(unittest.TestCase):
    def test_target_only(self):
        for mode in LOOKUP:
            cmd = flags(Path("."), "4B", mode, 2)
            self.assertNotIn("-md", cmd)
            self.assertIn("ngram-simple", cmd)
            self.assertEqual(cmd[-1], mode[6:] if mode.startswith("lookup") else {"device":"8","wide":"32"}.get(mode,"48"))

    def test_no_implicit_download(self):
        with tempfile.TemporaryDirectory() as d, patch("pagemoe.qwen.prepare") as fetch:
            with self.assertRaisesRegex(ValueError, "download"):
                checkpoint(Path(d), "4B", True, None, False)
            fetch.assert_not_called()

    def test_preflight_includes_draft(self):
        with tempfile.TemporaryDirectory() as d, patch("pagemoe.gguf.preflight", side_effect=ValueError) as check:
            with self.assertRaises(ValueError):
                checkpoint(Path(d), "4B", True, None, True)
            self.assertEqual(len(check.call_args.args[1].files), 3)

    def test_stream(self):
        event = dict(tokens=[1], content="a", stop=True, stop_type="eos",
                     timings=dict(prompt_n=2, predicted_n=1))
        data = ("data: "+json.dumps(event)+"\n").encode()
        pieces = []
        self.assertEqual(stream_reply(BytesIO(data), 2, 2, pieces.append)["stop"], "eos")
        self.assertEqual(pieces, ["a"])
        with patch("pagemoe.gguf.time.monotonic",return_value=19):
            stats = stream_reply(BytesIO(data), 2, 2, pieces.append, 12)
        self.assertEqual(stats["first_text_s"], 7)
        trace = dict(ids=[],token_ms=[])
        with patch("pagemoe.gguf.time.monotonic",return_value=17):
            stream_reply(BytesIO(data), 2, 2, pieces.append, 12, capture=trace)
        self.assertEqual(trace,dict(ids=[1],token_ms=[5000],server=event["timings"]))
        for body, size in ((b"",2),(data,1),(data*2,2)):
            with self.assertRaises(ValueError):
                stream_reply(BytesIO(body), size, 2, pieces.append)
