import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from research.sustained import MEMO, complete, flags, quality


class SustainedTests(unittest.TestCase):
    def test_frozen_answer_and_stopping_gate(self):
        row = dict(task="memo", ids=[1]*135, stop="eos",
                   output=MEMO.replace("Tuesday","Thursday").replace("blue","green"))
        self.assertTrue(quality(row)["eligible"])
        self.assertTrue(quality(row)["task_check"])
        for n in [1,127,513]:
            self.assertFalse(quality(dict(row, ids=[1]*n))["eligible"])
        self.assertFalse(quality(dict(row, ids=[1]*127+[151645]))["eligible"])
        self.assertFalse(quality(dict(row, stop="limit"))["eligible"])
        for text in (MEMO, row["output"][:-1], "Here is the memo. "+row["output"]):
            self.assertFalse(quality(dict(row, output=text))["task_check"])

    def test_python_never_executes(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"x"
            code = f"```python\nopen('{target}', 'w')\n```"
            self.assertFalse(quality(dict(task="code", ids=[1]*150, output=code, stop="eos"))["task_check"])
            self.assertFalse(target.exists())

    def test_same_weights_and_threads(self):
        for mode in ("stock5","adaptive","deferred","splice","ngram"):
            command = flags(Path("."), "32B", mode, 4)
            for flag, val in (("-t","4"), ("-tb","4"), ("-ngl","0"), ("-ngld","0"),
                              ("-m","Qwen3-32B-Q4_K_M.gguf"), ("-md","Qwen3-0.6B-Q8_0.gguf")):
                self.assertEqual(command[command.index(flag)+1], val)

    def test_malformed_response(self):
        import io
        for prompt_count, cache in ((2,0),(3,2)):
            event = {"stop":True,"tokens":[1],"content":"x",
                     "timings":{"prompt_n":prompt_count, "cache_n":cache,"predicted_n":1}}
            body = ("data: "+json.dumps(event)+"\n").encode()
            with patch("urllib.request.urlopen",return_value=io.BytesIO(body)):
                with self.assertRaises(ValueError):
                    complete("http://127.0.0.1", [1,2,3])

    def test_compiled_policy(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d)/"policy"
            subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror",
                            str(Path(__file__).with_name("test_policy.cpp")), "-o",str(exe)],check=True)
            subprocess.run([str(exe)], check=True, capture_output=True)
