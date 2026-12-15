from io import BytesIO,StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock,patch

from pagemoe.gguf import MODELS_GGUF,gguf_name
from pagemoe.resident import resident


class ResidentTests(unittest.TestCase):
    def test_terminal_and_pipe(self):
        from pagemoe.resident import _display,_summary
        stats=dict(index=2,reused=True,elapsed_to_id_s=1.23,elapsed_to_text_s=None,
                   elapsed_s=2.34,tokens=12,decode_tps=5.6,stop="limit")
        line=_summary(stats)
        for label in ("#2 reused","1.23 s","first text none","2.34 s","5.60 tokens/s","limit reached"):
            self.assertIn(label,line)
        piece="\x1b[2Jhello\r\x07\x9b\n\t🚲"
        for tty in (True,False):
            with patch("sys.stdout",StringIO()) as stream:
                stream.isatty=lambda:tty
                _display(piece)
                self.assertEqual(stream.getvalue(),"[2Jhello\n\t🚲" if tty else piece)

    def test_private_process(self):
        child=MagicMock()
        child.poll.return_value=None
        requests=[]
        class Connection:
            def __init__(self,path,timeout):
                self.path=path
            def request(self,method,endpoint,body=None,headers=None):
                if method=="POST":
                    requests.append((self.path,json.loads(body),headers["Authorization"]))
            def getresponse(self):
                stream=BytesIO(b'data: {"tokens":[42],"content":"ok","stop":true,"stop_type":"eos","timings":{"prompt_n":2,"cache_n":0,"predicted_n":1}}\n')
                stream.status=200
                return stream
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as d, patch("pagemoe.gguf.subprocess.Popen",return_value=child) as launch, \
             patch("pagemoe.gguf.LocalConnection",Connection),patch("tokenizers.Tokenizer") as tok, \
             patch("pagemoe.resident.checkpoint") as check:
            root=Path(d)
            target=root/gguf_name(MODELS_GGUF["14B"])
            target.touch()
            (root/"tokenizer.json").touch()
            tok.from_file.return_value.encode.side_effect=[MagicMock(ids=i) for i in ([1,2],[3,4])]
            pieces=[]
            with self.assertRaisesRegex(ValueError,"changed"):
                with resident(root/"server",root,"14B","plain",2,10) as ask:
                    a=ask("first",pieces.append)
                    b=ask("second",pieces.append)
                    target.write_bytes(b"new")
                    ask("third",pieces.append)
            check.assert_called_once()
            launch.assert_called_once()
            child.terminate.assert_called_once()
            self.assertEqual(pieces,["ok","ok"])
            self.assertEqual(a["index"],1)
            self.assertFalse(a["reused"])
            self.assertTrue(b["reused"])
            self.assertEqual(b["files_s"],0)
            self.assertEqual(b["setup_s"],0)
            self.assertEqual([r[1]["prompt"] for r in requests],[[1,2],[3,4]])
            self.assertFalse(any(r[1]["cache_prompt"] for r in requests))
            self.assertEqual(requests[0][0],requests[1][0])
            self.assertEqual(requests[0][2],requests[1][2])
            self.assertFalse(Path(requests[0][0]).parent.exists())

    def test_reject_before_launch(self):
        with tempfile.TemporaryDirectory() as d,patch("pagemoe.resident._server") as launch:
            root=Path(d)
            for mode in ("plain","unknown"):
                with self.assertRaises(ValueError):
                    with resident(root/"server",root,"14B",mode,2,10):
                        self.fail("unexpected launch")
            launch.assert_not_called()

    def test_empty_input_does_not_open_model(self):
        from pagemoe.resident import interactive
        args=MagicMock(prompt=None,mode="auto",workload=None,refresh_device=False,reserve_restart=False,profile_dir=None)
        with patch("sys.stdin",StringIO(" \n\n")),patch("pagemoe.resident.checkpoint") as check:
            interactive(args)
            check.assert_not_called()

    def test_pinned_ollama_blob_only(self):
        from pagemoe.resident import ollama_path,OLLAMA
        with tempfile.TemporaryDirectory() as directory,patch.dict("os.environ",OLLAMA_MODELS=directory):
            root=Path(directory)
            (root/"blobs").mkdir()
            with self.assertRaisesRegex(ValueError,"missing Ollama"):
                ollama_path()
            file=root/"blobs"/("sha256-"+OLLAMA[1])
            file.write_bytes(b"mismatch")
            self.assertEqual(ollama_path(),file.resolve())
            with patch("pagemoe.resident._server") as launch:
                with self.assertRaisesRegex(ValueError,"wrong size"):
                    with resident(root/"server",root,"4B","plain",2,5,ollama=True):
                        self.fail()
                with self.assertRaisesRegex(ValueError,"requires 4B"):
                    with resident(root/"server",root,"14B","plain",2,5,ollama=True):
                        self.fail()
                launch.assert_not_called()

    def test_model_prompt_format(self):
        from pagemoe.resident import OLLAMA
        with tempfile.TemporaryDirectory() as directory,patch.dict("os.environ",OLLAMA_MODELS=directory), \
             patch("pagemoe.resident._server") as launch,patch("tokenizers.Tokenizer") as tok, \
             patch("pagemoe.resident.verify") as verify:
            root=Path(directory)
            (root/"blobs").mkdir()
            blob=root/"blobs"/("sha256-"+OLLAMA[1])
            blob.touch()
            (root/"tokenizer.json").touch()
            tok.from_file.return_value.encode.return_value.ids=[22,35]
            launch.return_value.__enter__.return_value.return_value=dict(
                tokens=2,request_offset_s=.2,first_id_s=.4,first_text_s=.5)
            with resident(root/"server",root,"4B","plain",2,5,ollama=True,pipeline=True) as ask:
                ask("hello",lambda _:None)
            verify.assert_any_call(blob.resolve(),*OLLAMA,pipeline=True)
            self.assertIn(str(blob.resolve()),launch.call_args.args[0])
            tok.from_file.return_value.encode.assert_called_once_with(
                "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",add_special_tokens=False)
