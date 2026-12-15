import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from pagemoe.gguf import _pipeline, verify


class PipelineTests(unittest.TestCase):
    def test_boundaries_and_short_reads(self):
        class Short(BytesIO):
            def readinto(self, b):
                return super().readinto(memoryview(b)[:7])
        for n in (0,1,6,7,8,14,15,16,17,32,127,1025):
            data=bytes(i%251 for i in range(n))
            for cls in (BytesIO,Short):
                h=hashlib.sha256()
                _pipeline(cls(data),h,16)
                self.assertEqual(h.digest(),hashlib.sha256(data).digest())

    def test_read_overlaps_hash_and_errors_propagate(self):
        event=Event()
        class Reader(BytesIO):
            def readinto(self,b):
                if self.tell():
                    event.set()
                    raise OSError("read failure")
                return super().readinto(b)
        class Sink:
            def update(self,b):
                if not event.wait(2):
                    raise AssertionError("no overlapping read")
                if bytes(b)!=b"123":
                    raise AssertionError("buffer overwritten")
        with self.assertRaisesRegex(OSError,"read failure"):
            _pipeline(Reader(b"123456"),Sink(),3)

    def test_full_digest_and_corruption(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"test.gguf"
            h=hashlib.sha256()
            with path.open("wb") as f:
                for i in range(17):
                    block=bytes([i])*(1<<20)
                    f.write(block)
                    h.update(block)
            n=path.stat().st_size
            verify(path,n,h.hexdigest(),pipeline=True)
            with path.open("r+b") as f:
                f.seek(n-1)
                f.write(b"X")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                verify(path,n,h.hexdigest(),pipeline=True)
            with self.assertRaisesRegex(ValueError,"wrong size"):
                verify(path,n-1,h.hexdigest(),pipeline=True)
