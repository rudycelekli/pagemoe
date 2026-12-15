"""Run the exact tiled reference beside the PageMoE specialization."""
import argparse
import subprocess
import tempfile
import urllib.request
import hashlib

from pair_check import ROOT, BASE, FILES
from install import tiled_source


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--compile-only",action="store_true")
    p.add_argument("--avx2-lab",action="store_true",help="compare hot Q2/Q4 slabs under AVX2 only")
    args=p.parse_args()
    files={"ggml-common.h":FILES["ggml-common.h"],
           "ggml-cpu/tiled/tiled-kernel.cpp":"1d311e25a1da81029ff3644505e1c63b5f65711ad44edb10ac20d1349f8ba5f1",
           "ggml-cpu/tiled/tiled-kernel.h":"0d729f5a6b4cd1584bd181fbc882e39f64fd41bf66ac1a9c009025d2b09ff23e",
           "ggml-cpu/tiled/tiled.cpp":"7e1a239f54f1081226049c18cce6e7f4bb5610b74641cb3978ea84c0fd3182bb"}
    with tempfile.TemporaryDirectory() as d:
        from pathlib import Path
        root=Path(d)
        for name,sha in files.items():
            with urllib.request.urlopen(BASE+name,timeout=45) as src:
                data=src.read(2<<20)
            if hashlib.sha256(data).hexdigest()!=sha:
                raise ValueError("unexpected upstream kernel")
            (root/Path(name).name).write_bytes(data)
        if "pm_window<" not in tiled_source(root/"tiled.cpp"):
            raise ValueError("tiled patch missing")
        (root/"ggml.h").write_text("#define GGML_UNUSED(x) (void)(x)\n")
        for flags in (["-mavx2","-mfma","-mf16c"],["-march=native"]):
            cmd=["c++","-std=c++17","-O3","-I.", "-I",str(ROOT),"tiled-kernel.cpp",str(ROOT/"stripe_check.cpp")]
            if args.avx2_lab and flags[0]=="-mavx2":
                cmd+=["-DPM_AVX2_LAB"]
            if args.compile_only:
                cmd+=["-arch","x86_64","-fsyntax-only"]
                if flags==["-march=native"]:
                    flags=["-march=icelake-server"]
            else:
                cmd+=["-o","check"]
            subprocess.run(cmd+flags,cwd=d,check=True)
            if not args.compile_only:
                subprocess.run(["./check"],cwd=d,check=True)


if __name__=="__main__":
    main()
