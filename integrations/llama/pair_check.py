"""Test PageMoE's pair dot against unmodified b13171 AVX2 functions."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/ggml-org/llama.cpp/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/"
FILES = {
    "ggml-common.h":"0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
    "ggml-cpu/arch/x86/quants.c":"f9ea484711512d9e04d30424593c532a9653af2168e54cdbd67bd1d568876cb6",
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",type=Path,help="directory with clean ggml-common.h and x86 quants.c")
    p.add_argument("--compile-only",action="store_true")
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        work=Path(work)
        for name,digest in FILES.items():
            short=Path(name).name
            if args.sources:
                data=(args.sources/short).read_bytes()
            else:
                with urllib.request.urlopen(BASE+name,timeout=45) as src:
                    data=src.read(2<<20)
            if hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError("wrong source hash")
            (work/short).write_bytes(data)
        source=(work/"quants.c").read_text()
        chunks=['''#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include <immintrin.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#define GGML_RESTRICT restrict
#define GGML_CPU_FP16_TO_FP32(x) _cvtsh_ss(x)
#define UNUSED(x) ((void)(x))
#define MM256_SET_M128I(a,b) _mm256_insertf128_si256(_mm256_castsi128_si256(b),a,1)
''']
        for name in ["static inline float hsum_float_8(", "static inline __m256i get_scale_shuffle_q3k(",
                     "static inline __m256i get_scale_shuffle_k4(", "static inline __m128i get_scale_shuffle(",
                     *(f"void ggml_vec_dot_q{k}_K_q8_K(" for k in (2,3,4,6))]:
            start=source.index(name)
            chunks.append(source[start:source.index("\n}",start)+2])
        (work/"test.c").write_text("\n".join(chunks)+'\n#include "pair.h"\n#include "pair_check.h"\n')
        for flags in (["-mavx2","-mfma","-mf16c"],["-march=native"]):
            if args.compile_only and flags[0]=="-march=native":
                break
            cmd=["cc","-std=gnu11","-O3","-I",str(ROOT),*flags,"test.c","-o","test"]
            if args.compile_only:
                cmd[1:1]=["-arch","x86_64","-c"]
            print("PAIRBUILD",flags,flush=True)
            subprocess.run(cmd,cwd=work,check=True)
            if not args.compile_only:
                subprocess.run(["./test"],cwd=work,check=True)


if __name__=="__main__":
    main()
