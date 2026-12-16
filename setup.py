import os
import sys

from setuptools import Extension, setup

openmp = sys.platform == "linux" and os.getenv("PAGEMOE_OPENMP") == "1"
flags = ["-fopenmp"] if openmp else []
# Linux Python distributions can supply different contraction and math flags.
# Keep native scalar and SSE sums in the same explicit order.
math_flags = ["-fno-fast-math", "-ffp-contract=off"] if sys.platform == "linux" else []
setup(ext_modules=[
    Extension("pagemoe._cpu", ["pagemoe/cpu.c"],
              depends=["pagemoe/union.h", "pagemoe/bf16.h", "pagemoe/direct.h", "pagemoe/tile.h", "pagemoe/ans.h", "pagemoe/reader.h"],
              extra_compile_args=flags+math_flags, extra_link_args=flags, optional=not openmp)
])
