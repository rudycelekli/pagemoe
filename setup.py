import os
import sys

from setuptools import Extension, setup

openmp = sys.platform == "linux" and os.getenv("PAGEMOE_OPENMP") == "1"
flags = ["-fopenmp"] if openmp else []
setup(ext_modules=[
    Extension("pagemoe._cpu", ["pagemoe/cpu.c"],
              depends=["pagemoe/direct.h", "pagemoe/tile.h", "pagemoe/ans.h", "pagemoe/reader.h"],
              extra_compile_args=flags, extra_link_args=flags, optional=not openmp)
])
