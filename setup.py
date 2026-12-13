from setuptools import Extension, setup

setup(ext_modules=[Extension("pagemoe._cpu", ["pagemoe/cpu.c"], depends=["pagemoe/direct.h", "pagemoe/tile.h", "pagemoe/ans.h"], optional=True)])
