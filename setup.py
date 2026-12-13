from setuptools import Extension, setup

setup(ext_modules=[Extension("pagemoe._cpu", ["pagemoe/cpu.c"], optional=True)])
