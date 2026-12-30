"""Builds the C core next to the Python package. The library is loaded with ctypes, not imported by Python.

The default flags use -march=native, so a library built on one machine may not run on another. Set
SACCADE_CFLAGS to change them, for example SACCADE_CFLAGS="-O3 -ffast-math -fno-finite-math-only" for a build
that runs on any x86-64 machine.
"""
import os

from setuptools import Extension, setup

flags = os.environ.get("SACCADE_CFLAGS", "-O3 -march=native -ffast-math -fno-finite-math-only").split()
setup(
    ext_modules=[Extension("saccade_atlas._saccade_core", ["csrc/saccade_core.c"], extra_compile_args=flags, libraries=["m"])],
    package_dir={"": "src"},
)
