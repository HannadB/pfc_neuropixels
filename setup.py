"""
Builds the compiled Radon transform used by fklab.radon (needed by functions/utilities.py
and fklab.replay).

Prebuilt binaries for Windows (Python 3.7) are included in fklab/radon/, so on Windows
this step is not needed. On Linux or macOS, run once from the repository root:

    python setup.py build_ext --inplace

This needs a C++17 compiler.
"""
import sys

import pybind11
from setuptools import Extension, setup

if sys.platform.startswith("win"):
    compile_args = ["/std:c++17", "/O2"]
else:
    compile_args = ["-std=c++17", "-O3"]

radon_ext = Extension(
    "fklab.radon.radonc",
    sources=["fklab/radon/src/pybind_radon.cpp", "fklab/radon/src/radon.cpp"],
    include_dirs=[pybind11.get_include()],
    language="c++",
    extra_compile_args=compile_args,
)

setup(
    name="pfc_neuropixels",
    version="1.0.0",
    ext_modules=[radon_ext],
    zip_safe=False,
)
