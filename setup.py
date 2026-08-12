import os
import sys

from setuptools import setup

# Import _kernels_src.py directly (bypassing glasbey/__init__.py, which
# pulls in colorspacious/matplotlib/scikit-learn -- runtime deps that are
# deliberately *not* present in the isolated build environment used to
# build this package; only numba, needed to ahead-of-time compile the
# kernel, is).
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "glasbey"))
from _kernels_src import cc  # noqa: E402

_kernels_ext = cc.distutils_extension()
_kernels_ext.name = "glasbey._kernels"

if __name__ == "__main__":
    setup(ext_modules=[_kernels_ext])
