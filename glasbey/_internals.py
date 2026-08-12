# MIT License
# Leland McInnes, Sergey Alexandrov

"""Re-exports of the ahead-of-time compiled hot-loop kernels.

These used to be defined here directly via `@numba.njit`. They're now
compiled once at build time (see `_kernels_src.py`, compiled into the
`glasbey._kernels` extension by `setup.py`), so importing this module no
longer pulls in numba or llvmlite at runtime. The public names and
behavior are unchanged -- this module is kept as the stable import path
used throughout the package (glasbey/_glasbey.py) and its tests.
"""
from ._kernels import (
    get_next_color,
    generate_palette_cam02ucs,
    generate_next_color_cam02ucs,
    two_space_get_next_color,
    generate_palette_cam02ucs_and_other,
    generate_next_color_cam02ucs_and_other,
)

__all__ = [
    "get_next_color",
    "generate_palette_cam02ucs",
    "generate_next_color_cam02ucs",
    "two_space_get_next_color",
    "generate_palette_cam02ucs_and_other",
    "generate_next_color_cam02ucs_and_other",
]
