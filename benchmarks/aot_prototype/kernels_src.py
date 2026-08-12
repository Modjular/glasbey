"""Ahead-of-time (AOT) compile prototype for glasbey's two hot loops.

Both loops are used with exactly one dtype/layout combination in practice
(float32, C-contiguous -- glasbey always converts to this before calling
them; see the `.astype(np.float32, order="C")` calls throughout
`glasbey/_glasbey.py`). Because the kernel is effectively "set in stone" for
a single concrete signature, it doesn't need numba's runtime JIT machinery
at all: `numba.pycc.CC` can compile it once, at build time, to a standalone
native extension module (a plain .so/.pyd, importable like any C extension)
that carries no numba or llvmlite runtime dependency whatsoever.

This trades a *runtime* dependency (numba + llvmlite, ~100MB) for a
*build-time* dependency (numba + llvmlite + a C compiler, needed only in CI
when building wheels) plus one small platform/arch/CPython-version-specific
compiled artifact per wheel (~300KB here) -- the same shape of tradeoff any
project with a compiled extension (e.g. one built with Cython) already
accepts, and this repo's CI (azure-pipelines.yml) already builds
platform-specific wheels, so the infra for it already exists.

Caveat (see ../aot_prototype/README.md for the full writeup): numba.pycc is
"pending deprecation" as of numba 0.57 with, per numba's own docs, no
replacement yet available. It still works as of numba 0.61.2 (verified
here) but is not something numba upstream is committing to keep long-term.

Build:
    python kernels_src.py
    # -> glasbey_kernels_aot.cpython-{ver}-{platform}.so in this directory

Verify (ideally from a venv with numpy only -- no numba/llvmlite):
    python verify_aot.py
"""
from numba.pycc import CC
from numba import njit
import numpy as np

cc = CC("glasbey_kernels_aot")
cc.verbose = True


# --- internal helper -------------------------------------------------------
# Must stay a plain @njit function (not @cc.export) so it remains a normal
# numba-typed callable usable from the exported entry points below.
# @cc.export turns a function into an export-table entry rather than an
# ordinary callable, so exported functions can't call each other directly.
@njit(
    "f4[::1](f4[::1], f4[:,::1], f4[::1])",
    fastmath=True,
    boundscheck=False,
)
def get_next_color(distances, colors, new_color):
    """Port of glasbey/_internals.py::get_next_color."""
    argmax = -1
    max_dist = 0.0
    dim = distances.shape[0]
    for i in range(dim):
        d = 0.0
        for j in range(3):
            diff = colors[i, j] - new_color[j]
            d += diff * diff
        if d < distances[i]:
            distances[i] = d
        if distances[i] > max_dist:
            max_dist = distances[i]
            argmax = i
    return colors[argmax]


# --- public entry points (get a real C-level exported symbol) -------------
@cc.export("generate_palette", "f4[:,::1](f4[:,::1], f4[:,::1], i8)")
def generate_palette(colors, initial_palette, size):
    """Port of glasbey/_internals.py::generate_palette_cam02ucs."""
    distances = np.full(colors.shape[0], fill_value=1e12, dtype=np.float32)
    result = np.empty((size, 3), dtype=np.float32)
    initial_palette_size = initial_palette.shape[0]
    result[:initial_palette_size] = initial_palette
    for i in range(initial_palette_size):
        _ = get_next_color(distances, colors, result[i])
    for i in range(initial_palette_size, size):
        result[i] = get_next_color(distances, colors, result[i - 1])
    return result


@cc.export("closest_pair_in_palette", "Tuple((i8, i8, f4))(f4[:,::1])")
def closest_pair_in_palette(cam_palette):
    """Port of glasbey/_optimizers.py::closest_pair_in_palette
    (movable_colors=None case). Returns (i, j, min_dist) instead of
    ((i, j), min_dist) -- flat tuples keep the pycc signature string simple.
    """
    min_dist = np.float32(np.inf)
    best_i = -1
    best_j = -1
    for i in range(cam_palette.shape[0]):
        for j in range(i + 1, cam_palette.shape[0]):
            d = np.float32(0.0)
            for k in range(3):
                diff = cam_palette[i, k] - cam_palette[j, k]
                d += diff * diff
            dist = np.sqrt(d)
            if dist < min_dist:
                min_dist = dist
                best_i = i
                best_j = j
    return best_i, best_j, min_dist


if __name__ == "__main__":
    cc.compile()
    print("compiled OK")
