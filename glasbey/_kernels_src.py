# MIT License
# Leland McInnes, Sergey Alexandrov

"""Ahead-of-time compiled source for glasbey's hot loops.

This module is a *build-time only* artifact: `numba.pycc.CC` compiles it
once, when the package is built (see setup.py's `ext_modules`), into a
standalone native extension `glasbey._kernels`. That compiled module is
what the rest of the package imports at runtime (see `_internals.py` and
`_optimizers.py`) -- it carries no dependency on numba or llvmlite, only on
whatever C runtime support pycc statically links in.

Every one of these functions is only ever called, throughout this package,
with float32 C-contiguous arrays -- `create_palette` and friends always
convert to that via `.astype(np.float32, order="C")` before reaching these
loops (see glasbey/_glasbey.py). Because the shape of the computation is
fixed, each function below needs exactly one concrete signature, which is
what ahead-of-time compilation requires anyway.

Note on `@cc.export`: an AOT export entry point cannot call another export
entry point directly (it isn't compiled into an ordinary numba-callable,
just a registered export symbol -- attempting to do so fails to type-check
at compile time). Any hot loop that calls another one internally therefore
keeps a plain `@njit`-decorated "impl" function for internal use, with a
thin `@cc.export`-decorated wrapper exposing it under its public name for
callers outside this module (glasbey/_glasbey.py calls `get_next_color` and
`two_space_get_next_color` directly, not just the two `generate_palette_*`
entry points).

Note on `readonly` array types: the pre-AOT numba dispatch tables in
`_internals.py` declared some parameters as explicitly read-only, as one of
two equivalent dispatch signatures (the other used the plain mutable-array
shorthand). That distinction is a compiler optimization hint, not a
behavioral requirement -- every call site in this package always passes
freshly allocated, writable arrays (outputs of `.astype(...)` or grid
construction), so the plain (non-readonly) signatures below are sufficient
and were verified against the full test suite (see
glasbey/tests/test_internals.py, test_glasbey.py, test_optimizers behavior
exercised via create_palette/extend_palette's colorblind_safe and
optimize_palette code paths).
"""
import numba
from numba.pycc import CC
from numba import njit
import numpy as np

cc = CC("_kernels")
cc.verbose = True


# ---------------------------------------------------------------------------
# get_next_color / generate_palette_cam02ucs / generate_next_color_cam02ucs
# ---------------------------------------------------------------------------

@njit(
    "f4[::1](f4[::1], f4[:,::1], f4[::1])",
    locals={"diff": numba.float32, "d": numba.float32, "dim": numba.intp, "i": numba.uint32},
    fastmath=True,
    nogil=True,
    boundscheck=False,
)
def _get_next_color_impl(distances, colors, new_color):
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


@cc.export("get_next_color", "f4[::1](f4[::1], f4[:,::1], f4[::1])")
def get_next_color(distances, colors, new_color):
    """Port of _internals.py::get_next_color. Called directly from
    _glasbey.py (create_block_palette / extend_block_palette), not just
    internally, so it needs its own exported entry point."""
    return _get_next_color_impl(distances, colors, new_color)


@cc.export("generate_palette_cam02ucs", "f4[:,::1](f4[:,::1], f4[:,::1], i4)")
def generate_palette_cam02ucs(colors, initial_palette, size):
    """Port of _internals.py::generate_palette_cam02ucs."""
    distances = np.full(colors.shape[0], fill_value=1e12, dtype=np.float32)
    result = np.empty((size, 3), dtype=np.float32)
    initial_palette_size = np.uint16(initial_palette.shape[0])
    result[:initial_palette_size] = initial_palette

    for i in range(initial_palette_size):
        _ = _get_next_color_impl(distances, colors, result[i])

    for i in range(initial_palette_size, size):
        result[i] = _get_next_color_impl(distances, colors, result[i - 1])

    return result


@cc.export(
    "generate_next_color_cam02ucs",
    "f4[::1](f4[:,::1], f4[::1], f4[:,::1])",
)
def generate_next_color_cam02ucs(colors, current_distances, new_palette_block):
    """Port of _internals.py::generate_next_color_cam02ucs."""
    for i in range(new_palette_block.shape[0]):
        _ = _get_next_color_impl(current_distances, colors, new_palette_block[i])
    result = _get_next_color_impl(current_distances, colors, new_palette_block[0])
    return result


# ---------------------------------------------------------------------------
# two_space_get_next_color / generate_palette_cam02ucs_and_other /
# generate_next_color_cam02ucs_and_other
# ---------------------------------------------------------------------------

@njit(
    "UniTuple(f4[::1], 2)(f4[::1], f4[:,::1], f4[:,::1], f4[::1], f4[::1], f4)",
    locals={
        "diff": numba.float32,
        "d1": numba.float32,
        "d2": numba.float32,
        "d": numba.float32,
        "dim": numba.intp,
        "i": numba.uint32,
    },
    fastmath=True,
    nogil=True,
    boundscheck=False,
)
def _two_space_get_next_color_impl(
    distances, colors1, colors2, new_color1, new_color2, alpha
):
    argmax = -1
    max_dist = 0.0
    dim = distances.shape[0]
    for i in range(dim):
        d1 = 0.0
        if alpha > 0.0:
            for j in range(3):
                diff = colors1[i, j] - new_color1[j]
                d1 += diff * diff

        d2 = 0.0
        if alpha < 1.0:
            for j in range(colors2.shape[1]):
                diff = colors2[i, j] - new_color2[j]
                d2 += diff * diff

        d = alpha * d1 + (1.0 - alpha) * d2

        if d < distances[i]:
            distances[i] = d
        if distances[i] > max_dist:
            max_dist = distances[i]
            argmax = i

    return colors1[argmax], colors2[argmax]


@cc.export(
    "two_space_get_next_color",
    "UniTuple(f4[::1], 2)(f4[::1], f4[:,::1], f4[:,::1], f4[::1], f4[::1], f4)",
)
def two_space_get_next_color(distances, colors1, colors2, new_color1, new_color2, alpha):
    """Port of _internals.py::two_space_get_next_color. Called directly from
    _glasbey.py's colorblind-safe code paths, not just internally."""
    return _two_space_get_next_color_impl(
        distances, colors1, colors2, new_color1, new_color2, alpha
    )


@cc.export(
    "generate_palette_cam02ucs_and_other",
    "f4[:,::1](f4[:,::1], f4[:,::1], f4[:,::1], f4[:,::1], i4, f4)",
)
def generate_palette_cam02ucs_and_other(
    colors1, colors2, initial_palette1, initial_palette2, size, alpha
):
    """Port of _internals.py::generate_palette_cam02ucs_and_other."""
    distances = np.full(colors1.shape[0], fill_value=1e12, dtype=np.float32)
    result = np.empty((size, 3), dtype=np.float32)
    initial_palette_size = np.uint16(initial_palette1.shape[0])
    result[:initial_palette_size] = initial_palette1

    for i in range(initial_palette_size):
        _ = _two_space_get_next_color_impl(
            distances, colors1, colors2, result[i], initial_palette2[i], alpha
        )

    next_color_other_space = initial_palette2[-1]

    for i in range(initial_palette_size, size):
        result[i], next_color_other_space = _two_space_get_next_color_impl(
            distances, colors1, colors2, result[i - 1], next_color_other_space, alpha
        )

    return result


@cc.export(
    "generate_next_color_cam02ucs_and_other",
    "f4[::1](f4[:,::1], f4[:,::1], f4[::1], f4[:,::1], f4[:,::1], f4)",
)
def generate_next_color_cam02ucs_and_other(
    colors1, colors2, current_distances, new_palette_block1, new_palette_block2, alpha
):
    """Port of _internals.py::generate_next_color_cam02ucs_and_other."""
    for i in range(new_palette_block1.shape[0]):
        _ = _two_space_get_next_color_impl(
            current_distances,
            colors1,
            colors2,
            new_palette_block1[i],
            new_palette_block2[i],
            alpha,
        )

    result, _ = _two_space_get_next_color_impl(
        current_distances,
        colors1,
        colors2,
        new_palette_block1[0],
        new_palette_block2[0],
        alpha,
    )

    return result


# ---------------------------------------------------------------------------
# closest_pair_in_palette (glasbey/_optimizers.py)
# ---------------------------------------------------------------------------
# Two behavior-preserving fixes applied vs. the original numba source,
# both verified in benchmarks/bench_backend_alternatives.py and
# benchmarks/README.md:
#
#   1. Indexes cam_palette[i, k] / cam_palette[j, k] directly instead of
#      slicing color1 = cam_palette[i] / color2 = cam_palette[j] first.
#      The slice allocates a refcounted numba array-view object on every
#      one of the O(n^2) inner-loop iterations; avoiding it measured ~20x
#      faster for the identical algorithm, no AOT/backend change involved.
#
#   2. `movable_colors: Optional[List[int]]` becomes a required boolean
#      mask array (`movable_mask`, one entry per palette color). The
#      Python-level caller (_optimizers.py::optimize_existing_palette)
#      builds this mask once, up front. This sidesteps needing an
#      Optional/reflected-list AOT signature (awkward for a single fixed
#      export) and replaces an O(k) `i not in movable_colors` list
#      membership check with an O(1) array lookup -- `movable_mask` full of
#      True reproduces the original `movable_colors=None` (all movable)
#      behavior exactly, since the original skip condition requires BOTH
#      i and j to be non-movable.
@cc.export(
    "closest_pair_in_palette",
    "Tuple((i8, i8, f4))(f4[:,::1], b1[::1])",
)
def closest_pair_in_palette(cam_palette, movable_mask):
    min_dist = np.float32(np.inf)
    best_i = -1
    best_j = -1
    n = cam_palette.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if not movable_mask[i] and not movable_mask[j]:
                continue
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
