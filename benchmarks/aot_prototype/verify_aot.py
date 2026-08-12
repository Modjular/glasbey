"""Verify the AOT-compiled kernel (kernels_src.py) is correct and fast, using
*only* numpy -- deliberately does not import numba/llvmlite, to demonstrate
that the compiled .so has no runtime dependency on them.

Run this after `python kernels_src.py`, ideally from a virtualenv that only
has numpy installed (not numba/llvmlite), e.g.:

    python -m venv /tmp/clean_venv --without-pip
    <bootstrap pip, install numpy only>
    cp glasbey_kernels_aot*.so /tmp/clean_venv/lib/*/site-packages/
    /tmp/clean_venv/bin/python verify_aot.py
"""
import sys
import time

import numpy as np

print("=== runtime environment ===")
print("python:", sys.version.split()[0])
for mod in ("numba", "llvmlite"):
    try:
        __import__(mod)
        print(f"  {mod}: importable (NOT expected if testing runtime independence)")
    except ImportError:
        print(f"  {mod}: not importable (expected)")
print()

import glasbey_kernels_aot as aot  # noqa: E402  (import after the check above)


def generate_palette_numpy_reference(colors, initial_palette, size):
    """Pure-numpy reference, independent of both numba and the AOT module,
    for cross-checking correctness without relying on numba being present."""
    n = colors.shape[0]
    distances = np.full(n, 1e12, dtype=np.float32)
    result = np.empty((size, 3), dtype=np.float32)
    ip = initial_palette.shape[0]
    result[:ip] = initial_palette

    def get_next_color(new_color):
        d = np.sum((colors - new_color) ** 2, axis=1)
        np.minimum(distances, d, out=distances)
        return colors[np.argmax(distances)]

    for i in range(ip):
        get_next_color(result[i])
    for i in range(ip, size):
        result[i] = get_next_color(result[i - 1])
    return result


def closest_pair_numpy_reference(cam_palette):
    diff = cam_palette[:, None, :] - cam_palette[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(d2, np.inf)
    idx = np.argmin(d2)
    i, j = np.unravel_index(idx, d2.shape)
    return int(min(i, j)), int(max(i, j)), float(np.sqrt(d2[i, j]))


print("=== correctness ===")
colors = np.random.default_rng(0).random((5000, 3), dtype=np.float32) * 100
initial = np.array([[100, 0, 0], [0, 0, 0]], dtype=np.float32)
got = aot.generate_palette(colors, initial, 64)
ref = generate_palette_numpy_reference(colors, initial, 64)
print("generate_palette matches numpy reference:", np.allclose(got, ref, atol=1e-4))

palette = np.random.default_rng(1).random((300, 3), dtype=np.float32) * 100
got_pair = aot.closest_pair_in_palette(palette)
ref_pair = closest_pair_numpy_reference(palette)
print(f"closest_pair_in_palette: aot={got_pair}  numpy_ref={ref_pair}")
same = got_pair[:2] == ref_pair[:2] and abs(got_pair[2] - ref_pair[2]) < 1e-4
print("closest_pair_in_palette matches numpy reference:", same)
print()

print("=== performance (no JIT warmup needed -- already native code) ===")
grid_size, palette_size = 64, 4096
colors_big = np.random.default_rng(2).random((grid_size**3, 3), dtype=np.float32) * 100
t0 = time.perf_counter()
aot.generate_palette(colors_big, initial, palette_size + 2)
t1 = time.perf_counter()
print(f"generate_palette(grid_size={grid_size}, palette_size={palette_size}): {t1 - t0:.3f}s")
print("  (compare to numba njit: ~0.93s, plain numpy: ~8.5s -- see ../bench_backend_alternatives.py)")

big_palette = np.random.default_rng(3).random((4096, 3), dtype=np.float32) * 100
t0 = time.perf_counter()
aot.closest_pair_in_palette(big_palette)
t1 = time.perf_counter()
print(f"closest_pair_in_palette(n=4096): {t1 - t0:.3f}s")
print("  (compare to numba njit, scalar-indexed like this kernel: ~0.008s;")
print("   the array-slicing style used in the current upstream source is ~0.16s")
print("   for unrelated reasons -- see ../bench_backend_alternatives.py)")
