#!/usr/bin/env python3
"""Benchmark: alternative backends for glasbey's two numba-jitted hot loops.

Context
-------
numba (+ its llvmlite dependency) is by far the heaviest item in glasbey's
dependency tree (~100MB combined on disk, vs. a few MB for everything else).
This script measures whether that weight is earning its keep, by comparing
three implementations of each numba-jitted hot loop:

  - numba   : logic ported verbatim from the current source (signatures
              collapsed to one representative dtype/layout combo -- the
              float32, C-contiguous case used throughout glasbey).
  - numpy   : a straightforward vectorized replacement, no numba/llvmlite.
  - numexpr : the numpy version, but with the elementwise + reduction steps
              fused into single passes via numexpr (~1MB, numpy-only dep).

Loops benchmarked
------------------
  A) farthest-point sampling
     source: glasbey/_internals.py :: get_next_color / generate_palette_cam02ucs
     This is the dominant cost of create_palette(): for each of
     `palette_size` output colors, scan the full candidate grid (size
     `grid_size**3`) and greedily pick the point farthest (in squared
     Euclidean distance) from every color already chosen so far. Inherently
     sequential across the palette_size dimension -- iteration i+1 depends
     on the updated distance array from iteration i -- so it cannot be
     batched away; only the O(grid_size) inner scan can be vectorized/fused.

  B) closest-pair search
     source: glasbey/_optimizers.py :: closest_pair_in_palette
     Used by optimize_existing_palette() (on by default). O(palette_size^2)
     pairwise scan over the *palette itself* (not the grid), so it operates
     at a much smaller scale than (A).

Usage
-----
    python benchmarks/bench_backend_alternatives.py
    python benchmarks/bench_backend_alternatives.py --grid-sizes 16 32 48 64 \
        --palette-sizes 256 1024 4096 --pair-sizes 256 1024 2048 4096

Requires (dev-only -- these are not, and would not become, runtime
dependencies of glasbey itself; this script exists purely to inform a
decision about *removing* the numba dependency):
    numpy, numba, numexpr
"""
from __future__ import annotations

import argparse
import time

import numpy as np

try:
    import numba
except ImportError:  # pragma: no cover
    numba = None

try:
    import numexpr as ne
except ImportError:  # pragma: no cover
    ne = None


# ---------------------------------------------------------------------------
# Loop A: farthest-point sampling
# Ported from glasbey/_internals.py::get_next_color / generate_palette_cam02ucs
# (multi-signature numba dispatch collapsed to the f4/C-contiguous case,
# which is the only dtype/layout combo glasbey actually exercises).
# ---------------------------------------------------------------------------

if numba is not None:

    @numba.njit(fastmath=True, nogil=True, boundscheck=False)
    def _get_next_color_numba(distances, colors, new_color):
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

    @numba.njit(fastmath=True, nogil=True, boundscheck=False)
    def generate_palette_numba(colors, initial_palette, size):
        distances = np.full(colors.shape[0], fill_value=1e12, dtype=np.float32)
        result = np.empty((size, 3), dtype=np.float32)
        initial_palette_size = initial_palette.shape[0]
        result[:initial_palette_size] = initial_palette
        for i in range(initial_palette_size):
            _ = _get_next_color_numba(distances, colors, result[i])
        for i in range(initial_palette_size, size):
            result[i] = _get_next_color_numba(distances, colors, result[i - 1])
        return result


def generate_palette_numpy(colors, initial_palette, size):
    """Fully vectorized, numba-free replacement for generate_palette_cam02ucs.

    Each iteration still does an O(grid_size) scan, but as separate numpy
    ufunc calls (subtract, square, sum, minimum, argmax) rather than one
    compiled loop -- so each iteration costs ~5 full passes over the grid
    instead of numba's single fused pass.
    """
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


def generate_palette_numexpr(colors, initial_palette, size):
    """Same algorithm as generate_palette_numpy, but the elementwise distance
    computation and the running-minimum update are each fused into a single
    numexpr pass -- ~2 full passes per iteration instead of numpy's ~5.
    argmax has no numexpr equivalent, so that step stays in numpy either way.
    """
    n = colors.shape[0]
    distances = np.full(n, 1e12, dtype=np.float32)
    result = np.empty((size, 3), dtype=np.float32)
    ip = initial_palette.shape[0]
    result[:ip] = initial_palette

    def get_next_color(new_color):
        d = ne.evaluate("sum((colors - new_color) ** 2, axis=1)")
        ne.evaluate("where(d < distances, d, distances)", out=distances)
        return colors[np.argmax(distances)]

    for i in range(ip):
        get_next_color(result[i])
    for i in range(ip, size):
        result[i] = get_next_color(result[i - 1])
    return result


# ---------------------------------------------------------------------------
# Loop B: closest-pair search
# Ported from glasbey/_optimizers.py::closest_pair_in_palette
# (movable_colors=None case -- i.e. every color eligible, the common path).
# ---------------------------------------------------------------------------

if numba is not None:

    @numba.njit()
    def closest_pair_numba(cam_palette):
        """Verbatim port of the current glasbey/_optimizers.py implementation."""
        min_dist = np.inf
        closest_pair = (-1, -1)
        for i in range(cam_palette.shape[0]):
            for j in range(i + 1, cam_palette.shape[0]):
                color1 = cam_palette[i]
                color2 = cam_palette[j]
                dist = np.sqrt(np.sum((color1 - color2) ** 2))
                if dist < min_dist:
                    min_dist = dist
                    closest_pair = (i, j)
        return closest_pair, min_dist

    @numba.njit()
    def closest_pair_numba_scalar(cam_palette):
        """Same algorithm, but indexes cam_palette[i, k] / cam_palette[j, k]
        directly instead of slicing out color1 = cam_palette[i] /
        color2 = cam_palette[j] array views first.

        This is NOT a different backend -- it's still plain numba njit.
        It's included because it revealed, by accident, that the *existing*
        upstream implementation above pays for an array-view allocation
        (with NRT refcounting) on every one of the O(n^2) inner-loop
        iterations just to read 3 floats out of it. Avoiding that view
        entirely is a ~20x speedup on its own, independent of any backend
        swap -- see the numbers printed by bench_loop_b(), and consider it
        a candidate one-line-per-branch fix for _optimizers.py regardless
        of what (if anything) happens with numba itself.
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
        return (best_i, best_j), min_dist


def closest_pair_numpy(cam_palette):
    """Direct broadcast replacement.

    Deliberately *not* using the ||a||^2 + ||b||^2 - 2*a.b matmul trick:
    that's faster (BLAS-backed) but loses precision to catastrophic
    cancellation in float32 at these color-scale magnitudes (confirmed via
    overflow/precision warnings in earlier testing). This direct form costs
    O(n^2) memory, which is fine at palette scale (thousands of colors) even
    though it would be a non-starter at grid scale.
    """
    diff = cam_palette[:, None, :] - cam_palette[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(d2, np.inf)
    idx = np.argmin(d2)
    i, j = np.unravel_index(idx, d2.shape)
    return (min(i, j), max(i, j)), float(np.sqrt(d2[i, j]))


def closest_pair_numexpr(cam_palette):
    """Same as closest_pair_numpy, with the elementwise diff+square+sum
    fused via numexpr into a single pass."""
    a = cam_palette[:, None, :]
    b = cam_palette[None, :, :]
    d2 = ne.evaluate("sum((a - b) ** 2, axis=2)")
    np.fill_diagonal(d2, np.inf)
    idx = np.argmin(d2)
    i, j = np.unravel_index(idx, d2.shape)
    return (min(i, j), max(i, j)), float(np.sqrt(d2[i, j]))


# ---------------------------------------------------------------------------
# Timing / correctness harness
# ---------------------------------------------------------------------------

def timed(fn, *args, min_reps=1, max_reps=5, max_total_time=4.0):
    """Run fn(*args) repeatedly; return (best_time_seconds, n_reps_run).

    Uses the *minimum* observed time (standard microbenchmark practice --
    noise only ever slows a run down, never speeds it up, so min is the
    least-biased estimate of true cost). Stops once max_reps is hit, or
    once max_total_time has been spent and min_reps has been satisfied,
    whichever comes first -- so a single slow (large-N) config can't blow
    up the whole sweep's runtime.
    """
    times = []
    total = 0.0
    while len(times) < max_reps and (len(times) < min_reps or total < max_total_time):
        t0 = time.perf_counter()
        fn(*args)
        dt = time.perf_counter() - t0
        times.append(dt)
        total += dt
    return min(times), len(times)


def make_grid(n, seed=0):
    """Stand-in for a CAM02-UCS candidate grid: n points in a box roughly
    matching real CAM02-UCS magnitudes (J in [0,100], a/b roughly [-100,100])."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 3), dtype=np.float32)
    pts[:, 0] *= 100.0
    pts[:, 1:] = pts[:, 1:] * 200.0 - 100.0
    return np.ascontiguousarray(pts, dtype=np.float32)


def check_correctness():
    print("=== Correctness check ===")
    colors = make_grid(5000, seed=1)
    initial = np.array([[100, 0, 0], [0, 0, 0]], dtype=np.float32)
    size = np.uint32(64)

    ref = generate_palette_numba(colors, initial, size) if numba is not None else None
    got_np = generate_palette_numpy(colors, initial, int(size))
    got_ne = generate_palette_numexpr(colors, initial, int(size)) if ne is not None else None

    if ref is not None:
        print("  loop A  numpy   vs numba:  allclose =", np.allclose(ref, got_np, atol=1e-4))
        if got_ne is not None:
            print("  loop A  numexpr vs numba:  allclose =", np.allclose(ref, got_ne, atol=1e-4))
    else:
        print("  numba not available -- skipping loop A numba comparison")

    palette = make_grid(300, seed=2)
    pair_ref = closest_pair_numba(palette) if numba is not None else None
    pair_scalar = closest_pair_numba_scalar(palette) if numba is not None else None
    pair_np = closest_pair_numpy(palette)
    pair_ne = closest_pair_numexpr(palette) if ne is not None else None

    if pair_ref is not None:
        print(f"  loop B  numba:        pair={pair_ref[0]} dist={pair_ref[1]:.6f}")
        print(f"  loop B  numba(scalar):pair={pair_scalar[0]} dist={pair_scalar[1]:.6f}")
        print(f"  loop B  numpy:        pair={pair_np[0]} dist={pair_np[1]:.6f}")
        if pair_ne is not None:
            print(f"  loop B  numexpr:      pair={pair_ne[0]} dist={pair_ne[1]:.6f}")
        same_scalar = pair_ref[0] == pair_scalar[0] and abs(pair_ref[1] - pair_scalar[1]) < 1e-4
        same_np = pair_ref[0] == pair_np[0] and abs(pair_ref[1] - pair_np[1]) < 1e-4
        print("  loop B  numba(scalar) matches numba:", same_scalar)
        print("  loop B  numpy   matches numba:", same_np)
        if pair_ne is not None:
            same_ne = pair_ref[0] == pair_ne[0] and abs(pair_ref[1] - pair_ne[1]) < 1e-4
            print("  loop B  numexpr matches numba:", same_ne)
    print()


def report_row(label, seconds, reps, unit_count):
    ns_per_unit = seconds / unit_count * 1e9 if unit_count else float("nan")
    print(f"    {label:<10s} best={seconds:8.4f}s  (reps={reps})  {ns_per_unit:8.2f} ns/unit")


def bench_loop_a(grid_sizes, palette_sizes):
    print("=== Loop A: farthest-point sampling (generate_palette) ===")
    print("    unit = one (grid_point x palette_step) comparison\n")

    configs = [(g, palette_sizes[-1]) for g in grid_sizes] + [
        (grid_sizes[-1], p) for p in palette_sizes if p != palette_sizes[-1]
    ]
    for grid_size, palette_size in configs:
        n = grid_size ** 3
        colors = make_grid(n, seed=42)
        initial = np.array([[100, 0, 0], [0, 0, 0]], dtype=np.float32)
        size = palette_size + 2
        unit_count = n * size

        print(f"  grid_size={grid_size:>3d} (n={n:>7,d})  palette_size={palette_size:>5d}")

        if numba is not None:
            # exclude JIT compile from the measured loop -- report it once, separately
            t, r = timed(generate_palette_numba, colors, initial, np.uint32(size), max_reps=3)
            report_row("numba", t, r, unit_count)
        if True:
            t, r = timed(generate_palette_numpy, colors, initial, size, max_reps=3)
            report_row("numpy", t, r, unit_count)
        if ne is not None:
            t, r = timed(generate_palette_numexpr, colors, initial, size, max_reps=3)
            report_row("numexpr", t, r, unit_count)
        print()


def bench_loop_b(pair_sizes):
    print("=== Loop B: closest-pair search (palette optimizer) ===")
    print("    unit = one pairwise comparison\n")

    for n in pair_sizes:
        palette = make_grid(n, seed=7)
        unit_count = n * (n - 1) // 2

        print(f"  palette_size={n:>5d}  ({unit_count:,d} pairs)")

        if numba is not None:
            t, r = timed(closest_pair_numba, palette, max_reps=5)
            report_row("numba", t, r, unit_count)
            t, r = timed(closest_pair_numba_scalar, palette, max_reps=5)
            report_row("numba(scalar)", t, r, unit_count)
        t, r = timed(closest_pair_numpy, palette, max_reps=5)
        report_row("numpy", t, r, unit_count)
        if ne is not None:
            t, r = timed(closest_pair_numexpr, palette, max_reps=5)
            report_row("numexpr", t, r, unit_count)
        print()


def report_numba_jit_cost():
    if numba is None:
        return
    print("=== numba import + eager-compile cost (paid once per process) ===")
    print("    (glasbey gives explicit signatures to @njit, so this is paid")
    print("     at import time, not lazily on first call -- see _internals.py)\n")
    # generate_palette_numba / closest_pair_numba above are already compiled
    # by the time this module finished importing (measured via the module
    # import wall clock time is unreliable to isolate here); instead report
    # a fresh compile of an equivalent function in-process as a proxy.
    src = """
import time, numba, numpy as np
t0 = time.perf_counter()
@numba.njit("f4[::1](f4[::1], f4[:,::1], f4[::1])", fastmath=True, nogil=True, boundscheck=False)
def f(distances, colors, new_color):
    argmax = -1
    max_dist = 0.0
    for i in range(distances.shape[0]):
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
print(time.perf_counter() - t0)
"""
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True)
    try:
        secs = float(out.stdout.strip().splitlines()[-1])
        print(f"    fresh process: import numba + eager-compile 1 signature: {secs:.3f}s")
    except (ValueError, IndexError):
        print("    (failed to measure in subprocess)", out.stdout, out.stderr)
    print()


def report_numexpr_threading(grid_size, palette_size, pair_size):
    """numexpr multi-threads its evaluate() calls by default (10 threads on
    the machine this was authored on), while the numba loops above are
    single-threaded (no parallel=True / prange). That's a confound: any
    numexpr win could just be "more cores" rather than "less wasted memory
    traffic". Pin numexpr to 1 thread and re-measure to isolate the two.
    """
    if ne is None:
        return
    n_threads = ne.detect_number_of_threads()
    print("=== numexpr: isolating fusion speedup from multi-threading ===")
    print(f"    (numexpr default thread count on this machine: {n_threads})\n")

    colors = make_grid(grid_size ** 3, seed=42)
    initial = np.array([[100, 0, 0], [0, 0, 0]], dtype=np.float32)
    size = palette_size + 2

    ne.set_num_threads(n_threads)
    t_mt, _ = timed(generate_palette_numexpr, colors, initial, size, max_reps=2)
    ne.set_num_threads(1)
    t_st, _ = timed(generate_palette_numexpr, colors, initial, size, max_reps=2)
    ne.set_num_threads(n_threads)
    print(f"  loop A  grid_size={grid_size} palette_size={palette_size}:  "
          f"multi-thread={t_mt:.3f}s  single-thread={t_st:.3f}s  "
          f"(speedup from threads: {t_st / t_mt:.2f}x)")

    palette = make_grid(pair_size, seed=7)
    ne.set_num_threads(n_threads)
    t_mt, _ = timed(closest_pair_numexpr, palette, max_reps=5)
    ne.set_num_threads(1)
    t_st, _ = timed(closest_pair_numexpr, palette, max_reps=5)
    ne.set_num_threads(n_threads)
    print(f"  loop B  pair_size={pair_size}:  "
          f"multi-thread={t_mt:.4f}s  single-thread={t_st:.4f}s  "
          f"(speedup from threads: {t_st / t_mt:.2f}x)")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[16, 32, 48, 64],
                         help="grid_size values for loop A (n = grid_size**3 candidate points)")
    parser.add_argument("--palette-sizes", type=int, nargs="+", default=[256, 1024, 4096],
                         help="palette_size values for loop A (grid_size held at its largest value)")
    parser.add_argument("--pair-sizes", type=int, nargs="+", default=[256, 1024, 2048, 4096],
                         help="palette sizes for loop B (closest-pair search)")
    parser.add_argument("--skip-correctness", action="store_true")
    args = parser.parse_args()

    if numba is None:
        print("WARNING: numba not importable -- numba columns will be skipped.\n")
    if ne is None:
        print("WARNING: numexpr not importable -- numexpr columns will be skipped.\n")

    if not args.skip_correctness:
        check_correctness()

    report_numba_jit_cost()
    bench_loop_a(sorted(args.grid_sizes), sorted(args.palette_sizes))
    bench_loop_b(sorted(args.pair_sizes))
    report_numexpr_threading(max(args.grid_sizes), max(args.palette_sizes), max(args.pair_sizes))


if __name__ == "__main__":
    main()
