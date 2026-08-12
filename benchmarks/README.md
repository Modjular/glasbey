# Backend benchmarks

`bench_backend_alternatives.py` measures whether the two numba-jitted hot
loops in palette generation (`_internals.py::get_next_color` /
`generate_palette_cam02ucs`, and `_optimizers.py::closest_pair_in_palette`)
could reasonably be implemented without numba, which together with llvmlite
accounts for the large majority of glasbey's install size.

Three implementations of each loop are compared for both correctness and
performance: `numba` (current), `numpy` (fully vectorized, no numba), and
`numexpr` (numpy with the elementwise/reduction steps fused into single
passes).

Run with defaults:

```
python bench_backend_alternatives.py
```

or with custom sweep points:

```
python bench_backend_alternatives.py --grid-sizes 16 32 48 64 \
    --palette-sizes 256 1024 4096 --pair-sizes 256 1024 2048 4096
```

Requires `numpy`, `numba`, and `numexpr` (dev-only; this does not propose
adding numexpr as a runtime dependency).

## Summary of results (Apple Silicon, 10 cores, numba 0.61.2, numexpr 2.14.1)

**Loop A (farthest-point sampling, the dominant cost of `create_palette`)**
is inherently sequential across `palette_size` (iteration *i+1* depends on
the distance array updated by iteration *i*), so only the O(grid_size) inner
scan can be vectorized — it can't be batched away entirely. At
`grid_size=64, palette_size=4096` (262,144 grid points):

| backend | time | vs numba |
|---|---|---|
| numba | 0.93s | 1x |
| numexpr | 3.4s | ~3.6x slower |
| numpy | 8.5s | ~9x slower |

Per-unit cost is essentially constant across scale for all three backends
(confirmed from grid_size=16 to 64, palette_size=256 to 4096), so this ratio
should hold at other palette sizes too.

**Loop B (closest-pair search in the optimizer)** operates on the palette
itself (thousands of points, not the grid). Initial numbers made numexpr
look like the clear winner here (beating both numba and numpy by ~3.5-4x),
but that turned out to be a red herring: the *existing* upstream numba
implementation (`closest_pair_numba` above, ported verbatim from
`_optimizers.py`) slices `color1 = cam_palette[i]` / `color2 = cam_palette[j]`
into array views before computing the distance, and does that on every one
of the O(n^2) inner-loop iterations. Each slice allocates a refcounted numba
array-view object. Rewriting the exact same algorithm to index
`cam_palette[i, k]` / `cam_palette[j, k]` directly instead (`numba(scalar)`
above) is ~20x faster *on its own*, no backend change involved, and beats
numexpr by ~6x. This looks like a legitimate, low-risk fix worth proposing
for `_optimizers.py::closest_pair_in_palette` regardless of anything else in
this file.

**Conclusion:** numexpr (~1MB installed, numpy as its only dependency) is
not a drop-in replacement that matches numba on the dominant loop (loop A),
but it recovers roughly 60% of numpy's gap to numba there. On loop B, once
the array-slicing overhead is fixed, numba wins outright and by a wide
margin — numexpr isn't needed there. Whether trading ~3.6x slower palette
generation for dropping numba + llvmlite (~100MB) in favor of numexpr
(~1MB) is worth it on loop A depends on how often `create_palette` runs on
a hot path vs. once at setup/cache time. See `aot_prototype/` for a
different way to close that gap entirely, without numexpr.
