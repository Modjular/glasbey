# AOT compilation prototype (`numba.pycc`)

Both of glasbey's numba-jitted hot loops (`get_next_color` /
`generate_palette_cam02ucs` in `_internals.py`, and `closest_pair_in_palette`
in `_optimizers.py`) are only ever called with one concrete dtype/layout —
float32, C-contiguous. `create_palette` always converts to that before
calling them. Since the shape of the computation is fixed, it doesn't need
numba's *runtime* JIT machinery at all: it can be compiled once, at build
time, via `numba.pycc.CC`, into a standalone native extension module (a
`.so`/`.pyd`) that has **zero** numba or llvmlite dependency at import/run
time.

## What was verified

1. `python kernels_src.py` compiles `glasbey_kernels_aot.cpython-*.so`
   (~326KB on macOS/arm64) from the two ported loops.
2. That `.so` was copied into a fresh virtualenv containing **only numpy**
   (`numba` and `llvmlite` confirmed not importable there) and imported and
   run successfully — see `verify_aot.py`.
3. Correctness: output matches a pure-numpy reference implementation
   (`np.allclose`, exact match on `closest_pair_in_palette`).
4. Performance in that clean venv, at `grid_size=64, palette_size=4096`:
   `generate_palette` ran in ~0.92s — matching numba JIT's ~0.93s
   (`../bench_backend_alternatives.py`) to within noise. This is expected:
   pycc and `@njit` both go through the same LLVM codegen, just ahead-of-time
   vs. just-in-time.

So performance-wise this is the best of both worlds versus the numexpr
route explored in `../bench_backend_alternatives.py`: no ~3.6x slowdown,
because it's the *same compiled code*, just compiled once at build time
instead of on every process start.

## The catch

`numba.pycc` has been "pending deprecation" since numba 0.57 (2023).
Per numba's own docs: *"A replacement for this functionality is being
developed... The `numba.pycc` module will not be removed until this
replacement functionality is able to provide similar utility."* As of numba
0.61.2 (current at time of writing) it still works, with only a
`NumbaPendingDeprecationWarning` on import — but numba upstream is not
committing to keep it, and there's no drop-in replacement documented yet.
That's the central risk of proposing this for a real PR: it's real,
measured, and working today, but rests on a module numba itself says not to
build long-term dependencies on.

## Practical implications if pursued for real

- numba + llvmlite become **build-time-only** dependencies (needed in CI to
  produce the compiled `.so`), not install-time dependencies for end users.
  A C compiler is also needed at build time (pycc shells out to one — clang
  here — to link the LLVM-generated object file with numba's small
  statically-linked NRT runtime support code).
- The compiled artifact is platform + architecture + CPython-ABI specific
  (`cpython-310-darwin` here), same as any compiled extension (e.g. one
  built with Cython). This repo's CI (`azure-pipelines.yml`) already builds
  per-platform wheels, so the infrastructure shape needed already exists —
  it would need a pycc compile step added to the build, and no longer needs
  to declare numba/llvmlite as install-time deps.
- One nice side effect of writing this prototype: it surfaced that the
  *existing* `closest_pair_in_palette` pays for avoidable per-iteration
  array-slice allocations, worth ~20x on its own — see the "loop B" section
  of `../README.md`. That's an independent, much lower-risk fix.

## Reproducing

```
python kernels_src.py          # builds glasbey_kernels_aot.cpython-*.so here
python verify_aot.py           # correctness + perf, using whatever env you're in

# to prove the runtime-independence claim specifically:
python -m venv /tmp/clean_venv --without-pip
# bootstrap pip into it, then:
/tmp/clean_venv/bin/pip install numpy --no-deps
cp glasbey_kernels_aot.cpython-*.so /tmp/clean_venv/lib/python*/site-packages/
/tmp/clean_venv/bin/python verify_aot.py   # numba/llvmlite report "not importable"
```

The compiled `.so` itself is not committed (it's a platform-specific build
artifact, like any compiled extension) — `kernels_src.py` regenerates it.
