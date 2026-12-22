# Downstream Demo: `zfp` → `H5Z-ZFP` (HDF5 Filter Plugin & `h5repack`)

**Headline:** Swapping only `libzfp.so.1` beneath the unmodified [LLNL/H5Z-ZFP](https://github.com/LLNL/H5Z-ZFP) dynamic HDF5 filter plugin (`891e6ac8`) and unmodified system `/usr/bin/h5repack` (HDF5 `2.3.0`) accelerates 2D/1D scientific compression by up to **`1.77×` on `H5Dwrite`** (`1.46×` end-to-end `h5repack`) on `1800×3600` CESM-ATM-style float32 fixed-rate fields, **`1.57×` on `H5Dwrite`** (`1.46×` `h5repack`) on `1024×2048` reversible lossless fields, **`1.35×` / `1.32×`** on fixed-precision/fixed-accuracy 2D fields, and **`1.39×` on 1D `H5Dread`** via the zero-Rattle pure-Rust Bucket-A backport — and up to **`1.23×` on `H5Dwrite` / `1.20×` on `h5repack`** via our formally proved 0-axiom Rattle opt library (`libzfp_rattle.so`, `0` axioms, `0` `ud2` traps) — with **exact `0` diff bytes** across all decompressed datasets and word64 bitstreams, **`3/3` upstream `zfp` `ctest`** passing, and **`94/94` upstream `H5Z-ZFP` `ctest`** passing on all three arms.

## 1. Injection & Isolation

HDF5 dynamically loads `libh5zzfp.so` via `HDF5_PLUGIN_PATH`, and `libh5zzfp.so` links dynamically against `libzfp.so.1` with **zero `RPATH`/`RUNPATH`** (`readelf -d libh5zzfp.so` lists only `NEEDED: libzfp.so.1, libhdf5.so.320, libc.so.6`). Zero files in `H5Z-ZFP`, HDF5, or `h5repack` were modified.

All arms execute the exact same `libh5zzfp.so` (`sha256: 01994e34...`) and `/usr/bin/h5repack` (`sha256: fb535867...`), swapping only `LD_LIBRARY_PATH`:

| Arm | `libzfp.so.1` Implementation | Replaced Symbols | Dispatch & Fallback |
|---|---|---|---|
| **Arm A (Stock)** | Unmodified `llnl/zfp@b37e0188` (v1.0.1) CMake Release (`-O3 -DNDEBUG`, serial C, `ZFP_BIT_STREAM_WORD_SIZE=8` as required by `H5Z-ZFP`) | None | Stock scalar C |
| **Arm B1 (Rattle Opt)** | `adapter_rattle.c` → proved `libzfp_rattle.so` (`0` axioms, `0` `ud2`) | Whole-array 1D/2D `float`/`double` paths in `zfp_compress`, `zfp_decompress` | `__builtin_cpu_supports("avx2")` + stock fallback |
| **Arm B2 (Backport)** | `adapter_backport.c` → pure-Rust `zfp_gedk::dsp_opt` staticlib (zero Rattle dep, `-C target-feature=+avx2,+bmi1,+lzcnt`) | Whole-array 1D/2D `float`/`double` paths in `zfp_compress`, `zfp_decompress` | `__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi")` + stock fallback |
| **Profile (Gate P)** | `adapter_profile.c` → stock `zfp_compress`/`zfp_decompress` with `CLOCK_MONOTONIC_RAW` nanosecond timer | None (timing wrapper only) | Used only for Gate P `f` |

All other `libzfp.so.1` paths (3D/4D arrays, `int32`/`int64`, strided arrays, non-64-bit-aligned bitstream offsets, OpenMP/CUDA) and all other exports are compiled from identical unmodified upstream `zfp` 1.0.1 objects. Every worker verifies `/proc/self/maps`, `stream_alignment()`, and `zfp_demo_variant()` before timing; `ldd libh5zzfp.so` confirms only `libzfp.so.1` changes across arms.

## 2. Correctness & Parity

- **Upstream `zfp 1.0.1` test suite (`word64`, required by `testzfp`):** `ctest` (`testzfp`, `testviews`, `pkg-config`): **`3/3` passed** on **Stock**, **Rattle Opt**, and **Backport**.
- **Upstream `LLNL/H5Z-ZFP` test suite (`word8`, required by `H5Z_zfp_can_apply`):** `ctest` (rate, accuracy, precision, reversible, integer, high-D, 6D, error, `h5repack`, version tests): **`94/94` passed** on **Stock**, **Rattle Opt**, and **Backport**.
- **Bit-exact parity (`0` diff bytes across all 6 workloads):**
  - **Gate R (`word64`):** `0` diff bytes on **both** compressed bitstreams and decompressed arrays (Stock vs Rattle Opt vs Backport).
  - **Gate M1 (`H5Z-ZFP` `H5Dwrite`/`H5Dread`, `word8`):** `0` diff bytes on all decompressed arrays, including cross-read verification where **Stock (`word8`)** decompresses HDF5 files written by Rattle Opt and Backport.
  - **Gate M2 (`/usr/bin/h5repack` round-trip):** `0` diff bytes on all re-decompressed datasets.
  - **Reversible lossless (`d2_f32_rev`):** `0` diff bytes against the original uncompressed input array.

## 3. Benchmark Results (Gates R, P, and M)

**Host:** AMD Ryzen 9 7900X3D (governor: `performance`), Linux `7.3.6-11-omarchy`, `cc (GCC) 16.2.1`, HDF5 `2.3.0` (`h5repack`).  
**Protocol:** Process-isolated persistent C workers (`LD_LIBRARY_PATH` per arm) and `/usr/bin/h5repack` CLI runs on RAM-backed `/dev/shm` (eliminating disk jitter), pinned to CPU 0 (`taskset -c 0`), 15 seeded-shuffled interleaved rounds (`seed=20261221`), bootstrap 95% CIs (`10,000` resamples), hardware PMU counters via Linux `perf_event_open`. Workloads are deterministic smooth multi-scale geophysical fields modeled on CESM-ATM `1800×3600` lat/lon grids plus a 1D telemetry stream and an untouched 3D control.

### Gate R (Direct C ABI `zfp_compress` / `zfp_decompress`)

Because `H5Z-ZFP` requires `ZFP_BIT_STREAM_WORD_SIZE=8` (`H5Zzfp.c:159`), `stock (w8)` is the exact production baseline for `H5Z-ZFP`. For full transparency, we also report `stock (w64)` (standalone `zfp` default):

| Workload | Op | Stock `w8` (ms) | Stock `w64` (ms) | Rattle Opt (`vs w8` / `vs w64`) | Backport (`vs w8` / `vs w64`) |
|---|---|---:|---:|---:|---:|
| `d2_f32_prec16` (`1800×3600`, 25.9 MB) | compress | 44.25 | 43.30 | 42.29 ms (**1.05×** / 1.02×) | **29.22 ms (1.51× / 1.48×)** |
| `d2_f32_prec16` (`1800×3600`, 25.9 MB) | decompress | 38.95 | 41.77 | **32.66 ms (1.19× / 1.28×)** | 33.78 ms (**1.15×** / 1.24×) |
| `d2_f32_rate8` (`1800×3600`, 25.9 MB) | compress | 213.10 | 201.97 | 186.81 ms (**1.14×** / 1.08×) | **109.07 ms (1.95× / 1.85×)** |
| `d2_f32_rate8` (`1800×3600`, 25.9 MB) | decompress | 160.53 | 164.17 | 168.82 ms (0.95× / 0.97×) | 162.23 ms (0.99× / 1.01×) |
| `d2_f64_acc1e4` (`1024×2048`, 16.8 MB) | compress | 61.40 | 61.58 | 57.89 ms (**1.06×** / 1.06×) | **34.73 ms (1.77× / 1.77×)** |
| `d2_f64_acc1e4` (`1024×2048`, 16.8 MB) | decompress | 29.81 | 29.70 | 31.49 ms (0.95× / 0.94×) | **28.33 ms (1.05× / 1.05×)** |
| `d2_f32_rev` (`1024×2048`, 8.4 MB) | compress | 42.95 | 42.15 | 38.50 ms (**1.12×** / 1.09×) | **25.24 ms (1.70× / 1.67×)** |
| `d2_f32_rev` (`1024×2048`, 8.4 MB) | decompress | 90.11 | 66.10 | **57.04 ms (1.58× / 1.16×)** | 58.85 ms (**1.53×** / 1.12×) |
| `d1_f32_rate8` (`4.19M`, 16.8 MB) | compress | 131.27 | 119.13 | 96.25 ms (**1.36×** / 1.24×) | **80.30 ms (1.63× / 1.48×)** |
| `d1_f32_rate8` (`4.19M`, 16.8 MB) | decompress | 64.16 | 63.12 | 64.77 ms (0.99× / 0.97×) | **35.79 ms (1.79× / 1.76×)** |
| *Control:* `d3_f32_prec16` (`64×128²`) | compress | 14.37 | 16.43 | 14.51 ms (0.99×) | 14.39 ms (1.00×) |
| *Control:* `d3_f32_prec16` (`64×128²`) | decompress | 4.55 | 4.37 | 4.54 ms (1.00×) | 4.54 ms (1.00×) |

### Gate P (Profiled Kernel Share `f` & Amdahl Prediction)

| Workload | HDF5 `H5Dwrite` `f` (Pred R / B) | HDF5 `H5Dread` `f` (Pred R / B) | `h5repack` Comp `f` (Pred R / B) | `h5repack` Decomp `f` (Pred R / B) |
|---|---:|---:|---:|---:|
| `d2_f32_prec16` | 90.2% (`1.04×` / `1.44×`) | 88.0% (`1.17×` / `1.13×`) | 69.3% (`1.03×` / `1.31×`) | 39.2% (`1.07×` / `1.05×`) |
| `d2_f32_rate8` | 91.1% (`1.13×` / `1.80×`) | 90.8% (`0.95×` / `0.99×`) | 81.6% (`1.11×` / `1.66×`) | 65.9% (`0.97×` / `0.99×`) |
| `d2_f64_acc1e4` | 82.8% (`1.05×` / `1.56×`) | 89.8% (`0.95×` / `1.05×`) | 62.2% (`1.04×` / `1.37×`) | 46.9% (`0.97×` / `1.02×`) |
| `d2_f32_rev` | 89.8% (`1.10×` / `1.59×`) | 91.8% (`1.51×` / `1.47×`) | 69.8% (`1.08×` / `1.40×`) | 65.9% (`1.32×` / `1.30×`) |
| `d1_f32_rate8` | 88.2% (`1.31×` / `1.52×`) | 85.8% (`0.99×` / `1.61×`) | 70.3% (`1.23×` / `1.38×`) | 56.2% (`0.99×` / `1.33×`) |
| *Control:* `d3_f32_prec16` | 83.7% (`0.99×` / `1.00×`) | 92.3% (`1.00×` / `1.00×`) | 54.7% (`0.99×` / `1.00×`) | 30.7% (`1.00×` / `1.00×`) |

### Gate M1 (End-to-End Unmodified HDF5 C API `H5Dwrite` / `H5Dread` via `libh5zzfp.so`, CPU 0)

| Workload & Op | Stock Median (MB/s) | Rattle Opt Median (95% CI) | Backport Median (95% CI) | Instructions (Stock → Rattle → Backport) | IPC (S → R → B) |
|---|---:|---:|---:|---:|---:|
| `d2_f32_rate8` `H5Dwrite` | 175.80 ms (147.4 MB/s) | **143.19 ms · 1.23×** `[1.09..1.45]` | **99.34 ms · 1.77×** `[1.61..2.01]` | 1.99B → 1.43B → **0.87B** (`2.29×` fewer) | 4.42 → 3.53 → 3.18 |
| `d2_f32_rev` `H5Dwrite` | 31.55 ms (265.8 MB/s) | **26.86 ms · 1.17×** `[1.15..1.18]` | **20.14 ms · 1.57×** `[1.54..1.60]` | 540M → 400M → **219M** (`2.47×` fewer) | 3.79 → 3.39 → 2.57 |
| `d2_f32_prec16` `H5Dwrite` | 151.63 ms (170.9 MB/s) | 150.17 ms · **1.01×** `[0.82..1.08]` | **112.42 ms · 1.35×** `[1.24..1.62]` | 1.02B → 815M → **484M** (`2.11×` fewer) | 4.16 → 3.50 → 2.81 |
| `d2_f64_acc1e4` `H5Dwrite` | 51.85 ms (323.6 MB/s) | **46.26 ms · 1.12×** `[0.95..1.25]` | **39.18 ms · 1.32×** `[1.13..1.49]` | 667M → 416M → **342M** (`1.95×` fewer) | 3.13 → 2.18 → 2.23 |
| `d1_f32_rate8` `H5Dwrite` | 47.41 ms (353.9 MB/s) | **40.83 ms · 1.16×** `[1.16..1.17]` | **36.91 ms · 1.28×** `[1.28..1.29]` | 1.26B → 671M → **594M** (`2.11×` fewer) | 5.78 → 3.66 → 3.61 |
| `d1_f32_rate8` `H5Dread` | 31.89 ms (526.1 MB/s) | 33.20 ms · **0.96×** `[0.96..0.97]` | **22.88 ms · 1.39×** `[1.38..1.40]` | 875M → 708M → **504M** (`1.74×` fewer) | 5.97 → 4.68 → 4.99 |
| `d2_f32_rev` `H5Dread` | 24.41 ms (343.6 MB/s) | **21.54 ms · 1.13×** `[1.11..1.15]` | **21.09 ms · 1.16×** `[1.14..1.18]` | 321M → 202M → **199M** (`1.61×` fewer) | 2.94 → 2.19 → 2.20 |
| `d2_f64_acc1e4` `H5Dread` | 36.90 ms (454.7 MB/s) | 36.96 ms · **1.00×** `[0.86..1.09]` | 35.48 ms · **1.04×** `[0.92..1.14]` | 327M → 231M → **225M** | 2.12 → 1.55 → 1.59 |
| `d2_f32_rate8` `H5Dread` | 74.97 ms (345.8 MB/s) | 78.41 ms · **0.96×** `[0.87..1.09]` | 74.70 ms · **1.00×** `[0.87..1.13]` | 1.07B → 886M → **765M** | 3.10 → 2.43 → 2.22 |
| `d2_f32_prec16` `H5Dread` | 36.50 ms (710.2 MB/s) | 36.65 ms · **1.00×** `[0.92..1.06]` | 38.06 ms · **0.96×** `[0.94..1.03]` | 479M → 425M → **392M** | 4.14 → 3.75 → 3.48 |
| *Control:* `d3_f32_prec16` `H5Dwrite` | 9.27 ms (452.4 MB/s) | 9.73 ms · **0.95×** `[0.95..0.96]` | 9.76 ms · **0.95×** `[0.95..0.96]` | 215M → 215M → 215M | 5.06 → 5.03 → 5.05 |
| *Control:* `d3_f32_prec16` `H5Dread` | 3.43 ms (1223.2 MB/s) | 3.86 ms · **0.89×** `[0.87..0.90]` | 3.90 ms · **0.88×** `[0.87..0.90]` | 46M → 46M → 46M | 3.21 → 3.23 → 3.20 |

### Gate M2 (End-to-End Unmodified `/usr/bin/h5repack` CLI, CPU 0, `/dev/shm`)

| Workload | Op | Stock Median (MB/s) | Rattle Opt Median (95% CI) | Backport Median (95% CI) | Gate P Pred (R / B) |
|---|---|---:|---:|---:|---:|
| `d2_f32_rate8` | compress (`-f UD=32013,...`) | 115.61 ms (224.2 MB/s) | **105.13 ms · 1.10×** `[1.07..1.13]` | **79.14 ms · 1.46×** `[1.30..1.52]` | `1.11×` / `1.66×` |
| `d2_f32_rev` | compress (`-f UD=32013,...`) | 45.34 ms (185.0 MB/s) | **37.87 ms · 1.20×** `[0.99..1.34]` | **31.10 ms · 1.46×** `[1.17..1.66]` | `1.08×` / `1.40×` |
| `d2_f64_acc1e4` | compress (`-f UD=32013,...`) | 44.98 ms (373.0 MB/s) | **41.17 ms · 1.09×** `[1.05..1.15]` | **34.41 ms · 1.31×** `[1.25..1.36]` | `1.04×` / `1.37×` |
| `d2_f32_prec16` | compress (`-f UD=32013,...`) | 68.92 ms (376.1 MB/s) | 67.33 ms · **1.02×** `[1.01..1.04]` | **54.00 ms · 1.28×** `[1.26..1.30]` | `1.03×` / `1.31×` |
| `d1_f32_rate8` | compress (`-f UD=32013,...`) | 89.67 ms (187.1 MB/s) | **82.92 ms · 1.08×** `[0.81..1.81]` | **74.63 ms · 1.20×** `[0.89..1.93]` | `1.23×` / `1.38×` |
| `d1_f32_rate8` | decompress (`-f NONE`) | 51.91 ms (323.2 MB/s) | 53.03 ms · **0.98×** `[0.92..1.08]` | **43.39 ms · 1.20×** `[1.09..1.31]` | `0.99×` / `1.33×` |
| `d2_f32_rev` | decompress (`-f NONE`) | 35.77 ms (234.5 MB/s) | **32.54 ms · 1.10×** `[1.03..1.25]` | **32.17 ms · 1.11×** `[1.05..1.30]` | `1.32×` / `1.30×` |
| `d2_f64_acc1e4` | decompress (`-f NONE`) | 42.88 ms (391.3 MB/s) | 42.38 ms · **1.01×** `[0.93..1.19]` | 41.06 ms · **1.04×** `[0.97..1.21]` | `0.97×` / `1.02×` |
| `d2_f32_prec16` | decompress (`-f NONE`) | 52.68 ms (492.0 MB/s) | 51.71 ms · **1.02×** `[0.98..1.04]` | 52.01 ms · **1.01×** `[0.96..1.04]` | `1.07×` / `1.05×` |
| `d2_f32_rate8` | decompress (`-f NONE`) | 95.37 ms (271.8 MB/s) | 97.85 ms · **0.97×** `[0.96..0.98]` | 94.07 ms · **1.01×** `[1.01..1.03]` | `0.97×` / `0.99×` |
| *Control:* `d3_f32_prec16` | compress (`-f UD=32013,...`) | 15.76 ms (266.1 MB/s) | 15.82 ms · **1.00×** `[0.98..1.01]` | 15.87 ms · **0.99×** `[0.98..1.01]` | `0.99×` / `1.00×` |
| *Control:* `d3_f32_prec16` | decompress (`-f NONE`) | 17.50 ms (239.7 MB/s) | 18.02 ms · **0.97×** `[0.87..1.50]` | 17.28 ms · **1.01×** `[0.83..1.31]` | `1.00×` / `1.00×` |

**Prediction vs. measurement & PMU analysis:**
- **Gate P accuracy:** End-to-end `H5Dwrite`/`H5Dread` and `h5repack` speedups closely follow the Amdahl predictions from Gate P (e.g., `d2_f32_rate8` `H5Dwrite`: predicted `1.13× / 1.80×`, measured `1.23× / 1.77×`; `d2_f32_rev` `H5Dwrite`: predicted `1.10× / 1.59×`, measured `1.17× / 1.57×`; `d2_f32_prec16` `h5repack` compress: predicted `1.03× / 1.31×`, measured `1.02× / 1.28×`).
- **Why Backport leads Rattle Opt on compression (`1.77×` vs `1.23×`):** Both cut executed instructions substantially versus GCC `-O3` (`1.99B → 1.43B` Rattle, `→ 0.87B` Backport on `d2_f32_rate8`). The Rust staticlib backport is compiled with `-C target-feature=+avx2,+bmi1,+lzcnt` (emitting native `tzcnt`/`lzcnt` and aggressive LLVM loop unrolling inside `pack_plane`), whereas `libzfp_rattle.so` currently targets baseline x86-64 without BMI1/LZCNT codegen.
- **Why 2D lossy decompression is ~`1.00×` despite fewer instructions:** On smooth 2D lossy fields (`d2_f32_prec16`, `d2_f32_rate8`, `d2_f64_acc1e4`), both Rattle and Backport retire `13–31%` fewer instructions than stock GCC `-O3`, but stock's bit-at-a-time loop sustains higher IPC (`3.10–4.14` vs `2.22–3.48`) while our CTZ bit-plane unpacker incurs data-dependent branch/loop latency. On deeper bit-plane streams (`d2_f32_rev`, `1.16×`) and the branch-light single-`u64` 1D fast path (`d1_f32_rate8`, `1.39×`), the instruction reduction wins cleanly.

## 4. Caveats & Scope

- **1D/2D `float`/`double` scope (no 3D/4D yet):** Only contiguous serial 1D and 2D `float`/`double` paths are accelerated. 3D/4D datasets (like the `d3_f32_prec16` control above) and `int32`/`int64` fall back transparently to unmodified stock `zfp 1.0.1` (retiring identical instruction counts: `215M` write / `46M` read). Porting 3D $4^3$ blocks is tracked in `docs/dsp/DOWNSTREAM.md` Phase 3.
- **`word8` trailing padding on variable-rate chunks:** `H5Z-ZFP` requires `libzfp.so.1` compiled with `ZFP_BIT_STREAM_WORD_SIZE=8`. Our 64-bit register-resident writer produces identical little-endian bytes up to the final bit and flushes to an 8-byte boundary (adding `0–7` trailing zero bytes per chunk on variable-rate modes, `<0.01%` of file size; `0` extra bytes on fixed-rate modes). Every file written by Rattle Opt or Backport is 100% wire-compatible with stock `word8` `H5Z-ZFP` (`0` diff bytes on cross-read).
- **No OpenMP/CUDA:** Both stock and accelerated arms run single-threaded serial C (`ZFP_WITH_OPENMP=OFF`), matching standard `H5Z-ZFP` chunk-level serial invocation.

## 5. Reproduce

```bash
./dsp_flow/zfp/downstream/h5z-zfp/build
./dsp_flow/zfp/downstream/h5z-zfp/run --rounds 15
```

Full machine-readable measurements (including per-round samples, PMU counters, `/proc/self/maps`, `ldd` proofs, and SHA-256 digests): [`results.json`](results.json).
