# FLOW_LEDGER — `zfp` (`llnl/zfp`)

- **Slug**: `zfp`
- **Upstream**: `https://github.com/llnl/zfp` @ `b37e01885fb06fb097e6180d4916ec7dc1ac22ea` (BSD-3-Clause, v1.0.1)
- **Domain**: Scientific DAQ / Block-Transform Floating-Point & Reversible Telemetry Compression
- **GUI in scope**: No (headless DSP codec + GEDK pure-Rust workspace pinning `gedk` with `default-features = false`)
- **Locked Contract**:
  - **Regime A** (`0 LSB` exact integer `fwd_lift`/`inv_lift`, negabinary `int2uint`/`uint2int`, and exact `64`-bit LSB-first bitstream packing/unpacking) + **Regime B** (`0 ULP` exact compressed `.zfp.bin` AND decompressed `.dec.bin` parity against upstream `zfp 1.0.1` across all 6 frozen cases: `d1_f32_rate8`, `d1_f32_rev`, `d1_f64_acc`, `d2_f32_prec16`, `d1_f32_edge`, `d1_f32_65k`, including `-0.0f`, subnormals, `FLT_MAX`/`FLT_MIN`/`FLT_TRUE_MIN`).
  - **Formal algebraic theorems (0 axioms)**: Exact `ZRing` invertibility `inv_lift (fwd_lift x) ≡ x` and reversible Lorenzo `rev_inv_lift (rev_fwd_lift x) ≡ x`, exact negabinary bijection `uint2int (int2uint x) ≡ x`, zero signed-overflow UB, and bounded bitstream cursor invariants.
- **Oracle**: Frozen in `dsp_flow/zfp/oracle/` (`ctest` 3/3 passed, `sha256sums.txt` verified twice, both reversible cases 0 raw byte diff).
- **Subsystems**:
  1. `lift_negabinary` — 1D/2D `fwd_lift`/`inv_lift` + `rev_fwd_lift`/`rev_inv_lift` + negabinary bijection (0-axiom AnTT invertibility proofs)
  2. `bitplane_codec` — Embedded bit-plane encoder/decoder (`encode_few_ints`/`decode_few_ints`, 64-bit LSB bitstream) + block-FP exponent alignment
  3. `opt_zfp` — Roofline-optimized zero-alloc SIMD / AVX2-AVX512 $4^1$/$4^2$ block lifting & bit-plane kernel

## Stage Status
- Stage 1 (Oracle & Contract): **DONE**
- Stage 2 (GEDK Pure-Rust Engine + Baseline Floor): **DONE** ([stage2-gedk: zfp](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A9a7a0422-789f-4b8f-b7f0-1c2db6deac00) — `11/11` tests pass, **0 compressed byte diffs and 0 raw bit / 0 ULP diffs** across all 6 frozen cases; pinned `taskset -c 0` medians: `d1_f32_rate8` `191.42 / 284.64 MB/s`, `d1_f32_rev` `83.92 / 88.19 MB/s`, `d2_f32_prec16` `245.40 / 272.37 MB/s`, `d2_f64_acc` `445.05 / 510.08 MB/s`; snapshot at `gedk_app/orig_snapshot/dsp.rs`).
- Stage 3 (Proved Rattle Baseline): **DONE** ([rattle-dsp-flow: zfp (finish Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A75b9db1e-2de8-4e59-9a75-c4bce9c37680) + Lead audit — 4 proved `#![total]` 0-axiom crates under `prototypes/zfp/`: `lift_negabinary` with negabinary bijection + reversible Lorenzo exact invertibility + lossy 4-lattice/error bound theorems, `bitplane_codec` fixing `n == 64` shift-wrap + `grid_idx_bound`, `opt_zfp`, and `zfp_bridge` / `libzfp_rattle.so` via `rattle_join(o3 = True, whole_program = True)` + `-fuse-ld=bfd`; `ZFP_RATTLE=rust|lift|bitplane|all|opt` all 0 byte diff across all 6 frozen cases).
- Stage 4 (Proved Rattle Optimization): **DONE** — 3/3 semantic planted-bug rejections verified and restored (`lift_negabinary`, `bitplane_codec`, `opt_zfp`); `objdump -d libzfp_rattle.so` confirmed **0 `ud2` traps** in all hot kernels (only 2 in unused `_overflow`/`_panic` stubs).
- Stage 5 (Backport & 3-Way Benchmark): **DONE** — 100% safe Bucket A backport in `gedk_app/src/dsp_opt.rs` (register-resident LSB writer, 57-bit peek reader, LZCNT/TZCNT plane skip, CTZ `pack_plane`/sparse scatter, fused 2D lift+negabinary+`PERM_2`, inline single-`u64` fixed-rate 1D fast path); Bucket B proof-discharged bounds/shift/overflow elimination (`0` `ud2`) remains Rattle-only. Pinned `taskset -c 0` 3-way benchmark (15 rounds, seed `42`, `dsp_flow/zfp/bench/{timings.csv,run.json}`, 0 byte diffs on 448,792 B):
  - `d1_f32_rev_dec`: `90.48 → 44.71 → 47.41 ns/blk` (**2.02×** Rattle opt, **1.91×** backport, 94.1% cap)
  - `d2_f32_rev_dec`: `230.62 → 118.08 → 117.63 ns/blk` (**1.95×** / **1.96×**, 100.4% cap)
  - `d2_f64_acc_dec`: `144.48 → 87.96 → 86.81 ns/blk` (**1.64×** / **1.66×**, 102.0% cap)
  - `d2_f32_prec16_dec`: `111.07 → 70.72 → 73.51 ns/blk` (**1.57×** / **1.51×**, 93.1% cap)
  - `d1_f32_rate8_65k_dec`: `49.31 → 33.87 → 31.79 ns/blk` (**1.46×** / **1.55×**, 113.5% cap)
  - `d1_f32_rev_enc`: `68.13 → 48.78 → 42.00 ns/blk` (**1.40×** / **1.62×**, 135.0% cap)
  - Gap attribution: Rattle opt wins on decode/reversible bounds-heavy loops (`-1.1%` to `-5.7%` and tighter `p99`) via Bucket B `0`-`ud2` bounds/shift elimination; static single-crate Rust backport slightly leads small-block encode loops by avoiding dynamic `.so` PLT/ABI boundary overhead.
- Stage 6 (Final Check): **DONE** — `./dsp_flow/zfp/check` exits `0` (zero axioms, `3/3` Bazel tests, `11/11` zero-Rattle offline Cargo tests, `11/11` `--features rattle` tests, 0-byte-diff `cmp` across `orig`, pure-Rust backport, and all 5 `ZFP_RATTLE` modes).
