# Rattle DSP Flow Ledger — `silent_ear`

- **Upstream:** `silent-ear` v1.3.0 (commit `314bcb3f47b280dbc6ab86225a8c38f50daf00c3`), MIT
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B+C** (`0 ULP` Rattle vs pure-Rust; frozen `f64`/`u8` baselines for 8-channel vibration RMS `FileDataSource::calculate_rms` and `AnomalyDetector` train/infer/health score).

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: silent\_ear](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Af2fe406f-6d28-4e28-869d-807fd9cd4458))
- **Upstream tests:** `42 passed, 0 failed` (`cargo test --release`)
- **Fixtures:** 7 cases (31 binary files, up to 65,536 frames/samples), 32/32 SHA-256 verified under `dsp_flow/silent_ear/oracle/` (`manifest.json`, `sha256sums.txt`), `0` NaN/Inf.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: silent\_ear](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A6cc08a76-b8db-4de4-beea-8d1e43f335dc))
- **Parity:** `14/14` tests passed; **`0 ULP` (`0.000e0`)** across all 23/23 frozen golden files (all 7 cases, `0` NaN/Inf) + verified overflow/underflow-safe `calculate_rms_scaled_8ch`.
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, 41 rounds, 8ch):** `rms_block_8ch_naive = 68.51 us` (`0.131 ns/smp`), `rms_block_8ch_scaled = 528.12 us`, `detector_infer_65536 = 1020.16 us` (`15.566 ns/frm`), `e2e_rms_plus_detector = 57.48 us`.

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (Lead)
- **Proved crates (3 crates, `#![total]`, `proved = True`, 0 axioms):**
  - `prototypes/silent_ear/base` (`silent_ear_base`): proved 8-channel naive & overflow/underflow-safe scaled RMS (`rms_block_8ch_naive`, `rms_block_8ch_scaled`) + `AnomalyDetector` training (`detector_train_8ch`) & inference (`detector_infer_batch_8ch`) + 6 `ℚ` algebraic theorems in `proofs/SilentEarTheorems.antt` (`sq_nonneg`, `sum_sq_scaled_identity`, `variance_nonneg`, `abs_diff_symmetric`, `health_score_bounded`, `rms_zero_when_all_zero`).
  - `prototypes/silent_ear/opt` (`silent_ear_opt`): proved 8-channel `f64x4` SIMD kernels (`rms_block_8ch_naive_opt`, `rms_block_8ch_scaled_opt`, `detector_train_8ch_opt`, `detector_infer_batch_8ch_opt`) with lane-by-lane IEEE-754 proofs (`sq_acc_f64x4`, `abs_f64x4`, `z_score_f64x4`, `scaled_rms_finalize_f64x4`).
  - `prototypes/silent_ear` (`silent_ear_bridge` + `libsilent_ear_rattle.so`): `rattle_join(o3 = True, whole_program = True)` + `cc_binary(..., linkopts = ["-fuse-ld=bfd"])`.
- **Integration:** `gedk_app/build.rs` builds both `//silent_ear:silent_ear_bridge` and `//silent_ear:libsilent_ear_rattle.so` under `--features rattle` (no-op on default zero-Rattle build); runtime selector `SILENT_EAR_RATTLE=rust|base|opt|all`.
- **Parity:** `14/14` tests pass at `0 ULP` (`0.000e0`, `0` NaN/Inf) across all 4 `SILENT_EAR_RATTLE` selectors (`rust`, `base`, `opt`, `all`).

## Stage 4 — Proved Rattle Optimization
- **Status:** `done` (Lead)
- **Planted-bug verification (2/2 rejected, then cleanly restored & re-tested with `--nocache_test_results`):**
  - `silent_ear_base`: `while idx <= num_frames` -> rejected (`rc=1`).
  - `silent_ear_opt`: `sum - v2` in `sq_acc_f64x4` -> rejected (`rc=1`).
- **Assembly audit (`objdump -d libsilent_ear_rattle.so`):** `584` `ymm` + `1,358` `xmm` vector instructions, `0` calls to `_panic`/`_overflow`, `0` `ud2` in hot kernels.

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done` (Lead)
- **Bucket A backport (default pure-Rust build):** hoisted reciprocal `1/scale`, single-pass `f64` sum-of-squares, branch-reduced threshold comparison and precomputed `inv_std` in `detector_infer_batch_8ch` + safe AVX2 `f64` scaling/inference loops.
- **Bucket B (Rattle-only):** proof-discharged bounds/slice safety (`0` `ud2`) + whole-program `-O3` LLVM vectorization (`2×f64x4` register-resident training & naive RMS).
- **3-Way Pinned Benchmark (`taskset -c 0`, 15 rounds, seed `20261221`, `dsp_flow/silent_ear/bench/{timings.csv,run.json}`):**

| Case | `gedk-rust-orig` (µs) | `gedk-rattle-opt` (µs \| ×) | `gedk-rust-backport` (µs \| ×) | Capture |
|---|---:|---:|---:|---:|
| `rms_block_8ch_naive` | `52.45` | `41.92` (`1.25×`) | `52.40` (`1.00×`) | 0.5% (Bucket B LLVM SIMD) |
| `rms_block_8ch_scaled` | `515.40` | `197.24` (`2.61×`) | `325.00` (`1.59×`) | 59.8% |
| `detector_train_500` | `2.46` | `0.65` (`3.78×`) | `2.49` (`0.99×`) | Bucket B `2×f64x4` |
| `detector_infer_65536` | `1007.26` | `499.78` (`2.02×`) | `365.40` (`2.76×`) | >100% |
| `e2e_rms_plus_detector` | `56.30` | `44.85` (`1.26×`) | `54.18` (`1.04×`) | 18.5% |

## Stage 6 — Final Check
- **Status:** `done` — `./dsp_flow/silent_ear/check` exits `0` (zero axioms, Bazel `2/2` tests, zero-Rattle offline Cargo `14/14`, Rattle `14/14` across all 4 `SILENT_EAR_RATTLE` modes, `orig_snapshot` intact, external `gedk` untouched).
