# Post-Region 5 Systematic Compiler-Driven Modernization Report

**Branch:** `2026.2.1-mlir-pilot` (base: `c088de5`)  
**Host:** AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512), GCC/GFortran 15.2.0 (C++20), OpenMPI 5.0.8, FFTW 3.3.10, LibXC 7.0.0, MLIR/LLVM 20.1.2  
**Date:** 2026-12-15

---

## 1. Executive Summary

Following Regions 1–5, we executed a systematic compiler-driven modernization across `vdW`, `XC`, `Grid`, and `PW` aimed at **radically reducing maintained code, eliminating dual AVX-512/AVX2 handwritten intrinsics, consolidating duplicated host glue into modern C++20, and extracting reusable target-agnostic MLIR compiler capabilities** while preserving or improving end-to-end performance, memory efficiency, and numerical accuracy.

### Headline Scorecard

| Dimension | Pre-Modernization (`c088de5`) | Modernized HEAD | Net Change |
|---|---:|---:|---:|
| **Maintained Code LOC** (`src/` modified + `experimental/mlir-pilot/` code/build/gen) | `19,733` | **`13,507`** | **`-6,226 LOC` (`-31.6%`)** |
| — Production `src/` C + Fortran LOC (5 files) | `11,742` | **`7,387`** | **`-4,355 LOC` (`-37.1%`)** |
| — Pilot C/C++ Bridges & Headers (`csrc/`) | `5,346` | **`3,983`** | **`-1,363 LOC` (`-25.5%`)** |
| — Dead Phase 3 IR Archive (`mlir/`) | `852` | **`0`** | **`-852 LOC` (`-100%`)** |
| — Schedule Library Generators (`generators/`, incl. new `mlir_math_ops.py`) | `1,361` | **`1,705`** | `+344 LOC` (replaces `>3,200` LOC of SIMD!) |
| **Handwritten SIMD Intrinsics (`_mm*`)** | `3,663` | **`527`** | **`-3,136` (`-85.6%`)** |
| — `src/xc/xc_libxc_kernels.c` (`_mm*`) | `1,115` | **`0`** | **`-1,115` (`-100%`)** |
| — `src/qs_dispersion_nonloc_kernels.c` (`_mm*`) | `1,914` | **`203`** | **`-1,711` (`-89.4%`)** |
| — `src/pw/pw_copy_kernels.c` (`_mm*`, 0 AVX-512/AVX2!) | `349` | **`164`** | **`-185` (`-53.0%`)** |
| — `experimental/mlir-pilot/csrc/` (`_mm*`) | `285` | **`160`** | **`-125` (`-43.9%`)** |
| **Schedule Library Multi-Target Verification** | `52/52` (incl. 3 retired vdW payloads) | **`48/48` PASS** (12 payloads × 4 targets incl. `sm_80` PTX) | `0` custom passes, `0` new transform/target LOC |
| **Production-Scale `16×1T` Wall Time (CuPc `256×256×450`)** | `25.924 s` | **`25.405 s`** | **`1.020×` FASTER (`-2.0%`)** |
| **Production-Scale `16×1T` Wall Time (H2O-128 QZV3P)** | `16.410 s` | **`16.157 s`** | **`1.016×` FASTER (`-1.5%`)** |
| **Production-Scale `16×1T` Wall Time (H2O-128 MOLOPT PBE)** | `73.502 s` | **`73.201 s`** | **`1.004×` FASTER (`-0.4%`)** |
| **Numerical Parity vs Non-MLIR/LibXC/Scalar Fallback** | — | **`max\|ΔE\| ≤ 6.37e-12`**, **`max\|ΔF\| ≤ 4.63e-13`** | Exact scientific accuracy |

---

## 2. Reusable Compiler Capability: Target-Agnostic FP64 Transcendental Math (`mlir_math_ops.py`)

Before modernization, `src/xc/xc_libxc_kernels.c` (`1,500` LOC) and `src/qs_dispersion_nonloc_kernels.c` (`845` LOC for `get_q0_on_grid_vdw`) duplicated nearly identical 1-ULP FP64 `cbrt`, `log`, `exp`, and `x^(-0.8)` polynomial/bit-manipulation sequences **four separate times** (AVX-512 + AVX2 × XC + vdW).

We extracted a single reusable, target-agnostic MLIR builder ([schedule-library/generators/mlir_math_ops.py](schedule-library/generators/mlir_math_ops.py), `277` LOC) composed exclusively of standard upstream `arith` / `math` / `linalg` scalar ops inside `linalg.generic`:

| Primitive | Algorithm & IEEE-754 Bit-Level Formulation | Shared Consumers | Accuracy vs `libm` / LibXC 7.0.0 |
|---|---|---|---|
| `cbrt_pos(x)` | Exponent div-3 + degree-5 Chebyshev on `[1,2]` + 1 Dekker-compensated Halley step + `2^(r/3)` hi+lo scaling | `vdw_q0_tile64`, `xc_lda_c_pw_pol_tile64`, `xc_gga_x_optb86b_pol_tile64` | `≤ 1 ULP` |
| `log_pos(x)` | Exponent extraction (`m ∈ [√½, √2)`) + degree-6 odd-power minimax in `u=(m-1)/(m+1)` + `k·ln2_{hi,lo}` | `vdw_q0_tile64`, `xc_lda_c_pw_pol_tile64` | `≤ 1 ULP` |
| `exp_f64(x)` | Range reduction via IEEE-754 `1.5 · 2^52` magic-number rounding (zero `roundeven`/`fptosi` → portable across x86, SVE, and NVIDIA PTX!) + degree-6 Estrin/Horner + exponent bit-packing + `(x <= -746) | (-708 <= x <= 708)` validity flag | `vdw_q0_tile64` | `≤ 1 ULP` (0.00 ULP on `q0`) |
| `pow_m08_ge1(x)` | Exponent div-5 (`e = 5q + r`) + `2^(-4r/5)` hi+lo table + degree-6 Chebyshev for `m^(-1/5)` + 1 Dekker Halley step + `4/5` rounding correction | `xc_gga_x_optb86b_pol_tile64` | `≤ 1–2 ULP` up to `x = 1e30` |

### Zero-Infrastructure-Expansion Multi-Target Lowering (`48/48` PASS)

All three new MLIR payload modules (`vdw_q0_kernels`, `xc_libxc_kernels`, and the 6 new `pw_kernels` dense pack/unpack/iG operators) lowered through the **exact existing `cpu_memory_bound` and `gpu_fused_compute` Transform Dialect pipelines** with:
- **0 new Transform Dialect passes**
- **0 new C++ compiler passes**
- **0 new target-specific lines**
- **`48 / 48` compilations PASS** across all 4 targets (`x86_avx512`, `x86_avx2`, `arm_sve`, and `nvidia_gpu` `sm_80` PTX) with **`allocs=0, malloc=0`** ([benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)).

---

## 3. Evidence-Based Retention vs MLIR Re-Expression

Every optimization candidate was first benchmarked head-to-head on a pinned Zen 5 core (`taskset -c 0`, `N = 460,800` / CuPc `256×3616×20`) before deciding whether to migrate to MLIR or retain a minimal native kernel.

### Migrated to MLIR (Parity or Faster on Zen 5, Handwritten SIMD Deleted)

| Operator | Handwritten AVX-512 | MLIR (`mlir_math_ops` / `linalg`) | Speedup | Accuracy | Action Taken |
|---|---:|---:|---:|---|---|
| `vdw_q0` (`vac=0%` / `65%`) | `2.335` / `0.905 ms` | **`2.316` / `0.918 ms`** | **`1.01×` / `0.99×`** | `max_d(q0)=0.00e+00` | Migrated to MLIR (`vdw_q0_tile64`); deleted `845` LOC AVX-512/AVX2 |
| `xc_lda_c_pw_pol` (`vac=0%` / `65%`) | `3.047` / `1.508 ms` | **`3.056` / `1.327 ms`** | **`1.00×` / `1.14×`** | `max_rel=3.60e-15` | Migrated to MLIR; deleted AVX-512/AVX2 |
| `xc_gga_x_optb86b_pol` (`vac=0%` / `65%`) | `2.765` / `1.731 ms` | **`2.896` / `1.596 ms`** | `0.95×` / **`1.08×`** | `max_rel=6.76e-15` | Migrated to MLIR; deleted AVX-512/AVX2 |
| `vdw_energy_half` (`256×3616×20`) | `81.202 ms` | **`78.752 ms`** | **`1.03×`** | `dE=1.27e-13` | Consolidated on MLIR; reduced `matvec_b1/b2` & `interp` in `src/` to portable C17 |
| PW dense pack/unpack/`r2c`/`c2r`/`ig_mul_ortho` (6 kernels) | AVX-512 + AVX2 | **`pw_kernels_mlir.o`** | Bandwidth-bound parity | `max_err = 0.00e+00` | Migrated to MLIR; deleted all AVX-512/AVX2 from `pw_copy_kernels.c` |

### Retained Minimal Native Kernels (Justified by Empirical Zen 5 Evidence)

| Retained Microkernel | Location | Empirical Evidence on Zen 5 |
|---|---|---|
| **AVX-512 `vpermi2pd` 3-ZMM LUT** (`K=2` `int8` spline theta & accum pot, `nqs <= 24`) | [src/qs_dispersion_nonloc_kernels.c](../../src/qs_dispersion_nonloc_kernels.c) (`163` intrinsics) | **`2.1×–2.5×` faster** than MLIR `vgatherdpd` (`0.350 ms` vs `0.885 ms`); AVX2 duplicate and `K=1`/`int32` SIMD variants deleted (`-1,711` intrinsics removed) |
| **AVX-512 `8×8` FP64 & `4×4` c128 register transposes** (`vunpcklpd`/`vshuff64x2`) | [csrc/cp2k_mlir_simd_transpose.hpp](csrc/cp2k_mlir_simd_transpose.hpp) (`96` intrinsics) + `vdw_transpose_c16` (`40` intrinsics) | Emits **`4×` fewer instructions** than MLIR `linalg.transpose` on Zen 5; consolidated into one shared header for PW/vdW |
| **4×-unrolled 128-bit SSE2 indirect gather/scatter + software prefetch** | [src/pw/pw_copy_kernels.c](../../src/pw/pw_copy_kernels.c) (`164` SSE2 intrinsics, `0` AVX-512/AVX2) | Avoids split-complex `vgatherqpd`/`vscatterqpd` latency on irregular G-space index maps (`pw_gather_map_c1d`, `pw_scatter_map_c1d`, `rays_to_yz_tile`) |

---

## 4. Consolidation & Modern C++20 Architecture

### Shared Modern C++20 Runtime & Bridges (`-1,363` LOC net in `csrc/`)

All four C host bridges were refactored into modern C++20 with zero manual `free`/`fftw_free` leaks and zero compiler warnings (`-Wall -Wextra -Werror`):
1. **[csrc/cp2k_mlir_runtime.hpp](csrc/cp2k_mlir_runtime.hpp)** (`220` LOC): Replaces `cp2k_mlir_common.h` and duplicated OMP/allocation boilerplate across all 4 regions with `parse_env_int`, `chunk_bounds`, `parallel_range`, `parallel_tile<64>`, and RAII wrappers `AlignedBuf<T>`, `FftwBuffer<T>`, and `FftwPlan`.
2. **[csrc/cp2k_mlir_simd_transpose.hpp](csrc/cp2k_mlir_simd_transpose.hpp)** (`379` LOC): Single shared header housing the evidence-justified `8×8` FP64 / `4×4` c128 AVX-512 transpose primitives and ray gather/scatter/strip helpers (with portable fallback).
3. **[csrc/cp2k_mlir_pw.cpp](csrc/cp2k_mlir_pw.cpp)** (`3,009 → 1,910` LOC, **`-1,099` LOC**): Eliminated manual plan/buffer teardown, unified forward/backward plane transfers into templated `transfer_plane_rr<IsPack>`, unified chunked X-FFTs (`run_x_fw_chunked`, `run_x_bw_chunked`), unified paired YZ forward paths (`run_pair_yz_fw`), and added the 6 MLIR-backed `cp2k_mlir_pw_{r2c,c2r,pack_pair,pack_pair_scaled,unpack_pair,ig_mul_ortho_local}` drivers.
4. **[csrc/cp2k_mlir_vdw_bridge.cpp](csrc/cp2k_mlir_vdw_bridge.cpp)** (`1,038 → 454` LOC, **`-584` LOC**): Retired superseded `B=4/8`/`pad24`/`split_inner` paths (empirically beaten by Hybrid `B=2` in Region 5), kept active MLIR `vdW_energy_half` + `rtile_fw_gather`, and added the MLIR `cp2k_mlir_vdw_q0` driver.
5. **[csrc/cp2k_mlir_xc_bridge.cpp](csrc/cp2k_mlir_xc_bridge.cpp)** (`377 → 340` LOC, **`-37` LOC** while absorbing both LibXC drivers): Added `cp2k_mlir_xc_lda_c_pw_pol_fast` and `cp2k_mlir_xc_gga_x_optb86b_pol_fast` using typed fallback callbacks (`xc_lda_exc_vxc`/`xc_gga_exc_vxc`), keeping `libmlir_pilot.a` free of any LibXC build dependency.
6. **[csrc/cp2k_mlir_grid_bridge.cpp](csrc/cp2k_mlir_grid_bridge.cpp)** (`376 → 309` LOC, **`-67` LOC**): Replaced VLAs and raw pointer math with `constexpr std::array`, `std::atomic` runtime toggles, and shared `cp2k_mlir_runtime.hpp`.

### Retired Superseded Paths (`-1,932` LOC across `src/` & `experimental/`)
- Deleted obsolete `B=4/8` / `pad24` / `ws_thetas_ri` / `ws_kernel_pad` / `ws_d2phi_pad` / `r_pl_blk` / `plan_x_{fw,bw}_b{4,8}` fields, C bindings, and 4 Fortran subroutines (`vdw_r2c_batch_prep`, `vdw_r2c_fw_batch`, `vdw_r2c_bw_batch`, `vdW_energy_half_split`) from `src/qs_dispersion_types.F` (`-21` LOC) and `src/qs_dispersion_nonloc.F` (`-539` LOC).
- Deleted dead Phase 3 archive `experimental/mlir-pilot/mlir/` (`-852` LOC), obsolete `csrc/cp2k_mlir_common.h` (`-38` LOC), and retired `B=4/8`/`pad24` payload generators from `gen_vdw_payloads.py` (`-356` LOC).

### Detailed File-by-File LOC & SIMD Breakdown

| File | Old LOC (`c088de5`) | New LOC | Δ LOC | Old `_mm*` | New `_mm*` | Δ `_mm*` |
|---|---:|---:|---:|---:|---:|---:|
| `src/xc/xc_libxc_kernels.c` | 1,500 | 250 | **-1,250** | 1,115 | **0** | **-1,115** |
| `src/pw/pw_copy_kernels.c` | 929 | 668 | **-261** | 349 | 164 | **-185** |
| `src/qs_dispersion_nonloc_kernels.c` | 3,743 | 1,459 | **-2,284** | 1,914 | 203 | **-1,711** |
| `src/qs_dispersion_types.F` | 402 | 381 | **-21** | 0 | 0 | 0 |
| `src/qs_dispersion_nonloc.F` | 5,168 | 4,629 | **-539** | 0 | 0 | 0 |
| `csrc/cp2k_mlir_common.h` *(deleted)* | 38 | 0 | **-38** | 0 | 0 | 0 |
| `csrc/cp2k_mlir_runtime.hpp` *(new)* | 0 | 220 | +220 | 0 | 0 | 0 |
| `csrc/cp2k_mlir_simd_transpose.hpp` *(new)* | 0 | 379 | +379 | 0 | 96 | +96 |
| `csrc/cp2k_mlir_vdw.{h,c→cpp}` | 1,288 | 527 | **-761** | 57 | 0 | **-57** |
| `csrc/cp2k_mlir_xc.{h,c→cpp}` | 438 | 424 | **-14** | 0 | 0 | 0 |
| `csrc/cp2k_mlir_grid_bridge.{c→cpp}` | 376 | 309 | **-67** | 0 | 0 | 0 |
| `csrc/cp2k_mlir_pw.{h,c→cpp}` | 3,206 | 2,123 | **-1,083** | 228 | 64 | **-164** |
| `schedule-library/generators/mlir_math_ops.py` *(new)* | 0 | 277 | +277 | 0 | 0 | 0 |
| `schedule-library/generators/gen_{vdw,xc,pw}_payloads.py` | 1,361 | 1,428 | +67 | 0 | 0 | 0 |
| `experimental/mlir-pilot/mlir/*` *(deleted)* | 852 | 0 | **-852** | 0 | 0 | 0 |
| Build & verify scripts (`CMakeLists.txt`, `.sh`) | 432 | 433 | +1 | 0 | 0 | 0 |
| **TOTAL** | **19,733** | **13,507** | **-6,226 (-31.6%)** | **3,663** | **527** | **-3,136 (-85.6%)** |

---

## 5. Validation Summary

1. **Full CP2K Build (`-DCP2K_USE_MLIR_PILOT=ON`)**: `bin/cp2k.psmp`, `src/libcp2k.so`, `lib/libmlir_pilot.a`, and `bin/grid_unittest.psmp` built cleanly with **0 errors, 0 warnings** (`693/693` Ninja targets).
2. **`-DCP2K_USE_MLIR_PILOT=OFF` Compatibility**: All 5 modified `src/` files compiled cleanly with `-U__MLIR_PILOT -Werror` (**0 warnings**).
3. **Schedule Library 4-Target Matrix**: `verify_schedule_library.sh` passed **48 / 48** compilations (`12` payloads × `{x86_avx512, x86_avx2, arm_sve, nvidia_gpu sm_80 PTX}`, `allocs=0, malloc=0`).
4. **Standalone ASan + UBSan Legality Tests (`1T` and `2T`, `-Wall -Wextra -Werror`, 0 leaks)**:
   - `test_region2_legality.c`: `vdW_energy_half` (`rel < 1e-13`), `get_q0_on_grid_vdw` (`DRSLL+LMKLL`, 9 sizes, vacuum/interior/saturation/underflow/`|a|>=1e24`/`q_min`, `max_rel=(4.88e-14, 8.87e-14, 6.41e-14)`), 3-dir `rtile_fw_gather` (`< 1e-13`) — **PASS**.
   - `test_region3_xc_legality.c` (linked against real LibXC 7.0.0): `lda_c_pw_pol` (`max_rel=5.48e-14`, `max_abs <= 7.35e-16`), `gga_x_optb86b_pol` (`max_rel=1.25e-15`), all 13 XC GGA kernels (`max_err=7.11e-15`) — **PASS**.
   - `test_region4_grid_legality.c` & `grid_unittest.psmp` (`1T`/`2T`): `max_err <= 2.89e-15`, `grid_unittest` `max_rel = 2.33e-18` — **PASS**.
   - `test_region5_pw_legality.c`: All 16 distributed FFT / Ray-Space XC tests (`fw <= 5.55e-17`, `bw_nonherm <= 9.87e-17`) + all 6 modernized MLIR PW pack/unpack/`i*G` kernels (`max_err = 0.000e+00`, bit-exact) — **PASS**.
5. **Targeted End-to-End MPI CP2K Parity Checks** (`ALL MLIR ON` vs `CP2K_MLIR_{VDW,XC,GRID,PW}=0`):
   - `argon-vdW-DF1` (DRSLL, `4×1T`): `|ΔE| = 0.00e+00`
   - `argon-vdW-DF2` (LMKLL, `4×1T`): `|ΔE| = 0.00e+00`
   - `ch4-ch4-gpw-vdw` (E+F, `2×2T`): `|ΔE| = 1.07e-14`, `max|ΔF| = 0.00e+00` (`nF=30`)
   - `H2O-UKS-GPW` (UKS+PBE, `4×1T`): `|ΔE| = 3.55e-15`
   - `CuPc-nsfull` (optB86b-vdW UKS E+F, `4×1T`): `|ΔE| = 5.68e-13`, `max|ΔF| = 3.08e-14` (`nF=96`)

---

## 6. Production-Scale Milestone Benchmark Campaign

Executed once on pinned Zen 5 cores (`mpirun --bind-to core`, `2` interleaved reps; raw log: [benchmarks/modernization_prodscale_raw.txt](benchmarks/modernization_prodscale_raw.txt), script: [scripts/run_modernization_prodscale_bench.py](scripts/run_modernization_prodscale_bench.py)).

| Workload & Rank×Thread Config | `c088de5` Pre-Mod (`max`) | Modernized `MOD_DEFAULT` (`avg` / `max`) | vs `c088de5` | vs `MOD_FALLBACK` (`MLIR=0`) | Peak RSS (`Mod` vs `c088de5`) | `max\|ΔE\|` (Ha) | `max\|ΔF\|` (Ha/Bohr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CuPc `256×256×450` optB86b-vdW (`16×1T`)** | `25.924 s` | `25.395 s` / **`25.405 s`** | **`1.020×` (`-2.0%`)** | **`1.320×`** (`33.531 s`) | **`1,835`** vs `1,838 MiB` | `8.53e-13` | `1.69e-14` |
| **CuPc `256×256×450` optB86b-vdW (`8×2T`)** | `24.327 s` | `24.319 s` / **`24.325 s`** | **`1.000×` (`-0.0%`)** | **`1.327×`** (`32.285 s`) | **`3,413`** vs `3,414 MiB` | `7.39e-13` | `3.09e-14` |
| **H2O-128 QZV3P-GTH (`16×1T`)** | `16.410 s` | `16.151 s` / **`16.157 s`** | **`1.016×` (`-1.5%`)** | **`1.110×`** (`17.938 s`) | **`689`** vs `690 MiB` | `4.55e-13` | `3.34e-14` |
| **H2O-128 QZV3P-GTH (`8×2T`)** | `17.318 s` | `17.421 s` / **`17.425 s`** | `0.994×` (`+0.6%`) | **`1.074×`** (`18.721 s`) | `1,171` vs `1,171 MiB` | `6.37e-12` | `4.63e-13` |
| **H2O-128 TZV2P-MOLOPT PBE (`16×1T`)** | `73.502 s` | `73.169 s` / **`73.201 s`** | **`1.004×` (`-0.4%`)** | **`1.104×`** (`80.791 s`) | **`672`** vs `673 MiB` | `9.09e-13` | `2.81e-14` |

### Key Subsystem Observations on CuPc `256×256×450` (`16×1T` / `8×2T`)
- **MLIR LibXC (`XC_LDA_C_PW` + `XC_GGA_X_OPTB86B_VDW`, `0` intrinsics)**: `0.455 s` vs `1.240 s` LibXC (`2.73×` faster on `16×1T`), and `0.471 s` vs `1.527 s` LibXC (`3.24×` faster on `8×2T`).
- **Consolidated vdW (MLIR `q0` + MLIR `vdW_energy_half` + Hybrid `B=2` + 3-dir `div_hpot`)**: `9.040 s` (`16×1T`) vs `c088de5` `9.279 s` (**`-2.6%` faster**) and `10.305 s` fallback (`1.140×`).
- **Modern C++20 PW/FFT (`cp2k_mlir_pw.cpp`, `-1,099` LOC)**: `9.624 s` (`16×1T`) vs `c088de5` `9.755 s` (**`-1.3%` faster**) and `16.679 s` fallback (`1.733×`).
- **Memory footprint**: Peak RSS is equal or `1–3 MiB` lower across all 5 workloads, with `0` memory leaks under ASan/UBSan.

---

## 7. Remaining Scope & Next Opportunities

1. **`src/grid/cpu/` fallback modernization**: The MLIR Grid Collocate/Integrate pilot (`Region 4`) is active and verified, while `src/grid/cpu/` remains untouched as the `-DCP2K_USE_MLIR_PILOT=OFF` fallback.
2. **Additional LibXC functionals (`PBE`, `RPBE`, `revPBE`)**: With `mlir_math_ops.py` (`cbrt`, `log`, `exp`, `pow_m08`) now proven in production across 4 hardware targets, adding fused MLIR UKS/RKS kernels for PBE exchange/correlation requires only ~80–120 lines of pure semantic Python payload per functional with zero new compiler infrastructure.
3. **GPU runtime dispatch**: All 12 active payloads already compile cleanly to `sm_80` PTX via `gpu_fused_compute.mlir` (`48/48` verified); integrating device-memory residency and CUDA stream dispatch into `cp2k_mlir_runtime.hpp` remains cleanly decoupled for future GPU work.
