# CP2K MLIR Pilot — Region 3: GPW XC GGA Real-Space & G-Space Pipeline + Grid Collocate/Integrate Assessment

**Branch**: `2026.2.1-mlir-pilot` (extending consolidated Region 2 commit `141f76c`)  
**Host**: AMD Ryzen 9 9950X (16c/32t, AVX-512), GCC/GFortran 15.2.0, OpenMPI 5.0.8, FFTW 3.3.10, MLIR/LLVM 20.1.2  
**Objective**: Extend the established MLIR Schedule Library and parametric payload generator to a completely independent CP2K subsystem — the **GPW XC GGA real-space and G-space pipeline (`src/xc/`)** — prioritizing complete local-chain fusion, DRAM traffic reduction, intermediate buffer elimination, minimal host glue, shared infrastructure extraction with vdW, MPI-dominant `1T`/`2T` performance, and CUDA-aware portability (`nvidia_gpu` `sm_80` PTX verified without runtime integration). Then assess **Grid Collocate/Integrate (`src/grid/`)** as the next major optimization target.

---

## 1. End-to-End XC Data-Flow Lifecycle & Evidence-Driven Design Revisions

Auditing `src/xc/xc.F`, `src/xc/xc_rho_set_types.F`, `src/xc/xc_util.F`, and `src/pw/pw_grids.F` revealed **three high-traffic local operator chains** surrounding the opaque 3D FFTs (`pw_transfer`) and LibXC (`xc_functionals_eval`), including a major hidden memory allocation on `PBE`/`BLYP`/`B3LYP`/`r2SCAN` UKS runs:

| Stage / Island | Original CP2K Execution Chain | Traffic & Hidden Buffers (per KS build) | Region 3 MLIR Fused Design | Traffic / Buffer Reduction |
|---|---|---|---|---|
| **Island 3.1: Pre-LibXC** (`xc_rho_set_update` + `xc_vxc_pw_create`) | Separate full-grid loops for `norm_drho` (`7N`), `norm_drhoa` (`4N`), `norm_drhob` (`4N`), + `3× xc_add_r1d` (`9N`) for `drho_tot` | **UKS optB86b+vdW**: `5` passes, `17N`<br>**UKS PBE+vdW**: `6` passes, `24N`<br>**UKS PBE (no vdW)**: `3` passes, `15N`<br>**RKS + vdW**: `4` passes, `10N` | Single fused MLIR pass `xc_grad_norm_{lsd,rks}_*` reading `drhoa(1..3), drhob(1..3)` **once**, writing all requested norms + `drho_tot` directly (`drho_tot` threaded via optional arg) | **optB86b+vdW**: `5 → 1` pass (`17N → 11N`, **`-35.3%`**)<br>**PBE+vdW**: `6 → 1` pass (`24N → 12N`, **`-50.0%`**)<br>**PBE no-vdW**: `3 → 1` pass (`15N → 9N`, **`-40.0%`**)<br>**RKS+vdW**: `4 → 1` pass (`10N → 7N`, **`-30.0%`**) |
| **Island 3.2: Post-LibXC** (`divide_by_norm_drho` → `xc_mul_deriv` → `pw_axpy` → `xc_pack_r2c_pair`) | `divide_by_norm_drho` (`6N`–`9N` `OMP WORKSHARE`) → `xc_rho_set_recover_pw(..., drho)` **allocates 3 extra full-grid arrays** (`pw_to_deriv_rho`) + `3×` `drhoa+drhob` → `6`–`9× xc_mul_deriv` → `6× pw_axpy` → `3× xc_pack_r2c_pair` | **UKS optB86b**: `11` passes, `36N`<br>**UKS PBE/BLYP**: **`24` passes, `75N` + `3` extra grids (`44 MB/rank` on `256×256×450`, `67.5 MB/rank` on `400×360×625`)**<br>**RKS**: `7` passes, `18N` | Defer `divide_by_norm_drho` (`skip_div_norm=.TRUE.`).<br>**UKS**: `idir=1` runs L1-hot 64-chunk `div_norm` + `mul_pack` writing `da,db[,dt]` + `tmp_c`; `idir=2,3` run `mul_pack` directly into `tmp_c` (`drhoa/b` stay read-only; **`pw_to_deriv_rho` never allocated!**).<br>**RKS**: Single-pass `xc_post_div_scale_rks` (`ft = -dt/max(nt,cut); drho *= ft`, no `dt` writeback, skips `pw_scale`). | **UKS optB86b**: `11 → 3` passes (`36N → 22N`, **`-38.9%`**)<br>**UKS PBE**: `24 → 3` passes (`75N → 27N`, **`-64.0%`**) **+ 3 grids eliminated (`-42 MB/rank` RSS measured)**<br>**RKS**: `7 → 1` pass (`18N → 8N`, **`-55.6%`**) |
| **Island 3.3: G-Space `i*G` & Dead `pw_zero`** (`xc_util.F`) | `xc_pw_divergence_spin_paired` calls dead `pw_zero(vxc_g)` then `accum=.TRUE.` on `idir=1`; `xc_ig_mul_ortho` loads both `g_hat(3,ng)` (`12 B/pt`) AND `g_vec(3,ng)` (`24 B/pt`) × `6` calls/KS-step | `36 B/pt` G-vector metadata × `6` calls (`265 MB/rank/step` on `256×256×450`) + `59 MB/rank/step` dead zeroing/readback on `vxc_g` | Eliminate dead `pw_zero(vxc_g)` (`accum = (idir > 1)` in UKS; `pw_copy_derive` on `idir=1` in RKS); compute `g = select(k==nyq, 0, b_dir*k)` from `g_hat` alone via MLIR `mem_interleaved` (on diagonal orthorhombic `h_inv`) | **`-39.1%` G-space traffic** (`-24 B/pt × 6` `g_vec` loads eliminated + dead `pw_zero` eliminated) |

### Key Evidence-Driven Design Revisions Made During Implementation

Four concrete empirical findings during MLIR codegen probing directly shaped the final design:

1. **Interleaved Complex Packing (`tensor<64x2xf64>` Consumer, Zero `memrefCopy`)**:
   - Initial probe using strided `tensor.extract_slice [64, 1]` on `tensor<64x2xf64>` triggered `memrefCopy` heap allocations and scalar `vmovsd` stores.
   - Rewriting the `mem_consumer` as a 2D `linalg.generic` on `tensor<64x2xf64>` with `#map_bcast = (d0, d1) -> (d0)` and `linalg.index 1` select compiled through the **unmodified** `cpu_memory_bound` and `gpu_fused_compute` pipelines with **`0` `memref.alloc`**, **`0` `malloc`**, pure AVX-512 `vunpcklpd`/`vunpckhpd`/`vmovupd`, and matched hand-fused Clang `-O3 -march=native` C (`1.949 ms` vs `1.933 ms`, **`0.99×`**).
2. **Interleaved AoS G-Space `xc_ig_mul_ortho` (`mem_interleaved` vs `vector.gather`)**:
   - Probing `xc_ig_mul_ortho` through MLIR's `vectorize_elementwise` lowered stride-3 `g_hat[3*i+d]` and stride-2 `z_in[2*i+0/1]` `tensor.extract` ops into hardware `vpgatherqd` + 2× `vgatherqpd`, running **`3.56×` slower (`4.949 ms` vs `1.390 ms`)** than Clang `-O3`!
   - Root cause #1: MLIR `vector.gather` blocks LLVM's `InterleavedAccessPass` from lowering fixed-stride AoS accesses to contiguous loads + permutes (`vmovdqu64 + vpermt2d + vmovupd + vpermt2pd`).
   - Root cause #2: `targets/x86_avx512.env`, `targets/x86_avx2.env`, and `build_mlir_kernels.sh` were missing `-mtriple=x86_64-unknown-linux-gnu` on `opt`, causing LLVM to run with `NoTargetTransformInfo`!
   - **Fix**: Added `-mtriple=x86_64-unknown-linux-gnu` to x86 `.env` / build script and added a small (`+31` LOC), 100%-upstream `mem_interleaved` pattern in the Schedule Library (fuses producer into a `tile_sizes [1]` loop and delegates fixed-stride AoS vectorization to LLVM's `InterleavedAccessPass` on CPU, while merging directly into `tile_using_forall [1]` on `nvidia_gpu`). Result: **`0` gathers, pure `vmovdqu64 + vpermt2d + vpermt2pd + vfnmadd231pd`, `1.74×` faster than baseline across all 6 G-space passes!**
3. **IEEE `arith.maximumf` vs Fortran `MAX(norm, drho_cutoff)`**:
   - Assembly inspection of `xc_div_norm_*` showed `arith.maximumf` emitted 6 AVX-512 NaN/signed-zero instructions per vector. Replacing it with `arith.cmpf ogt` + `arith.select` (exact Fortran `MAX` semantics for non-negative norms/cutoffs) lowered cleanly to single-cycle `vmaxpd`, cutting `xc_gga_kernels` AVX-512 assembly by `-12.9%` (`3,416 → 2,976` LOC) and AVX2 assembly by `-17.3%`.
4. **Why `xc_unpack_c2r_pair` + `xc_grad_norm` Was Intentionally NOT Fused**:
   - Because `tmp_c` (`29.5–48.6 MB/rank`) exceeds per-rank L3 cache (`4–16 MiB`), fusing `sq_accum` across the 3 `idir` iterations of `xc_pw_gradient_spin_paired` would require streaming extra read-modify-write `sq_a/sq_b/sq_t` buffers (`25N–30N`), which is worse than `unpack` (`12N`) + one fused `xc_grad_norm_*` pass (`11N–12N` = `23N–24N`). Keeping `xc_grad_norm_*` as a single post-gradient pass also automatically covers both `pair_grad` and non-`pair_grad` (RKS/spline/smoothing) paths.

---

## 2. Shared Infrastructure Extracted (Demonstrated by Both vdW & XC)

Only genuinely duplicated helpers used by both vdW and XC were extracted:

| Shared Artifact | LOC | Reused By | Eliminated Duplication |
|---|---:|---|---|
| [schedule-library/generators/mlir_gen_common.py](schedule-library/generators/mlir_gen_common.py) | `41` | `gen_vdw_payloads.py` (`-21` LOC) + `gen_xc_payloads.py` (`477` LOC) | Shared `TILE=64`, `MAX_1D`, `maps()`, `types()`, `run_generator_cli()` |
| [csrc/cp2k_mlir_common.h](csrc/cp2k_mlir_common.h) | `38` | `cp2k_mlir_vdw_bridge.c` (`-12` LOC) + `cp2k_mlir_xc_bridge.c` (`377` LOC) | Shared `cp2k_mlir_parse_env_int()` + `cp2k_mlir_omp_chunk_bounds()` |
| [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh) & [CMakeLists.txt](CMakeLists.txt) | `108` / `95` | All 5 AOT objects (`vdw_*` + `xc_gga_kernels_mlir.o`) in one `cp2k::mlir_pilot` target | Single unified AOT Schedule Library build & zero-alloc assertion gate |

---

## 3. Schedule Library Verification Matrix (36 / 36 PASS, CUDA-Aware)

Running [verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) ([raw log](benchmarks/schedule_library_verify_raw.txt)) compiles **all 9 payloads × 4 targets = 36 compilations** with **0 custom C++ passes**, **`0` `memref.alloc`**, **`0` `malloc`**, and **`0` `memrefCopy`**:

| New Region 3 Payload | Pipeline | Target | `memref.alloc` | `malloc`/`Copy` | Codegen Output |
|---|---|---|---:|---:|---|
| `xc_gga_kernels` (`15` funcs / `13` kernels) | `cpu_memory_bound` | `x86_avx512` | `0` | `0` | `2,976` asm LOC, `443` `zmm` SIMD insns |
| `xc_gga_kernels` (`15` funcs / `13` kernels) | `cpu_memory_bound` | `x86_avx2` | `0` | `0` | `1,357` asm LOC, `155` `ymm` SIMD insns |
| `xc_gga_kernels` (`15` funcs / `13` kernels) | `cpu_memory_bound` | `arm_sve` | `0` | `0` | `808` asm LOC, `134` SVE `z*.d` SIMD insns |
| `xc_gga_kernels` (`15` funcs / `13` kernels) | `gpu_fused_compute` | `nvidia_gpu` (`sm_80`) | `0` | `0` | **`13` `.visible .entry` kernels**, `64` FP64 ops, `1,959` PTX LOC |

*(All 32 prior vdW / conceptual compilations continue to pass identically: **36 / 36 PASS**.)*

---

## 4. Verification, Memory-Traffic Audit, & Production-Scale Benchmarks

### 4.1 Lightweight Correctness & Sanitizer Verification

| Check | Scope / Configuration | Result |
|---|---|---|
| **ASan + UBSan Legality Suite** ([test_region3_xc_legality.c](tests/test_region3_xc_legality.c)) | `-Wall -Wextra -Werror`, `OMP_NUM_THREADS=1,2,4`, `n ∈ {0,1,17,63,64,65,199,1024,4123}`, all 13 kernels, `drho_cutoff` clamping, Nyquist zeroing, NaN-poison overwrite | **PASS (all 3 thread counts)**, `max_err = 7.105e-15`, `0` sanitizer errors |
| **Fortran `MLIR_PILOT=OFF` Check** | `gfortran 15.2.0` syntax check of `src/xc/{xc_util,xc_rho_set_types,xc}.F` without `-D__MLIR_PILOT` | **0 errors, 0 warnings** (100% untouched baseline ABI) |
| **`cp2k-dev check`** | `tric_unit`, `tric_golden`, 3 Fortran unittests, `QS/regtest-tric`, `QS/regtest-gpw-2-1` | **100% PASS** |
| **CP2K XC/GPW/LibXC/vdW Regtests** (`CP2K_MLIR_XC=1`) | `QS/regtest-dft-vdw-corr-1` (`2×2T`: `10/10`), `QS/regtest-gpw-2-1/2-2` + `regtest-dft-vdw-corr-3` (`2×1T`: `40/40`), `QS/regtest-gpw-3/4` (`2×2T`: `97/97`), `QS/regtest-gpw-9` (`2×1T`: `17/17`) | **164 / 164 CORRECT (`0` FAILED, `0` WRONG)** |
| **Slab `4×1T`/`4×2T` Sanity (`180×180×375`)** | `optB86b-vdW` UKS (`4×1T`, `4×2T`), `PBE` UKS (`4×1T`), `PBE` RKS (`4×1T`) | `\|ΔE\| ≤ 8.53e-14 Ha` (`0.00e+00` PBE RKS), `max\|ΔF\| ≤ 8.88e-14 Ha/Bohr`; local XC **`1.23×–1.77×`**; PBE UKS RSS **`-73 MB/rank`** |

### 4.2 Standalone Kernel Speedup & Valgrind Cachegrind Memory-Traffic Audit

Measured via [bench_region3_xc_traffic.c](tests/bench_region3_xc_traffic.c) ([microbench raw](benchmarks/region3_xc_microbench_raw.txt), [Cachegrind raw](benchmarks/region3_xc_cachegrind_raw.txt)):

**Native Zen 5 AVX-512 (`1T`, `N = 1,843,200` = exact `256×256×450 / 16` rank slice, 10 reps):**

| XC Computational Chain | Unfused Baseline | Region 3 MLIR | Speedup |
|---|---:|---:|---:|
| `pre_optb86b_vdw` (`5 → 1` pass, `17N → 11N`) | `5.522 ms` | **`4.049 ms`** | **`1.36×`** |
| `pre_pbe_vdw` (`6 → 1` pass, `24N → 12N`) | `6.716 ms` | **`4.346 ms`** | **`1.55×`** |
| `post_optb86b` (`11 → 3` passes, `36N → 22N`) | `9.392 ms` | **`6.311 ms`** | **`1.49×`** |
| `post_pbe` (`24 → 3` passes, `75N → 27N` + 3 grids elim) | `18.721 ms` | **`7.180 ms`** | **`2.61×`** |
| `post_rks` (`7 → 1` pass, `18N → 8N`) | `3.875 ms` | **`1.797 ms`** | **`2.16×`** |
| `ig_mul_ortho_6x` (no `g_vec`, no dead `pw_zero`) | `16.456 ms` | **`9.472 ms`** | **`1.74×`** |

**Deterministic Valgrind Cachegrind (`AVX2 znver2` control, `N = 524,288`, `3` reps, `LL = 4 MiB` per-rank L3 slice, all 6 chains combined):**

| Hardware Counter | Unfused Baseline | Region 3 MLIR | Reduction |
|---|---:|---:|---:|
| `I refs` (instructions executed) | `391,727,019` | **`241,049,451`** | **`-38.5%`** |
| `D refs` (data reads + writes) | `181,693,599` | **`89,423,844`** | **`-50.8%`** |
| `D1 misses` (L1D misses) | `47,208,189` | **`30,511,735`** | **`-35.4%`** (`rd -48.3%`) |
| **`LLd misses` (DRAM cache-line traffic)** | `38,963,288` | **`22,251,486`** | **`-42.9%`** (**`rd -52.6%`**) |

### 4.3 Production-Scale Milestone Validation (`256×256×450`, `16×1T` & `8×2T`, 2 Interleaved Reps)

Single milestone production-scale run ([raw log](benchmarks/region3_xc_prodscale_raw.txt), 5 KS builds + atomic forces, warm FFTW wisdom, pinned cores):

| Workload & Topology | Variant | `CP2K` Max Rank (s) | `xc_vxc_pw_create` Max (s) | Local XC `avg` / `max` (s)\* | `xc_vxc` Self (s) | `rho_set` Self (s) | Peak RSS / Rank | `\|ΔE_tot\|` (Ha) | `max\|ΔF\|` (Ha/Bohr) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`optB86b-vdW` `16×1T`** | `BASE` (`VDW=0, XC=0`) | `36.245` (`±0.10`) | `9.770` | `2.532` / `2.912` | `0.510` | `0.412` | `1,519 MB` | ref | `2.04e-14` |
| **`optB86b-vdW` `16×1T`** | `R2` (`VDW=1, XC=0`) | `34.255` (`±0.03`) | `9.832` | `2.540` / `2.946` | `0.515` | `0.425` | `1,866 MB` | `1.02e-12` | `2.11e-14` |
| **`optB86b-vdW` `16×1T`** | **`R2+R3` (`VDW=1, XC=1`)** | **`32.959` (`±0.14`)**<br>**`1.039×` vs R2 (`-3.8%`)**<br>**`1.100×` vs BASE (`-9.1%`)** | **`8.896`**<br>**`1.105×` (`-9.5%`)** | **`1.849` / `2.111`**<br>**`1.396×` (`-28.3%`)** | **`0.018`**<br>**`28.6×`** | **`0.311`**<br>**`1.37×`** | `1,866 MB` (`+0`) | `9.66e-13`<br>(`5.68e-14` vs R2) | `2.44e-14` |
| **`optB86b-vdW` `8×2T`** | `R2` (`VDW=1, XC=0`) | `33.064` (`±0.06`) | `10.052` | `2.556` / `2.963` | `0.492` | `0.535` | `3,530 MB` | `2.27e-13` | `1.49e-14` |
| **`optB86b-vdW` `8×2T`** | **`R2+R3` (`VDW=1, XC=1`)** | **`31.977` (`±0.14`)**<br>**`1.034×` (`-3.3%`)** | **`9.156`**<br>**`1.098×` (`-8.9%`)** | **`1.862` / `2.071`**<br>**`1.431×` (`-30.1%`)** | **`0.037`**<br>**`13.3×`** | **`0.292`**<br>**`1.83×`** | **`3,500 MB`** (`-30 MB`) | **`0.00e+00`** | `2.11e-14` |
| **`PBE` UKS `16×1T`** | `XC=0` (Baseline) | `24.516` (`±0.03`) | `10.372` | `3.028` / `3.485` (`+0.369` `axpy/zero`) | `0.725` | `0.748` | `1,189 MB` | ref | `2.91e-14` |
| **`PBE` UKS `16×1T`** | **`XC=1` (Region 3)** | **`22.873` (`±0.25`)**<br>**`1.072×` (`-6.7%`)** | **`8.832`**<br>**`1.174×` (`-14.8%`)** | **`1.919` / `2.192`**<br>**`1.590×` (`1.758×` incl. `axpy/zero`)** | **`0.019`**<br>**`38.2×`** | **`0.241`**<br>**`3.10×`** | **`1,147 MB`**<br>**`-42 MB/rank` (`-672 MB/node`)** | **`5.68e-14`** | `2.64e-14` |

*\*Local XC = sum of self times of `xc_vxc_pw_create`, `xc_rho_set_and_dset_create`, `xc_pw_gradient_spin_paired`, and `xc_pw_divergence_spin_paired`. On `PBE` UKS, Region 3 additionally eliminated `0.317 s` of `pw_axpy` (`1.127 → 0.810 s`) and `0.052 s` of `pw_zero` (`0.260 → 0.208 s`), bringing total local XC speedup from `3.854 s → 2.192 s` (**`1.758×`**). Remaining `xc_pw_gradient_spin_paired` (`0.86 s`) and `xc_pw_divergence_spin_paired` (`0.92 s`) self-times match the Zen 5 DDR5 memory-bandwidth roofline (~99% utilization).*

---

## 5. Eight-Metric Scorecard (Regions 1 → 2A+2B → 3 Comparison)

| Metric | Region 1 (`vdW_energy_half`) | Region 2A + 2B (vdW Module, Consolidated) | **Region 3 (GPW XC GGA Pipeline)** |
|---|---|---|---|
| **1. End-to-end speedup** | `vdW_E`: `1.39×` (`1.22→0.88 s`); CP2K `~1.01×` | `vdW` module: **`1.278×`** (`16×1T`), **`1.269×`** (`4×2T`); CP2K **`1.058×`** | **PBE UKS `16×1T`**: CP2K **`1.072×`** (`-6.7%`), `xc_vxc` **`1.174×`**, local XC **`1.758×`**<br>**optB86b `16×1T`**: CP2K **`1.039×`** (`-3.8%`; **R2+R3 combined `1.100×`, `-9.1%`**), `xc_vxc` **`1.105×`**, local XC **`1.396×`**<br>**optB86b `8×2T`**: CP2K **`1.034×`**, `xc_vxc` **`1.098×`**, local XC **`1.431×`** |
| **2. New payload LOC** | `422` (superseded by generator) | `689` (`gen_vdw_payloads.py`, `4` vdW payloads) | **`477`** (`gen_xc_payloads.py` generating `569` LOC / `15` funcs) + `41` shared `mlir_gen_common.py` (`-21` vdW LOC) |
| **3. New transform / pipeline LOC** | `571` (initial Schedule Library) | `0` (`100%` reuse) | **`+31` LOC** (`mem_interleaved` AoS pattern in `producer_consumer_fusion.mlir` `+25`, `vector_reduction.mlir` `+3`, `cpu_memory_bound.mlir` `+2`, `buffer_elimination.sh` `+1`; **`0` custom C++ passes**) |
| **4. New target-specific LOC** | `152` (4 targets: AVX-512, AVX2, SVE, GPU) | `0` (`O(1)` across 4 targets) | **`+2` LOC** (`nvidia_gpu.mlir` `+2`; **`0` LOC** in `x86_avx512`, `x86_avx2`, `arm_sve`; fixed missing `-mtriple` in x86 `.env`) |
| **5. Existing schedule reuse** | Baseline library creation | `100%` (within vdW) | **`94.6%` overall** (`571 / 604` Schedule Library LOC unchanged): **`100%` reuse** for all 11 real-space `mem_producer_consumer` kernels; small reusable `+31` LOC extension for fixed-stride AoS `mem_interleaved` |
| **6. Intermediate buffer / traffic elimination** | Eliminates `K[20,20]`, `U[4,20]` (`0` `memref.alloc`) | Eliminates `20×` per-step alloc/free + `thetas` pack/unpack (`LAYOUT=1`) | **PBE UKS**: eliminates **3 full-grid `pw_to_deriv_rho` buffers (`-42 MB/rank` / `-672 MB/node`)**, `24 → 3` passes (`-64%` Post-LibXC traffic); **Cachegrind `LLd` misses `-42.9%`**, `D refs -50.8%`, **`0` heap allocs** |
| **7. Development time & host glue** | ~1 session (`~350` C/Fortran glue) | Multi-stage (`~2,820` C+Fortran glue) | **~2.5 hours**; **`438` C LOC** (`cp2k_mlir_xc.{h,c}` + `38` shared `cp2k_mlir_common.h`) + **`~500` net Fortran LOC** (`src/xc/*.F`) — **`2.7×` less glue than Region 2 vdW** |
| **8. Numerical regression** | `max\|ΔE\| < 1e-13`, `max\|ΔF\| < 1e-14` | `max\|ΔF\| ≤ 7.4e-14`, `30/30` vdW regtests | **Zero regression**: `max_err = 7.11e-15` (ASan/UBSan 1T/2T/4T), **`164/164` CP2K regtests OK**, production `\|ΔE\| ≤ 5.68e-14 Ha` (`0.00` on `8×2T`/RKS), `max\|ΔF\| ≤ 2.64e-14 Ha/Bohr` |

### Cross-Module Generalization Verdict

Region 3 directly tested the open question from Region 2 (*"Does O(1) backend cost and schedule reuse generalize beyond vdW?"*):
- **Confirmed for unit-stride / broadcast / 2D-interleaved elementwise chains**: All 11 real-space XC kernels (`xc_grad_norm_*`, `xc_div_norm_*`, `xc_post_mul_pack_*`, `xc_post_div_scale_rks`) compiled across **all 4 targets (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu`)** with **100% reuse (`0` new transform/target LOC)** and **0.99×–1.06× parity with hand-fused Clang `-O3`**!
- **Nuance uncovered & cleanly resolved**: Fixed-stride AoS loads (`g_hat(3, ng)`, `z(2, ng)`) exposed a genuine MLIR 20 limitation (`linalg` vectorization emits slow `vgather` instead of contiguous loads + permutes). Adding a **31-LOC general `mem_interleaved` transform** solved it permanently across all 4 targets with `+0` CPU target LOC and `+2` GPU LOC — demonstrating how the Schedule Library grows **incrementally and sub-linearly** as genuinely new computational idioms appear.

---

## 6. Next Major Optimization Target Assessment: Grid Collocate / Integrate (`src/grid/`)

As requested, we audited `src/grid/cpu/` (`3,130` LOC) and `src/grid/gpu/` (`4,354` LOC) against both our slab timings and large condensed-phase CP2K profiles to give an honest, engineering-grounded assessment of **Grid Collocate/Integrate** as **Region 4**.

### 6.1 Measured Runtime Share & Workload Dependence

| Workload Class | `grid_collocate_task_list` + `grid_integrate_task_list` | Share of CP2K | Dominant Remaining Hotspots |
|---|---:|---:|---|
| **CuPc-on-ice vacuum slab** (`256×256×450`, 32–70 atoms, `16×1T`) | `0.238 s + 0.094 s = 0.332 s` | **`0.97%`** | 3D FFTs (`fft3d_ps` `13.0 s` = `38%`), vdW FFTs (`7.9 s`), `rs_pw_transfer` (`3.7 s`) |
| **921-atom CuPc/ice slab (`ileqm`, `32×1T`, [hotspot-report.md](hotspot-report.md))** | `15.08 s + 16.56 s = 31.64 s` | **`19.7%`** | **#1 local compute hotspot in CP2K** |
| **Dense bulk condensed phase (`H2O-512` / `H2O-2048` TZVP/DZVP)** | Typical `25%–45%` of total SCF time | **`25%–45%`** | Grid collocate/integrate + DBCSR + FFT |

**Critical scoping insight**: A Region 4 Grid pilot MUST benchmark on a **dense condensed-phase workload** (e.g., `H2O-128` / `H2O-512` `TZV2P` or the 921-atom slab, where `lp = 3..6` accounts for `>90%` of tasks — even in our CuPc grid stats, `lp=4` is `48.7%`, `lp=3` is `29.9%`, and `lp=5` is `13.8%`!), NOT the 32-atom vacuum slab where grid tasks are `<1%`.

### 6.2 Anatomy of `src/grid/cpu/grid_cpu_collint.h` (Where MLIR Can & Cannot Win)

CP2K's `src/grid/` currently maintains **`7,484` LOC across duplicated CPU/GPU backends** implementing the same 4-stage separable Gaussian contraction `cab ↔ cxyz ↔ cxy ↔ cx ↔ grid`:

| Stage in `grid_cpu_collint.h` | Current CPU Implementation | Current Bottleneck / Status | MLIR Opportunity & Expected Gain |
|---|---|---|---|
| **1. `cab_to_cxyz`** (`L1388–1474`) | **9-deep nested scalar loop, `O(l^7)`**, `0` SIMD intrinsics, `memset(alpha)` + `memset(cxyz)` every task | **Unvectorized & algorithmically `O(l^7)`**; significant for `d`/`f` orbitals (`lp = 4..6`, Cu `3d`, `TZV2P`) | **HIGH (Genuine CPU + Multi-Target Win)**: Factorize 3D polynomial shift into 3 separable 1D contractions **`O(l^7) → O(l^4)`** + small static MLIR tensor contractions (`lp ∈ 0..6`), directly reusing `small_contraction` + `cpu_compute_bound`! |
| **2. `ortho_cxyz_to_cxy` & `ortho_cxy_to_cx`** (`L576–674`) | Scalar triangular loops (`lxp + lyp + lzp ≤ lp`), separate stack buffers `cxy`, `cx` | Unvectorized small contractions (`10`–`84` coeffs for `lp = 2..6`) | **MEDIUM–HIGH**: Fuse `cxyz → cxy → cx` across `(k1, k2)` / `(j1, j2)` symmetric pairs as static padded rectangular contractions per `lp ∈ {0..6}`, eliminating intermediate `cxy` buffer & unlocking AVX-512/AVX2/SVE SIMD. |
| **3. `ortho_cx_to_grid`** (`L95–465`) | **Already heavily hand-tuned**: `~375` LOC of hand-written AVX-512 (`ortho_cx_to_grid_avx512_strip`, 16 `zmm` accumulators across 4 grid rows) + AVX2 intrinsics; **zero ARM SVE**; separate `4,354` LOC CUDA/HIP in `src/grid/gpu/` | **Hard to beat on x86 AVX-512** (only small gains from eliminating the `16→8→4→scalar` tail waterfall via `vector.mask` and `pol` precomputation fusion) | **STRATEGIC MULTI-TARGET UNIFICATION**: Single parametric MLIR generator replacing 375 LOC x86 intrinsics + adding native ARM SVE + CUDA PTX from one mathematical definition; realistic x86 AVX-512 target is **parity (`0.95×–1.10×`)**, with major wins on **ARM SVE / portability / maintainability**! |
| **4. `sections` / `map` / `sphere_bounds` / `touched_z`** (`L680–827`) | Control-flow & periodic wrap index computation | Irregular spherical chord bounds & periodic boundary wrapping (`kg1, kg2, jg1, jg2`, `sections[0]`) | **Keep in C host driver**: Retain `sections[0]` homogeneous-chord splitting in C so MLIR only sees clean, alias-free contiguous grid chords `(lp, span, pol_x, cx, g0..g3)`! |

### 6.3 Required Schedule Library Extensions for Region 4

Unlike Region 3 XC (`94.6%` immediate reuse), Region 4 Grid requires **two genuinely new, high-value compiler capabilities** in our Schedule Library:
1. **Dynamic-Span Masked Vectorization (`vector.mask`)**:
   - Spherical chord spans `span = istop - istart + 1` vary dynamically (`1..48` grid points) inside every `(k, j)` row.
   - Requires extending `transforms/` with upstream `transform.structured.vectorize` using `vector_sizes [VF]` + `vector.mask` (lowering to AVX-512 `k`-masks and ARM SVE `p`-predicates!), eliminating the manual `16 → 8 → 4 → scalar` cascade in `grid_cpu_collint.h:413-470`.
2. **Parametric Small-Contraction Specialization (`lp ∈ {0..6}`) + Separable `O(l^4)` Factorized Contractions**:
   - Can directly reuse our existing `small_contraction` + `register_tiling` + `cpu_compute_bound` transforms once `gen_grid_payloads.py` emits static-shape padded tensors for each `lp ∈ {0..6}`!

### 6.4 Recommendation for Region 4 Scoping

**Verdict: Proceed with Grid Collocate/Integrate (`src/grid/cpu/`) as Region 4 in two cleanly gated phases**, benchmarked on a dense condensed-phase workload (`H2O-128`/`H2O-512` `TZV2P` + CuPc `3d` tasks):
- **Phase 4A (High-ROI Compute Win, Minimal New Infra)**: Implement separable `O(l^4)` `cab_to_cxyz` + fused `cxyz → cxy → cx` in `gen_grid_payloads.py` reusing `cpu_compute_bound` / `small_contraction` — directly accelerates CP2K's currently unvectorized scalar loops on high angular momentum (`lp = 3..6`).
- **Phase 4B (Schedule Library Advancement & Multi-Target Unification)**: Add upstream `vector.mask` dynamic-span vectorization to the Schedule Library and express `ortho_cx_to_grid` (`collocate` + `integrate`) parametrically across `x86_avx512`, `x86_avx2`, `arm_sve`, and `nvidia_gpu` — targeting parity (`≥0.95×`) with hand-tuned AVX-512 while unlocking ARM SVE and unifying CPU/GPU math definitions.
- *(Note: On vacuum-slab workloads like CuPc-on-ice, after Region 2 vdW + Region 3 XC combined deliver **`-9.1%` full CP2K**, the remaining dominant time is 3D FFTs `fft3d_ps` (`38%`) and `rs_pw_transfer` (`10.7%`), which are FFTW3/MPI communication-bound and intentionally outside MLIR's non-goal scope.)*
