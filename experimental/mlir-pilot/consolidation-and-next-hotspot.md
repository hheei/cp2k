# CP2K MLIR Pilot — Region 2 Consolidation, Maintenance Audit, & Next Hotspot Selection

**Branch**: `2026.2.1-mlir-pilot` (consolidating commit `d50f53f`)  
**Host**: AMD Ryzen 9 9950X (16c/32t, AVX-512), GCC/GFortran 15.2.0, OpenMPI 5.0.8, FFTW 3.3.10, MLIR/LLVM 20.1.2  
**Objective**: Eliminate payload duplication, redundant host glue, and copy-pasted layout adapters before expanding further; preserve existing performance and numerical accuracy; honestly evaluate the architectural complexity and maintenance cost of the Region 2 vdW pipeline; and identify the next significant CP2K hotspot best matched to our established compiler infrastructure.

---

## 1. Consolidation Actions & Exact Quantitative Delta (`d50f53f` → Consolidated)

All four layers of the pilot were audited and consolidated without altering any numerical algorithm, MPI decomposition, or fallback contract (`-DCP2K_USE_MLIR_PILOT=OFF` and `CP2K_MLIR_VDW=0` remain untouched).

| Layer | Before (`d50f53f`) | After Consolidation | Net Change | What Was Eliminated / Unified |
|---|---:|---:|---:|---|
| **Production MLIR payloads** | `2,873` LOC (`3` hand-unrolled Region 2 `.mlir` files) + `422` LOC (legacy Region 1 `.mlir`) = **`3,295` LOC** | **`689` LOC** (`1` pure-stdlib parametric generator: `schedule-library/generators/gen_vdw_payloads.py`) | **`-2,606` LOC (`-79.1%`)** | Single mathematical definition per operator generates all `B ∈ {4,8}`, `{first,add}`, `NQS_PAD ∈ {20,24}`, and Region 1 packed payloads cleanly. |
| **AOT build script** | `160` LOC (`2` divergent pipelines: legacy Region 1 + Region 2 Schedule Library) | **`99` LOC** (`scripts/build_mlir_kernels.sh`) | **`-61` LOC (`-38.1%`)** | Unified all 4 AOT objects (`vdw_energy_mlir.o`, `vdw_spline_batch_mlir.o`, `vdw_accum_batch_mlir.o`, `vdw_energy_inplace_mlir.o`) onto the **single reusable Schedule Library**. |
| **Schedule Library verification** | `28 / 28` (`7` payloads × `4` targets) | **`32 / 32`** (`8` payloads × `4` targets, incl. generated `vdw_energy_packed`) | **`+4` verified compilations** | `0` `memref.alloc`, `0` `malloc`, `0` `memrefCopy`, `0` new transform/target LOC across `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` (`sm_80` PTX). |
| **C host bridge + header** | `1,291` LOC (`2` files: `cp2k_mlir_vdw_bridge.c` `286` + `cp2k_mlir_vdw_r2_bridge.c` `1,005`) + `263` LOC `.h` = **`1,554` LOC** | **`1,050` LOC** (`1` cohesive file `cp2k_mlir_vdw_bridge.c`) + `250` LOC `.h` = **`1,300` LOC** | **`-254` LOC (`-16.3%`)** | Merged into 1 file; unified `run_energy_half_common` + `compute_spline_weights` + `compute_ray_yz`; collapsed 4× duplicated AVX-512/AVX2 shuffle blocks into 3 inline helpers; unified 4 `rtile_{fw_scatter,bw_gather}_{split,outer}` functions into 2 layout-parameterized ABI calls. |
| **Fortran host glue (`src/qs_dispersion_nonloc.F`)** | `4,239` LOC | **`4,148` LOC** | **`-91` LOC net** | Eliminated all 4 verbatim copy-paste blocks via shared `vdw_r2c_prepare_rho_drho` (Stage 1), `vdw_r2c_scatter_vxc` (Stage 8), `vdw_r2c_div_hpot` optional aliased buffers + `vdw_r2c_div_hpot_bw` (collapsing `vdw_r2c_div_hpot_opt` from `258 → ~130` LOC), `vdw_r2c_batch_prep`, and unified `BIND(C)` interfaces. |
| **Tracked generated IR (`ir/vdw_*`)** | `96,595` lines across `24` generated intermediate files | **`0` lines** (regenerated in `1.36 s` at build time; Phase 3 reference `ir/00..06` preserved) | **`-96,595` lines** | Removes repository bloat and diff noise; `run_standalone_bench.sh` / `run_microarch_analysis.sh` now build into `$BUILD_TMP`. |

*(Total `git diff --stat d50f53f`: `-99,165` net lines across `39` files; total CP2K core diff vs `213fd76`: `+1,480 / -102` lines across `5` files, 100% isolated behind `#if defined(__MLIR_PILOT)` or clean shared helpers.)*

---

## 2. Empirical Investigation of Manual Layout Transformations (FFTW3 ↔ MLIR Boundary)

Before retaining any hand-written SIMD inside `cp2k_mlir_vdw_bridge.c`, we empirically probed three alternatives for the `rtile_fw_scatter` / `rtile_bw_gather` FFTW3 boundary adapter (`4×B` interleaved-complex ↔ split-complex transpose + 64B-aligned non-temporal store):

1. **Naive MLIR `vector.transpose <8x8xf64>` + `vector.store {nontemporal = true}` (LLVM/MLIR 20.1.2)**:
   - `mlir-opt` emitted **0 `vmovntpd`** instructions (`nontemporal` attribute was ignored during `vector-to-llvm` lowering) and spilled heavily (`~700` assembly lines, 64-byte stack spills).
2. **MLIR `vector.transpose <4x4xf64>` with Transform Dialect `lower_transpose lowering_strategy = "shuffle_16x16"`**:
   - Lowered cleanly to **61 lines of zero-spill AVX2 register shuffles** (`vunpcklpd`/`vunpckhpd`/`vblendps`), confirming MLIR 20 can generate register-clean 4×4 transposes.
   - **Blocking gap**: MLIR 20 still lacks x86 `vmovntpd` (`nontemporal`) lowering on `vector.store` (critical on `16×1T` / `8×2T` to avoid RFO write-allocate DRAM traffic on the `4.7 GB` `thetas` array), and still requires a C wrapper for runtime `64B`/`32B`/`8B` alignment guards and `nx % 4` tails.
3. **Portable C loop (`for (c = 0; c < bcur; c++)` with runtime `bcur`) on a `400×360×625` rank slice (1T)**:
   - Hand-written 4×4 SIMD helpers: **`fw = 7.83 ms, bw = 17.34 ms (total = 25.17 ms)`**.
   - Portable runtime-bounded C loop: **`fw = 14.28 ms, bw = 140.24 ms (total = 154.52 ms — 6.1× slower)`**, because GCC cannot SLP-vectorize or register-block a runtime-bounded `4×bcur` transpose.

**Engineering Decision**: Keep a compact, deduplicated C SIMD adapter (`load_deinterleave_t4x4`, `store_4rows_avx2`, `gather_t4x4_interleave`, `~65` LOC of helpers) at the FFTW3 boundary rather than introducing a slower portable loop or an over-engineered MLIR lowering workaround. `objdump` verification confirms 100% inlining into AVX-512 `vmovntpd %zmm` instructions (`70 GB/s` single-thread DRAM streaming on a `1.085 GB` slice).

---

## 3. Architectural Complexity & Maintenance Cost Evaluation of the VDW Pipeline

An honest code-ownership breakdown of the consolidated Region 1 + 2A + 2B vdW pipeline reveals where complexity actually concentrates:

| Subsystem | Consolidated LOC | Share of Pilot | Maintenance Burden | Root Cause |
|---|---:|---:|---|---|
| **Reusable Schedule Library** (`transforms/` `361` + `targets/` `152` + `pipelines/` `58`) | **`571`** | **14%** | **Low** | 100% upstream MLIR 20 Transform Dialect + passes (`0` custom C++ passes); reused verbatim across 8 payloads × 4 targets (`32/32`). |
| **Parametric Payload Generator** (`gen_vdw_payloads.py`) | **`689`** | **17%** | **Low–Medium** | Pure Python stdlib; 1 mathematical source per operator. Adding `RVV10` (`NQS=10`) or changing a spline formula is a 1-place edit. |
| **Unified C ABI & SIMD Layout Bridge** (`cp2k_mlir_vdw_bridge.c` + `.h`) | **`1,300`** | **32%** | **Medium–High** | Carries scalar tails (`n_plane % 64`, `nqs ≠ 20`), 64-pt vacuum fast-path, Region 1 `pack/unpack` fallback, AND Region 2B SIMD `4×4` transpose + `sfence`. |
| **Fortran Persistent Workspace & Batched MPI/FFTW Glue** (`qs_dispersion_nonloc.F`, `qs_dispersion_types.F`, `fftw3_lib.F`) | **`~1,520`** *(net core diff)* | **37%** | **High** | Owns persistent slab lifetimes (`ws_slab_a` aliasing `rho_t ↔ potential_t`, dead `thetas ↔ div_h/tmp_h`), batched `MPI_Alltoallv`, ray-tiled FFTW3 plans, and 6 runtime checkpoint toggles. |

### Key Architectural Takeaways & Productionization Guidance

1. **Host orchestration — not MLIR — is ~70% of the code**: Writing and compiling MLIR compute kernels via the Schedule Library is now cheap and highly portable (`571` shared infrastructure LOC + `~170` generator LOC per operator family). The dominant maintenance cost comes from **data-flow co-design across CP2K's Fortran/MPI/FFTW3 boundaries** (persistent slab lifetime management, 32-bit MPI count overflow guards, `r_tile` scratch buffers, and FFTW3 ↔ MLIR layout adapters).
2. **Complexity-Adjusted ROI: `CP2_b8` (`LAYOUT=0`) vs `CP3_b8_p24` (`LAYOUT=1`)**:
   - Reusing our committed 5-topology benchmarks ([region2-report.md](region2-report.md)), **`CP2_b8` (`LAYOUT=0`, `channel_outer`) already captures `97–100%` of the production-scale speedup under 16-core DDR5 saturation**:
     - `16×1T` (`256×256×450`): `CP2_b8 = 10.380 s (1.278×)` vs `CP3_b8_p24 = 10.520 s (1.261×)` — `CP2_b8` is **faster** and uses **`-63 MiB/rank` less Peak RSS**.
     - `4×2T` (`180×180×375`): `CP2_b8 = 6.121 s (1.269×)` vs `CP3_b8_p24 = 6.174 s (1.258×)` — `CP2_b8` uses **`-80 MiB/rank` less RSS**.
     - `2×4T` (`180×180×375`): `CP2_b8 = 6.410 s (1.308×)` vs `CP3_b8_p24 = 6.514 s (1.287×)` — `CP2_b8` uses **`-192 MiB/rank` less RSS**.
   - **`CP3_b8_p24` (`LAYOUT=1`, zero-pack `split_complex`)** provides its `+1.6%` to `+2.8%` edge over `CP2_b8` only in unsaturated `4×1T` (`7.810 vs 7.935 s`) and `8×2T` (`11.066 vs 11.380 s`), at the cost of `~550` LOC of extra C/Fortran layout glue (`rtile` SIMD transpose, `sfence`, `ws_kernel_pad`, `pad20/24` variants) and `+63–121 MiB/rank` padding RSS.
   - **Recommendation**: Retain both in this experimental branch (already unified behind one bridge and one generator), **but if upstreaming a CPU-only production path into CP2K**, shipping `CP2_b8` (`LAYOUT=0`) + `CP2K_VDW_PERSIST_THETAS=0|1` eliminates ~45% of the host-glue surface while retaining 97–100% of 16-core production speedup. Reserve `LAYOUT=1` (`split_complex` zero-pack) for GPU HBM execution (where avoiding an extra global-memory pack/unpack pass pays off decisively) or unsaturated 1T nodes.
3. **Runtime Knob Hygiene**: The 6 `CP2K_VDW_*` env vars were essential for single-binary checkpoint attribution; for steady-state production use, collapsing to **two** user-facing switches (`CP2K_MLIR_VDW=0|1` and `CP2K_VDW_MEMORY_SAVER=0|1` mapping to `PERSIST_THETAS=0`) would eliminate branching complexity across `qs_dispersion_nonloc.F`.

---

## 4. Post-Consolidation Verification & Preservation Check

Following our lightweight verification policy (reusing committed 5-topology multi-rep benchmarks in `benchmarks/region2_*_raw.txt`), every layer was re-verified on the consolidated build:

| Verification Check | Scope / Topology | Result vs `d50f53f` Baseline |
|---|---|---|
| **Schedule Library Matrix** (`verify_schedule_library.sh`) | `8` payloads × `4` targets (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` `sm_80`) | **32 / 32 PASS**, `0` `memref.alloc`, `0` `malloc` ([schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)) |
| **ASan + UBSan Legality Suite** (`test_region2_legality.c`, `-Wall -Wextra -Werror`) | `OMP_NUM_THREADS=4`, `pad20/24`, `eo=0/1`, `nx∈{2..64}`, knots/vacuum/NaN-poison, 64B/32B/8B alignment | **ALL 3/3 SUITES PASS**, `0` sanitizer errors |
| **Region 1 Unified Standalone** (`run_standalone_bench.sh`, `REPS=3`) | AVX-512 + AVX2 schedules compiled via unified Schedule Library | **10 / 10 PASS** on both targets; kernel **`78.21 ms` (`52.3 GFLOP/s`)**, region `1T/4T/8T = 125.1 / 34.5 / 19.2 ms` (matches Phase 5) |
| **Fortran `-Warray-temporaries` & `OFF` Build** | `gfortran 15.2.0` syntax check with/without `-D__MLIR_PILOT` | **`0` MLIR/bridge array-temporary warnings; `OFF` build `0` warnings** |
| **`cp2k-dev check`** | `vdw` + `core` + `tric` (`tric_unit`, `tric_golden`, 3 Fortran unittests, `regtest-tric`, `regtest-gpw-2-1`) | **43 / 43 regtests OK + 2 / 2 CTest PASS** |
| **`cp2k-dev test vdw --level verify`** | `2×1T`, `2×2T`, plus `CP2K_MLIR_VDW=0` `2×1T` (`check`) | **`30/30` (`2×1T`) + `30/30` (`2×2T`) + `26/26` (`VDW=0`) — 100% OK** |
| **1-Rep `4×1T` Preservation Check** (`180×180×375`) | `CP0a_base` vs `CP3_b8_p24` | `CP0a = 10.109 s` (ref `10.099 s`), `CP3_b8_p24 = 7.848 s` (`1.288×`, ref `7.810 s`), `vdW_E = 0.842 s`, **`max\|ΔF\| = 1.710e-14`** (exact match) |
| **1-Rep `4×2T` Preservation Check** (`180×180×375`) | `CP0a_base` vs `CP2_b8` vs `CP3_b8_p24` | `CP0a = 7.760 s` (ref `7.766 s`), `CP2_b8 = 6.188 s` (ref `6.121 ± 0.076 s`), `CP3_b8_p24 = 6.163 s` (ref `6.174 s`, `vdW_E = 0.619 s`), **`max\|ΔF\| ≤ 7.37e-14`** |

---

## 5. Next Significant CP2K Hotspot Analysis & Selection

Using the full `TIMING` profiles from both the **921-atom CuPc/ice production slab (`ileqm`, 32×1T, `160.98 s`, [hotspot-report.md](hotspot-report.md))** and our **post-Region-2 `256×256×450` slab (`prodscale_r16x1`, 16×1T, `34.16 s`)**, we audited five concrete non-vdW (and vdW-extension) candidates directly in CP2K's source tree against our established Schedule Library (`cpu_compute_bound`, `cpu_memory_bound`, `gpu_fused_compute` + `gen_*.py` parametric generator).

### 5.1 Candidate Audit Summary

#### Candidate 1 — GPW XC GGA Real-Space & Spin-Paired Operator Chains (`src/xc/`) **[RECOMMENDED NEXT TARGET — Region 3]**
- **Exact source locations**:
  - Pre-LibXC chain: `src/xc/xc_rho_set_types.F:938-969` (`norm_drhoa`, `norm_drhob` loops) + `src/xc/xc.F:580-604` (`drho_tot = drhoa + drhob` via 3× `xc_add_r1d` calls).
  - Post-LibXC chain: `src/xc/xc.F:3787-3880` (`divide_by_norm_drho` — 3× `OMP PARALLEL WORKSHARE` passes creating a `22.5 MB` `ifx` temporary), `src/xc/xc.F:651-654, 723-742` (6× `xc_mul_deriv` + 6× `pw_axpy`), and `src/xc/xc_util.F:149-171, 451-480` (3× `xc_pack_r2c_pair` + `xc_unpack_c2r_pair`).
- **Measured runtime impact**:
  - Full `xc_vxc_pw_create`: **`18.45 s` (`11.5%` of `ileqm`)** and **`9.78 s` (`28.6%` of `prodscale_r16x1`)**, of which ~55% is 3D FFTs and ~15–30% is external `libxc_lsd_eval`.
  - Addressable local pointwise self-time (`xc_vxc_pw_create` self `0.50 s` + `xc_rho_set_and_dset_create` self `0.41 s` + `xc_pw_gradient_spin_paired` self `1.02 s` + `xc_pw_divergence_spin_paired` self `0.97 s`): **`2.90 s` (`8.5%` of `prodscale_r16x1`)**, **`~1.0–1.8 s`** on `ileqm`, and **`~2.5 s`** on `sccpu`.
- **Cross-operator fusion & buffer elimination**:
  - **Pre-LibXC Fused Island**: Fuse `drhoa(1..3)` + `drhob(1..3)` → `(norm_drhoa, norm_drhob, drho_tot(1..3))` into **1 streaming pass** instead of 5 separate grid passes (`-60%` DRAM traffic = `-135 MB/KS-step` on `400×360×625`).
  - **Post-LibXC Fused Island**: Fuse `divide_by_norm_drho` (`deriv_norm_drho`, `deriv_norm_drhoa`, `deriv_norm_drhob`) → `xc_mul_deriv` (×6) → `pw_axpy` (`pw_to_deriv_rho + pw_to_deriv_s`, ×6) → `xc_pack_r2c_pair` (×3) into **1 fused pass per Cartesian direction `idir=1..3`** directly producing the `tmp_c` input to `pw_transfer(tmp_c, tmp_g)`!
  - Eliminates **`16 → 3` full-grid passes** (**`~750 MB/KS-step`** of intermediate DRAM traffic on `400×360×625`!), eliminates in-place mutation of `drhoa/b` and `deriv_data` temporaries, and eliminates the `ifx` `WORKSHARE` stack temporary (`xc.F:3840`).
- **Fit to established MLIR infrastructure**:
  - **100% direct reuse of `cpu_memory_bound` + `gpu_fused_compute`** (`0` new transform LOC, `0` new target LOC, `0` custom C++ passes — `xc_postprocess.mlir` is already verified across all 4 targets in our 32/32 matrix!).
  - **Cleanest possible boundaries**: 100% rank-local contiguous 1D/3D `REAL(dp)` slabs, **zero MPI inside the fused islands**, **zero FFTW3 layout mismatch** (outputs directly into CP2K's native `tmp_c` complex PW array!), and tiny host glue (`~250–350` LOC vs `2,530` LOC for Region 2 vdW!).
  - **Proves cross-module generalization**: Tests our Schedule Library and parametric generator (`gen_xc_payloads.py`) on a **completely independent CP2K subsystem (`src/xc/`)**, directly answering the user's open validation question on whether our O(1) backend cost and schedule reuse generalize beyond vdW!

#### Candidate 2 — GPW Grid Collocate / Integrate (`src/grid/cpu/`) **[HIGHEST RUNTIME / STRATEGIC MULTI-BACKEND TARGET — Region 4]**
- **Exact source locations**: `src/grid/cpu/grid_cpu_collocate.c:148-252`, `src/grid/cpu/grid_cpu_integrate.c:44-152`, `src/grid/cpu/grid_cpu_collint.h:94-674` (`ortho_cx_to_grid_avx512/avx2`, `ortho_cxy_to_cx`, `ortho_cxyz_to_cxy`) and `1388-1530` (`cab_to_cxyz`, `cab_to_grid`).
- **Measured runtime impact**:
  - **`31.64 s` (`19.7%` of `ileqm` 921-atom walltime!)** (`grid_integrate_task_list` `16.56 s` + `grid_collocate_task_list` `15.08 s` — the **#1 local compute hotspot in CP2K** on large atomistic systems; only `0.33 s` on the 32-atom `prodscale` slab due to `~30×` fewer Gaussian pairs).
- **Honest technical assessment**:
  - **Where MLIR has genuine upside**: (1) `cab_to_cxyz` (`grid_cpu_collint.h:1438-1474`) is a **9-nested `O(l^7)` scalar loop** with zero SIMD intrinsics, and `ortho_cxyz_to_cxy` (`L647-674`) is an unvectorized triangular contraction; (2) CP2K currently maintains **three completely separate backends** (`src/grid/cpu/` `1,533` LOC of hand-written AVX2/AVX-512 intrinsics, `src/grid/gpu/` CUDA/HIP, and `src/grid/ref/`), so representing the separable `cab ↔ cxyz ↔ cxy ↔ cx ↔ grid` contractions parametrically in MLIR targets **multi-architecture single-source unification (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu`)**.
  - **Why it should be Region 4 (after XC), NOT Region 3**: The hottest leaf (`ortho_cx_to_grid_avx512_strip`, `L295-375`) is **already heavily hand-tuned AVX-512** with dynamic periodic-wrap sections (`map`/`sections`/`sphere_bounds`), non-rectangular triangular bounds (`lxp + lyp + lzp ≤ lp`), and pointer-aliasing hazards when small cubes wrap around periodic boundaries. Beating CP2K's hand-tuned AVX-512 leaf on x86 CPU requires **new compiler infrastructure** (masked/dynamic-trip-count vectorization + triangular loop contraction lowering + `lp ∈ {0..6}` specialized dispatch) that does NOT yet exist in our Schedule Library. It is a major, high-reward Region 4 milestone once XC validates cross-module reuse.

#### Candidate 3 — Non-Local vdW `get_q0_on_grid_vdw` + `spline_intervals` + `RVV10` (`src/qs_dispersion_nonloc.F:2508-2610`)
- **Measured runtime impact**: **`4.0–4.3 s` (`2.6%` `ileqm`)** (`0.55–0.80 s` on `prodscale_r16x1`).
- **Assessment**: Clean 100% rank-local 1D sweep with zero MPI and natural fusion of `get_q0_on_grid_vdw` → `spline_intervals` (eliminating a full-grid write/read of `q0_t`). **However**, its cycles are dominated by scalar transcendental `libm`/`libimf` calls (`cbrt`, `log`, `exp`, `pow`). Standard LLVM/MLIR 20 lowers `math.log`/`math.exp` to scalar libm calls unless we add a **vector math library lowering pass** (`-convert-math-to-libm` / LLVM `-vector-library=SLEEF|libmvec` / polynomial minimax approximation). Meanwhile, extending `gen_vdw_payloads.py` to support **`RVV10` (`NQS=10`)** is a trivial follow-up (~20 LOC in `gen_vdw_payloads.py`) once desired.

#### Candidate 4 — Implicit Poisson Direct Vacuum Solver (`src/pw/ps_implicit_methods.F:805-972`)
- **Measured runtime impact**: `1.34 s` (`3.9%` `prodscale_r16x1`), of which **`0.37 s`** is self time (`0.97 s` is 1 backward FFT).
- **Assessment**: Only a small local fusion (`DGEMV(QAinvxBt, lambda) + eta/ngpts + accurate_sum(density*v_new) + apply_B_sparse`). Too small (`<0.4 s` ceiling) to justify as a primary pilot; low priority.

#### Candidate 5 — OT-DIIS / Preconditioner (`src/qs_ot_minimizer.F`, `src/preconditioner_apply.F`)
- **Measured runtime impact**: `8.07 s` (`5.0%` `ileqm`), **`0.001 s` self time**.
- **Assessment**: 99.99% inside opaque distributed DBCSR/LIBXSMM/ScaLAPACK/MPI calls. Unchanged from Phase 1: **not suitable**.

### 5.2 Weighted Candidate Ranking Matrix

Scoring scale: `1` (poor) to `5` (excellent).

| Criterion (Weight) | **Cand. 1: GPW XC GGA Pipeline (`src/xc/`)** | Cand. 2: GPW Grid Collocate/Integrate (`src/grid/cpu/`) | Cand. 3: vdW `get_q0` + `spline_intervals` | Cand. 4: Implicit Poisson (`ps_implicit`) | Cand. 5: OT-DIIS / Precond |
|---|---:|---:|---:|---:|---:|
| Measured runtime / traffic impact (25%) | **4** (`2.9 s` / `8.5%` `prodscale`, `~885 MB/step` DRAM elim) | **5** (`31.6 s` / `19.7%` `ileqm`) | **4** (`4.3 s` / `2.6%` `ileqm`) | 2 (`0.37 s` self) | 1 (`0.001 s` self) |
| Direct reuse of established Schedule Library (25%) | **5** (`100%` reuse, `0` new transform/target LOC) | 2 (needs dynamic/masked + triangular passes) | 2 (blocked on `libmvec`/SLEEF lowering) | 3 (simple elementwise) | 1 (opaque DBCSR) |
| Cross-module / architectural validation value (20%) | **5** (new subsystem `src/xc/`, proves cross-module O(1) reuse) | **5** (unifies 3 CP2K backends CPU/GPU/Ref) | 2 (still inside vdW module) | 3 (new subsystem `src/pw/`) | 1 |
| Clean MPI / external-lib boundary & low host glue (20%) | **5** (0 MPI, native `tmp_c`, `~300` LOC glue) | 3 (complex task list + wrap aliasing) | 4 (0 MPI, clean 1D slabs) | 3 (split by `mp_sum`/FFT) | 1 |
| Expected speedup confidence on x86 CPU (10%) | **4** (`16 → 3` DRAM sweeps, zero layout tax) | 3 (hard to beat AVX-512 `ortho_cx_to_grid`) | 4 (if `libmvec`/SLEEF wired) | 2 (small ceiling) | 1 |
| **Weighted Score (max 5.00)** | **4.65 (Rank #1 — Next Target)** | **3.70 (Rank #2 — Strategic Region 4)** | **3.10 (Rank #3 — Needs Vec-Math)** | **2.60** | **1.00** |

### 5.3 Concrete Next-Step Roadmap

1. **Immediate Next Milestone (Region 3 — GPW XC GGA Real-Space Pipeline in `src/xc/`)**:
   - Generate parametric pre-LibXC (`norm_drho{a,b} + drho_tot`) and post-LibXC (`divide_by_norm_drho + xc_mul_deriv + pw_axpy + xc_pack_r2c_pair`) payloads via `schedule-library/generators/gen_xc_payloads.py` targeting our **unmodified** `cpu_memory_bound` + `gpu_fused_compute` pipelines (`0` new transform/target LOC).
   - Integrate via a thin C/Fortran `ISO_C_BINDING` bridge (`~250–350` LOC) guarded by `CP2K_MLIR_XC=0|1`, benchmark with the 8-metric scorecard on `prodscale_r16x1` (`16×1T`, `8×2T`) and `slab_r4x1/r4x2` (`1T/2T`), and verify exact energy/force equivalence (`<1e-13`) with `cp2k-dev test xc`.
2. **Strategic Follow-Up (Region 4 — GPW Grid Contractions `src/grid/cpu/` & Vector Math for `get_q0`)**:
   - Extend the Schedule Library with dynamic-span masked vectorization (`vector.mask`) for `ortho_cx_to_grid` and static triangular contraction lowering for `cab_to_cxyz` / `ortho_cxyz_to_cxy` (`19.7%` of 921-atom `ileqm` runtime), plus optional `libmvec`/SLEEF lowering to unlock `get_q0_on_grid_vdw` (`4.3 s`).
