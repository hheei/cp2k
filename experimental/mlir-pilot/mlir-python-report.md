# MLIR Python Bindings Compiler Infrastructure Modernization

**Branch:** `2026.2.1-mlir-python` (base: `2026.2.1-mlir-pilot` @ `cce6eb0`)  
**Toolchain:** Versioned Pixi environment ([toolchain/pixi.toml](toolchain/pixi.toml), [toolchain/pixi.lock](toolchain/pixi.lock)) pinning `python 3.12.*`, `mlir-python-bindings 20.1.7`, and `mlir 20.1.7`; also verified against host Ubuntu LLVM/MLIR `20.1.2` (`MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin`).  
**Date:** 2026-12-15

---

## 1. Summary & Headline Scorecard

Replaced fragile textual f-string MLIR IR generation, 19 fragmented `.mlir`/`.env`/`.sh` schedule/target/pipeline files, shell-driven multi-process `mlir-opt` orchestration, `grep` allocation audits, regex `gpu.module` slicing, and hardcoded host paths with a clean, verified compiler stack built directly on the **official upstream MLIR Python bindings** (`mlir.ir`, `mlir.dialects.*`, `mlir.dialects.transform.*`, `mlir.passmanager.PassManager`).

Zero changes were made to `src/` or `csrc/` — all `71/71` exported C ABI symbols, calling conventions (`use-bare-ptr-memref-call-conv=1`), and CMake library interfaces remain 100% compatible with the concurrent system-level optimization branch (`2026.2.1-mlir-pilot`).

| Metric | Before (`cce6eb0`, Textual IR + Shell) | After (`2026.2.1-mlir-python`) | Delta / Verification |
|---|---:|---:|---|
| **AOT Build Wall Time (`8` `.o` objects)** | `3.33 s` | **`1.09 s`** | **`3.06×` faster** |
| **48-Case 4-Target Verification Wall Time** | `12.31 s` | **`1.58 s`** | **`7.79×` faster** |
| **Exported C ABI Symbols (`nm --defined-only -g`)** | `71` | **`71`** | **`71/71` exact match** (`diff -u` empty) |
| **4-Target Matrix (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu`)** | `48 / 48` PASS | **`48 / 48` PASS** | `allocs=0`, `malloc=0`, identical SIMD/PTX counts |
| **Hardcoded User-Home Paths (Active Infra)** | `4` files | **`0`** | Verified via `rg` across CMake, Python, shell, toolchain |
| **Payload Registration Points (Build + Verify + CMake)** | `4` places (incl. positional indexing) | **`1`** (`registry.py`) | CMake `_mlir_objs` & `_mlir_deps` derived via `manifest` |
| **Stale `ir/` Snapshots Removed** | `1.9 MB` (8 files) | **`0 B`** | Reproducible on demand via `build_mlir_kernels.sh` |

---

## 2. Architecture & Design Decisions

All active compiler modules live under [schedule-library/](schedule-library/) with zero external dependencies beyond official `mlir` + Python stdlib:

| Module | LOC | Responsibility |
|---|---:|---|
| [schedule-library/registry.py](schedule-library/registry.py) | `178` | Single source of truth for `PayloadSpec` (`PAYLOADS` → `PRODUCTION_PAYLOADS`, `VERIFY_PAYLOADS`, `PAYLOAD_BY_NAME`, `cmake_manifest`) and CP2K kernel ABI constants (`TILE`, `MAX_1D`, `GRID_MAX_1D`, `VDW_NQS`, `GRID_MC_STRIDE`). |
| [schedule-library/toolchain.py](schedule-library/toolchain.py) | `132` | Host-neutral, prefix-coherent LLVM 20 toolchain discovery selecting the first complete `{mlir-translate, opt, llc}` prefix (`MLIR_TOOLCHAIN_BIN` → active `mlir-python-env` → `/usr/lib/llvm-20/bin` → optional `MLIR_ROOT` → `PATH`). |
| [schedule-library/mlir_ir.py](schedule-library/mlir_ir.py) | `389` | Thin domain-agnostic IR helpers over `mlir.ir` & `mlir.dialects.{arith,func,linalg,scf,tensor}` (`ConstPool`, `emit_func`, `emit_generic`, `emit_matmul`, `emit_reduce_add`, `extract_slice`/`insert_slice`, `pad_1d`, `emit_interleave_2ch`) + attribute constants (`ATTR_PATTERN`, `ATTR_ROLE`, `ATTR_NC`). |
| [schedule-library/mlir_math_ops.py](schedule-library/mlir_math_ops.py) | `358` | Documented, target-agnostic `≤ 1–2 ULP` FP64 `cbrt_pos`, `log_pos`, `exp_f64`, `pow_m08_ge1` with named IEEE-754 bit constants, polynomial coefficient provenance, range-reduction derivations, and Dekker error-free compensation steps. |
| [schedule-library/schedules.py](schedule-library/schedules.py) | `626` | Declarative `TargetSpec` table (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu`), explicit lightweight `PatternContract` registry & pre-transform validator (`validate_payload_contract`), upstream Transform Dialect schedules, and PassManager pipelines. |
| [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py) | `363` | Unified AOT compiler, 48-case verifier, and CMake `manifest` CLI with `-v/--verbose` diagnostics (resolved toolchain prefix/version, backend commands, and LLVM stderr). |
| [schedule-library/generators/gen_vdw_payloads.py](schedule-library/generators/gen_vdw_payloads.py) | `163` | Structured IR for `vdw_energy_packed` & `vdw_q0_kernels`. |
| [schedule-library/generators/gen_xc_payloads.py](schedule-library/generators/gen_xc_payloads.py) | `303` | Structured IR for `xc_gga_kernels` (15 funcs) & `xc_libxc_kernels` (`LDA_C_PW`, `GGA_X_OPTB86B_VDW`). |
| [schedule-library/generators/gen_pw_payloads.py](schedule-library/generators/gen_pw_payloads.py) | `135` | Structured IR for `pw_kernels` (12 funcs). |
| [schedule-library/generators/gen_grid_payloads.py](schedule-library/generators/gen_grid_payloads.py) | `673` | Structured IR for `grid_move_center`, `grid_collocate`, `grid_integrate` using `TargetSpec` (`target.kind == "gpu"` / `target.vf`) and `PlaneGridCtx` + keyword-only callbacks in `_emit_plane_j_loop`. |
| [schedule-library/_find_mlir_python.sh](schedule-library/_find_mlir_python.sh), [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [schedule-library/verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) | `80` | Deduplicated host-neutral shell entry points with `MLIR_VERBOSE` / `--verbose` pass-through. |
| [scripts/run_legality_tests.sh](scripts/run_legality_tests.sh) | `95` | Host-neutral standalone ASan+UBSan (`1T` & `2T`) legality runner for Regions 2–5. |
| [toolchain/pixi.toml](toolchain/pixi.toml), [toolchain/pixi.lock](toolchain/pixi.lock), [toolchain/README.md](toolchain/README.md) | — | Version-controlled Pixi manifest and lockfile for shared external environment provisioning. |
| [archive/](archive/) | — | Archived historical benchmark scripts (`run_standalone_bench.sh`, `run_microarch_analysis.sh`, `run_cp2k_mpi_bench.sh`, `run_region2_checkpoints.sh`, `run_region5_prodscale_bench.py`, `run_modernization_prodscale_bench.py`) clearly separated from active tooling. |

---

## 3. Verification & Numerical/Performance Parity

1. **Host-Neutral & Cross-Toolchain Verification**:
   - `rg -n "/home/"` across `CMakeLists.txt`, `schedule-library/`, `scripts/`, and `toolchain/`: **0 matches**.
   - Full AOT build verified with both coherent `mlir-python-env` (`LLVM 20.1.7`) and coherent system `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` (`Ubuntu LLVM 20.1.2`, `--verbose` verified): **0 errors, 0 allocs**.
   - Standalone generator CLIs verified across all 4 generators (including `gen_grid_payloads.py --target x86_avx512` and `--target nvidia_gpu`).
2. **Schedule Contract Enforcement**:
   - Positive check: all `48/48` verification cases pass `validate_payload_contract(mod, active_pipeline)` prior to Transform Dialect execution.
   - Negative checks: verified `validate_payload_contract` rejects unknown `pilot.pattern`, incompatible `(pattern, pipeline)`, missing required `pilot.role`, unexpected/typo `pilot.role`, unsupported `pilot.nc`, and untagged modules with explicit `ValueError` diagnostics.
3. **48/48 Multi-Target Schedule Library Matrix** ([benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)):
   - **48 / 48 PASS** (`12` payloads × `{x86_avx512, x86_avx2, arm_sve, nvidia_gpu sm_80 PTX}`), `allocs=0`, `malloc=0`, exact SIMD/PTX counts matching baseline.
4. **Standalone CMake Integration (Auto-Discovery + Manifest)**:
   - `cmake -S experimental/mlir-pilot -B <tmp> -G Ninja` (zero env overrides) auto-discovered the shared Pixi Python interpreter, derived all 8 `_mlir_objs` and 12 `_mlir_deps` via `compile_mlir.py manifest` (with `CMAKE_CONFIGURE_DEPENDS` on `registry.py`), and built `libmlir_pilot.a` (`203 KiB`) with **0 errors, 0 warnings**.
5. **All 4 ASan + UBSan Legality & Numerical Parity Suites (`scripts/run_legality_tests.sh`, `1T` & `2T`, `detect_leaks=1`, `-Wall -Wextra -Werror`)**:
   - `test_region2_legality.c` (`vdW_energy_half`, `get_q0_on_grid_vdw` DRSLL+LMKLL `max_rel=(4.88e-14, 8.87e-14, 6.41e-14)`, `rtile_fw_gather`): **PASS**
   - `test_region3_xc_legality.c` (real LibXC 7.0.0: `lda_c_pw max_rel=5.48e-14`, `gga_x_optb86b max_rel=1.25e-15`, 13 XC GGA kernels `max_err=7.105e-15`): **PASS**
   - `test_region4_grid_legality.c` (`cab<->cxyz max_err=2.89e-15`, `cxyz<->cxy max_err=2.78e-17`, per-`k1`-plane `cxy<->grid max_err=3.89e-16`, adjointness `≤ 1.78e-15`): **PASS**
   - `test_region5_pw_legality.c` (all 16 distributed FFT/Ray-Space XC tests `fw_err ≤ 5.55e-17`, `bw_nonherm_rel ≤ 9.87e-17`; MLIR PW pack/unpack/iG `max_err=0.000e+00`): **PASS**
6. **Pinned Zen 5 Kernel-Level Numerical & Timing Parity (`taskset -c 0`, `OMP_NUM_THREADS=1`, `N = 460,800`)**:

| Kernel | Baseline (`cce6eb0`) | Modernized (MLIR Python) | Output Sum Agreement |
|---|---:|---:|---|
| `vdw_q0_tile64` | `2.262 ms` | **`2.264 ms`** | `4.890637526239969e+06` (**bit-exact**) |
| `xc_lda_c_pw_pol_tile64` | `2.566 ms` | **`2.562 ms`** | `-8.984967614358333e+04` (**bit-exact**) |
| `xc_gga_x_optb86b_pol_tile64` | `2.483 ms` | **`2.457 ms`** | `-9.366480128817960e+05` (**bit-exact**) |
| `xc_grad_norm_lsd_full_tile64` | `0.850 ms` | **`0.988 ms`** *(identical `.s`)* | `2.949106652403901e+05` (**bit-exact**) |
| `pw_pack_pair_scaled_tile64` | `0.203 ms` | **`0.197 ms`** | `3.389078777578167e+00` (**bit-exact**) |
| `vdw_kernel_b2_full` (`50k` calls) | `2.654 ms` | **`2.660 ms`** *(byte-identical `.s`)* | `1.155599999999241e+06` (**bit-exact**) |

---

## 4. Round 2 Staged Integration — Phase 1: OT Compiler Infrastructure (`413595b`)

Migrated `gen_ot_payloads.py` from Round 2 (`413595b`) to official MLIR Python bindings while extracting generic BLAS-1 / streaming linear algebra kernels out of OT ownership and adding IR-derived C ABI generation:

- **Reusable Linear Algebra Extraction** ([schedule-library/generators/gen_linalg_payloads.py](schedule-library/generators/gen_linalg_payloads.py) → `linalg_kernels_mlir.o`):
  - Owns domain-neutral streaming linear algebra kernels: `linalg_axpby_tile64` (AXPY/AXPBY), `linalg_scale_dot_tile64`, `linalg_cg_update_dot_tile64`, and `linalg_hadamard_sum2_tile64`, plus reusable `emit_fused_dot_consumer` / `emit_*_tile` MLIR Python builders.
  - Preserves the exact `413595b` external C ABI (`ot_axpy_tile64`, `ot_scale_dot_tile64`, `ot_cg_dx_dot_tile64`, `ot_diag_combine_b_tile64`) via zero-overhead ELF function aliases emitted in [schedule-library/abi.py](schedule-library/abi.py) (identical address & size in `.symtab`, zero duplicate codegen). Non-OT callers (e.g., `pw_axpy`) link `linalg_kernels_mlir.o` without any dependency on `ot_kernels_mlir.o`.
- **OT-Specific Payloads** ([schedule-library/generators/gen_ot_payloads.py](schedule-library/generators/gen_ot_payloads.py) → `ot_kernels_mlir.o`):
  - Owns strictly OT-specific kernels: `ot_diis_comb_dot_m{1..7}_tile64` (reusing `emit_fused_dot_consumer`) and zero-libm `ot_p2m_b_row_tile64` (reusing `ScalarMathBuilder` + `horner`/`sinc_taylor_u2`/`cos_taylor_u2` in `mlir_math_ops.py`).
  - Reuses existing `cpu_memory_bound` / `gpu_memory` schedules and `validate_payload_contract` with `+0` changes to `schedules.py`.
- **Generated Internal C ABI Header** ([schedule-library/abi.py](schedule-library/abi.py), `compile_mlir.py abi-header` & `build`):
  - Derives `cp2k_mlir_kernels_abi.h` (all 87 declarations: 71 Round 1 + 4 canonical `linalg_*` + 4 `ot_*` compatibility aliases + 8 `ot_*` specialized) directly from verified MLIR IR and `registry.py`; compiler-verified (`g++ -std=c++20 -fsyntax-only -Werror -include cp2k_mlir_kernels_abi.h`) against all 4 existing C++20 bridges and unmodified `413595b` `cp2k_mlir_ot.cpp`.
- **Phase 1 Validation Summary**:
  - **56 / 56 Schedule Library Matrix PASS** (`14` payloads × `4` targets incl. `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu sm_80`), `allocs=0`, `malloc=0`, `0` external `call`/`callq` libm calls in `linalg_kernels` & `ot_kernels`.
  - **Coherent Dual-Toolchain & CMake**: Verified with both `mlir-python-env` (`LLVM 20.1.7`) and `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` (`Ubuntu LLVM 20.1.2`); standalone `cmake` builds `libmlir_pilot.a` (all 10 `.o` + `cp2k_mlir_kernels_abi.h`, `0` warnings).
  - **Bit-Exact Kernel Parity & Drop-In Engine Check**: All 12 kernels match `413595b` bit-for-bit (`memcmp == 0`) and analytical references (`ot_p2m_b_row_tile64`: `max_cb = 1.67e-16`, `max_sb = 5.27e-16`); unmodified `413595b` `cp2k_mlir_ot.cpp` + `test_region6_ot_legality.cpp` passes 100% under ASan + UBSan + MPI (`1×1T` & `2×2T`) linked against `linalg_kernels_mlir.o` + `ot_kernels_mlir.o`.
  - **Legality Runner**: [tests/test_linalg_ot_kernels.cpp](tests/test_linalg_ot_kernels.cpp) integrated into `scripts/run_legality_tests.sh` (`5/5` ASan+UBSan suites PASS on `1T` & `2T`).

---

## 5. Round 2 Staged Integration — Phase 2: PBE & PW Compiler Infrastructure (`413595b`)

Migrated `gen_pbe_payloads.py` and the Round 2 PW / RKS ray-space XC interfaces from `413595b` onto structured MLIR Python bindings while consolidating equivalent mathematical variants and eliminating cross-domain kernel dependencies:

- **Structured & Consolidated PBE Generator** ([schedule-library/generators/gen_pbe_payloads.py](schedule-library/generators/gen_pbe_payloads.py) → `xc_pbe_kernels_mlir.o`):
  - Reuses `mlir_math_ops.ScalarMathBuilder` (`cbrt_pos`, `log_pos`, `exp_f64`, `sqrt`, `fma`, `fnma`) and unmodified `cpu_memory_bound` / `gpu_memory` schedules (`+0` changes to `schedules.py`).
  - Consolidates RKS (`lda`) and UKS (`lsd`) plus derivative-mode (`d1` energy + 1st derivs vs `d0` energy-only) around shared mathematical helpers (`_compute_rs_terms`, `_pw92_channel`, `_pbe_corr_enhancement`, `_pbe_exchange_channel`), emitting 4 zero-libm kernels (`xc_pbe_lda_d{1,0}_tile64`, `xc_pbe_lsd_d{1,0}_tile64`).
  - In [csrc/cp2k_mlir_xc_bridge.cpp](csrc/cp2k_mlir_xc_bridge.cpp), dispatches `grad_deriv == 0` directly to `d0` kernels (eliminating scratch buffers & ~27% faster per tile) and routes `< 64` tails through padded 64-lane stack buffers into the same MLIR kernels — eliminating the ~220 lines of duplicated C++ scalar PBE math from `413595b`.
- **Cross-Domain Decoupling & Reusable Linalg/PW Builders** ([schedule-library/generators/gen_linalg_payloads.py](schedule-library/generators/gen_linalg_payloads.py), [schedule-library/generators/gen_pw_payloads.py](schedule-library/generators/gen_pw_payloads.py), [csrc/cp2k_mlir_pw.cpp](csrc/cp2k_mlir_pw.cpp)):
  - Added pure overwrite `linalg_scale_tile64` (`y = alpha * x`, zero read of `y`, NaN-safe) plus reusable `emit_scale_tile` / `emit_add_inplace_tile` builders in `gen_linalg_payloads.py`, reused by `gen_pw_payloads.py` (`pw_scale_complex_tile64`, `pw_halo_add_tile64`).
  - Eliminated `413595b`'s PW → OT cross-domain dependency (`ot_axpy_tile64`): `cp2k_mlir_pw_axpy_f64` now dispatches to `linalg_scale_tile64` (`beta == 0`) and `linalg_axpby_tile64` (`beta != 0`) from `linalg_kernels_mlir.o`. Audited via `nm -u` and linked in `test_region5` strictly without `ot_kernels_mlir.o`.
  - Preserved all 8 Round 2 RKS ray-space XC fusion interfaces (`cp2k_mlir_pw_r3d_scatter_store`, `cp2k_mlir_pw_ray_x_fw_store_rks`, `cp2k_mlir_pw_ray_derive_x_bw_rks`, `cp2k_mlir_pw_r3d_yz_bw_unpack_grad_norm`, `cp2k_mlir_pw_r3d_xc_div_post_yz_fw_pack`, `cp2k_mlir_pw_ray_x_fw_derive_accum_rks`, `cp2k_mlir_pw_ray_x_bw_from_store_rks`, `cp2k_mlir_pw_r3d_yz_bw_unpack_add`), `cp2k_mlir_pw_axpy_c1d_gidx`, the 3 AVX-512 8×8 transpose-fused RKS strip helpers in [csrc/cp2k_mlir_simd_transpose.hpp](csrc/cp2k_mlir_simd_transpose.hpp), and the `FFTW_MEASURE` guard fix.
  - Both [csrc/cp2k_mlir_xc_bridge.cpp](csrc/cp2k_mlir_xc_bridge.cpp) and [csrc/cp2k_mlir_pw.cpp](csrc/cp2k_mlir_pw.cpp) consume the IR-derived `cp2k_mlir_kernels_abi.h` (now 92 declarations across 11 AOT modules).
- **Phase 2 Validation Summary**:
  - **60 / 60 Schedule Library Matrix PASS** (`15` payloads × `4` targets; `xc_pbe_kernels`: `allocs=0`, `malloc=0`, `0` external libm calls, `entries=4`, `502` FP64 ops on `sm_80`; `linalg_kernels`: `entries=5`; `pw_kernels`: `entries=12`).
  - **Dual-Toolchain & Standalone CMake**: Verified on `mlir-python-env` (`LLVM 20.1.7`) and `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` (`Ubuntu LLVM 20.1.2`); standalone `cmake` builds `libmlir_pilot.a` (all 11 `.o` + 4 C++20 bridges + `cp2k_mlir_kernels_abi.h`, `0` warnings).
  - **Bit-Exact Parity vs `413595b`**: `xc_pbe_lda_d1_tile64` (`0 ULP`), `xc_pbe_lsd_d1_tile64` (`0 ULP`), and `d0` vs `d1` energy (`0 ULP`, ~27% faster per tile in L1: `312 ns` vs `430 ns` LDA, `400 ns` vs `551 ns` LSD).
  - **6 / 6 ASan + UBSan Legality Suites PASS (`1T` & `2T`, `detect_leaks=1`)**: `test_region7_pbe` vs verbatim CP2K Maple formulas (`max_rel_lda=8.88e-16`, `max_rel_lsd_int=1.28e-15`, `max_rel_lsd_clamp=3.32e-12`); `test_region5` incl. all 8 RKS ray-space XC APIs (`grad ≤ 2.89e-15`, `div ≤ 2.70e-13`), `pw_axpy_f64` (incl. `beta=0` NaN-poisoned `y`, `4.44e-16`), and `pw_axpy_c1d_gidx` (`4.44e-16`) linked without `ot_kernels_mlir.o`.

---

## 6. Round 2 Staged Integration — Phase 3: Core Pseudopotential Compiler Infrastructure (`413595b`)

Migrated `gen_core_payloads.py` from Round 2 (`413595b`) onto official MLIR Python bindings and empirically evaluated whether the newly introduced Obara-Saika VRR/HRR native microkernels in `cp2k_mlir_core.cpp` belong in MLIR or native C++20:

- **Structured Core PPL Auxiliary Generator** ([schedule-library/generators/gen_core_payloads.py](schedule-library/generators/gen_core_payloads.py) → `core_kernels_mlir.o`):
  - Emits `core_ppl_aux_tile8` via `mlir_ir`, `mlir_math_ops.ScalarMathBuilder.exp_f64` (`≤ 1 ULP`, exact `0.0` for `x ≤ -746`, zero libm calls), and `registry.CORE_PPL_BATCH = 8`.
  - Registered in [schedule-library/registry.py](schedule-library/registry.py) (`cpu_memory_bound` / `gpu_memory`, `+0` changes to `schedules.py`) and automatically exported in `cp2k_mlir_kernels_abi.h` (`#define CP2K_MLIR_CORE_PPL_BATCH 8` + `core_ppl_aux_tile8`, now 93 declarations across 12 AOT modules).
- **Empirical Assessment — VRR/HRR Native Microkernels vs. MLIR Payloads** (measured on AVX-512 host, L1D-resident `Vec8` batches, verified `≤ 2.8e-16` across all variants):

| Realization of Stage 2 VRR + Stage 3 HRR | `H–O` forces (`mmax=3, lb=3`) | `O–O` energy (`mmax=4, lb=2`) | `O–O` forces (`mmax=5, lb=3`) | `f–f` forces (`mmax=7, lb=4`) | Architectural Verdict |
|---|---:|---:|---:|---:|---|
| **V0**: `413595b` C++ (`#ifdef __AVX512F__` intrinsics + nested `OsTables`) | `92.6 ns` | `140.0 ns` | `294.0 ns` | `1124.7 ns` | Baseline |
| **V1-val**: Portable C++20 by-value `Vec8` + flattened `OsTables` (**zero intrinsics**) | **`72.0 ns`** (`0.78×`) | **`116.4 ns`** (`0.83×`) | **`235.4 ns`** (`0.80×`) | **`892.7 ns`** (`0.79×`) | **Recommended**: **20%–22% faster**, 33 ZMM insns on AVX-512, auto-vectorizes across AVX2/SVE/NEON, zero ABI calls, L1D stack locality preserved |
| **V2a**: Per-`Vec8` AOT MLIR microkernels (`vrr_step0/1`, `hrr_step`) | `119.6 ns` (`1.29×`) | `221.3 ns` (`1.58×`) | `501.4 ns` (`1.71×`) | `1764.5 ns` (`1.57×`) | **Reject**: excessive kernel fragmentation (`120–1000+` external calls/batch) |
| **V2b**: Per-span AOT MLIR microkernels (`vrr_step_span`, `hrr_col_span`) | `88.7 ns` (`0.96×`) | `136.1 ns` (`0.97×`) | `278.7 ns` (`0.95×`) | `957.7 ns` (`0.85×`) | **Reject**: 55–100+ calls/batch (avg VRR span `m_cnt = 2.18`), 7%–23% slower than V1-val |
| **V3-tensor**: Whole-stage `tensor`/`linalg` MLIR via unmodified Schedule Library | *VRR needs 2 `mem_consumer`s under `scf.if`; HRR emits `alloca(64B)` + 2× `memref.copy` per `ia` on AVX2 & SVE; GPU launches 8-thread kernel per `(si, ia)`* | — | — | — | **Reject**: `one-shot-bufferize` cannot prove dynamic slice disjointness when `vf < 8` → `+2×` memory traffic on AVX2/SVE |
| **V3-memref**: Whole-stage raw `memref`+`vector<8xf64>` MLIR (bypassing Schedule Library) | `74.4 ns` (`0.80×`) | `122.5 ns` (`0.88×`) | `272.2 ns` (`0.93×`) | `941.3 ns` (`0.84×`) | **Reject**: hardcodes `vector<8xf64>`, breaks target-agnosticism & GPU schedules, adds 11-arg ABI, still 3%–16% slower than V1-val |

  - **Conclusion**: Keep **`core_ppl_aux_tile8` in MLIR** (transcendental `exp_f64` + `sqrt` + polynomial derivatives, where MLIR delivers zero-libm portable SIMD across all 4 targets), and **keep VRR, HRR, fused `vab`/force contraction, and factorized PPNL in C++20** rather than fragmenting them into MLIR kernels.
- **Recommended C++ Changes Recorded for Subsequent Integration** (for the C++ Core engine being modularized into `src/aobasis/core_{os_tables.hpp,ppl_integrals.cpp,ppnl_contraction.cpp}`):
  1. **Consume generated `cp2k_mlir_kernels_abi.h`**: Include `cp2k_mlir_kernels_abi.h` (with `#if __has_include` fallback) and `static_assert(kBatch == CP2K_MLIR_CORE_PPL_BATCH)` instead of hand-declaring `core_ppl_aux_tile8`.
  2. **Remove all `#ifdef __AVX512F__` intrinsics in `core_ppl_integrals.cpp`**: Replace `_mm512_*` blocks in `vec8_zero`, `vec8_vrr_step0`, `vec8_vrr_step1`, `vec8_hrr_step`, and Stage 1 `expd`/binomial accumulation (~75 LOC) with by-value `Vec8` helper loops (loading `const Vec8 a = s1[m]` into registers before the 8-wide loop proves non-aliasing to GCC/Clang, generating 33 ZMM insns in VRR/HRR and 40 ZMM insns in Stage 1 while staying portable across AVX-512, AVX2, ARM SVE, and NEON).
  3. **Precompute flattened per-`mmax` VRR/HRR step descriptors in `OsTables`**: Flatten `(voff[st.ir], voff[st.ir1], voff[st.ir2], m_cnt, axis, (double)n_m1)` and `(hoff[hs.ib], hoff[hs.ibm], nca, axis)` once in `OsTables` (eliminating nested `std::vector` indirection and `voff`/`hoff` lookups in the hot loop — yielding the measured **20%–22% VRR+HRR speedup** in V1-val above).
  4. **Preserve factorized PPNL (`PB = P·B`, `PA = Pᵀ·A`) & exact `mmax = la_set + lb_set + max(da, db)` bound as-is**: Already portable C++20 (zero intrinsics, L1-resident stack workspace).
- **Phase 3 Validation Summary**:
  - **64 / 64 Schedule Library Matrix PASS** (`16` payloads × `4` targets; `core_kernels`: `allocs=0`, `malloc=0`, `0` external libm calls; `x86_avx512`: `222` ASM LOC / `77` SIMD; `x86_avx2`: `491` ASM / `150` SIMD; `arm_sve`: `345` ASM / `67` SIMD; `nvidia_gpu sm_80`: `1` entry / `49` FP64 ops / `880` PTX LOC).
  - **Dual-Toolchain & Standalone CMake**: Verified on `mlir-python-env` (`LLVM 20.1.7`) and `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` (`Ubuntu LLVM 20.1.2`); standalone `cmake` builds `libmlir_pilot.a` (all 12 `.o` + 4 C++20 bridges + `cp2k_mlir_kernels_abi.h`, `0` warnings).
  - **Bit-Exact Parity & Drop-In Check vs `413595b`**: `core_ppl_aux_tile8` is bit-exact (`memcmp == 0`) with `413595b`; `cp2k_mlir_kernels_abi.h` passes `-fsyntax-only -Werror` against unmodified `413595b` `cp2k_mlir_core.cpp`; unmodified `413595b` `cp2k_mlir_core.cpp` + `test_region8_core_legality.cpp` passes 100% under ASan + UBSan (`1T` & `2T`: `mmax<=6 vab=7.33e-14, f=3.15e-14, ppnl=9.44e-15`).
  - **7 / 7 ASan + UBSan Legality Suites PASS (`1T` & `2T`, `detect_leaks=1`)**: Including new [tests/test_core_kernels.cpp](tests/test_core_kernels.cpp) (`max_cc=2.97e-16`, `max_poly=1.56e-15`, verifying normal, subnormal `ok==0`, and exact-zero underflow `x <= -746`).

---

## 7. Merge & Post-Merge Consolidation (`06b298e` + `77ee55b`)

Following the merge of the System-level optimization branch (`2026.2.1-mlir-pilot` at `06b298e`) into `2026.2.1-mlir-python` (`5aa87de`), three focused consolidation commits completed the unified architecture:

1. **Core PPL Portable `Vec8` & Flattened VRR/HRR Descriptors** (`fa46ece`):
   - Applied the Phase 3 evidence-backed Core improvements to `src/aobasis/core_os_tables.hpp` and `src/aobasis/core_ppl_integrals.cpp`: replaced nested shell vectors with precomputed flattened per-`mmax` descriptors (`FlatVrrStep`, `FlatHrrStep`) and removed `<immintrin.h>` + all `#ifdef __AVX512F__` intrinsic blocks (~75 LOC) in favor of portable by-value `Vec8` span helpers.
   - Kept VRR/HRR and factorized PPNL in portable C++20 while preserving MLIR-generated `core_ppl_aux_tile8`. Release `-O3 -march=native` disassembly confirmed full 512-bit ZMM FMA auto-vectorization (`140` ZMM insns, `0` intrinsics); end-to-end `core_ppl` microbenchmark measured `0.99×` on O–O energy/forces and **`1.08×` faster** on QZV3P f–f forces (`14.80 vs 15.96 us`).
2. **Canonical Generated ABI & Retirement of Transitional Aliases/Shims** (`03b53b8`):
   - Retired the 4 transitional `ot_*` ELF aliases from [schedule-library/registry.py](schedule-library/registry.py), [schedule-library/abi.py](schedule-library/abi.py), and [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py) (`linalg_kernels_mlir.o` exports only the 5 canonical `linalg_*` symbols; `cp2k_mlir_kernels_abi.h` emits 89 pure canonical declarations).
   - Updated every MLIR consumer (`src/{xc,pw,ot,aobasis}/` + `cp2k_mlir_{vdw,grid}_bridge.cpp`) to `#include "cp2k_mlir_kernels_abi.h"` directly with `static_assert` tile/batch guards, deleting all duplicated manual `extern "C"` declarations and the 6 obsolete compatibility forwarding shims in `experimental/mlir-pilot/csrc/`.
   - Unified `cp2k_mlir_vdw_bridge.cpp` onto `cp2k::hpc::CachedEnvFlag` / `std::atomic<int>` and `cp2k::hpc::AlignedBuf`.
3. **Shared HPC Runtime Ownership, Module Dependencies, & Library-Readiness**:
   - Moved FFTW3 RAII wrappers (`FftwBuffer`, `FftwPlan`, `FftwSingleThreadGuard`) out of `src/common/cp2k_hpc_runtime.hpp` into `src/pw/pw_fft_plan.hpp` (`namespace cp2k::pw`, using `CP2K_PW_HAVE_FFTW_THREADS` only). `src/common/cp2k_hpc_runtime.hpp` is now 100% dependency-free C++20 (optional OpenMP + weak-symbol `OpenBlasSingleThreadGuard`), eliminating transitive `<fftw3.h>` leakage into `xc`, `ot`, `aobasis`, `vdW`, and `Grid`.
   - Kept `src/common/cp2k_hpc_mpi.hpp` opt-in (only included by `src/ot/ot_distributed_ops.hpp`, with clean serial fallback when `!__parallel`), and removed dead `MPI::MPI_CXX` and `FFTW3` links/definitions from [CMakeLists.txt](CMakeLists.txt) (`mlir_pilot` now links only optional OpenMP and `-lm`).
   - Library-readiness audit verified explicit lifecycle ownership across all subsystems: opaque create/destroy session handles in OT (`cp2k_mlir_ot_session_t`/`precond_t`), mutex-guarded LRU registry with `cp2k_mlir_pw_finalize()` in PW, immutable `static const OsTables` + overflow-only `thread_local` scratch in Core PP, stateless XC/PBE drivers, and lock-free cached env controls across all 6 subsystems.
