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
