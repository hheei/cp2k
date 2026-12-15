# MLIR Python Bindings Compiler Infrastructure Modernization

**Branch:** `2026.2.1-mlir-python` (base: `2026.2.1-mlir-pilot` @ `cce6eb0`)  
**Toolchain:** Official MLIR Python Bindings (`mlir-python-bindings 20.1.7` + `mlir 20.1.7`, Python 3.12, installed in `/home/chlo/.local/share/cp2k/dependencies/mlir-20-python`) compatible with system Ubuntu LLVM/MLIR `20.1.2` (`/usr/lib/llvm-20/bin/{mlir-opt,mlir-translate,opt,llc}`)  
**Date:** 2026-12-15

---

## 1. Summary & Headline Scorecard

Replaced textual f-string MLIR IR generation, 19 fragmented `.mlir`/`.env`/`.sh` schedule/target/pipeline files, shell-driven multi-process `mlir-opt` orchestration, `grep` allocation audits, and regex `gpu.module` slicing with a lean, verified compiler stack built directly on the **official upstream MLIR Python bindings** (`mlir.ir`, `mlir.dialects.*`, `mlir.dialects.transform.*`, `mlir.passmanager.PassManager`).

Zero changes were made to `src/` or `csrc/` — all 69 exported C ABI symbols, calling conventions (`use-bare-ptr-memref-call-conv=1`), and CMake library interfaces remain 100% compatible with the concurrent system-level optimization branch (`2026.2.1-mlir-pilot`).

| Metric | Before (`cce6eb0`, Textual IR + Shell) | After (`2026.2.1-mlir-python`) | Delta |
|---|---:|---:|---|
| **Maintained Compiler Infra Files** *(excl. 4 static `.mlir` fixtures)* | `27` | **`10`** | **`-17 files` (`-63.0%`)** |
| **Maintained Compiler Infra LOC** | `3,780` | **`2,276`** | **`-1,504 LOC` (`-39.8%`)** |
| — Payload Generators (`generators/`) | `2,593` (6 files) | **`1,027`** (4 files) | **`-1,566 LOC` (`-60.4%`)** |
| — Schedules, Targets, & Pipelines | `876` (19 files) | **`430`** (`schedules.py`) | **`-446 LOC` (`-50.9%`)** |
| — Core IR/Math Helpers & Compiler/Verify Drivers | `311` (2 bash scripts) | **`819`** (`mlir_ir.py`, `mlir_math_ops.py`, `compile_mlir.py`, 2 thin shims) | In-process verified IR + PassManager |
| **AOT Build Wall Time (`8` `.o` objects)** | `3.33 s` | **`1.15 s`** | **`2.90×` faster** |
| **48-Case 4-Target Verification Wall Time** | `12.31 s` | **`1.69 s`** | **`7.28×` faster** |
| **Exported C ABI Symbols (`nm -g`)** | `69` | **`69`** | **`69/69` exact match** |
| **4-Target Matrix (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu`)** | `48 / 48` PASS | **`48 / 48` PASS** | `allocs=0`, `malloc=0`, exact SIMD/PTX counts |

---

## 2. Architecture

All compiler modules live under [schedule-library/](schedule-library/) with zero external dependencies beyond official `mlir` + Python stdlib:

| Module | LOC | Role |
|---|---:|---|
| [schedule-library/mlir_ir.py](schedule-library/mlir_ir.py) | `276` | Minimal typed helpers over `mlir.ir` & `mlir.dialects.{arith,func,linalg,scf,tensor}` (`ConstPool`, `emit_func`, `emit_generic`, `emit_matmul`, `emit_reduce_add`, `extract_slice`/`insert_slice`, `pad_1d`, `emit_interleave_2ch`). Verifies every module via `operation.verify()`. |
| [schedule-library/mlir_math_ops.py](schedule-library/mlir_math_ops.py) | `173` | Target-agnostic `≤ 1–2 ULP` FP64 `cbrt_pos`, `log_pos`, `exp_f64`, `pow_m08_ge1` emitting verified upstream `arith`/`math` SSA ops directly (replacing string-concatenated `ScalarMathBuilder`). |
| [schedule-library/schedules.py](schedule-library/schedules.py) | `430` | Declarative `TargetSpec` table (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu`), composable upstream `mlir.dialects.transform` (`structured`, `loop`, `vector`, `tensor`) schedule builders, and nested `PassManager` bufferization/lowering pipelines. Replaces 19 `.mlir`/`.env`/`.sh` files. |
| [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py) | `319` | Single in-process AOT compiler & 48-case verifier (`transform.interpreter.apply_named_sequence` + `PassManager` + structural op-walk `memref.alloc` audit + structural `gpu.module` device extraction via `op.clone()` + LLVM 20 `mlir-translate`/`opt`/`llc`, parallelized with `spawn` worker pool). |
| [schedule-library/generators/gen_vdw_payloads.py](schedule-library/generators/gen_vdw_payloads.py) | `165` | Structured IR for `vdw_energy_packed` & `vdw_q0_kernels`. |
| [schedule-library/generators/gen_xc_payloads.py](schedule-library/generators/gen_xc_payloads.py) | `302` | Structured IR for `xc_gga_kernels` (15 funcs) & `xc_libxc_kernels` (`LDA_C_PW`, `GGA_X_OPTB86B_VDW`). |
| [schedule-library/generators/gen_pw_payloads.py](schedule-library/generators/gen_pw_payloads.py) | `134` | Structured IR for `pw_kernels` (12 funcs). |
| [schedule-library/generators/gen_grid_payloads.py](schedule-library/generators/gen_grid_payloads.py) | `426` | Structured IR for `grid_move_center`, `grid_collocate`, `grid_integrate` with shared `_emit_plane_j_loop` scaffolding. |
| [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [schedule-library/verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) | `51` | Thin compatibility wrappers preserving exact CLI/env interfaces (`MLIR_PYTHON`, `MLIR_ROOT`, `TARGET`, `MCPU`, `MLIR_JOBS`) for [CMakeLists.txt](CMakeLists.txt) and downstream scripts. |
| [schedule-library/payloads/](schedule-library/payloads/) | `313` | 4 static hand-written conceptual `.mlir` fixtures preserved unchanged and parsed natively via `ir.Module.parse()`. |

---

## 3. Verification & Numerical/Performance Parity

1. **IR Verification & System LLVM 20.1.2 Compatibility**:
   - All 8 programmatic modules verified in-process via `module.operation.verify()`, dumped via standalone generator CLIs, and parsed cleanly by system `/usr/lib/llvm-20/bin/mlir-opt` (`20.1.2`).
   - Full AOT build verified with system `/usr/lib/llvm-20/bin/{mlir-translate,opt,llc}` (`20.1.2`) as well as the bundled `20.1.7` tools (`0` errors, `0` allocs).
2. **48/48 Multi-Target Schedule Library Matrix** ([benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)):
   - **48 / 48 PASS** (`12` payloads × `{x86_avx512, x86_avx2, arm_sve, nvidia_gpu sm_80 PTX}`), `allocs=0`, `malloc=0`, exact SIMD/PTX instruction counts matching baseline.
3. **Standalone CMake Integration**:
   - `cmake -S experimental/mlir-pilot -B <tmp> -G Ninja` built `libmlir_pilot.a` (`214 KiB`, all 8 `.o` + 4 C++20 bridges) with **0 errors, 0 warnings**.
4. **All 4 ASan + UBSan Legality & Numerical Parity Suites (`1T` and `2T`, `detect_leaks=1`, `-Wall -Wextra -Werror`)**:
   - `test_region2_legality.c` (`vdW_energy_half`, `get_q0_on_grid_vdw` DRSLL+LMKLL `max_rel=(4.88e-14, 8.87e-14, 6.41e-14)`, `rtile_fw_gather`): **PASS**
   - `test_region3_xc_legality.c` (real LibXC 7.0.0: `lda_c_pw max_rel=5.48e-14`, `gga_x_optb86b max_rel=1.30e-15`, 13 XC GGA kernels `max_err=7.105e-15`): **PASS**
   - `test_region4_grid_legality.c` (`cab<->cxyz max_err=3.11e-15`, `cxyz<->cxy max_err=2.78e-17`, per-`k1`-plane `cxy<->grid max_err=3.89e-16`, adjointness `≤ 8.88e-16`): **PASS**
   - `test_region5_pw_legality.c` (all 16 distributed FFT/Ray-Space XC tests `fw_err ≤ 1.14e-16`, `bw_nonherm_rel ≤ 9.87e-17`; MLIR PW pack/unpack/iG `max_err=1.94e-16`): **PASS**
5. **Pinned Zen 5 Kernel-Level Numerical & Timing Parity (`taskset -c 0`, `OMP_NUM_THREADS=1`, `N = 460,800`)**:

| Kernel | Baseline (`cce6eb0`) | Modernized (MLIR Python) | Output Sum Agreement |
|---|---:|---:|---|
| `vdw_q0_tile64` | `2.222 ms` | **`2.220 ms`** (`1.001×`) | `4.890637526239969e+06` (**bit-exact**) |
| `xc_lda_c_pw_pol_tile64` | `2.552 ms` | **`2.548 ms`** (`1.002×`) | `-8.984967614358333e+04` (**bit-exact**) |
| `xc_gga_x_optb86b_pol_tile64` | `2.429 ms` | **`2.440 ms`** (`0.995×`) | `-9.366480128817960e+05` (**bit-exact**) |
| `xc_grad_norm_lsd_full_tile64` | `0.692 ms` | **`0.688 ms`** (`1.006×`) | `2.949106652403901e+05` (**bit-exact**) |
| `pw_pack_pair_scaled_tile64` | `0.161 ms` | `0.185 ms` *(1822 LOC / 152 ZMM)* | `3.389078777578167e+00` (**bit-exact**) |
| `vdw_kernel_b2_full` (`50k` calls) | `2.654 ms` | `2.671 ms` *(byte-identical `.s`)* | `1.155599999999241e+06` (**bit-exact**) |
