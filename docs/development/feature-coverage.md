# CP2K Accelerated Feature Coverage Matrix

Summary of computational paths accelerated by the MLIR AOT stack and modernized C++20 subsystems (`-DCP2K_USE_MLIR=ON`), clearly distinguishing three separate maturity stages:

1. **Generated Kernel (Codegen)**: MLIR schedule compiles to native `.o` / PTX and passes IR/ASM structural checks (`0` heap allocations, expected SIMD/PTX instruction classes).
2. **Integrated Computational Path**: Wired into CP2K's production C/Fortran runtime with native fallback and explicit runtime switches.
3. **Scientifically Validated**: Verified numerically against independent references (113-bit `__float128`, finite-difference/adjoint identities, ASan/UBSan) and CP2K physics regression suites on executed hardware.

Inspect runtime activation and fallback rates on any workload with `CP2K_MLIR_DIAG=1` (and rank-0 + cross-rank workspace vs OS process RSS memory accounting with `CP2K_MLIR_MEM_STATS=1`). Query the live payload inventory directly from the compiler registry:

```shell
python3 mlir/schedule-library/compile_mlir.py coverage --format markdown
python3 mlir/schedule-library/compile_mlir.py coverage --format json
```

## 1. Subsystem Feature Matrix

| Capability | Stage | Accelerated Implementation | Native Fallback | Runtime Switch | Scientific Validation Scope |
| --- | --- | --- | --- | --- | --- |
| **Built-in PBE RKS** | Integrated & Validated (`x86_64` CPU) | MLIR AOT (`xc_pbe_kernels_mlir.o`) + `src/xc/xc_pbe_driver.cpp` (d0 & d1, padded tails) | Yes | `CP2K_MLIR_XC=0\|1` | Standalone ASan/UBSan + 113-bit `__float128` (`test_pbe_legality`, `test_math_accuracy`) + CP2K regtests |
| **Built-in PBE UKS (LSD)** | Integrated & Validated (`x86_64` CPU) | MLIR AOT (`xc_pbe_kernels_mlir.o`) + `src/xc/xc_pbe_driver.cpp` (preserves `EPS_CLAMP = 2.220446e-12`) | Yes | `CP2K_MLIR_XC=0\|1` | Standalone ASan/UBSan + 113-bit `__float128` + CP2K LSD regtests |
| **LibXC Fast Paths** | Integrated & Validated (`x86_64` CPU) | MLIR AOT (`xc_libxc_kernels_mlir.o`) for `LDA_C_PW` (unpol/pol) & `GGA_X_OPTB86B_VDW` (unpol/pol) | Yes (per-point LibXC callback) | `CP2K_MLIR_XC=0\|1` | Standalone parity & 113-bit math tests (`test_xc_gga_legality`, `test_math_accuracy`); other functionals fall back to LibXC |
| **Nonlocal vdW (DRSLL/LMKLL)** | Integrated & Validated (`x86_64` CPU) | MLIR AOT (`vdw_q0_kernels_mlir.o`, `vdw_energy_mlir.o`) + Half-Z ray pipeline + AVX-512 LUT | Yes | `CP2K_MLIR_VDW=0\|1`, `CP2K_VDW_BATCH=1\|2` | Standalone parity (`test_vdw_legality`, `test_math_accuracy`) + `vdw` regtests + `vdw_prod` |
| **Realspace Grid Collocate** | Integrated & Validated (`x86_64` CPU) | MLIR AOT (`grid_move_center`, `grid_collocate`) for orthorhombic cells: `move_center` $l \le 4$, `z2xy` $l_p \le 6$, fused plane $l_p \le 5$ | Yes (automatic for $l_p > 5$ or non-orthorhombic) | `CP2K_MLIR_GRID=0\|1..14` | Standalone adjoint/parity (`test_grid_legality`) + `grid` regtests; $l_p \ge 6$ (e.g. $(f,f)$) falls back to C |
| **Realspace Grid Integrate** | Integrated & Validated (`x86_64` CPU) | MLIR AOT (`grid_move_center`, `grid_integrate`) for orthorhombic cells: `move_center` $l \le 4$, `z2xy` & fused plane $l_p \le 6$ | Yes (automatic for $l_p > 6$ or non-orthorhombic) | `CP2K_MLIR_GRID=0\|1..14` | Standalone adjoint/parity (`test_grid_legality`) + `grid` regtests |
| **Distributed PW / FFT** | Integrated & Validated (`x86_64` CPU) | `src/pw/` Half-Z Hermitian R2C/C2R & Full-Z C2C FFTW3 + MLIR `pw_kernels_mlir.o` + `linalg_kernels_mlir.o` | Yes (auto Full-Z when non-halfspace / complex) | `CP2K_MLIR_PW`, `CP2K_MLIR_PW_HALF`, `CP2K_MLIR_PW_RAY_XC` | Standalone parity (`test_pw_fft_legality`) + `fft`/`xc`/`vdw` regtests; Ray-XC covers orthorhombic RKS GGA |
| **OT Minimizer & Preconditioners** | Integrated & Validated (`x86_64` CPU) | `src/ot/` 1D row-slab DIIS/CG/SD, Taylor/eigen, closed-loop Schulz/Cholesky (`FULL_SINGLE_INVERSE`, `FULL_ALL`), MLIR `ot_kernels_mlir.o` | Yes (unsupported preconditioners/modes fall back to DBCSR) | `CP2K_MLIR_OT`, `CP2K_MLIR_OT_HOTELLING`, `CP2K_MLIR_OT_DM` | MPI ASan/UBSan (`test_ot_legality`, `test_linalg_ot_kernels`) + `scf` regtests + `h2o64_pbe_md5` / `h2o128_qzv3p` |
| **Core Pseudopotentials (PPL/PPNL)** | Integrated & Validated (`x86_64` CPU) | Portable zero-intrinsic C++20 `Vec8` Obara–Saika PPL + factorized PPNL + MLIR `core_kernels_mlir.o` | Yes (falls back when $l > l_{\max}$ or $n_{ct} > 4$) | `CP2K_MLIR_CORE=0\|1` | Standalone parity (`test_core_kernels`, `test_core_pp_legality`, `test_math_accuracy`) + `h2o64_molopt_pbe` |
| **ARM SVE (`arm_sve`)** | **Codegen only** (not scientifically validated on hardware) | Cross-compiled, vector-length-agnostic AOT schedules (`+sve`, scalable `cntd`/`whilelo` loops, no fixed-VL `ptrue`) | — | — | IR/ASM codegen verified across all 12 payloads; runtime execution & numerical validation pending ARM SVE hardware |
| **NVIDIA GPU (`nvidia_gpu`)** | **Codegen only** (not integrated) | Not yet integrated into CP2K runtime (host/device residency & stream runtime pending) | — | — | `sm_80` PTX (NVVM) codegen verified across all 12 payloads with `0` device-captured host allocations (`verify_schedule_library.sh`); no GPU runtime execution yet |
| **AMD GPU (`amd_gpu`)** | **Codegen only** (not integrated) | Not yet integrated into CP2K runtime (host/device residency & stream runtime pending) | — | — | `gfx90a` AMDGCN (ROCDL) codegen verified across all 12 payloads with `0` device-captured host allocations (`verify_schedule_library.sh`); no GPU runtime execution yet |

## 2. Registry-Derived AOT Payload Matrix

Derived from [mlir/schedule-library/registry.py](../../mlir/schedule-library/registry.py):
- **Generated Kernels (Codegen)**: `12` production `.o` payloads × `7` targets (`x86_avx512`, `x86_avx2`, `x86_generic`, `arm_sve`, `aarch64_neon`, `nvidia_gpu`, `amd_gpu`) = `84` codegen compilations.
- **Integrated Computational Paths**: `12` CPU production modules (`0` GPU modules integrated).
- **Scientifically Validated Paths**: `12` CPU production modules on `x86_64` CPU (`arm_sve`, `aarch64_neon`, `nvidia_gpu` and `amd_gpu` remain codegen-only).

| Payload | Generated Kernel (`.o` / Pipelines) | Codegen Targets | Integrated Computational Path | Scientific Validation |
| --- | --- | --- | --- | --- |
| `vdw_energy_packed` | `vdw_energy_mlir.o` (`cpu_compute_bound` / `gpu_compute`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `mlir/csrc/cp2k_mlir_vdw_bridge.cpp (CP2K_MLIR_VDW)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `vdw_q0_kernels` | `vdw_q0_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `mlir/csrc/cp2k_mlir_vdw_bridge.cpp (CP2K_MLIR_VDW)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `xc_gga_kernels` | `xc_gga_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `src/xc/xc_gga_ops.cpp (CP2K_MLIR_XC)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `xc_libxc_kernels` | `xc_libxc_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `src/xc/xc_gga_ops.cpp (CP2K_MLIR_XC)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `xc_pbe_kernels` | `xc_pbe_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `src/xc/xc_pbe_driver.cpp (CP2K_MLIR_XC)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `pw_kernels` | `pw_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `src/pw/pw_ops.cpp + pw_fft_exec.cpp + qs_dispersion_nonloc_kernels.c` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `linalg_kernels` | `linalg_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `src/pw/pw_ops.cpp + src/ot/ (CP2K_MLIR_PW/OT)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `ot_kernels` | `ot_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `src/ot/ot_minimizer.cpp + ot_preconditioner.cpp (CP2K_MLIR_OT)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `core_kernels` | `core_kernels_mlir.o` (`cpu_memory_bound` / `gpu_memory`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `src/aobasis/core_ppl_integrals.cpp (CP2K_MLIR_CORE)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `grid_move_center` | `grid_move_center_mlir.o` (`cpu_masked_span` / `gpu_grid`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `mlir/csrc/cp2k_mlir_grid_bridge.cpp (CP2K_MLIR_GRID)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `grid_collocate` | `grid_collocate_mlir.o` (`cpu_masked_span` / `gpu_grid`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `mlir/csrc/cp2k_mlir_grid_bridge.cpp (CP2K_MLIR_GRID)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
| `grid_integrate` | `grid_integrate_mlir.o` (`cpu_masked_span` / `gpu_grid`) | x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon, nvidia_gpu, amd_gpu | CPU: `mlir/csrc/cp2k_mlir_grid_bridge.cpp (CP2K_MLIR_GRID)` (GPU: not integrated) | standalone_and_cp2k_regtests (x86_64_cpu; cross-target codegen only) |
