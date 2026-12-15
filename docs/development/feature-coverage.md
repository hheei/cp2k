# CP2K Accelerated Feature Coverage Matrix

Summary of computational paths accelerated by the MLIR AOT stack and modernized C++20 subsystems (`-DCP2K_USE_MLIR=ON`), their native CP2K fallback behavior, runtime switches, and verified scope.

Inspect runtime activation and fallback rates on any workload with `CP2K_MLIR_DIAG=1` (and workspace memory peaks with `CP2K_MLIR_MEM_STATS=1`). Query the live payload/target inventory directly from the compiler registry:

```shell
python3 mlir/schedule-library/compile_mlir.py coverage --format markdown
python3 mlir/schedule-library/compile_mlir.py coverage --format json
```

## 1. Subsystem Feature Matrix

| Capability | Accelerated Implementation | Native Fallback | Runtime Switch | Verified Scope |
| --- | --- | --- | --- | --- |
| **Built-in PBE RKS** | MLIR AOT (`xc_pbe_kernels_mlir.o`) + `src/xc/xc_pbe_driver.cpp` (d0 & d1, padded tails) | Yes | `CP2K_MLIR_XC=0\|1` | Standalone ASan/UBSan + 113-bit `__float128` (`test_pbe_legality`, `test_math_accuracy`) + CP2K regtests |
| **Built-in PBE UKS (LSD)** | MLIR AOT (`xc_pbe_kernels_mlir.o`) + `src/xc/xc_pbe_driver.cpp` (preserves `EPS_CLAMP = 2.220446e-12`) | Yes | `CP2K_MLIR_XC=0\|1` | Standalone ASan/UBSan + 113-bit `__float128` + CP2K LSD regtests |
| **LibXC Fast Paths** | MLIR AOT (`xc_libxc_kernels_mlir.o`) for `LDA_C_PW` (unpol/pol) & `GGA_X_OPTB86B_VDW` (unpol/pol) | Yes (per-point LibXC callback) | `CP2K_MLIR_XC=0\|1` | Standalone parity & 113-bit math tests (`test_xc_gga_legality`, `test_math_accuracy`); other functionals fall back to LibXC |
| **Nonlocal vdW (DRSLL/LMKLL)** | MLIR AOT (`vdw_q0_kernels_mlir.o`, `vdw_energy_mlir.o`) + Half-Z ray pipeline + AVX-512 LUT | Yes | `CP2K_MLIR_VDW=0\|1`, `CP2K_VDW_BATCH=1\|2` | Standalone parity (`test_vdw_legality`, `test_math_accuracy`) + `vdw` regtests + `vdw_prod` |
| **Realspace Grid Collocate** | MLIR AOT (`grid_move_center`, `grid_collocate`) for orthorhombic cells: `move_center` $l \le 4$, `z2xy` $l_p \le 6$, fused plane $l_p \le 5$ | Yes (automatic for $l_p > 5$ or non-orthorhombic) | `CP2K_MLIR_GRID=0\|1..14` | Standalone adjoint/parity (`test_grid_legality`) + `grid` regtests; $l_p \ge 6$ (e.g. $(f,f)$) falls back to C |
| **Realspace Grid Integrate** | MLIR AOT (`grid_move_center`, `grid_integrate`) for orthorhombic cells: `move_center` $l \le 4$, `z2xy` & fused plane $l_p \le 6$ | Yes (automatic for $l_p > 6$ or non-orthorhombic) | `CP2K_MLIR_GRID=0\|1..14` | Standalone adjoint/parity (`test_grid_legality`) + `grid` regtests |
| **Distributed PW / FFT** | `src/pw/` Half-Z Hermitian R2C/C2R & Full-Z C2C FFTW3 + MLIR `pw_kernels_mlir.o` + `linalg_kernels_mlir.o` | Yes (auto Full-Z when non-halfspace / complex) | `CP2K_MLIR_PW`, `CP2K_MLIR_PW_HALF`, `CP2K_MLIR_PW_RAY_XC` | Standalone parity (`test_pw_fft_legality`) + `fft`/`xc`/`vdw` regtests; Ray-XC covers orthorhombic RKS GGA |
| **OT Minimizer & Preconditioners** | `src/ot/` 1D row-slab DIIS/CG/SD, Taylor/eigen, closed-loop Schulz/Cholesky (`FULL_SINGLE_INVERSE`, `FULL_ALL`), MLIR `ot_kernels_mlir.o` | Yes (unsupported preconditioners/modes fall back to DBCSR) | `CP2K_MLIR_OT`, `CP2K_MLIR_OT_HOTELLING`, `CP2K_MLIR_OT_DM` | MPI ASan/UBSan (`test_ot_legality`, `test_linalg_ot_kernels`) + `scf` regtests + `h2o64_pbe_md5` / `h2o128_qzv3p` |
| **Core Pseudopotentials (PPL/PPNL)** | Portable zero-intrinsic C++20 `Vec8` Obara–Saika PPL + factorized PPNL + MLIR `core_kernels_mlir.o` | Yes (falls back when $l > l_{\max}$ or $n_{ct} > 4$) | `CP2K_MLIR_CORE=0\|1` | Standalone parity (`test_core_kernels`, `test_core_pp_legality`, `test_math_accuracy`) + `h2o64_molopt_pbe` |
| **GPU Execution (`nvidia_gpu`)** | Not yet implemented (host/device residency & stream runtime pending) | — | — | `sm_80` PTX codegen verified across all 16 payloads (`verify_schedule_library.sh`) |

## 2. Registry-Derived AOT Payload Matrix

Derived from [mlir/schedule-library/registry.py](../../mlir/schedule-library/registry.py) (`12` production `.o` libraries + `4` verify-only fixtures × `4` targets = `64` verified compilations):

| Payload | Production `.o` | CPU Pipeline | GPU Pipeline | Verified Targets |
| --- | --- | --- | --- | --- |
| `vdw_energy_packed` | `vdw_energy_mlir.o` | `cpu_compute_bound` | `gpu_compute` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `vdw_q0_kernels` | `vdw_q0_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `xc_gga_kernels` | `xc_gga_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `xc_libxc_kernels` | `xc_libxc_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `xc_pbe_kernels` | `xc_pbe_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `pw_kernels` | `pw_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `linalg_kernels` | `linalg_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `ot_kernels` | `ot_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `core_kernels` | `core_kernels_mlir.o` | `cpu_memory_bound` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `grid_move_center` | `grid_move_center_mlir.o` | `cpu_masked_2d` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `grid_collocate` | `grid_collocate_mlir.o` | `cpu_grid_plane` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `grid_integrate` | `grid_integrate_mlir.o` | `cpu_grid_plane` | `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
| `vdw_energy`, `weighted_contraction`, `vdw_spline`, `xc_postprocess` | verify-only fixtures | `cpu_compute_bound` / `cpu_memory_bound` | `gpu_compute` / `gpu_memory` | `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` |
