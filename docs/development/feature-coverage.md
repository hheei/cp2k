# CP2K Accelerated Feature Coverage Matrix

Summary of computational paths accelerated by CP2K's pure modern Fortran, C, and C++20 subsystems (`-O3 -fno-math-errno`, zero `-ffast-math`, zero MLIR/LLVM build dependencies), clearly distinguishing three maturity stages:

1. **Vectorized / Structured Kernel**: Portable C++20 (using `src/common/cp2k_simd_math.hpp` where needed) or focused native microkernel passes structural checks (`0` hot-loop allocations, `0` `@plt` `libm` fallbacks in vectorized loops).
2. **Integrated Computational Path**: Wired into CP2K's production C/Fortran runtime with native fallback and explicit runtime switches.
3. **Scientifically Validated**: Verified numerically against independent references (113-bit `__float128`, finite-difference/adjoint identities, ASan/UBSan) and CP2K physics regression suites on executed hardware.

Inspect runtime activation and fallback rates on any workload with `CP2K_HPC_DIAG=1` (and rank-0 + cross-rank workspace vs OS process RSS memory accounting with `CP2K_HPC_MEM_STATS=1`), emitting `HPC|` diagnostic lines. Run standalone legality & 113-bit accuracy checks with:

```shell
tools/hpc_tests/run_legality_tests.sh
```

## 1. Subsystem Feature Matrix

| Capability | Stage | Accelerated Implementation | Native Fallback | Runtime Switch | Scientific Validation Scope |
| --- | --- | --- | --- | --- | --- |
| **Built-in PBE RKS** | Integrated & Validated (`x86_64` CPU) | Pure C++20 `src/xc/xc_pbe_kernels.hpp` + `src/xc/xc_pbe_driver.cpp` (d0 & d1, SIMD math) | Always active (pure C++20) | — | Standalone ASan/UBSan + 113-bit `__float128` (`test_pbe_legality`, `test_math_accuracy`) + CP2K regtests |
| **Built-in PBE UKS (LSD)** | Integrated & Validated (`x86_64` CPU) | Pure C++20 `src/xc/xc_pbe_kernels.hpp` + `src/xc/xc_pbe_driver.cpp` (preserves `kEpsClamp = 2.220446e-12`) | Always active (pure C++20) | — | Standalone ASan/UBSan + 113-bit `__float128` + CP2K LSD regtests |
| **LibXC Fast Paths** | Integrated & Validated (`x86_64` CPU) | Pure C++20 `src/xc/xc_libxc_fast.hpp` + `src/xc/xc_gga_ops.cpp` for `LDA_C_PW`, `GGA_X_OPTB86B_VDW`, fused `optB86b+PW92`, and `XC -> PW` fused ray-space C ABI (`cp2k_xc_pw_c_api.h`) | Yes (per-chunk LibXC callback) | — | Standalone parity & 113-bit math tests (`test_xc_gga_legality`, `test_math_accuracy`); other functionals use LibXC |
| **Nonlocal vdW (DRSLL/LMKLL)** | Integrated & Validated (`x86_64` CPU) | Unified C++20 `src/qs_dispersion_nonloc_ops.{h,cpp}` + `qs_dispersion_nonloc_kernels.hpp` (Half-Z ray pipeline + isolated AVX-512 `VdwTab24` LUT) + C17 cold fallbacks (`src/qs_dispersion_nonloc_kernels.c`) | Yes (C17 `K=1`/non-packed fallback) | `CP2K_VDW_BATCH=1\|2`, `CP2K_VDW_PERSIST_WS=0\|1`, `CP2K_VDW_PERSIST_THETAS=0\|1` | Standalone parity (`test_vdw_legality`, `test_math_accuracy`) + `vdw` regtests + `vdw_prod` |
| **Realspace Grid Collocate** | Integrated & Validated (`x86_64` CPU) | Factorized C++20 `src/grid/cpu/grid_cpu_factorized.{h,cpp}` for orthorhombic cells: `move_center` $l \le 4$, `z2xy` $l_p \le 6$, fused plane $l_p \le 5$ | Yes (automatic for $l_p > 5$ or non-orthorhombic) | `CP2K_HPC_GRID=0..7` (bitmask) | Standalone adjoint/parity (`test_grid_legality`) + `grid` regtests; $l_p \ge 6$ (e.g. $(f,f)$) falls back to C |
| **Realspace Grid Integrate** | Integrated & Validated (`x86_64` CPU) | Factorized C++20 `src/grid/cpu/grid_cpu_factorized.{h,cpp}` for orthorhombic cells: `move_center` $l \le 4$, `z2xy` & fused plane $l_p \le 6$ | Yes (automatic for $l_p > 6$ or non-orthorhombic) | `CP2K_HPC_GRID=0..7` (bitmask) | Standalone adjoint/parity (`test_grid_legality`) + `grid` regtests |
| **Distributed PW / FFT & Implicit Z-DCT** | Integrated & Validated (`x86_64` CPU) | `src/pw/` Half-Z R2C/C2R & Full-Z C2C FFTW3 (`pw_fft_exec.cpp`), `pw_ray_strips.hpp`, `pw_transpose.hpp`, `pw_ops.cpp`, portable C11 `pw_copy_kernels.c`, concurrent pin-safe `pw_dct_z.{hpp,cpp}` (`NEUMANN_DIRECTIONS Z`), and OpenMP `surface_dipole.F` | Yes (auto Full-Z when non-halfspace / complex) | `CP2K_IMPLICIT_VACUUM=0\|1` | Standalone parity (`test_pw_fft_legality`, `test_pw_dct_z`) + `fft`/`xc`/`vdw`/`implicit` regtests |
| **OT Minimizer & Preconditioners** | Integrated & Validated (`x86_64` CPU) | `src/ot/` 1D row-slab DIIS/CG/SD, Taylor/eigen, read-only import of ScaLAPACK/DBCSR preconditioner inverses, C++20 `ot_linalg_kernels.hpp` | Yes (eligibility decided collectively at SCF init; unsupported preconditioners/modes use DBCSR) | `CP2K_HPC_OT_DM=0\|1` | MPI ASan/UBSan (`test_ot_legality`, `test_ot_kernels`) + `scf` regtests + `h2o64_pbe_md5` / `h2o128_qzv3p` |
| **Core Pseudopotentials (PPL/PPNL)** | Integrated & Validated (`x86_64` CPU) | Portable zero-intrinsic C++20 `Vec8` Obara–Saika PPL (`core_ppl_integrals.cpp`) + factorized PPNL (`core_ppnl_contraction.cpp`) | Yes (falls back when $l > l_{\max}$ or $n_{ct} > 4$) | — | Standalone parity (`test_core_pp_legality`, `test_math_accuracy`) + `h2o64_molopt_pbe` |
| **CDFT Constraints (Becke & Hirshfeld)** | Integrated & Validated (`x86_64` CPU) | Spatial-pruned zero-OOM C++20 Becke weight & streaming force (`src/qs_cdft_becke_kernels.{h,cpp}`) + OpenMP/streaming Hirshfeld (`src/qs_cdft_methods.F`) | Yes (legacy Fortran for non-orthorhombic / `IN_MEMORY`) | `CP2K_HPC_CDFT_BECKE=0\|1` | Standalone ASan/UBSan + FPE + FD parity (`test_becke_kernels`) + `qs_cdft_methods.F` check |

## 2. Active Runtime Controls

Only active controls parsed by `src/` remain (legacy A/B binary subsystem toggles were retired in Phase 4 consolidation):

| Category | Environment Variables | Default / Values |
| --- | --- | --- |
| **Diagnostics** | `CP2K_HPC_DIAG`, `CP2K_HPC_MEM_STATS` | `0` (`1` enables `HPC|` dispatch/RSS summary) |
| **Memory / Batching / Algorithm** | `CP2K_VDW_BATCH`, `CP2K_VDW_PERSIST_WS`, `CP2K_VDW_PERSIST_THETAS`, `CP2K_HPC_OT_DM` | `CP2K_VDW_BATCH=1\|2` (default `2`), `PERSIST_*=0\|1` (default `1`), `OT_DM=0\|1` (default `1`) |
| **Stage / Fallback Debug Controls** | `CP2K_HPC_GRID`, `CP2K_IMPLICIT_VACUUM`, `CP2K_HPC_CDFT_BECKE` | `GRID=0..7` bitmask (default `7`), `IMPLICIT_VACUUM=0\|1` (default `1`), `CDFT_BECKE=0\|1` (default `1`) |

## 3. Architecture & Target Portability Status

Derived from `src/CMakeLists.txt` (`CP2K_HPC_SRCS_CPP`) and [engineering-knowledge-handbook.md](engineering-knowledge-handbook.md):
- **CPU Compilation**: All `CP2K_HPC_SRCS_CPP` translation units compile cleanly with the host C++20 compiler under `-Wall -Wextra -fno-math-errno -fvisibility=hidden` (zero external AOT object blobs, full `--build-profile sanitize` ASan/UBSan coverage).
- **Target Portability**: Scalar/vector strict-FP C++20 kernels (`cp2k_simd_math.hpp`, XC, Core PP, OT, Grid, PW strips, `pw_copy_kernels.c`, Becke CDFT) rely on standard compiler auto-vectorization (`x86_64` AVX-512/AVX2/generic and `aarch64` NEON/SVE), while compact native intrinsic microkernels (`VdwTab24` in `src/qs_dispersion_nonloc_kernels.hpp`, `src/pw/pw_transpose.hpp`) provide guarded portable C++20 fallbacks when target SIMD macros are absent.
- **Validation Scope**: Currently scientifically validated on `x86_64` CPU; `aarch64` hardware validation and GPU offload runtime integration via `src/offload/` remain deferred.
