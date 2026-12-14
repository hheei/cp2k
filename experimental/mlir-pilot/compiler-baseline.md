# CP2K MLIR Pilot — Phase 0: Repository and Compiler Audit

- **Audit Date**: 2026-12-14
- **Host Hardware**: AMD Ryzen 9 9950X (Zen 5, 16 physical cores / 32 threads, 48 KiB L1d / 1 MiB L2 per core, AVX-512F/DQ/BW/VL/VNNI/BF16, 46 GiB RAM, Ubuntu 24.04.3 LTS)
- **Isolated Pilot Branch & Worktree**:
  - Bare repository: `/home/chlo/.local/share/cp2k/repo.git`
  - Pilot branch: `2026.2.1-mlir-pilot` (branched cleanly from `main` at `213fd762522cee747d0af9ca942584c72498df7a`)
  - Worktree: `/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/worktree`
  - Build tree: `/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/build/cp2k`
  - Sibling worktrees (`2026.2.1-cpu`, `2026.2.1-debug`, `2026.2.1-amd-cuda`, `2026.2.1-tric`) are left strictly untouched.

---

## 1. CP2K Version, Git Commit, and Build System

- **CP2K Version**: `2026.2.1` (`hheei/cp2k` research fork)
- **Baseline Git Commit**: `213fd762522cee747d0af9ca942584c72498df7a` (`Fix FFTW wisdom writability probe and int64 overflow guards`, 49 commits ahead of `origin/main` `bf588e2`)
- **Build System**: CMake `3.28.3` + Ninja `1.11.1` + `fypp` (`tools/build_utils/fypp`), with incremental change-aware test driver `tools/cp2k-dev` and plugin convention `plugins/tric/CMakeLists.txt` (embedded OBJECT library guarded by `option(CP2K_USE_TRIC ... OFF)`).
- **CP2K Build Flags (`cp2k.psmp --version`)**: `omp fftw3 libxc parallel scalapack libxs libxsmm tric`

---

## 2. Compilers and Versions

| Role | Compiler | Version | Path | Notes |
|---|---|---|---|---|
| CP2K Fortran baseline | GNU Fortran (`gfortran`) | `13.3.0` (`Ubuntu 13.3.0-6ubuntu2~24.04.1`) | `/usr/bin/gfortran` | Officially supported by CP2K (`CompilerConfiguration.cmake:10`) |
| CP2K C baseline | GCC (`gcc`) | `14.2.0` (`Ubuntu 14.2.0-4ubuntu2~24.04.1`) | `/usr/bin/gcc` | Matched with `ccache` |
| CP2K C++ baseline | G++ (`g++`) | `14.2.0` (`Ubuntu 14.2.0-4ubuntu2~24.04.1`) | `/usr/bin/g++` | Matched with `ccache` |
| MLIR C/C++ toolchain | Clang / Clang++ 20 | `20.1.2` (`0ubuntu1~24.04.3`) | `/usr/bin/clang-20`, `/usr/bin/clang++-20` | Also installed: Clang 18 (`18.1.3`) |
| Alternate local toolchain (not used for pilot) | AMD AOCC | `5.2.0` (LLVM 17 + classic `flang1`/`flang2`) | `/home/chlo/.local/share/aocc/5.2.0/...` | Used by `2026.2.1-amd-cuda` worktree; classic Flang, not LLVM Flang/FIR |

---

## 3. MPI and OpenMP Configuration

- **MPI Implementation**: Open MPI `4.1.6` (`libopenmpi-dev 4.1.6-7ubuntu2`, MPI standard `3.1`)
  - Launchers: `/usr/bin/mpiexec`, `/usr/bin/mpirun`
  - Fortran interface: `mpi` module (`CP2K_USE_MPI=ON`, `CP2K_USE_MPI_F08=OFF` by default)
- **OpenMP**: OpenMP `4.5` (`-fopenmp`, `libgomp` from GCC 14 / 13) enabled across C, C++, and Fortran (`CP2K_USE_OPENMP` implicit in `psmp`).

---

## 4. Numerical Library Dependencies

Prebuilt CPU dependencies are located in `/home/chlo/.local/share/cp2k/source/2026.2.1-cpu/deps` (reused read-only by the `2026.2.1-mlir-pilot` build via `-DCMAKE_PREFIX_PATH`):

| Library | Version | Location / Configuration |
|---|---|---|
| **DBCSR** | `2.10.0` | `deps/lib/libdbcsr.a`, `libdbcsr_c.a` (MPI + OpenMP + LIBXS + LIBXSMM, CPU-only) |
| **LIBXSMM** | `2.0.0` | `deps/lib/libxsmm.so.2.0.0`, `libxsmmf.so.2.0.0` (runtime JIT AVX2/AVX-512) |
| **LIBXS** | `1.0.0` | `deps/lib/libxs.so.1.0.0` |
| **BLAS / LAPACK** | OpenBLAS `0.3.26` | `/usr/lib/x86_64-linux-gnu/libopenblas.so`, `openblas-pthread/liblapack.so` |
| **ScaLAPACK** | `2.2.1` | `/usr/lib/x86_64-linux-gnu/libscalapack-openmpi.so` |
| **FFTW3** | `3.3.10` | `deps/lib/libfftw3.so.3.6.10`, `libfftw3_omp.so` (built with `--enable-avx2 --enable-avx512`) |
| **LibXC** | `7.0.0` | `deps/lib/libxc.so.15`, `libxcf03.so.15` |

---

## 5. Existing Compiler Flags and Optimization Settings

From `cmake/CompilerConfiguration.cmake` and `build/cp2k/CMakeCache.txt` (`CMAKE_BUILD_TYPE=Release`):
- **Fortran (`gfortran 13.3.0`)**:
  `-O3 -march=native -mtune=native -funroll-loops -fopenmp -fPIC -std=f2008 -ffree-form -fimplicit-none -g -fno-omit-frame-pointer -fbacktrace -fallow-argument-mismatch`
  (Note: GCC 13 resolves `-march=native` on Zen 5 to `-march=znver4 -mtune=znver4` with full `avx512f/dq/bw/vl/vnni/bf16` and `fma` enabled.)
- **C / C++ (`gcc`/`g++ 14.2.0`)**:
  `-O3 -DNDEBUG -march=native -mtune=native -funroll-loops -fopenmp -fPIC -g -fno-omit-frame-pointer`

---

## 6. LLVM, Clang, MLIR, and Flang Audit

### Installed System Packages
- **LLVM 20 (`20.1.2`)**: `llvm-20`, `llvm-20-dev`, `llvm-20-tools`, `llvm-20-runtime`, `libllvm20`, `clang-20`, `clang-tools-20` (installed system-wide in `/usr/lib/llvm-20/bin`: `clang-20`, `clang++-20`, `opt`, `llc`, `llvm-objdump`, `llvm-mca`, `FileCheck`).
- **LLVM 18 (`18.1.3`)**: `llvm-18`, `llvm-18-dev`, `clang-18`, `lld`.
- **MLIR (`20.1.2`)**: Not installed system-wide prior to this audit (`mlir-20-tools`, `libmlir-20`, `libmlir-20-dev` available in Ubuntu `noble-updates` matching exact installed `libllvm20 1:20.1.2-0ubuntu1~24.04.3`).
  - **Self-contained user-space provisioning** (matching `/home/chlo/.local/share/aocc/5.2.0` convention, zero root privileges required): downloaded and unpacked `mlir-20-tools`, `libmlir-20`, and `libmlir-20-dev` (`1:20.1.2-0ubuntu1~24.04.3`) into `/home/chlo/.local/share/cp2k/dependencies/mlir-20/root`.
  - **Verified tools**:
    - `mlir-opt` (`Ubuntu LLVM version 20.1.2`, Transform Dialect, `linalg`, `tensor`, `scf`, `vector`, `memref`, `arith`, `math`, `func`, `llvm`, one-shot bufferization, bare-pointer C ABI)
    - `mlir-translate` (`Ubuntu LLVM version 20.1.2`, `--mlir-to-llvmir`)
    - `opt` & `llc` (`/usr/lib/llvm-20/bin/`, `-mcpu=native` → `znver5` AVX-512)
- **LLVM Flang (`flang-20`)**: Not installed; **confirmed unsupported by CP2K**:
  - `cmake/CompilerConfiguration.cmake:10` explicitly restricts `CP2K_Fortran_COMPILER_LIST` to `"GNU;Intel;IntelLLVM;NAG;Cray;PGI;NVHPC"` (LLVM `Flang` is absent and triggers an unsupported compiler warning).
  - `cmake/CheckCompilerSupport.cmake` additionally requires full F2008 feature checks (`f2008-norm2`, `f2008-block_construct`, `f2008-contiguous`, `f95-reshape-order-allocatable`).
  - **Architecture Decision**: Keep `gfortran 13.3.0` as the CP2K Fortran baseline, use LLVM/MLIR 20.1.2 + `clang-20`/`clang++-20` for AOT MLIR compilation and C/C++ harness/controls, and integrate generated kernels via Fortran `ISO_C_BINDING` + minimal flat C ABI.

---

## 7. Baseline Build & Correctness Verification

1. **Clean Baseline Build (`2026.2.1-mlir-pilot`, `213fd76`, zero code modifications)**:
   - Targets built: `cp2k-bin` (`bin/cp2k.psmp`), `libcp2k.so.2026.2.1`, `test_tric_unit`, `test_tric_golden` (`4050/4050` Ninja steps, `0` errors).
2. **Existing Correctness Tests (PASS)**:
   - **TRIC CTest** (`ctest --test-dir build/cp2k/plugins/tric`): `2/2` passed (`tric_unit`, `tric_golden`, `0.16 s`).
   - **CP2K vdW Regression Suite** (`tools/cp2k-dev test vdw --level check --ranks 2 --threads 1`):
     - `QS/regtest-dft-vdw-corr-1`: `10/10` OK (`7.67 s`)
     - `QS/regtest-dft-vdw-corr-3`: `16/16` OK (`22.22 s`)
     - **Total**: **`26/26 CORRECT` (`0 FAILED`, `0 WRONG`)**.
3. **Local Zen 5 Representative Baseline Workload (`cupc_small.inp`, 32-atom CuPc/water slab, UKS `optB86b-vdW`/`DRSLL`, `CUTOFF 600 Ry`, `PW_GRID NS-FULLSPACE`, `IMPLICIT MIXED_PERIODIC`, `ENERGY_FORCE`, `MAX_SCF 6`, 4 MPI ranks × 1 OMP thread)**:
   - `ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] = -220.323420730194840`
   - `CP2K` total: `39.677 s` avg / `39.689 s` max
   - `calculate_dispersion_nonloc` (7 calls): `14.555 s` avg / `14.560 s` max (`36.7%` of total)
   - `vdW_energy_half` (7 calls): `1.964 s` avg / `1.996 s` max (`5.0%` of total, `13.7%` of vdW)
   - `xc_vxc_pw_create` (7 calls): `11.143 s` avg / `11.148 s` max
   - `ot_diis_step` (6 calls): `0.006 s`, `apply_preconditioner_dbcsr` (14 calls): `0.005 s`
