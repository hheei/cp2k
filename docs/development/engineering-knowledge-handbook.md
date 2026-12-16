# CP2K Technical Architecture & Numerical Methods Reference

Architectural overview, numerical stability contracts, empirical hardware trade-offs, reference benchmarks, and open problems for CP2K's modern C++20 subsystems and MLIR AOT compiler stack.

For build instructions and daily workflows, see [DEVELOP.md](../../DEVELOP.md), [docs/development/cp2k-dev.md](cp2k-dev.md), and [mlir/README.md](../../mlir/README.md).

---

## 1. Subsystem Architecture & Layering

MLIR AOT compilation is a mandatory build-time dependency (zero runtime Python/LLVM dependency in compiled binaries); accelerated paths stay independently switchable at runtime via lock-free environment flags (`CP2K_MLIR_{CORE,OT,PW,GRID,XC,VDW}=0|1`, plus `CP2K_MLIR_OT_DM`). Implementation tiers follow the [Library-First Charter](../../DEVELOP.md#library-first-charter--gpu-ready-separations): mature libraries → portable C++20/Fortran → MLIR AOT for four proven domains.

### 1.1 Production Subsystems

| Subsystem | Source | Responsibility | External Dependencies |
| --- | --- | --- | --- |
| **HPC Runtime** | `src/common/cp2k_hpc_runtime.hpp` | `CachedEnvFlag`, `parse_env_int`, `parallel_range`, `parallel_tile`, `AlignedBuf<T>`, weak-symbol `OpenBlasSingleThreadGuard`. | Header-only C++20; zero `<fftw3.h>`, zero `<mpi.h>`. |
| **MPI Wrapper** | `src/common/cp2k_hpc_mpi.hpp` | Opt-in `MpiComm` value wrapper with serial fallback when `!__parallel`. | `<mpi.h>` (used by `src/ot/` only). |
| **SCF / OT Linear Algebra** | `src/ot/{cp2k_ot_c_api.h,ot_c_api.cpp,ot_distributed_ops.{hpp,cpp},ot_minimizer.{hpp,cpp},ot_preconditioner.{hpp,cpp},ot_linalg_kernels.hpp}` | Persistent 1D row-slab multi-spin OT sessions with init-time preallocated scratch, BSR/dense operator caches, read-only import/application of CP2K-built (ScaLAPACK/DBCSR) preconditioners, DIIS/CG/Taylor minimizer. | `cp2k_hpc_mpi.hpp`, BLAS/LAPACK, portable C++ streaming helpers (`ot_linalg_kernels.hpp`), AOT `ot_p2m_b_row`. |
| **Distributed PW / Half-Z FFT** | `src/pw/{cp2k_pw_c_api.h,pw_c_api.cpp,pw_fft_plan.{hpp,cpp},pw_fft_exec.{hpp,cpp},pw_simd_transpose.hpp,pw_copy_kernels.c}` | Half-Z Hermitian R2C/C2R FFTW3 RAII plans (`CP2K_PW_HAVE_FFTW_THREADS`), slab↔ray pack/unpack buffers (MPI `Alltoallv` invoked by Fortran caller), SSE2 gather/scatter, AVX-512/AVX2 register transposes. | `fftw3`, AOT `pw_*` transposes/strips + portable C++ elementwise helpers (zero `<mpi.h>` in C++ TUs). |
| **XC Functionals** | `src/xc/{cp2k_xc_c_api.h,xc_gga_ops.cpp,xc_pbe_driver.cpp,xc_libxc_kernels.c}` | Built-in RKS/UKS PBE, ray-space Half-Z RKS XC, LibXC PW92/optB86b/vW fast paths. | `cp2k_hpc_runtime.hpp`, AOT `xc_*`, optional LibXC fallback. |
| **Core Pseudopotentials** | `src/aobasis/{cp2k_core_pp_c_api.h,core_os_tables.hpp,core_ppl_integrals.cpp,core_ppnl_contraction.cpp}` | Portable zero-intrinsic C++20 `Vec8` Obara–Saika VRR/HRR (`core_ppl`) and factorized PPNL contraction (`core_ppnl`). | `cp2k_hpc_runtime.hpp`, AOT `core_ppl_aux_tile8`. |
| **MLIR Bridges** | `mlir/csrc/{cp2k_mlir_vdw.{h,_bridge.cpp},cp2k_mlir_grid.{h,_bridge.cpp}}`, `src/qs_dispersion_nonloc_kernels.c` | Nonlocal vdW half-Z ray pipeline + AVX-512 `vpermi2pd` LUT; factorized $O(l^7)$ orthorhombic Grid collocate/integrate bridge. | `pw_simd_transpose.hpp`, `fftw3`, AOT `vdw_*` & `grid_*`. |
| **MLIR AOT Compiler** | `mlir/schedule-library/{registry,mlir_ir,mlir_math_ops,schedules,compile_mlir,abi,toolchain}.py` | Single `PayloadSpec` registry generating 11 AOT `.o` libraries and the IR-derived `cp2k_mlir_kernels_abi.h` (72 symbols, no `_tile64`/`_b8` fixed-tile ABI); portable `CP2K_MLIR_TARGET=auto` / `CP2K_MLIR_MCPU=""` defaults (`x86-64-v4`/`x86-64-v3`/`+sve`) and pinned `mlir/toolchain/pixi.{toml,lock}`. | Build-time only (`dependencies/mlir-20-python`). |

### 1.2 Implementation Layer Boundaries

- **MLIR AOT (`mlir/schedule-library/`)**: Fused elementwise chains, SIMD FP64 transcendentals (`mlir_math_ops.py`), small dense contractions (vdW $q_1 \times q_2$, OT vectors), and masked dynamic-span loops (Grid collocate/integrate) across `x86_avx512`, `x86_avx2`, `x86_generic`, VL-agnostic `arm_sve`, `aarch64_neon`, `nvidia_gpu` (`sm_80` PTX via NVVM) and `amd_gpu` (`gfx90a` AMDGCN via ROCDL, also covering HYGON DCU) with zero heap allocations. The fused FP64 math in the frozen `mlir_math_ops.py` (`467 LOC`) avoids `libm` because GCC emits no `libmvec` calls under CP2K's strict FP model; this is a measured per-kernel decision, not a universal zero-`libm` rule (Section 3.3).
- **Portable Zero-Intrinsic C++20**: Short irregular recurrences and L1-resident factorized contractions (`core_ppl` `Vec8` VRR/HRR, `core_ppnl`, small-$k$ BLAS3/LAPACK orchestration).
- **Minimal Native Microkernels**: Three empirically justified survivors where LLVM/MLIR lowering lags hardware instructions: (1) AVX-512 `vpermi2pd` 3-ZMM LUT (`src/qs_dispersion_nonloc_kernels.c`), (2) AVX-512/AVX2 $8\times 8$ FP64 and $4\times 4$ `c128` register transposes (`src/pw/pw_simd_transpose.hpp`), and (3) 4×-unrolled SSE2 indirect gather/scatter (`src/pw/pw_copy_kernels.c`).
- **Library Isolation Tiers**: `cp2k_hpc_{runtime,mpi}.hpp`, `src/aobasis/core_*`, `src/xc/xc_{gga_ops,pbe_driver}`, and `src/ot/ot_{distributed_ops,minimizer,preconditioner}` are free of CP2K Fortran types (adapter logic stays in `*_c_api.cpp`). `src/pw/pw_{fft_plan,fft_exec,simd_transpose}` requires only removing magic span integers (`211`/`212`) and caching plan handles to become standalone; `cp2k_mlir_{vdw,grid}_bridge.cpp` remain intentionally coupled to CP2K data layouts.

---

## 2. Numerical Formulations & Stability Contracts

### 2.1 OT & Distributed Linear Algebra (`src/ot/`)

| Component | Formulation & Invariant | Numerical Guarantee |
| --- | --- | --- |
| **Preconditioner Inverse Ownership** (`ot_preconditioner.cpp`) | $P^{-1}$ is built by CP2K's mature ScaLAPACK (`cp_fm_cholesky_*`) / DBCSR (`invert_Hotelling`) solvers and imported read-only into 1D row slabs via a staged `std::unique_ptr` with collective validation and atomic publication. | No custom distributed $N \times N$ inversion in the resident path; 2D block-cyclic scaling for $P \ge 64$ comes from the library. |
| **Execution Boundaries** (`ot_c_api.cpp`, `ot_minimizer.cpp`) | Session scratch (per-spin slabs, DIIS/QR history, $k \times k$ / `dsyevd` / DM-strip workspaces) is allocated once at creation and agreed via `allreduce_land`; variable-pattern metadata (`import_dbcsr`, DM plan) uses checked `int64_t` counts and agrees failure before any collective. Eligibility is decided collectively before the SCF loop; an active-session failure aborts instead of falling back to stale DBCSR orbitals. | Zero heap allocation in steady-state SCF steps; no rank-local OOM can skip a collective its peers entered. |
| **Matrix Functions (`sin`/`cos` Taylor)** (`ot_minimizer.cpp`) | Symmetric Lanczos with non-uniform seed plus exact PSD bounds $\max(d_{\max}, \|P\|_F/\sqrt{k}) \le \lambda_{\max}(P) \le \min(\|P\|_1, \|P\|_F)$; joint value + gradient remainder $\max(x^{N+1}, (N+1)x^{N+1/2})/(2N+2)!$ with monotonicity guard $x < (2N+3)(2N+4)$. | Eliminates uniform-seed antisymmetric blind spots (where $v_0 = \mathbf{1}/\sqrt{k}$ can underestimate $\lambda_{\max}$ by $>10^4\times$) and bounds steep-step gradient truncation error. |
| **Overlap Projection (`st.OS`)** (`ot_minimizer.cpp`) | Stores Cholesky factor `dpotrf('U')` and applies triangular solves `kk_potrs` rather than forming explicit `dpotri` inverses. | Preserves upper-triangle semantics for asymmetric non-canonical `FULL_ALL` preconditioners while eliminating $O(k^3)$ explicit-inverse amplification ($10^4\times$–$10^{10}\times$ smaller backward error on tested ill-conditioned systems). |
| **DIIS Extrapolation** (`ot_minimizer.cpp`) | Preserves the energy-weighted Pulay metric $B_{ij} = \Delta s^2 \langle g_i, P g_j \rangle$ via diagonal equilibration and Householder nullspace projection ($M = Z^T \tilde{B} Z$, rank-revealing eigensolve), falling back automatically to zero-squaring distributed QR-DIIS on error differences near the FP64 conditioning floor. | Preserves $P$-weighted Pulay energy-norm extrapolation on well-conditioned steps; on ill-conditioned fallback steps, switches to an unweighted Euclidean error-difference metric to avoid $\kappa(E)^2$ normal-equation breakdown. |

### 2.2 FP64 Transcendentals & Cancellation-Free Kernels (`mlir/schedule-library/mlir_math_ops.py`)

Verified against 113-bit `__float128` references and central finite differences (`mlir/tests/test_math_accuracy.cpp`; full tables in [numerical-math-accuracy.md](../../mlir/reports/numerical-math-accuracy.md)):

- **Core primitives (observed max error over tested finite domains)**: `exp_f64 <= 0.96 ULP` and `expm1_f64 <= 1.39 ULP` on `[-708, 708]`; `log1p_f64 <= 2.67 ULP` on `(-1, DBL_MAX]` (`<= 1.81 ULP` on `|u| <= 0.4`); zero `libm` calls and zero stack spills.
- **Accuracy impact across kernels**:
  - PBE UKS large-gradient `d1`: worst-case relative error reduced from `7.55e-2` to `2.64e-15`; low-density PBE from `3.77e-12` to `1.96e-16`.
  - Nonlocal vdW `q0` (branchless `expm1`/`log1p`): `8.69e-12` $\to$ `5.43e-16`.
  - LibXC PW92 polarized (`(1-\chi)(1+\chi)(1+\chi^2)` + `log1p`, matching LibXC 7.0.0 `fz20 = 1.709921`): `5.32e-12` $\to$ `6.96e-16` (also $-3$ divisions, $-13$ spills, $-5.2\%$ latency).
  - Core PPL `core_ppl_aux_tile8`: $\le 2.46\times 10^{-16}$ across $[0, 707.5]$ with clean underflow.

### 2.3 Physical Regularizations & Stopping-Tolerance Sensitivity

- **PBE UKS `EPS_CLAMP = 2.220446e-12`**: Intentional regularization of the integrable $O(\rho_\beta^{-1/3})$ minority-spin correlation derivative singularity (matching CP2K and LibXC `1e-12`), not an FP64 arithmetic defect. Preserved in lockstep with CP2K/LibXC.
- **vdW `q_min = 1e-5` floor**: Unreachable for standard DRSLL/LMKLL kernels ($q_0(10^{-12}, 0) = 5.90\times 10^{-4} \approx 59\,q_{\min}$); preserved in lockstep with `src/qs_dispersion_nonloc.F` for custom kernel tables.
- **`INVERSE_UPDATE` sensitivity at loose `EPS_SCF`**: Under `EPS_SCF = 1e-4` (`QS/regtest-ot-1/H2O-inverse_up.inp`), SCF terminates $\sim 2.9\times 10^{-7}\text{ Ha}$ above the ground state, so differing approximate inverses satisfying $\|I - XA\|_2 < 0.4$ shift the stopped energy by $O(10^{-11}\text{–}10^{-10}\text{ Ha})$. At converged `EPS_SCF = 1e-9`, upstream `INVERSE_UPDATE` and `INVERSE_CHOLESKY` converge in identical iterations to the same energy within $1.0\times 10^{-14}\text{ Ha}$ ($5.8\times 10^{-16}$ relative; see [ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md)). The resident OT path imports whichever inverse CP2K builds; it no longer carries its own iterative inversion.

---

## 3. Empirical Hardware & Algorithmic Trade-Offs

Observed on Zen 5 (AVX-512, 16 physical cores, DDR5) under MPI-dominant `16×1T` and `8×2T` concurrency:

### 3.1 Effective Strategies

- **Register-tiled MLIR contractions & Half-Z Hermitian transforms**: Explicit `q2=4` register tiling eliminates `u[4][20]` stack spills in vdW ($2.06\times$ fewer instructions, $23.7\times$ fewer LL misses); exact Half-Z R2C/C2R FFTs cut real-field PW traffic and `MPI_Alltoallv` time ($1.51\times$–$2.11\times$) while preserving bit-exact energies (`0.00e+00 Ha`) at `16×1T`.
- **Algebraic complexity reduction before vectorization**: Ruffini–Horner $O(l^9) \to O(l^7)$ factorization in Grid collocate/integrate and exact Gaussian factorization + flattened `OsTables` in Core PPL/PPNL deliver larger and more portable gains than micro-optimizing unfactorized nests.
- **Ray-space fusion**: Evaluating RKS XC gradients and divergence directly in Half-Z ray space eliminates 3D real-space intermediate grids (`xc_vxc_pw_create` $2.4\times$–$3.5\times$ faster).
- **1D row-slab residency with strict lifetime scoping**: Retaining `AO × MO` slabs in `src/ot/` cuts `dbcsr_multiply_generic` calls by $93\%$–$95\%$ (`ot_scf_mini` $2.3\times$–$3.1\times$ faster), with MPI redistribution scratch in caller-scoped `ImportScratch` and all session scratch preallocated once at session creation (zero steady-state SCF allocations; $1.0$-slab persistent `S_op` at $N=2048$).

### 3.3 Library-First Evidence (Phase 3)

| Question | Measurement | Decision |
| --- | --- | --- |
| **LIBXSMM `libxsmm_meqn` vs. MLIR `vdw_energy_packed`** (`1T`, `NQS=20`) | MLIR `96.08 ns/mode`; C++ + `libxsmm_dispatch_gemm` `109.65` (`1.14×` slower); `libxsmm_meqn` + GEMM `117.98` (`1.23×` slower, CPU-only, cannot fuse GEMM into the expression tree). | Keep MLIR for vdW; LIBXSMM stays at DBCSR/DBM/Grid GEMM boundaries. |
| **Strict-FP `libmvec` vs. MLIR fused math** (`-O3 -march=znver5 -fno-math-errno`, no `-ffast-math`) | GCC 14 emits no `libmvec` calls: `optB86b+pw92` `31.27` vs. MLIR `4.49 ns/pt` (`6.9×`, incl. derivatives); `vdw_q0` `12.73` vs. `3.28 ns/pt` (`3.8×`); `core_ppl_aux_tile8` GCC `17` spills + `8× exp@PLT` vs. MLIR `0` spills/calls. | Freeze `mlir_math_ops.py`, `core_ppl_aux_tile8`, `ot_p2m_b_row`; no blanket zero-`libm` rule for non-fused code. |
| **`src/ot/` custom distributed $N\times N$ inversion vs. ScaLAPACK/DBCSR** | `h2o64` `-0.14 s`, `h2o128` `0.001 s`, Struct A `0.609 s` (`0.18%`) gain, and loses to 2D block-cyclic ScaLAPACK at $P \ge 64$; 1D row-slab residency itself saves `6.6`–`7.3 s`. | Retired the custom inversion; keep the read-only import and the residency core. |


### 3.2 Anti-Patterns & Measured Pitfalls

| Anti-Pattern | Root Cause & Measured Cost | Adopted Alternative | Reference |
| --- | --- | --- | --- |
| **External MLIR calls for short irregular recurrences** (Core PPL VRR/HRR) | Call fragmentation ($55$–$1000+$ calls/batch, mean span $2.18$), `+2×` bufferization copies when `vf < 8`, or hardcoded `vector<8xf64>`. | Portable zero-intrinsic C++20 `Vec8` for VRR/HRR; MLIR solely for `core_ppl_aux_tile8`. | [mlir-python-compiler.md](../../mlir/reports/mlir-python-compiler.md) |
| **Hand-written AVX-512 intrinsics for Core PPL VRR/HRR** | Rigid intrinsic scheduling trailed compiler register allocation/scheduling by **$8\%$–$16\%$** on Zen 5. | By-value C++20 `Vec8` (both faster and target-portable). | [baseline-benchmarks.md](../../mlir/reports/baseline-benchmarks.md) |
| **Strided split-complex FFTW3 (`plan_guru_split_dft`) on CPU** | Poor DRAM bandwidth utilization under multi-rank concurrency vs. unit-stride C2C. | Ray-tiled unit-stride C2C FFTW3 (`LAYOUT=0`); reserve split-complex (`LAYOUT=1`) for GPU HBM. | [vdw-ray-pipeline.md](../../mlir/reports/archive/vdw-ray-pipeline.md) |
| **Over-slicing ray chunks (`256 B` bursts) tuned on 1T** | Won 1-thread latency ($1.60\times$) but regressed 8-thread bandwidth (`24.62 ms`) by thrashing DDR5 row buffers. | Tune batch sizes (`CP2K_VDW_BATCH=2`, saving `410 MiB/rank` at `8×2T` while improving CuPc wall time) under full-node concurrency. | [vdw-initial-benchmarks.md](../../mlir/reports/archive/vdw-initial-benchmarks.md) |
| **In-place overwrite across coupled $q_2$ tiles** | Write-after-read hazard corrupts $T_{c,q_2}$ read by later tiles (flagged by `one-shot-bufferize`). | Separate output buffer or disjoint ping-pong buffers. | [vdw-ray-pipeline.md](../../mlir/reports/archive/vdw-ray-pipeline.md) |
| **MLIR elementwise vectorization on interleaved stride-2/3 complex data** | Lowered `tensor.extract` to `vpgatherqd` + $2\times$ `vgatherqpd`, running **$3.56\times$ slower**. | Deinterleave to unit-stride tiles or use dedicated gather/transpose microkernels. | [xc-gga-pipeline.md](../../mlir/reports/archive/xc-gga-pipeline.md) |
| **MLIR `linalg.transpose` + `nontemporal` store** | MLIR 20 ignored `nontemporal` (`0 vmovntpd`) with 64-byte stack spills; scalar C transpose was **$6.1\times$ slower**. | Compact AVX-512/AVX2 register transposes in `src/pw/pw_simd_transpose.hpp`. | [vdw-consolidation.md](../../mlir/reports/archive/vdw-consolidation.md) |
| **MLIR `vgatherdpd` replacing AVX-512 `vpermi2pd` LUT** | **$2.1\times$–$2.5\times$ slower** on Zen 5 (no 3-ZMM in-register permute-LUT lowering). | Minimal `vpermi2pd` LUT in `src/qs_dispersion_nonloc_kernels.c`. | [simd-modernization.md](../../mlir/reports/archive/simd-modernization.md) |
| **Per-thread full-grid replication under OpenMP** (`grid_cpu_task_list.c`) | Caused **$+21.4\%$ collocate regression** at `8×2T` vs. `16×1T` on `h2o128_qzv3p` (zeroing + reduction traffic), whereas read-only `integrate` improved $-10.8\%$. | Replace with disjoint Z-slab spatial ownership (Section 5.1). | [architecture-and-roadmap.md](../../mlir/reports/architecture-and-roadmap.md) |
| **Symmetrizing `st.OS` prior to `dpotrf` in `FULL_ALL`** | Column-dependent $D_j$ makes $O = SC_0^T (P_{\text{all}} SC_0)$ asymmetric for non-canonical $C_0$; forcing $\frac{1}{2}(O+O^T)$ breaks accuracy (`7.29e-2`). | Retain upper-triangle `dpotrf('U')` paired with `kk_potrs`. | [ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md) |
| **Replacing weighted Pulay DIIS with unweighted QR-DIIS unconditionally** | Shifts minimization from $P$-weighted energy norm to $P^2$-weighted orbital norm, degrading well-conditioned SCF steps. | Hybrid equilibrated nullspace Pulay with QR-DIIS fallback only near FP64 conditioning breakdown. | [ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md) |

---

## 4. Reference Benchmarks & Reproducibility

Measured on AMD Ryzen 9 9950X (16c/32t, Zen 5 AVX-512, pinned cores `0–15`), GCC 14.2.0 / GFortran 13.3.0, OpenMPI 4.1.6, OpenBLAS 0.3.26, FFTW 3.3.10, LibXC 7.0.0, MLIR/LLVM 20.1.7. Full per-timer breakdown and raw data: [baseline-benchmarks.md](../../mlir/reports/baseline-benchmarks.md) · [baseline_prodscale_results.json](../../mlir/benchmarks/baseline_prodscale_results.json).

| Workload | `16×1T` (`OFF` $\to$ `ON`) | `16×1T` Speedup | `8×2T` (`OFF` $\to$ `ON`) | `8×2T` Speedup | Peak RSS (`16×1T` / `8×2T`, MiB) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`h2o64_pbe_md5`** (5 MD steps, PBE+OT) | `23.82s → 15.13s` | **`1.574×`** | `23.94s → 14.41s` | **`1.662×`** | `304 → 344` / `419 → 496` |
| **`h2o64_molopt_pbe`** (MOLOPT Core PP + XC) | `34.18s → 26.72s` | **`1.279×`** | `34.62s → 27.28s` | **`1.269×`** | `398 → 414` / `580 → 649` |
| **`vdw_prod`** (DRSLL nonlocal vdW + PW + XC) | `5.33s → 3.72s` | **`1.435×`** | `5.26s → 3.64s` | **`1.447×`** | `337 → 356` / `479 → 517` |
| **`h2o128_qzv3p`** (`CUTOFF 280`, `AO=7296, MO=512`) | `13.40s → 10.62s` | **`1.262×`** | `14.15s → 10.88s` | **`1.301×`** | `605 → 830` / `1015 → 1329`\* |

\* Predates `src/ot/` caller-scoped `ImportScratch` and the Phase 3 retirement of the custom distributed inversion (preconditioner inverses are now built by ScaLAPACK/DBCSR).

### Reproducibility Protocol

Record and match across A/B comparisons:
1. **Build provenance**: `git rev-parse HEAD`, compiler/MPI/FFTW/LibXC versions, build profile (`release` / `profile`), `CP2K_MLIR_TARGET` / `CP2K_MLIR_MCPU`, and pinned `mlir/toolchain/pixi.{toml,lock}`.
2. **Execution topology**: explicit `CP2K_MLIR_*` toggles, exact MPI$\times$OpenMP layout (`16×1T`, `8×2T`), physical core pinning (`taskset -c 0-15`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `OPENBLAS_NUM_THREADS=1`), and warmed FFTW wisdom for steady-state PW/vdW runs.
3. **Observables**: versioned inputs ([tools/benchmarks/](../../tools/benchmarks/README.md)), converged total/dispersion energies, max force difference, CP2K internal timer breakdown, interleaved median wall time, and `/usr/bin/time -v` Max RSS.

---

## 5. Open Engineering & Research Problems

### 5.1 Actionable Engineering Priorities

1. **PW per-FFT metadata & adapter overhead** (`src/pw/pw_methods.F`, `src/pw/pw_{fft_plan,c_api}.*`): Cache opaque `plan_h` and persistent count/displacement `C_PTR`s on `pw_grid_type` (eliminating 11 heap allocations, 8 `memcpy`s, re-hashing, and identity `rank_compare` per FFT); replace magic span integers (`211`/`212`) with enums; optionally move `MPI_Alltoallv` into `pw_fft_exec.cpp` via `cp2k::hpc::MpiComm`.
2. **Grid collocate Z-slab thread partitioning & `lp=6` kernel** (`src/grid/cpu/grid_cpu_task_list.c`, `mlir/schedule-library/generators/gen_grid_payloads.py`): Grid collocate/integrate accounts for $33\%$–$71\%$ of remaining wall time. Disjoint Z-slab ownership eliminates 2T full-grid replication and reduction traffic; adding `lp=6` fused collocate removes the $(f, f)$ scalar fallback (`kColFusedMaxLp: 5 → 6`).
3. **Preconditioner construction cost** (`src/preconditioner_makes.F`, `src/qs_ot_scf.F`): Keep inverses in ScaLAPACK/DBCSR (ELPA where enabled) per the Library-First Charter, and remove the duplicate `dbcsr_multiply(S, C0)` before `ot_mlir_session_init` ($10\%$–$18\%$ of wall time).
4. **3-center $Q$-centered Core PPL integrals** (`src/aobasis/core_ppl_integrals.cpp`): Replace Coulomb-style Obara–Saika VRR with direct 3-center Gaussian product moments around $Q = (\rho P + \zeta_c C)/q$, eliminating $\zeta_c/q \to 1$ cancellation (`2.40e-10 → 4.26e-16` at $m_{\max}=10$) and reducing high-$L$ complexity $O(L^4) \to O(L^2)$.
5. **Bridge migration & internal CMake library targets** (`mlir/csrc/`, `src/CMakeLists.txt`): Move `cp2k_mlir_{grid,vdw}_bridge.cpp` out of `mlir/` into `src/grid/cpu/` and `src/qs_dispersion/` (leaving `mlir/` as pure build-time compiler + generated kernel library, with channel-inner AoSoA vdW ray buffers) and formalize zero-Fortran internal CMake targets (`cp2k_hpc_core`, `cp2k_pw_core`, `cp2k_dist_la`, `cp2k_gth_pp`, `cp2k_xc_core`).
6. **Tooling maintainability & unified verification** (`tools/cp2k-dev`, `tools/cp2k-dev.toml`): Split the 7.2k-line single-file `tools/cp2k-dev` into stdlib-only submodules (`tools/cp2k_dev/{cli,workspace,config,build,testing,cache,benchmark,profiling}.py`) preserving the `tools/cp2k-dev` entry point; route MLIR standalone checks (`verify_schedule_library.sh`, `run_legality_tests.sh`, `test_math_accuracy`) selectively by touched paths inside `cp2k-dev`; optionally add a lightweight CI workflow for Markdown link checks, `tools/test_cp2k_dev.py`, and TOML config parsing.

### 5.2 Open Research Questions

- **Non-canonical `FULL_ALL` overlap projection (`st.OS`)**: Upstream CP2K applies `dpotrf('U')` to the upper triangle of an asymmetric $O = SC_0^T (P_{\text{all}} SC_0)$ when $C_0$ is non-canonical. Whether exact LU (`dgetrf`/`dgetrs`) or canonicalized symmetric projection improves SCF robustness on metallic/near-degenerate systems without regressing insulators remains open.
- **End-to-end GPU residency & stream interop**: All 11 production MLIR payloads compile and verify for `nvidia_gpu` (`sm_80` PTX) and `amd_gpu` (`gfx90a`), but device residency, stream overlap with vendor FFT/BLAS, and host-device transfer amortization are deliberately deferred (see the deferred list in [DEVELOP.md](../../DEVELOP.md#library-first-charter--gpu-ready-separations); reuse `src/offload/`).
- **Upstream MLIR lowering gaps**: Re-evaluating the 3 retained native microkernels is warranted only when LLVM/MLIR adds reliable x86 `vmovntpd` (`nontemporal`) lowering, 3-register table-lookup intrinsics, and split-complex gather/scatter scheduling.

---

## 6. Technical Reports & Raw Evidence

| Topic | Report / Data |
| --- | --- |
| **MLIR Entry Points & Feature Coverage** | [mlir/README.md](../../mlir/README.md) · [feature-coverage.md](feature-coverage.md) |
| **Diagnostic Models & Quality / Install Checks** | [diagnostic-models.md](../../tools/benchmarks/diagnostic-models.md) · [tools/check_install_smoke.sh](../../tools/check_install_smoke.sh) · [tools/check_quality.py](../../tools/check_quality.py) |
| **Production-Scale Benchmarks & Profiling** | [baseline-benchmarks.md](../../mlir/reports/baseline-benchmarks.md) · [baseline_prodscale_results.json](../../mlir/benchmarks/baseline_prodscale_results.json) |
| **113-Bit FP64 Math & Regularization Proofs** | [numerical-math-accuracy.md](../../mlir/reports/numerical-math-accuracy.md) |
| **MLIR Python Compiler & Schedule Library** | [mlir-python-compiler.md](../../mlir/reports/mlir-python-compiler.md) · [schedule-library-study.md](../../mlir/reports/schedule-library-study.md) |
| **OT Numerical Stability & Architecture Analysis** | [architecture-and-roadmap.md](../../mlir/reports/architecture-and-roadmap.md) · [ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md) |
| **SCF/OT, PBE/Ray-XC, & Core PP Study** | [scf-xc-core-optimization.md](../../mlir/reports/scf-xc-core-optimization.md) · [scf_xc_core_prodscale_results.json](../../mlir/benchmarks/scf_xc_core_prodscale_results.json) |
| **Archived Subsystem Studies** | [simd-modernization.md](../../mlir/reports/archive/simd-modernization.md) · [vdw-consolidation.md](../../mlir/reports/archive/vdw-consolidation.md) · [hotspot-analysis.md](../../mlir/reports/archive/hotspot-analysis.md) · [vdw-initial-benchmarks.md](../../mlir/reports/archive/vdw-initial-benchmarks.md) · [vdw-ray-pipeline.md](../../mlir/reports/archive/vdw-ray-pipeline.md) · [xc-gga-pipeline.md](../../mlir/reports/archive/xc-gga-pipeline.md) · [grid-collocate-integrate.md](../../mlir/reports/archive/grid-collocate-integrate.md) · [pw-distributed-fft.md](../../mlir/reports/archive/pw-distributed-fft.md) · [vdw-lifecycle-analysis.md](../../mlir/reports/archive/vdw-lifecycle-analysis.md) |
