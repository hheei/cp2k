# CP2K Technical Architecture & Numerical Methods Reference

Architectural overview, numerical stability contracts, empirical hardware trade-offs, historical baseline benchmarks, and open engineering problems for CP2K's modern Fortran / C / C++20 subsystems.

For build instructions and daily workflows, see [DEVELOP.md](../../DEVELOP.md), [docs/development/cp2k-dev.md](cp2k-dev.md), and [docs/development/developer-build-guide.md](developer-build-guide.md).

---

## 1. Subsystem Architecture & Layering

CP2K builds natively as pure modern Fortran, C, and C++20 with zero MLIR, Python build bindings, or LLVM-20 build dependencies (`mlir/` removed in Phase 4). Implementation tiers follow the [Library-First Charter](../../DEVELOP.md#library-first-charter--gpu-ready-separations): mature libraries → portable strict-FP C++20/Fortran (`-fno-math-errno`, zero `-ffast-math`) → minimal intrinsics only where compiler codegen provably trails hardware.

### 1.1 Production Subsystems

| Subsystem | Source | Responsibility | External Dependencies |
| --- | --- | --- | --- |
| **HPC Runtime & SIMD Math** | `src/common/{cp2k_hpc_runtime.hpp,cp2k_simd_math.hpp,cp2k_hpc_diag.cpp}` | `CachedEnvFlag`, `parallel_range`, `AlignedBuf<T>`, weak `OpenBlasSingleThreadGuard`; 8 verified <= 1–2 ULP FP64 ops (`cbrt_pos`, `log_pos`, `log1p_f64`, `exp_expm1_f64`, `exp_f64`, `expm1_f64`, `pow_m08_ge1`, `sinc`/`cos`) + branchless `select_bits` / `zero_if_nonfinite`. | Header-only C++20; zero `<fftw3.h>`, zero `<mpi.h>`, zero `libm`. |
| **MPI Wrapper** | `src/common/cp2k_hpc_mpi.hpp` | Opt-in `MpiComm` value wrapper with serial fallback when `!__parallel`. | `<mpi.h>` (used by `src/ot/` only). |
| **SCF / OT Linear Algebra** | `src/ot/{cp2k_ot_c_api.h,ot_c_api.cpp,ot_distributed_ops.{hpp,cpp},ot_minimizer.{hpp,cpp},ot_preconditioner.{hpp,cpp},ot_linalg_kernels.hpp}` | Persistent 1D row-slab multi-spin OT sessions with init-time preallocated scratch, BSR/dense operator caches, read-only import of ScaLAPACK/DBCSR preconditioner inverses, DIIS/CG/Taylor minimizer, C++20 `ot_p2m_b_row` & `scale_dot`. | `cp2k_hpc_mpi.hpp`, BLAS/LAPACK, `cp2k_simd_math.hpp`. |
| **Distributed PW, Z-DCT & Surface Dipole** | `src/pw/{cp2k_pw_c_api.h,pw_c_api.cpp,pw_fft_plan.{hpp,cpp},pw_fft_exec.{hpp,cpp},pw_dct_z.{hpp,cpp},pw_ops.{hpp,cpp},pw_transpose.hpp,pw_ray_strips.hpp,pw_copy_kernels.c}`, `src/pw/pw_plane_modes.F`, `src/surface_dipole.F` | Half-Z Hermitian R2C/C2R FFTW3 RAII plans, concurrent pin-safe `DctZRegistry` ([cell-centred DCT-II/III](neumann-z.md) + 2D XY FFT), C++20 ray strips & dense ops, portable C11 `memcpy` gather/scatter, AVX-512/AVX2 register transposes, OpenMP surface dipole potential. | `fftw3`, `cp2k_hpc_runtime.hpp` (zero `<mpi.h>` in C++ TUs). |
| **XC & PBE Functionals** | `src/xc/{cp2k_xc_c_api.h,cp2k_xc_pw_c_api.h,xc_pbe_kernels.hpp,xc_libxc_fast.hpp,xc_gga_ops.cpp,xc_pbe_driver.cpp,xc_libxc_kernels.c}` | Pure C++20 RKS/UKS PBE (`d0`/`d1`), LibXC PW92/optB86b fast paths & fused `optB86b+pw92`, GGA norm/pack/iG kernels, one-way `XC -> PW` fused ray-space C ABI (`cp2k_xc_pw_c_api.h`), chunked LibXC fallback repair. | `cp2k_simd_math.hpp`, `cp2k_hpc_runtime.hpp`, `src/pw/` (`XC -> PW` one-way), optional LibXC fallback. |
| **Core Pseudopotentials** | `src/aobasis/{cp2k_core_pp_c_api.h,core_os_tables.hpp,core_ppl_integrals.cpp,core_ppnl_contraction.cpp}` | Zero-intrinsic C++20 `Vec8` Obara–Saika VRR/HRR + inline `core_ppl_aux_tile8` (`cp2k_simd_math.hpp`) and factorized PPNL contraction. | `cp2k_hpc_runtime.hpp`, `cp2k_simd_math.hpp`. |
| **Realspace Grid, vdW & CDFT** | `src/grid/cpu/grid_cpu_factorized.{h,cpp}`, `src/qs_dispersion_nonloc_{ops.h,ops.cpp,kernels.hpp}`, `src/qs_cdft_becke.F`, `src/qs_cdft_becke_{kernels.cpp,internal.hpp,cache.hpp}`, `src/qs_cdft_methods.F` | Factorized $O(l^7)$ orthorhombic Grid collocate/integrate; unified C++20 Half-Z ray nonlocal vdW (`q0`, `bin`, `spline`, `accum_pot`) + isolated AVX-512 `VdwTab24` LUT; [shared QS and Mixed Becke kernels](cdft-neumann-plan.md), bounded sparse charge cache, streaming Hirshfeld populations and forces. | `cp2k_simd_math.hpp`, `cp2k_hpc_runtime.hpp`, `fftw3`. |

### 1.2 Implementation Layer Boundaries

- **Portable Strict-FP C++20 (`-O3 -fno-math-errno`, no `-ffast-math`)**: Fused elementwise/XC/PBE chains, `cp2k_simd_math.hpp` vector transcendentals (preventing scalar `libm` `@plt` calls where GCC emits no `libmvec` under strict FP), small dense contractions (vdW $q_1 \times q_2$, OT vectors), factorized Grid collocate/integrate (`grid_cpu_factorized`), `core_ppl` `Vec8` VRR/HRR, PW ray strips (`pw_ray_strips.hpp`), native Z-DCT (`pw_dct_z.cpp`), and streaming Becke CDFT (`qs_cdft_becke_kernels.cpp`). Compiles directly with host sanitizers (`--build-profile sanitize`) with zero external AOT object blobs.
- **Minimal Native Microkernels**: Empirical hardware survivors where compiler codegen provably trails hardware: (1) isolated AVX-512 `VdwTab24` 3-ZMM LUT (`src/qs_dispersion_nonloc_kernels.hpp`), and (2) AVX-512/AVX2 $8\times 8$ FP64 and $4\times 4$ `c128` register transposes (`src/pw/pw_transpose.hpp`). Indirect complex gather/scatter in `src/pw/pw_copy_kernels.c` uses portable C11 16-byte `memcpy` + prefetch.
- **Library Isolation Tiers**: `cp2k_hpc_{runtime,mpi,simd_math}.hpp`, `src/aobasis/core_*`, `src/xc/`, `src/qs_cdft_becke_kernels`, and `src/ot/ot_{distributed_ops,minimizer,preconditioner}` stay free of CP2K Fortran types (adapter logic stays in `*_c_api.cpp`). `XC -> PW` ray-space fusion uses a one-way C ABI (`src/xc/cp2k_xc_pw_c_api.h`). `src/pw/pw_{fft_plan,fft_exec,dct_z}` and `src/qs_dispersion_nonloc_ops` expose stateless/handle-based C ABI boundaries.
- **Runtime Controls**: Active controls comprise Diagnostics (`CP2K_HPC_DIAG`, `CP2K_HPC_MEM_STATS`), Memory/Algorithm (`CP2K_VDW_PERSIST_WS` — auto-`2ch` capable vs `0` = `1ch` fallback, `CP2K_VDW_PERSIST_THETAS`, `CP2K_HPC_OT_DM`), and Stage/Fallback Debug Controls (`CP2K_HPC_GRID` bitmask `0..7`); legacy subsystem binary A/B and manual batch toggles were retired cleanly.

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

### 2.2 FP64 Transcendentals & Cancellation-Free Kernels (`src/common/cp2k_simd_math.hpp`)

Verified against 113-bit `__float128` references and central finite differences (`tools/hpc_tests/`):

- **Core primitives (observed max rel error vs `__float128`)**: `sinc_taylor_u2 <= 6.18e-17`, `cos_taylor_u2 <= 7.61e-17`, `cbrt_pos <= 1.12e-16`, `log_pos <= 2.47e-16`, `log1p_f64 <= 4.33e-16`, `exp_f64 <= 1.38e-16`, `expm1_f64 <= 2.16e-16`, `pow_m08_ge1 <= 1.40e-16`; zero `libm` calls, zero `-ffast-math`, zero `SIGFPE` under `FE_INVALID | FE_DIVBYZERO`.
- **Accuracy impact across kernels**:
  - PBE UKS large-gradient `d1`: worst-case relative error reduced from `7.55e-2` to `2.64e-15`; low-density PBE from `3.77e-12` to `1.96e-16` (`<= 6.58e-16` C++20 vs reference across all PBE/XC kernels).
  - Nonlocal vdW `q0` (branchless `expm1`/`log1p`): `8.69e-12` $\to$ `5.43e-16`.
  - LibXC PW92 polarized (`(1-\chi)(1+\chi)(1+\chi^2)` + `log1p`, matching LibXC 7.0.0 `fz20 = 1.709921`): `5.32e-12` $\to$ `6.96e-16` (also $-3$ divisions, $-5.2\%$ latency).
  - Core PPL `core_ppl_aux`: $\le 2.46\times 10^{-16}$ across $[0, 707.5]$ with clean underflow.

### 2.3 Physical Regularizations & Stopping-Tolerance Sensitivity

- **PBE UKS `kEpsClamp = 2.220446e-12`**: Intentional regularization of the integrable $O(\rho_\beta^{-1/3})$ minority-spin correlation derivative singularity (matching CP2K and LibXC `1e-12`), not an FP64 arithmetic defect. Preserved in lockstep with CP2K/LibXC.
- **vdW `q_min = 1e-5` floor**: Unreachable for standard DRSLL/LMKLL kernels ($q_0(10^{-12}, 0) = 5.90\times 10^{-4} \approx 59\,q_{\min}$); preserved in lockstep with `src/qs_dispersion_nonloc.F` for custom kernel tables.
- **`INVERSE_UPDATE` sensitivity at loose `EPS_SCF`**: Under `EPS_SCF = 1e-4` (`QS/regtest-ot-1/H2O-inverse_up.inp`), SCF terminates $\sim 2.9\times 10^{-7}\text{ Ha}$ above the ground state, so differing approximate inverses satisfying $\|I - XA\|_2 < 0.4$ shift the stopped energy by $O(10^{-11}\text{–}10^{-10}\text{ Ha})$. At converged `EPS_SCF = 1e-9`, upstream `INVERSE_UPDATE` and `INVERSE_CHOLESKY` converge in identical iterations to the same energy within $1.0\times 10^{-14}\text{ Ha}$ ($5.8\times 10^{-16}$ relative). The resident OT path imports whichever inverse CP2K builds; it no longer carries its own iterative inversion.

---

## 3. Empirical Hardware & Algorithmic Trade-Offs

Observed on Zen 5 (AVX-512, 16 physical cores, DDR5) under MPI-dominant `16×1T` and `8×2T` concurrency:

### 3.1 Effective Strategies

- **Register-tiled contractions & Half-Z Hermitian transforms**: Explicit `q2=4` register tiling eliminates `u[4][20]` stack spills in vdW ($2.06\times$ fewer instructions, $23.7\times$ fewer LL misses); exact Half-Z R2C/C2R FFTs cut real-field PW traffic and `MPI_Alltoallv` time ($1.51\times$–$2.11\times$) while preserving bit-exact energies (`0.00e+00 Ha`) at `16×1T`.
- **Algebraic complexity reduction before vectorization**: Ruffini–Horner $O(l^9) \to O(l^7)$ factorization in Grid collocate/integrate and exact Gaussian factorization + flattened `OsTables` in Core PPL/PPNL deliver larger and more portable gains than micro-optimizing unfactorized nests.
- **Ray-space fusion**: Evaluating RKS XC gradients and divergence directly in Half-Z ray space eliminates 3D real-space intermediate grids (`xc_vxc_pw_create` $2.4\times$–$3.5\times$ faster).
- **1D row-slab residency with strict lifetime scoping**: Retaining `AO × MO` slabs in `src/ot/` cuts `dbcsr_multiply_generic` calls by $93\%$–$95\%$ (`ot_scf_mini` $2.3\times$–$3.1\times$ faster), with MPI redistribution scratch in caller-scoped `ImportScratch` and all session scratch preallocated once at session creation (zero steady-state SCF allocations).

### 3.2 Library-First Evidence (Phase 3–4)

| Question | Measurement | Decision |
| --- | --- | --- |
| **Pure C++20 `cp2k_simd_math.hpp` vs. MLIR AOT** | GCC 14.2 ZMM auto-vectorization with branchless `select_bits` + `-fno-math-errno`: `optb86b` `3.98` vs. MLIR `4.49 ns/pt`; XC/PBE `0.94×`–`2.51×` parity with `<= 6.58e-16` err and `0` `@plt` calls. | Phase 4 retired MLIR/LLVM-20 build stack entirely into pure C++20 + GCC/Clang vectorization. |
| **Strict-FP `libmvec` vs. `cp2k_simd_math.hpp`** (`-O3 -march=znver5 -fno-math-errno`, no `-ffast-math`) | GCC 14 emits no `libmvec` calls: `libm` scalar calls cost `31.27` vs. `3.98 ns/pt` (`optB86b+pw92`) and `8× exp@PLT` (`core_ppl_aux`). | Use `cp2k_simd_math.hpp` for vectorized fused FP64 loops; general non-fused code uses `libm`. |
| **LIBXSMM `libxsmm_meqn` vs. fused `vdw_energy_packed`** (`1T`, `NQS=20`) | Direct vector kernel `96.08 ns/mode`; C++ + `libxsmm_dispatch_gemm` `109.65` (`1.14×` slower); `libxsmm_meqn` + GEMM `117.98` (`1.23×` slower, cannot fuse). | Keep direct fused C++20 kernel; LIBXSMM stays at DBCSR/DBM/Grid GEMM boundaries. |
| **`src/ot/` custom distributed $N\times N$ inversion vs. ScaLAPACK/DBCSR** | `h2o64` `-0.14 s`, `h2o128` `0.001 s`, Struct A `0.609 s` (`0.18%`) gain, and loses to 2D block-cyclic ScaLAPACK at $P \ge 64$. | Retired custom inversion; keep read-only import + 1D slab residency. |

### 3.3 Anti-Patterns & Measured Pitfalls

| Anti-Pattern | Root Cause & Measured Cost | Adopted Alternative |
| --- | --- | --- |
| **Chained `?:` or `int8_t*` stores inside heavy FP64 vector loops** | GCC turns chained `?:` into branches / Clang emits `switch` (`0 zmm`, `28–37 ns/pt`), while direct `int8_t*` stores force `VF=64` (8× ZMM register spills). | Use branchless `select_bits` and stage edge masks through `alignas(64) uint64_t[64]` (`VF=8`, `3.98–13.19 ns/pt`). |
| **Scalar `asm volatile("+x")` barriers inside C++ loops** | Pins scalar `%xmm` and blocks GCC/Clang ZMM loop vectorization (`zmm=0`). | Zero non-finite inputs via pure integer `zero_if_nonfinite` bitmask before arithmetic (`zero SIGFPE`, full ZMM). |
| **Separate external calls for short irregular recurrences** (Core PPL VRR/HRR) | Call fragmentation ($55$–$1000+$ calls/batch, mean span $2.18$), `+2×` bufferization copies. | Inline portable zero-intrinsic C++20 `Vec8` (`core_ppl_integrals.cpp`). |
| **Hand-written AVX-512 intrinsics for Core PPL VRR/HRR** | Rigid intrinsic scheduling trailed compiler register allocation by **$8\%$–$16\%$** on Zen 5. | By-value C++20 `Vec8` (both faster and target-portable). |
| **Strided split-complex FFTW3 (`plan_guru_split_dft`) on CPU** | Poor DRAM bandwidth utilization under multi-rank concurrency vs. unit-stride C2C. | Ray-tiled unit-stride C2C FFTW3 (`LAYOUT=0`); reserve split-complex for GPU HBM. |
| **Over-slicing ray chunks (`256 B` bursts) tuned on 1T** | Regressed 8-thread bandwidth (`24.62 ms`) by thrashing DDR5 row buffers. | Auto `2ch` batching (`2ch` + `1ch` fallback, saving `410 MiB/rank` vs wider batches at `8×2T`) tuned under full-node concurrency. |
| **In-place overwrite across coupled $q_2$ tiles** | Write-after-read hazard corrupts $T_{c,q_2}$ read by later tiles. | Separate output buffer or disjoint ping-pong buffers. |
| **Vectorizing directly on interleaved stride-2/3 complex arrays** | Lowers to gather/scatter (`vgatherqpd`), running **$3.56\times$ slower**. | Deinterleave to unit-stride tiles or use dedicated transpose/pack microkernels. |
| **Replacing AVX-512 `VdwTab24` LUT or register transposes with naive generic code** | Naive LUT is **$2.1\times$–$2.5\times$ slower**; scalar transpose is **$6.1\times$ slower**. | Keep compact native microkernels in `VdwTab24` (`qs_dispersion_nonloc_kernels.hpp`) and `pw_transpose.hpp`. |
| **Per-thread full-grid replication under OpenMP** (`grid_cpu_task_list.c`) | Caused **$+21.4\%$ collocate regression** at `8×2T` vs. `16×1T` on `h2o128_qzv3p`. | Thread zero writes the shared grid; workers zero touched planes and merge by Z range. Profile the block loop and reduction separately before repartitioning. |
| **Symmetrizing `st.OS` prior to `dpotrf` in `FULL_ALL`** | Asymmetric $O = SC_0^T (P_{\text{all}} SC_0)$ breaks accuracy (`7.29e-2`) when $\frac{1}{2}(O+O^T)$ is forced. | Retain upper-triangle `dpotrf('U')` paired with `kk_potrs`. |
| **Replacing weighted Pulay DIIS with unweighted QR-DIIS unconditionally** | Degrades well-conditioned SCF steps. | Equilibrated nullspace Pulay with QR-DIIS fallback only near FP64 conditioning breakdown. |

---

## 4. Historical Reference Benchmarks (Phase 1–3 Baseline) & Reproducibility

Historical end-to-end Phase 1–3 baselines below were measured on AMD Ryzen 9 9950X (16c/32t, Zen 5 AVX-512, pinned cores `0–15`), GCC 14.2.0 / GFortran 13.3.0, OpenMPI 4.1.6, OpenBLAS 0.3.26, FFTW 3.3.10, LibXC 7.0.0 prior to Phase 4 pure-C++20 consolidation (retained here as historical magnitude reference):

| Workload (Historical Phase 1–3) | `16×1T` (`OFF` $\to$ `ON`) | `16×1T` Speedup | `8×2T` (`OFF` $\to$ `ON`) | `8×2T` Speedup | Peak RSS (`16×1T` / `8×2T`, MiB) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`h2o64_pbe_md5`** (5 MD steps, PBE+OT) | `23.82s → 15.13s` | **`1.574×`** | `23.94s → 14.41s` | **`1.662×`** | `304 → 344` / `419 → 496` |
| **`h2o64_molopt_pbe`** (MOLOPT Core PP + XC) | `34.18s → 26.72s` | **`1.279×`** | `34.62s → 27.28s` | **`1.269×`** | `398 → 414` / `580 → 649` |
| **`vdw_prod`** (DRSLL nonlocal vdW + PW + XC) | `5.33s → 3.72s` | **`1.435×`** | `5.26s → 3.64s` | **`1.447×`** | `337 → 356` / `479 → 517` |
| **`h2o128_qzv3p`** (`CUTOFF 280`, `AO=7296, MO=512`) | `13.40s → 10.62s` | **`1.262×`** | `14.15s → 10.88s` | **`1.301×`** | `605 → 830` / `1015 → 1329`\* |

\* Predates `src/ot/` caller-scoped `ImportScratch` and retirement of the custom distributed inversion.

### Reproducibility Protocol

Record and match across A/B comparisons:
1. **Build provenance**: `git rev-parse HEAD`, compiler/MPI/FFTW/LibXC versions, build profile (`release` / `profile`), and `tools/cp2k-dev` `provenance.json`.
2. **Execution topology**: exact MPI$\times$OpenMP layout (`16×1T`, `8×2T`), physical core pinning (`taskset -c 0-15`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `OPENBLAS_NUM_THREADS=1`), and warmed FFTW wisdom for steady-state PW/vdW runs.
3. **Observables**: versioned inputs ([tools/benchmarks/](../../tools/benchmarks/README.md)), converged total/dispersion energies, max force difference, CP2K internal timer breakdown, interleaved median wall time, and `/usr/bin/time -v` Max RSS.

---

## 5. Open Engineering & Research Problems

### 5.1 Actionable Engineering Priorities

1. **PW exchange and Fortran buffer contracts** (`src/pw/pw_methods.F`, `src/pw/pw_fft_plan.cpp`, `src/pw/ps_implicit_methods.F`): The [CuPc+ice FFT study](cupc-fft-ownership.md) found that PW already borrows persistent count/displacement tables. Prioritize removing DCT-Z array temporaries and testing shared ray-owner blocks for fine PW and XC gradients. Keep collective window lifetime separate from process-local plan eviction.
2. **Grid placement and data movement** (`src/task_list_methods.F`, `src/qs_cdft_methods.F`, `src/qs_dispersion_nonloc.F`) — [Integrate Hirshfeld populations on local PW points](cupc-grid-vdw-profile.md#hirshfeld-populations) and evaluate [shared vdW planes](cupc-grid-vdw-profile.md#single-node-shared-planes-for-nonlocal-vdw) for single-node plans. [Weighting the finest grid](cupc-grid-vdw-profile.md#why-the-grid-model-misses-the-slowest-rank) reduced rank imbalance but gave mixed pipeline timings. Include transfers and matrix gathers when evaluating placement or disjoint Z-slab ownership. An `lp=6` collocation kernel remains an option for high-angular-momentum workloads.
3. **Preconditioner construction cost** (`src/preconditioner_makes.F`, `src/qs_ot_scf.F`): Keep inverses in ScaLAPACK/DBCSR (ELPA where enabled) per the Library-First Charter, and remove the duplicate `dbcsr_multiply(S, C0)` before `ot_session_init` ($10\%$–$18\%$ of wall time).
4. **3-center $Q$-centered Core PPL integrals** (`src/aobasis/core_ppl_integrals.cpp`): Replace Coulomb-style Obara–Saika VRR with direct 3-center Gaussian product moments around $Q = (\rho P + \zeta_c C)/q$, eliminating $\zeta_c/q \to 1$ cancellation (`2.40e-10 → 4.26e-16` at $m_{\max}=10$) and reducing high-$L$ complexity $O(L^4) \to O(L^2)$.
5. **Tooling maintainability** (`tools/cp2k-dev`): Split `tools/cp2k-dev` into stdlib-only submodules cleanly alongside `tools/cp2k_dev_lib/`.

### 5.2 Open Research Questions

- **Non-canonical `FULL_ALL` overlap projection (`st.OS`)**: Upstream CP2K applies `dpotrf('U')` to the upper triangle of an asymmetric $O = SC_0^T (P_{\text{all}} SC_0)$ when $C_0$ is non-canonical. Whether exact LU (`dgetrf`/`dgetrs`) or canonicalized symmetric projection improves SCF robustness on metallic/near-degenerate systems without regressing insulators remains open.
- **End-to-end GPU residency & stream interop**: Device residency, stream overlap with vendor FFT/BLAS, and host-device transfer amortization via [src/offload/](../../src/offload/) remain deliberately deferred until targeted.

---

## 6. Related References

- [DEVELOP.md](../../DEVELOP.md) — Architecture, Library-First Charter, FP/accuracy policy, validation workflow.
- [docs/development/feature-coverage.md](feature-coverage.md) — Feature and backend coverage matrix.
- [tools/benchmarks/README.md](../../tools/benchmarks/README.md) & [diagnostic-models.md](../../tools/benchmarks/diagnostic-models.md) — Benchmark profiles & diagnostic models.
- [tools/hpc_tests/run_legality_tests.sh](../../tools/hpc_tests/run_legality_tests.sh) — Standalone C++20 ASan+UBSan+MPI legality suite.
