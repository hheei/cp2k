# CP2K Modernization & Optimization Knowledge Handbook

Durable synthesis of engineering and scientific knowledge accumulated across the **nonlocal vdW**, **XC/PBE**, **realspace Grid**, **distributed PW/FFT**, **SCF/OT**, **Core PP**, **MLIR Python AOT compiler**, **FP64 mathematical accuracy**, and **OT memory/numerical stability** efforts on the unified `dev` branch.

> **Epistemic Status & Non-Duplication Rule**
> - **Established knowledge** (Sections 1–4): verified in code, tests, and measurements on `dev`.
> - **Historical experiments & raw evidence** (Section 6): preserved in original technical reports and raw benchmark logs under `mlir/reports/` and `mlir/benchmarks/`; referenced here rather than duplicated.
> - **Verified engineering debt vs. open research questions** (Section 5): explicitly separated so actionable optimization priorities are never confused with unvalidated hypotheses.

## Documentation Ownership Map

| Document / Location | Scope |
| --- | --- |
| [AGENTS.md](../../AGENTS.md) | Durable principles and workspace guardrails (keep minimal). |
| [DEVELOP.md](../../DEVELOP.md) | Actionable architecture, numerical, compiler, performance, and validation practices. |
| [docs/development/engineering-knowledge-handbook.md](engineering-knowledge-handbook.md) *(this file)* | Subsystem map, mathematical contracts, empirical lessons, benchmarks, debt, and report index. |
| [docs/development/cp2k-dev.md](cp2k-dev.md) | Development CLI (`tools/cp2k-dev`), build profiles, declarative benchmarks (`tools/benchmarks/`), and caching. |
| [mlir/README.md](../../mlir/README.md) & `mlir/reports/*.md` | Active MLIR compiler/CLI entry points, benchmark audits, 113-bit math tables, OT stability studies, and archived subsystem reports. |

---

## 1. Established Subsystem Architecture & Reusable Library Boundaries

### 1.1 Production Subsystem Layout (`dev` Unified Baseline)

All production paths compile cleanly under `-DCP2K_USE_MLIR=OFF` (default, zero Python/MLIR dependency, zero warnings) and expose lock-free single-binary runtime attribution switches (`CP2K_MLIR_{CORE,OT,PW,GRID,XC,VDW}=0|1`).

| Subsystem | Production Source | Responsibility & Ownership | External Dependencies |
| --- | --- | --- | --- |
| **Shared HPC Runtime** | `src/common/cp2k_hpc_runtime.hpp` | `CachedEnvFlag`, `parse_env_int`, `parallel_range`, `parallel_tile`, `AlignedBuf<T>`, weak-symbol `OpenBlasSingleThreadGuard`. | **Header-only C++20; zero `<fftw3.h>`, zero `<mpi.h>`.** |
| **MPI Abstraction** | `src/common/cp2k_hpc_mpi.hpp` | Opt-in `MpiComm` wrapper with serial fallback when `!__parallel`. | `<mpi.h>` (opt-in; currently `src/ot/` only). |
| **OT / Distributed Linear Algebra** | `src/ot/{cp2k_ot_c_api.h,ot_c_api.cpp,ot_distributed_ops.{hpp,cpp},ot_minimizer.{hpp,cpp},ot_preconditioner.{hpp,cpp},ot_linalg_kernels.hpp}` | Persistent 1D row-slab multi-spin OT sessions, BSR/dense operator caches, distributed Hotelling/Cholesky inversion, DIIS/CG/Taylor, preconditioner application. | `cp2k_hpc_mpi.hpp`, BLAS/LAPACK, AOT `linalg_*` & `ot_*` ABI. |
| **PW / Distributed Half-Z FFT** | `src/pw/{cp2k_pw_c_api.h,pw_c_api.cpp,pw_fft_plan.{hpp,cpp},pw_fft_exec.{hpp,cpp},pw_simd_transpose.hpp,pw_copy_kernels.c}` | Half-Z Hermitian R2C/C2R FFTW3 RAII plans (`CP2K_PW_HAVE_FFTW_THREADS`), slab↔ray pack/unpack buffers (MPI `Alltoallv` currently invoked by Fortran caller via `get_mpi_bufs`), SSE2 gather/scatter, AVX-512/AVX2 register transposes. | `fftw3`, AOT `pw_*` & `linalg_*` ABI (zero `<mpi.h>` in C++ TUs). |
| **XC Functionals** | `src/xc/{cp2k_xc_c_api.h,xc_gga_ops.cpp,xc_pbe_driver.cpp,xc_libxc_kernels.c}` | RKS/UKS PBE, ray-space Half-Z RKS XC, LibXC PW92/optB86b/vW drivers. | `cp2k_hpc_runtime.hpp`, AOT `xc_*` & `linalg_*` ABI, optional LibXC fallback. |
| **Core Pseudopotentials** | `src/aobasis/{cp2k_core_pp_c_api.h,core_os_tables.hpp,core_ppl_integrals.cpp,core_ppnl_contraction.cpp}` | Portable zero-intrinsic C++20 `Vec8` Obara–Saika VRR/HRR (`core_ppl`), factorized PPNL contraction (`core_ppnl`). | `cp2k_hpc_runtime.hpp`, AOT `core_ppl_aux_tile8`. |
| **Active MLIR Bridges** | `mlir/csrc/{cp2k_mlir_vdw.{h,_bridge.cpp},cp2k_mlir_grid.{h,_bridge.cpp}}`, `src/qs_dispersion_nonloc_kernels.c` | Nonlocal vdW half-Z ray pipeline + AVX-512 `vpermi2pd` LUT; factorized `O(l⁷)` orthorhombic Grid collocate/integrate bridge. | `pw_simd_transpose.hpp`, `fftw3`, AOT `vdw_*` & `grid_*` ABI. |
| **MLIR Python AOT Stack** | `mlir/schedule-library/{registry,mlir_ir,mlir_math_ops,schedules,compile_mlir,abi,toolchain}.py` | Single `PayloadSpec` registry -> 12 AOT `.o` libraries + IR-derived `cp2k_mlir_kernels_abi.h` (89 canonical declarations); pinned build-time `mlir-20-python` (`20.1.7`) via `toolchain/pixi.{toml,lock}`; zero runtime Python dependency. | Build-time only (`dependencies/mlir-20-python`). |

### 1.2 Reusable Library-Readiness Matrix

Enforce boundaries via internal CMake object/static libraries and thin `*_c_api.cpp` Fortran adapters before considering external packaging (detailed assessment in [architecture-and-roadmap.md](../../mlir/reports/architecture-and-roadmap.md)):

| Tier | Candidates | Current Coupling / Prerequisites |
| --- | --- | --- |
| **Tier 1 — Ready for Internal Library Targets** | `src/common/cp2k_hpc_{runtime,mpi}.hpp`, `src/aobasis/core_{os_tables,ppl,ppnl}`, `src/xc/xc_{gga_ops,pbe_driver}`, `src/ot/ot_{distributed_ops,minimizer,preconditioner}` | Already free of CP2K Fortran types; cross-subsystem vector primitives cleanly separated into `linalg_kernels` (`linalg_*`). `ot_c_api.cpp` isolates `MPI_Comm_f2c`, 1-based DBCSR/Fortran enums, and global session registry. |
| **Tier 2 — Ready After Minor Decoupling** | `src/pw/pw_{fft_plan,fft_exec,simd_transpose}` | Replace magic grid-span integers (`211`/`212`) with enums, cache immutable plan handles and persistent count/displacement pointers on `pw_grid_type` instead of re-allocating/re-hashing per call, and optionally move `MPI_Alltoallv` into `pw_fft_exec.cpp` via `cp2k::hpc::MpiComm`. |
| **Tier 3 — Remain CP2K-Coupled** | `cp2k_mlir_vdw_bridge.cpp`, `cp2k_mlir_grid_bridge.cpp` | Tightly bound to CP2K nonlocal spline table / `pw_env` layouts and `grid_cpu_task_list` descriptors; keep behind C bridges until data layouts stabilize. |

### 1.3 Established Implementation Layer Boundary

- **MLIR AOT (`mlir/schedule-library/`)**: Fused elementwise chains, SIMD FP64 transcendentals (`mlir_math_ops.py`), dense contractions (`vdW` $q_1 \times q_2$, OT vectors), and masked dynamic-span loops (`grid` collocate/integrate) — targeting CPU (`x86_avx512`, `x86_avx2`, `arm_sve`) with verified PTX (`sm_80`) portability (`64/64` matrix, 0 heap allocs, 0 `libm` calls).
- **Portable Zero-Intrinsic C++20**: Short irregular recurrences and L1-resident factorized contractions (`core_ppl` `Vec8` VRR/HRR, `core_ppnl`, OT small-`k` BLAS3/LAPACK orchestration).
- **Minimal Native Microkernels (3 empirically justified survivors)**: (1) AVX-512 `vpermi2pd` 3-ZMM LUT (`src/qs_dispersion_nonloc_kernels.c`, `163` intrinsics), (2) AVX-512/AVX2 `8×8` FP64 & `4×4` c128 register transposes (`src/pw/pw_simd_transpose.hpp`), and (3) 4×-unrolled SSE2 indirect gather/scatter (`src/pw/pw_copy_kernels.c`, `164` intrinsics).

---

## 2. Established Numerical Algorithms, Contracts & Independent Validation

### 2.1 OT & Distributed Linear Algebra Contracts (`bf77b86`)

| Component | Mathematical Contract | Stability & Cost Guarantee |
| --- | --- | --- |
| **Hotelling / Schulz Inversion** (`ot_distributed_ops.cpp`) | Unconditional spectral residual bound $\|I - X A\|_2 \le \min(\|R\|_F, \sqrt{\|R\|_1 \|R\|_\infty})$ computed in one fused ring pass (replaces open-loop scalar recurrence and $\sqrt{N}$-underestimating RMS norm). | Eliminates silent false convergence; enforces monotonic non-divergence guard and symmetric SPD preservation. |
| **Spectral Bounds (Arnoldi)** (`ot_distributed_ops.cpp`) | Certified Ritz residuals $h_{k+1,k}|e_k^T y|$ + imaginary-part check + explicit $P$-norm safety floor. | Prevents invalid Schulz scaling factor $\alpha = 2 / (\lambda_{\min} + \lambda_{\max})$ when Krylov subspace has not converged. |
| **Direct vs. Iterative Selector** (`cholesky_invert_1d`) | 3-step 1D row-slab parallel Cholesky inversion ($L L^T = A$, distributed triangular inversion, $A^{-1} = L^{-T} L^{-1}$) chosen via calibrated Hockney FLOP/bandwidth/latency cost model + conditioning gate. | Replaces fixed iteration-count thresholds; beats iterative Schulz on wall time and achieves machine-precision inverse when $\kappa(A)$ is moderate/large. |
| **Matrix Functions (`sin`/`cos` Taylor)** (`ot_minimizer.cpp`) | Certified symmetric Lanczos with non-uniform seed + rigorous PSD bounds $\max(d_{\max}, \|P\|_F/\sqrt{k}) \le \lambda_{\max}(P) \le \min(\|P\|_1, \|P\|_F)$; joint value + gradient Taylor bound $\max(x^{N+1}, (N+1)x^{N+1/2})/(2N+2)!$ with monotonicity guard $x < (2N+3)(2N+4)$. | Eliminates antisymmetric-mode blind spots (`20,000×` underestimate under uniform `1/sqrt(k)` seed) and gradient truncation error on steep steps. |
| **Overlap Projection (`st.OS`)** (`ot_preconditioner.cpp`) | Stores Cholesky factor `dpotrf('U')` and applies triangular solve `kk_potrs` (replaces explicit `dpotri` inverse + multiply). | Preserves exact upper-triangle semantics required by asymmetric `FULL_ALL` preconditioners while removing `O(k³)` inverse formation error. |
| **DIIS Extrapolation** (`ot_minimizer.cpp`) | Preserves energy-weighted Pulay metric $B_{ij} = \Delta s^2 \langle g_i, P g_j \rangle$ via diagonal equilibration + Householder nullspace projection ($M = Z^T \tilde{B} Z$, rank-revealing eigensolve), with automatic fallback to zero-squaring distributed QR-DIIS on error differences when $\kappa(M)$ approaches the FP64 floor. | Retains energy-norm equivalence to CP2K Pulay while eliminating $\kappa(E)^2$ normal-equation breakdown. |

### 2.2 MLIR FP64 Transcendental & Cancellation-Free Contracts (`7fdca23`, `062be45`)

Shared target-agnostic primitives in `mlir/schedule-library/mlir_math_ops.py` verified against 113-bit `__float128` (`test_math_accuracy` in `run_legality_tests.sh`; full tables in [numerical-math-accuracy.md](../../mlir/reports/numerical-math-accuracy.md)):

- **Primitives**: `exp_f64 <= 0.96 ULP`, `expm1_f64 <= 1.39 ULP`, `log1p_f64 <= 2.67 ULP` (`<= 1.81 ULP` on $|u| \le 0.4$) with zero `libm` calls and zero stack spills.
- **Kernel accuracy improvements** (`10^4×`–`10^13×` worst-case relative error reductions):
  - PBE UKS large-gradient `d1`: `7.55e-2 -> 2.64e-15`; low-density PBE: `3.77e-12 -> 1.96e-16`.
  - vdW `q0` (`expm1`/`log1p` branchless form): `8.69e-12 -> 5.43e-16`.
  - LibXC PW92 polarized (`(1-\chi)(1+\chi)(1+\chi^2)` + `log1p`, preserving LibXC 7.0.0 `fz20 = 1.709921`): `5.32e-12 -> 6.96e-16` (also `-3` divisions, `-13` spills, `-5.2%` latency).
  - Core PPL `core_ppl_aux_tile8`: `<= 2.46e-16` across `[0, 707.5]` + clean underflow.

### 2.3 Physical Regularizations vs. Numerical Bugs (Settled Investigations)

1. **PBE UKS `EPS_CLAMP = 2.220446e-12`**: Intentional physical regularization of the integrable $O(\rho_\beta^{-1/3})$ spin-polarized correlation derivative singularity (matched by LibXC `1e-12`), **not** an FP64 cancellation bug. Preserved in lockstep with CP2K/LibXC.
2. **vdW `q_min = 1e-5` floor**: Mathematically unreachable for standard DRSLL/LMKLL kernels ($q_0(10^{-12}, 0) = 5.90\times 10^{-4} \approx 59\,q_{\min}$). Preserved in lockstep with `src/qs_dispersion_nonloc.F` to prevent silent divergence on custom tables.
3. **`H2O-inverse_up.inp` regtest discrepancy (`1.31e-12` at `EPS_SCF=1e-4`)**: Independent tight-SCF study ([ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md)) established that at `EPS_SCF=1e-9` all four inversion paths (upstream `INVERSE_CHOLESKY`, upstream `INVERSE_UPDATE`, modernized `INVERSE_CHOLESKY`, modernized `INVERSE_UPDATE`) converge to the same energy within `1.0e-14 Ha` (`5.8e-16` rel). At loose `EPS_SCF=1e-4`, the modernized solver's `1.31e-12` difference from upstream `INVERSE_UPDATE` is **`17×` smaller** than upstream `INVERSE_UPDATE`'s own error vs. exact upstream `INVERSE_CHOLESKY` (`2.20e-11`), because closed-loop Schulz/Cholesky tightens inversion accuracy rather than reproducing upstream's looser approximate inverse.

### 2.4 Independent Validation Hierarchy

1. **Multi-target IR & ABI Gate**: `mlir/schedule-library/verify_schedule_library.sh` (`64/64` across `x86_avx512`, `x86_avx2`, `arm_sve`, `sm_80`; `0` heap allocs, `0` `libm` calls, IR-derived `cp2k_mlir_kernels_abi.h` check).
2. **ASan + UBSan + MPI Legality & Extended-Precision Suite**: `mlir/scripts/run_legality_tests.sh` (`10/10` suites `-Werror`, including 113-bit `__float128` + finite-difference `test_math_accuracy`, Grid exact adjointness `<Ax, y> == <x, A^T y>` to `<= 1.8e-15`, and OT distributed conditioning/residual/DIIS stress suites).
3. **Physical Observables & CP2K Regtests**: `tools/cp2k-dev test <domain> --level check`, comparing converged total energy, dispersion energy, atomic forces, and preconditioner-independent SCF residuals (`EPS_SCF <= 1e-9` when diagnosing preconditioner/inversion differences).

---

## 3. Optimization Strategies: What Worked, What Failed & Trade-Offs

### 3.1 Proven High-Return Strategies

| Subsystem | Root Cause Identified | Winning Strategy | Verified Payoff |
| --- | --- | --- | --- |
| **Nonlocal vdW** | Memory-bound $O(N_{\text{grid}} N_q^2)$ scalar loops, 20× separate full-grid FFTs, stack spills on `u[4][20]` in C++. | Explicit `q2=4` MLIR register tiling (`0` spills), Half-Z ray-tiled standard C2C FFTW3, persistent workspace, 3-dir batched divergence, AVX-512 `vpermi2pd` LUT. | `vdW` kernel `2.06×` fewer insns / `23.7×` fewer LL misses; `vdw_prod` end-to-end **`1.44×–1.45×`**. |
| **XC / PBE / LibXC** | Scalar `libm` calls (`cbrt`, `log`, `exp`, `pow`), repeated 3D grid passes, separate gradient/divergence FFTs. | Fused MLIR SIMD kernels (`mlir_math_ops.py`) + ray-space Half-Z RKS XC avoiding 3D real-space intermediate copies. | `xc_vxc_pw_create` **`2.4×–3.5×`** faster; `845+` LOC handwritten AVX-512/AVX2 deleted at parity/gain. |
| **Realspace Grid** | 9-deep `O(l⁹)` Cartesian shift loop nest in `grid_cpu_collint.h`. | Ruffini–Horner `O(l⁷)` algebraic factorization + shared forward/adjoint masked dynamic-span MLIR kernels. | Orthorhombic collocate/integrate speedup with `+56/-3` LOC host glue and `13/13` `grid_unittest` pass. |
| **Distributed PW / FFT** | Full-spectrum C2C FFTs on real fields, redundant `r3d→c3d` inflation, random-access `pw_gather/scatter`. | Exact Half-Z Hermitian R2C/C2R for both `HALFSPACE` and paired `NS-FULLSPACE` + fused ray-space MLIR ops + SSE2 prefetched gather/scatter. | `PW_pipe` **`2.21×–2.42×`**, `MPI_Alltoallv` **`1.51×–2.11×`**, bit-exact (`0.00e+00 Ha`) at `16×1T`. |
| **SCF / OT Engine** | 2D-DBCSR block packing, redundant communication/allocations per OT step, dead redistribution buffers, overlapping inversion slabs. | Persistent 1D row-slab multi-spin sessions, merged BSR/dense operator cache, ring-pipelined BLAS3/LAPACK + 3-step 1D Cholesky, dead-buffer release immediately after import. | `dbcsr_multiply_generic` calls **`-93% to -95%`**, `ot_scf_mini` **`2.3×–3.1×`**, Hotelling peak **`9–10 → 6.3` slabs** (`1.0`-slab persistent `S_op`). |
| **Core PPL / PPNL** | Fortran scalar Obara–Saika recurrences, auxiliary-index `m` expansion, unfactorized PPNL contractions. | Exact Gaussian factorization + flattened `OsTables` + portable zero-intrinsic C++20 `Vec8` VRR/HRR (`fa46ece`) + MLIR `core_ppl_aux_tile8`. | `build_core_ppnl_forces` **`1.64×–1.68×`**, Core PPL **`+8%–16%`** faster than prior AVX-512 intrinsics. |

### 3.2 Failed, Rejected, or Reverted Approaches (Empirical Lessons)

| Attempted Approach | Measured Failure / Root Cause | Adopted Resolution | Provenance |
| --- | --- | --- | --- |
| **Core PPL VRR/HRR in MLIR** (`V2a`, `V2b`, `V3-tensor`, `V3-memref`) | External call fragmentation (`55–1000+` calls/batch, avg VRR span `2.18`), `one-shot-bufferize` `+2×` copy traffic when `vf < 8`, or hardcoded `vector<8xf64>` breaking portability. | Keep VRR/HRR in portable zero-intrinsic C++20 `Vec8`; use MLIR only for `core_ppl_aux_tile8`. | [mlir-python-compiler.md](../../mlir/reports/mlir-python-compiler.md) |
| **Hand-written AVX-512 intrinsics for Core PPL** (`core_ppl_integrals.cpp`) | Rigid intrinsic scheduling underperformed compiler register allocation/instruction scheduling by **`8%–16%`** on Zen 5 vs. clean by-value C++20 `Vec8`. | Replaced with portable zero-intrinsic C++20 `Vec8` (`fa46ece`); faster **and** portable. | [baseline-benchmarks.md](../../mlir/reports/baseline-benchmarks.md) |
| **`fftw_plan_guru_split_dft` in vdW** | Strided split-complex FFTW3 planner paths underperformed unit-stride contiguous transforms on multi-rank DRAM bandwidth. | Ray-tiled unit-stride standard C2C FFTW3 (`LAYOUT=0`); reserve split-complex `LAYOUT=1` for GPU HBM / unsaturated 1T. | [vdw-ray-pipeline.md](../../mlir/reports/archive/vdw-ray-pipeline.md) |
| **Fine ray-chunk slicing (`256 B` bursts) in vdW** | Won 1-thread latency (`1.60×`) but **regressed 8-thread bandwidth** (`24.62 ms`) by breaking 6.4 KiB contiguous bursts and thrashing DDR5 row buffers. | Tune batch/tile sizes (`B=2` default) under full-node `16×1T` / `8×2T` memory concurrency, never 1T alone. | [vdw-initial-benchmarks.md](../../mlir/reports/archive/vdw-initial-benchmarks.md) |
| **In-place `ray_ri` overwrite in vdW $q_2$-tile loop** | Write-after-read (WAR) hazard destroyed $T_{c,q_2}$ before subsequent $q_2$ tiles read it (caught automatically by MLIR `one-shot-bufferize`). | Separate output buffer or provably disjoint ping-pong tiling. | [vdw-ray-pipeline.md](../../mlir/reports/archive/vdw-ray-pipeline.md) |
| **MLIR `vectorize_elementwise` on interleaved stride-2/3 complex arrays** (`xc_ig_mul_ortho`) | Lowered `tensor.extract` to hardware `vpgatherqd` + 2× `vgatherqpd`, running **`3.56×` slower** (`4.949 ms` vs. `1.39 ms`). | Deinterleave to unit-stride real/imag tiles or use dedicated transpose/gather microkernels. | [xc-gga-pipeline.md](../../mlir/reports/archive/xc-gga-pipeline.md) |
| **MLIR `linalg.transpose` + `vector.store {nontemporal}`** | MLIR 20 ignored `nontemporal` (`0 vmovntpd`) and emitted `~700` ASM lines with 64-byte stack spills; portable C runtime-bounded transpose was **`6.1×` slower**. | Consolidated compact AVX-512/AVX2 register transposes into `src/pw/pw_simd_transpose.hpp`. | [vdw-consolidation.md](../../mlir/reports/archive/vdw-consolidation.md) |
| **MLIR `vgatherdpd` replacing AVX-512 `vpermi2pd` LUT** (vdW `K=2` spline) | **`2.1×–2.5×` slower** (`0.885 ms` vs. `0.350 ms`) on Zen 5 because MLIR lacks 3-ZMM in-register permute-LUT lowering. | Retained minimal `163`-intrinsic `vpermi2pd` LUT in `src/qs_dispersion_nonloc_kernels.c` (`-1,711` redundant intrinsics deleted). | [simd-modernization.md](../../mlir/reports/archive/simd-modernization.md) |
| **Per-thread full-grid replication under OpenMP** (`grid_cpu_task_list.c`) | Caused **`+21.4%` collocate regression** at `8×2T` vs. `16×1T` on `h2o128_qzv3p` (zeroing + reduction bandwidth overhead), while read-only `integrate` improved `-10.8%`. | Scheduled in backlog: replace with spatial task partitioning (`z`/slab ownership) + `lp=6` collocate kernel. | [architecture-and-roadmap.md](../../mlir/reports/architecture-and-roadmap.md) |
| **Pre-`dpotrf` symmetrization of `st.OS` in `FULL_ALL`** | `FULL_ALL` applies column-dependent $D_j$, so $O = SC_0^T (P_{\text{all}} SC_0)$ is genuinely asymmetric for non-canonical $C_0$; forcing $\frac{1}{2}(O+O^T)$ broke `Test 2.1` (`7.29e-2`). | Keep upper-triangle `dpotrf('U')` semantics paired with `kk_potrs` solve. | [ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md) |
| **Unconditional replacement of Pulay DIIS with unweighted QR-DIIS** | Changed minimization norm from $P$-weighted energy metric to $P^2$-weighted orbital norm, altering SCF step quality on well-conditioned runs. | Hybrid equilibrated Householder nullspace Pulay with automatic QR-DIIS fallback only near FP64 breakdown. | [ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md) |

### 3.3 Key Architectural Trade-Offs

- **Persistent Workspaces vs. Peak RSS**: Persistent vdW `thetas` eliminates per-SCF allocation/pack overhead (`-63.1%` write refs) at `+355–694 MiB/rank` unless `PERSIST_THETAS=0`; lowering vdW ray batching from `B=8` to `B=2` saves `410 MiB/rank` at `8×2T` while *improving* wall time (`24.93s -> 24.33s` on CuPc) via better L3 locality.
- **1D Row-Slab OT Residency vs. Peak RSS**: Retaining `AO × MO` slabs cuts DBCSR calls by `93%–95%` at a `+225–314 MiB/rank` initial cost on `h2o128_qzv3p`; tightening OT buffer lifetimes (`525ea33`) removes dead redistribution buffers and shrinks Hotelling peak slabs (`9–10 → 6.3` on `N=2048`) without losing the wall-time win.

---

## 4. Representative Benchmarks, Memory Efficiency & Reproducibility

### 4.1 Production-Scale End-to-End Speedups (Baseline `2cee34d` vs. `OFF`, Pre-OT-RSS-Tightening)

Measured on AMD Ryzen 9 9950X (16c/32t, Zen 5 AVX-512, pinned cores `0–15`), GCC 14.2.0 / GFortran 13.3.0, OpenMPI 4.1.6, OpenBLAS 0.3.26, FFTW 3.3.10, LibXC 7.0.0, MLIR/LLVM 20.1.7. Raw JSON: [baseline_prodscale_results.json](../../mlir/benchmarks/baseline_prodscale_results.json); detailed tables in [baseline-benchmarks.md](../../mlir/reports/baseline-benchmarks.md).

| Workload | `16×1T` (`OFF` → `ON`) | `16×1T` Speedup | `8×2T` (`OFF` → `ON`) | `8×2T` Speedup | Peak RSS (`16×1T` / `8×2T`, Pre-OT-RSS) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`h2o64_pbe_md5`** (5 MD steps, PBE+OT) | `23.82s → 15.13s` | **`1.574×`** | `23.94s → 14.41s` | **`1.662×`** | `304 → 344` / `419 → 496 MiB` |
| **`h2o64_molopt_pbe`** (MOLOPT Core PPL/PPNL + XC) | `34.18s → 26.72s` | **`1.279×`** | `34.62s → 27.28s` | **`1.269×`** | `398 → 414` / `580 → 649 MiB` (Core PPL **`+8%–16%`** vs. intrinsics) |
| **`vdw_prod`** (DRSLL nonlocal vdW + PW + XC) | `5.33s → 3.72s` | **`1.435×`** | `5.26s → 3.64s` | **`1.447×`** | `337 → 356` / `479 → 517 MiB` |
| **`h2o128_qzv3p`** (`CUTOFF 280`, `AO=7296, MO=512`) | `13.40s → 10.62s` | **`1.262×`** | `14.15s → 10.88s` | **`1.301×`** | `605 → 830` / `1015 → 1329 MiB` *(pre-OT-RSS)* |

### 4.2 OT Memory Efficiency Progress (`525ea33`)

- **Eliminated persistent/dead allocations in `src/ot/`**: Moved `RowSlabOp` MPI redistribution buffers into caller-owned `ImportScratch` (released immediately after one-shot imports for `S_op`, preconditioners, and Hotelling inputs); deleted redundant persistent `ring_buf`, `HC_scaled`, `dm_scaled_full`, `tmp_loc`, and `tmp_full`; serialized live ranges in `ot_minimizer.cpp` and `ot_preconditioner.cpp` with zero-copy move into `op_main.dense_vals`.
- **Hotelling peak reduced from `9–10` overlapping slabs to `6.3` slabs** (`1.0`-slab persistent `S_op` on isolated `N=2048` RSS benchmark).
- **Status**: Verified analytically and under ASan+UBSan+MPI legality suites (`10/10` pass on `dev`); full production-scale Peak RSS re-measurement on `h2o128_qzv3p` is deferred to the next optimization milestone to avoid redundant benchmark campaigns.

### 4.3 Reproducibility Requirements

To compare any future run against the baselines above, record and match:
1. **Toolchain & Provenance**: Exact `git rev-parse HEAD`, compiler/MPI/FFTW versions, build profile (`release` vs. `sanitize`/`profile`), `-DCP2K_USE_MLIR=ON|OFF`, and pinned MLIR Python env (`mlir/toolchain/pixi.{toml,lock}` provisioned in `<cp2k-root>/dependencies/mlir-20-python`).
2. **Runtime Switches & Topology**: Explicit `CP2K_MLIR_{CORE,OT,PW,GRID,XC,VDW}` values, exact MPI×OpenMP layout (`16×1T`, `8×2T`), deterministic physical-core pinning (`cores 0–15`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`), and warmed FFTW wisdom when measuring steady-state PW/vdW.
3. **Inputs & Baselines**: Reuse version-controlled profiles in [tools/benchmarks/](../../tools/benchmarks/README.md) and record total energy, max force diff, CP2K internal timer breakdown, wall time (interleaved repetitions), and `/usr/bin/time -v` Max RSS.

---

## 5. Remaining Technical Debt & Open Scientific / Engineering Questions

### 5.1 Verified Engineering Debt (Actionable Optimization Backlog)

Tracked jointly with [baseline-benchmarks.md](../../mlir/reports/baseline-benchmarks.md) §3.2 and [architecture-and-roadmap.md](../../mlir/reports/architecture-and-roadmap.md):

1. **PW Per-FFT Metadata & Adapter Cleanup (`src/pw/pw_methods.F`, `src/pw/pw_{fft_plan,c_api}.*`)**: Cache opaque `plan_h` and persistent count/displacement `C_PTR`s on `pw_grid_type` (eliminating 11 heap allocs, 8 memcpys, re-hashing, and identity `rank_compare` per FFT); replace magic grid-span integers (`211`/`212`) with enums; optionally move `MPI_Alltoallv` into `pw_fft_exec.cpp` via `cp2k::hpc::MpiComm`.
2. **Grid Collocate Z-Slab Thread Partitioning & `lp=6` Kernel (`src/grid/cpu/grid_cpu_task_list.c`, `gen_grid_payloads.py`)**: Replace per-thread full-grid replication (`+21.4%` regression at `8×2T` on `h2o128_qzv3p`, #1 wall-time hotspot at `33%–71%`) with disjoint Z-slab ownership and add `lp=6` fused collocate (`kColFusedMaxLp: 5 → 6`).
3. **Unified 1D Preconditioner Construction (`src/preconditioner_makes.F`, `src/qs_ot_scf.F`, `src/ot/`)**: Build `FULL_SINGLE_INVERSE` directly in 1D row-slab C++ (reusing `H_op`, `S_op`, `C0`, `SC0` and local `k×k` `dsyevd`) and eliminate duplicate `dbcsr_multiply(S, C0)` before `ot_mlir_session_init` (`10%–18%` wall time).
4. **3-Center $Q$-Centered Core PPL Integrals (`src/aobasis/core_ppl_integrals.cpp`)**: Replace Coulomb-style Obara–Saika VRR with direct 3-center Gaussian product moments around $Q = (\rho P + \zeta_c C)/q$ (verified in Exp 4C: eliminates $\zeta_c/q \to 1$ cancellation `2.40e-10 → 4.26e-16` at $m_{\max}=10$ and lowers high-$L$ complexity $O(L^4) \to O(L^2)$).
5. **Bridge Retirement, Internal CMake Libraries, & GPU Runtime (`mlir/csrc/`, `src/CMakeLists.txt`)**: Migrate active `cp2k_mlir_{grid,vdw}_bridge.cpp` into `src/grid/cpu/` and `src/qs_dispersion/` (and convert vdW ray buffers to channel-inner `AoSoA`); formalize zero-Fortran internal CMake targets (`cp2k_hpc_core`, `cp2k_pw_core`, `cp2k_dist_la`, `cp2k_gth_pp`, `cp2k_xc_core`); add GPU memory residency & CUDA stream dispatch when GPU adoption begins.
6. **Production-Scale Benchmark & Peak-RSS Re-Measurement**: Re-measure `h2o128_qzv3p` Peak RSS (capturing the `src/ot/` lifetime reductions) and the 4-workload `16×1T`/`8×2T` suite once the next optimization batch lands.

### 5.2 Unresolved Scientific & Engineering Questions *(Open Research)*

- **Non-Canonical `FULL_ALL` Overlap Projection (`st.OS`)**: Upstream CP2K applies `dpotrf('U')` to the upper triangle of an asymmetric matrix $O = SC_0^T (P_{\text{all}} SC_0)$ when $C_0$ is non-canonical. Whether exact LU (`dgetrf`/`dgetrs`) or canonicalized symmetric projection yields strictly faster/more robust SCF convergence across metallic/near-degenerate systems without harming standard insulators is an open numerical question.
- **Distributed Inversion Scaling Crossover ($N > 12{,}000$, $P \ge 64$)**: 1D row-slab `cholesky_invert_1d` is optimal on single-node / small-cluster rank counts ($P \le 32$), but 1D broadcast/ring traffic scales as $O(N^2)$ per rank. Determining the exact $(N, P)$ crossover where 2D block-cyclic Cholesky (ScaLAPACK / ELPA / SLATE) supersedes 1D slabs requires multi-node profiling.
- **End-to-End GPU Residency & Stream Interop**: The Schedule Library compiles and verifies `sm_80` PTX for all 16 payloads, and `LAYOUT=1` split-complex vdW was scoped for GPU HBM, but end-to-end host-device memory residency, CUDA stream overlap with cuFFT/cuBLAS, and PCIe/NVLink transfer amortization remain unimplemented.
- **Upstream MLIR Lowering Gaps**: Re-evaluating the 3 retained native microkernels (`vpermi2pd` LUT, `pw_simd_transpose.hpp`, SSE2 gather/scatter) is only justified if future LLVM/MLIR releases add reliable x86 `vmovntpd` (`nontemporal`) lowering, 3-register table-lookup intrinsics, and split-complex gather/scatter scheduling.

---

## 6. Preserved Technical Reports & Raw Evidence Index

Original reports and raw logs are preserved under `mlir/reports/` and `mlir/benchmarks/` as authoritative provenance:

| Topic | Report / Artifact | Key Contents Preserved |
| --- | --- | --- |
| **Active MLIR Entry & Switches** | [mlir/README.md](../../mlir/README.md) | CLI commands, CMake flags, `CP2K_MLIR_*` runtime switches, toolchain layout. |
| **Baseline Benchmarks & Backlog** | [baseline-benchmarks.md](../../mlir/reports/baseline-benchmarks.md) · [baseline_prodscale_results.json](../../mlir/benchmarks/baseline_prodscale_results.json) | Subsystem integration audit, portable `Vec8` Core PPL speedup, production-scale JSON. |
| **113-Bit FP64 Math & Regularization** | [numerical-math-accuracy.md](../../mlir/reports/numerical-math-accuracy.md) | `expm1`/`log1p` ULP bounds, PBE/vdW/PW92 error tables, `EPS_CLAMP` & `q_min` physical proofs. |
| **MLIR Python Compiler & Schedules** | [mlir-python-compiler.md](../../mlir/reports/mlir-python-compiler.md) · [schedule-library-study.md](../../mlir/reports/schedule-library-study.md) | `registry.py`, `PatternContract`, Core PPL MLIR V2/V3 rejection benchmarks, 4-target matrix. |
| **OT Numerical & Architecture Studies** | [architecture-and-roadmap.md](../../mlir/reports/architecture-and-roadmap.md) · [ot-numerical-modernization.md](../../mlir/reports/ot-numerical-modernization.md) | Library-readiness audit, OT memory/numerical derivations, `H2O-inverse_up` `EPS_SCF=1e-9` study. |
| **SCF/OT, PBE/Ray-XC, & Core PP Study** | [scf-xc-core-optimization.md](../../mlir/reports/scf-xc-core-optimization.md) · [scf_xc_core_prodscale_results.json](../../mlir/benchmarks/scf_xc_core_prodscale_results.json) | OT 1D row-slab, PBE RKS/UKS, Core PPL/PPNL integration & benchmarks. |
| **Archived Subsystem Studies** | [simd-modernization.md](../../mlir/reports/archive/simd-modernization.md) · [vdw-consolidation.md](../../mlir/reports/archive/vdw-consolidation.md) · [hotspot-analysis.md](../../mlir/reports/archive/hotspot-analysis.md) · [vdw-initial-benchmarks.md](../../mlir/reports/archive/vdw-initial-benchmarks.md) · [vdw-ray-pipeline.md](../../mlir/reports/archive/vdw-ray-pipeline.md) · [xc-gga-pipeline.md](../../mlir/reports/archive/xc-gga-pipeline.md) · [grid-collocate-integrate.md](../../mlir/reports/archive/grid-collocate-integrate.md) · [pw-distributed-fft.md](../../mlir/reports/archive/pw-distributed-fft.md) · [vdw-lifecycle-analysis.md](../../mlir/reports/archive/vdw-lifecycle-analysis.md) | Original subsystem designs, Cachegrind/`llvm-mca` traffic proofs, `O(l⁹)→O(l⁷)` derivation, Half-Z Hermitian theorem, raw logs in `mlir/benchmarks/*.txt`. |
