# CP2K Architectural & Numerical Modernization Assessment

> **Note**: Technical investigation of library readiness, iterative inversion / DIIS / Taylor conditioning, 3-center $Q$-centered Core PPL integrals, and single-node profiling bottlenecks. For current status and remaining optimization priorities, see [engineering-knowledge-handbook.md](../../docs/development/engineering-knowledge-handbook.md) §5 and [baseline-benchmarks.md](baseline-benchmarks.md).

**Baseline**: `2026.2.1-mlir-pilot` @ `06b298e` (post Round 2 optimization & C++ subsystem consolidation).  
**Scope**: Actionable investigation of (1) library-readiness, (2) numerical architecture, and (3) remaining system-level bottlenecks while the MLIR Python infrastructure integration proceeds independently. All quantitative experiments were run in isolation against `06b298e` artifacts without modifying production code or compiler ABIs.

---

## 1. Library-Readiness Assessment

### 1.1 Dependency Audit & Tiered Classification

After consolidation commits `267b8a4..06b298e`, C++ computational subsystems already live inside production `src/` directories with clean C ABI headers. Auditing every `#include`, `extern "C"` symbol, and runtime coupling separates subsystems into three realistic readiness tiers:

| Tier | Subsystem / Files | Current External Dependencies | Remaining CP2K-Specific Couplings | Standalone Verdict |
| --- | --- | --- | --- | --- |
| **Tier 1 (Ready Now)** | **HPC Runtime & MPI** (`src/common/cp2k_hpc_runtime.hpp`, `cp2k_hpc_mpi.hpp`) | C++17, optional OpenMP, FFTW3, weak OpenBLAS symbols, MPI-3 | `MpiComm::init_fortran(int32_t)` uses `MPI_Comm_f2c` (add C `MPI_Comm` overload) | Header-only micro-lib (`cp2k_hpc_core`). Zero CP2K types. |
| **Tier 1 (Ready Now)** | **Gaussian Core PP Integrals** (`src/aobasis/core_os_tables.hpp`, `core_ppl_integrals.cpp`, `core_ppnl_contraction.cpp`) | C++17, optional AVX-512 intrinsics, `cp2k_hpc_runtime.hpp` | `core_ppl_integrals.cpp` calls AOT `core_ppl_aux_tile8` (already has scalar fallback at lines 264–269); `core_ppnl_contraction.cpp` has **zero** external deps | Pure column-major BLAS-like API. Wrap `core_ppl_aux_tile8` behind weak symbol / callback to build standalone `libgth_pp_int`. |
| **Tier 1 (Ready Now)** | **Built-in XC / GGA Drivers** (`src/xc/xc_pbe_driver.cpp`, `xc_gga_ops.cpp`) | C++17, `cp2k_hpc_runtime.hpp`, AOT `xc_*_tile64` | None (LibXC fallback already dependency-injected via function pointer `cp2k_xc_libxc_fn_t`). Zero MPI/CP2K deps | Standalone SIMD-tiled XC kernel driver once AOT kernel table is pluggable (`libxc_mlir_drv`). |
| **Tier 2 (Thin Adapter Decoupling)** | **Distributed 3D Pencil/Plane FFT & PW Ops** (`src/pw/pw_simd_transpose.hpp`, `pw_fft_plan.*`, `pw_fft_exec.*`, `pw_ops.*`) | C++17, FFTW3, OpenMP, `cp2k_hpc_runtime.hpp`, AOT `pw_*_tile64` | (1) Magic constants `kPwGridHalfspace=211` / `kPwGridFullspace=212`; (2) 1-based Fortran `yzp(2,max_nray,np)` & `g_hat(3,ngpts)` indexing; (3) MPI `alltoallv` owned by Fortran caller via `get_mpi_bufs`; (4) **Cross-module AOT leak**: `src/pw/pw_ops.hpp:33` declares `ot_axpy_tile64` from OT! | High-value reusable distributed 3D FFT library (`libpw_fft_1d`) after fixing 4 small couplings: replace magic ints with enum, add 0-based C descriptor builder, optional C-side `MPI_Alltoallv`, and move `axpy_tile64` to a shared vector kernel unit. |
| **Tier 2 (Split LA from Physics)** | **1D Row-Slab Distributed LA** (`src/ot/ot_distributed_ops.*`, `ot_preconditioner.*`, `ot_linalg_kernels.hpp`) | C++17, MPI, BLAS/LAPACK, `cp2k_hpc_{runtime,mpi}.hpp`, AOT `ot_*_tile64` | `RowSlabOp::import_dbcsr` takes CP2K DBCSR block-pointer arrays; `ot_minimizer.*` encodes CP2K orbital/DIIS semantics | **Split cleanly**: `ot_distributed_ops` + Schulz/Arnoldi (`libdist_slab_la`) becomes a genuinely reusable 1D distributed BSR/dense linear algebra engine; keep `ot_minimizer.*` inside CP2K (`src/ot/`). |
| **Tier 3 (Keep Coupled)** | **Pilot Bridges** (`experimental/mlir-pilot/csrc/cp2k_mlir_grid_bridge.cpp`, `cp2k_mlir_vdw_bridge.cpp`) | `cp2k_mlir_runtime.hpp` (legacy), AOT `grid_*`/`vdw_*` kernels | Tightly coupled to `src/grid/cpu/grid_cpu_collint.h` task-list ABI & CP2K coset order, and `qs_dispersion_nonloc.F` `NQS=20` DRSLL spline layout | Do **not** extract as standalone libraries. Retire bridges into `src/grid/cpu/` and `src/qs_dispersion/` using `src/common/cp2k_hpc_runtime.hpp`. |

### 1.2 Avoiding Premature Extraction

Do **not** split repositories or create public CMake packages today—AOT MLIR object registration is actively being restructured on the MLIR Python branch. Instead, enforce **internal CMake `OBJECT`/`STATIC` library boundaries** (`cp2k_hpc_core`, `cp2k_pw_core`, `cp2k_dist_la`, `cp2k_gth_pp`, `cp2k_xc_core`) that:
1. Compile and link with **zero Fortran or CP2K header include paths**,
2. Accept standard C/C++ descriptors (`MPI_Comm`, 0-based `int32_t`/`int64_t` spans, optional kernel-dispatch struct with portable C++ fallback),
3. Isolate CP2K/DBCSR/Fortran-index translation inside thin `*_c_api.cpp` adapter TUs, and
4. Eliminate cross-subsystem kernel leakage (`pw_ops.hpp:33` depending on `ot_axpy_tile64`).

---

## 2. Numerical Architecture Analysis & Experimental Evidence

Four isolated C++ experiments (compiled against OpenBLAS and `06b298e` AOT MLIR object files `ot_kernels_mlir.o`, `xc_pbe_kernels_mlir.o`, `core_kernels_mlir.o` in `worktree/tmp/`) evaluated conditioning, stability, and approximation error across every sensitive chain.

### 2.1 Arnoldi + Hotelling Preconditioner Inversion (`src/ot/ot_distributed_ops.cpp:520-635`, `ot_preconditioner.cpp:155-189`)

#### Structural Weaknesses Found
1. **Open-loop convergence criterion (silent failure)**: `hotelling_update` (`ot_preconditioner.cpp:176-180`) tracks only the scalar recurrence `min_ev = min_ev * (2.0 - min_ev)` starting from Arnoldi's `m=40` Ritz estimate $\theta_{\min} \ge \lambda_{\min}$, and **never evaluates the actual matrix residual $\|I - T\|$**.
   - When Arnoldi overestimates $\lambda_{\min}$ (typical for clustered small eigenvalues in QZV3P/diffuse bases), `hotelling_update` declares `converged = true` early while $\|I - XA\|_2 \approx 1.0$.
   - Conversely, if Arnoldi underestimates $\lambda_{\max}$ by $>5.26\%$ ($\alpha = \frac{1.9}{\theta_{\max} + \theta_{\min}} \implies \alpha\lambda_{\max} > 2$), $X_k$ diverges exponentially toward `Inf`/`NaN` while the scalar `min_ev` recurrence still reaches `1.0` and reports `converged = true`.
2. **Ignored imaginary Ritz parts**: `arnoldi_extremal_1d` (`ot_distributed_ops.cpp:620-628`) calls `dgeev_` on non-symmetric $T = X_0 A$ but discards `wi[i]` completely. On a skew-perturbed test matrix ($N=300$), `max |Im(theta)| = 0.2188` goes completely undetected.
3. **Dense Hotelling vs. Direct Cholesky FLOP Crossover**: A single Hotelling step performs **2 full $N \times N$ DGEMMs** ($4 N^3$ FLOPs), whereas exact Cholesky + triangular inverse (`dpotrf` + `dpotri`) requires only **$N^3$ FLOPs total** ($\frac{1}{2}$ of one DGEMM!).

#### Experimental Evidence (Exp 1: $N=400$ Exact `ot_preconditioner.cpp` Reproduction + 1T OpenBLAS Crossover)

| Test Spectrum ($N=400$, `tol=0.4`) | True $[\lambda_{\min}, \lambda_{\max}]$ | Arnoldi $m=40$ $[\theta_{\min}, \theta_{\max}]$ | Current Open-Loop (`conv`, GEMMs, true $\|I-XA\|_2$) | Closed-Loop Schulz-2 (GEMMs, true $\|I-XA\|_2$) | Closed-Loop Schulz-3 (GEMMs, true $\|I-XA\|_2$) |
| --- | --- | --- | --- | --- | --- |
| `MD_warm_0.5_1.5` | $[0.5, 1.5]$ | $[0.50, 1.50]$ | `conv=1`, 1 GEMM, `0.276` | 4 GEMMs, `0.087` | 3 GEMMs, `0.160` |
| `MD_drift_0.05_3` | $[0.05, 3.0]$ | $[0.053, 3.00]$ | `conv=1`, 5 GEMMs, `0.418` | 12 GEMMs, `0.146` | 12 GEMMs, `0.087` |
| **`stiff_low_cluster`** | **$[10^{-4}, 100]$** | **$[2.2\times 10^{-2}, 100]$** (**220× error on $\lambda_{\min}$!**) | **`conv=1`, 13 GEMMs, `0.992` (FAILED tol `0.4`!)** | 38 GEMMs, `0.387` | 36 GEMMs, `0.382` |

*Direct Cholesky (`dpotrf` + `dpotri`) vs. 1 DGEMM (1T OpenBLAS)*:

| Matrix Size $N$ | 1× DGEMM (ms) | `dpotrf` + `dpotri` (ms) | Ratio (Cholesky / 1 DGEMM) | Crossover (Exact Cholesky cheaper when Hotelling exceeds...) |
| --- | --- | --- | --- | --- |
| 512 | 2.02 | 2.78 | `1.37×` | **0.7 iters** (1.4 GEMMs) |
| 1024 | 16.02 | 13.79 | `0.86×` | **0.4 iters** |
| 1472 | 46.79 | 34.02 | `0.73×` | **0.4 iters** |
| 2048 | 126.08 | 84.82 | `0.67×` | **0.3 iters** |

#### Recommended Algorithmic Redesign
- **Closed-loop residual & divergence guard**: Compute exact $\|I - T\|_\infty$ (max absolute row sum, an exact upper bound on $\|I - T\|_2$; note RMS $\|I-T\|_F/\sqrt{n}$ underestimates $\|I-T\|_2$ by up to $\sqrt{n}$!) and $\|I - T\|_F$ in one $O(N^2/P)$ pass over already-computed $T = X A$ ($<0.1\%$ of GEMM time). Stop only when $\|I - T\|_\infty < \text{tol}$ (or $\|I - T\|_F < \text{tol}$); if $\|I - T\|_F$ increases between iterations, immediately rescale $X \leftarrow 0.5 X$ or abort to Cholesky fallback.
- **Certified spectral bound**: Compute the exact Arnoldi Ritz residual $\|T v - \theta_{\max} v\|_2 = h_{k+1,k} |e_k^T y_{\max}|$, reject/symmetrize if $\max |\text{Im}(\theta)| > 10^{-3} \theta_{\max}$, and cap initial scaling using $\min(\|T\|_\infty, 1.05(\theta_{\max} + \|r_{\max}\|_2))$.
- **Adaptive Cholesky crossover**: Use dense Hotelling (or order-3 Schulz $X_{k+1} = (I + R + R^2) X_k$, $R = I - XA$, which saves ~6% GEMMs asymptotically and works identically in 1D ring layout) **strictly for MD warm-starts converging in $\le 3$ iterations**; route cold starts (`use_guess == false`) and stiff updates directly to Cholesky inversion (1D/2D ScaLAPACK/ELPA).

---

### 2.2 OT DIIS Solver Conditioning (`src/ot/ot_minimizer.cpp:583-635`)

#### Structural Weakness Found
`diis_step` constructs the unscaled Pulay saddle system $L = \begin{pmatrix} B & \mathbf{1} \\ \mathbf{1}^T & 0 \end{pmatrix}$ where $B_{ij} = \text{ds\_min}^2 \langle g_i, P g_j \rangle \sim \|g\|^2$, and solves it directly via `dgesv_` checking only exact zero pivots (`info != 0`). Near SCF convergence ($\|g\| \sim 10^{-6}\text{–}10^{-8}$), $B_{ij} \sim 10^{-14}\text{–}10^{-18}$ sits adjacent to $1.0$ border entries, squaring the error-subspace condition number ($\kappa(B) = \kappa(E)^2$) on top of a $10^{14}$–$10^{18}$ block scaling mismatch.

#### Experimental Evidence (Exp 2: $m=7$, Collinear Snapshots + Closed-Loop Quadratic SCF $\kappa \in [50, 5000]$)

| Test Regime | Unscaled Pulay $\kappa(L)$ (Current) | Equilibrated Pulay + SVD $\kappa(L_{\text{eq}})$ | **QR-DIIS** $\kappa(\Delta E)$ (No $E^T E$ Squaring) | Improvement (`Unsc -> QR`) |
| --- | --- | --- | --- | --- |
| Early SCF ($\|g\|=10^{-1}$, mild collin.) | `7.77e+05` | `4.98e+00` | **`2.11e+00`** | `3.7e5×` |
| Mid SCF ($\|g\|=10^{-4}$) | `4.27e+13` | `3.45e+01` | **`4.67e+00`** | `9.1e12×` |
| Tight SCF ($\|g\|=10^{-6}$) | `9.71e+19` | `1.08e+03` | **`1.95e+01`** | `5.0e18×` |
| Ultra-collinear ($\|g\|=10^{-8}$) | **`1.00e+300` (singular)** | `1.18e+08` | **`5.45e+03`** | `>10^296×` |
| Closed-loop SCF ($\kappa(H)=50$, tol $10^{-10}$) | `maxK = 1.0e+300` | `maxK = 6.3e+02` | **`maxK = 1.4e+01`** | `>10^298×` |
| Closed-loop SCF ($\kappa(H)=5000$) | `maxK = 2.5e+12` | `maxK = 8.9e+03` | **`maxK = 1.8e+01`** | `1.4e11×` |

#### Recommended Fix
- **Zero-API-change immediate fix (P0)**: Diagonally equilibrate $D_i = 1/\sqrt{B_{ii}}$, normalize the border column by $1/\|D\|_2$ (bringing all entries of $L_{\text{eq}}$ to $O(1)$), and solve via `dsyevd_`/`dgesdd_` with relative singular-value cutoff (`rcond = 1e-12`) + $\|c\|_1$ guard. Cost for $m \le 10$: $<5\,\mu\text{s}$.
- **Best-in-class alternative (P1)**: Difference-form **QR-DIIS** ($\min_w \|\Delta E\, w + e_{m-1}\|_2$ via 2-pass distributed MGS on the $m-1 \le 6$ cached error slabs in `ot_minimizer.cpp`), eliminating Gram-matrix squaring $\kappa(E)^2$ altogether and capping $\kappa \lesssim 20$ across the entire SCF convergence range.

---

### 2.3 OT Matrix Functions, Projection & `ot_p2m_b_row_tile64` (`src/ot/ot_minimizer.cpp:184-504`)

Three targeted checks (Exp 3) separated **real vulnerabilities** from **already-sound kernels**:

1. **Power-iteration uniform start bug (`ot_minimizer.cpp:193-220`) — REAL BUG**:
   - `compute_p_and_funcs` estimates $\lambda_{\max}(P)$ via power iteration initialized to the **uniform vector** $v_0 = \mathbf{1}/\sqrt{k}$, with a loose 4-iteration stop and a 2% margin (`rq * 1.02`).
   - **Exp 3A**: On a $64 \times 64$ symmetric PSD $P = 10^{-4}I + 2.0\,v_{\text{anti}}v_{\text{anti}}^T$ (antisymmetric dominant rotation mode, common in symmetric molecules/crystals), uniform power iteration estimates **`max_ev = 1.020e-04` vs. true `2.0001` (`20,000×` underestimate)**, falsely takes the degree-$3$ Taylor branch (`N = 3 <= max_taylor = 4`), and incurs **`3.882e-04` actual error** despite `eps_taylor = 1e-16`!
   - **Zero-cost fix**: Replace uniform $v_0$ with a non-uniform deterministic vector (e.g., $\sin(0.731(i+1))$) **and** enforce the exact PSD spectral bounds $\max(\max_i P_{ii}, \|P\|_F/\sqrt{k}) \le \lambda_{\max}(P) \le \min(\|P\|_1, \|P\|_F)$ (computed in one $O(k^2)$ scan; on Exp 3A, $\|P\|_F = 2.0001$ immediately catches the mode and routes safely to diagonalization).
2. **Explicit inverse `dpotrf + dpotri` for overlap projection `st.OS` (`ot_minimizer.cpp:483-503`) — UNNECESSARY AMPLIFICATION**:
   - `st.OS` stores the explicit inverse $(C_0^T S P S C_0)^{-1}$ via `dpotrf_` + `dpotri_` + `dsymm_`.
   - **Exp 3C** ($k=128$): Replacing `dpotri_ + dsymm_` with storing the Cholesky factor $L$ and solving via `dpotrs_` eliminates `dpotri_` (33% fewer setup FLOPs) and dramatically improves backward stability:

| $\kappa(O)$ | Explicit `potri` Backward Err | Cholesky `potrs` Backward Err | Accuracy Gain (`potrs` vs `potri`) |
| --- | --- | --- | --- |
| $10^2$ | `2.63e-16` | `4.50e-17` | `5.8×` |
| $10^6$ | `9.43e-13` | `5.06e-17` | **`1.86e4×`** |
| $10^{10}$ | `5.54e-09` | `5.27e-17` | **`1.05e8×`** |
| $10^{13}$ | `4.24e-06` | `5.31e-17` | **`7.99e10×`** |

3. **MLIR `ot_p2m_b_row_tile64` (`ot_kernels_mlir.o`) — VERIFIED SOUND**:
   - **Exp 3B**: Against a cancellation-free 80-bit `long double` reference across $s_i, s_j \in [0, 6.5]$, $|s_i - s_j| \in [0, 10^{-13}, \dots, 0.5]$, and the $x=0.5$ branch boundary, `ot_p2m_b_row_tile64` achieves **`max_rel = 5.18e-16` (`cosp_b`) and `3.03e-15` (`sinp_b`)**. No changes needed.

---

### 2.4 XC PBE & Non-Local vdW Transcendentals (`gen_pbe_payloads.py`, `cp2k_mlir_vdw_bridge.cpp`)

Testing `xc_pbe_lsd_d1_tile64` (`xc_pbe_kernels_mlir.o`) against an exact analytical 80-bit `long double` reference (Exp 4A/4B) cleanly separated two distinct regimes:

1. **Low-density / small-gradient correlation tail (`exp(x)-1` and `log(1+u)`)**:
   - Both `gen_pbe_payloads.py:110-126, 308-325` and `cp2k_mlir_vdw_bridge.cpp:59-69` evaluate `exp(x) - 1.0` and `log(1.0 + u)` directly instead of `expm1`/`log1p`.
   - **Exp 4A** ($t = 10^{-3}$, $r_s \in [0.5, 50000]$): Naive `exp-1`/`log(1+u)` loses 4–5 digits (`3.45e-12` at $r_s=0.5$ up to `4.23e-11` at $r_s=500$), whereas `expm1`/`log1p` achieves **`3.86e-17`–`3.42e-16`** (**`1.8e4×` to `1.1e6×` more accurate**).
   - **Coordination with MLIR Python branch**: Adding target-agnostic `expm1_f64` and `log1p_f64` helpers to `mlir_math_ops.ScalarMathBuilder` fixes both XC PBE and `vdw_q0_tile64` simultaneously.
2. **Spin-polarized UKS clamp discontinuity (`EPS_CLAMP = 2.22e-12`)**:
   - **Exp 4B** (`ra = 0.1`, varying minority spin `rb`): Above `EPS_CLAMP` (down to `rb = 1e-11`), `xc_pbe_lsd_d1_tile64` is machine-exact (`e0: 1.2e-17–8.5e-17`, `era: 5.1e-17–2.3e-16`, `erb: 3.5e-17–2.9e-15`).
   - Immediately below `EPS_CLAMP = 2.22e-12` (inherited verbatim from upstream CP2K `xc_pbe.F`), clamping `rb` freezes `dphi/dchi`, causing **`erb` error to jump 14 orders of magnitude**: **`24.3%` at `rb = 1e-12`** and **`84.2%` at `rb = 1e-14`** (and `e0`/`era` degrade to `3.0e-10`).
   - Additionally, `gen_pbe_payloads.py:255` computes `1.0 - chi^4` directly instead of the cancellation-free factored form `op_chi * om_chi * (1.0 + chi^2)`, which should be adopted before lowering `EPS_CLAMP`.
   - Similarly, `cp2k_mlir_vdw_bridge.cpp:71` clamps `q0_val < q_min` without zeroing `dq0_dq` (matching upstream CP2K's derivative kink at the `q_min` floor).

---

### 2.5 Core PPL High-$L$ Obara-Saika Cancellation (`src/aobasis/core_ppl_integrals.cpp`)

#### Root Cause & Algorithmic Breakthrough
Both `core_ppl_integrals.cpp` and upstream CP2K `ai_overlap_ppl.F` evaluate GTH local pseudopotentials using the Coulomb/Boys Obara-Saika VRR:
$$I(a, m) = (P_x - A_x) I(a-1, m) - (P_x - C_x) I(a-1, m+1) + \frac{a-1}{2\rho}\big(I(a-2, m) - I(a-2, m+1)\big)$$
with $I(0, m) \propto (\zeta_c/q)^m$, $q = \rho + \zeta_c$. For diffuse basis functions interacting with a tight GTH core ($\zeta_c \gg \rho \implies \zeta_c/q \to 1$), $I(m) \approx I(m+1)$, so **every VRR step cancels $(P-A) - \frac{\zeta_c}{q}(P-C)$**, amplifying rounding error exponentially in $m_{\max} = L_a + L_b$.

**Mathematical simplification**: Unlike $1/r$ Coulomb operators, GTH local pseudopotentials $V_{\text{loc}}(r) = \sum_{p=0}^3 c_{p+1}(r/r_{\text{loc}})^{2p} e^{-\zeta_c r^2}$ are **pure Gaussian operators**. Applying the 3-center Gaussian product theorem directly around $Q = (\rho P + \zeta_c C)/q$ (with $Q - A = (\rho(P-A) + \zeta_c(C-A))/q$) factorizes the integral into **exact 1D Gaussian moments with ZERO auxiliary index $m$**, cutting high-$L$ complexity from $O(L^4)$ to $O(L^2)$ and eliminating $\zeta_c/q \to 1$ cancellation completely.

#### Experimental Evidence (Exp 4C: $\rho = 0.5, \zeta_c = 40.0, r_{AB} = 4.0$, Verified Exact in 80-bit `long double` to $10^{-18}$)

| Shell Pair $(L_a, L_b)$ | $m_{\max}$ | Obara-Saika FP64 Rel. Err | **3-Center $Q$-Centered 1D** FP64 Rel. Err | Accuracy Gain |
| --- | --- | --- | --- | --- |
| `(p, p)` $(1,1)$ | 2 | `2.78e-15` | **`2.96e-17`** | `94×` |
| `(d, d)` $(2,2)$ | 4 | `3.84e-15` | **`2.37e-16`** | `16×` |
| `(f, f)` $(3,3)$ (QZV3P) | 6 | `2.09e-13` | **`2.14e-16`** | **`979×`** |
| `(g, g)` $(4,4)$ | 8 | `1.20e-12` | **`8.88e-17`** | **`13,520×`** |
| `(h, h)` $(5,5)$ | 10 | **`2.40e-10`** | **`4.26e-16`** | **`564,370×`** |

This explains the exact `1.06e-11` (`mmax <= 10`) error previously observed in `test_region8_core_legality.cpp` (for both C++ and reference Fortran) and offers a clean algorithmic replacement for $L_a + L_b \ge 4$ (or all $L$!).

---

## 3. System-Level Optimization Analysis

### 3.1 Remaining Wall-Time & Peak-RSS Profile (`round2_prodscale_results.json`)

| Workload | Config | R2 Wall (s) | R2 Peak RSS (MiB, $\Delta$ vs OFF) | Top Remaining Hotspots (% of R2 Wall) |
| --- | --- | --- | --- | --- |
| `h2o64_pbe_md5` | `16×1T` | `15.37` | `344 (+49)` | Grid int+col **`32.7%`**, `make_preconditioner` **`11.7%`**, `ot_scf_mini` `8.9%`, `xc_vxc` `8.2%`, `dbcsr_mult` **`5.8%`** |
| `h2o64_pbe_md5` | `8×2T` | `14.43` | `480 (+75)` | Grid int+col **`35.2%`**, `make_preconditioner` **`9.9%`**, `xc_vxc` `8.8%`, `ot_scf_mini` `7.4%`, `dbcsr_mult` **`6.2%`** |
| `h2o128_qzv3p` | `16×1T` | `13.94` | `898 (+243)` | Grid col+int **`42.8%`** (`col 3.247s`, `int 2.716s`), `ot_scf_mini` `9.4%`, `make_precond` **`8.9%`**, `dbcsr_mult` **`8.0%`** |
| `h2o128_qzv3p` | `8×2T` | `14.18` | **`1448 (+492, +51%)`** | Grid col+int **`44.9%`** (**`col 3.942s` (+21.4% regression vs 1T!)**, `int 2.422s` (-10.8%)), `make_precond` **`9.9%`**, `dbcsr_mult` **`8.3%`** |
| `h2o64_molopt_pbe` | `16×1T` | `27.27` | `413 (+15)` | Grid int+col **`71.2%`** (`19.41s`), Core PPL+PPNL **`15.8%`** (`4.32s`) |
| `vdw_prod` | `16×1T` | `3.84` | `358 (+54)` | `calculate_dispersion_nonloc` **`36.7%`**, Grid int+col **`23.0%`**, `xc_vxc` `12.7%` |

### 3.2 High-Return System-Level Bottlenecks & Root Causes

#### 1. Peak RSS Bloat in `src/ot/` (`+243 MiB` at `16×1T`, `+492 MiB` at `8×2T` on `h2o128_qzv3p`, $N_{\text{AO}}=7296$)
For `h2o128_qzv3p` at `8×2T` ($P=8$), a single 1D dense row slab $(N_{\text{AO}}/P) \times N_{\text{AO}} \times 8\text{ B} = 912 \times 7296 \times 8\text{ B} \approx \mathbf{50.8\text{ MiB/rank}}$ (and $106\text{ MiB}$ for a send+recv buffer pair):
- **Dead redistribution scratch retained permanently (`ot_distributed_ops.hpp:81-82`, `ot_distributed_ops.cpp:212-213`)**: `RowSlabOp` holds `send_buf` and `recv_buf` as persistent members across the entire SCF lifetime even for **one-shot imported operators** (`S_op`, `precond->op_main`, `precond->op_trans`). On `8×2T`, this wastes `~200–350 MiB/rank` of dead RAM! **Fix**: Pass a transient `ImportScratch` (or shrink/release `send_buf`/`recv_buf` after `import_dbcsr`/`import_fm` for immutable operators, retaining scratch only on `H_op`).
- **Simultaneous 9-slab peak in `hotelling_update` (`ot_preconditioner.cpp:114-189`)**: `A_op` (dense + `send_buf` + `recv_buf`), `X_loc`, `T_loc`, `tmp2_loc`, and `ring_buf` (2× slab) all stay allocated across `symmetrize_1d_row_slab` (which allocates 2 more slabs `sbuf` + `rbuf`) $\implies$ **9–10 slabs (`~460–510 MiB/rank`) live simultaneously** even though `A_op`, `T_loc`, `tmp2_loc`, and `ring_buf` are dead before line 189! **Fix**: Explicitly release `A_op`, `T_loc`, `tmp2_loc`, `ring_buf` prior to `symmetrize_1d_row_slab` (cuts Hotelling peak RSS by **~50%**).
- **Redundant copies in `SpinState` & `preconditioner_env`**: `SpinState` keeps a permanent `HC_scaled` buffer (`ot_minimizer.cpp:37`) and `precond->tmp_full` duplicates `full_buf` (`30 MiB/rank`); meanwhile Fortran `preconditioner_env%fm` stays alive alongside C++ `pc->op_main.dense_vals` (4× copies of an $N \times N$ matrix when combined with dead `send_buf`/`recv_buf`). **Expected total savings**: **$-250\text{ to }-400\text{ MiB/rank}$** on `h2o128_qzv3p` `8×2T` with zero runtime penalty.

#### 2. Grid Collocate/Integrate Dominance (`32.7%–71.2%`) & `8×2T` Collocate `+21.4%` Regression
Code inspection of `src/grid/cpu/grid_cpu_task_list.c:352-529` and `cp2k_mlir_grid_bridge.cpp:16-21` isolates **two distinct root causes** for `h2o128_qzv3p` regressing from `3.247s (16×1T)` to `3.942s (8×2T)` while `integrate` improved (`2.716s -> 2.422s`):
1. **Per-thread full-grid replication & reduction (`grid_cpu_task_list.c:375-526`)**: At `16×1T`, `nthreads == 1` writes directly to `grid->host_buffer` with `touched_z = NULL`, zero thread-local grid copies, and zero reduction pass, on a local grid half the size of `8×2T`. At `8×2T`, each rank owns **2× more Z-planes**, allocates a full second `threadlocals[1]` grid, performs lazy per-Z-plane `memset` inside the inner collocate loop, and streams through the entire 3D grid again in a bandwidth-bound binary-tree reduction (`dplane[i] += splane[i]`). `integrate_one_grid_level` (`lines 606-756`) reads `grid->host_buffer` read-only with no thread-local grid copies, explaining the divergence.
   - **Algorithmic fix**: Partition collocate tasks spatially into disjoint Z-slabs (with boundary tasks handled in a second phase or small halo strip) so both threads write directly into non-overlapping regions of `grid->host_buffer`—eliminating thread-local grid replication, lazy `touched_z` branching, and the full-grid reduction pass (also shrinking per-rank grid RSS by up to 50% at 2T!).
2. **Missing `lp=6` collocate kernel (`cp2k_mlir_grid_bridge.cpp:20-21`)**: `kColFusedMaxLp = 5` whereas `kIntFusedMaxLp = 6`, so every `(f, f)` orbital pair (`la=3, lb=3 -> lp=6`) in QZV3P falls back to the scalar C collocate path (coordinate adding `lp=6` with the MLIR Python branch).

#### 3. `make_preconditioner` (`8.9%–11.7%`) & Residual `dbcsr_multiply_generic` (`5.8%–8.3%`)
Inspecting `src/preconditioner_makes.F:696-814`, `src/preconditioner_solvers.F:126-280`, and `src/qs_ot_scf.F:439-475` reveals heavy cross-representation traffic:
- `make_full_single_inverse` converts `C0 (FM) -> mo_dbcsr`, runs **5 `dbcsr_multiply` calls** (`S*C`, `H*C`, `C^T*HC`, `2*SC*(C^THC)`, `H -= HC*SC^T`), and runs **2 DBCSR `arnoldi_ev` solves** (including solving a tiny $k \times k$ matrix `dbcsr_cThc` via 20×8 DBCSR Arnoldi iterations instead of a 1 ms local `dsyevd`!).
- `make_full_inverse_cholesky` + `make_inverse_update` + `ot_mlir_precond_ensure` bounce the preconditioner through **3–4 representations**: `DBCSR -> 2D BLACS FM -> ScaLAPACK -> (DBCSR) -> 1D RowSlabOp`.
- `qs_ot_scf.F:439` runs `dbcsr_multiply(S, C0)` before `ot_mlir_session_init` (`line 475`), which immediately recomputes `SC0 = S_op * C0` in 1D row-slab!
- **Unified data-flow opportunity**: Build the `FULL_SINGLE_INVERSE` shifted operator directly in 1D row-slab C++ (reusing already-imported `H_op`, `S_op`, `C0`, `SC0` and local $k \times k$ `dsyevd`), and pass `SC0` directly into `ot_mlir_session_init` to eliminate the duplicate `dbcsr_multiply(S, C0)`.

#### 4. Per-FFT Allocation & MPI Metadata Overhead in `src/pw/pw_methods.F:3060-3135`
Every single `pw_mlir_fft` call currently executes `pw_mlir_plan_get` + `pw_mlir_mpi_bind`, which:
1. Allocates 3 Fortran arrays (`p2p`, `x_start`, `x_cnt`) + 8 MPI count/displacement arrays (`fw_sc..bw_rd`) = **11 heap allocations + 11 deallocations per FFT**,
2. Calls `pw_grid%para%group%rank_compare(pw_grid%para%group, p2p)` (self-comparison: always identity `0..np-1`!),
3. Re-hashes `yzp`/`g_hat` and executes **8 `memcpy`s** of count/displacement metadata out of `PwPlan`.
- **Fix**: Cache the opaque `plan_h` (and direct `C_PTR`s to `PwPlan`'s persistent count/displacement arrays) on `pw_grid_type` (invalidated on `pw_grid_release`), eliminating all 11 allocs, 8 memcpys, hashing, and `rank_compare` per FFT. Optionally move `MPI_Alltoallv` into `pw_fft_exec.cpp` using `cp2k::hpc::MpiComm` so the entire 3D FFT runs in a single C++ call.

#### 5. Non-Local vdW (`vdw_prod`: `36.7%–37.6%`) & Bridge Retirement
- In `cp2k_mlir_vdw_bridge.cpp:133-189`, `pack_ray_outer` and `unpack_ray_outer` perform strided scatter/gather passes over all `NQS=20` channels on every ray; restructuring the FFT/ray buffer to channel-inner `AoSoA` eliminates two full passes over `thetas_h_ri`.
- Migrating `cp2k_mlir_grid_bridge.cpp` and `cp2k_mlir_vdw_bridge.cpp` onto `src/common/cp2k_hpc_runtime.hpp` and into `src/grid/cpu/` / `src/qs_dispersion/` retires the final legacy files under `experimental/mlir-pilot/csrc/`.

---

## 4. Prioritized Implementation Roadmap (Post Python-Integration)

Ranked by **(Scientific Impact × Engineering Return) / Risk**, noting explicit coordination boundaries with the concurrent MLIR Python integration:

| Priority | Target | Category | Quantified Expected Return | MLIR Python Integration Compatibility |
| --- | --- | --- | --- | --- |
| **P0-1** | **`src/ot/` Buffer Lifetime & Scratch Cleanup** (`RowSlabOp`, `hotelling_update`, `SpinState`) | System / RSS | **`-250 to -400 MiB/rank`** peak RSS on `h2o128_qzv3p` `8×2T` (`-35%` to `-45%` RSS delta); zero perf cost | **Zero overlap** (pure C++ `src/ot/` internal memory management) |
| **P0-2** | **OT Numerical Stability Pack**: (a) Closed-loop Hotelling residual + Ritz bound + Cholesky crossover; (b) Equilibrated SVD-Pulay / QR-DIIS; (c) Non-uniform power-iter + $\|P\|_F$ guard; (d) `st.OS` `dpotrf+dpotrs` | Numerical | Eliminates silent Hotelling false-convergence (`0.992` residual), fixes `10^{13}\text{–}10^{300}` DIIS conditioning & `3.9e-4` Taylor truncation bug, `10^4\text{–}10^{10}\times$ better `OS` backward error | **Zero overlap** (pure C++ `src/ot/`; zero AOT kernel ABI changes) |
| **P0-3** | **PW Zero-Alloc Plan Handle & C-Pointer Binding** (`pw_methods.F` + `pw_c_api.cpp`) | System / Latency | Eliminates 11 allocs, 8 memcpys, hashing & `rank_compare` on every FFT call; cleans up `pw_ops.hpp` `ot_axpy_tile64` coupling | **Low overlap** (C++ PW API only; coordinate moving `axpy_tile64` to shared kernel TU) |
| **P1-1** | **Grid Collocate Z-Slab Thread Partitioning** (`src/grid/cpu/grid_cpu_task_list.c`) + **`lp=6` Collocate Kernel** | System / Wall Time | Targets the **#1 wall-time hotspot (`33%–71%`)**; eliminates `+21.4%` `8×2T` collocate regression & halves 2T grid scratch RSS | **Task-list Z-slab**: zero overlap. **`lp=6` kernel**: coordinate with Python generator |
| **P1-2** | **Unified 1D Preconditioner Construction** (`make_full_single_inverse` + eliminate duplicate `SC0 = S*C0`) | System / Wall Time + MPI | Attacks **`15%–18%`** wall time (`make_preconditioner` + `dbcsr_multiply_generic`) and eliminates 3× DBCSR↔FM↔RowSlab redistributions | **Zero overlap** (Fortran/C++ OT/preconditioner boundary) |
| **P1-3** | **3-Center $Q$-Centered Core PPL Integrals** (`src/aobasis/core_ppl_integrals.cpp`) | Numerical + Perf | **`10^3\text{–}5.6\times 10^5\times$ better high-$L$ accuracy** (`2.4e-10 -> 4.3e-16` at $m_{\max}=10$); reduces high-$L$ work $O(L^4) \to O(L^2)$ | **Coordinate** with Python branch if replacing `core_ppl_aux_tile8` |
| **P2-1** | **`expm1`/`log1p` in `mlir_math_ops.py` + UKS `1-\chi^4` / Spin-Clamp Review** (XC PBE & vdW `q0`) | Numerical | **`10^4\text{–}10^6\times$ better low-$\rho$ correlation accuracy**; removes 24%–84% minority-spin potential kink below `2.22e-12` | **Coordinate directly** with MLIR Python branch (`mlir_math_ops.py`, `gen_pbe_payloads.py`) |
| **P2-2** | **Retire Grid/vdW Bridges + Internal CMake Library Targets** (`cp2k_hpc_core`, `cp2k_pw_core`, `cp2k_dist_la`, `cp2k_gth_pp`, `cp2k_xc_core`) | Library-Readiness | Completes transition out of `experimental/mlir-pilot/csrc/` and enforces clean, zero-Fortran-dependency internal libraries without premature external packaging | **Execute after** Python branch finishes CMake/kernel registration integration |
