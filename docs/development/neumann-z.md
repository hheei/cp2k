# Standard Cell-Centred Neumann-Z Solver (`R4`)

This document records the architecture, mathematical derivation, legacy hack
removal, and standalone verification for the cell-centred Neumann-Z solver
implemented across `R4` (refactor commit `d1352b4` and physics/test commits).

## 1. Refactoring & Backend Lifecycle (`d1352b4`)

Before modifying the discretization, structural orchestration was separated from
numerical changes in commit `d1352b4`:

- **Collective backend selection without mutating BC**:
  `src/pw/pw_poisson_methods.F` and `src/pw/ps_implicit_methods.F` select
  `use_native_dct_z` collectively at Poisson setup while retaining the true
  physical `boundary_condition` (`NEUMANN_BC` or `MIXED_BC`) rather than
  overwriting it or gating on an environment toggle.
- **No unnecessary opt-in & dead branch cleanup**:
  Removed the `CP2K_IMPLICIT_VACUUM` A/B switch in
  `src/pw/ps_implicit_methods.F` and removed the dead
  `PairFullZ` fallback branch in `src/pw/pw_methods.F`.
- **R-space preference API & plan lifetime**:
  `pw_poisson_prefer_rspace` (`src/pw/pw_poisson_methods.F`) consults the
  stored backend (`poisson_env%green_fft`, `poisson_env%implicit_env%use_native_dct_z`)
  when already built (`rebuild == .FALSE.`) and falls back to `ps_implicit_can_use_native_dct_z`
  before build. `DctZRegistry` (`src/pw/pw_dct_z.cpp`) stores plans as
  `std::shared_ptr<DctZPlan>` slots with a 16-slot soft cache for unpinned plans,
  unlimited concurrent pinned leases, `clear()` retirement (deferring destruction
  until final `release_plan`), and mutex-validated handle `acquire()`.
- **No silent physics fallback on unsupported Z shapes**:
  When vacuum `NEUMANN_BC` or `MIXED_BC` with `NEUMANN_DIRECTIONS Z` hits an
  unsupported configuration (`FFTW3` unavailable, `ALLTOALL_SGL`, non-orthorhombic
  cell, `nz <= 1`, or rank-split Z bounds), `pw_poisson_rebuild_implicit` and
  `ps_implicit_create` abort rather than falling back to legacy `dct.F`.

Other Poisson solvers (`PERIODIC`, `ANALYTIC`, `MT`, `WAVELET`,
`MULTIPOLE`, `MIXED_PERIODIC_BC`, and skewed/non-native fallback `dct.F` cases)
are preserved unchanged.

## 2. Mathematical Derivation (Cell-Centred `nz`-Point DCT-II / DCT-III)

### 2.1 Grid Coordinates & Even Reflection

Let the simulation cell along $z$ have length $L_z$ discretized into $n_z$
uniform intervals of width $\Delta z = L_z / n_z$, with periodic $x,y$ axes of
sizes $n_x, n_y$ and cell lengths $L_x, L_y$.

Instead of placing samples at vertices $z_j = j\,\Delta z$ with a replicated
endpoint (`2*nz` expansion via `FFTW_REDFT00(nz+1)`), the native Z-DCT solver
places both density $\rho$ and potential $v$ at standard **cell-centred**
coordinates:
$$
z_j = \left(j + \frac{1}{2}\right)\Delta z, \qquad j = 0, 1, \dots, n_z - 1.
$$

Extending $f_j = f(z_j)$ by even reflection about $z = 0$ and $z = L_z$ forms a
$2 n_z$-periodic sequence:
$$
\tilde{f}_j =
\begin{cases}
f_j, & 0 \le j < n_z, \\
f_{2n_z - 1 - j}, & n_z \le j < 2 n_z.
\end{cases}
$$
Because $\tilde{f}_{-1} = \tilde{f}_{0}$ across $z=0$ and
$\tilde{f}_{n_z} = \tilde{f}_{n_z - 1}$ across $z=L_z$, homogeneous Neumann
boundary conditions $\left.\partial_z v\right|_{z=0} = \left.\partial_z v\right|_{z=L_z} = 0$
hold naturally to second order $\mathcal{O}(\Delta z^2)$ without duplicating an
extra boundary grid point or applying non-uniform endpoint quadrature weights.

### 2.2 Discrete Cosine Transforms & Eigenvalues

For an $n_z$-point real sequence $x_0, \dots, x_{n_z-1}$, FFTW computes:

- **Forward DCT-II (`FFTW_REDFT10`)**:
  $$
  \hat{x}_k = 2 \sum_{j=0}^{n_z-1} x_j \cos\!\left(\frac{\pi k (j + \tfrac{1}{2})}{n_z}\right),
  \qquad k = 0, \dots, n_z - 1.
  $$
- **Inverse DCT-III (`FFTW_REDFT01`)**:
  $$
  y_j = \hat{x}_0 + 2 \sum_{k=1}^{n_z-1} \hat{x}_k \cos\!\left(\frac{\pi k (j + \tfrac{1}{2})}{n_z}\right)
      = 2 n_z \, x_j.
  $$

Combined with standard unnormalized 2D `FFTW_R2C` / `FFTW_C2R` over $(x, y)$:

- Mode wavevectors are
  $$
  g_x(k_x) = \frac{2\pi}{L_x} k_x^{\text{signed}}, \quad
  g_y(k_y) = \frac{2\pi}{L_y} k_y^{\text{signed}}, \quad
  g_z(k_z) = \frac{\pi k_z}{L_z},
  $$
  where $k_z \in \{0, \dots, n_z - 1\}$ and $k_{x,y}^{\text{signed}}$ wraps modes
  $> n_{x,y}/2$ negatively.
- For each nonzero mode ($g^2 = g_x^2 + g_y^2 + g_z^2 > 0$),
  `cp2k_pw_dct_z_stage2_xy_solve` applies the exact inverse-Laplacian Green's
  factor including the 3D FFT+DCT round-trip normalization:
  $$
  \hat{v}(k_x, k_y, k_z) =
  \frac{\text{scale}}{g^2 \cdot (2 n_x n_y n_z)} \, \hat{\rho}(k_x, k_y, k_z),
  $$
  where $\text{scale} = 4\pi$ for Gaussian units in CP2K's Hartree Poisson solve.
- **Zero mode**: for $(k_x, k_y, k_z) = (0, 0, 0)$, $\hat{v}(0,0,0) = 0$,
  enforcing zero spatial mean $\sum_{i,j,k} v_{i,j,k} = 0$ and exact gauge
  invariance under constant density shifts $\rho \mapsto \rho + c$.

### 2.3 Equivalence to $2 n_z$ Reflected FFT

Because $\cos\!\left(\frac{\pi k (j + \tfrac{1}{2})}{n_z}\right)$ are the exact
orthogonal eigenmodes of the $2 n_z$ periodic sequence
$[f_0, \dots, f_{n_z-1}, f_{n_z-1}, \dots, f_0]$ evaluated on the periodic
wavevectors $g_z(k_z) = 2\pi k_z / (2 L_z) = \pi k_z / L_z$, the $n_z$-point
DCT-II/III Green's solve is algebraically identical to a standard
$n_x \times n_y \times 2 n_z$ 3D FFT on the reflected density, restricted to
$0 \le z < n_z$.

### 2.4 Source Placement, Quadrature, Unweighted $\ell^2$ Adjoint, & `MIXED_BC`

With cell-centred $n_z$-point DCT-II/III:

1. **Uniform quadrature & volume scaling**: every grid point represents equal
   volume $\Delta V = \Delta x \Delta y \Delta z$, so `vol_scfac = 1.0`,
   `ngpts = pw_grid%ngpts`, and electrostatic energy is
   $E_{\text{H}} = \frac{1}{2} \Delta V \sum_{r} v(r)\,\rho(r)$ with uniform
   weights $1.0$ everywhere.
2. **Self-adjointness in unweighted $\ell^2$**: because the DCT-II matrix $C$
   with uniform inner product satisfies $(C^T D^{-1} C) = \text{symmetric}$,
   and every point carries weight $1$, the Poisson operator $A$ and inverse
   $A^{-1}$ are symmetric in standard unweighted $\ell^2$:
   $\langle A^{-1} f, g \rangle = \langle f, A^{-1} g \rangle$.
3. **Dirichlet constraints & charged systems (`MIXED_BC`)**:
   Constraint selector tiles $B \in \mathbb{R}^{n_{\text{cstr}} \times N}$
   (constructed in
   `ps_implicit_prepare_blocks` at `src/pw/ps_implicit_methods.F:2286-2811`)
   place unit-normalized surface averages directly at the $n_z$ cell-centred
   grid points without any $2.0$ endpoint factor or `top_tiles` image.
   Its transpose $B^t$ satisfies $\langle B u, \lambda \rangle = \langle u, B^t \lambda \rangle$
   in unweighted $\ell^2$. The Schur system
   $$
   (B A^{-1} B^t) \lambda = \bar{v} - B A^{-1} \rho - B \eta,
   \qquad \sum_{i} \lambda_i = -\frac{Q}{\Delta V}
   $$
   (solved in
   `solve_vacuum_constraint_core` at `src/pw/ps_implicit_methods.F:1218-1387`
   and
   `solve_mixed_vacuum` at `src/pw/ps_implicit_methods.F:2147-2242`) remains
   symmetric positive semi-definite and preserves exact constraint values
   $B v = \bar{v}$ and charge neutrality
   $\Delta V \sum (\rho + B^t \lambda) = 0$ via `eta` (`ehartree` invariant
   under $Q$ gauge via net neutrality).

### 2.5 Removed Legacy Endpoint Compensation

The previous native Z-DCT implementation compensated for legacy `dct.F`
replicated-endpoint (`2*nz`) grid artifacts (`FFTW_REDFT00(nz+1)`, duplicated
`z[nz] = z[nz-1]`, Nyquist plane `out_nyq_xy`, `v_nyq_work`, `QAinvxBt_nyq`,
`B_top_ptr`/`B_top_idx`/`B_top_vals`, `apply_B_top_nyq`, weighted inner products
`dct_z_weighted_dot`/`dct_z_weighted_sum` with `[1, 2, ..., 2, 3]` / `[1, 2, ..., 2]`
weights, `inv_wz = 0.5` in `ps_implicit_update_cstr_charge`, and `vol_scfac = nz/(nz+1)`).
All of these were deleted from
`src/pw/pw_dct_z.hpp`, `src/pw/pw_dct_z.cpp`, `src/pw/ps_implicit_types.F`,
and `src/pw/ps_implicit_methods.F`.

## 3. Standalone Verification

All C++ and Fortran checks passed after the final edits.

### 3.1 Numerical & Sanitizer Tests (`tools/hpc_tests/test_pw_dct_z.cpp`)

- **ASan + UBSan (`OMP_NUM_THREADS=1` and `OMP_NUM_THREADS=2`, `FE_DIVBYZERO | FE_INVALID` enabled)**:
  - Parity vs independent 3D reflected $n_x \times n_y \times 2n_z$ complex FFT:
    - `16x16x16 (1x1)`: `rel = 5.905e-16`
    - `15x17x19 (1x1)`: `rel = 8.923e-16`
    - `24x20x28 (4x1)`: `rel = 6.464e-16`
    - `27x25x29 (4x2)`: `rel = 1.135e-15`
    - `18x16x4 (4x2)` (`np > nz` zero-slice tail): `rel = 4.878e-16`
  - Analytic mode $\rho(x,y,z)=\cos(2\pi x/L_x)\cos(\pi z/L_z)$: `rel = 4.441e-15`
  - Constant shift invariance ($\rho \mapsto \rho + 3.25$): `5.329e-15`
  - Constant density -> zero potential: `0.000e+00`
  - Zero spatial mean $\langle v \rangle$: `7.930e-19`
  - Unweighted $\ell^2$ self-adjointness $|\langle A^{-1} f, g \rangle - \langle f, A^{-1} g \rangle|$: `2.310e-14`
  - Variational energy derivative $\partial E / \partial \rho$ vs central finite difference ($\epsilon = 10^{-2}$): `rel = 2.785e-11` (`2.697e-11` at `-O3 -march=native`)
  - 2nd-order finite-difference PDE residual $\|-\Delta_{\text{FD}} v - 4\pi \rho_{\perp}\|_{2}$ under grid refinement ($n=16 \to 32 \to 64$):
    `1.068e-01` $\to$ `2.686e-02` ($3.98\times$) $\to$ `6.723e-03` ($3.995\times$) ($\mathcal{O}(h^2)$ confirmed)
  - Charged `MIXED_BC` Schur constraint & net charge neutrality ($Q \ne 0$, 2 Dirichlet tiles):
    `cstr = (1.066e-14, 8.993e-15)`, `neut = 1.148e-15`
  - Concurrent `cp2k_pw_dct_z_plan_ensure` slot pinning & reuse verified (`pin_count > 0` gets distinct handles and disjoint buffers).
  - Plan lifecycle hardenings verified: `cp2k_pw_dct_z_finalize()` while active keeps live pinned plans valid until `release_plan`, `24` (`> 16`) concurrent pinned leases succeed with disjoint buffers and accurate solves, and invalid/retired/out-of-range handles and rank boxes are rejected cleanly.
- **`-O3 -march=native` (`OMP_NUM_THREADS=2`)**: `PASS: test_pw_dct_z` (`parity <= 1.560e-15`, `cstr <= 1.066e-14`).

### 3.2 Compiler, Multi-ISA, & Symbol Hygiene Checks

- **Multi-ISA `-c` (`-Wall -Wextra -Werror -Werror=psabi`)**:
  `src/pw/pw_dct_z.cpp` compiled cleanly under
  `-march=x86-64-v3`, `-mavx512f -mno-avx512dq`, and `-mno-avx -mno-fma` (`0` warnings).
- **Undefined symbols (`nm -u pw_dct_z_v3.o`)**: FFTW, OpenMP, libc/libstdc++ runtime only (`0` libm, `0` MPI calls).
- **Fortran (`fypp` + `gfortran -std=f2008 -fimplicit-none -Wuse-without-only -Wunused-variable -Wuninitialized`)**:
  `src/pw/ps_implicit_types.F`,
  `src/pw/ps_implicit_methods.F`, and
  `src/pw/pw_poisson_methods.F` compiled cleanly (`0` errors, `0` new warnings; only pre-existing `-Wconversion` at `src/pw/ps_implicit_methods.F:1470` in `solve_mixed_periodic_vacuum`).
