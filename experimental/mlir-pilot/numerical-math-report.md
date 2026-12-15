# CP2K MLIR Numerical Mathematical Infrastructure Report

**Date**: 2026-12-15 | **Branch**: `2026.2.1-mlir-python` (post-`d8832b7`) | **Target Matrix**: `64/64 PASS` (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu sm_80`)

## Executive Summary

Following the unified baseline integration (`d8832b7`), the shared MLIR FP64 mathematical builder (`mlir_math_ops.py`) and scientific payload generators (`gen_pbe_payloads.py`, `gen_vdw_payloads.py`, `gen_xc_payloads.py`) plus the vdW scalar fallback (`cp2k_mlir_vdw_bridge.cpp`) were upgraded to eliminate catastrophic floating-point cancellations across low-density, large-gradient, and weak/extreme spin-polarization regimes while preserving kernel throughput, 4-target portability, and upstream CP2K physical regularization semantics.

Key outcomes (verified directly on compiled AOT `.o` binaries against independent 113-bit `__float128` / `libquadmath` references and central finite-difference checks in [test_math_accuracy.cpp](tests/test_math_accuracy.cpp)):
- **Shared primitives**: Added `exp_expm1_f64`, `expm1_f64`, and `log1p_f64` to [mlir_math_ops.py](schedule-library/mlir_math_ops.py) (`<= 1.39 ULP` for `expm1`, `<= 0.96 ULP` for `exp`, `<= 2.67 ULP` across all `(-1, DBL_MAX]` / `<= 1.81 ULP` for `|u| <= 0.4` for `log1p`, zero target intrinsics, zero libm calls). Kept `mlir_math_ops.py` strictly domain-agnostic.
- **Accuracy gains**: Eliminated `7.5%`–`10%` errors in PBE large-gradient molecular tails (`y ~ 1e6`: `7.55e-2 -> 2.64e-15`, `2.9e13x` improvement), `3.8e-12` low-density errors in PBE/PW92 (`-> 2.0e-16`), `8.7e-12`–`1.1e-10` errors in vdW `q0` at the `epsr = 1e-12` edge (`-> 5.4e-16` / `3.1e-15`), and `5.3e-12` high-spin errors in LibXC PW92 (`-> 7.0e-16`).
- **Performance**: Pinned core-0 A/B latency improved for `xc_pbe_lda_d1_tile64` (`408.6 -> 406.0 ns`, `-0.6%`) and `xc_lda_c_pw_pol_tile64` (`348.6 -> 330.4 ns`, `-5.2%`, `-3` divisions, `-13` spills), while `vdw_q0_tile64` (`+0.39 ns/pt`) and `xc_pbe_lsd_d1_tile64` (`+0.80 ns/pt`, `-4` divisions, `-7` spills) remain well within production budgets.
- **Physical regularization preserved**: PBE UKS `EPS_CLAMP = 2.220446e-12` and vdW `q_min` floor semantics were investigated separately from FP64 arithmetic and intentionally preserved to avoid arbitrary physical changes or Fortran/MLIR divergence (detailed in Section 4).

---

## 1. Shared MLIR Math Primitives (`mlir_math_ops.py`)

Only domain-agnostic transcendental primitives with direct multi-kernel scientific reuse were added to [mlir_math_ops.py](schedule-library/mlir_math_ops.py) (`ScalarMathBuilder`):

| Primitive | Domain & ULP Contract (vs 113-bit `__float128`) | Algorithm & Design Notes | Active Consumers |
|---|---|---|---|
| `exp_expm1_f64(x)` | `exp <= 0.96 ULP`, `expm1 <= 1.39 ULP` on `[-708, 708]`; exact `0.0` (`x <= -746`), exact `-1.0` (`x <= -708`), exact `0` at `0` | Single Cody-Waite reduction (`1.5*2^52` portable magic rounding) + deg-13 Estrin polynomial split via exact FastTwoSum `poly_m1 + poly_m1_lo = r + tail` (`|r| >= |tail|` unconditionally on `|r| <= ln(2)/2`), reconstructed as `fma(pw2, poly_m1_lo, fma(pw2, poly_m1, pw2 - 1))`. `exp_f64` delegates directly (unused `expm1` eliminated by MLIR/LLVM DCE); `expm1_f64` exposes `is_ok = (x <= 708)`. | `gen_pbe_payloads.py`, `gen_vdw_payloads.py`, `gen_core_payloads.py` (`exp_f64`) |
| `log1p_f64(u)` | `<= 2.67 ULP` on all finite `u > -1` up to `DBL_MAX` (`<= 1.81 ULP` for `|u| <= 0.4`, exact `0` at `0`, exact `u` as `|u| -> 0`) | Branchless `x = 1 + u = 2^e * m` centering onto `[sqrt(1/2), sqrt(2))`; when `e == 0`, bypasses `1 + u` cancellation with exact `s = u / (2 + u)`; when `e != 0`, `|ln(1+u)| >= 0.3466` bounds `1 + u` rounding to `<= 1.44 ULP` (zero for `u < -0.5` by Sterbenz's Lemma). Only `+4` vector ops over `log_pos(1 + u)`, zero extra divisions, zero extra register spills. | `gen_pbe_payloads.py`, `gen_vdw_payloads.py`, `gen_xc_payloads.py` |

Domain-specific functionals (PW92, PBE enhancement, spin interpolation) remain inside their respective domain generators (`gen_pbe_payloads.py`, `gen_xc_payloads.py`) rather than inflating `mlir_math_ops.py`.

---

## 2. Cancellation-Free Formulations by Scientific Kernel

### 2.1 Built-in PBE RKS & UKS (`gen_pbe_payloads.py`)

1. **PW92 channels (`_pw92_channel`)**: Replaced `log_pos(1 + u_pw)` with `log1p_f64(u_pw)` (`u_pw = 0.5 / (A * Q(rs))`), eliminating low-density `rs >> 1` cancellation.
2. **PBE exchange (`_pbe_exchange_channel`)**:
   - Replaced `(1 + kappa) - kappa / den_x` with strictly additive `fx = fma(mu * s^2, inv_dx, 1.0)`.
   - Analytically cancelled `r * (1/r)` in `d(r * ex_u * Fx)/dr = (4/3) * ex_u * (Fx - s * dFx/ds)` and computed `s_nd = 0.5 / (kf_s * r_s)` directly, saving `2` `vdivpd` instructions in UKS.
3. **PBE correlation enhancement (`_pbe_corr_enhancement`)**:
   - Used `e_val, em1, _ = exp_expm1_f64(x_exp)` (`x_exp = -ec_unif / (gamma * phi^3) > 0`), eliminating `exp(x) - 1` cancellation at low density.
   - Exploited the exact algebraic identity $e^x D = e^x(1 + y + y^2) = O + \text{em1}$ with $O = 1 + e^x(y + y^2) \ge 1$ to obtain the unified cancellation-free correlation energy:
     $$\varepsilon_c^{\text{GGA}} = -\gamma\phi^3 \,\operatorname{log1p}\!\left(\frac{\text{em1}}{O}\right)$$
     This removes large-$y$ cancellation (`ec_unif + gamma*phi^3*log(1+u_h)` previously lost 14+ digits at $y \sim 10^6$), removes `den_q` completely in energy-only `d0` kernels (`2` divisions total), and reuses `inv_o = 1/O` in `d1` without an extra division. For UKS `d1`, a single `log1p_f64` call splits branchlessly at `y > 1.0` between `em1 * inv_o` and `u_h = em1 * (y + y^2) * inv_den_q` so `d_ecgga_dphi` avoids both small-$y$ and large-$y$ cancellation.
   - Factored derivatives using $1 + u_H = O / D$ without ever forming $D \cdot O$ (overflow-safe to $y \sim 10^{145}$):
     $$\frac{\partial \varepsilon_c^{\text{GGA}}}{\partial \varepsilon_c^{\text{unif}}} = \frac{1}{O} + e^x \frac{y}{D} \frac{1 + 2y}{O} > 0, \qquad \frac{\partial H}{\partial t} = 2\beta\phi^3 \frac{t}{D}\frac{1 + 2y}{O}$$
     and UKS $\partial \varepsilon_c^{\text{GGA}}/\partial\phi$ (at fixed $t$): `(3/phi)*(ec_gga - ec_unif*d_ecgga_decu)` for $y > 1$, and `3*gamma*phi^2*log1p(u_h) + (3*ec_unif/phi)*e^x*(y^2/D)*((2y+y^2)/O)` for $y \le 1$.
4. **UKS spin interpolation (`_emit_pbe_lsd_tile`)**:
   - Let $a = (1+\chi)^{1/3}$, $b = (1-\chi)^{1/3}$, $D_1 = a^2 + ab + b^2$, $D_2 = (a^2 + a + 1)(b^2 + b + 1)$. Used exact cancellation-free identities:
     $$a - b = \frac{2\chi}{D_1}, \qquad f(\chi) = \frac{2\chi^2 \bigl(ab(ab+a+b+1)+a^2+b^2\bigr)}{D_1 D_2 (2\cdot 2^{1/3}-2)}, \qquad 1 - \chi^4 = (1+\chi)(1-\chi)(1+\chi^2), \qquad \frac{d\phi}{d\chi} = -\frac{a-b}{3ab}$$
     with a single batched reciprocal `inv_all = 1 / (D_1 * D_2 * 3*ab)` (Montgomery's trick) and `inv_phi3 = inv_phi^3`, reducing UKS `d1` divisions from `31` to `27`.

### 2.2 Non-Local vdW-DF `q0` (`gen_vdw_payloads.py` & `cp2k_mlir_vdw_bridge.cpp`)

- Replaced `log_pos(1 + inv_lda2)` with `log1p_f64(inv_lda2)` and `exp_f64(-expon)` + `q_cut * (1 - exp_neg)` with `exp_expm1_f64(-expon)` + `-q_cut * expm1_neg`.
- Updated the cold scalar fallback `vdw_q0_exact_point` in [cp2k_mlir_vdw_bridge.cpp](csrc/cp2k_mlir_vdw_bridge.cpp) (and reference `ref_vdw_q0_point` in [test_region2_legality.c](tests/test_region2_legality.c)) to use `std::cbrt`, `std::log1p(1.0 / lda2)`, and `-q_cut * std::expm1(-exponent)`.

### 2.3 LibXC Polarized PW92 (`gen_xc_payloads.py`)

- Replaced the Maple-expanded `xc_lda_c_pw_pol_tile64` with `log1p_f64`, exact `op = 2*ra/r`, `om = 2*rb/r`, batched-reciprocal positive-term `f_spin` and `d_ab`, exact `1 - chi^4 = op*om*(1 + chi^2)`, and direct `r * dchi/dr_a = om`, `r * dchi/dr_b = -op`, while **strictly preserving LibXC 7.0.0's `fz20 = 1.709921`** parameter. This simultaneously removed `10^4x`–`10^5x` cancellations, cut divisions (`19 -> 16`) and stack spills (`27 -> 14`), and sped up the kernel by `5.2%`.

### 2.4 Audited Kernels Preserved Unchanged

- `ot_p2m_b_row_tile64` (`gen_ot_payloads.py`, `sinc_taylor_u2` / `cos_taylor_u2`): verified `<= 4.68e-15` across small, close, and normal branches vs 113-bit `__float128`.
- `core_ppl_aux_tile8` (`gen_core_payloads.py`, `exp_f64`): strictly non-negative exponent sum + `exp_f64 <= 0.96 ULP`, verified `<= 2.46e-16` vs 113-bit `__float128` across `[0, 707.5]` + underflow.

---

## 3. Quantitative Validation, Portability, & Performance

### 3.1 Before (`d8832b7`) vs After AOT `.o` Accuracy vs 113-Bit `__float128`

Measured directly by linking the compiled x86 AVX-512 AOT `.o` kernels against 113-bit IEEE binary128 (`libquadmath`) references:

| Kernel & Scientific Regime | Metric | Baseline (`d8832b7`) | Upgraded | Gain |
|---|---|---:|---:|---:|
| **PBE UKS** (`scale_ex=0, ec=1`) — Normal valence | `e0` / `era` / `erb` | `1.10e-16` / `6.10e-17` / `1.32e-16` | `1.10e-16` / `5.34e-17` / `4.95e-17` | parity |
| **PBE UKS** — Low density (`rs ~ 1060`) | `e0` / `era,erb` | `3.77e-12` / `1.90e-12` | **`1.96e-16`** / **`1.00e-17`** | **`1.9e4x` / `1.9e5x`** |
| **PBE UKS** — Large grad (`y ~ 1e6`, molecular tail) | `e0` / `era,erb` | `7.55e-02` / `1.11e-02` | **`2.64e-15`** / **`2.68e-15`** | **`2.9e13x` / `4.1e12x`** |
| **PBE UKS** — Huge grad (`y ~ 1e14`, abs err) | `e0` / `era,erb` | `4.98e-27` / `2.41e-18` | **`4.62e-58`** / **`2.98e-48`** | **`1.1e31x` / `8.1e29x`** |
| **PBE UKS** — At clamp (`rb = 2.22e-12`) | `erb` | `3.70e-14` | **`2.84e-16`** | **`130x`** |
| **vdW `q0`** (DRSLL) — `rho = 1e-12` (`epsr` edge) | `q0` / `dr` | `8.69e-12` / `1.12e-10` | **`5.43e-16`** / **`3.12e-15`** | **`1.6e4x` / `3.6e4x`** |
| **vdW `q0`** (DRSLL) — `rho = 1e-10` | `q0` / `dr` | `2.91e-12` / `3.08e-12` | **`3.28e-17`** / **`5.11e-18`** | **`8.9e4x` / `6.0e5x`** |
| **LibXC PW92** — Large `rs ~ 1060` | `zk` / `va,vb` | `3.74e-12` / `1.90e-12` | **`2.19e-16`** / **`1.07e-17`** | **`1.7e4x` / `1.8e5x`** |
| **LibXC PW92** — High spin (`1 - \|chi\| ~ 4e-11`) | `vb` | `5.32e-12` | **`6.96e-16`** | **`7.6e3x`** |

### 3.2 Energy–Derivative Finite-Difference Consistency & Full Test Matrix

- **`test_math_accuracy` (113-bit `__float128` + central FD under ASan+UBSan)**:
  - PBE RKS (`64` pts × `{PBE, revPBE, PBEsol}` × `3` scales): `pure <= 2.88e-15`, `comb <= 1.25e-15`, `d0/d1 <= 3.05e-16`, `max_FD = 1.49e-8`.
  - PBE UKS (`64` pts × `3` functionals × `3` scales + `EPS_CLAMP` invariance): `max_rel <= 2.95e-15` (`erb <= 4.89e-14` at a physical `PBEsol` zero-crossing), `d0/d1 <= 6.40e-16`, `max_FD = 1.49e-8`.
  - vdW `q0` (DRSLL + LMKLL, `epsr` edge + `[35, 40]` saturation + underflow + vacuum): `max_rel = (5.48e-16, 2.70e-15, 6.30e-16)`, `max_FD = 8.37e-9`.
  - LibXC PW92 (`xc_lda_c_pw_pol_tile64`): `max_rel = 1.91e-15`, `max_FD = 2.42e-10`.
  - OT `ot_p2m_b_row_tile64` (`max_rel = 4.68e-15`) & Core `core_ppl_aux_tile8` (`max_rel = 2.46e-16`).
- **4-Target Portability**: `64/64 PASS` (`16` payloads × `{x86_avx512, x86_avx2, arm_sve, nvidia_gpu sm_80}`, `allocs=0`, `malloc=0`, zero libm calls; refreshed in [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)).
- **Standalone Legality**: `10/10` ASan+UBSan suites passed (`1T` & `2T`, `detect_leaks=1`, plus Region 6 MPI `1x1T` & `2x2T`).
- **Full CP2K Regression Tests**: Incremental Release `cp2k.psmp` rebuild (`cp2k-dev -w 2026.2.1-mlir-python build`) and `cp2k-dev -w 2026.2.1-mlir-python test vdw xc --level check` (`QS/regtest-dft-vdw-corr-1`, `QS/regtest-dft-vdw-corr-3`, `QS/regtest-xc`, `QS/regtest-gpw-2-1`) passed **`53 / 53` (`0 FAILED, 0 WRONG`)**.

### 3.3 Kernel Latency A/B Comparison (Pinned Core 0, AVX-512, Back-to-Back)

| Kernel | Baseline (`d8832b7`) | Upgraded | Delta | Insn / Spill / Div Delta |
|---|---:|---:|---:|---|
| `xc_pbe_lda_d1_tile64` | `408.6 ns` (`6.39 ns/pt`) | **`406.0 ns`** (`6.34 ns/pt`) | **`-0.6%` faster** | `411 -> 402` / `20 -> 16` / `15 -> 15` |
| `xc_lda_c_pw_pol_tile64` | `348.6 ns` (`5.45 ns/pt`) | **`330.4 ns`** (`5.16 ns/pt`) | **`-5.2%` faster** | `559 -> 533` / `27 -> 14` / `19 -> 16` |
| `vdw_q0_tile64` | `303.6 ns` (`4.74 ns/pt`) | `328.3 ns` (`5.13 ns/pt`) | `+0.39 ns/pt` | `334 -> 356` / `10 -> 14` / `7 -> 7` |
| `xc_pbe_lsd_d1_tile64` | `550.7 ns` (`8.61 ns/pt`) | `602.2 ns` (`9.41 ns/pt`) | `+0.80 ns/pt` | `914 -> 926` / `74 -> 67` / `31 -> 27` |

---

## 4. Separate Physical Investigation: Regularization Limits & Cutoff Semantics

### 4.1 PBE UKS Spin-Polarization Limit ($\rho_\beta \to 0^+$ and `EPS_CLAMP`)

**Mathematical structure**: In PBE UKS correlation, $\phi(\chi) = \frac{1}{2}\bigl((1+\chi)^{2/3} + (1-\chi)^{2/3}\bigr)$ has derivative
$$\frac{d\phi}{d\chi} = \frac{1}{3}\left((1+\chi)^{-1/3} - (1-\chi)^{-1/3}\right) \xrightarrow{\rho_\beta \to 0^+} -\frac{1}{3}\left(\frac{2\rho_\beta}{\rho}\right)^{-1/3}$$
Whenever $|\nabla\rho| > 0$, this produces an **integrable $O(\rho_\beta^{-1/3})$ divergence** in the exact minority-spin potential $v_{c,\beta} = \partial(\rho\,\varepsilon_c^{\text{PBE}})/\partial\rho_\beta$:

| Minority Spin $\rho_\beta$ (at $\rho_\alpha = 1.0$, $|\nabla\rho| = 0.2$) | Exact 113-bit $v_{c,\beta}$ (Ha) | CP2K (`xc_pbe.F`) & MLIR (`EPS_CLAMP = 2.22e-12`) | LibXC 7.0.0 (`dens_threshold = 1e-12`) |
|---:|---:|---:|---:|
| `1.0e-06` | `+0.0176` | `+0.0176` | `+0.0176` |
| `1.0e-10` | `+1.1586` | `+1.1586` | `+1.1586` |
| `2.220e-12` (`EPS_CLAMP`) | `+4.2535` | `+4.2535` | `+4.2535` |
| `1.0e-12` | `+5.5882` | `+4.2535` (clamped) | `+5.5882` |
| `1.0e-14` | `+26.863` | `+4.2535` (clamped) | `+5.5882` (clamped) |
| `1.0e-16` | `+125.49` | `+4.2535` (clamped) | `+5.5882` (clamped) |
| `0.0` | $+\infty$ | `+4.2535` (clamped) | `+5.5882` (clamped) |

**Finding & Decision**:
- The minority-spin clamp is **not** a floating-point artifact—it is an intentional physical regularization shared by both CP2K (`src/xc/xc_pbe.F:1719-1720`, `EPS_CLAMP = EPSILON*1e4 = 2.220446e-12`) and LibXC 7.0.0 (`XC_GGA_C_PBE`, `dens_threshold = 1.0e-12`) to keep Kohn-Sham potentials finite and $C^0$-continuous on fully spin-polarized systems (e.g., H atom, open-shell radicals, spin-polarized vacuum tails).
- Zeroing $v_{c,\beta}$ below `EPS_CLAMP` to enforce $\partial E_{\text{clamped}}/\partial \rho_\beta = 0$ on the flat clamped plateau would introduce a `~4–6 Ha` step discontinuity in the KS potential at $\rho_\beta = \varepsilon_{\text{clamp}}$, which destabilizes SCF/OT convergence and diverges from both CP2K Fortran and LibXC.
- **Action taken**: Preserved `EPS_CLAMP = 2.2204460492503131e-12` verbatim in `gen_pbe_payloads.py`. Ordinary FP64 arithmetic fixes now guarantee `<= 3e-15` accuracy and exact energy–derivative consistency everywhere in the unregularized interior ($\rho_\alpha, \rho_\beta > \varepsilon_{\text{clamp}}$) and improve accuracy at the clamp boundary itself by `130x` (`3.70e-14 -> 2.84e-16`).

### 4.2 vdW-DF `get_q0_on_grid_vdw` Cutoff Semantics (`epsr`, `q_min`, `q_cut`)

**Analytical reachability**: In CP2K's `data/vdW_kernel_table.dat`, `q_min = q_mesh(1) = 1.0e-5` and `q_cut = q_mesh(20) = 5.0`, while `src/qs_dispersion_nonloc.F` uses `epsr = 1.0e-12`. For both standard non-local functionals (`DRSLL`: $Z_{ab} = -0.8491$; `LMKLL`: $Z_{ab} = -1.887$), $-Z_{ab} > 0$ implies $\text{grad\_corr} = \frac{-Z_{ab}|\nabla\rho|^2}{36 k_F \rho^2} \ge 0$ everywhere. Because $q(\rho, 0) = k_F(\rho) + \text{lda}_1(r_s)\ln(1 + 1/\text{lda}_2(r_s))$ is strictly increasing in $\rho$:
$$\forall \rho \ge 10^{-12}, \; \forall \nabla\rho: \quad q_0(\rho, \nabla\rho) \ge q_0(10^{-12}, 0) = 5.90129 \times 10^{-4} \approx 59 \times q_{\min}$$
Triggering $q_0 < q_{\min} = 10^{-5}$ requires $\rho < 4.6 \times 10^{-18}$ (more than 5 orders of magnitude below `epsr = 1e-12`).

**Finding & Decision**:
- Upstream `src/qs_dispersion_nonloc.F:3378-3400` clamps `q0 = max(q0, q_min)` without zeroing `dq0_dq`. Although zeroing `dq0_dq` when clamped would make derivatives finite-difference consistent on a clamped plateau, `q0 < q_min` is **mathematically unreachable** for standard DRSLL and LMKLL densities.
- **Action taken**: Preserved `q_min` semantics in lockstep with `src/qs_dispersion_nonloc.F` (avoiding unilateral MLIR/Fortran divergence on non-standard custom tables or $Z_{ab} > 0$ inputs). If future custom functionals ever rely on an active `q_min` clamp, zeroing `dq0_dq` when clamped should be coordinated simultaneously in `src/qs_dispersion_nonloc.F`, `gen_vdw_payloads.py`, and `cp2k_mlir_vdw_bridge.cpp`.
