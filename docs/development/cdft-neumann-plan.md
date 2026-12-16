# CDFT and Neumann solver refactoring

Start from `dev` at `506871d`. Keep the CP2K Fortran drivers for input, SCF,
MPI orchestration, restart and output. Split computational work where the data
ownership or numerical contract changes. Use strict FP and a thin C ABI for
the C++20 kernels. Avoid switches that preserve obsolete numerical behaviour.

## Integration order

1. **R1 — Resource ownership and redundant paths.** Store dimensionless CDFT
   weights throughout a step. Apply the volume element once at integration and
   KS assembly. Centralize grid allocation and release, including sparse charge
   storage. Preserve constraint definitions across Mixed CDFT transfers and
   rebuild method-specific state where needed. Check serial and parallel
   transfers, repeated instances, optional charges and Hirshfeld forces.
   Retire the four-channel vdW path and its option. Keep paired transforms
   and single-channel tails or memory fallback. Check surface dipole indexing
   at both ends of the cell.
2. **R2 — Shared computation.** Share Becke geometry, active points, pair
   products and normalization across weight, charge and force consumers.
   Separate sparse storage and ABI translation from computation. Cover skew
   cells and stored gradients before retiring equivalent Fortran loops in QS
   and Mixed CDFT. Eliminate redundant pair initialization, spin conventions
   and duplicate Hirshfeld grid operations. Keep changes in numerical
   behaviour separately reviewable.
3. **R3 — Becke physics.** Use the same definition of valid support for
   values and derivatives. Reproduce the three-atom case below, examine
   cutoff continuity and check partition sums. Apply `CELL%perd` to
   coordinates, point distances and atom pairs, independently of the Poisson
   solver. Test XY and XYZ, translation, nonperiodic Z faces and odd grids.
4. **R4 — Neumann Z.** Select the backend collectively at Poisson setup and
   retain the physical boundary condition. Use a cell-centred DCT-II/III pair
   on `nz` samples with round-trip scale `2*nz`. Derive the source and
   potential positions, mode eigenvalues, quadrature, constraint adjoint,
   gauge and charged-system compatibility together. Remove old endpoint
   compensation from this path. Keep plans alive through use and isolate
   mutable workspace. Verify analytic modes, zero mode, residuals, energy
   derivatives, grid refinement, output and MPI layouts before revising any
   regression reference.

## Independent Becke check

Use a box of side 12, a single sample at physical coordinates `(5,5,5)`,
atoms at `(7,5,5)`, `(5,7,5)`, `(5-s,5-s,5)`, radii `(3,3,0.1)`, unit
density and volume, no radius adjustment and the first atom as the group.
The original centred grid ABI places the sample at `(-1,-1,-1)`. Perturb
the first atom in X by `1e-4`, `1e-5` and `1e-6`. At `s=0.11` the original
weight derivative by differences was zero while the force kernel returned
`-1.527136879`. At `s=0.13` both gave approximately `-1.513914`. Compare
each derivative on a fixed side of a cutoff. Check crossing behaviour
separately. This synthetic case does not quantify the effect on CuPc.

## Parallel work and acceptance

At most three workers share the checkout. Assign disjoint files for Becke
kernels, vdW and PW/Poisson. The integrator owns the Fortran CDFT drivers,
shared manifests, the main build and end-to-end tests. Use separate local
scratch for focused tests. Keep structural changes, physics changes and
reference updates in distinct reviewable diffs.

Run the affected sanitizer tests and the CP2K build. Compare CDFT,
Hirshfeld, Mixed CDFT, vdW, XC, surface dipole and implicit Poisson tests
against the same build settings. Record failures individually. The prior
`eaaaf7e` screen reported 119 correct, 7 failed and zero wrong out of 126.
Compare the failing inputs with the starting revision before attributing them.

Run the 201-atom charged CuPc+ice cases C1/C1b/C1c, C2/C2b/C2c and
Z1/Z1b/Z3 serially at 8 MPI ranks × 2 OpenMP threads. Track energies,
forces, printed charges, convergence, wall time and peak memory using
consistent metrics. Report any intentional changes with their independent
checks. A single timing difference below one percent is insufficient to
justify a separate implementation.

## Integration checks

The production changes through `ff45366` remove 4,379 net lines from `src/`
relative to `506871d` (3,550 insertions and 7,929 deletions in 33 files).
The CDFT input, SCF and MPI drivers remain in Fortran.
`qs_cdft_becke.F` packs grid blocks for the same C++20 kernel in QS and Mixed.
`IN_MEMORY` controls derivative storage. The atomic population cache can fall
back to streaming independently on each rank. Density integration, KS assembly
and the ET matrix each apply their own volume factor once.

### Becke support and cost

Weights, charges and gradients now use the same support test:
`abs(sum(P)) > 1e-6`. At `s=0.11` in the three-atom check above, the weight
and its derivative both vanish. `CELL%perd` controls wrapping for atom
positions, sample distances and pair vectors. Tests include nonperiodic Z
faces, translations, skew cells and odd grids.

The first shared implementation raised C1 from 91.920 to 115.230 s, including
an increase from 1.377 to 8.689 s in `cdft_constraint_force`. In `ff45366`
the orthogonal path rejects empty lines and tiles before evaluating eight
adjacent X samples at a time. Rejecting an atom's numerator never removes it
as a competitor in another atom's product. The derivative contracts each
pair directly into the two endpoint gradients using the normalized factor
`(c_gi - W_g) * P_i / sum(P)`. This avoids three atom-by-atom Jacobian
matrices per point. C1 returned to 91.439 s, including 1.273 s for the force.
The final Becke kernel passed both optimized and ASan/UBSan tests with one
and two threads, including the finite-difference and support checks.

### Mixed and Hirshfeld

- Each helper in a Mixed calculation receives work from a single owner. Excess
  slices remain local. The producer applies the confinement mask, then returns
  the weights and gradients. Different XY blocks can cover different Z intervals.
  The receiving rank initializes the full gradient array to zero before filling
  those intervals. This fixes nonfinite forces that were invisible in the total
  energy at eight ranks.
- `QS/regtest-cdft-3` passed all 17 checks on eight MPI ranks with one thread
  per rank. The largest printed Cartesian force difference between serial,
  parallel and load-balanced builds was `1.884e-15` Ha/bohr across both HeH
  states. At two ranks and two threads the maximum was `1.697e-15` Ha/bohr.
  A separate `ENERGY_FORCE` run with repeated atom indices and cancelling
  coefficients matched the serial forces to eight decimal places. Streaming
  and stored gradients agreed to the same precision.
- For the Hirshfeld HeH coupling inputs 1 and 8, changing `RUN_TYPE` to
  `ENERGY_FORCE` and printing the Mixed forces gave the same Cartesian forces
  to eight decimal places with `NGROUPS 1` and `2`. In a two-group HeH density
  dump with one atom per group, each numerator cube matched its atomic cube at
  every printed point. All group numerators are ready before printing.

To check both state force tables after a run, use the test directory created
by the launcher. The force check also rejects missing rows and NaNs.

```sh
cp2k-dev test --no-build --no-cache --ranks 8 --threads 1 --maxtasks 8 \
  --no-keepalive --workbasedir "$PWD/tmp/mixed8" QS/regtest-cdft-3
python3 tools/hpc_tests/check_mixed_cdft.py tmp/mixed8/TEST-*/QS/regtest-cdft-3
```

### Poisson, surface dipole and vdW

- For `Ar_neumann_z_periodic_xy.inp` with the dielectric section removed,
  `ENERGY_FORCE` and a unit-stride Hartree cube, 1, 2 and 4 MPI ranks gave
  identical printed cubes and energies within `4e-15` Ha. The timer confirmed
  the native Z transform. See [Neumann Z](neumann-z.md) for the mathematical
  checks, including the charged mixed-boundary problem.
- In `run-corr_dipm-RKS.inp`, translate the four atoms by 6 Å in Z to put the
  boundary in vacuum. `SURF_DIP_POS` values 0, 28.649999 and 28.650 Å selected
  the wrapped plane and gave energies within `1.11e-11` Ha.
- `CP2K_VDW_PERSIST_WS=0` passed 16/16 tests in `QS/regtest-dft-vdw-corr-3`.
  The default uses paired channels when space is available, plus a single
  channel for an odd tail. The retired batch parameter has no effect.

### Regression baseline

`cp2k-dev build -j 8 --target cp2k.psmp` linked the Release executable.
The 12 standalone ASan/UBSan suites passed with the shared Becke API. The
58 CLI tests passed with `TMPDIR` inside the checkout after fixing nested
variant discovery in `8ff2835`.

For the 2 MPI × 2 OpenMP comparison, 24 of 26 requested directories were
eligible. `regtest-dft-vdw-corr-2` requires Libint and `regtest-dft-vdw-corr-4`
requires libdftd4. Both `506871d` and the final code had 166 correct results,
24 CDFT convergence aborts and zero wrong results out of 190 checks. The
input and matcher names agreed individually. All 24 aborts reached the
same convergence check in `cdft_scf`, introduced in `9b60877`.

| QS directory | Inputs that reached the convergence check without converging |
| --- | --- |
| `regtest-cdft-1` | `water-cdft-9` |
| `regtest-cdft-2` | `HeH-cdft-` 1, 3, 5, 6, 7, 8 |
| `regtest-cdft-4-1` | `HeH-cdft-` broyden-bt1, broyden-bt1explicit, broyden-bt2, secant |
| `regtest-cdft-4-2` | `HeH-cdft-newton-` fd1backward, fd1backward-restjacobian, fd1central, fd2, ls-fd2backward |
| `regtest-cdft-diag` | `He2-cdft-alphabeta-diag-` 3, md-1, md-2, md-3, md-4 |
| `regtest-cdft-hirshfeld` | `HeH-cdft-` 1, 2, 3 |

For a separate diagnostic, copies of these six directories used
`SCF/IGNORE_CONVERGENCE_FAILURE TRUE` to let the original matchers see
outputs after the iteration cap. All 59 checks matched the original
references. This verifies the values at the prescribed step counts.
The regular suite retains its original convergence checks and inputs.

## Charged CuPc+ice performance

Compare the archived `eaaaf7e` timings with `ff45366` on an AMD Ryzen 9
9950X. Run the nine 201-atom, charge +1 inputs sequentially, once per case,
with 8 MPI ranks × 2 OpenMP threads, `--bind-to core --map-by slot:PE=2`,
`OMP_PLACES=cores`, `OMP_PROC_BIND=close` and `OPENBLAS_NUM_THREADS=1`.
Time is the maximum rank `CP2K` **TOTAL TIME** in seconds. RSS is the sum
of per-rank peak OS RSS in GiB; individual peaks need not be simultaneous.
Energy differences are absolute in Ha; force differences are the largest
absolute Cartesian component differences in Ha/bohr over 201 atoms.

- C1 (Becke) and C2 (Hirshfeld) use `MIXED_PERIODIC` at 350 Ry with forces
  and atomic CDFT populations. Suffix `b` omits those populations and `c`
  requests energy only.
- Z1 and Z1b use vacuum `MIXED` with `NEUMANN_DIRECTIONS Z` at 600 and
  450 Ry, respectively. Z3 uses periodic electrostatics with the surface
  dipole correction at 600 Ry.
- The C and Z cases ran 30 and 10 inner SCF steps respectively, matching
  the baseline. All nine inputs set `IGNORE_CONVERGENCE_FAILURE` and
  reached the iteration limit. The comparison measures fixed work and
  numerical differences at that limit, not converged energies or forces.

| Case | Baseline s | Final s | Change | Baseline GiB | Final GiB | Abs ΔE | Max abs ΔF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 91.920 | 91.439 | -0.5% | 14.764 | 14.760 | 2.274e-13 | 1.000e-13 |
| C1b | 91.223 | 91.099 | -0.1% | 14.517 | 14.511 | 2.274e-13 | 1.000e-13 |
| C1c | 87.426 | 87.789 | +0.4% | 14.450 | 14.439 | 6.821e-13 | — |
| C2 | 93.271 | 94.043 | +0.8% | 15.439 | 15.433 | 2.274e-13 | 1.000e-11 |
| C2b | 90.726 | 89.728 | -1.1% | 15.450 | 15.427 | 4.547e-13 | 1.000e-12 |
| C2c | 87.363 | 87.017 | -0.4% | 15.249 | 15.233 | 0.000e+00 | — |
| Z1 | 60.358 | 61.031 | +1.1% | 24.652 | 24.756 | 1.124e-06 | 2.481e-07 |
| Z1b | 43.133 | 42.675 | -1.1% | 17.883 | 17.877 | 1.313e-06 | 2.911e-07 |
| Z3 | 59.363 | 59.644 | +0.5% | 24.726 | 24.701 | 4.547e-13 | 1.000e-12 |

All nine final runs used the same `libcp2k.so` (SHA-256
`e034d8b1aa6b41912a0c0f5dfcd9d932e733044899928ee3ed2d06ab6fe1da10`).
Total time changed from 704.783 to 704.465 s (−0.045%). This single pass
shows comparable performance. Both C1 and C2 matched all 57 printed net
charges and spins against the baseline. Turning population output off left
the printed energy unchanged in both cases.

The Z1 and Z1b differences reflect the change from a duplicated endpoint to
the [cell-centred Neumann discretization](neumann-z.md). They exceed roundoff.
The independent reflected-FFT comparison, energy derivative and charged
constraint tests check the new operator separately from the old timings.

### Where time remains

In C1, nonlocal vdW took 37.456 of 91.439 s (41%). Grid collocation and
integration took 9.033 and 7.493 s, versus 1.273 and 0.998 s for CDFT force
and integration. Inspect vdW transforms and data movement first. The
14.347 s in `mp_alltoall_z11v` overlap higher-level timers and must not be
added to them. Within CDFT, investigate reuse of Hirshfeld populations:
`cdft_constraint_integrate` took 4.246 s with atomic output (C2) and 0.321 s
without it (C2b), while the force took just 0.136 and 0.135 s.
