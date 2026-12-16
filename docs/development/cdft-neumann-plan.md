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
