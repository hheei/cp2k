# TRIC geometry and cell optimization

This plugin is a **C17 rewrite of the translation–rotation internal coordinate
(TRIC) optimizer**, with changes for CP2K. It combines fragment translations
and rotations with internal coordinates for motion within each fragment.
The implementation supports joint atomic and cell relaxation, limited-memory
BFGS and restoration of the accepted Quickstep state after rejected trials.

The method and reference implementation are:

- Lee-Ping Wang and Chenchen Song, [Geometry optimization made simple with
  translation and rotation coordinates](https://doi.org/10.1063/1.4952956),
  *J. Chem. Phys.* **144**, 214108 (2016).
- [geomeTRIC](https://github.com/leeping/geomeTRIC), used as a numerical
  reference. The [water dimer tests](tests/test_tric_golden.c) use reference
  values from version 1.1.1.

CP2K calls `libtric` directly, without a Python runtime. See the
[third-party notices](THIRD_PARTY.md) for data sources and the license
discrepancy relevant to redistribution of combined binaries.

## Build and test with CP2K

From the repository root, add the following options to the
[CP2K configuration](../../README.md#build-cp2k). Both are off by default
when building inside CP2K. The first enables the optimizer and the second
builds the unit and numerical reference tests.

```shell
cmake -S . -B build -DCP2K_USE_TRIC=ON -DTRIC_BUILD_TESTS=ON
cmake --build build --target cp2k-bin test_tric_unit test_tric_golden
ctest --test-dir build/plugins/tric --output-on-failure
```

Run the [water dimer regressions](../../tests/QS/regtest-tric) with
[cp2k-dev](../../docs/development/cp2k-dev.md). `quick` runs the first input;
`check` runs both dense BFGS cluster encodings and the default L-BFGS case.
Both levels also run the CTest cases.

```shell
tools/cp2k-dev test tric --level quick
tools/cp2k-dev test tric --level check
```

## Select the optimizer

Choose `OPTIMIZER TRIC` under `MOTION / GEO_OPT` or `MOTION / CELL_OPT`.
CP2K evaluates energies, forces and stresses with its normal MPI communicator.
Its source rank holds the optimizer state. The C library uses atomic units
and links against CP2K's BLAS and LAPACK.

For a water dimer with the atoms of each molecule listed consecutively,
define one group per molecule:

```text
&MOTION
  &GEO_OPT
    OPTIMIZER TRIC
    &TRIC
      &CLUSTER
        LIST 1..3
        LIST 4..6
      &END CLUSTER
    &END TRIC
  &END GEO_OPT
&END MOTION
```

Each `LIST` defines one group of 1-based atom indices. Group IDs start
at one in input order. For six atoms, the example is equivalent to
`IDS 1 1 1 2 2 2` in the same `&CLUSTER` section. Use either `LIST` or
`IDS` in a single section. Bond detection assigns ungrouped atoms (ID zero)
to fragments. Omit `&CLUSTER` for automatic fragment detection.

`MAX_ITER` counts accepted geometry steps. `TRIC / MAX_EVALUATIONS`
also counts the initial evaluation and rejected trials. Fixed-cell
optimization adapts its Cartesian trust radius and can reject trial
steps based on the energy. Variable-cell optimization uses joint BFGS
with a fixed internal-coordinate step limit and a separate 0.005 strain
limit. CP2K defaults to `HESSIAN_MODE LBFGS` for both fixed and variable
cells. Set `HESSIAN_MODE DENSE` to use dense BFGS. Geometry restarts
initialize fresh optimizer history from the stored structure.

## Quickstep state and output

For [supported Quickstep calculations](../../docs/technologies/tric.md),
rejecting a trial restores the accepted geometry, orbitals and SCF history.
For single-state constrained DFT in `GEO_OPT`, this also restores the constraint
and optimizer state. `CELL_OPT` with constrained DFT is unsupported.

For direct Quickstep calculations, `E_DENSITY_CUBE` and `V_HARTREE_CUBE`
use the native CP2K print keys and MPI-IO. In each cube section, configure
`ADD_LAST NUMERIC` and `&EACH / GEO_OPT 0` for final-only output, or use
`GEO_OPT 1` for every accepted geometry. Use `CELL_OPT` instead of
`GEO_OPT` for cell relaxation. `STRIDE` controls the sampling of the
stored grid. If the last trial is rejected, CP2K can write final cubes from
the restored accepted state without an additional SCF evaluation.

## Standalone build

```sh
cmake -S plugins/tric -B build-tric -DTRIC_BUILD_SHARED=ON
cmake --build build-tric
ctest --test-dir build-tric --output-on-failure
cmake --install build-tric --prefix /path/to/install
```

The standalone build uses C17 and LAPACK with BLAS. It installs `libtric`
and `tric.h`. `TRIC_BLAS_ILP64=ON` selects a BLAS/LAPACK with 64-bit integer
arguments.
