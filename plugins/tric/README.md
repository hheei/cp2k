# TRIC geometry optimization

Build CP2K with `-DCP2K_USE_TRIC=ON` and choose `OPTIMIZER TRIC` under
`MOTION / GEO_OPT` or `MOTION / CELL_OPT`. CP2K evaluates energies, forces
and stresses with its normal MPI communicator. Its source rank holds the
optimizer state. The C library uses atomic units and links against CP2K's
BLAS and LAPACK.

```text
&MOTION
  &GEO_OPT
    OPTIMIZER TRIC
    &TRIC
      &CLUSTER
        LIST 2..3
        LIST 5..6
      &END CLUSTER
    &END TRIC
  &END GEO_OPT
&END MOTION
```

Each `LIST` defines one group of 1-based atom indices. Group IDs start
at one in input order. For six atoms, the example is equivalent to
`IDS 0 1 1 0 2 2` in the same `&CLUSTER` section. Use either `LIST` or
`IDS` in a single section. The default ID is zero for every atom.

`MAX_ITER` counts accepted geometry steps. `TRIC / MAX_EVALUATIONS`
also counts the initial evaluation and rejected trials. Fixed-cell
optimization adapts its Cartesian trust radius and can reject trial
steps based on the energy. Variable-cell optimization uses joint BFGS
with a fixed internal-coordinate step limit and a separate 0.005 strain
limit. CP2K defaults to `HESSIAN_MODE LBFGS` for both fixed and variable
cells. Set `HESSIAN_MODE DENSE` to use dense BFGS. Geometry restarts
initialize fresh optimizer history from the stored structure.

## Quickstep cube output

For direct Quickstep calculations, `E_DENSITY_CUBE` and `V_HARTREE_CUBE`
use the native CP2K print keys and MPI-IO. In each cube section, configure
`ADD_LAST NUMERIC` and `&EACH / GEO_OPT 0` for final-only output, or use
`GEO_OPT 1` for every accepted geometry. Use `CELL_OPT` instead of
`GEO_OPT` for cell relaxation. `STRIDE` controls the sampling of the
stored grid. The final accepted SCF supplies the cube data. If a rejected
trial overwrites that grid before termination, CP2K restores the
geometry and skips the final cubes.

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
