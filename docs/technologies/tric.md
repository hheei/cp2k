# TRIC optimizer

`CP2K_USE_TRIC=ON` builds the C17 translation-rotation internal-coordinate
optimizer in `plugins/tric`. Select `OPTIMIZER TRIC` in `MOTION / GEO_OPT`
or `MOTION / CELL_OPT`. The default build leaves this feature disabled.
The optimizer uses the configured CP2K BLAS/LAPACK and atomic units.
Only the source rank holds optimizer history; all ranks evaluate forces.

One optional `TRIC / CLUSTER` section accepts either repeated `LIST`
entries or a single `IDS` entry. Each `LIST` defines one group, numbered
from one in input order. Unlisted atoms have ID zero. `IDS` supplies one
nonnegative ID per atom.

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

This grouping is equivalent to `IDS 0 1 1 0 2 2` for six atoms.
Omitting the section selects zero for every atom. Bond detection then
determines the ungrouped atoms' fragments.

Fixed-cell steps use energy-based acceptance and a Cartesian trust
radius. Joint cell/atom steps use a fixed internal-coordinate norm cap,
an independent strain cap, and BFGS history. Standard CP2K convergence
criteria, fixed-atom constraints, cell restrictions, trajectory, and
geometry restart files remain host-managed. Optimizer history starts
fresh on a geometry restart.

For supported direct Quickstep calculations, each MPI rank stores its
local portion of the accepted electronic state in memory. Accepting a
step updates that state. Rejecting a step restores the geometry, orbitals,
and SCF extrapolation history. For a rejected cell change, Quickstep
rebuilds its plane-wave environment for the accepted cell before restoring
any density and Hartree grids required for output.

Density and Hartree cubes and wavefunction restart files are written from
accepted steps using the native CP2K print keys. For final-only cubes, set
`ADD_LAST NUMERIC` and `EACH / GEO_OPT 0`, or use `CELL_OPT 0` for cell
optimization. If the final trial is rejected, CP2K can write the restored
accepted state without an extra SCF evaluation. Unsupported direct
Quickstep configurations, such as k-point, GAPW, and LS_SCF calculations,
produce an input diagnostic. MIXED/QMMM sub-environments use their
existing electronic-state and output behavior.

## Standalone library

The same directory builds independently with CMake. `TRIC_BUILD_SHARED`
selects a shared library instead of the default static library.
`TRIC_BUILD_TESTS` enables unit and numerical-reference tests and defaults
to enabled for standalone builds. `TRIC_BLAS_ILP64` selects 64-bit
BLAS/LAPACK integers; embedded builds follow `CP2K_BLAS_INTERFACE`.

See `plugins/tric/README.md` for installation commands and
`plugins/tric/THIRD_PARTY.md` for reference-source notices.
