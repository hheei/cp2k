# Diagnostic Scientific Models Index

Curated index of small, fast, version-controlled CP2K inputs already present in `tests/` and `benchmarks/` (zero duplicated geometry or basis files). Use these models to isolate numerical accuracy, fallback paths, preconditioner conditioning, and boundary conditions before running larger production benchmarks.

Each invocation with `tools/cp2k-dev run` automatically records `provenance.json` in worktree-local `tmp/runs/`. Add `--env CP2K_HPC_DIAG=1` to inspect subsystem dispatch, fallback rates, and workspace peak memory.

## Curated Models

| Diagnostic Regime | Repository Input | Primary Physics & Subsystems Exercised | Quick Invocation |
| --- | --- | --- | --- |
| **Single H₂O** | [H2O.inp](../../tests/QS/regtest-ot-1/H2O.inp) | Basic energy, forces, NVE MD, GPW SCF baseline | `tools/cp2k-dev run tests/QS/regtest-ot-1/H2O.inp --ranks 2 --env CP2K_HPC_DIAG=1` |
| **Small periodic water box** | [H2O-32.inp](../../benchmarks/QS/H2O-32.inp) | Periodic 32 H₂O box, OT DIIS, GPW Grid, PW/FFT | `tools/cp2k-dev run benchmarks/QS/H2O-32.inp --ranks 4 --env CP2K_HPC_DIAG=1` |
| **Nonlocal vdW (DRSLL)** | [argon-vdW-DF1.inp](../../tests/QS/regtest-dft-vdw-corr-2/argon-vdW-DF1.inp) · [vdw-quick.inp](inputs/vdw-quick.inp) | Nonlocal vdW-DF1 / optB86b-vdW correlation, `vdw_q0`, Half-Z ray FFT | `tools/cp2k-dev run tests/QS/regtest-dft-vdw-corr-2/argon-vdW-DF1.inp --ranks 2 --env CP2K_HPC_DIAG=1` |
| **Open-shell / UKS (LSD PBE)** | [He_PBE.inp](../../tests/QS/regtest-gpw-1/He_PBE.inp) · [NO2_lsd.inp](../../tests/QS/regtest-gpw-1/NO2_lsd.inp) | Spin-polarized PBE UKS (`xc_pbe_lsd_d1`), doublet open-shell density | `tools/cp2k-dev run tests/QS/regtest-gpw-1/He_PBE.inp --ranks 2 --env CP2K_HPC_DIAG=1` |
| **OT preconditioner & small-gap stability** | [H2O-inverse_up.inp](../../tests/QS/regtest-ot-1/H2O-inverse_up.inp) · [Al_fermi.inp](../../tests/QS/regtest-ot-2/Al_fermi.inp) | `INVERSE_UPDATE` Schulz/Cholesky preconditioner sensitivity; metallic Fermi smearing baseline | `tools/cp2k-dev run tests/QS/regtest-ot-1/H2O-inverse_up.inp --ranks 2 --env CP2K_HPC_DIAG=1` |
| **High angular momentum basis** | [H2O-32.inp](../../benchmarks/QS/H2O-32.inp) (`QZV3P-GTH`) | $f$-function basis shells exercising Grid collocate $l_p > 5$ fallback & high-$L$ Core PP | `tools/cp2k-dev run benchmarks/QS/H2O-32.inp --ranks 4 --env CP2K_HPC_DIAG=1` |
| **Non-orthorhombic / triclinic cell** | [graphite.inp](../../tests/QS/regtest-nonortho/graphite.inp) · [H2O-32_nonortho.inp](../../benchmarks/QS/H2O-32_nonortho.inp) | Non-orthorhombic PW/Grid boundary conditions and automatic Grid fallback | `tools/cp2k-dev run tests/QS/regtest-nonortho/graphite.inp --ranks 2 --env CP2K_HPC_DIAG=1` |
| **Charged insulator / electrostatics** | [H+solv1.inp](../../tests/QS/regtest-gpw-3/H+solv1.inp) · [H+.inp](../../tests/QS/regtest-gpw-3/H+.inp) | `CHARGE +1` solvated ion, `MULTIPOLE` / `MT` Poisson electrostatics & force-debug | `tools/cp2k-dev run tests/QS/regtest-gpw-3/H+solv1.inp --ranks 2 --env CP2K_HPC_DIAG=1` |

## Diagnostics & Stage/Fallback Debug Controls

Active runtime controls for diagnostics, memory residency, and localized stage/fallback debugging:

- **Diagnostics**: `CP2K_HPC_DIAG=1` (dispatch/fallback report), `CP2K_HPC_MEM_STATS=1` (workspace & OS RSS report).
- **Memory / Algorithm**: `CP2K_VDW_PERSIST_WS=0|1` (default `1`, persistent workspace + auto-`2ch` capability; `0` = non-persistent `1ch` fallback), `CP2K_VDW_PERSIST_THETAS=0|1` (default `1`), `CP2K_HPC_OT_DM=0|1` (default `1`).
- **Stage / Fallback Debug Controls**: `CP2K_HPC_GRID=0..7` (stage bitmask), `CP2K_HPC_CDFT_BECKE=0|1`.

```shell
# Baseline fallback check on selective debuggable stages
tools/cp2k-dev run <input.inp> --ranks 2 \
  --env CP2K_HPC_GRID=0 --env CP2K_HPC_OT_DM=0 --env CP2K_HPC_CDFT_BECKE=0

# Accelerated with runtime dispatch, fallback, and workspace memory report
tools/cp2k-dev run <input.inp> --ranks 2 --env CP2K_HPC_DIAG=1 --env CP2K_HPC_MEM_STATS=1
```
