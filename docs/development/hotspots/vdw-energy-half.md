# Reciprocal-space work distribution: `vdW_energy_half`

**Open — a rank imbalance is measured; its cause has not been isolated.**
This is the enclosing [Fortran routine](../../../src/qs_dispersion_nonloc.F#L2882-L2921),
not the inner [`vdw_contract<4>`](vdw-contract-4.md) instruction profile.

## Two-node `perf1`: compare edge and central ranks

The [64-rank profiles](../cupc-ileqm-scaling.md#representative-rank-hardware-counters-and-lbr-callgraphs)
used `fefa3a3`, automatic PW slabs and one thread per rank. Each percentage
is the inclusive `vdw_energy_half_` share of **that rank's** sampled user
cycles. The final column gives CP2K timer seconds over all ranks.

| Case | Rank 0 | Rank 31 | Rank 32 | Rank 63 | Mean / max (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2, 30 OT | 3.21% | 1.84% | 1.89% | 3.76% | 1.17 / 1.65 |
| Z1, 10 OT | 4.47% | 2.74% | 2.94% | 5.44% | 1.01 / 1.42 |

Both edge ranks show higher shares than the two central ranks. Four profiles
cannot establish the shape across all 64 ranks. To test whether the difference
comes from the amount of work or the cost per point, compare the number of
contraction points per rank with each rank's elapsed time, keeping the ray
mapping unchanged.
