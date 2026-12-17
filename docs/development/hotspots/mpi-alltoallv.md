# FFT and grid communication: `MPI_Alltoallv`

**Open — synchronized collective duration and arrival skew are both material.**
Treat MPI implementation selection, data movement and waiting as separate
questions. Time under `MPI_Alltoallv` includes more than network transfers.

## Two-node `perf1` and `diagb2`: distinguish waiting from exchange

With `fefa3a3` and 64 ranks, the `perf1` rank-0 LBR call graph attributed
24.77% of C2 and 21.62% of Z1 sampled user cycles to `PMPI_Alltoallv`
**including callees**. In a separate run, a PMPI wrapper inserted a barrier
on the same communicator before each collective. The table gives rank means
of accumulated durations, not percentages of the `perf1` run.

| Case | Fixed OT steps | Barrier (s) | Following collective (s) | Logical inter-node sends (GB) |
| --- | ---: | ---: | ---: | ---: |
| C2 | 30 | 2.671 | 7.831 | 137.9 |
| Z1 | 10 | 1.616 | 4.459 | 95.3 |

The barrier changes overlap and queueing. Even after synchronization, the
collective includes local copies, algorithm selection and protocol overhead.
For C2, `rs_gather_matrices` alone accounts for 0.830 s of the barrier
time but only 0.100 s of the synchronized exchange. See the
[per-caller breakdown and reproduction settings](../cupc-ileqm-scaling.md#pmpi-mpi_alltoallv-skew-and-logical-traffic-probe).

## Clean 64-rank control

In an [interleaved default / preset 6 comparison](../cupc-ileqm-scaling.md#interleaved-i_mpi_adjust_alltoallv6-confirmation-abba)
without instrumentation, mean CP2K rank maxima fell from 44.355 to 43.134 s
for C2 and 27.074 to 26.658 s for Z1. Maximum force differences were
`1e-11` and `1e-14` Ha/bohr, respectively. Keep this as a site-specific
control, not a global default. Any future replacement must include packing,
synchronization and unpacking in its comparison with native MPI.
