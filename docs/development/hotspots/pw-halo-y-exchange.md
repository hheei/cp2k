# PW→RS: direct Y halo exchange with `MPI_Type_vector`

**Reject the direct receive variant.** At 64 ranks the C2 PW→RS timer fell
0.188 s, mostly on grid level 1. The whole-job difference (0.518 s) was
smaller than the same-build spreads (0.815 and 1.295 s), and average peak
RSS rose 14.66 MiB/rank. Keep the [C++ box kernels](pw-pack-3d-box.md).

## C2 fixed work: 30 OT steps

On [ileqm](../cupc-ileqm-scaling.md#reproduction-environment-and-launch),
both variants used two nodes × 32 ranks, one thread per rank, `block:block`,
`shm:ofi`, input `d94ca0ed…` and `cp2k.psmp` `1f6f6293…`. Runs alternated
A1, B1, B2, A2 without `perf` or `LD_PRELOAD`. Memory statistics and CP2K
hardware diagnostics were enabled.

* **A, `RES_NEW`** (`316d199b…`): explicit pack and unpack after the halo
  fix, before the FFTW alignment change.
* **B, `RES_YDIR`** (`d345a881…`): same objects except for an isolated
  `ifx 2026.2` rebuild of [the PW→RS routine](../../../src/pw/realspace_grid_types.F#L1967-L2370).
  Only `idir=2` used direct nonblocking MPI on `rs%r`. The reverse transfer
  must accumulate contributions and was unchanged.

| Metric (`incl_max` unless noted) | `A1_RES_NEW` | `B1_RES_YDIR` | `B2_RES_YDIR` | `A2_RES_NEW` | `A` mean | `B` mean | Delta `(B - A)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CP2K` total wall `incl_max` (`s`) | `41.642` | `42.179` | `40.884` | `42.457` | `42.050` | `41.532` | `-0.518 s` (`-1.23%`) |
| `CP2K` total wall `incl_avg` (`s`) | `41.638` | `42.172` | `40.879` | `42.453` | `42.046` | `41.525` | `-0.520 s` (`-1.24%`) |
| `transfer_pw2rs` (`313` calls) `incl_max` (`s`) | `2.701` | `2.451` | `2.521` | `2.647` | `2.674` | `2.486` | **`-0.188 s` (`-7.03%`)** |
| `transfer_pw2rs` (`313` calls) `incl_avg` (`s`) | `2.693` | `2.444` | `2.513` | `2.639` | `2.666` | `2.478` | **`-0.188 s` (`-7.03%`)** |
| `transfer_pw2rs_180` (L1, `65` calls) `incl_max` (`s`) | `1.504` | `1.325` | `1.339` | `1.494` | `1.499` | `1.332` | **`-0.167 s` (`-11.14%`)** |
| `transfer_pw2rs_180` (L1, `65` calls) `incl_avg` (`s`) | `1.474` | `1.301` | `1.306` | `1.466` | `1.470` | `1.304` | **`-0.166 s` (`-11.33%`)** |
| `transfer_pw2rs_60` (L2, `62` calls) `incl_max` (`s`) | `0.798` | `0.773` | `0.793` | `0.783` | `0.790` | `0.783` | `-0.007 s` (`-0.95%`) |
| `transfer_pw2rs_60` (L2, `62` calls) `incl_avg` (`s`) | `0.724` | `0.679` | `0.699` | `0.702` | `0.713` | `0.689` | `-0.024 s` (`-3.37%`) |
| `transfer_rs2pw` (control, `313` calls) `incl_max` (`s`) | `3.381` | `3.517` | `3.450` | `3.762` | `3.571` | `3.484` | `-0.088 s` (`-2.46%`) |
| `All ranks (64) OS RSS pk` avg / max (`MiB`) | `928.56 / 957.60` | `943.98 / 975.24` | `943.16 / 971.54` | `929.25 / 957.79` | `928.91 / 957.70` | `943.57 / 973.39` | **`+14.66 / +15.70 MiB`** |

Compare **inclusive** timers: B bypassed 508 calls each to `mp_waitany`,
`mp_isend_dm3` and `mp_irecv_dm3` by using MPI directly. The same transfers
therefore appeared in the parent timer instead of the wrappers. The counter
difference is not a reduction in message count.

Across all six pairs, the printed total energy (`−1147.091367848348909 Ha`),
30 OT energies, constraint strengths and 31 CDFT atomic tables matched.
Maximum differences were `1e-11 Ha/bohr` across 603 force components and
`3e-12` across 34 constraints. Outputs: `tmp/phase2c/affinity/pw-halo-y-real/`.

## Why level 2 gained less

A separate two-step diagnostic counted remote neighbors. Level 1 retained
identity placement, so all Y neighbors were local. `rs_grid_reorder_ranks`
permuted level 2: 30/64 neighbors per direction were remote at distance one,
32/64 at distance two (48.4% overall). Levels 3–5 were replicated.
All boxes were nonempty and symmetric. The variant's support for empty and
asymmetric boxes was not exercised. `ifx` also emitted warning #8101 about
`ASYNCHRONOUS` argument association for the four `mpi_f08` calls.

## Synthetic comparison

After X exchange, a Y box includes both X halos. Each XY block is contiguous;
blocks are separated by one local XY plane along Z. Bounds are zero-based,
half-open. The scratch column measures the four Y buffers only: the descriptor
still needs scratch for other axes and the reverse direction.

| Level (30 OT steps) | Global `npts`, `border` | Local `rs%r` `(nx, ny, nz)` (`MiB`) | `Z`-stride (`B`) | `n_shifts` | `send_dn` / `send_up` `y` | `recv_dn` / `recv_up` `y` | `by` | `blocklen` (`B` / `dbl`) | Box (`MiB`) | `halo_scratch` `idir=2` peak (`MiB`) |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| L1 (`65` calls) | `216 × 216 × 360`, `29` | `85 × 85 × 360` (`19.844`) | `57,800` | `1` | `[29,56)` / `[29,56)` | `[56,83)` / `[2,29)` | `27` | `18,360` / `2,295` | `6.303` | `25.214` |
| L1 (`65` calls) | `216 × 216 × 360`, `29` | `85 × 85 × 360` (`19.844`) | `57,800` | `2` | `[29,31)` / `[54,56)` | `[83,85)` / `[0,2)` | `2` | `1,360` / `170` | `0.467` | (shared) |
| L2 (`62` calls) | `120 × 120 × 200`, `30` | `75 × 75 × 200` (`8.583`) | `45,000` | `1` | `[30,45)` / `[30,45)` | `[45,60)` / `[15,30)` | `15` | `9,000` / `1,125` | `1.717` | `6.866` |
| L2 (`62` calls) | `120 × 120 × 200`, `30` | `75 × 75 × 200` (`8.583`) | `45,000` | `2` | `[30,45)` / `[30,45)` | `[60,75)` / `[0,15)` | `15` | `9,000` / `1,125` | `1.717` | (shared) |

The isolated C++ harness used `icpx 2026.2 -O3 -xHOST -fp-model=precise`,
Intel MPI 2021.19 and the same 64-rank placement. A packed rows into scratch
and unpacked on completion. B precommitted `MPI_Type_vector(nz, nx * by,
nx * ny, MPI_DOUBLE, &type)` and used `MPI_Waitall`. Median maximum-rank
setup over 100 repetitions was 0.22 µs for two L1 types and 0.10 µs for
one L2 type. All 48 timed blocks matched an independent triple loop bitwise;
receive guards, interiors and post-wait send reuse checks passed.

Identity mapping kept Y local. The synthetic interleaved mapping sent virtual
rank `v` to `(v % 2) * 32 + v / 2`, forcing distance-one messages off node.
Six pairs per mapping used `ABBA BAAB ABBA`. Timings are milliseconds for
the indicated number of exchanges. The last column distinguishes the mean
change, median paired percentage and change between medians.

| Level / Mapping | Cross-node msgs / bytes | Arm A `sync_ms` mean (med, sd) | Arm B `sync_ms` mean (med, sd) | Arm A -> B `rank_mean_ms` mean | Paired `(B - A)` `sync_ms` mean / med | Delta mean / med-of-ratios / ratio-of-meds |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `L1_C2 / identity` (`65` calls) | `0/256` (`0.00%`) / `0.00%` | `833.787` (`813.855`, `66.637`) | `643.717` (`611.649`, `57.305`) | `777.564 -> 611.054` | `-190.070` / `-185.895` | **-22.80%** / **-23.27%** / **-24.85%** |
| `L1_C2 / interleaved_xnode` (`65` calls) | `128/256` (`50.00%`) / `93.10%` | `2061.940` (`2051.154`, `47.268`) | `2069.029` (`2064.238`, `51.824`) | `1973.181 -> 1979.310` | `+7.089` / `-2.057` | **+0.34%** / **-0.10%** / **+0.64%** |
| `L2_C2 / identity` (`62` calls) | `0/256` (`0.00%`) / `0.00%` | `466.140` (`465.924`, `1.231`) | `348.413` (`347.436`, `2.951`) | `456.966 -> 345.122` | `-117.727` / `-118.487` | **-25.26%** / **-25.45%** / **-25.43%** |
| `L2_C2 / interleaved_xnode` (`62` calls) | `128/256` (`50.00%`) / `50.00%` | `594.788` (`596.895`, `25.513`) | `566.052` (`570.448`, `17.721`) | `584.722 -> 558.136` | `-28.737` / `-21.857` | **-4.83%** / **-3.66%** / **-4.43%** |

The all-local L1 paired savings ranged from 7.39% to 36.83%. Real C2
saved 167 ms on L1, compared with 190 ms in the local replay. On L2 the
7 ms saving was much smaller than the 118 ms all-local replay predicted.
The mixed-placement replay saved 29 ms. Moving packing into MPI does not
eliminate the transport's cost of gathering strided data.

Harness and logs: `tmp/phase2c/affinity/pw-halo-y/{bench_pw_halo_y.cpp,run_pw_halo_y.sh,bench_pw_halo_y.log}`.
