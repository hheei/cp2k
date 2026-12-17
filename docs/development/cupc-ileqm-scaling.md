# Charged CuPc+ice: ileqm multi-node scaling and perf diagnosis (Phase 2C)

This note records the fixed-work two-node scaling, hardware-counter (`perf`),
PMPI `Alltoallv`, real-space layout, and interleaved `I_MPI_ADJUST_ALLTOALLV=6`
measurements on `ileqm` for the unified nonlocal vdW contract (`fefa3a3`,
incrementally built with the `8906662` banner). OT numerical solver behavior is
documented separately and omitted here.

For per-function disassembly and follow-up experiments, see the
[CPU hotspot index](hotspots/README.md). The instruction profiles there
use a separate C2 capture with the same library.

## Reproduction environment and launch

All jobs ran inside Slurm allocation `956744` on `comput[26,29]` (each
dual-socket Xeon Gold 6326, 32 physical cores, 200 Gb/s HDR InfiniBand) using
Intel oneAPI `2026.2.0` (`mpiifx`/`mpiicx`/`mpiicpx`), Intel MKL `2026.2`,
Intel MPI `2021.19` (`I_MPI_FABRICS=shm:ofi`, `mlx` provider), and system
`libfftw3.so.3` (`3.3.5`) ahead of MKL. The tested `libcp2k.so.2026.2.1`
SHA-256 is `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`,
built with `-g` debug info (unstripped).

Common runtime settings:

- `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_DYNAMIC=FALSE`,
  `MKL_DYNAMIC=FALSE`, `I_MPI_PMI_LIBRARY=/opt/gridview/slurm/lib/libpmi2.so`,
  `I_MPI_PIN=0`, `CP2K_HPC_DIAG=1`, `CP2K_HPC_MEM_STATS=1`.
- Clear inherited `SLURM_*` layout/binding variables (`unset SLURM_DISTRIBUTION
  SLURM_CPU_BIND SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_LIST SLURM_CPU_BIND_VERBOSE
  SLURM_NTASKS_PER_NODE SLURM_MEM_BIND SLURM_MEM_BIND_TYPE SLURM_MEM_BIND_LIST
  SLURM_CPUS_PER_TASK`) before launching `srun` so site flags are not
  overridden or rejected.
- `srun --jobid=${SLURM_JOB_ID:?} --propagate=NONE --exact --mpi=pmi2 --cpu-bind=cores --kill-on-bad-exit=1 -N2 -n64 --ntasks-per-node=32 -c1 --distribution=block:block`.
- Inputs: fixed-work 201-atom C2 (30 OT inner steps, Hirshfeld CDFT, 350 Ry,
  `DISTRIBUTION_LAYOUT` `8 4 1` at 32 ranks and `8 8 1` at 64 ranks) and Z1
  (10 OT inner steps, vacuum Neumann-Z, 600 Ry). Single-node (`1×32`) runs
  activate the `Shared FFT window`; two-node (`2×16`, `2×32`) runs fall back
  to native MPI throughout.

Short launch commands from the ileqm scratch directory (`phase2a-8906662`),
using fresh run suffixes inside an active Slurm allocation:

```sh
export ALLOC=${SLURM_JOB_ID:?}
unset SLURM_DISTRIBUTION SLURM_CPU_BIND SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_LIST \
      SLURM_CPU_BIND_VERBOSE SLURM_NTASKS_PER_NODE SLURM_MEM_BIND \
      SLURM_MEM_BIND_TYPE SLURM_MEM_BIND_LIST SLURM_CPUS_PER_TASK
# 1) Scaling sweep (same input hashes as Phase 2B; use fresh -rN suffixes)
bash launch.sh C2-contract-2-32-slab-full-r1 Z1-contract-2-32-slab-full-r1 \
  C2-contract-1-32-slab-full-r1+Z1-contract-1-32-slab-full-r1 \
  Z1-contract-2-64-slab-full-r1 C2-contract-2-64-slab-full-r1

# 2) Interleaved ABBA check (example for C2; repeat for Z1 with fresh tags)
for spec in C2-contract-2-64-slab-full-def-r1:default C2-contract-2-64-slab-full-adj6-r1:6 \
            C2-contract-2-64-slab-full-adj6-r2:6 C2-contract-2-64-slab-full-def-r2:default; do
  tag=${spec%%:*}; adj=${spec##*:}
  if [ "$adj" = 6 ]; then I_MPI_ADJUST_ALLTOALLV=6 bash launch.sh "$tag"; \
  else env -u I_MPI_ADJUST_ALLTOALLV -u LD_PRELOAD bash launch.sh "$tag"; fi
done
```

## Scaling from 32 to 64 ranks (1×32, 2×16, 2×32)

Combining the Phase 2B `-a` runs (`1×32`, `2×32` slab, `2×32` 2D `8×8`) with the
new Phase 2C `-b` and `2×16` runs gives the following fixed-work timings in
seconds (`CP2K` is program wall time; `dispersion_nonloc` and `mp_alltoall_z11v`
are nested inside `CP2K` and must not be added to it).

| Case | Nodes × ppn (PW) | `CP2K` mean / max (s) | `dispersion_nonloc` mean / max (s) | `mp_alltoall_z11v` mean / max [calls] | Shared window |
| --- | --- | ---: | ---: | ---: | --- |
| C2 | 1 × 32 (`32×1`), `a` | 61.118 / 61.123 | 19.775 / 19.776 | 0.557 / 0.795 [558] | 257.74 MiB |
| C2 | 1 × 32 (`32×1`), `b` | 61.257 / 61.263 | 19.936 / 19.938 | 0.599 / 0.829 [558] | 257.74 MiB |
| C2 | 2 × 16 (`32×1`), `a` | 65.148 / 65.156 | 21.959 / 21.990 | 6.829 / 8.278 [1617] | none |
| C2 | 2 × 32 (`64×1`), `a` | 44.832 / 44.835 | 15.948 / 16.001 | 9.694 / 10.503 [1617] | none |
| C2 | 2 × 32 (`64×1`), `b` | 44.258 / 44.261 | 15.802 / 15.853 | 9.105 / 9.939 [1617] | none |
| C2 | 2 × 32 (`8×8`), `a` | 51.347 / 51.352 | 14.868 / 14.896 | 6.499 / 7.227 [682] | none |
| Z1 | 1 × 32 (`32×1`), `a` | 40.390 / 40.393 | 15.628 / 15.629 | 0.446 / 0.519 [198] | 502.82 MiB |
| Z1 | 1 × 32 (`32×1`), `b` | 40.515 / 40.519 | 15.901 / 15.902 | 0.477 / 0.550 [198] | 502.82 MiB |
| Z1 | 2 × 16 (`32×1`), `a` | 40.999 / 41.003 | 16.513 / 16.545 | 4.747 / 5.687 [573] | none |
| Z1 | 2 × 32 (`64×1`), `a` | 26.417 / 26.420 | 10.260 / 10.295 | 5.190 / 5.742 [573] | none |
| Z1 | 2 × 32 (`64×1`), `b` | 26.980 / 26.984 | 10.546 / 10.584 | 5.490 / 5.900 [573] | none |
| Z1 | 2 × 32 (`8×8`), `a` | 31.117 / 31.121 | 9.937 / 9.957 | 3.494 / 3.839 [242] | none |

Key scaling observations (all runs matched numerical references within
`9.10e-13 Ha` in total energy, `1.00e-11 Ha/bohr` in forces, identical 30/10 OT
traces, and identical 31 C2 57-atom population tables):

1. **Spreading fixed 32 ranks across two nodes (`1×32 → 2×16`) slows execution**:
   `+6.48%` on C2 (`61.193 → 65.156 s`) and `+1.35%` on Z1 (`40.456 → 41.003 s`).
   `mp_alltoall_z11v` rises by `+6.23 s` mean on C2 and `+4.27 s` on Z1 when the
   shared FFT window turns off, partially offset on `2×16` by lower memory
   bandwidth contention per socket (`vdw_r2c_bw_2ch` self drops `7.62 → 5.59 s`
   on C2 and `5.75 → 4.03 s` on Z1).
2. **Doubling cores (`1×32 → 2×32`) yields `1.37×` on C2 and `1.52×` on Z1**
   (`1.46×` and `1.54×` relative to `2×16`). Compute-heavy RS and vdW kernels
   scale nearly `2×` from `2×16` to `2×32` (`grid_integrate_task_list` self
   `8.35 → 4.06 s`, `grid_collocate_task_list` `8.17 → 4.07 s`,
   `vdw_r2c_fw_2ch` self `5.51 → 2.76 s`, `vdw_r2c_bw_2ch` self `5.59 → 2.74 s`),
   while two major components fail to scale:
   - `mp_alltoall_z11v` **increases** from `2×16` to `2×32` (`6.83/8.28 → 9.11/9.94 s`
     in C2 `-b`; `4.75/5.69 → 5.49/5.90 s` in Z1 `-b`), reaching ~22% of job time.
   - `transfer_rs2pw + transfer_pw2rs` (`density_rs2pw` + `potential_pw2rs`
     communication/pack/unpack) shrinks only `1.24×` on C2 (`5.21+4.99 → 4.36+4.08 = 8.44 s`
     mean, ~19% of job) and `1.38×` on Z1 (`3.40+3.43 → 2.67+2.65 = 5.32 s` mean,
     ~20% of job), with `mp_waitany` self at `1.87/2.37 s` (C2, 3,934 calls) and
     `1.26/1.48 s` (Z1, 2,319 calls).
   - `ot_hpc_update_orbitals + ot_hpc_derivative` self stays flat/slightly slower
     at `0.68 + 0.62 = 1.30 s` on C2 (`0.59 + 0.51 = 1.10 s` at `1×32`).
3. **Automatic slab PW remains much faster than forced 2D `8×8`** (`+15.27%`
   slower on C2, `+16.55%` on Z1 under `8×8` due to `fft3d_pb` `9.88/9.99 s` and
   `6.43/6.62 s`).

## Two-node perf and PMPI `Alltoallv` diagnostics

### Representative-rank hardware counters and LBR callgraphs

In dedicated `2×32` runs (`perf1`), ranks `1` and `33` ran under `perf stat` and
ranks `0, 31, 32, 63` ran under `perf record -e cycles:u -F 997 --call-graph lbr`
(`44.2–45.0 s` C2, `26.6 s` Z1).
The percentages below apply to `cycles:u` on those sampled ranks, not whole-cluster
sums.

- **`perf stat` (ranks 1 / 33)**: C2 `45.97 / 45.96 s` task-clock, `142.7B / 139.5B`
  `cycles:u`, IPC `1.85 / 1.82`, `230M / 229M` `LLC-load-misses`; Z1 `27.50 / 27.76 s`
  task-clock, `83.1B / 81.9B` `cycles:u`, IPC `1.84 / 1.77`, `145.6M / 143.8M`
  `LLC-load-misses`.
- **Single largest self symbol (`__intel_avx_rep_memcpy`)**: `11.25–12.03%` on C2
  and `13.94–14.93%` on Z1 across sampled ranks `0, 31, 32, 63`. LBR callgraphs
  place most of this inside `transfer_pw2rs_distributed` and
  `transfer_rs2pw_distributed` (`halo_pack_3d`, `pack_3d_box_dp`,
  `halo_unpack_copy_3d`, `halo_unpack_add_3d`, `unpack_3d_box_dp`), because
  `RS_GRID 8×8` uses a 29-plane border across 27-point subdomains (`85×85×360`
  local grid on C2), triggering multi-neighbor halo pack/unpack and 3D box copies
  on both spins every step.
- **Inside `PMPI_Alltoallv` (rank 0 LBR callgraph)**: `PMPI_Alltoallv` accounts for
  `24.77%` of `cycles:u` on C2 (`mpi_alltoallv_f08ts_` `24.54%`) and `21.62%` on
  Z1 (`mpi_alltoallv_f08ts_` `21.52%`). Within `MPIDI_coll_select`, roughly
  **one-third of `PMPI_Alltoallv` cycles (~7% of total rank-0 `cycles:u` on C2)**
  goes to `MPIU_Selection_set_coll_match_pattern -> MPIR_Allreduce_intra_auto_safe`
  on every call; the remaining ~two-thirds (`~14–16%`) runs
  `MPIR_Alltoallv_intra_scattered_impl` (`MPIDI_OFI_progress`, `ofi_cq_readfrom`,
  `ucp_worker_progress`).
- **`vdW_energy_half` rank imbalance**: Sampled `vdw_energy_half_` inclusive
  `cycles:u` shows a symmetric edge-heavy U-shape across `r0 / r31 / r32 / r63`:
  `3.21% / 1.84% / 1.89% / 3.76%` on C2 and `4.47% / 2.74% / 2.94% / 5.44%` on Z1
  (`vdw_contract<4>` self ranges `0.94%–2.45%` on C2 and `1.59%–4.04%` on Z1),
  matching the CP2K timer `avg/max` spread (`1.17/1.65 s` C2; `1.01/1.42 s` Z1).
  Contiguous `ky * (nz/2 + 1) + kz` assignment (`qs_dispersion_nonloc.F`) puts
  small-`|ky|` rays at `r0` and `r63` while central ranks hold large-`|ky|` rays.

### PMPI `MPI_Alltoallv` skew and logical traffic probe

An `LD_PRELOAD` wrapper (`pmpi_diag/mpi_diag.c`) intercepted C `MPI_Alltoallv`
(which Intel MPI's `libmpifort.so.12` calls via PLT for `mpi_alltoallv_f08ts_`,
alongside C/C++ callers) with an optional `PMPI_Barrier(comm)` before each call
(`DIAG_BARRIER=1`, `diagb2`, full C2/Z1 `44.531 s` / `27.019 s`). Because adding a
barrier forces global synchronization and alters overlap/queueing, the pre-barrier
time measures **arrival skew under barrier synchronization** and the post-barrier
time measures **synchronized collective duration** (which still includes intra-node
copies, `MPIDI_coll_select`, and protocol overhead—not pure wire transfer time).
Logical send bytes within a node (`intra`) do not cross HDR.

| Case | Site | Calls | Barrier skew avg / max (s) | Sync `Alltoallv` avg / max (s) | Logical send GB (intra / inter / self) | Peer msg range (B) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| C2 | `vdw_r2c_fw_2ch` | 310 | 0.679 / 1.138 | 2.413 / 2.464 | 40.65 / 41.96 / 1.31 | 58,752–78,336 |
| C2 | `vdw_r2c_bw_2ch` (2ch + 1ch) | 341 | 0.536 / 1.445 | 2.633 / 2.722 | 44.72 / 46.16 / 1.44 | 58,752–78,336 |
| C2 | `vdw_r2c_div_hpot` | 62 | 0.208 / 0.403 | 0.621 / 0.642 | 12.28 / 12.67 / 0.40 | 88,704–118,272 |
| C2 | `pw_hpc_fft_r3d_c1d` + `xc_grad` | 408 | 0.321 / — | 1.509 / — | 26.71 / 27.56 / 0.87 | 27,168–40,256 |
| C2 | `rs_gather_matrices` | 62 | 0.830 / 1.209 | 0.100 / 0.120 | 1.28 / 1.34 / 0.80 | 200–127,496 |
| C2 | All `MPI_Alltoallv` sites | — | 2.671 / 4.627 | 7.831 / 8.023 | 132.7 / 137.9 / 5.7 | — |
| Z1 | `vdw_r2c_fw_2ch` | 110 | 0.449 / 0.672 | 1.152 / 1.174 | 28.17 / 29.07 / 0.91 | 122,368–152,960 |
| Z1 | `vdw_r2c_bw_2ch` (2ch + 1ch) | 121 | 0.420 / 0.667 | 1.288 / 1.320 | 30.99 / 31.98 / 1.00 | 122,368–152,960 |
| Z1 | `vdw_r2c_div_hpot` | 22 | 0.164 / 0.221 | 0.420 / 0.429 | 8.49 / 8.76 / 0.27 | 184,320–230,400 |
| Z1 | `pw_hpc_fft_r3d_c1d` + `xc_grad` | 144 | 0.263 / — | 1.065 / — | 18.38 / 18.98 / 0.61 | 57,664–78,080 |
| Z1 | `apply_inv_laplace_dct_z` | 24 | 0.070 / — | 0.183 / — | 3.06 / 3.14 / 0.11 | 60,480–86,400 |
| Z1 | All `MPI_Alltoallv` sites | — | 1.616 / 2.250 | 4.459 / 4.561 | 92.8 / 95.3 / 3.7 | — |

Nearly half of all `MPI_Alltoallv` logical volume (`132.7 GB` on C2, `92.8 GB` on
Z1) stays within the same node, while `rs_gather_matrices` (`62` calls) has
`0.100 s` collective duration but `0.830 s` mean / `1.209 s` max arrival skew
reflecting upstream `grid_integrate_task_list` imbalance (`0.66 s` max − mean).

### Microbenchmarks and real-space layout checks

- **HDR active-rank sweep (`bench_hdr`, 4.32 GB inter-node per node per
  direction)**: Under `MPI_Alltoall`, `32` active ranks/node (`70,304 B` msgs)
  reached `8.55 GB/s` unidirectional per node (`17.10 GB/s` bidirectional),
  versus `12.78–12.97 GB/s` unidirectional (`25.56–25.94 GB/s` bidirectional) at
  `4–16` active ranks/node (`4.5 MB–281 KB` msgs) and `6.35 GB/s` at `1` rank/node.
- **`bench_a2a` Intel MPI presets (`0–6` at 70 KB; `-1, 2, 6–9` at 140 KB)**: At
  `70,000 B`, `I_MPI_ADJUST_ALLTOALLV=6` gave the best aggregate throughput
  (`50.20 GB/s` vs `38.41 GB/s` default). At `140,000 B`, default (`53.16 GB/s`)
  outperformed `ADJUST=6` (`49.96 GB/s`), with `ADJUST=9` at `55.64 GB/s`.
- **`RS_GRID` `DISTRIBUTION_LAYOUT` (`short` C2, `MAX_SCF 1`, 64 ranks)**:
  `8 8 1` took `9.064 s` (`transfer_rs2pw/pw2rs` `0.824/0.792 s`), `16 4 1` took
  `9.231 s` (`0.970/0.921 s`), and `64 1 1` degraded to `13.536 s` (`2.660/2.633 s`,
  `mp_waitany` 3,040 calls, `grid_integrate` max `0.816 → 1.341 s`). Keep `8 8 1`.

## Interleaved `I_MPI_ADJUST_ALLTOALLV=6` confirmation (ABBA)

Four clean back-to-back runs per case (no `perf`, no `LD_PRELOAD`) in
`default → 6 → 6 → default` order using identical inputs (`d94ca0ed` C2,
`06b23f7f` Z1). `launch_wall` measures `bash launch.sh` end-to-end; `CP2K` is
CP2K's internal timer (`tot_avg / tot_max`).

| Case | Sequence | `launch_wall` (s) | `CP2K` mean / max (s) | `dispersion_nonloc` mean (s) | `mp_alltoall_z11v` mean / max (s) | `mp_alltoall_d11v` mean (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C2 | `d1` (default) | 46.606 | 44.371 / 44.375 | 16.045 | 9.431 / 10.275 | 0.905 |
| C2 | `a61` (`adj6`) | 45.771 | 43.484 / 43.489 | 14.827 | 8.078 / 8.955 | 1.016 |
| C2 | `a62` (`adj6`) | 44.998 | 42.774 / 42.779 | 14.494 | 7.578 / 8.398 | 0.998 |
| C2 | `d2` (default) | 46.585 | 44.329 / 44.334 | 15.791 | 9.101 / 9.898 | 0.878 |
| **C2 ABBA** | **default → `adj6`** | **46.596 → 45.385 (−2.60%)** | **44.355 → 43.134 (−2.75%)** | **15.918 → 14.660 (−7.90%)** | **9.266/10.087 → 7.828/8.677 (−15.52%)** | **0.891 → 1.007** |
| Z1 | `d1` (default) | 29.383 | 26.913 / 26.917 | 10.316 | 5.284 / 5.734 | 0.616 |
| Z1 | `a61` (`adj6`) | 28.999 | 26.642 / 26.644 | 10.395 | 5.167 / 5.627 | 0.573 |
| Z1 | `a62` (`adj6`) | 28.998 | 26.669 / 26.672 | 10.406 | 5.126 / 5.580 | 0.572 |
| Z1 | `d2` (default) | 29.592 | 27.228 / 27.230 | 10.309 | 5.186 / 5.619 | 0.644 |
| **Z1 ABBA** | **default → `adj6`** | **29.487 → 28.998 (−1.66%)** | **27.074 → 26.658 (−1.53%)** | **10.312 → 10.401 (+0.85%)** | **5.235/5.676 → 5.146/5.604 (−1.69%)** | **0.630 → 0.573** |

All four C2 runs agreed within `2.28e-13 Ha` in energy, `1.00e-11 Ha/bohr` in
forces, `0` in printed OT energies, and `3.00e-12` in constraints with identical
31 population tables; all four Z1 runs agreed within `4.55e-13 Ha` and
`1.00e-14 Ha/bohr` (`1.00e-10 Ha` max last-digit OT difference). A separate
`perf` check of `I_MPI_ADJUST_ALLTOALLV=6` on C2 (`adj6-perf`, `43.076 s`) showed
`MPIR_Alltoallv_intra_scattered_impl` rank-0 `cycles:u` inside `vdw_r2c_fw_2ch`
dropping from `5.32%` to `4.36%`, while `MPIU_Selection_set_coll_match_pattern`
remained present (`1.84%` vs `2.10%`).

**ileqm job-setting assessment**: `I_MPI_ADJUST_ALLTOALLV=6` is numerically benign
and delivers a reproducible ~2.7% wall-time (`−15.5%` `mp_alltoall_z11v`) gain on
64-rank C2 (~60–120 KiB messages), but only ~1.5% on Z1 (~120–230 KiB messages)
and leaves `MPIU_Selection_set_coll_match_pattern` active. Offer it only as an
optional `ileqm`-specific job override for ~70 KiB regimes, not a production or
cluster default change.

## Rank-to-node/socket affinity and preset 6 interaction (H2)

On `comput26` and `comput29` (two sockets × 16 physical cores, HT=1; NUMA 0 =
CPUs `0–15`, NUMA 1 = CPUs `16–31`; `mlx5_0` on NUMA 1), an `MPI_Init` affinity
probe (`probe_affinity.c`) and `I_MPI_DEBUG=5` across all 22 CP2K runs confirmed
that `I_MPI_PIN=0` preserves Slurm's `--cpu-bind=cores` single-CPU mask on all
64 ranks (`pmi2`, `mlx`, zero Intel MPI rebinding). Equivalent flags
(`block:block` without `--ntasks-per-node=32`, `block:fcyclic` = `block:cyclic`,
`cyclic:fcyclic` = `cyclic:cyclic`) were skipped after verification; passing
`--distribution=plane=16` requires omitting `--ntasks-per-node=32`.

1. **Default MPI distribution sweep (`I_MPI_ADJUST_ALLTOALLV` unset, single `t1`
   sweep + `block:block` vs `plane=16` ABBA)**:
   - *Observed timings (`CP2K` max / `mp_alltoall_z11v` mean / `transfer_rs2pw+pw2rs` mean, s)*:
     - C2: `block:block` (`t1`: `45.834 / 9.887 / 8.667`), `block:cyclic` (`45.948 / 9.632 / 9.380`), `cyclic:block` (`54.925 / 10.868 / 13.291`, `+19.83%`), `cyclic:cyclic` (`52.198 / 9.270 / 13.365`, `+13.88%`), `plane=16` (`t1`: `44.616 / 9.128 / 8.726`).
     - Z1: `block:block` (`t1`: `26.472 / 5.147 / 5.313`), `block:cyclic` (`26.822 / 5.149 / 5.757`), `cyclic:block` (`30.587 / 5.454 / 7.866`, `+15.54%`), `cyclic:cyclic` (`30.304 / 5.609 / 7.650`, `+14.48%`), `plane=16` (`t1`: `26.690 / 5.181 / 5.477`).
   - *Observed grid and runtime imbalance*: Static `PW_GRID` (`64×1` fine levels,
     `+18.5%` max/avg real-space points on Grid 1, `+77.8%` C2 / `+42.2%` Z1 on
     Grid 3) and `RS_GRID` (`8×8`: uniform 85/75 planes on C2; ≤1-plane diff on
     Z1) are invariant across rank mappings. In `cyclic:*`, `transfer_rs2pw/pw2rs`
     grows 47–58% and `mp_waitany` grows 123–189% (`1.990 → 4.447–4.618 s` on C2,
     3,934 calls; `1.221 → 3.374–3.530 s` on Z1, 2,319 calls). *Inference*:
     alternating nodes every rank breaks intra-node (`shm`) locality between
     adjacent ranks along `RS(8×8)↔PW(64×1)` X-slabs.
   - *Default ABBA (`block:block` vs `plane=16`)*: C2 `block:block` `45.401 s`
     (`45.834`, `44.969`) vs `plane=16` `44.552 s` (`44.616`, `44.488`, `−1.87%`);
     Z1 `block:block` `26.693 s` (`26.472`, `26.913`) vs `plane=16` `26.934 s`
     (`26.690`, `27.179`, `+0.91%`).
2. **Interaction with `I_MPI_ADJUST_ALLTOALLV=6` (interleaved C2/Z1 ABBA, no
   `perf`, no `LD_PRELOAD`)**:

   | Case | `block:block` (`adj6`) `CP2K` mean / max (s) | `plane=16` (`adj6`) `CP2K` mean / max (s) | `adj6` `mp_alltoall_z11v` mean / max (s) | `plane=16` vs `block:block` |
   | --- | ---: | ---: | ---: | ---: |
   | C2 (`t1`, `t2`) | 42.886 / **42.894** (`42.753`, `43.034`) | 43.346 / **43.350** (`43.609`, `43.092`) | `7.393/8.177` vs `7.883/8.647` | **+1.07% slower** |
   | Z1 (`t1`, `t2`) | 26.573 / **26.576** (`26.331`, `26.821`) | 26.761 / **26.764** (`26.401`, `27.127`) | `4.994/5.447` vs `4.985/5.457` | **+0.71% slower** |

   *Observed*: Under `I_MPI_ADJUST_ALLTOALLV=6`, the slight default-MPI C2 edge
   for `plane=16` disappears and reverses (`block:block` wins both C2 pairs and
   both Z1 pairs). Across the measured `block:block + I_MPI_ADJUST_ALLTOALLV=6`
   64-rank pairs, the ABBA mean is `42.894 s` on C2 and `26.576 s` on Z1 (note:
   `26.576 s` is the paired mean of `26.331` and `26.821 s`, not the lowest
   single-run wall time—for example `26.331 s` in `Z1-haffinity-block_block-adj6-t1`
   and `26.420 s` in `Z1-contract-2-64-slab-full-a`). Across all 22 H2 runs,
   numerical outputs match within `4.55e-13 Ha` in total energy and
   `1.00e-11 Ha/bohr` in forces, with identical OT step counts (`30` C2 / `10` Z1)
   and method/convergence signature columns (`ot_sig`), `max |ΔOT_energy| = 0` on
   C2 and `≤ 1.00e-10 Ha` (last-digit print rounding) on Z1, and identical 31 C2
   57-atom population tables. These 64-rank (`32×1`, `RS 8 8 1`) findings apply
   only to pure-MPI 64-rank layouts and must not be extrapolated directly to
   hybrid MPI×OpenMP layouts (`16×2`, `8×4`) without dedicated validation.
   *Site launch recommendation (64-rank pure MPI)*: Keep `--distribution=block:block --ntasks-per-node=32
   --cpu-bind=cores --mpi=pmi2` with `I_MPI_PIN=0`, `I_MPI_FABRICS=shm:ofi`,
   `OMP_NUM_THREADS=1`, and cleared `SLURM_*` binding/distribution env vars; do
   not combine `plane=16` with `I_MPI_ADJUST_ALLTOALLV=6`.

## Optimization priority order

Based on measured 64-rank shares (without assuming additive gains across overlapping
timers or predicting exact wall-time deltas):

1. **P1 — Node-local shared FFT/vdW exchange + aggregated inter-node transport**:
   `mp_alltoall_z11v` (`+d11v`) takes ~23% of C2 (`9.1–10.5 s` + `0.9–1.3 s`) and
   ~22% of Z1 (`5.2–5.9 s` + `0.6–0.7 s`), nearly half of its logical volume is
   node-local, `32 ppn` small messages underutilize HDR vs `4–16 ppn`, and Intel
   MPI's `MPIDI_coll_select` executes an `Allreduce` match check on every call.
2. **P2 — `RS(8×8)↔PW(64×1)` transfer and halo `memcpy` reduction**:
   `transfer_rs2pw + transfer_pw2rs` accounts for ~19–20% of runtime (`8.44 s` C2,
   `5.32 s` Z1) and scales poorly (`1.24×`/`1.38×`), with `__intel_avx_rep_memcpy`
   consuming `11–15%` of sampled rank `cycles:u` across all callers, including
   `halo_pack_3d` / `halo_unpack_*_3d`. `8 8 1` was the fastest tested 64-rank RS layout.
3. **P3 — Rank load-balance in `vdW_energy_half` and `grid_integrate`**:
   `vdW_energy_half` exhibits a `~2×` edge-vs-center rank imbalance under
   contiguous ray intervals (`1.17/1.65 s` C2, `1.01/1.42 s` Z1), and
   `grid_integrate_task_list` skew (`0.66 s` max − mean on C2) propagates into
   collective wait (`rs_gather_matrices`).
4. **P4 — Local vdW compute kernels (`fw/bw_2ch`, `div_hpot`)**:
   After excluding `Alltoallv`, vdW compute scales nearly linearly (`~2×` from 32
   to 64 ranks at IPC `~1.84`) and is lower leverage than P1–P3.

## Artifacts and scripts

- `perf` artifacts and binary identity for hotspot/assembly inspection:
  - Binaries in `/public/share/lmxu/Documents/chlo/phase2a-8906662/contract/`:
    `cp2k.psmp` (SHA-256 `1f6f6293950ed6b0a56305c4b08c9337efe68f58b20811827a192b77b8f88c38`,
    BuildID `33cc6238b14205e1170e1c80bb811b184451d2d2`, unstripped with DWARF
    `debug_info`) and `libcp2k.so.2026.2.1` (SHA-256
    `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`, unstripped
    with `.debug_info`/`.debug_line`/`.symtab`; built from `8906662` + `fefa3a3`
    `contract.tar.gz`).
  - `perf1` (`C2`/`Z1-contract-2-64-slab-full-perf1`, default MPI): `perf record`
    sampled ranks `0, 31, 32, 63` (`cycles:u -F 997 --call-graph lbr`); `perf stat`
    sampled ranks `1, 33`. `run_perf_2x32.sh` deleted `/tmp/chlo-perf-956744/perf.{C2,Z1}.r*.data`
    (`rm -f`) after exporting `perf.{C2,Z1}.r{0,31,32,63}.{flat,cg}.txt` and
    `perfstat.r{1,33}.txt` (archived in `perf-phase2c.tgz` and unpacked under
    `tmp/phase2c/runs/{C2,Z1}-contract-2-64-slab-full-perf1/`).
  - `adj6-perf` (`C2-contract-2-64-slab-full-adj6-perf`, `I_MPI_ADJUST_ALLTOALLV=6`):
    `perf_wrap_adj6.sh` sampled ranks `0, 32` (`cycles:u -F 997 --call-graph lbr`)
    into node-local `/tmp/chlo-perf-956744/perf.adj6.r{0,32}.data` on `comput26`/`comput29`
    (persistence unprobed); callgraph reports `perf.adj6.r{0,32}.cg.txt` are
    saved under `runs/C2-contract-2-64-slab-full-adj6-perf/` (and locally under
    `tmp/phase2c/runs/C2-contract-2-64-slab-full-adj6-perf/`).
- Local analysis & unpacked logs (`source/dev/worktree/tmp/phase2c/`):
  `analyze_scaling.py`, `parse_perf.py`, `analyze_a2a.py`, `analyze_abba.py`,
  `scaling_summary.json`, `perf_summary.txt`, archives `scale-c.tgz`,
  `perf-phase2c.tgz`, `diagb2-phase2c.tgz`, `perf-extra-phase2c.tgz`,
  `abba-phase2c.tgz`, and H2 affinity files in `tmp/phase2c/affinity/`
  (`probe_affinity.c`, `probe.sh`, `batch1.sh`, `batch2.sh`, `batch3.sh`,
  `analyze_affinity.py`, `report.md`, `batch{1,2,3}_runs.tgz`).
- ileqm scratch artifacts (`/public/share/lmxu/Documents/chlo/phase2a-8906662/`):
  `run_perf_2x32.sh`, `run_abba_c2.sh`, `pmpi_diag/{mpi_diag.c,libmpi_diag.so,addr_map.tsv,bench_a2a.c,bench_hdr.c}`,
  `h-affinity/`, and run directories `runs/{C2,Z1}-contract-{1-32,2-32,2-64}-slab-full-*`
  and `runs/{C2,Z1}-haffinity-*`.
