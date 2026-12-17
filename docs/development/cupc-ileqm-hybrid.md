# Two-Node Hybrid MPI × OpenMP Scaling on ileqm (CuPc+Ice)

On dual-node `ileqm` (`2 × 32` physical cores, Xeon Gold 6326 @ 2.90 GHz, 2 sockets × 16 cores/socket, `Thread(s) per core: 1`, `memlock=unlimited`, `mlx5_0` 200 Gb/s HDR InfiniBand), reducing the MPI rank count per node via hybrid `MPI × OpenMP` outperforms `32 × 1` pure-MPI on both the fixed-work 30/10 OT contract benchmark (`fefa3a3`, banner `8906662`) and full converged runs (`6a0a1e6`, relinked resident OT `libcp2k.so.2026.2.1` SHA-256 `85e7a33df9d0256e2c1558b4d3696e4e98c711d804de85f836d3e98599e357eb`).

Two details matter when reproducing these pre-fix runs:

1. **No shared FFT window across nodes**: All tested layouts (`64`, `32`, and `16` global ranks) span both hosts, so `MPI_COMM_TYPE_SHARED` falls back to native MPI for all `mp_alltoall_z11v` and `mp_alltoall_d11v` exchanges (`Shared FFT window = 0`).
2. **Thread stack size for Z1**: Under Intel `libiomp5` default `OMP_STACKSIZE` (4 MiB), `C2` (`350 Ry`) ran cleanly at `16 × 2`, whereas `Z1` (`600 Ry`, Neumann-Z DCT) segfaulted at `1.961 s` uptime immediately after `RS_GRID` initialization. Setting `OMP_STACKSIZE=64M` resolved the crash across all `Z1` `16 × 2` and `8 × 4` runs (`64M` is an empirically verified working value; the minimum threshold between 4 MiB and 64 MiB was not bisected).

## Z1 4 MiB thread stack failure

The failure and the [C2 copy overhead](hotspots/intel-avx-rep-memcpy.md#c2-64-ab-eliminate-fortran-halo-buffer-slice-temporaries)
come from the same temporary. Increasing the stack allowed the original build to
finish; it did not remove the copy. The [fixed build](hotspots/intel-avx-rep-memcpy.md#formal-production-implementation-and-verification)
completed all 10 fixed Z1 steps at `16 × 2` per node with `OMP_STACKSIZE`,
`KMP_STACKSIZE` and `GOMP_STACKSIZE` unset. It matched the large-stack
control in printed energy and all 603 force components to `1e-14 Ha/bohr`.

Source lines and addresses below refer to the `fefa3a3` contract build
(`libcp2k.so.2026.2.1` SHA-256 `a0f2817a...`).

* **Original run:** `Z1-hhybrid-2-32-16x2-rs841-full-a` failed just after grid 5
  initialization (`tmp/phase2c/hybrid/h-hybrid/batch.log:232–273`). The finest
  grid was `270 × 270 × 450` with border 35 and `8 × 4` groups.
* **Reproduction:** `MAX_SCF 1`, `16 × 2` per node, `OMP_STACKSIZE` unset, GDB
  on rank 0. Thread 3 (`openmp_worker`) received `SIGSEGV` at `0x331f8e` in
  `__intel_avx_rep_memcpy` (`vmovdqa %ymm6,0xa0(%rdi)`). Its caller was the
  OpenMP region of [`halo_pack_3d`](../../src/pw/realspace_grid_types.F#L1197)
  at line 1222 (ELF return address `0x55beb43`). The observed frame span
  `rbp - rsp = 0x15547d8109f0 - 0x15547d1d0f40 = 6,552,240 B` (6.25 MiB)
  exceeded the 4 MiB default worker stack.
* **Disassembly:** Lines 1222–1228 passed `dst(:, :, INT(z_lo):INT(z_hi))` to
  [`cp2k_hpc_pack_3d_box_dp`](../../src/pw/realspace_grid_types.F#L154-L160)
  (`BIND(C)`, `DIMENSION(*), INTENT(OUT)`). `ifx` allocated
  `round16(bx * by * (z_hi - z_lo + 1) * 8)` bytes on each active worker's stack
  (`sub %rax,%r12; mov %r12,%rsp` at `0x55be9d5`–`0x55be9dc`). It copied `dst`
  in before calling the kernel (`0x55bec3c`) and back out afterwards (`0x55bed1b`).
  Both unpack routines (lines 1275 and 1328) also allocated dynamic temporaries.

Rank-0 diagnostic (`tmp/phase2c/hybrid/z1_stack_diag.sh`, `gdb.r0.log` under
`runs/Z1-hhybrid-2-32-16x2-rs841-short-gdb/`). Use a fresh directory with the
short Z1 input and the benchmark environment:

```bash
export root=/public/share/lmxu/Documents/chlo/phase2a-8906662
export LD_LIBRARY_PATH="$root/contract:${LD_LIBRARY_PATH:-}"
unset OMP_STACKSIZE KMP_STACKSIZE GOMP_STACKSIZE
ulimit -c 0
OMP_NUM_THREADS=2 srun --jobid="$ALLOC" --propagate=NONE --exact \
  --mpi=pmi2 --cpu-bind=cores --distribution=block:block \
  -t 2 -N2 -n32 --ntasks-per-node=16 -c2 bash -c '
  ulimit -c 0
  if [[ "$SLURM_PROCID" == "0" ]]; then
    exec gdb -batch -return-child-result -ex "set pagination off" \
      -ex "handle SIGPIPE SIGUSR1 SIGUSR2 nostop noprint pass" -ex run \
      -ex "x/16i \$pc-24" -ex "info registers rsp rbp r12 rax rdx rcx" \
      -ex "thread apply all bt 25" \
      --args "$root/contract/cp2k.psmp" -i case.inp -o cp2k.out > gdb.r0.log 2>&1
  else
    exec "$root/contract/cp2k.psmp" -i case.inp -o cp2k.out > cp2k.other.err 2>&1
  fi'
```

## Hardware Placement and Verified Pinning

All runs used `ALLOC=956744` (`comput[26,29]`) with native Intel MPI 2021.19 (`shm:ofi`, `mlx`), system `libfftw3.so.3` ahead of MKL, single-threaded MKL, and Slurm core binding (`I_MPI_PIN=0` so Slurm `-c<threads>` dictates disjoint per-rank masks without crossing socket/NUMA boundaries `0-15` and `16-31`):

* `32 × 1` per node (`64` global ranks): `srun -N2 -n64 --ntasks-per-node=32 -c1`, `RS_GRID 8 8 1`
* `16 × 2` per node (`32` global ranks): `srun -N2 -n32 --ntasks-per-node=16 -c2`, `RS_GRID 8 4 1`
* `8 × 4` per node (`16` global ranks): `srun -N2 -n16 --ntasks-per-node=8 -c4`, `RS_GRID 4 4 1`

An MPI + OpenMP affinity probe (`omp_probe`) confirmed 32/32 distinct physical cores per host with zero overlap and exact thread counts (`1`, `2`, `4`) for all three configurations prior to CP2K execution.

## Fixed-Work 30/10 OT Comparison (`fefa3a3`, banner `8906662`)

Using the unchanged fixed-work inputs (`30` inner OT steps for `C2`, `10` for `Z1`) with `PW` automatic layout (`RS_GRID` adjusted to `8 8 1`, `8 4 1`, and `4 4 1`), every configuration matched `contract-2-64-slab-full-b` to `|ΔE| ≤ 6.820e-13` Ha, `max |ΔF| ≤ 1.000e-12` Ha/bohr (603 components), and 31/31 identical `C2` CDFT atomic charge/spin tables. Wall times are CP2K rank maxima. The `32 × 1` baseline pools the earlier contract and hybrid runs; the `16 × 1` control has one trial, and each hybrid layout has two.

| Case | Per-node `MPI × OMP` | Global ranks | `RS_GRID` | `CP2K` max (s) | Mean (s) | vs `32 × 1` mean | Cluster OS RSS sum (MiB) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `C2` | `16 × 1` (`contract`) | 32 | `8 4 1` | 65.16 | 65.16 | +46.0% | 34,349 |
| `C2` | `32 × 1` (`contract-a/b`, `hhybrid-a`) | 64 | `8 8 1` | 44.84, 44.26, 44.80 | 44.63 | baseline | 59,755–59,805 |
| `C2` | `16 × 2` (`hhybrid-a/b`) | 32 | `8 4 1` | 39.67, 39.83 | 39.75 | −10.9% | 35,236–35,280 |
| `C2` | `8 × 4` (`hhybrid-a/b`) | 16 | `4 4 1` | 39.46, 38.49 | **38.98** | **−12.7%** | 24,642–24,745 |
| `Z1` | `16 × 1` (`contract`) | 32 | `8 4 1` | 41.00 | 41.00 | +53.3% | 43,878 |
| `Z1` | `32 × 1` (`contract-a/b`, `hhybrid-a/b`) | 64 | `8 8 1` | 26.42, 26.98, 27.01, 26.57 | 26.75 | baseline | 68,984–69,125 |
| `Z1` | `16 × 2` (`hhybrid-a/b`) | 32 | `8 4 1` | 24.73, 25.09 | **24.91** | **−6.9%** | 44,971–44,973 |
| `Z1` | `8 × 4` (`hhybrid-a/b`) | 16 | `4 4 1` | 25.23, 25.35 | 25.29 | −5.5% | 34,586–34,592 |

## Full Converged Verification (`6a0a1e6`, SHA `85e7a33d...`)

The best fixed-work hybrid for each case (`C2` `8 × 4`, `Z1` `16 × 2`) was verified end-to-end against `32 × 1` in serialized single-case `flock` batches using `SCF_GUESS ATOMIC` (no restart) and the converged input templates (`C2`: CDFT `OPTIMIZER SD`, `STEP_SIZE -0.12`, `MAX_SCF 10`, electronic `EPS_SCF 1e-7`, `MAX_SCF 150`; `Z1`: electronic `EPS_SCF 1e-6`, `MAX_SCF 100`). Results are also compared with the installed `2026.2.3` (`57da755`) converged baselines:

| Case | Build & config | Outer / CDFT | Total OT | `CP2K` max (s) | Wall / OT (s) | Inner / OT (s) | Energy (Ha) | Cluster OS RSS sum (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `C2` | `2026.2.3` `32 × 1` | 3 CDFT (`2,1,1`) | 318 | 532.393 | 1.674 | 1.588 | −1147.091084386304601 | — |
| `C2` | `6a0a1e6` `32 × 1` | 3 CDFT (`2,1,1`) | 328 | 448.096 | 1.366 | 1.344 | −1147.091084377336756 | 63,051.5 |
| `C2` | `6a0a1e6` `8 × 4` | 3 CDFT (`2,1,1`) | 328 | **376.145** | **1.147** | **1.124** | −1147.091084377477728 | **24,705.8** |
| `Z1` | `2026.2.3` `32 × 1` | 2 outer | 117 | 505.041 | 4.317 | 4.176 | −1147.049814477825066 | — |
| `Z1` | `6a0a1e6` `32 × 1` | 2 outer | 117 | 257.792 | 2.203 | 2.131 | −1147.049814998501006 | 74,185.6 |
| `Z1` | `6a0a1e6` `16 × 2` | 2 outer | 117 | **232.338** | **1.986** | **1.914** | −1147.049814998501233 | **45,836.3** |

* **Iteration count vs per-step performance**: On `6a0a1e6`, both C2 layouts took `3` CDFT iterations and `230 + 64 + 34 = 328` OT steps (`Pulay-DIIS=315 / QR-DIIS-fb=13`); both Z1 layouts took `117` OT steps (`Pulay-DIIS=117`). The measured time reductions of **16.06%** on C2 and **9.87%** on Z1 therefore did not come from fewer iterations. Against `2026.2.3` (`318` OT steps on C2, `117` on Z1), the hybrid runs reduced time by **29.35%** and **54.00%**, respectively, including both build and layout changes.
* **Numerical agreement**:
  * `6a0a1e6` `8 × 4` vs `32 × 1` (`C2`): `|ΔE| = 1.410e-10` Ha, `max |ΔF| = 5.700e-8` Ha/bohr, final constraint `193.99962450` vs `193.99962760` (`Δ = 3.10e-6`), strength `−0.01029157` vs `−0.01029193`, identical final 57-atom table. Against `2026.2.3`: `|ΔE| = 8.827e-9` Ha, `max |ΔF| = 3.808e-6` Ha/bohr (`RMS ΔF = 4.236e-7`), identical final 57-atom table.
  * `6a0a1e6` `16 × 2` vs `32 × 1` (`Z1`): `|ΔE| = 2.270e-13` Ha, `max |ΔF| = 2.000e-11` Ha/bohr, identical 201-atom Hirshfeld charges and spins (`0` diff). Against `2026.2.3`: `|ΔE| = 5.207e-7` Ha, `max |ΔF| = 3.560e-6` Ha/bohr (`RMS ΔF = 3.320e-7`), `0` Hirshfeld table diff.

### Subsystem Gains and Trade-offs (Converged CP2K `tot_max` / `tot_avg`)

| Subsystem timer | `C2` `32 × 1 → 8 × 4` (s) | `Z1` `32 × 1 → 16 × 2` (s) | Mechanism |
| --- | ---: | ---: | --- |
| `mp_alltoall_z11v` | 109.17 / 100.12 → **66.31 / 63.83** (−39% max) | 61.67 / 56.75 → **52.62 / 47.42** (−15% max) | $P^2$ pair fan-out drops 16× (`8×4`) or 4× (`16×2`) across HDR |
| `calculate_dispersion_nonloc` | 170.57 / 170.06 → **143.21 / 143.11** (−16%) | 111.14 / 110.71 → **104.60 / 104.39** (−6%) | Lower all-to-all latency + OpenMP local transposes/FFTs |
| `apply_inv_laplace_dct_z` | — | 5.21 / 5.07 → **4.03 / 3.98** (−23%) | `mp_alltoall_d11v` drops `6.46 → 4.92 s` + threaded Z/XY FFTs |
| `transfer_rs2pw` + `transfer_pw2rs` | 51.00 + 42.50 → **26.32 + 20.27** (−50%) | 27.73 + 26.57 → **20.00 + 19.03** (−28%) | Coarser RS grid (`4×4×1` / `8×4×1`) cuts cross-rank messages |
| `qs_scf_loop_do_ot` | 18.16 / 17.88 → **11.18 / 11.16** (−38%) | 5.85 / 5.75 → **4.58 / 4.56** (−22%) | Threaded resident OT + faster `mp_sum_d` (`13.50 → 6.82 s` in C2) |
| `grid_collocate_task_list` | 49.94 / 43.43 → **56.62 / 52.00** (+13% max) | 16.02 / 14.94 → **17.21 / 15.92** (+7% max) | Thread scaling overhead on larger per-rank grids (offsets `8×4` on Z1) |
| `grid_integrate_task_list` | 49.60 / 42.53 → **46.26 / 42.56** (−7% max) | 15.10 / 13.82 → **15.89 / 14.72** (+5% max) | Roughly neutral across configurations |

`grid_collocate_task_list` and `pw_poisson_solve` (`5.99 → 7.79 s` on `C2` `8×4`) degrade slightly as rank count drops, which is why `Z1` (fewer KS builds relative to grid density) peaks at `16 × 2`, whereas `C2` (329 KS builds with heavy RS and `Alltoallv` traffic) peaks at `8 × 4`. In both cases, cluster OS RSS drops dramatically (`−60.8%` on `C2` `8 × 4`, `−38.2%` on `Z1` `16 × 2`).

## Reproducible Recommendation

On dual-node `ileqm` (`2 × 32` cores), use **`16 × 2` per node** (`RS_GRID 8 4 1`) as the general default (fastest on `Z1`, −10.9% on fixed-work `C2`, −38% OS RSS), or **`8 × 4` per node** (`RS_GRID 4 4 1`) for communication- and RS-bound `C2`-like workloads (−16.1% converged wall time, −61% OS RSS), keeping `PW` automatic:

```bash
source env.sh
ulimit -c 0
export CP2K_DATA_DIR=/public/home/chlo/Documents/dev/cp2k-2026.2.3/data
export I_MPI_PMI_LIBRARY=/opt/gridview/slurm/lib/libpmi2.so
export I_MPI_PIN=0
export I_MPI_FABRICS=shm:ofi
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE
export OMP_STACKSIZE=64M  # original benchmark builds, before the halo fix
export MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1

# Example: 16x2 per node (32 global ranks; set RS_GRID DISTRIBUTION_LAYOUT 8 4 1)
export OMP_NUM_THREADS=2
srun --jobid="$ALLOC" --propagate=NONE --exact --kill-on-bad-exit=1 \
  --mpi=pmi2 --cpu-bind=cores --distribution=block:block \
  -N2 -n32 --ntasks-per-node=16 -c2 "$cp2k_exe" -i case.inp -o cp2k.out

# Example: 8x4 per node (16 global ranks; set RS_GRID DISTRIBUTION_LAYOUT 4 4 1)
export OMP_NUM_THREADS=4
srun --jobid="$ALLOC" --propagate=NONE --exact --kill-on-bad-exit=1 \
  --mpi=pmi2 --cpu-bind=cores --distribution=block:block \
  -N2 -n16 --ntasks-per-node=8 -c4 "$cp2k_exe" -i case.inp -o cp2k.out
```
