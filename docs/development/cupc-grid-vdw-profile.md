# Charged CuPc+ice: data movement after the CDFT refactor

For instruction-level evidence from the later ileqm runs, see the
[CPU hotspot index](hotspots/README.md).

This follow-up to the [nine-case screen](cdft-neumann-plan.md#charged-cupcice-performance)
uses `d58d224` and the same inputs, pinning, strict-FP Release flags and
`FFTW_PLAN_TYPE ESTIMATE`. The three probes are C1 (Becke, 350 Ry), C2
(Hirshfeld, 350 Ry) and Z1 (mixed Neumann Z, 600 Ry). These are fixed-work
profiles, 30 inner SCF iterations for C1/C2 and 10 for Z1. None converged.

## Nonlocal vdW

An instrumented library built separately from the production build timed
the two-channel sweeps, UKS divergence and preparation with nested CP2K
timers. Each entry below is accumulated seconds **averaged over eight
ranks**. Averaging keeps disjoint stages additive; the slowest rank can
differ by stage. The full job time in the last row uses the maximum rank.

| Stage | C1 | C2 | Z1 |
| --- | ---: | ---: | ---: |
| Forward/backward YZ planes, including splines and packing | 9.685 | 9.678 | 7.835 |
| Forward/backward X transforms, including transposes | 7.964 | 7.983 | 5.022 |
| Sweep Alltoallv | 8.160 | 8.159 | 5.939 |
| Reciprocal contraction (`vdW_energy_half`) | 2.868 | 2.869 | 1.866 |
| UKS divergence, including its own Alltoallv | 6.507 | 6.504 | 5.034 |
| Density/gradient preparation and q0 | 1.634 | 1.646 | 1.116 |
| Other, including setup and reductions | 0.484 | 0.485 | 0.325 |
| **Nonlocal vdW** | **37.302** | **37.324** | **27.137** |
| Full job (max) | 91.190 | 92.809 | 60.983 |

Timing the collectives at their actual call sites gives 9.736, 9.725 and
7.121 s respectively **including** the divergence exchanges, about 26% of
vdW in each case. This measures time inside MPI, including waiting for other
ranks. The program-wide `mp_alltoall_z11v` timer also includes other callers.
The two sweeps alone submit 156.07 GiB for C1/C2 and 108.03 GiB for Z1
across all ranks, counting padded complex doubles and self sends once.
These are logical send sizes, not network traffic.

Within the parallel loops, `omp_get_wtime()` around each kernel gives
the following thread elapsed times summed over all calls and divided by
16 workers. These measurements exclude barrier waits. The X backward
kernel is also used by the final two-channel UKS divergence transform.

| Kernel | C1 | C2 | Z1 |
| --- | ---: | ---: | ---: |
| Spline construction and potential accumulation | 3.619 | 3.631 | 3.208 |
| YZ FFTW R2C + C2R | 3.929 | 3.902 | 2.696 |
| Plane pack + unpack | 1.823 | 1.842 | 1.683 |
| X forward transpose | 2.704 | 2.724 | 1.928 |
| X forward FFTW | 0.809 | 0.804 | 0.510 |
| X backward FFTW | 3.988 | 3.985 | 1.719 |
| X backward transpose and padding | 0.785 | 0.781 | 1.061 |

The forward FFT operates in place on just-transposed rays. The backward
FFT reads the contracted field and writes a thread-local tile. Neither
direction took the alignment-copy fallback in any of the three runs.
The two timings include their different memory access costs.

### Backward X staging experiment

Force the existing scratch-copy branch for every two-channel backward
X chunk, leaving the FFTW plans, ray tiling, channel count and MPI layout
unchanged. This separates the cost of reading the input from executing
FFTW on a hot tile.

| Case | X FFTW only (worker mean) | Backward X regions (rank mean) | vdW (rank mean) | Job (max) |
| --- | ---: | ---: | ---: | ---: |
| C1 direct → staged | 3.988 → 0.790 | 4.835 → 3.925 | 37.302 → 36.963 | 91.190 → 91.221 |
| Z1 direct → staged | 1.719 → 0.507 | 2.813 → 2.727 | 27.137 → 26.884 | 60.983 → 61.185 |

In C1 the explicit copy took 1.492 worker seconds on average and the
following transpose rose from 0.785 to 1.607 s. The four collective
regions together rose from 9.736 to 10.047 s per rank. Keep the direct
path. A smaller FFTW timer alone does not establish a faster job.
For further vdW work, measure layouts that remove a memory pass across
the packing, exchange and X transpose boundary. Compare the complete
sweeps and UKS divergence on both grid sizes.

## Hirshfeld populations

The [production implementation](cupc-fft-ownership.md#production-exchange)
now uses the existing atomic population request to select local PW
integration. Constraint weights and forces retain their RS quadrature.
The experiment below measured the population change in isolation.

In C2, `cdft_hirshfeld_integrate_atoms` runs 62 times (31 densities ×
two spins). Of 3.856 s mean rank time, `transfer_pw2rs` accounts for
3.252 s, normalization and PW buffer checkout for 0.454 s, and task
setup and Gaussian integration for 0.148 s. The density changes at every
iteration. Caching the atomic integrals would target the wrong cost.

Both density and normalization already live on the same real-space PW
partition. At 350 Ry each rank owns a 27 × 216 × 360 slab. The RS layout
uses 4 × 2 × 1 blocks with a 29-point halo in X and Y. The population
integrator requests `subpatch_pattern=0`, which maps to a six-face
exclusion mask in `grid_api.F`. Only the interior contributes.
Each rank can therefore integrate the same Gaussian products on the
PW points it owns and reduce the short per-atom array as before.

### Local PW integration experiment

The experimental library borrowed `rho_div_d%array` with the PW grid's
global and local bounds, `dh`, `dh_inv` and zero halo. It retained the
Gaussian cutoff, periodic mapping, interior mask, volume element and
`integrate_pgf_product` implementation. It released the pool buffer only
after all threads finished. No per-atom 3D cache was required.

1. Run both decompositions on **the same density** before returning the
   original populations. Sum both sets of local contributions over MPI
   before taking differences. Over 31 calls × 2 spins × 57 atoms, the
   largest absolute difference was `4.441e-15` electrons. Mean rank time
   was 3.932 s on RS and 0.504 s on PW; the second path ran immediately
   after the first.
2. Run PW only and then RS only with the same grid instrumentation, no
   internal vdW probes and no duplicate evaluation. All 31 printed population
   tables matched. The energy differed by `6.82e-13` Ha and the largest
   force component by about `1e-11` Ha/bohr.

| C2 matched pair | RS control | PW prototype |
| --- | ---: | ---: |
| `transfer_pw2rs` calls across the job | 375 | 313 |
| Atomic population integration, rank mean (s) | 3.819 | 0.543 |
| CDFT integration including populations, rank mean (s) | 4.263 | 0.929 |
| Full job, max rank (s) | 93.260 | 90.059 |
| Sum of rank peak RSS (GiB) | 15.358 | 15.453 |

Removing 62 redistributions reduced job time by 3.201 s (3.43%) in this
single pair. The saving is specific to requests for atomic populations.
A production implementation should share a read-only grid layout
interface with `grid_api.F`, not construct an owning RS grid. Check empty
partitions, local and replicated grids, skew cells, fragment densities,
mixed CDFT and multiple groups before replacing the existing path.

## Grid task distribution

For a separate grid probe in the PW experiment, time each level inside
`grid_cpu_task_list.c`. Split collocation at the barriers after shared grid
initialization and block processing. The block interval includes worker
first-touch zeroing. The last interval includes the touched-plane reduction
and parallel region exit. Integration includes the level's entire block
loop. Times below are rank means in seconds, summed over 62 calls for C2
and 22 for Z1. The Z1 input has no CDFT population calculation.

| Case | Initialize | Collocate blocks | Merge | Integrate levels |
| --- | ---: | ---: | ---: | ---: |
| C2 | 0.414 | 7.378 | 0.185 | 7.049 |
| Z1 | 0.280 | 2.703 | 0.182 | 2.407 |

The production CPU path dynamically assigns blocks to threads. Thread zero
writes to the shared grid, workers use separate buffers and their reduction
partitions the Z planes. A disjoint Z partition of the **collocation work**
is a proposal, not the current implementation.

On C2 the finest level has 2,860–14,461 tasks per rank. Its collocation
block times span 0.687–4.420 s. Coarser levels partially compensate:
rank 0 has 12,427 tasks on level 3, rank 5 only 4,713. Across all levels
the collocation timer averages 7.979 s with a 9.064 s maximum; integration
averages 7.088 s with a 7.496 s maximum. For Z1 the corresponding pairs
are 3.166/3.442 and 2.422/2.532 s. Compare cost-weighted block placement
across levels before changing the reduction. Include RS↔PW transfer times
in that comparison: a smaller per-level spread alone need not shorten SCF.

## Follow-up experiments on rank placement and vdW exchange

The follow-up used separate experimental libraries with the same Release
objects as the control except for the files under test. The control reports
`4c6e62c` in the CP2K banner. The only `src` change between that revision
and the checkout at `73c7216` is in the Becke kernel, unused by these two
cases. All C2 runs here use the original Hirshfeld path.
The controls and candidates ran sequentially on a Ryzen 9 9950X with
8 MPI ranks × 2 threads, `--bind-to core --map-by slot:PE=2`,
`OMP_PROC_BIND=close`, `OMP_PLACES=cores` and `OPENBLAS_NUM_THREADS=1`.
The inputs, iteration limits and accuracy settings follow the nine-case
screen. Only the layout experiment changes `DISTRIBUTION_LAYOUT` in a copy
of the input.

### Why the grid model misses the slowest rank

`task_list_methods.F` already estimates Gaussian cost from the bounding
cube, angular momentum and fraction of the cube assigned to a task.
`distribute_tasks` balances each distributed level and estimates how much
work on replicated levels can compensate for the remaining imbalance.
It reverses the rank ordering by predicted load on a subsequent level
only when the load gap exceeds 1.05 times the available replicated cost.
`load_balance_replicated` then moves the remaining work.

In the 4 × 2 × 1 controls, levels 1 and 2 are distributed, levels 3–5
replicated. The level 2 gap is 16.90 million cost units in C2 versus
27.06 million available. Z1 has 13.51 versus 29.40 million. Both skip
reordering. After redistribution the model predicts a maximum within
0.01% of the mean in both cases.

To check the relative cost of a unit, divide the sum of collocation block
and integration times across ranks by the task list's summed model cost
and number of calls. Exclude shared-grid initialization and reduction.

| Mean ns per model unit per collocate/integrate pair | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 | 47.23 | 32.96 | 30.97 | 26.87 | 33.56 |
| Z1 | 58.34 | 35.25 | 36.00 | 30.69 | 29.17 |

The finest level costs 1.52 times as much per unit as level 3 in C2 and
1.62 times as much in Z1.
Three independent tests isolate the effects of placement and cost.

- **Reorder** uses the existing opposite-load pairing for any positive gap.
- **8 × 1 × 1** aligns the RS split axis with the PW slabs. In Z1 this
  also makes level 3 distributed, changing the available replicated work.
- **Weight** multiplies the finest level's predicted load by 1.5 only
  when assigning replicated work. The rounded C2 ratio is held fixed on
  Z1. This is a sensitivity test, not a proposed universal constant.

The measured imbalance is `max / mean − 1` across ranks after summing
their level times, including initialization and reduction. The grid
pipeline column adds mean rank times for `calculate_rho_elec` and
`integrate_v_rspace`. These include transfers and matrix work. The
job column is the maximum rank `CP2K` time. These metrics have different
scopes and should not be added together.

| Case | Placement | Imbalance | Grid pipeline (s) | Job (s) |
| --- | --- | ---: | ---: | ---: |
| C2 | Control | 10.22% | 34.049 | 94.098 |
| C2 | Reorder | 6.54% | 33.849 | 92.889 |
| C2 | 8 × 1 × 1 | 16.25% | 34.179 | 93.663 |
| C2 | Weight | 3.63% | 33.674 | 92.844 |
| Z1 | Control | 7.45% | 18.476 | 60.254 |
| Z1 | Reorder | 5.18% | 18.748 | 60.447 |
| Z1 | 8 × 1 × 1 | 12.36% | 18.230 | 59.927 |
| Z1 | Weight | 2.24% | 18.612 | 60.538 |

Weighting lowers the maximum rank time and raises the mean in both cases.
The first two columns below come from the per-level probes. The last two
are rank means from CP2K timers inside the pipeline. `density_rs2pw`
follows collocation and includes waiting for data from other ranks.

| Control → weight (s) | Grid mean | Grid max | `density_rs2pw` | `potential_pw2rs` |
| --- | ---: | ---: | ---: | ---: |
| C2 | 14.645 → 14.991 | 16.141 → 15.534 | 10.322 → 9.929 | 7.852 → 7.858 |
| Z1 | 5.446 → 5.550 | 5.851 → 5.674 | 7.074 → 7.142 | 5.478 → 5.504 |

In both controls rank 5 was slowest in both collocation and integration.
After weighting, rank 7 was slowest in integration, while collocation was
slowest on rank 5 in C2 and rank 3 in Z1. Each phase communicates
separately. The pipeline saved 0.375 s on C2 and cost 0.136 s more on Z1.
In C2 the vdW timer alone varied by 0.672 s between control and weight.
The full job difference cannot all be attributed to grid placement.

Keep the current policy. For a future scheduler, measure each phase through
its following communication, including the matrix gather after integration.
The `8 × 1 × 1` layout illustrates why this matters. It has the largest Z1
imbalance but the shortest measured Z1 pipeline. Each configuration ran once.
Across all six placement comparisons the largest differences from the
respective controls were `9.095e-13` Ha in energy and about `1e-11` Ha/bohr
in any force component. All printed C2 population tables matched.

### Single-node shared planes for nonlocal vdW

The forward transform distributes X planes before a YZ FFT, then switches
ownership to contiguous ranges of YZ frequencies for the X FFT. On one
node both groups of owners can access a common plane array. The prototype
uses one `MPI_Win_allocate_shared` window on a shared-memory communicator.
It checks that the entire plan communicator is local. It stores two
channels for every global X plane, with complex Z varying fastest. For
each channel the stride is `round_up(ny * (nz/2 + 1), 4) + 4` complex
doubles. Each rank uses the **global** X offset and its assigned range of
rays, including uneven X splits on Z1.

1. The plane owners transform disjoint X slabs. The ray owners transpose
   their frequency ranges from the window into contiguous X batches for
   the existing FFTW plans. The inverse uses the reverse ownership order.
2. `MPI_Win_sync`, a communicator barrier and another `MPI_Win_sync`
   separate producers from consumers, and readers from the next overwrite.
   Each direction needs both boundaries. The local ray padding from the
   original receive buffer must never overwrite a neighbouring rank's rays.
3. Apply the same exchange to the paired backward UKS divergence transform.
   Keep the two three-direction forward exchanges on their original path.

For 20 channels this removes 10 forward, 10 backward and one divergence
`Alltoallv` per vdW evaluation. The program-wide `mp_alltoall_z11v` count
fell from 1,617 to 966 in C2 and from 573 to 342 in Z1. The following
instrumented runs used FFTW directly on the shared planes. Exchange time
includes all new synchronization and the remaining vdW collectives.

| Case | Exchange (s) | X regions (s) | YZ regions (s) | Total vdW (s) | Job (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 control | 10.222 | 8.372 | 10.312 | 37.967 | 94.098 |
| C2 shared | 2.794 | 8.941 | 12.499 | 33.153 | 89.210 |
| Z1 control | 6.955 | 5.284 | 8.116 | 26.553 | 60.254 |
| Z1 shared | 1.750 | 5.840 | 10.014 | 23.761 | 57.511 |

X and YZ regions here include the backward UKS transform. Direct access
eliminates explicit plane packing, but the two-channel YZ FFTW calls
themselves rose from 3.958 to 7.764 s on C2 and from 2.649 to 5.151 s on
Z1 (worker means). This motivates a second design that copies each complete
plane between the window and the existing thread-local FFTW buffer.

### Paired runs without additional kernel timers

Use the production library as the control. Compare two versions of the
shared exchange. **Direct** uses the window as FFTW's complex YZ buffer.
**Buffered** uses the existing per-thread FFTW buffer and copies one
contiguous complex plane to the window after R2C or from it before C2R.
Both keep the same X transforms and the same synchronization. The earlier
backward X staging experiment changed a different buffer.

Run C2 in control, direct, buffered order, then Z1 in buffered, direct,
control order. Reverse the entire six-run sequence for the second round.
Compare each candidate against the control for the same input and round.
Report maximum rank `CP2K` time and mean rank `calculate_dispersion_nonloc`
time in seconds. Compute reductions from the two-run arithmetic means,
excluding the instrumented measurements above.

| Case | YZ buffer | Job 1 | Job 2 | Job reduction | vdW 1 | vdW 2 | vdW reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | Control | 93.043 | 93.492 | — | 37.414 | 37.468 | — |
| C2 | Direct | 89.125 | 88.580 | 4.73% | 33.143 | 32.365 | 12.52% |
| C2 | Buffered | 87.735 | 87.114 | 6.26% | 31.481 | 31.004 | 16.56% |
| Z1 | Control | 60.925 | 60.742 | — | 26.915 | 26.939 | — |
| Z1 | Direct | 58.266 | 57.606 | 4.76% | 24.002 | 23.843 | 11.16% |
| Z1 | Buffered | 58.324 | 58.397 | 4.07% | 24.414 | 24.575 | 9.03% |

Both versions reduced job time in every pairing. In C2 the buffered
version finished 1.390 and 1.466 s ahead of direct. In Z1 direct finished
0.058 and 0.791 s ahead of buffered. The difference between the two Z1
candidates is small relative to the run-to-run variation.

Inspecting the two-channel sweeps separately gives a consistent direction
in all four comparisons. Direct was faster for the forward transform.
Buffered was faster for the backward transform. In C2 the backward saving
of 1.721 s outweighed the 0.377 s forward penalty. The Z1 backward saving
was only 0.203 s against a 0.591 s forward penalty. These are two-run
means of the rank-average `vdw_r2c_fw_2ch` and `vdw_r2c_bw_2ch` timers.

All twelve runs used the same input hash within each case. In the eight
candidate/control pairs the largest absolute `FORCE_EVAL` energy difference
was `9.095e-13` Ha. The largest force component difference over 201 atoms
was about `1e-11` Ha/bohr. The printed OT update methods, convergence
values and energies matched at each of the 30 C2 or 10 Z1 inner steps.
In C2 all 31 printed tables of 57 atomic populations and spins matched,
as did the constraint strengths. The largest difference among the 34
higher-precision constraint values was `7e-12` electrons. Both inputs
reached their SCF iteration limits with `IGNORE_CONVERGENCE_FAILURE`.

### Direct forward and buffered backward

The combined prototype writes the forward YZ transform directly into
the window and copies the complex plane into the thread-local buffer
before each inverse YZ transform, including UKS divergence. It uses the
same code for both grid sizes. These four additional runs followed the
paired experiment in C2, Z1, Z1, C2 order. The percentages compare the
means against the two earlier controls for each case. The controls were
not interleaved with this follow-up.

| Case | YZ buffer | Job 1 | Job 2 | Job reduction | vdW 1 | vdW 2 | vdW reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | Combined | 85.694 | 86.605 | 7.63% | 30.400 | 30.665 | 18.45% |
| Z1 | Combined | 57.432 | 57.779 | 5.31% | 23.772 | 24.119 | 11.07% |

Both C2 runs finished faster than either buffered run. In Z1 the direct
and combined vdW means differed by just 0.023 s, with overlapping run
times. Carry the combined design forward as one single-node candidate.
There is no evidence here for a grid-size threshold or user switch.
Compare against fresh interleaved controls when testing the implementation.

Each additional run passed the same input, call count, OT history and
population checks against both controls. The largest absolute differences
were `4.547e-13` Ha in energy, about `1e-11` Ha/bohr in force components
and `6e-12` electrons in the C2 constraint. These timings exclude the
separate PW-local Hirshfeld change.

### Original proposal and production decision

The [integrated implementation](cupc-fft-ownership.md#production-exchange)
supersedes the proposed vdW-only lifetime below. PW and vdW can lease
different views of the same grid's window. The stride belongs to each
view; the window belongs to the FFT communicator.

The prototype uses one active plan and allocates the window in addition to
the ordinary MPI buffers. The UKS forward divergence still needs those
buffers. The sizes below include 64 bytes reserved for alignment. Summed
process RSS can count the same shared pages multiple times.

| Case | PW grid | X planes per rank | Complex stride | Window per node |
| --- | --- | ---: | ---: | ---: |
| C2 | 216 × 216 × 360 | 27 | 39,100 | 257.74 MiB |
| Z1 | 270 × 270 × 450 | 33 or 34 | 61,024 | 502.82 MiB |

1. Store the communicator, window, stride and common byte offset on
   `vdw_r2c_plan_type`. Allocate once when the two-channel workspace is
   needed and release collectively in `vdw_r2c_ws_release`. Exercise plan
   rebuilds, concurrent plans and communicator teardown.
2. Select the exchange collectively alongside the existing `use_2ch`
   decision. Check locality, unified MPI window semantics, alignment and
   memory capacity. Use checked wide arithmetic for the global size and
   offsets. Keep `Alltoallv` for multi-node and unsupported plans and the
   single-channel tail. This decision requires no new input or environment
   variable.
3. Verify that ranks owning no planes or rays still enter every collective.
   Test odd channel counts, energy-only runs, spin-restricted inputs and
   the original multi-node route. Repeat the comparison at 16 ranks × 1
   thread and on a second machine before selecting a default. The timing
   results here cover a single node and a single rank/thread layout.
