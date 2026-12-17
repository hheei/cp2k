# Charged CuPc+ice: data movement after the CDFT refactor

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

**Decision: approved for a later production change.** Keep the prototype
out of the production build during the vdW and grid investigation. Use the
existing atomic population request to select this calculation. It needs no
additional runtime switch. The scope is the Hirshfeld population integral;
retain the constraint weight and force paths and their existing quadrature.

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
