# Charged CuPc+ice: what PW and vdW can share

**Share the exchange mechanism, not a mandatory frequency ordering.**
The useful boundary is between the FFT stages that produce and consume a
distributed intermediate. A common transport need not dictate the FFTW
strides, which rank owns a frequency, or the operator applied to that
frequency.

For the integrated code and acceptance checks, see
[Production exchange](#production-exchange) and
[One nonlocal vdW driver](#one-nonlocal-vdw-driver). The probes below
isolate the cost of individual changes.

This continues the [single-node vdW experiments](cupc-grid-vdw-profile.md#single-node-shared-planes-for-nonlocal-vdw)
at `6d29eef`. Separate libraries reused the Release build, 8 MPI × 2
OpenMP pinning and unchanged 201-atom C2 and Z1 inputs from that study.
These are fixed-work comparisons at the SCF limits (30 and 10 inner
iterations), not converged solutions.

## Where the layouts diverge

Both transforms start with the same PW real-space X slabs. After the
local YZ transform, a slab holds all `(ky,kz)` for some `x`. A local X
FFT needs all `x` for some `(ky,kz)`. A ray here means one such X line.
Changing who accesses each value is inherent to **this decomposition**.
Copying through separate MPI send and receive arrays is optional on a
shared-memory node.

* `pw_grids.F` uses `order_mask` and a reversing round-robin assignment
  to spread ray work and pairs conjugate rays. `pre_tag` preserves the
  reference grid's owners on overlapping modes so that `gidx` can use
  local indices. `pw_fft_plan.cpp` checks conjugate ownership before
  using Half-Z. Even `FULLSPACE` grids can therefore exchange Half-Z.
  `build_g_conj_map` in `ps_implicit_methods.F` also uses local conjugates
  for the periodic mixed vacuum shortcut.
* The vdW plan divides the entire `ny * (nz/2 + 1)` range into contiguous
  intervals. Its dense kernel works on the spline channels of one G at a
  time, with no need to look up another rank's G-vectors. The 20 fields
  depend nonlinearly on density and gradient through the spline weights.
  An existing FFT of the density cannot replace the 20 field transforms.
* The actual FFTW interfaces differ too. PW uses separate Z and Y plans
  and addresses the complex plane as `kz * ny + ky`. vdW uses a 2D
  plan with `ky * (nz/2 + 1) + kz`. Their chunked X paths batch 8 and
  16 rays respectively. Both already use `pw_transpose.hpp`.

The probe recorded `half_lin` and `half_lin_off` when the PW plan was
built. Decode the two linearizations into the same coordinates before
comparing owners. Count maximal contiguous runs **within each PW rank**
in PW plane order, summing over ranks. The vdW distribution has eight
runs in its own order.

| Finest grid | Rays | PW rays/rank | PW runs | Different owner under vdW mapping |
| --- | ---: | ---: | ---: | ---: |
| C2 | 39,096 | 4,811–4,916 | 34,346 | 34,164 (87.38%) |
| Z1 | 61,020 | 7,525–7,665 | 53,457 | 53,403 (87.52%) |

These are differences between two maps, **not** a redistribution currently
performed between PW and vdW. Both obtain their inputs in real space.
For a hypothetical 64-byte-aligned dense PW plane, every group of four
complex doubles contains rays belonging to multiple ranks (mean 3.50
owners in C2 and 3.51 in Z1). Having ray owners write directly to natural
plane order on the inverse path would risk severe false sharing. This is a
layout prediction, not a hardware-counter measurement.

## Where exchange time goes

One instrumented run per case timed the Fortran calls to `group%alltoall`
with `omp_get_wtime` and logged the sum of send counts outside the timed
interval. Seconds are accumulated rank means and include waiting. GiB sum
the submitted complex doubles over all ranks, including padding and self
sends. The numbers do not represent traffic on a network or DRAM bus.

| Complex exchange | C2 calls | GiB | s | Z1 calls | GiB | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vdW paired sweeps + paired inverse divergence | 651 | 163.87 | 8.825 | 231 | 113.43 | 6.185 |
| Fused XC/vdW forward divergence | 62 | 23.41 | 1.244 | 22 | 16.21 | 0.871 |
| Fine PW, both directions | 222 | 27.94 | 1.413 | 78 | 19.15 | 0.989 |
| Spin-paired XC gradient | 186 | 23.41 | 1.275 | 66 | 16.20 | 0.915 |
| Coarse `gidx` add and scale | 496 | 6.73 | 0.304 | 176 | 5.30 | 0.250 |
| **All call sites** | **1,617** | **245.35** | **13.061** | **573** | **170.29** | **9.210** |

The CP2K `mp_alltoall_z11v` timer recorded the same call counts and
13.057 / 9.208 s. The first row is precisely the scope of the earlier
vdW prototype. The second row still uses the three-direction ray-tiled
exchange for each spin. Coarse transforms are frequent but account for
less than 3% of complex exchange time. The four coarse grids in each
case used the full exchange layout, unlike the finest grid.

Avoid double counting:

1. XC gradients already use PW buffers and plans. Both cases used
   `rho_g` directly: two scatter-stores and six inverse transforms per
   density, zero forward gradient exchanges. `qs_vxc.F` hands off the
   eligible XC flux to vdW, so its divergence appears in the first two
   rows. The rows do not include a second standalone XC divergence.
2. C2 `solve_mixed_periodic_vacuum` did 31 inverse PW transfers and no
   forward transfers. The inverse calls took 1.410 s **including** the
   transform and are already in fine PW. This is not a separate pool
   of MPI savings.
3. Z1 uses Z DCT-II/III and a periodic XY solve. Its two real-valued
   exchanges per application are outside the complex table. The shared
   abstraction here could be a buffer lifetime and synchronization
   protocol, not the YZ-to-X Half-Z transform.

The time inside `pw_hpc_plan_get` was 0.023 / 0.032 s for 749 / 265
calls. `pw_hpc_mpi_bind` took 0.446 / 0.235 s including buffer leases,
first use and collective agreement. It already borrows count/displacement
tables through `C_F_POINTER`; these measurements do not support treating
metadata reconstruction as the main cost.

## Test 1: retain PW owners and share the X-stage buffer

For the fine PW and spin-gradient paths only, partition one node-local
window by **ray owner**, then global X, then local ray. Each owner gets
a 64-byte-aligned block with its existing `pitch_half`. For a local plane
at global `x`, the YZ worker uses the existing `half_lin` mapping to
pack or unpack segment `base[owner] + x * pitch_half[owner]`. The X
worker uses its own block as the usual X-stage buffer. Neither PW's
G-vector mapping nor its FFTW plan changes. This keeps the irregular
indexing local to the plane worker. In particular, an inverse X worker
does not write scattered elements of a natural-order YZ plane.

The probe used a unified shared window with `Win_sync` / barrier /
`Win_sync` between production and consumption and again before reuse.
It targeted one active fine plan on eight ranks with two threads each.
The window sizes were 128.86 and 251.39 MiB per node. Existing private
buffer reservations were retained. The coarse grids, vdW and DCT were
unmodified.

| Control → owner blocks | C2 | Z1 |
| --- | ---: | ---: |
| `mp_alltoall_z11v` calls | 1,617 → 1,209 | 573 → 429 |
| Fine PW (s) | 9.089 → 8.180 | 6.656 → 5.818 |
| XC gradient (s) | 6.455 → 5.490 | 4.972 → 4.093 |
| **Sum of these disjoint timers (s)** | **15.544 → 13.670** | **11.628 → 9.911** |
| Unmodified nonlocal vdW (s) | 37.446 → 37.813 | 27.108 → 27.118 |
| Full job, maximum rank (s) | 93.462 → 91.845 | 62.299 → 60.123 |

The exchange count fell by exactly 408 / 144, matching the two targeted
rows of the probe. The targeted timers fell by 12.06% / 14.77%.
These are single pairs; the control ran first on Z1 and last on C2.
The targeted timers are more informative than attributing every change
in the job to the exchange.

## Test 2: remove implicit copies at the DCT boundary

In the Z1 probe the two Fortran DCT exchange sites took 0.950 s across
24 calls (5.866 GiB of real data), yet the whole program's
`mp_alltoall_d11v` timer reported only 0.552 s. The difference is
explained by work **outside** the timed MPI wrapper. It is not valid to
subtract these timers: the latter covers other callers as well.

`cp2k_pw_dct_z_get_mpi_bufs` returns flat C++ buffers and four contiguous
count/displacement vectors. `apply_inv_laplace_dct_z` associates them
with six Fortran pointers using `C_F_POINTER`. The two pointer declarations
lack `CONTIGUOUS`, which `mp_alltoall_d11v` requires of its arguments.
GFortran `-Warray-temporaries` reported six temporaries at each of the
forward and backward calls. Adding `CONTIGUOUS` to just those declarations
removed all twelve diagnostics and all twelve direct `memcpy` call sites
in the compiled routine. The FFT, MPI calls and solver were unchanged.

| Z1, one pair | Control | Contiguous pointers |
| --- | ---: | ---: |
| Real `mp_alltoall_d11v` calls, all callers | 289 | 289 |
| `apply_inv_laplace_dct_z`, 12 calls (s) | 1.507 | 0.795 |
| `pw_poisson_solve`, 11 calls (s) | 3.201 | 2.428 |
| Full job, maximum rank (s) | 62.299 | 61.322 |

The pointer-only trial ran before the Z1 control. It reduced the inverse
Laplacian timer by 47.25%. Fix this interface independently before
considering any shared transport for DCT. These measurements concern
vacuum Neumann Z, not a dielectric solve.

## Validation and design decision

The two instrumented jobs, two controls, two owner-block jobs and one
pointer-only job finished normally. Open MPI printed a TCP connection
header diagnostic on both control and experimental launches. All seven
jobs matched the input hashes, OT methods, printed convergence and step
energies within each case. All 31 C2 tables of 57 atomic populations
and spins matched. Against the corresponding new control, both uninstrumented
experiments differed by at most `2.274e-13` Ha in final energy and about
`1e-11` Ha/bohr in any of the 201 atoms' force components.

1. Keep the existing PW, dense vdW and DCT spectral contracts. Share
   checked sizes, ownership ranges, alignment, and the producer/consumer
   protocol. Use natural YZ planes for vdW and owner blocks for PW.
   Do not add a conversion between them.
2. Own the collective window at a communicator-scoped lifetime boundary.
   The PW C++ registry evicts plans independently per process; eviction
   must not invoke collective window teardown. Lease views to operations,
   keep a common alignment offset across ranks and retain MPI for
   nonlocal or unsupported layouts. Avoid an extra user switch.
3. Test a combined build with interleaved controls, 16 × 1 and 8 × 2,
   concurrent plans, rebinding, empty partitions and multi-node fallback.
   Check storage with shared-page-aware accounting. The three experiments
   changed different libraries; their speedups cannot be added.

## Production exchange

Phase 0 keeps the six DCT-Z exchange pointers contiguous through the
Fortran MPI wrappers. DCT-Z still uses real-valued MPI communication.
The same contract applies to the three allocated vdW kernel tables at
broadcast and the allocated `Bxunit_vec` passed to the sparse Schur
construction. No FFT normalization or Poisson boundary condition changed.

Each eligible PW grid owns one collective workspace in Phase 1.

1. `pw_grids.F` supplies the **grid** communicator on distributed,
   unblocked, one-dimensional CPU FFTW layouts. At first use
   `pw_exchange.cpp` splits it by `MPI_COMM_TYPE_SHARED`. Only a complete
   shared domain of at least two ranks can use this backend. A communicator
   spanning multiple domains uses the existing MPI route throughout.
2. Callers request a global number of complex doubles. A zero request on
   any rank, inconsistent extents, overflow, a nested lease or an unusable
   window select native MPI. The shared path requires MPI 3, a unified
   window and a common 64-byte-aligned offset. On Linux, a `/dev/shm`
   space check precedes allocation. Other processes can still consume
   space after this check.
3. Each producer finishes its OpenMP work before `MPI_Win_sync`, a team
   barrier and another `MPI_Win_sync`. Readers finish before overwrite or
   release, including ranks with zero local work. Release retains capacity.
   Growth replaces the window. The grid tears it down collectively before
   freeing its group. No rank-local FFT plan destructor owns MPI resources.

The fine PW transforms and paired XC gradients address blocks grouped by
the existing ray owners. Each slab writes only its X range within those
blocks. Conjugate pairs, `gidx` and half-spectrum indexing are unchanged.
The two-channel vdW sweeps and paired UKS inverse divergence instead use
the dense natural plane order. Forward YZ R2C writes the window directly.
Inverse YZ C2R operates on thread-local copies because FFTW can destroy
its input. Each inverse X writer stops at its own ray boundary, without
clearing the next owner's data as padding. Single-channel tails, the
forward divergence and coarse `gidx` transforms retain MPI.

Hirshfeld populations integrate the normalized spin density on the
existing PW partition using the same primitive Gaussian integration
kernel as RS grids. A zero-halo layout and `subpatch_pattern=0` select
the owned points. The existing caller sums the rank contributions.
The RS layout no longer determines whether to split atoms among ranks.
Construction of the weights and the force calculation retain their RS
grids.

`CP2K_HPC_MEM_STATS=1` reports `Shared FFT window` under the allocating
rank's workspace breakdown. The allocation is charged once, even if all
ranks touch it. Summing OS peak RSS across ranks can count shared pages
multiple times. There is no new runtime switch.

### Reproducing the exchange checks

For a parallel shared-library build, run on one MPI-3 shared domain from
the checkout root (adjust `lib` for the build profile):

```sh
lib=$(realpath ../build/cp2k/src)
mkdir -p tmp/exchange
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for test in test_pw_exchange test_pw_hirshfeld test_pw_plane_layout; do
  mpifort -fcheck=all -I"$lib/mod_files" "tools/hpc_tests/$test.f90" \
    -L"$lib" -lcp2k -Wl,-rpath,"$lib" -o "tmp/exchange/$test"
  for n in 1 2 4; do mpiexec -n "$n" "tmp/exchange/$test"; done
done
bash tools/hpc_tests/run_legality_tests.sh "$PWD/tmp/exchange"
```

The MPI check exercises reordered subgroups, singleton fallback, invalid
and unequal extents, independent live windows, nested leases, visibility,
reuse, growth and teardown. When launched across multiple shared domains,
it also requires native fallback on the parent communicator while testing
each local team independently. The standalone PW tests compare simulated
owner blocks and `Alltoallv` against 3D FFTW, including empty X slabs,
odd grids and non-Hermitian inputs. The vdW test guards neighboring rays
with canaries during a shared-plane round trip.

`test_pw_hirshfeld` compares the MPI sum of local Gaussian integrals
with a direct sum over periodic images of an asymmetric test field.
It exercises two cutoffs, orthorhombic and skew cells, an empty slab
and a two-dimensional partition. The absolute tolerance is `1e-12`.

### Integrated CuPc+ice measurements

Compare the [archived Release library](cdft-neumann-plan.md#charged-cupcice-performance)
used for `ff45366` (same `src/` as `e1ece2f`) with `7742a2e`. The
control reports the earlier revision `4c6e62c` in its banner. Identify
the artifacts by SHA-256 of `libcp2k.so.2026.2.1`:

```
control  e034d8b1aa6b41912a0c0f5dfcd9d932e733044899928ee3ed2d06ab6fe1da10
phase01  315dcd773fc2ccf833c0276519fa57836ba1cc05cdf5aa79a732a33d67ad3e47
```

Both used 16 physical cores of the Ryzen 9 9950X, core binding with
`--map-by slot:PE=<threads>`, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`,
single-threaded OpenBLAS, `FFTW_PLAN_TYPE ESTIMATE` and HPC memory
diagnostics. The 8 × 2 jobs used the original `4 2 1` RS distribution.
The 16 × 1 jobs changed only `DISTRIBUTION_LAYOUT` to `4 4 1`. Compare
within each pair. C2 reached 30 inner steps, Z1 reached 10. Neither
converged. Z1 exercises vacuum Neumann Z, not a dielectric material.

Maximum rank `CP2K` total time in seconds, one pair per configuration.
The order column indicates which library ran first. In the `vader`
runs, both libraries used Open MPI `--mca pml ob1 --mca btl self,vader`,
so the control already had node-local MPI transport.

| Case | MPI × OMP | Transport | First | Control | Phase 0/1 | Reduction |
| --- | --- | --- | --- | ---: | ---: | ---: |
| C2 | 8 × 2 | vader | control | 92.971 | 81.308 | 12.54% |
| Z1 | 8 × 2 | vader | new | 61.337 | 56.446 | 7.97% |
| C2 | 16 × 1 | vader | new | 100.923 | 86.952 | 13.84% |
| Z1 | 16 × 1 | vader | control | 64.064 | 59.635 | 6.91% |
| C2 | 8 × 2 | default | new | 94.134 | 81.973 | 12.92% |
| Z1 | 8 × 2 | default | control | 61.085 | 56.367 | 7.72% |

The default Open MPI 4.1.6 runs reversed the order of the 8 × 2 `vader`
pairs. The reduction persisted on both inputs. The faster absolute
configuration on this machine was 8 × 2 for both cases. Open MPI printed
`tcp_peer_recv_connect_ack: invalid header type: 48` intermittently with
both libraries. All 12 jobs exited successfully.

Input hashes matched within each pair. All six comparisons reproduced
the OT methods, convergence indicators and energies at print precision.
Every C2 pair matched all 31 tables of 57 atomic charges and spins, with
constraint values differing by at most `6e-12`. Maximum absolute differences
over both cases were `4.55e-13` Ha in final energy and about `1e-11`
Ha/bohr in any force component across 201 atoms.

The following timers are accumulated **rank means** in seconds for 8 × 2
with `vader`. Timers overlap: the collective time
is inside the caller, and the caller also pays for synchronization,
reordering and memory access outside MPI.

| Timer | C2 control → Phase 0/1 | Z1 control → Phase 0/1 |
| --- | ---: | ---: |
| Nonlocal vdW | 37.664 → 31.439 | 26.973 → 24.406 |
| Fine PW R2C | 9.075 → 8.073 | 6.537 → 5.815 |
| Paired XC gradient | 6.481 → 5.421 | 4.747 → 4.049 |
| Hirshfeld populations | 3.818 → 0.540 | — |
| Inverse Laplacian DCT-Z | — | 1.461 → 0.785 |
| Complex Alltoallv, all callers | 12.661 → 1.483 | 9.279 → 1.096 |

Complex Alltoallv calls fell from 1,617 to 558 on C2 and 573 to 198 on
Z1. The remaining calls match coarse `gidx` and forward divergence
exactly: `496 + 62` and `176 + 22`. DCT-Z still performed 24 real
exchanges over 12 solves. The C2 population integration removed exactly
62 PW→RS transfers (375 to 313). Z1 retained all 113.

The shared workspace peaked at 257.74 MiB for C2 and 502.82 MiB for Z1.
A `/proc/<pid>/smaps` snapshot during Z1 at 16 × 1 showed the same shared
mapping inode on all 16 ranks. Its proportional set sizes summed to
502.82 MiB, versus 1,872.05 MiB summed RSS for that mapping alone.

### Regression coverage

* All 12 standalone ASan/UBSan suites passed. `test_pw_exchange` and
  `test_pw_hirshfeld` passed on one host with 1, 2, 4 and 8 ranks using
  `-O2 -Wall -Wextra -Werror -fcheck=all`. See the two-node checks below
  for the multi-domain case.
* For a separate 8 × 2 fallback check, recompile only `pw_exchange.cpp`
  without `__parallel` and relink the otherwise parallel `7742a2e` library.
  The stub returned no window. The native and shared builds used 265
  versus 90 complex exchanges over four C2 steps, and 157 versus 54 over
  two Z1 steps. The maximum energy and force component differences were
  `6.83e-13` Ha and about `1e-11` Ha/bohr. The OT traces and C2 tables
  matched. This tests the native consumers on a single host.
* The same 24 QS directories as the [CDFT comparison](cdft-neumann-plan.md)
  ran at 2 MPI × 2 OpenMP. All 190 existing outcomes matched by name:
  166 correct and the same 24 CDFT convergence aborts. Four new checks
  passed for the skew-cell and replicated multi-group Hirshfeld inputs.
  The normal run therefore had 170 correct, 24 failed and zero wrong
  results. Libint and libdftd4 were unavailable for two other directories.
* In scratch copies of the six affected directories, allowing output
  after the SCF cap gave 61/61 correct results with the original matchers.
  This checks fixed-step values without changing the tracked convergence
  policy. All four Mixed CDFT force tables matched to `1.7e-15` Ha/bohr.

## Phase 2A: two-node CPU measurements

Slurm allocation `956738` on ileqm used two dual-socket Xeon Gold 6326
nodes with 32 physical cores and two NUMA domains per node. Intel MPI
2021.19 selected `shm:ofi` with the `mlx` provider on 200 Gb/s HDR links.
Use one MPI process per core, one OpenMP and MKL thread, block placement,
Slurm core binding and `I_MPI_PIN=0`. `srun --propagate=NONE` gave
unlimited memlock. `test_pw_exchange` passed with 4 and 64 ranks across
both machines: separate local teams could allocate windows, while their
parent communicator declined the lease. `test_pw_hirshfeld` passed on
8 ranks across the two nodes.

### Portability findings

1. With Intel oneAPI 2026.2, MKL's FFTW interface returned null for both
   `fftw_plan_many_r2r` calls in Z1. An isolated length-450, batch-8,
   stride-1, distance-456 in-place `REDFT10`/`REDFT01` probe reproduced
   this even though the single-transform plans succeeded. Both benchmark
   libraries and executables were relinked with system `libfftw3.so.3`
   (3.3.5) ahead of MKL, keeping MKL for BLAS and ScaLAPACK. The site
   FFTW 3.3.10 static archive was not position-independent.
2. With `8906662`, a 32-rank shared-domain run completed but returned
   incorrect forces and energies. The two-node native route matched the
   control. In the original ifx binary, `vdw_r2c_bw_2ch_exchange` copied
   `planes(first:)` to a temporary before the X transform and copied it
   back before synchronization. Each rank owns only part of **each**
   plane, so the copy-back overwrote other ranks' results. `ddb1ee0`
   passes the first ray's address and the pitch without a Fortran section.
   Disassembly confirmed removal of the copy loops. Check the end-to-end
   Fortran path on ifx: C++ kernel canaries alone cannot detect this bug.

The following measurements compare `e1ece2f` with `8906662` relinked
using the `qs_dispersion_nonloc.F` object from `ddb1ee0` (the banner
still reads `8906662`). The two libraries have SHA-256 prefixes
`c5d00ee0a102` and `680535b7562c`, respectively. Use the same C2/Z1
inputs and iteration caps as above, with `DISTRIBUTION_LAYOUT 8 4 1`
for 32 ranks and `8 8 1` for 64. This is RS placement, independent of
the PW partition. Wall times below are maximum rank CP2K seconds.

### Automatic PW layout

| Case | Nodes × ranks/node | Control | Fixed | Time reduction |
| --- | ---: | ---: | ---: | ---: |
| C2 | 1 × 32 | 64.193 | 60.419 | 5.88% |
| C2 | 2 × 16 | 68.048 | 65.075 | 4.37% |
| C2 | 2 × 32, A | 47.165 | 44.684 | 5.26% |
| C2 | 2 × 32, B | 46.775 | 44.788 | 4.25% |
| Z1 | 1 × 32 | 40.519 | 39.893 | 1.54% |
| Z1 | 2 × 16 | 40.895 | 40.840 | 0.13% |
| Z1 | 2 × 32, A | 26.694 | 27.563 | −3.26% |
| Z1 | 2 × 32, B | 27.347 | 26.704 | 2.35% |
| Z1 | 2 × 32, C | 26.675 | 26.677 | −0.01% |

Trial A used the earlier control runs. Trial B ran the fixed build
first on C2 and the control first on Z1. Trial C reversed Z1. C2 averaged
46.970 → 44.736 s (4.76% less time). Z1 changed sign between trials
and averaged 26.905 → 26.981 s; there is no repeatable gain. Doubling
the cores from 1 × 32 to 2 × 32 with the fixed build gave 1.35× and
1.48× speedups respectively. These ratios include the change in placement
and transport. With the same 32 ranks and identical input, spreading
the fixed build across two nodes **increased** wall time by 7.71% on
C2 and 2.37% on Z1. Moving to two nodes alone gave no speedup.

Only the single-node fixed runs used shared FFT windows (257.74 MiB for
C2 and 502.82 MiB for Z1). Complex `Alltoallv` counts fell from 1,617
to 558 and 573 to 198 there, but were unchanged on two nodes. The
64-rank C2 gain is consistent with the local Hirshfeld integration:
the rank-mean timer fell from 2.744 / 2.622 to 0.391 / 0.391 s and
`transfer_pw2rs` calls fell from 375 to 313. Z1 has no such calculation.
Neither case used inter-node aggregation.

### Cost of leaving the fine-grid slab path

At 64 ranks, automatic PW placement used `64 × 1` on the first three
grid levels and `8 × 8` on the two coarsest. Force `PW_GRID_LAYOUT 8 8`
in `&QS` and compare with trial A of the fixed build at the same rank
count. This changes the PW layout across levels. Both forced runs also
report a sixth grid at the finest cutoff. Both layouts use native MPI.
The wall times use rank maxima; the component timers use rank means.

| Case | Wall time, auto → forced (s) | Increase | Nonlocal vdW (s) | `fft3d_ps` (s) |
| --- | ---: | ---: | ---: | ---: |
| C2 | 44.684 → 82.900 | 85.53% | 16.052 → 46.238 | 0.050 → 36.449 |
| Z1 | 27.563 → 55.992 | 103.14% | 10.431 → 34.663 | 0.052 → 26.759 |

The fine Half-Z PW, paired XC gradient and paired vdW timers disappear.
Nonlocal vdW accounts for 79% and 85% of the **rank-mean** total time
increase. `fft3d_ps` is nested in its callers; do not add its time to
vdW. Z1 still performed 12 DCT-Z solves (0.504 → 0.461 s).

Keep automatic placement for these jobs. Prioritize retaining the paired
vdW transforms on a 2D decomposition before tuning the transport of the
slab path. The forced comparison measures the cost of the current fallback,
not the crossover at larger rank counts: 64 ranks are below both fine
grid X dimensions (216 and 270).

### Numerical checks

Compare the same input within each control/fixed pair. Both 201-atom
cases reached their iteration caps (30 inner steps for C2, 10 for Z1).
Z1 has vacuum Neumann Z boundaries. These are fixed-work measurements,
not times to convergence or tests of a dielectric material.

Across nine control/fixed pairs, final energies differed by at most
`4.55e-13` Ha and force components by `1e-12` Ha/bohr. Printed OT
energies matched except for a last-digit difference (`1e-10` Ha) in
Z1 trial C. All C2 population tables and constraint strengths matched;
constraint values differed by at most `1e-12`.

Across the two forced-layout comparisons with automatic placement, the
maximum differences were `1.819e-12` Ha in final energy, `1e-11` Ha/bohr
in force components and `1e-10` Ha in printed OT energies. All 31 C2
tables of 57 populations and spins matched.

As a converged check, `argon-beef.inp` took eight SCF steps with eight
ranks on either one or two nodes. The two builds printed identical
energies within each placement: `-42.463876253505596` Ha on one node
and `-42.463876253505589` Ha on two. The fixed single-node run used a
2.50 MiB window. Both local vdW regression directories
(`QS/regtest-dft-vdw-corr-1` and `-3`) passed all 26 checks after the
Fortran change.

## One nonlocal vdW driver

`calculate_dispersion_nonloc` now owns the full lifetime of the density,
gradient, q0, spline channels, energy and potential. The real-space rank
layout no longer selects a second functional implementation. With identical
cutoffs, reciprocal blocking alone does not require another sampling grid.
Commensurate levels, super-reference grids and different cutoffs retain
their grid construction rules.

For a pencil layout, intersect each rank's actual `xyZ` box from
`pw_grid%para%bo` with each complete YZ plane owner's X interval.
`pw_plane_layout` uses the intersections in both directions. Pencil owners
transpose; the wire order is Z, Y, X. Slabs retain their native ownership
and allocate no redistribution buffers. The collective cache key checks
each rank's original box, the communicator, grid dimensions, FFT settings,
thread count and number of spline knots. A change on any rank rebuilds
the plan. With persistence disabled only the maps and FFT plans survive.

1. Transfer total density and its three Cartesian derivatives **once**.
2. Evaluate all spline channels, convolve and form the divergence on the
   plane layout. No channel goes back through the pencil distribution.
3. Return the spin-independent potential once, then add it to each spin.
   An energy-only evaluation omits this last exchange.

The Half-Z contraction uses one C++ kernel for standard and custom
tables. It tiles output channels in groups of 20 and sums input channels
in the original order. Zero and Nyquist modes have two real rows;
the other X modes share a kernel across four rows for the ±X pair.
Hermitian weights apply to energy, not the returned potential. The
separate Fortran Half-Z contraction is gone. Explicit G-vector storage
remains necessary for analytic stress, skew cells, projected grids and
other cases outside the Half-Z contract. The explicit representation
streams one real channel at a time and preserves the spline evaluation
order for `ALLTOALL_SGL`. No new selection option was introduced.

The PW and XC transforms outside vdW retain their own layout constraints.
In particular, deferred UKS XC flux requires a matching slab. The 2D
case computes the XC divergence separately and uses native MPI.

### Reproducing the 4-rank regression

Run in a CPU MPI build with FFTW3 and the default paired workspace.
The asymmetric Ar dimer has nonzero forces and off-diagonal stresses.
Use the same 250 Ry cutoff for DRSLL and the density. The checker
requires one PW grid, eight SCF steps, the expected number of paired
transforms, the total energy, all six force components and, when
requested, all nine analytical stress components. Reference values are
from the pre-refactor `ddb1ee0` library.

```sh
exe=$(realpath ../build/cp2k/bin/cp2k.psmp)
export CP2K_DATA_DIR="$PWD/data" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$PWD/tmp/vdw-layout"
mkdir -p "$out"
for x in 4 2; do
  for stress in NONE ANALYTICAL; do
    mpiexec -n 4 "$exe" -E PX="$x" -E PY="$((4/x))" -E STRESS="$stress" \
      -i tools/hpc_tests/vdw_layout.inp > "$out/$x-$stress.out" || exit 1
  done
done
python3 -B tools/hpc_tests/check_vdw_layout.py "$out"
```

`test_pw_plane_layout` checks gather and scatter against independently
encoded global coordinates, including reversed rank order, uneven
partitions, empty owners and workspace release. A round trip alone
would miss a consistent permutation in both directions.

### Local accuracy checks

The GNU Release build passed all 33 tests in `QS/regtest-dft-vdw-corr-1`,
`QS/regtest-dft-vdw-corr-3` and `QS/regtest-ps-implicit-1-1` (2 MPI × 2
OpenMP). The standalone remap passed on 1, 2, 4, 6 and 8 ranks. The
ASan/UBSan vdW test compared the packed contraction with an independent
out-of-place reference for 13, 20, 25 and 129 channels, both energy-only
and potential, at 1 and 4 threads. Relative errors were below `1e-13`.

* Thirteen 4-rank comparisons against the pre-refactor library covered
  spin, energy only, different cutoffs, skew stress, rVV10, workspace
  release and single-precision communication. All had the same SCF counts.
  Maximum differences: `2.2e-14` Ha, `2.63e-14` Ha/bohr and `1e-8` bar.
  Seven cases also passed with Fortran runtime checks.
* The asymmetric dimer above converged in eight SCF steps in all four
  configurations. With `EPS_SCF 1e-10` and a `2 × 2` PW layout, central
  energy differences at fractional steps `1e-4`, `5e-5` and `2.5e-5`
  checked the first atom's X force and fixed-fractional-coordinate XX
  strain derivative. The `54 × 60 × 60` grid stayed fixed. Maximum
  deviations from analytical results were `4.74e-10` Ha/bohr and
  `6.03e-4` bar. Use CP2K's printed unit conversions and `-dE/dε / V`.
* Adding the implicit Neumann-Z Poisson section from
  `Ar_neumann_z_periodic_xy.inp` (dielectric constant 1.50, `TOL 1e-8`)
  to the same dimer without stress gave nine steps on both layouts and
  both builds. All six printed forces agreed; the maximum energy
  difference was `6.4e-14` Ha. This tests a dielectric, unlike Z1.
* For odd channel counts, subsample the supplied kernel, its second
  derivatives and its q-mesh together. Retaining zero-based knots
  `0..6,8,10,12,14,16,19` or `0..17,19` gave 13 or 19 channels and
  nine or eight steps respectively. Maximum pre/post energy difference
  was `3.6e-14` Ha with identical printed forces on slabs and pencils.
  These synthetic tables exercise the single-channel tail, not physical
  reference energies.

### Phase 2B: ileqm fixed-work measurements

Compare `ddb1ee0` with `fefa3a3` on the same Xeon Gold 6326 nodes as
Phase 2A. The latter used allocation `956744`, ifx 2026.2, Intel MPI,
one thread per rank and system FFTW3 before MKL. The incremental build
retained the `8906662` banner; all six modified production source hashes
matched the checkout. The tested `libcp2k.so.2026.2.1` SHA-256 was
`a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`.
Wall times are CP2K rank maxima, vdW times are rank means. Each row is
one pair with identical inputs. Positive savings mean less wall time.

| Case | Nodes × ranks/node | Fine PW | Wall before → after (s) | Savings | Nonlocal vdW before → after (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 | 1 × 32 | 32 × 1 | 60.419 → 61.123 | −1.17% | 19.522 → 19.775 |
| Z1 | 1 × 32 | 32 × 1 | 39.893 → 40.393 | −1.25% | 15.729 → 15.628 |
| C2 | 2 × 32 | 64 × 1 | 44.684 → 44.835 | −0.34% | 16.052 → 15.948 |
| Z1 | 2 × 32 | 64 × 1 | 27.563 → 26.420 | 4.15% | 10.431 → 10.260 |
| C2 | 2 × 32 | 8 × 8 | 82.900 → 51.352 | 38.06% | 46.238 → 14.868 |
| Z1 | 2 × 32 | 8 × 8 | 55.992 → 31.121 | 44.42% | 34.663 → 9.937 |

Keep automatic placement at 64 ranks. The improvement is specific to
the pencil layout; slab timings do not show a consistent gain. In the
forced 8 × 8 runs, the grid count fell from six to five, the extra real
`Alltoallv` calls were exactly `5 × 31 = 155` and `5 × 11 = 55`, and
`fft3d_ps` fell from 36.449 to 0.814 s and 26.759 to 0.603 s. Each
layout now has 310 and 110 paired forward calls respectively. Only the
single-node runs report shared FFT windows; both return to zero live
bytes. The standalone remap passed on the two nodes at 64 ranks.

Across these six comparisons, the maximum absolute differences were
`1.819e-12` Ha in final energy, `1e-12` Ha/bohr in force components,
`1e-10` Ha in printed OT energies and `1e-12` in constraint values.
Every C2 run matched all 31 tables of 57 atoms and all printed
constraint strengths. C2 used 30 inner iterations, Z1 used 10.

### Separating OT drift from the vdW change

On ileqm, use `cp2k/2026.2.3` (`57da755`) as the installed reference,
not the version string `2026.2.1` in the banner. The data files
`BASIS_MOLOPT`, `BASIS_MOLOPT_UCL`, `GTH_POTENTIALS` and
`vdW_kernel_table.dat` were byte-identical. The physics comparison
includes solver changes since `57da755`. The performance-only control
is instead `ddb1ee0`, including the ifx shared-window correction.

On identical fixed-work C2 inputs at 2 × 32, the first printed OT
energy deviation from `57da755` occurs at step 12, just after the
first nonzero constraint strength. Isolate the OT session with the
same ifx build of `01ce12e` and the same 30-step input. The last row
used a separately linked diagnostic object in scratch; there is no
production switch for this experiment.

| OT computation | Density matrix | \|ΔE\| (Ha) | max \|ΔF\| (Ha/bohr) | max \|Δconstraint\| |
| --- | --- | ---: | ---: | ---: |
| Resident | Resident | 1.461e-8 | 6.115e-7 | 3.166e-6 |
| Resident | DBCSR (`CP2K_HPC_OT_DM=0`) | 1.461e-8 | 6.115e-7 | 3.166e-6 |
| DBCSR | DBCSR | 6.82e-13 | 1e-11 | 3e-12 |

The density-matrix-only change leaves the original discrepancy intact.
Removing the resident OT session brings C2 back to rounding agreement.
All 31 tables of 57 printed populations and spins agree. This initially
localized the cluster 2 × 32 discrepancy to the OT session rather than
the density-matrix update or vdW changes. Z1 additionally uses the
[cell-centred Neumann-Z discretization](neumann-z.md).

Subsequent operator attribution explains **why the resident OT trajectory
differs and why that difference is a numerical accuracy improvement rather
than a regression**, leading to single-path unification in `dev`:

* **Installed `2026.2.3` (`57da755`) / pre-unification DBCSR OT vs. unified
  production `dev`**: Both `2026.2.3` (`57da755`) and pre-unification
  `src/qs_ot.F` (`qs_ot_get_p`) estimated `λ_max(P)` with
  `arnoldi_extremal(..., threshold=1.0E-03_dp)`. Because
  `arnoldi_methods.F` / `arnoldi_data_methods.F` test an unscaled residual,
  small spiked `P = X^T S X` matrices declare premature convergence.
  Production resident OT (`src/ot/ot_minimizer.cpp`, `certified_psd_max_ev`)
  already used certified upper bounds (`min(||P||_F, ||P||_1, tr(P))`
  tightened by Collatz-Wielandt iterations) and joint value + gradient Taylor
  certification (`cp2k::ot::taylor_order_for_bound` in
  `src/ot/ot_linalg_kernels.hpp`). Production `dev` removes `arnoldi_extremal`
  from `src/qs_ot.F` (`qs_ot_get_p`), replacing it with
  `dbcsr_frobenius_norm` (tightened by `dbcsr_gershgorin_norm` only when
  needed and skipped for `MAX_TAYLOR < 0`) and routing `decide_strategy`
  through the same `cp2k_hpc_ot_taylor_order` decision function.
* **Cluster `2 × 32` independent confirmation (`57da755` vs. pre-patch
  resident `dev` `fefa3a3`, C2 30 OT steps; pre-unification diagnostic, not
  cluster validation of the `src/qs_ot.F` patch)**: On `ileqm` at `2 × 32`
  ranks, default `MAX_TAYLOR 4` gave `|ΔE| = 1.460694e-8` Ha,
  `max |ΔF| = 6.1147e-7` Ha/bohr, and `max |Δconstraint| = 3.165613e-6`
  between `57da755` and `fefa3a3`. Adding `MAX_TAYLOR -1` to both inputs
  reduced those differences to `6.82e-13` Ha, `1e-11` Ha/bohr, and
  `5e-12` with all 30 printed OT step energies identical, while `fefa3a3`
  resident OT produced the identical final energy `-1147.091367848349137` Ha
  with both `MAX_TAYLOR 4` and `MAX_TAYLOR -1`.
* **Local 8 × 2 step-by-step attribution (diagnostic scratch libraries,
  not run on `ileqm`)**: On local 8 MPI × 2 OpenMP runs of the 201-atom C2
  `ENERGY_FORCE` input at default `MAX_TAYLOR 4`, all inputs and
  intermediates (`C0`, `SC0`, `HC`, `PSC0`, `GX`, `HE_J`, DIIS metadata,
  `X`, `SX`, `P`) agree to `1e-12`–`1e-16` through global OT step 11 (first
  step of the second CDFT outer iteration, `P` `||.||_F^2` difference
  `+1.660e-16`). Inside `qs_ot_get_p` at step 11, pre-fix DBCSR
  `arnoldi_extremal` reported converged upper bounds `3.556e-5` (spin 1,
  true `λ_max = 1.197e-2`, 336.6× underestimate) and `3.105e-5` (spin 2,
  true `6.943e-3`, 223.6× underestimate), selecting Taylor order `N = 2`
  (~`2.381e-9` error in `cos(sqrt(P))`, `4.733e-9` in `cos^2` vs
  `EPS_TAYLOR = 1e-16`) and causing the step-12 printed energy deviation
  (`1.7e-9` Ha). Resident OT certifies `1.197e-2` and takes exact `dsyevd` at
  step 11, while still taking certified `N = 4` Taylor on later smaller steps
  (steps 16–18); `MAX_TAYLOR -1` vs default `MAX_TAYLOR 4` in resident OT
  agrees to `0` Ha over 20 steps.
* **Post-unification cluster `2 × 32` acceptance (C2 fixed 30 OT steps, base
  build `8906662` + separately compiled unified OT objects)**: Recompiling
  the unified OT sources (`src/ot/*`, `src/qs_ot{_hpc,}.F`) on `ileqm`
  against the read-only `8906662` build produced two relinked libraries
  paired with `contract/cp2k.psmp` on identical `C2` inputs (`d94ca0ed...`):
  - **Unified resident vs. `contract` (`a0f2817a...`, `44.798 s` vs `44.961 s`)**:
    `30/30` OT steps, `|ΔE| = 2.28e-13` Ha (`-1147.091367848348909` vs
    `-1147.091367848349137`), `max |ΔF| = 1.00e-11` Ha/bohr (`RMS 4.09e-13`),
    `max |Δconstraint| = 1.00e-12`, all 31 tables equal, zero printed OT
    step diffs (`6 ot_hpc_session_init`, `30 ot_hpc_update_orbitals`,
    `12 dbcsr_frobenius_norm`, `0 arnoldi_extremal`).
  - **Unified DBCSR (`ot_hpc_session_init` bypassed, `45.431 s`) vs. unified
    resident**: `30/30` OT steps, `|ΔE| = 4.55e-13` Ha
    (`-1147.091367848349364`), `max |ΔF| = 1.00e-12` Ha/bohr (`RMS 4.15e-14`),
    `max |Δconstraint| = 2.00e-12`, all 31 tables equal, zero printed OT step
    diffs (`72 qs_ot_get_p`: `37 p2m_diag / 35 p2m_taylor`, `72
    dbcsr_frobenius_norm`, `37 dbcsr_gershgorin_norm`, `0 arnoldi_extremal`;
    `2.27e-13` Ha vs `contract`).
* **Local 8 × 2 fixed 30-step C2 ablations (vs. local 8 × 2 resident OT)**:
  Using separately linked DBCSR-only overrides (`ot_hpc_session_init`
  bypassed in scratch) against local 8 × 2 resident OT:
  1. Pre-fix `src/qs_ot.F` (`MAX_TAYLOR 4`, 33 `p2m_diag` / 39 `p2m_taylor`
     calls): reproduced `|ΔE| = 1.461e-8` Ha, `max |ΔF| = 6.115e-7` Ha/bohr,
     `max |Δconstraint| = 3.166e-6`, first printed OT diff at step 12 (`1.7e-9` Ha).
  2. DBCSR with `MAX_TAYLOR -1` (72 `p2m_diag` / 0 `p2m_taylor`):
     `|ΔE| = 0` Ha, `max |ΔF| = 1e-11` Ha/bohr, `max |Δconstraint| = 5e-12`,
     no printed OT step diffs over 30 steps.
  3. Unified `src/qs_ot.F` (DBCSR-only bypass relink against the newly built
     `qs_ot` object, keeping `MAX_TAYLOR 4`, `37 p2m_diag / 35 p2m_taylor`,
     `72 dbcsr_frobenius_norm`, `37 dbcsr_gershgorin_norm`,
     `0 arnoldi_extremal`): `|ΔE| = 9.09e-13` Ha, `max |ΔF| = 1.00e-12`
     Ha/bohr (`RMS 4.17e-14`), `max |Δconstraint| = 2.00e-12`, and zero printed
     OT step diffs across all 30 steps; wall-time or speed claims are not
     attached to these local diagnostic runs.

For convergence, set `IGNORE_CONVERGENCE_FAILURE .FALSE.`. On the
installed C2 build, simply raising the iteration limits let Broyden
BT1 jump from `-0.008749793550` to `-1.175785615631` after the fifth
CDFT step. The subsequent electronic solve failed. Use the **same**
stabilized input on both builds: SD with `STEP_SIZE -0.12`, CDFT
`MAX_SCF 10`, unchanged `TARGET 194` and `EPS_SCF 1e-3`, electronic
`EPS_SCF 1e-7` in both loops with limits 150 and 3. Z1 retains its
electronic `EPS_SCF 1e-6`, with limits 100 and 3. Start from atomic
densities without a restart. Compare terminal observables and iteration
counts separately; the capped 30/10-step runs cannot establish convergence.

### Converged comparison with the installed 2026.2.3

Both runs in each row used identical input bytes, the installed data
directory and automatic PW placement on 2 × 32 ranks. These are single
end-to-end comparisons of `57da755` → `fefa3a3`, including different
builds and all intervening changes. Force errors are over 603 Cartesian
components in Ha/bohr.

| Case | OT steps | Wall (s) | Savings | \|ΔE\| (Ha) | max \|ΔF\| | RMS ΔF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 318 → 328 | 532.393 → 446.875 | 16.06% | 8.969e-9 | 3.864e-6 | 4.287e-7 |
| Z1 | 117 → 117 | 505.041 → 257.809 | 48.95% | 5.207e-7 | 3.560e-6 | 3.320e-7 |

C2 energies were `-1147.091084386304601` and `-1147.091084377335847`
Ha. Both builds converged in three CDFT iterations. The terminal
populations were `193.999550253969` and `193.999627509384`, both within
`1e-3` of 194; multipliers were `-0.010287420448` and `-0.010291919150`.
All 57 final atomic charge and spin rows matched at printed precision.
Z1 energies were `-1147.049814477825066` and `-1147.049814998501233`
Ha. This is vacuum with a charged slab and a planar Dirichlet constraint.
The CuPc inputs requested forces, not stress. With the separate dimer
fixture at 2 × 2 ranks across two nodes, all four comparisons against
the installed build matched eight SCF steps, with maximum differences
`5.7e-14` Ha, zero in the printed forces and `1e-8` bar in stress.

The main Z1 change is in `pw_poisson_solve` (rank mean 241.330 → 9.580 s).
On C2, `cdft_constraint_integrate` fell from 57.588 to 7.565 s. Compare
the enclosing `qs_vxc_create` for XC plus nonlocal vdW: 196.569 → 195.194 s
on C2 and 136.393 → 130.091 s on Z1. The vdW timer now includes deferred
XC divergence on slabs, and by itself increased from 132.509 to 169.570 s
and 90.324 to 110.615 s. The paired forward FFT timer also increased.
The next performance comparison should hold the FFT library fixed and
measure those paired transforms separately. The large fixed-work 8 × 8
gain above is distinct from the installed-build time to convergence.
