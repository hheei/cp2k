# Charged CuPc+ice: what PW and vdW can share

**Share the exchange mechanism, not a mandatory frequency ordering.**
The useful boundary is between the FFT stages that produce and consume a
distributed intermediate. A common transport need not dictate the FFTW
strides, which rank owns a frequency, or the operator applied to that
frequency.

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
