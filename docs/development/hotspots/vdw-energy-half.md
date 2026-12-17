# Reciprocal-space work distribution: `vdW_energy_half`

**Reject uneven point counts as the explanation for the C2 imbalance.**
The slowest rank processed one fewer ray than the fastest. Counts differed
by 0.16%, while elapsed time normalized by work varied by a factor of 2.02.
The spline indices visited correlate with elapsed time; the measurements
do not isolate a cache or socket effect. Keep the existing partition.

## Sampled edge and central ranks

Each percentage is a share of that rank's sampled `cycles:u` at 997 Hz.
The last column is the enclosing CP2K timer over all 64 ranks, in seconds.
The [perf1](../cupc-ileqm-scaling.md#representative-rank-hardware-counters-and-lbr-callgraphs)
call graphs and [C2-64](README.md#capture-c2-64) capture used `fefa3a3`
(`a0f2817a…`) in separate runs. [RES_NEW](memcpy-after-halo.md) (`316d199b…`)
includes the OT and halo fixes. The paired percentages show `vdw_contract<4>`
and `cp2k_hpc_vdw_energy_half.extracted`, not inclusive caller costs.

| Case and capture | Rank 0 | Rank 31 | Rank 32 | Rank 63 | Mean / max (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 `perf1`, inclusive | 3.21% | 1.84% | 1.89% | 3.76% | 1.159 / 1.669 |
| C2-64, contraction | 1.84% + 1.26% | 0.92% + 0.92% | 1.02% + 0.96% | 2.41% + 1.32% | 1.168 / 1.672 |
| C2 `RES_NEW`, contraction | 1.93% + 1.47% | 0.90% + 1.02% | 1.01% + 1.01% | 2.60% + 1.43% | 1.159 / 1.677 |
| Z1 `perf1`, inclusive (10 OT) | 4.47% | 2.74% | 2.94% | 5.44% | 1.005 / 1.404 |

## Work per rank

For the 18 × 18 × 30 Å C2 cell at 350 Ry, the [ray partition](../../../src/qs_dispersion_nonloc.F#L1575-L1590)
splits `ny × (nz/2 + 1) = 216 × 181 = 39,096` contiguous rays.
[The contraction](../../../src/qs_dispersion_nonloc_ops.cpp#L523-L607) evaluates
all 216 X modes per ray: modes 0 and 108 use `vdw_contract<2>`, while 107
positive/negative pairs use `vdw_contract<4>`. The 175 Ha cutoff does not
prune this loop. The spline range check guards the table bounds.

| Ranks | Rays | X modes | Paired calls | Endpoint calls |
| --- | ---: | ---: | ---: | ---: |
| 0–55 | 611 | 131,976 | 65,377 | 1,222 |
| 56–63 | 610 | 131,760 | 65,270 | 1,220 |

## All-rank C2 probe

A wrapper around `cp2k_hpc_vdw_energy_half` timed 31 calls per rank, leaving
both the C++ loop and the contraction unchanged. It used the C2-64 launch
and input (30 OT steps, two nodes, 32 ranks per node) with an instrumented
`fefa3a3` library (`4613ead9401d489df287c234cd080e0afa613a3a5da3e1acdd1a8ee8395cabf7`).
The aggregate is in `tmp/phase2c/otcheck/vdw-half-probe/vdw_half_summary.json`.

The wrapper measured **1,159.77 ms mean, 805.43 ms minimum and 1,623.57 ms
maximum** (max/mean 1.400). The last column divides total wrapper time by
`31 × paired calls per invocation`. It includes endpoint modes, interpolation
and other work in the enclosing routine; it is not an isolated kernel timing.
The cutoff column describes geometry only.

| Rank (`ky` range) | Rays (paired calls) | Points ≤175 Ha | Distinct spline indices (range) | Consecutive repeats | Total (ms) | First (ms) | Normalized (ns) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r0` (`[0, 3]`) | 611 (`65,377`) | 94,255 (71.4%) | 449 (`0..449`) | 4,823 | 1,376.15 | 41.41 | 679.01 |
| `r4` (`[13, 16]`) | 611 (`65,377`) | 87,925 (66.6%) | 411 (`38..449`) | 5,765 | 1,431.21 | 42.99 | 706.18 |
| `r15` (`[50, 54]`) | 611 (`65,377`) | 62,349 (47.2%) | 327 (`147..474`) | 8,072 | 1,252.39 | 37.91 | 617.95 |
| `r16` (`[54, 57]`) | 611 (`65,377`) | 67,938 (51.5%) | 321 (`157..478`) | 7,813 | 985.24 | 30.31 | 486.13 |
| `r28` (`[94, 97]`, fastest) | 611 (`65,377`) | 8,274 (6.3%) | 252 (`272..524`) | 11,644 | **805.43** | 25.23 | **397.41** |
| `r31` (`[-108, 107]`) | 611 (`65,377`) | 0 (0.0%) | 241 (`308..548`) | 12,642 | 824.57 | 25.70 | 406.86 |
| `r32` (`[-108, -105]`) | 611 (`65,377`) | 0 (0.0%) | 242 (`308..550`) | 12,385 | 928.74 | 28.48 | 458.26 |
| `r47` (`[-58, -54]`) | 611 (`65,377`) | 58,365 (44.2%) | 323 (`157..480`) | 8,368 | 1,153.54 | 35.48 | 569.18 |
| `r59` (`[-17, -14]`, slowest) | **610** (`65,270`) | 91,314 (69.3%) | 411 (`40..451`) | 5,343 | **1,623.57** | 48.00 | **802.41** |
| `r63` (`[-4, -1]`) | **610** (`65,270`) | 86,554 (65.7%) | 447 (`2..449`) | 5,614 | 1,596.81 | 47.78 | 789.18 |

Across all ranks, elapsed time correlated with the number of distinct spline
indices (`r = +0.9391`) and inversely with consecutive repeats (`r = −0.9277`).
Rank 0 touched 449 indices versus 241 for rank 31. The probe found no
subnormals in `thetas_h`. Node means differed by 7.1% (1,119.83 vs 1,199.71 ms).
Neither this probe nor the [instruction profile](vdw-contract-4.md) measured
L2/LLC misses. Z1 has only the sampled-rank comparison above.

Against `C2-contract-2-64-slab-full-a`, the probe differed by `2.27e-13 Ha`
in total energy, at most `1e-12 Ha/bohr` across 603 force components and
`1e-12` across 34 constraints. Printed OT energies, constraint strengths and
all 31 atomic tables matched. The enclosing `vdW_energy_half` timer was
1.178/1.641 s (mean/max), versus 1.168/1.626 s in the control.
