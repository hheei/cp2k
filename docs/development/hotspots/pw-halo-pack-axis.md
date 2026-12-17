# `cp2k::pw::pack_3d_box_dp` via `halo_pack_3d`: X vs. Y Axis Split

* **Subject**: [`cp2k::pw::pack_3d_box_dp`](../../../src/pw/pw_ops.cpp#L67-L102) reached through [`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1227-L1253) from [`transfer_rs2pw_distributed`](../../../src/pw/realspace_grid_types.F#L1552-L1574) and [`transfer_pw2rs_distributed`](../../../src/pw/realspace_grid_types.F#L2324-L2332).

**Y takes 67.48% of halo packing time despite only 4.19% of the row/plane
copy operations.** In C2 (`2×32`, RS `8×8×1`), X takes 1.73 times longer
per byte, but Y moves 3.58 times more bytes because its planes include both
X halos. There is no Z exchange. The [Y exchange trial](pw-halo-y-exchange.md) measured
packing, communication and restoration together.

## Question and Scope

In the [post-halo `RES_NEW` profile](memcpy-after-halo.md#where-the-remaining-copies-come-from) (`libcp2k.so.2026.2.1` SHA-256 `316d199b5716c23033cf02503807d62f2e48916c1d74e33179e15b92caa0af0f`), `halo_pack_3d -> pack_3d_box_dp` accounts for **4,157 hits / 12,681,484,649 self cycles (`42.05%` of `__intel_avx_rep_memcpy` self, `2.41%` of pooled `cycles:u`)**.

Explicit exclusions for this denominator (`12,681,484,649` cycles = `100.00%`):
* Excludes `unpack_3d_box_dp` (`6,477,378,591` cycles, `21.48%` of `memcpy` self: `halo_unpack_copy_3d` `18.70%` + direct RS↔PW `2.78%`).
* Excludes direct `transfer_{rs2pw,pw2rs}_distributed_` calls to `pack_3d_box_dp` without `halo_pack_3d` (`431` hits / `1,377,144,415` cycles, `4.57%` of `memcpy` self).
* LBR weights `__intel_avx_rep_memcpy` self cycles only; inline scalar/AVX instructions, `libiomp5` fork/barrier time, MPI transfer time, and `clock_gettime` overhead sit outside this metric.

## LBR + `objdump` Branch Attribution (`RES_NEW`, `316d199b...`)

In `RES_NEW`, outer `brstack` callers (`0x55ad103`/`0x55ae061` in `transfer_rs2pw_distributed_`; `0x55bb621`/`0x55bbd06` in `transfer_pw2rs_distributed_`) sit outside the `DO idir` loops' inner `halo_pack_3d` wrapper (`0x55bf7b0..0x55bf933`, callsite `0x55bf91f`), so outer callsite addresses alone mix `idir=1` and `idir=2`. Instead, [`pack_3d_box_dp`](../../../src/pw/pw_ops.cpp#L74-L101) branches cleanly at ELF `0x5ce4f8c`:

```asm
5ce4f4d: cmp r9d, r14d          # bx == nx_s ?
5ce4f50: jne 5ce4f80
5ce4f52: cmp r11d, r8d          # by == ny_s ? -> 5ce4f66: whole-box memcpy (0 halo_pack_3d hits)
...
5ce4f8c: cmp r13d, r14d         # bx == nx_s ?
5ce4f8f: jne 5ce5060            # NOT taken -> plane loop (pb = bx*by*8): .extracted.17 (5ce77f0..b49) / base (5ce51b7..28b)
                                # TAKEN     -> row loop   (rb = bx*8):    .extracted    (5ce76b0..7ef) / base (5ce5343)
```

Mapping every `br[0]` address inside `pack_3d_box_dp` (ranks `0, 31, 32, 63` pooled from [the `RES_NEW` LBR capture](memcpy-after-halo.md); `r-xp` bias `from_ip - lib_base + 0x225c000`) gives a **100% unambiguous (`0` unresolved)** split between the plane branch (`bx == nx_s`) and row branch (`bx != nx_s`):

| Code path (`RES_NEW` `pack_3d_box_dp`) | Axis (`probe`-verified) | `br[0]` ELF callsites | Hits | Period (cycles) | Share of `halo_pack_3d -> pack_3d_box_dp` | Share of `memcpy` self (`30.16B`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `.extracted.17` (`bx == nx_s`, `box_pts >= 65536`) | **`idir=2` (Y)** | `0x5ce7{94e,9b2,a11,a6a}` | 2,715 | 8,368,621,815 | 65.99% | 27.75% |
| `base` (`bx == nx_s`, `box_pts < 65536`) | **`idir=2` (Y)** | `0x5ce5{1b7,1fc,245,28b}` | 193 | 517,744,220 | 4.08% | 1.72% |
| **Subtotal `bx == nx_s` (plane-by-plane)** | **`idir=2` (Y)** | | **2,908** | **8,886,366,035** | **70.07%** | **29.47%** |
| `.extracted` (`bx != nx_s`, `box_pts >= 65536`) | **`idir=1` (X)** | `0x5ce77ac` | 888 | 2,667,433,346 | 21.03% | 8.85% |
| `base` (`bx != nx_s`, `box_pts < 65536`) | **`idir=1` (X)** | `0x5ce5343` | 361 | 1,127,685,268 | 8.89% | 3.74% |
| **Subtotal `bx != nx_s` (row-by-row)** | **`idir=1` (X)** | | **1,249** | **3,795,118,614** | **29.93%** | **12.58%** |
| **Total `halo_pack_3d -> pack_3d_box_dp`** | `idir=1,2` | All above (`0` unattributed) | **4,157** | **12,681,484,649** | **100.00%** | **42.05%** |

By outer transfer phase inside `halo_pack_3d -> pack_3d_box_dp`:
* `transfer_rs2pw_distributed_` (`0x55ad103` down, `0x55ae061` up): `2,081` hits / `6,194,122,636` cycles (**48.84%**): `Y` `1,471` hits / `4,358,578,091` (`34.37%`), `X` `610` hits / `1,835,544,545` (`14.47%`).
* `transfer_pw2rs_distributed_` (`0x55bb621` down, `0x55bbd06` up): `2,076` hits / `6,487,362,013` cycles (**51.16%**): `Y` `1,437` hits / `4,527,787,944` (`35.70%`), `X` `639` hits / `1,959,574,069` (`15.45%`).

By sampled rank (same ordering on all 4 ranks, negligible cross-rank variance):
* `r0`: Y `2,295,900,306` (`744` hits) vs. X `981,192,721` (`321` hits) -> `70.06%` Y
* `r31`: Y `2,185,266,730` (`710` hits) vs. X `837,341,555` (`282` hits) -> `72.30%` Y
* `r32`: Y `2,177,223,409` (`718` hits) vs. X `990,007,785` (`315` hits) -> `68.74%` Y
* `r63`: Y `2,227,975,590` (`736` hits) vs. X `986,576,553` (`331` hits) -> `69.31%` Y

Direct `transfer_*` callers (outside `halo_pack_3d` denominator): `direct_rs2pw` (`247` hits, `793,124,736` cycles) executes exclusively at row-loop `0x5ce5343`; `direct_pw2rs` (`184` hits, `584,019,679` cycles) executes exclusively at plane-loop `0x5ce51b7..28b`.

## Focused Runtime Probe Confirmation (`C2` `2×32`, `956744`)

To confirm both the `(bx == nx_s) <-> (idir == 2)` bijection and cumulative wall-clock time without line-level instrumentation, a callsite probe in isolated scratch wrapped the 4 `halo_pack_3d` call sites inside `transfer_rs2pw_distributed` and `transfer_pw2rs_distributed` with `clock_gettime(CLOCK_MONOTONIC)` and `(mode, idir, bx==nx_s)` counters, linked into a scratch `libcp2k.so.2026.2.1` (SHA-256 `395f740d93ac9e3e425163e3961df07189195f815d70f662cea00bc83a08afd8`) on top of `RES_NEW` (`C2` `2×32`, `OMP_NUM_THREADS=1`, fixed 30 OT steps).

* **Numerical check**: `C2-hotcheck-RES_NEW-axis-probe` ran `ENERGY_FORCE`
  and finished in 41.476 s. Its energy was `-1147.091367848349364 Ha`.
  Comparing the raw `FORCES|` and constraint records with both uninstrumented
  `C2-hotcheck-RES_NEW_{1,2}` runs gave maxima of `6.82e-13 Ha` for energy,
  `1e-11 Ha/bohr` for 603 force components and `2e-12` for 34 constraints.
  All 30 OT energies and 31 atomic charge tables agreed at printed precision.
* **Exact bijection (`0` crossovers out of `130,048` calls across all 64 ranks)**: every `idir=1` call has `bx != nx_s` (`full=0`, `empty=0`); every `idir=2` call has `bx == nx_s` (`by != ny_s`, `full=0`, `empty=0`); `idir=3` has `0` calls. Every rank `0..63` sees identical `calls=508` and identical byte/op counts per `(mode, idir)`.

The probe derives the number of source-level `memcpy` operations from each
box's dimensions. Times are sums over ranks, **not** elapsed job time.
Per rank the means were 0.335 s for X and 0.694 s for Y. Throughput is
payload bytes divided by summed pack time, not measured DRAM bandwidth.

### All-64-Rank Aggregate (`calls=130,048`, `bytes=224.222 GB`, `ops=437,043,200`, `wall=65,866.65 ms`)

| Phase & axis | Calls (`bx==nx_s` / `bx!=nx_s`) | Bytes (`%`) | `std::memcpy` ops (`%`) | Mean op size `[min, max]` | Cumulative pack wall (`%`) | GB / rank-second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rs2pw` `idir=1` (X) | 32,512 (`0` / `32,512`) | 24,475,852,800 (10.92%) | 209,356,800 (47.90%) | 116.9 B `[16, 216]` | 10,288.07 ms (15.62%) | 2.38 |
| `rs2pw` `idir=2` (Y) | 32,512 (`32,512` / `0`) | 87,634,944,000 (39.08%) | 9,164,800 (2.10%) | 9,562.1 B `[1360, 18360]` | 22,349.90 ms (33.93%) | 3.92 |
| `pw2rs` `idir=1` (X) | 32,512 (`0` / `32,512`) | 24,475,852,800 (10.92%) | 209,356,800 (47.90%) | 116.9 B `[16, 216]` | 11,130.86 ms (16.90%) | 2.20 |
| `pw2rs` `idir=2` (Y) | 32,512 (`32,512` / `0`) | 87,634,944,000 (39.08%) | 9,164,800 (2.10%) | 9,562.1 B `[1360, 18360]` | 22,097.82 ms (33.55%) | 3.97 |
| **`TOTAL idir=1` (X)** | **65,024 (`0` / `65,024`)** | **48,951,705,600 (21.83%)** | **418,713,600 (95.81%)** | **116.9 B `[16, 216]`** | **21,418.93 ms (32.52%)** | **2.29** |
| **`TOTAL idir=2` (Y)** | **65,024 (`65,024` / `0`)** | **175,269,888,000 (78.17%)** | **18,329,600 (4.19%)** | **9,562.1 B `[1360, 18360]`** | **44,447.72 ms (67.48%)** | **3.94** |

### Pooled 4 LBR-Sampled Ranks (`r0, r31, r32, r63`: `calls=8,128`, `bytes=14.014 GB`, `ops=27,315,200`, `wall=4,149.51 ms`)

| Axis | Bytes (`%`) | `memcpy` ops (`%`) | Cumulative probe wall (`%`) | LBR `memcpy` self cycles (`%`) |
| --- | ---: | ---: | ---: | ---: |
| `idir=1` (X) | 3,059,481,600 (21.83%) | 26,169,600 (95.81%) | 1,361.06 ms (32.80%) | 3,795,118,614 (29.93%) |
| `idir=2` (Y) | 10,954,368,000 (78.17%) | 1,145,600 (4.19%) | 2,788.45 ms (67.20%) | 8,886,366,035 (70.07%) |

Note why `idir=2` (Y) dominates by `3.58×` in bytes: in [`pw-pack-3d-box.md`](pw-pack-3d-box.md), because X swaps before Y in `pw2rs` (`halo_swapped(1)=.TRUE.`) and `rs2pw` sets `lb_send(1):ub_send(1) = rs%lb_local(1):rs%ub_local(1)`, Y-halo boxes span full local X width including both X halos (`nx_s = 85` on Grid 1, `75` on Grid 2) while X-halo boxes span only interior Y (`27` on Grid 1, `15` on Grid 2). Thus Y already holds `78.17%` of packed bytes (`123.4M` of `219.0M` points/phase are X×Y corner relays). Meanwhile, per-rank probe `wall_ns` ranges `[143.4, 179.1]` ms (`rs2pw X`), `[288.0, 391.2]` ms (`rs2pw Y`), `[163.7, 184.6]` ms (`pw2rs X`), and `[335.6, 352.5]` ms (`pw2rs Y`), averaging `1.029 s/rank` across 64 ranks (inclusive of `halo_pack_3d` OpenMP 1-thread setup and `2 × clock_gettime` per call).

## Reproducibility Commands

* **Static branch check against `RES_NEW` `libcp2k.so.2026.2.1` (`316d199b...`)**:
  ```bash
  objdump -d -M intel --start-address=0x5ce4ea0 --stop-address=0x5ce53f0 libcp2k.so.2026.2.1
  objdump -d -M intel --start-address=0x5ce76b0 --stop-address=0x5ce7b50 libcp2k.so.2026.2.1
  ```
* **Scratch artifacts**: `tmp/phase2c/otcheck/perf-after-halo/r*.memcpy_lbr.jsonl.gz`
  and `tmp/phase2c/otcheck/halo-axis-probe/{axis_probe.c,run_probe.sh,axis_summary.json}`.
  Use `C2-hotcheck-RES_NEW-axis-probe.cp2k.out` for numerical comparison.

## Decision

Keep the C++ row kernel. The Y pack copies account for 1.69% of sampled user
cycles versus 0.72% for X. Direct Y receives saved 0.188 s in PW→RS,
with no clear reduction in total wall time and higher peak RSS.
