# Grid integration: `plane_int_entry<3>`

**Keep the original reduction.** Four-way packing preserved its addition
tree but did not consistently improve performance. On C2 `plane_int_entry<3>`,
tail loads miss L1/L2 more often per vector load than `main`, yet `97.7%` of
sampled long-latency `grid` loads (`ldlat=20`, observed `weight >= 24`) resolve
in `L2 hit` (`42.95%`), `LFB hit` (`33.61%`), or `L1 hit` (`21.16%`), with only
`10` `L3 hit` (`2.07%`) and `1` `Local RAM` (`0.21%`) samples (`insufficient` for
DRAM attribution; `weight` is load age, not core stall time).

The [integrate specialization](../../../src/grid/cpu/grid_cpu_factorized_kernels.hpp#L519-L620)
uses 16 independent `vec8_hsum` reductions. It is reached through
`grid_integrate_task_list` and `grid_cpu_factorized_plane_int`.

## C2-64: test the main-loop hypothesis

[Capture C2-64](README.md#capture-c2-64) recorded 5,186 samples in this
function. Its pooled period sum was 15,501,599,781 out of 563,912,025,814
user cycles on the four sampled ranks (2.75%). Offsets are relative to
`0x5c8d080`; percentages below use the function's pooled period sum.

| Region | Offset | Share |
| --- | --- | ---: |
| Main X loop, including setup and exit | `+0x600..+0x7ff` | 32.82% |
| Horizontal sums | `+0x0c0..+0x24a` | 25.22% |
| `cxy_out` accumulation | `+0x24e..+0x367` | 6.69% |
| Masked tail, fewer than 8 elements | `+0x801..+0x915` | 16.77% |
| 8-element tail | `+0x4d7..+0x5f3` | 11.61% |
| Per-row initialization | `+0x36d..+0x4d2` | 6.51% |
| Entry and exit | | 0.39% |

The main loop **body alone** (`+0x670..+0x7be`) represents 30.24%, included
in the first row. The hottest load and extract are in different regions:

```asm
; Intel syntax, offsets from plane_int_entry<3>
+0x67d  vmovupd       zmm2, [rdx+r13]       ; 4.71%, main loop
+0x0f8  vextractf64x4 ymm0, zmm16, 0x1      ; 4.34%, horizontal sum
```

The samples do not establish memory latency as the cause. Test packing
independent sums while preserving the [original reduction tree](../../../src/grid/cpu/grid_cpu_factorized_kernels.hpp#L74-L99):
first pair lanes four apart, then two apart, then adjacent. Directly using
the existing `vec8_hsum4` would change the addition order.

## Tree-preserving packed reduction A/B (synthetic LP=3 replay)

**Question:** Can packing the 16 `vec8_hsum` reductions per `ji` iteration in
`plane_int_entry<3>` into four AVX2 `vec8_hsum4_exact` calls—strictly keeping
the `((0+4)+(2+6)) + ((1+5)+(3+7))` addition order—reduce kernel cycles/call or
`ns/call`?

**Build and variant:** Scratch microbenchmark (`tmp/phase2c/affinity/ab-hsum/`)
compiled and executed on `ileqm` node `comput26` (2× Xeon Gold 6326) with the
contract C++ release flags (`icpx 2026.2.0 --gcc-toolchain=/public/share/lmxu/share/gcc-12.4.0 -std=gnu++20 -fPIC -O3 -xHOST -fp-model=precise -fno-math-errno -DNDEBUG`; `plane_impl` enables `#pragma clang fp contract(fast)` under `__clang__`):

* **Baseline (`tu_base.o`):** unmodified `plane_int_entry<3>` from
  [grid_cpu_factorized_kernels.hpp](../../../src/grid/cpu/grid_cpu_factorized_kernels.hpp).
* **Variant (`tu_var.o`, distinct namespace `cp2k_var::grid`):** adds
  `vec8_hsum4_exact` (`vextractf64x4` + `vaddpd`, `vperm2f128` `0x20`/`0x31` +
  `vaddpd`, `vunpcklpd`/`vunpckhpd` + `vaddpd`, `_mm256_permute4x64_pd` `0xD8`),
  selected only when `LP == 3`.

**Input and method (synthetic LP=3 fixture, not a real `.task` trace or converged CP2K run):**

* *Bitwise verification:* negative-control reduction test on
  `{1e16, 1.0, -1e16, 0.25, 0.5, 2.0, -0.5, -1.0}` (`verify_hsum4_tree_selftest`),
  plus `memcmp` on all 32 `cxy_out` `double`s across 211 synthetic LP=3 tasks
  (`nj=2..20`, `span=4..40`, wrapped `secx`, including 54 cancellation tasks).
* *Timing:* single pinned core (`srun --exact -N1 -n1 -c1 -w comput26 --cpu-bind=cores`),
  200-call warmup then 25 interleaved `ABBA` blocks (50 samples/arm,
  2,500–8,000 calls/sample) recording `CLOCK_MONOTONIC_RAW` `ns/call` and
  `__rdtscp` TSC cycles/call over 5 fixed shapes plus a 32-task mixed stream
  (~4 MB grid buffer), followed by standalone `perf stat -e cycles:u,instructions:u`
  (`--only=base` vs `--only=var`, 400,000 mixed calls each).

**Observations:**

* *Bitwise numerical check:* negative control **PASS** (`vec8_hsum` and
  `vec8_hsum4_exact` both yield `2.25` [`0x4002000000000000`], whereas existing
  `vec8_hsum4` loses lower terms and gives `4.0` [`0x4010000000000000`]). Full
  kernel check **PASS** (`211/211`, 0 differing bits).
* *Disassembly (`objdump -d -C -Mintel`, inlined `plane_int_entry<3>`):*
  * Baseline (`493` instructions, `sub rsp, 0x48`): `icpx` **already pairs**
    consecutive `vec8_hsum` calls into `8 × vhaddpd xmm` with zero `cx_r`
    stack spills (`32` `vextract*`, `2` `vinsert*`, `8` `vhaddpd`; 42
    lane-crossing/horizontal ops total).
  * Variant (`483` instructions, `sub rsp, 0x40`): reduces `vextract*`
    (`32 -> 20`), retains all `16 × vextractf64x4`, emits `10` `vinsert*`,
    `8` `vperm2f128`, `2` `vshuff64x2`, `8 × vhaddpd` (4 YMM + 4 XMM), and
    `4 × vpunpck*qdq` (`+0x294..+0x2c4`) to pack `cxy_out` (52 total ops vs 42).
* *Pinned single-core timings (25 ABBA blocks = 50 samples/arm):*

| Synthetic fixture | Base med `ns/call` (TSC cyc) | Var med `ns/call` (TSC cyc) | Paired ABBA delta `[p10, p90]` |
| --- | ---: | ---: | ---: |
| `short_seg5_wrap1` (`nj=6, seg=5+1`) | 223.60 (648.4) | 216.94 (629.1) | -2.960% `[-3.085%, -2.875%]` |
| `short_span6` (`nj=6, span=6` tail-only) | 175.16 (507.9) | 171.60 (497.6) | -2.048% `[-2.221%, -1.804%]` |
| `med_span12` (`nj=8, span=12`) | 255.29 (740.3) | 251.02 (727.9) | -1.612% `[-1.899%, -1.227%]` |
| `long_span22` (`nj=12, span=22`) | 481.48 (1396.3) | 491.85 (1426.3) | +2.132% `[+2.065%, +2.284%]` |
| `long_span39_wrap1` (`nj=16, seg=39+1`) | 904.60 (2623.3) | 895.35 (2596.5) | -1.023% `[-1.085%, -0.910%]` |
| `mixed_stream_32tasks` (~4 MB grid) | 661.11 (1917.1) | 651.58 (1889.5) | -1.437% `[-1.534%, -1.331%]` |

* *Standalone `perf stat` (`mixed_stream_32tasks`, 400,000 calls):*
  * Baseline (`--only=base`): `2,215,727,187 cycles:u`, `3,330,733,592 instructions:u`
    (`1.50 IPC`, `697.33 ns/call`).
  * Variant (`--only=var`): `2,219,919,143 cycles:u` (`+0.19%`),
    `3,243,533,750 instructions:u` (`-2.62%`, `1.46 IPC`, `700.10 ns/call`, `+0.40%`).
* *Observation vs. inference:* Measured instructions fall (`-2.0%` static,
  `-2.62%` retired), yet core `cycles:u` slightly increases (`+0.19%`) and ABBA
  deltas swing from `-2.96%` to `+2.13%` across synthetic spans. Inference:
  keeping the `((0+4)+(2+6)) + ((1+5)+(3+7))` tree forces all 16
  `vextractf64x4` instructions and increases lane-crossing/shuffle operations
  (`42 -> 52`) plus register-allocation pressure around `cxy_out`, lowering IPC
  (`1.50 -> 1.46`). Weighting the `-1.44%` synthetic ABBA delta by
  `plane_int_entry<3>`'s `2.75%` share of C2-64 user `cycles:u` (`-0.04%`) is a
  hypothetical cycle-weighted extrapolation for that synthetic mix, not a
  measured full-run wall-time bound.

**Conclusion — Reject** `vec8_hsum4_exact` for `plane_int_entry<3>`: preserves
bitwise equivalence (`211/211`) but fails to reliably lower cycles (`+2.13%`
regression on `long_span22`; `+0.19%` user cycles in `perf stat`). Supersedes
the prior assumption that scalar `vec8_hsum` calls lacked vector pairing—the
baseline compiler already emits `8 × vhaddpd xmm` without stack spills.
The next experiment measures loads and misses on the real workload.

## C2-64 PEBS L1D misses vs. retired loads

**Question:** On real C2 `plane_int_entry<3>`, which grid-reading segment
(`main_loop_body`, `tail_8wide`, or `tail_mask`) triggers L1D misses most
frequently per grid load?

**Build, input and method:** One fixed 30-OT `2×32` C2 contract run
(`runs/C2-haffinity-pebs-2-64-32x1-rs881`, `libcp2k.so.2026.2.1` SHA-256
`a0f2817a...`, `case.inp` SHA-256 `d94ca0ed...`, `CP2K` wall `44.207–44.215 s`,
`ENERGY -1147.091367848349364` Hartree). Simultaneous user-space PEBS
(`precise_ip=3`, `/uppp`, Ice Lake `model 106`) was recorded on ranks `0, 31, 32, 63`
(retaining `h-affinity/pebs-c2/perf.C2.pebs.r{0,31,32,63}.data` on `ileqm`):

* Numerator: `cpu/event=0xd1,umask=0x08,period=20011/uppp` (`MEM_LOAD_RETIRED.L1_MISS`).
* Denominator: `cpu/event=0xd0,umask=0x81,period=400009/uppp` (`MEM_INST_RETIRED.ALL_LOADS`).
* Normalization: `miss/load = (miss_samples × 20011) / (load_samples × 400009)`
  with Poisson ratio SE; `# Total Lost Samples: 0` on every rank. These retired
  load/miss counts are distinct from `cycles:u` and do not measure stall cycles
  or wall-time percentage.

**Observations (4 ranks pooled):**

* *Totals:* Binary-wide user counts were `302,990` L1D miss samples
  (`6,063,132,890`) over `815,387` retired load samples (`326,162,138,483`), or
  `1.859%`. Inside `plane_int_entry<3>` (`0x5c8d080..0x5c8d9cd`; `8.62%` of user
  L1D misses, `2.28%` of user loads): `26,129` miss samples (`522,867,419`) over
  `18,571` load samples (`7,428,567,139`), `7.039% ± 0.068%` (`r0` `7.187%`, `r31`
  `6.991%`, `r32` `6.711%`, `r63` `7.247%`).
* *By operand class:* `25,851 / 26,129` (`98.94%`) of function L1D misses hit the
  16 `vmovupd` `grid` loads (`g0..g3`). `polx` loads record `15` misses / `3,240`
  load samples (`0.023%`), stack reloads (`[rsp...]`) record `0` misses / `7,916`
  load samples (`0` attributed misses—not proof that PEBS skid is completely
  eliminated, since `+0x48b jge` still captures `1,090` macro-fused `cmp [rsp]`
  loads), `row_init` records `155` misses / `4,337` loads (`0.18%`; mostly `+0x38e`
  `movsxd` at `133` / `108`), and `cxy_out` records `108` misses / `3,616` loads
  (`0.15%`, where scalar `poly` `vmovddup` sites have insufficient `ALL_LOADS`
  denominator samples: `0–2` loads vs. `7–31` misses).
* *Grid-reading segments (`grid` loads `g0..g3` isolated vs. `1:1` structural cross-check):*

| Segment (offset range) | Grid miss samples (`×20011`) | Grid load samples (`×400009`) | Raw grid-IP `miss/load` (per-rank range) | `1:1` `(grid+polx)/2` load samples | Structural `miss/load` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `main_loop_body` (`+0x670..+0x7be`) | 12,981 (`259,762,791`) | 1,480 (`592,013,320`) | `43.88% ± 1.20%` (`40.80%–48.29%`) | 1,751 (`700,415,759`) | `37.09%` |
| `tail_8wide` (`+0x4d7..+0x5f3`) | 4,650 (`93,051,150`) | 710 (`284,006,390`) | `32.76% ± 1.32%` (`29.35%–34.63%`) | 779 (`311,607,011`) | `29.86%` |
| `tail_mask` (`+0x801..+0x915`) | 8,220 (`164,490,420`) | 1,406 (`562,412,654`) | `29.25% ± 0.84%` (`27.63%–30.16%`) | 888 (`355,207,992`) | `46.31%` |

* *Raw IP hotspots (`0x5c8d080` base) and intra-block PEBS denominator skew:*
  * `g0` loads trigger `43%–60%` of misses in every block: `+0x847` (`tail_mask` `g0`, `4,735` miss / `548` load), `+0x675` (`main` `g0a`, `3,882`/`377`), `+0x509` (`tail_8wide` `g0`, `2,808`/`213`), `+0x71f` (`main` `g1b`, `2,099`/`108`), and `+0x67d` (`main` `g0b`, `1,747`/`65`, yielding an artifactual `134.46%` raw ratio).
  * **Instrumentation limitation:** Within `main_loop_body`, `tail_8wide`, and `tail_mask`, every path executes `grid` and `polx` loads in an exact `1:1` dynamic ratio (`8:8`, `4:4`, `4:4`). Yet `:uppp` `ALL_LOADS` varies `10.8×` across equal-count `polx` instructions in `main_loop_body` (`35` at `+0x684` vs. `368` at `+0x758`), drops to `65` at `+0x67d` (producing `>100%` apparent ratio), and skews `3.80:1` onto `grid` over `polx` in `tail_mask` (`1,406` vs. `370`, versus `1,480` vs. `2,022` in `main_loop_body`). Both `134.46%` and the `29%–46%` range above are artifacts of skewed PEBS `ALL_LOADS` denominators, not verified miss probabilities. Normalizing by the `1:1` invariant `(grid+polx)/2` load count reverses the `main_loop_body` vs. `tail_mask` ordering (`37.09%` vs. `46.31%`). Macro-fused `cmp [rsp]+jcc` also attributes `1,090` stack-compare loads to `+0x48b jge` (`0` misses).
* *Observation vs. inference:* Observed counts establish that `98.94%` of L1D misses hit the 16 `grid` loads and `g0` (`+0x509`, `+0x675/+0x67d`, `+0x847`) carries the largest raw miss share. Because single-IP PEBS `ALL_LOADS` shows `3.8×–10.8×` intra-block attribution skew across `1:1` instructions, raw PEBS load denominators cannot rank `main_loop_body` vs. `tail_mask`.

**Conclusion (before direct count):** Superseded for segment ranking—requires a
direct dynamic vector-load count to replace the skewed PEBS `ALL_LOADS`
denominator (measured below).

## Direct dynamic grid vector load counts vs. PEBS denominator (C2-64)

**Question:** What are the exact dynamic `grid` vector-load instruction counts
and effective scalar lanes across `main` (`x+=16`), `8wide`, and `mask` on real
C2 (`plane_int_entry<3>`), and how does normalizing existing PEBS `L1_MISS`
estimates by direct counts resolve the segment ranking?

**Build, verification and method:** Relinked scratch `libcp2k.so.2026.2.1`
(`h-affinity/int-count/`, SHA-256 `a05ab3b3...`) following the `alias_check.sh`
pattern with trivial POD counters (`int_probe::g_stats`) inside `if constexpr (Integrate && LP == 3)`
per `span` section (zero edits to `collocate` or inside X loops):

* Formulas per section: `main = 8 * (span / 16)` vloads (`64 * (span / 16)`
  lanes); `8wide = 4 * ((span % 16) >= 8)` vloads (`32 * ((span % 16) >= 8)`
  lanes); `mask = 4 * ((span % 8) != 0)` vloads (`4 * (span % 8)` effective
  lanes). Invariant verified: `main_lanes + w8_lanes + mask_lanes == 4 * span_sum`, `oob = 0`.
* *Pre-run disassembly parity (`objdump -d -Mintel`):* `plane_int_entry<3>`
  preserves `zmm_vmovupd = 32 -> 32`, `masked = 8 -> 8`, `zmm_fma = 64 -> 64`;
  `plane_col_entry<3>` unchanged (`0x78b -> 0x78b`).
* *Workload & numeric verification:* One identical fixed 30-OT `2×32` C2
  contract run (`runs/C2-haffinity-intcount-2-64-32x1-rs881`, `case.inp` SHA-256
  `d94ca0ed...`, `CP2K` wall `44.317–44.322 s`, `grid_integrate_task_list`
  `4.131–4.717 s`, `Grid integrate 100.0% accel (3904998/3905380)`).
  * vs. contract baseline (`C2-contract-2-64-slab-full-a`): `|ΔE| = 0.000e+00` Ha
    (`-1147.091367848349137`), `max |ΔE|` & `|ΔGrad|` across 30 OT steps `0.000e+00`,
    `max |ΔF|` across all 603 force components (`201` atoms) `2.000e-13` a.u.
  * vs. PEBS capture run (`C2-haffinity-pebs`): `|ΔE| = 2.274e-13` Ha, `max OT |ΔE| = 0.000e+00`,
    `max |ΔF|` across 603 components `1.000e-13` a.u.

**Observations:**

* *Direct dynamic vector loads vs. effective scalar lanes:*
  * **Sampled 4 ranks `{0,31,32,63}`** (`6,217,950` calls, `85,776,770` active `j_iters`, `96,086,264` sections, `span_sum = 2,189,244,360`, mean `span = 22.784`, `1,250,299,504` total grid vloads, `8,756,977,440` lanes):
    `main`: `757,426,816` vloads (`60.58%`) / `6,059,414,528` lanes (`69.20%`);
    `8wide`: `187,514,632` vloads (`15.00%`) / `1,500,117,056` lanes (`17.13%`);
    `mask`: `305,358,056` vloads (`24.42%`) / `1,197,445,856` lanes (`13.67%`, mean `3.921/8` active lanes).
  * **All 64 ranks** (`114,288,184` calls, `1,538,939,428` active `j_iters`, `1,725,695,940` sections, `span_sum = 38,671,670,144`, mean `span = 22.409`, `22,141,073,512` vloads, `154,686,680,576` lanes):
    `main`: `13,324,409,184` vloads (`60.18%`) / `106,595,273,472` lanes (`68.91%`);
    `8wide`: `3,325,287,008` vloads (`15.02%`) / `26,602,296,064` lanes (`17.20%`);
    `mask`: `5,491,377,320` vloads (`24.80%`) / `21,489,111,040` lanes (`13.89%`, mean `3.913/8` active lanes).
* *Direct vs. PEBS `ALL_LOADS` & cross-run `L1_MISS` check (pooled `{0,31,32,63}`):*
  The ± values below cover only Poisson sampling error in the numerator,
  not systematic bias or run-to-run variation.

| Segment | Direct grid vloads (`{0,31,32,63}`) | PEBS `ALL_LOADS(grid)` / direct (rank range) | PEBS `L1_MISS` (`×20011`) | `L1_MISS / direct vload` (rank range) | `L1_MISS / direct lane` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `main` (`+0x670..+0x7be`) | 757,426,816 | `0.782×` (`0.712×–0.842×`) | 259,762,791 (`12,981`) | `34.30% ± 0.30%` (`32.98%–35.08%`) | `4.29%` |
| `8wide` (`+0x4d7..+0x5f3`) | 187,514,632 | `1.515×` (`1.432×–1.605×`) | 93,051,150 (`4,650`) | `49.62% ± 0.73%` (`47.10%–53.66%`) | `6.20%` |
| `mask` (`+0x801..+0x915`) | 305,358,056 | `1.842×` (`1.809×–1.885×`) | 164,490,420 (`8,220`) | `53.87% ± 0.59%` (`50.27%–56.25%`) | `13.74%` |

* *Sanity checks and limits (separate from observed counts):*
  * Direct counts confirm PEBS `ALL_LOADS` systematically undercounted `main` (`0.782×`) and overcounted `8wide` (`1.515×`) and `mask` (`1.842×`) across every rank, explaining why raw PEBS denominators inverted the ordering.
  * Remaining caveats prevent treating these cross-run ratios as exact hardware miss probabilities: (1) the PEBS `MEM_LOAD_RETIRED.L1_MISS` numerator can itself carry intra-block or segment-entry attribution skew (not ruled out here); (2) numerator (`C2-haffinity-pebs`) and denominator (`C2-haffinity-intcount`) are from separate runs despite matching workload, OT trajectory, energy, and 603 forces (`≤2e-13`); (3) unaligned 64-byte `vmovupd` loads crossing 64B cache-line boundaries create split loads where hardware `L1_MISS` counts can differ from architectural `vmovupd` instruction counts, and masked `mask` loads touch fewer active lanes (`3.92/8`) per cache line fetched; (4) `L1_MISS` per load does not measure L2/DRAM stalls or application wall percentage.

**Conclusion:** Direct C2 `plane_int_entry<3>` dynamic counting establishes the
grid vector-load split (`60.58%` `main`, `15.00%` `8wide`, `24.42%` `mask` on
`{0,31,32,63}`; `69.20%` / `17.13%` / `13.67%` by active scalar lanes), resolves
the PEBS `ALL_LOADS` denominator bias (`0.78×` vs. `1.51×`–`1.84×`), and shifts
the cross-run `PEBS L1_MISS / direct grid_vload` ranking to **`mask` (`53.87%`) >
`8wide` (`49.62%`) > `main` (`34.30%`)** (subject to PEBS numerator skew, cross-run
pairing, and split-load caveats).

## Beyond-L2 load misses: PEBS L1/L2/L3_MISS vs. direct counts (C2-64)

**Question:** Does `mask` tail's higher `L1_MISS` rate per grid vector load
persist beyond L2 (`MEM_LOAD_RETIRED.L2_MISS` and `L3_MISS`) relative to
`8wide` and `main` on real C2 `plane_int_entry<3>`?

**Host availability, PMU checks, build and method:** Verified `comput26` (`cpu family 6, model 106, stepping 6`, Xeon Gold 6326, `pmu=icelake`, `max_precise=3`, `paranoid=2`, `max_sample_rate=1000`, `avx512*`) inside job `956744`. A `perf stat` micro-probe confirmed all three `MEM_LOAD_RETIRED` events fit without multiplexing (`100%` runtime across 3 events; adding 5 events scaled to `~80%`). Recorded **one** simultaneous non-multiplexed 3-event PEBS `:uppp` capture (`h-affinity/pebs-l2/perf.C2.l2l3.r{0,31,32,63}.data`) on the fixed 30-OT `2×32` C2 contract (`runs/C2-haffinity-l2l3-2-64-32x1-rs881`, `libcp2k.so.2026.2.1` SHA-256 `a0f2817a...`, `case.inp` SHA-256 `d94ca0ed...`):

* Events: `cpu/event=0xd1,umask=0x08,period=20011/uppp` (`L1_MISS`), `cpu/event=0xd1,umask=0x10,period=5003/uppp` (`L2_MISS`), `cpu/event=0xd1,umask=0x20,period=2003/uppp` (`L3_MISS`); `# Total Lost Samples: 0` and identical `libcp2k.so.2026.2.1` `PERF_RECORD_MMAP2` on all 4 ranks.
* *Workload & numeric parity:* `CP2K` wall `45.010–45.013 s`, `grid_integrate_task_list` `4.053–4.640 s`, `Grid integrate 100.0% accel (3904998/3905380)`, `ENERGY -1147.091367848348909` Ha (`|ΔE| = 2.274e-13` Ha vs. baseline `slab-full-a`; `4.547e-13` Ha vs. prior `PEBS-L1`), `max OT |ΔE| = 0.000e+00`, `max |ΔF|` across 603 components `1.000e-12` a.u.
* Denominators & IP map: reused the identical 16 `grid_load` IPs and direct `grid_vloads` / effective scalar-lane counts (`{0,31,32,63}` `1,250,299,504` vloads, `8,756,977,440` lanes) from `C2-haffinity-intcount`.

**Observations (pooled `{0,31,32,63}`):**

* *Kernel share of CP2K user misses:*
  * `L1_MISS` (`p=20011`): `302,685` binary (`6,057,029,535`) / `26,085` `int3` (`521,986,935`, **`8.62%`** of user; `99.02%` on 16 `grid` IPs); matches prior `PEBS-L1` capture (`522.87M`, within `0.17%`).
  * `L2_MISS` (`p=5003`): `237,100` binary (`1,186,211,300`) / `8,220` `int3` (`41,124,660`, **`3.47%`** of user; `99.78%` on 16 `grid` IPs).
  * `L3_MISS` (`p=2003`): `257,550` binary (`515,872,650`) / `3,284` `int3` (`6,577,852`, **`1.28%`** of user; `99.91%` on 16 `grid` IPs).

| Segment (`grid` IPs) | Event (period) | Raw samples (`r0,r31,r32,r63`) | Est. count (`% of int3`) | Per 100 `grid` vloads (rank range) | Per 100 eff. lanes |
| --- | --- | --- | ---: | ---: | ---: |
| `main` (`757.43M` v, `6.059B` d) | `L1_MISS` (`20011`) | `13,029` (`3280,3626,2789,3334`) | `260,723,319` (`49.95%`) | `34.42 ± 0.30` (`34.03–34.99`) | `4.30` |
| `8wide` (`187.51M` v, `1.500B` d) | `L1_MISS` (`20011`) | `4,535` (`1084,1277,1012,1162`) | `90,749,885` (`17.39%`) | `48.40 ± 0.72` (`46.47–50.10`) | `6.05` |
| `mask` (`305.36M` v, `1.197B` d) | `L1_MISS` (`20011`) | `8,266` (`2029,2237,1827,2173`) | `165,410,926` (`31.69%`) | `54.17 ± 0.60` (`49.94–60.35`) | `13.81` |
| `main` (`757.43M` v, `6.059B` d) | `L2_MISS` (`5003`) | `3,916` (`1025,1077,894,920`) | `19,591,748` (`47.64%`) | `2.59 ± 0.04` (`2.36–2.73`) | `0.32` |
| `8wide` (`187.51M` v, `1.500B` d) | `L2_MISS` (`5003`) | `1,663` (`385,474,427,377`) | `8,319,989` (`20.23%`) | `4.44 ± 0.11` (`3.93–4.90`) | `0.55` |
| `mask` (`305.36M` v, `1.197B` d) | `L2_MISS` (`5003`) | `2,623` (`659,707,655,602`) | `13,122,869` (`31.91%`) | `4.30 ± 0.08` (`3.82–4.90`) | `1.10` |
| `main` (`757.43M` v, `6.059B` d) | `L3_MISS` (`2003`) | `1,651` (`353,501,436,361`) | `3,306,953` (`50.27%`) | `0.44 ± 0.01` (`0.37–0.53`) | `0.05` |
| `8wide` (`187.51M` v, `1.500B` d) | `L3_MISS` (`2003`) | `713` (`146,197,215,155`) | `1,428,139` (`21.71%`) | `0.76 ± 0.03` (`0.65–0.99`) | `0.10` |
| `mask` (`305.36M` v, `1.197B` d) | `L3_MISS` (`2003`) | `917` (`221,248,271,177`) | `1,836,751` (`27.92%`) | `0.60 ± 0.02` (`0.45–0.74`) | `0.15` |

* *Relative rankings & cross-tier sanity:*
  * **Per `grid` vector load:** `L1_MISS`: `mask (54.17) > 8wide (48.40) > main (34.42)`; `L2_MISS`: `8wide (4.44) ≈ mask (4.30) > main (2.59)`; `L3_MISS`: `8wide (0.76) > mask (0.60) > main (0.44)`. Both tail paths show `1.66×–1.71×` more `L2_MISS` per vector load than `main`, though `8wide` catches up to `mask` at `L2_MISS` and leads `L3_MISS`.
  * **Per effective double lane:** `mask` stays highest across all tiers (`13.81` L1, `1.10` L2, `0.15` L3 per 100 doubles vs. `4.30`, `0.32`, `0.05` in `main`). The denominator counts an average of only `3.92/8` active lanes per masked load. These counters do not tell us how many cache lines each load fetched.
  * **Total kernel share:** `main` accounts for roughly half of misses at every tier (`49.95%` L1, `47.64%` L2, `50.27%` L3) due to `60.58%` vload share; `mask` holds `31.69%` L1, `31.91%` L2, `27.92%` L3; `8wide` holds `17.39%` L1, `20.23%` L2, `21.71%` L3.
  * Pooled cross-tier ratios are consistent (`L2/L1`: `0.075` `main`, `0.092` `8wide`, `0.079` `mask`; `L3/L2`: `0.169`, `0.172`, `0.140`), while rare non-`grid` IPs show single-sample artifacts (e.g., `+0x595` `1` `L2_MISS` sample with `0` `L1_MISS`). Cross-tier ratios are empirical sample ratios, not exact hardware cache-hit probabilities.
* *Sample skew & counting limits:* (1) Every event here is sampled PEBS `:uppp` on retired demand loads (`MEM_LOAD_RETIRED.*`), which excludes hardware-prefetched fills and can still suffer PEBS overflow attribution bias (notice `g0` generates `43%–60%` of `L1_MISS` inside each block, whereas `g1..g3` approach `g0` in `L2_MISS`/`L3_MISS`, e.g., `mask` `g2` `+0x86d` has `751` `L2` samples vs. `765` on `g0` `+0x847`); (2) unaligned `vmovupd zmm` split loads across 64B boundaries may alter `L1/L2/L3_MISS` vs. architectural vload counts; (3) denominators come from `C2-haffinity-intcount` (`|ΔE| = 2.27e-13 Ha`, 603 forces `≤1e-12`); (4) `L2_MISS` and `L3_MISS` counts do **not** measure DRAM latency, memory stalls, or application wall percentage.

**Conclusion:** Compared with `main` (`2.59` `L2_MISS` / `100` vloads), `mask`
(`4.30`) and `8wide` (`4.44`) both generate `~1.7×` more beyond-L2 demand misses
per `grid` vector load (`3.4×` per active double in `mask`), while `8wide` leads
`L3_MISS` (`0.76` vs. `0.60` `mask`, `0.44` `main`). Across the whole binary,
however, `plane_int_entry<3>`'s miss share drops from `8.62%` (L1) to `3.47%`
(L2) and `1.28%` (L3), and without stall/fill-buffer attribution (not measured
here) retired miss counts do not establish how much of the kernel's `2.75%`
user cycles stem from L2/DRAM stalls vs. L1/L2 hit or execution latency.

## Long-latency grid load sources: PEBS mem-loads data_src and weight (C2-64)

**Question:** For long-latency `grid` loads in C2 `plane_int_entry<3>`, is the
resolved `data_src` dominated by L2, L3, DRAM, or something else, and what are
their `weight` distributions?

**Prior data check, PMU probe and capture method:** Prior `pebs-c2` and `pebs-l2`
captures recorded `sample_type: IP|TID|TIME|ID` (no `DATA_SRC` or `WEIGHT`). A
single-core `comput26` probe inside job `956744` verified that Ice Lake (`model 106`,
`pmu=icelake`, `max_precise=3`) supports `perf record -d -W -e cpu/mem-loads,ldlat=.../uppp`
(`event=0xcd,umask=0x1`, `sample_type: IP|TID|TIME|ADDR|DATA_SRC|WEIGHT`) without
needing a separate auxiliary event. Captured **one** fixed 30-OT `2×32` C2
contract run (`runs/C2-haffinity-mem-2-64-32x1-rs881`, `libcp2k.so.2026.2.1`
SHA-256 `a0f2817a...`, `case.inp` SHA-256 `d94ca0ed...`) on ranks `0, 31, 32, 63`
(`h-affinity/pebs-mem/perf.C2.mem.r{0,31,32,63}.data`):

* Threshold & period: `cpu/mem-loads,ldlat=20,period=20011/uppp` (`config1 = 0x17`,
  minimum observed hardware `weight = 24` cycles); `# Total Lost Samples: 0`,
  `throttle_events = 0`, matching `libcp2k.so.2026.2.1` `MMAP2` on all 4 ranks.
* *Workload & numeric parity:* `CP2K` wall `44.142–44.145 s`, `grid_integrate_task_list`
  `4.051–4.666 s`, `Grid integrate 100.0% accel (3904998/3905380)`,
  `ENERGY -1147.091367848349364` Ha (`|ΔE| = 2.274e-13` Ha vs. baseline `slab-full-a`,
  `max OT |ΔE| = 0.000e+00`, `max |ΔF|` across 603 components `1.000e-11` a.u.).
* IP & denominator pairing: reused the 16 `grid_load` IPs and direct `grid_vloads`
  / effective lane counts from `C2-haffinity-intcount`.

**Observations (pooled `{0,31,32,63}`, conditioned on `ldlat=20`, observed `weight >= 24`):**

* *Binary-wide vs. `plane_int_entry<3>` totals:*
  * Binary-wide: `18,412` samples (`r0=4894, r31=4401, r32=4501, r63=4616`, est. `368,442,532`; `weight` `p50=49, p90=302, p99=1332, max=6352, mean=126.7`): `L1 hit` `11,407` (`61.95%`), `LFB hit` `3,869` (`21.01%`), `L2 hit` `2,437` (`13.24%`), `Local RAM` `373` (`2.03%`, plus `1` `Remote RAM` + `4` `Remote Cache`), `L3 hit` `321` (`1.74%`).
  * `plane_int_entry<3>`: `1,057` samples (`r0=270, r31=291, r32=231, r63=265`, est. `21,151,627`, `5.74%` of user `>=24c` loads; `weight` `min=24, p50=37, p90=60, p99=170, max=414, mean=44.0`). Non-grid loads (`575` samples: `polx`, `[rsp...]`, `row_init`) are `574` `L1 hit` + `1` `LFB hit` (`p50=37, p90=57, max=122`).
* *16 `grid` load IPs (`482` samples total, `100.00%` `TLB L1 or L2 hit`):*
  * `L2 hit`: `207` (`42.95%`; `weight min=24, p10=28, p50=33, p90=51, p99=119, max=291, mean=38.7`)
  * `LFB hit`: `162` (`33.61%`; `weight min=24, p10=30, p50=41, p90=114, p99=276, max=414, mean=60.2`)
  * `L1 hit`: `102` (`21.16%`; `weight min=24, p10=26, p50=36, p90=51, p99=59, max=79, mean=37.3`)
  * `L3 hit`: `10` (`2.07%`; `insufficient` per segment; `weight min=102, p50=118, p90=289, max=299, mean=156.7`)
  * `Local RAM`: `1` (`0.21%`, at `+0x86d` in `mask`, `weight=319`; `insufficient`)

| Segment (`grid` IPs) | Samples (`r0,r31,r32,r63`) | Est. `>=24c` / 100 vloads (lanes) | `weight` `p50 / p90 / max (mean)` | `L2 hit` | `LFB hit` | `L1 hit` | `L3 hit` / `RAM` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main` (`SUFFICIENT`) | `249` (`61,75,55,58`) | `0.658 ± 0.042` (`0.082`) | `40 / 74 / 414 (51.9)` | `79` (`31.73%`) | `93` (`37.35%`) | `73` (`29.32%`) | `4` (`1.61%`, `insuff.`) / `0` |
| `8wide` (`SUFFICIENT`) | `78` (`15,20,21,22`) | `0.832 ± 0.094` (`0.104`) | `33 / 110 / 299 (53.7)` | `38` (`48.72%`) | `25` (`32.05%`) | `11` (`14.10%`) | `4` (`5.13%`, `insuff.`) / `0` |
| `mask` (`SUFFICIENT`) | `155` (`34,50,34,37`) | `1.016 ± 0.082` (`0.259`) | `33 / 52 / 319 (41.0)` | `90` (`58.06%`) | `44` (`28.39%`) | `18` (`11.61%`) | `2` (`1.29%`, `insuff.`) / `1` (`0.65%`, `insuff.`) |

* *Methodological bounds and interpretation:*
  * Segment totals (`249` `main`, `78` `8wide`, `155` `mask`) are sufficient to show that among `ldlat=20` (`weight >= 24`) `grid` loads, **`L2 hit` (`42.95%`), `LFB hit` (`33.61%`), and `L1 hit` (`21.16%`)** make up `97.72%` of samples (`mask` `58.06%` `L2 hit`, `main` `37.35%` `LFB hit`, `8wide` `48.72%` `L2 hit`). Deep-hierarchy buckets (`10` `L3 hit`, `1` `Local RAM`) are **insufficient** (`<30`) to quantify exact L3/DRAM shares, though `Local RAM` is rare (`0.21%` of `grid` samples vs. `2.03%` binary-wide) and all `482` samples hit L1/L2 TLB.
  * **Strict limits:** (1) `ldlat=20` samples are conditioned on `weight >= 24` (~`0.77%` of direct `grid` vloads) and must **not** be extrapolated to all loads; (2) PEBS `weight` is dispatch-to-completion load latency (shown by `574/575` non-grid `L1 hit`s reaching `24–122` cycles), **not** core stall/blocking duration or IPC loss; (3) PEBS `mem-loads` samples only one tagged micro-op per `20,011` qualifying loads and excludes hardware-prefetched fills.

**Conclusion:** Long-latency (`ldlat=20`, observed `weight >= 24`) `grid` loads in
C2 `plane_int_entry<3>` resolve predominantly in **`L2 hit` (`42.95%`), `LFB hit`
(`33.61%`, line-fill buffers), and `L1 hit` (`21.16%`)**, not DRAM (`1 / 482`
`Local RAM` sample, `10 / 482` `L3 hit`—both `insufficient` for per-segment
rates). No further kernel tuning or parameter sweep is warranted on `plane_int_entry<3>`
without separate stall-cycle evidence.
