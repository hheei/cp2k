# vdW plane/chunk `memcpy` attribution and FFTW alignment check

Functions: `cp2k_vdw_pack_plane_contig`, `cp2k_vdw_unpack_plane_contig`,
`cp2k_vdw_x_fft_{fw,bw}_chunk{,_contig}`, `cp2k_vdw_pack_rtile_plane`,
`cp2k_vdw_x_fft_init`
([`src/qs_dispersion_nonloc_kernels.hpp`](../../../src/qs_dispersion_nonloc_kernels.hpp)
and [`src/qs_dispersion_nonloc.F`](../../../src/qs_dispersion_nonloc.F#L1703-L2420)).

**Use the linked FFTW provider's alignment classes for X-FFT execution.**
On ileqm the previous modulo-64 check staged some chunks through scratch
even though the new arrays met the FFTW plan's alignment requirements. The
replacement eliminated staging in the 64-rank probe. In a separate 30-OT
C2 comparison, mean wall time decreased from 42.341 to 41.6325 s (1.67%).
Only part of this difference appeared in the vdW timer.

After the halo fix and before the FFTW change, 18.94% of sampled `memcpy`
self cycles were spent moving vdW planes into or out of the MPI exchange
layout, and 7.38% staging FFT chunks (0.42% of sampled user cycles).

## Denominator Comparison (`C2-64` vs `RES_NEW`) and Tail-Call Correction

Two LBR `perf` captures (`ranks 0, 31, 32, 63`, `cycles:u` at 997 Hz, excluding
MPI's `__I_MPI___intel_avx_rep_memcpy`) define the old and new denominators:

* **Old `C2-64` ([capture C2-64](README.md#capture-c2-64), `fefa3a3`,
  `libcp2k.so.2026.2.1` SHA-256 `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`)**:
  `__intel_avx_rep_memcpy` self = `65,927,013,664` cycles (`21,239` samples,
  `11.69%` of `563,912,025,814` user `cycles:u`). Row 6 vdW plane/chunk copies =
  `8,631,884,869` cycles (`2,710` samples) = **`13.09%`** of old `memcpy` self
  (**`1.53%`** of user `cycles:u`).
* **New `RES_NEW` (`tmp/phase2c/otcheck/perf-after-halo/lbr_attribution_res_new.json`,
  `libcp2k.so.2026.2.1` SHA-256 `316d199b5716c23033cf02503807d62f2e48916c1d74e33179e15b92caa0af0f`)**:
  after the halo fix, `__intel_avx_rep_memcpy` self fell to `30,156,433,982`
  cycles (`9,833` samples, `5.74%` of `525,429,816,961` `perf report` user
  cycles). The same plane/chunk bucket accounts for `7,941,069,913` cycles
  (`2,499` samples, `26.33%` of copy period). Including the two additional
  spline samples gives [the full vdW group](memcpy-after-halo.md):
  `7,947,457,773` cycles, `2,501` samples, `26.35%` of copy period.
  Both definitions give `1.51%` of total sampled user cycles.

Disassembly against `a0f2817a...` (`tmp/phase2c/hybrid/vdw_asm2.txt`) resolves a
key LBR attribution artifact:

* **`vdw_r2c_x_fw_2ch_.DIR.OMP.PARALLEL.2` is a tail-call alias for
  `cp2k_vdw_x_fft_fw_chunk_contig` (`0x5d02590`)**: at
  `qs_dispersion_nonloc_kernels.hpp:1663-1666`, `if (!direct) std::memcpy(...)`
  is in tail position and compiles to `0x5d02666: jmp 0x62f9200
  <__intel_avx_rep_memcpy@plt>`. Because `jmp` and `@plt` indirect `jmp` do not
  push onto Intel's `LBR_CALL_STACK`, hardware LBR keeps the parent Fortran call
  (`0x3b195da` channel 0, `0x3b19493` channel 1) at `brstack[0]`.

| Routine & `C2-64` call site (ELF VA) | Mechanism | Buffers (`src -> dst`) | `C2-64` samples / % old `memcpy` self | `RES_NEW` samples / % new `memcpy` self | Classification |
| --- | --- | --- | ---: | ---: | --- |
| `cp2k_vdw_pack_plane_contig+0xac` (`0x5d02ebc`) | Explicit `std::memcpy` (`hpp:1736`) | `c_flat` (`pbuf%c_pl`) -> `rr_h` (`ws_rr_h`) | 806 / **3.88%** (`203/208/190/205`) | 813 / **8.54%** (`204/193/201/215`) | Required (`alltoallv` fallback) |
| `cp2k_vdw_unpack_plane_contig+0xd9,+0x11e` (`0x5d02fe9`, `0x5d0302e`) | Explicit `std::memcpy`, 2x unrolled (`hpp:1761`) | `rr_h` (`ws_rr_h`) -> `c_flat` (`pbuf%c_pl`) | 776 / **3.77%** (`187/182/209/198`) | 721 / **7.67%** (`190/147/191/193`) | Required (`alltoallv` fallback) |
| `cp2k_vdw_x_fft_bw_chunk_contig+0x2e2` (`0x5d02992`) | Explicit `std::memcpy` (`hpp:1686`) | `g_chunk` (`ws_thetas_h`/`div_h`) -> `scratch_b` | 488 / **2.31%** (`0/149/164/175`) | 321 / **3.33%** (`158/0/0/163`) | **Fork `& 63U` guard** (32 B delta in separate probe) |
| `cp2k_vdw_x_fft_fw_chunk_contig+0xd6` (`0x5d02666`, LBR `0x3b195da`,`0x3b19493`) | Explicit `std::memcpy` tail `jmp` (`hpp:1664`) | `scratch_a` -> `g_chunk` (`ws_thetas_h`) | 371 / **1.83%** (`187/184/0/0`) | 384 / **4.05%** (`0/177/207/0`) | **Fork `& 63U` guard** (32 B delta in separate probe) |
| `cp2k_vdw_pack_rtile_plane+0xe9,+0x160` (`0x5d02ab9`, `0x5d02b30`) | Explicit `std::memcpy`, 2x unrolled (`hpp:1781`) | `c_flat` (`ws_pbuf%c_pl`) -> `ws_rr_h` | 268 / **1.29%** (`66/65/66/71`) | 259 / **2.73%** (`62/66/64/67`) | Required (`alltoallv` `div_hpot`) |
| `vdw_r2c_fw_2ch_+0x72c` (`0x3afeddc`) | Compiler `memcpy` (`F:2546`) | `plan%pitch_h` etc. -> stack `INT(C_INT)` copy | 1 / **0.00%** (`0/0/0/1`) | 1 / **0.01%** (`0/0/1/0`) | Metadata prep (negligible) |
| Unattributed vdW samples | — | — | 0 / **0.00%** | 0 / **0.00%** | Complete partition |
| **Row-6 vdW sum** | — | — | **2,710 / 13.09%** | **2,499 / 26.33%** | `1.53%` -> `1.51%` of user `cycles:u` |

Additional single-sample (`0.00%`–`0.01%`) vdW entries: `vdw_accum_pot_plane_kn<2>+0x256`
(`C2-64`: `r63=1`; `RES_NEW`: `r31=1`) copies `nqs <= 24` spline tables onto the
stack (`hpp:1526-1532`), and `cp2k_vdw_spline_theta_plane_k2` (`RES_NEW`: `r63=1`).
Notice that which ranks show `0` samples in X-FFT swaps between `C2-64` (`BW` `r0=0`;
`FW` `r32=r63=0`) and `RES_NEW` (`BW` `r31=r32=0`; `FW` `r0=r63=0`); `0` `perf`
samples at `997 Hz` never by itself proves alignment and instead prompted direct
runtime pointer and FFTW-library checks below.

## Per-Path Source, LBR, and `objdump` Evidence

The addresses and `F:` / `hpp:` line references below refer to `fefa3a3`
([capture C2-64](README.md#capture-c2-64)), before the alignment fix.

### 1. `cp2k_vdw_pack_plane_contig` and `cp2k_vdw_unpack_plane_contig`

* **Active branch**: In `C2-64` (`&MGRID / &RS_GRID DISTRIBUTION_LAYOUT 8 8 1`,
  automatic PW slabs), `vdw_r2c_shared_acquire` yields `use_shared = .FALSE.`
  (`sh_view%planes` null), taking the `MPI_Alltoallv` fallback.
* **`pack_plane_contig` (`0x5d02e10..0x5d02f0e`)**: Called equally by `ch=0`
  (`0x3b1a474`, `400` `C2-64` samples, `F:2593`) and `ch=1` (`0x3b1a4bb`, `406`
  samples, `F:2597`) in `vdw_r2c_fw_2ch_.DIR.OMP.PARALLEL.2`. Call site
  `0x5d02ebc` (`hpp:1736`) packs `nr*16` bytes from `c_flat` (`pbuf(tid)%c_pl`)
  into `rr_h` (`plan%ws_rr_h`, `[rank][ix][k_ch][ray]`). Trailing padding `ph >
  nr` calls `__intel_avx_rep_memset@plt` (`0x5d02ede`).
* **`unpack_plane_contig` (`0x5d02f10..0x5d030ce`)**: 2x-unrolled `ip` loop (`0x5d02fe9`
  even peers, `0x5d0302e` odd peers; tail `0x5d030b5` unsampled since `num_pe=64`)
  unpacks `rr_h` -> `c_flat` (`hpp:1761`) for `vdw_r2c_bw_2ch_.DIR.OMP.PARALLEL.2`
  (`F:2749, 2753`, `702` `C2-64` samples = `3.41%`) and `vdw_r2c_div_hpot_opt_uks_.DIR.OMP.PARALLEL.14`
  (`F:4105, 4115`, `74` samples = `0.36%`). Neither routine has Fortran ABI copies.

### 2. `cp2k_vdw_pack_rtile_plane`

* **Caller**: `vdw_r2c_div_hpot_opt_uks_.DIR.OMP.PARALLEL.6` (`F:4066`, `0x3b27253`)
  packing 3 gradient directions (`idir = 1..3`) into `plan%ws_rr_h`.
* **Disassembly (`0x5d029d0..0x5d02c0e`)**: 2x-unrolled `ip` loop (`0x5d02ab9` even,
  `0x5d02b30` odd) implements `std::memcpy` (`hpp:1781`) from `c_flat`
  (`ws_pbuf(tid)%c_pl`) -> `plan%ws_rr_h`; trailing `nrt_ip > nr` zero-pad calls
  `__intel_avx_rep_memset@plt` (`0x5d02ada`, `0x5d02b54`).

### 3. `cp2k_vdw_x_fft_fw_chunk_contig` and `cp2k_vdw_x_fft_bw_chunk_contig`

```asm
; cp2k_vdw_x_fft_fw_chunk_contig (0x5d02590, qs_dispersion_nonloc_kernels.hpp:1649-1667)
5d025f6: xor r12, rbx                ; r12 = (uintptr_t)g_chunk ^ (uintptr_t)scratch_a
5d025f9: test r12b, 0x3f             ; strict fork mod-64 check
5d02600: cmove rbp, r15              ; direct: transpose+FFT on g_chunk; else scratch_a
5d0262d: call pw_transpose_c128_2d
5d0263c: call fftw_execute_dft@plt
5d02641: test r12b, 0x3f
5d02645: je 5d02680
5d02666: jmp 62f9200 <__intel_avx_rep_memcpy@plt> ; TAIL CALL -> LBR brstack[0] shows 0x3b195da/0x3b19493

; cp2k_vdw_x_fft_bw_chunk_contig (0x5d026b0, qs_dispersion_nonloc_kernels.hpp:1680-1690)
5d02742: xor eax, esi                ; (uintptr_t)g_chunk ^ (uintptr_t)scratch_b
5d0274c: test al, 0x3f
5d0274e: jne 5d02980                 ; fallback if mismatched mod 64
...
5d02992: call 62f9200 <__intel_avx_rep_memcpy@plt> ; scratch_b <- g_chunk
5d029a2: jmp 5d02754                 ; fftw_execute_dft(scratch_b, scratch_a)
```

At `0x3b193bd..0x3b196c5`, `vdw_r2c_x_fw_2ch_.DIR.OMP.PARALLEL.2` also emits a
runtime descriptor check (`[rsi+0x880]&0x4`) guarding a stack `alloca` + `vmovups`
branch for `plan%x_scratch_a(:, :, tid+1)`, which never invokes `__intel_avx_rep_memcpy`.

## FFTW Provider Requirement vs Fork `& 63U` Guard (`comput26` + 1-OT C2 Probe)

To test whether FFTW itself requires 64-byte congruence on `ileqm`, we inspected
both `contract/libcp2k.so.2026.2.1` (`a0f2817a...`) and `RES_NEW/lib/libcp2k.so.2026.2.1`
(`316d199b...`) under `env.sh` (`tmp/phase2c/hybrid/fftw-probe/`):

1. **Active FFTW library**: Both binaries dynamically link system **`/lib64/libfftw3.so.3` ->
   `libfftw3.so.3.5.5` (`fftw-libs-double-3.3.5-11.el8.x86_64`)**, reporting
   `fftw_version = fftw-3.3.5-sse2-avx` (`tmp/phase2c/hybrid/fftw-probe/out/probe.log`).
2. **Standalone `fftw_probe` on `comput26` against `/lib64/libfftw3.so.3` (`nx=216, howmany=16`)**:
   * `fftw_alignment_of(base64 + delta)` returns **`0`** for all `delta` multiples
     of `16 B` (`0, 16, 32, 48 B`), and **`8`** for `8, 24, 40, 56 B`.
   * Both `FFTW_ESTIMATE` and `FFTW_MEASURE` (without `FFTW_UNALIGNED`) choose
     `t1fv_12_avx` / `t1fuv_6_avx` / `n1fv_3_avx` (requiring `16 B` alignment, not
     `64 B`). Executing a plan planned at `0 B` with buffers at `16 B`, `32 B`,
     or `48 B` (or planned at `32 B` executed at `0 B`) succeeds with
     `max_diff = 2.842e-14`, whereas `+8, 24, 40, 56 B` (`fftw_alignment_of == 8`)
     immediately `SIGSEGV` (`sig=11`).
3. **1-OT-step C2 `LD_PRELOAD` runtime probe (`RES_NEW`, 64 ranks `comput[26,29]`,
   `all64_summary.txt`)**:
   * Hooks `fftw_alloc_complex`, `fftw_plan_many_dft`, and `fftw_execute_dft`
     without modifying CP2K (`nx=216`, `nray_alloc=612`, `ws_thetas_h` `2,643,840`
     complex, `x_scratch_a/b` `3,456` complex; `div_h_a/b` aliases `ws_thetas_h(:, :, 1:2)`
     per `F:3990-3992`, confirmed across `exec` calls `#4105..#4180`).
   * **All 64 ranks** had `ws_thetas_h` at **`mod 64 == 0`** (`fftw_alignment_of == 0`,
     glibc `mmap` allocation `0x...040`) and `x_scratch_a`, `x_scratch_b` at
     **`mod 64 == 0` or `32`** (`fftw_alignment_of == 0` on 100% of ranks).
   * Observed `(ws_thetas_h ^ x_scratch_a, ws_thetas_h ^ x_scratch_b) & 63`
     histogram across the 64 ranks: **`(0, 0)` on 11 ranks, `(0, 32)` on 18
     ranks, `(32, 0)` on 20 ranks, `(32, 32)` on 15 ranks**.
   * Thus **100% of X-FFT fallback copies (`35/64` ranks in FW, `33/64` ranks in BW)**
     had `fftw_alignment_of == 0` on both pointers and differed **only by `32 B`**,
     which `fftw-3.3.5-sse2-avx` already accepts without copying.

**Interpretation:** FFTW new-array execution requires the replacement arrays to
have the alignment classes of their respective planning arrays, unless the plan
was made with `FFTW_UNALIGNED`. The [forward plan](../../../src/qs_dispersion_nonloc.F#L1714-L1728)
is in-place on A; the backward plan uses B as input and A as output. Comparing
low six address bits is more restrictive here. Do not generalize the 16-byte
result to other FFTW builds, or infer the alignment class from the version
alone.

## Comparison with Upstream `67b5da8` and Baseline `57da755`

* **Upstream `67b5da8` (`v2026.2`)**: Contains none of these five symbols or the
  Half-Z plane layout (`git grep` returns zero matches).
* **Baseline `57da755` (`pre-mlir-baseline`)**: Already contains
  `cp2k_vdw_x_fft_{fw,bw}_chunk` (`src/qs_dispersion_nonloc_kernels.c:3624-3675`,
  from `df9b23c`) with the same `((g_chunk ^ scratch) & 63U) == 0U` fallback.
* **Added after `57da755`**: `cp2k_vdw_pack_plane_contig`, `cp2k_vdw_unpack_plane_contig`,
  `cp2k_vdw_pack_rtile_plane`, and the `Kc=2` `_contig` X-FFT kernels (`de0d266`,
  `c4862bf`, `6dfd2ec`, plus `cab0ade`/`01ce12e`).

## Production Fix and Matched `ABBA` Validation (`RES_CAND` vs `RES_NEW`)

### X-transform contract

During serial planning `vdw_r2c_plan_ensure` calls `cp2k_vdw_x_fft_init`.
[`FftwAlignment`](../../../src/qs_dispersion_nonloc_kernels.hpp#L1476-L1504)
queries `fftw_alignment_of` for each double offset in two adjacent 64-byte
blocks. `x_fft_alignment()` exposes the immutable result to OpenMP workers.
A direct transform requires matching classes and a successful 64-byte
period check. Otherwise the kernel stages through the planning buffer.
The forward plan runs in place on A; the backward plan reads B, preserves
its input and writes A.

Since `7db6057`, the four [C entry points](../../../src/qs_dispersion_nonloc_ops.cpp#L266-L300)
translate single-channel and interleaved planes into an `XTransformBatch`.
It centralizes complex strides and offsets into interleaved doubles.
[`x_fft_forward` and `x_fft_backward`](../../../src/qs_dispersion_nonloc_kernels.hpp#L1531-L1578)
each implement one direction. Only the final backward chunk may clear
padding, and only when the caller owns that padding.

* **Provider symbol check on `ileqm` Intel oneMKL (`2026.2`)**:
  `$MKLROOT/include/fftw/fftw3.h:347` declares `FFTW_EXTERN int
  X(alignment_of)(R *p)` and `fftw_alignment_of` is exported by
  `libmkl_intel_lp64.so` (`and eax, 0x3f`), `libmkl_intel_ilp64.so`,
  `libmkl_gf_lp64.so`, `libmkl_gf_ilp64.so`, and `libmkl_rt.so`.

### Two-node execution probe (ileqm, allocation 956744)

`RES_NEW` (`316d199b5716c23033cf02503807d62f2e48916c1d74e33179e15b92caa0af0f`)
includes the OT and halo fixes. `RES_CAND`
(`22bb7908d84a95a7307a74b455a40f3d5158ca2dd99df03f1aeb94e08a9c6862`)
relinks only the two vdW objects for `fca5aaf`. Both ran on `comput[26,29]` with 32 MPI
ranks per node, one thread per rank and `block:block` placement.

An `LD_PRELOAD` probe compared actual `fftw_execute_dft` addresses with the
planning buffers. This 20-OT test used `CDFT MAX_SCF 1` (input `eef1599f…`),
separate from the timings below. Each rank had 39 chunks per channel and
21 density evaluations. Forward used 20 channels and backward 22 including
the two extra transforms. Thus the expected vdW counts per rank were
16,380 and 18,018. The observed direct counts per rank were either zero or
exactly those totals.

| Plan | Old direct | Old staged | New direct | New staged | New direct with different address mod 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward (in place on A) | 556,920 | 491,400 | 1,048,320 | 0 | 573,300 |
| Backward (B → A) | 558,558 | 594,594 | 1,153,152 | 0 | 576,576 |

No execution had a mismatching input alignment class. The raw backward
scratch counters (1,235,052 and 640,458) also include PW plans. The
rank-0 per-plan trace separates PW plans 0–3 from vdW plans 4–7. Subtracting
the expected vdW counts leaves the same distribution of PW calls across
ranks in both runs (640,458 total). These are excluded from the table.

### C2 fixed work: ABBA without instrumentation

Each run used `case.inp` SHA-256
`d94ca0ed9b9c4f477d806af0c3d13f075eb3385a5af701c545db401c9cf2b4d7`,
30 OT steps and `ENERGY_FORCE`, without `perf` or `LD_PRELOAD`. Values
are **rank maxima in seconds**, averaged over two runs per build.

| Timer | A1 | B1 | B2 | A2 | Mean B − A |
| --- | ---: | ---: | ---: | ---: | ---: |
| `CP2K` | 42.266 | 41.551 | 41.714 | 42.416 | −0.7085 |
| `calculate_dispersion_nonloc` | 16.340 | 16.194 | 16.120 | 16.344 | −0.1850 |
| `vdw_r2c_fw_2ch` | 6.103 | 6.119 | 6.079 | 6.004 | +0.0455 |
| `vdw_r2c_bw_2ch` | 5.920 | 5.726 | 5.825 | 6.014 | −0.1915 |
| `mp_alltoall_z11v` | 10.718 | 10.188 | 10.228 | 10.554 | −0.4280 |

MPI time includes waiting and overlaps the vdW timers. Do not add these
rows or attribute the entire wall difference to eliminated copies.

Across all six pairs the largest differences were `4.55e-13 Ha` in total
energy, `1e-11 Ha/bohr` across 603 force components and `2e-12` across 34
constraints. Constraint strengths, all 30 printed OT energies and 31 tables
of 57 atomic charges agreed exactly. The inputs, outputs, sources, relink
scripts and probe logs are archived in `tmp/phase2c/hybrid/cand-accept/`.

### Comparison with 2026.2.3

Compared with the archived `57da755` C2 runs, the **unmodified candidate
input** gives the following maximum differences over B1 and B2. Only the
second reference disables Taylor expansion. The reference and candidate
use different installations; the ABBA above isolates the FFTW change.

| 2026.2.3 reference | Energy (Ha) | Force (Ha/bohr) | Printed OT energy (Ha) | Constraint |
| --- | ---: | ---: | ---: | ---: |
| Default | 1.4607167e-8 | 6.1147e-7 | 9.30e-8 | 3.165614e-6 |
| `MAX_TAYLOR -1` | 9.10e-13 | 1e-11 | 0 | 1e-12 |

This reproduces the [previously isolated OT spectral-bound difference](../cupc-fft-ownership.md#separating-ot-drift-from-the-vdw-change).
The candidate retains the certified bound and its default Taylor setting.

## Independent X-FFT regression and local CP2K checks

The [legality test](../../../tools/hpc_tests/test_vdw_legality.cpp) shifts
one of the spectrum, forward workspace A and backward input workspace B at
a time by 0–7 doubles from a known alignment. It checks the actual chunk's
`fftw_alignment_of` against the corresponding planning buffer, then checks
that compatible chunks leave staging untouched. Backward output always goes
to A. The previous guard fails this test on the local FFTW 3.3.10 build.
The new guard passes for both chunk layouts, a full batch of 16 and a final
single ray, with forward values checked against a direct 17-point DFT,
normalized round trips, unchanged inputs, bounds and padding checks.
The vdW suite ran at both one and two OpenMP threads.

On the Ryzen 9 9950X, [the Ar dimer](../../../tools/hpc_tests/vdw_layout.inp)
converged at 4 MPI ranks × 2 OpenMP threads for both `PX/PY = 4/1, 2/2`
and `STRESS = NONE, ANALYTICAL`. Maximum differences across the four runs:

| Local libraries (SHA-256 prefixes) | Energy (Ha) | Printed forces (Ha/bohr) | Analytical stress (bar) |
| --- | ---: | ---: | ---: |
| Pre-alignment `dc41f383` vs alignment fix `0662cb2d` | 1.4e-14 | 0 | 2e-10 |
| Alignment fix `0662cb2d` vs refactor `f5832ed3` | 1.4e-14 | 0 | 2e-10 |
| Refactor `f5832ed3` vs shared C++ kernels `f59c2222` | 1.4e-14 | 0 | 1e-10 |

For `f59c2222`, `cp2k-dev build -j 8 --target cp2k.psmp` and all 12
ASan/UBSan suites in `tools/hpc_tests/run_legality_tests.sh` passed, including
the independent 113-bit and finite-difference checks. At 4 ranks × 2 threads,
153/153 cases passed across `QS/regtest-{dft-vdw-corr-1,dft-vdw-corr-3,ps-implicit-1-1,gpw-2-1,gpw-2-2,grid,gpw-3,ot}`.
The modified translation units passed GCC syntax checks without `__FFTW3`
and Clang syntax checks with it.

## Decision

**Accept the alignment change.** Use the planning buffer only when the
alignment contract prevents direct execution. Packing and unpacking between
planes and the MPI exchange layout remain separate operations.

## Shared C++ kernels

The four plane pack/unpack entry points use one
[`transfer_plane`](../../../src/qs_dispersion_nonloc_kernels.hpp#L1581-L1615).
Channel offsets scale by the batch width; gradient displacements arrive
pre-scaled. Only packing writes padding. `transpose_xz` uses the PW transpose
for each Y slice, swapping X and Z extents for the inverse. The ray gather
uses the same complex transpose as the X transforms.

Single and paired matrix-vector products share one loop with the original
`q1` order. The energy sum uses ordered `std::accumulate`. The following
changes leave the C ABI, FFTW alignment checks and IEEE edge cases intact:

* Removed duplicate `if (n <= 0 || nqs < 2 || nqs > detail::kVdwMaxTabNqs)` in
  [`vdw_q0_bin`](../../../src/qs_dispersion_nonloc_kernels.hpp#L1055) (kept once
  at [`cp2k_hpc_vdw_q0_bin`](../../../src/qs_dispersion_nonloc_ops.cpp#L196)
  using `kVdwMaxTabNqs`, matching `cp2k_hpc_vdw_q0`/`vdw_q0`) and removed
  unreachable `if (n <= 0) return;` in
  [`vdw_div_hpot_ray`](../../../src/qs_dispersion_nonloc_kernels.hpp#L1130)
  (already validated by sole caller
  [`cp2k_hpc_vdw_div_hpot_accum_tile`](../../../src/qs_dispersion_nonloc_ops.cpp#L610-L620)).
* Replaced duplicated manual clamp/bounds boilerplate with `std::clamp<int64_t>`
  in [`vdw_bin8_to_lo0`](../../../src/qs_dispersion_nonloc_kernels.hpp#L475-L477)
  and [`compute_spline_weights`](../../../src/qs_dispersion_nonloc_ops.cpp#L50-L51),
  reused `vdw_bin8_to_lo0` in `vdw_spline_theta_plane_kn_fast` and
  `vdw_accum_pot_plane_kn_body`, and simplified `std::isunordered(s_q0, x_end) ||
  s_q0 != x_end` to `s_q0 != x_end` (unchanged assembly on `objdump`).
* **Verification (`tmp/cpp-slim/h1`)**: GCC 14 non-`__FFTW3` compile passed
  (`after_no_fftw.o`), `objdump` confirmed identical code for
  `cp2k_hpc_vdw_div_hpot_accum_tile` and `vdw_accum_pot_plane_kn_body`, and
  all 12 ASan+UBSan suites in `tools/hpc_tests/run_legality_tests.sh`
  (incl. 113-bit quad precision and `test_vdw_legality` at 1T/2T) passed.
