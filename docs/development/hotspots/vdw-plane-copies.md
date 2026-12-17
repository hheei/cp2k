# vdW plane/chunk `memcpy` attribution and FFTW alignment check

Functions: `cp2k_vdw_pack_plane_contig`, `cp2k_vdw_unpack_plane_contig`,
`cp2k_vdw_x_fft_{fw,bw}_chunk_contig`, `cp2k_vdw_pack_rtile_plane`
([`src/qs_dispersion_nonloc_kernels.hpp`](../../../src/qs_dispersion_nonloc_kernels.hpp#L1641-L1788)
and [`src/qs_dispersion_nonloc.F`](../../../src/qs_dispersion_nonloc.F#L2292-L2780)).

**The fork's X-FFT alignment guard triggers extra copies on ileqm.** The
forward transform stages through `scratch_a` and the backward transform through
`scratch_b` when the corresponding addresses differ modulo 64. In the 64-rank
pointer probe, every mismatch was 32 bytes and the addresses belonged to the
same FFTW alignment class. The installed FFTW library accepts these addresses
for the tested plans. This is independent of the Fortran halo temporary.

After the halo fix, 18.94% of the sampled copy period was spent moving vdW
planes into or out of the MPI exchange layout, and 7.38% staging FFT chunks.
The latter was 0.42% of sampled user cycles. The pointer probe and the cycle
profiles are separate runs, so the ranks taking the copy path may differ.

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

## Decision

The alignment copies are explicit C++ staging introduced by the fork. The
other major group is the plane rearrangement for the current `MPI_Alltoallv`
layout. Neither group is a hidden Fortran slice copy. Keep the safety check in
production pending a matched comparison using the provider's actual alignment
classes. The isolated probe measured compatibility, not a wall-time gain.
