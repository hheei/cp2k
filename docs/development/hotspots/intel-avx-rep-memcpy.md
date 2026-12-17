# Grid data movement: `__intel_avx_rep_memcpy`

**Open — 54.4% of `__intel_avx_rep_memcpy` self cycles come from Fortran slice-temporary copies around C++ halo wrappers, led by [`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1197-L1238) (`37.00%`).**
This runtime symbol lives in `cp2k.psmp`, not `libcp2k.so.2026.2.1`, and its
self time spans multiple subsystems. Results below separate the earlier `perf1`
capture from [capture C2-64](README.md#capture-c2-64).

## Two-node `perf1`: attribute copy samples

The [C2 and Z1 call graphs](../cupc-ileqm-scaling.md#representative-rank-hardware-counters-and-lbr-callgraphs)
used `fefa3a3`, 64 ranks, one thread per rank, fixed 30 and 10 OT steps
respectively. `perf record -e cycles:u -F 997 --call-graph lbr` on ranks
0, 31, 32 and 63 attributed **11.25–12.03%** of C2 and **13.94–14.93%** of
Z1 sampled user cycles per rank to this symbol (self, not inclusive).

The `transfer_rs2pw_distributed` and `transfer_pw2rs_distributed` call chains
include `halo_pack_3d`, `halo_unpack_copy_3d`, `halo_unpack_add_3d`,
`pack_3d_box_dp` and `unpack_3d_box_dp`. The overall symbol percentage does
not measure the share of any one caller. The original `perf1` raw data was
removed after export; use the saved flat and call-graph reports for this run.

For a new capture, compare `perf report --stdio --no-children` with
`perf report --stdio --children -g caller` on the same profile. The next
test is to count calls and bytes by caller and grid level, separating
overwrite from additive halo updates. A copy that feeds an accumulation
cannot simply be dropped.

## C2-64: exclusive LBR caller attribution and top call site

In [capture C2-64](README.md#capture-c2-64) (`fefa3a3`, distinct from `perf1`),
`PERF_RECORD_MMAP2` and SHA-256 confirm the same binaries across ranks 0, 31,
32 and 63:

* `cp2k.psmp` (SHA-256 `1f6f6293950ed6b0a56305c4b08c9337efe68f58b20811827a192b77b8f88c38`,
  GNU build ID `33cc6238b14205e1170e1c80bb811b184451d2d2`), mapped `r-xp` at
  fixed VA `[0x27a000(0xc5000) @ 0x79000]`, **defines**
  `__intel_avx_rep_memcpy` (`0x331ea0..0x333665`, size `0x17c5`).
* `libcp2k.so.2026.2.1` (SHA-256 `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`,
  no GNU build ID; `r-xp` segment `p_vaddr = 0x225c360`, `p_offset = 0x225b360`),
  mapped at `0x14be8dc98000` (r0), `0x152f7b40d000` (r31), `0x150ffaa3d000`
  (r32), and `0x153b3c3ce000` (r63) (length `0x40cd000`, `@ 0x225b000`; ELF load
  bias `<lib_base> - 0x225c000`), imports `U __intel_avx_rep_memcpy` via
  `__intel_avx_rep_memcpy@plt` (`0x62f9200`) and `_intel_fast_memcpy@plt`
  (`0x6323910`).

### Denominators and LBR methodology

Using `perf report -n --show-total-period --no-children`, `cp2k.psmp`'s
`__intel_avx_rep_memcpy` self totals by rank are:

| Rank | Rank `cycles:u` (`Event count`) | Self samples | Self `Period` (cycles) | Share of rank `cycles:u` |
| --- | ---: | ---: | ---: | ---: |
| Rank 0 | 142,378,627,334 | 5,271 | 16,483,622,540 | 11.58% |
| Rank 31 | 142,209,937,483 | 5,366 | 16,719,708,376 | 11.76% |
| Rank 32 | 139,447,828,319 | 5,296 | 16,358,663,292 | 11.73% |
| Rank 63 | 139,875,632,678 | 5,306 | 16,365,019,456 | 11.70% |
| **Pooled (4 ranks)** | **563,912,025,814** | **21,239** | **65,927,013,664** | **11.69%** |

The separate `libmpifort.so.12.0.0` symbol `__I_MPI___intel_avx_rep_memcpy`
(`0.06%`–`0.07%` per rank, 26–30 samples) is excluded from this denominator.
Using `perf script -G -F pid,time,period,ip,sym,symoff,dso,brstack`, all 21,239
`__intel_avx_rep_memcpy` self samples (`65,927,013,664` cycles) carry a
non-empty LBR branch stack (`0` empty LBRs, `0.00%` unattributed). On
`brstack[0]`, `97.77%` of self period entered through
`__intel_avx_rep_memcpy@plt` (`0x62f9200`), `1.83%` tail-branched from
`vdw_r2c_x_fw_2ch_.DIR.OMP.PARALLEL.2` into `cp2k_vdw_x_fft_fw_chunk_contig`
(`0x5d02590`), `0.24%` via `_intel_fast_memcpy@plt` (`0x6323910`), `0.10%` via
`cp2k.psmp` `_intel_fast_memcpy` (`0x325c30`), and `0.06%` via `0x6324da0`/
`0x6324dc0`.

Each sample is assigned **once** (weighted by sample `period`, never summing
overlapping inclusive stacks) by its first non-trampoline caller IP and
enclosing CP2K routine. Across all 4 ranks (pooled denominator =
`65,927,013,664` cycles):

**Top 3 by direct ELF caller symbol** (unmerged OpenMP `.extracted` clones):
1. `realspace_grid_types_mp_halo_pack_3d_.DIR.OMP.PARALLEL.2` (`0x55beb3e` +
   `0x55bed1b`): **37.00%** (`7,767` samples; `r0` 38.00%, `r31` 36.42%, `r32`
   36.63%, `r63` 36.94%).
2. `cp2k::pw::pack_3d_box_dp [clone .extracted.17]`: **12.56%** (`2,641`
   samples; `r0` 12.72%, `r31` 12.25%, `r32` 12.56%, `r63` 12.73%).
3. `realspace_grid_types_mp_halo_unpack_copy_3d_.DIR.OMP.PARALLEL.2`
   (`0x55bf348`): **8.77%** (`1,950` samples; `r0` 9.18%, `r31` 8.53%, `r32`
   8.85%, `r63` 8.53%).

**Complete mutually exclusive partition by logical CP2K caller** (merging
`.extracted`/`.OMP` clones of the same routine; sums to **100.00%**):

| Logical caller | Samples | Pooled period (cycles) | Share of memcpy self | r0 / r31 / r32 / r63 | Outer / semantic context |
| --- | ---: | ---: | ---: | --- | --- |
| 1. `halo_pack_3d` (OMP body) | 7,767 | 24,391,412,646 | **37.00%** | 38.00 / 36.42 / 36.63 / 36.94% | Compiler slice-temp copy-in (`18.61%`) + copy-out (`18.39%`); outer split: `transfer_pw2rs_distributed_` `18.72%`, `transfer_rs2pw_distributed_` `18.28%`. |
| 2. `cp2k::pw::pack_3d_box_dp` | 4,242 | 13,345,701,122 | **20.24%** | 20.20 / 19.72 / 20.41 / 20.66% | Clones `.extracted.17` (`12.56%`) + base (`4.06%`) + `.extracted` (`3.62%`); `18.31%` called by `halo_pack_3d`, `1.93%` by `pack_3d_box`. |
| 3. `cp2k::pw::unpack_3d_box_dp` | 2,089 | 6,454,255,276 | **9.79%** | 9.69 / 9.36 / 10.04 / 10.09% | Clones `.extracted.30` (`6.03%`) + base (`2.16%`) + `.extracted` (`1.61%`); `8.56%` called by `halo_unpack_copy_3d`, `1.23%` by `unpack_3d_box`. |
| 4. `halo_unpack_copy_3d` (OMP body) | 1,950 | 5,782,551,618 | **8.77%** | 9.18 / 8.53 / 8.85 / 8.53% | Compiler slice-temp copy-in (`0x55bf348`, `realspace_grid_types.F:1328`). |
| 5. `halo_unpack_add_3d` (OMP body) | 1,937 | 5,673,539,772 | **8.61%** | 7.84 / 8.62 / 9.07 / 8.91% | Compiler slice-temp copy-in (`0x55befe8`, `realspace_grid_types.F:1275`). |
| 6. vdW plane/chunk pack & unpack | 2,710 | 8,631,884,869 | **13.09%** | 12.59 / 15.18 / 12.02 / 12.54% | `cp2k_vdw_pack_plane_contig` (`3.88%`), `cp2k_vdw_unpack_plane_contig` (`3.77%`), `cp2k_vdw_x_fft_bw_chunk_contig` (`2.31%`), `vdw_r2c_x_fw_2ch_` (`1.83%`), `cp2k_vdw_pack_rtile_plane` (`1.29%`). |
| 7. Other `libcp2k` & `cp2k.psmp` RTL | 544 | 1,647,668,361 | **2.50%** | 2.50 / 2.18 / 3.00 / 2.34% | HPC OT/RowSlabOp (`1.18%`), `copy_3d_box_dp` (`0.55%`), DBCSR/grid/parser (`0.68%`), `cp2k.psmp` Fortran RTL `for_trim`/`for_concat`/`for_adjustl`/`for__format_value` (`0.10%`, 25 samples from `offload_timeset_`, `cp__l_`, `libxc_add_sections_`, `cp_print_key_section_create_`, `qs_scf_print_scf_summary_`). |
| Unattributed (`NO_LBR` / unresolved) | 0 | 0 | **0.00%** | 0.00 / 0.00 / 0.00 / 0.00% | None. |

**Verification of the "mostly halo pack" claim:** confirmed and sharpened.
Combined non-overlapping `halo_pack_3d` slice temporaries (`37.00%`) plus C++
`pack_3d_box_dp` called inside `halo_pack_3d` (`18.31%`) account for
**55.31%** of all `__intel_avx_rep_memcpy` self cycles. Including
`halo_unpack_copy_3d` (`8.77%`), `halo_unpack_add_3d` (`8.61%`), and
`unpack_3d_box_dp` inside `halo_unpack_copy_3d` (`8.56%`), the `halo_*_3d`
routines account for **81.25%** of all `__intel_avx_rep_memcpy` self cycles —
with **54.4%** (`35,847,504,036 / 65,927,013,664`) spent in compiler-emitted
Fortran slice temporaries rather than the C++ [`pw_ops.cpp`](../../../src/pw/pw_ops.cpp#L67-L138)
copy kernels themselves. That is **6.36%** of the four ranks' pooled sampled
user cycles, not a prediction of wall-time savings.

### Largest direct caller: `halo_pack_3d` (`0x55beb3e` and `0x55bed1b`, `37.00%`)

In [`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1197-L1238), `dst` is
declared `CONTIGUOUS, DIMENSION(lb(1):, lb(2):, lb(3):), INTENT(OUT)`, and
[`cp2k_hpc_pack_3d_box_dp`](../../../src/pw/realspace_grid_types.F#L154-L160)
declares `REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT) :: dst`. However, line
1228 passes the assumed-shape array section `dst(:, :, INT(z_lo):INT(z_hi))`
(`addr2line` maps both `0x55beb3e` and `0x55bed1b` to
`realspace_grid_types.F:1222`). The compiler does not elide a contiguous
temporary for that section inside `!$OMP PARALLEL`, so
`realspace_grid_types_mp_halo_pack_3d_.DIR.OMP.PARALLEL.2` (`0x55be850..0x55bed87`)
executes a stack-allocated copy-in, C++ pack, and copy-out:

```asm
; ELF VAs in libcp2k.so.2026.2.1 (Intel syntax)
; 1. Allocate thread-local stack temporary [rbp-0x30] for nx_d * ny_d * nz_slice doubles
55be9be: imul   r13, r10                   ; r10 = dst_extent(1) [r13+0x30], r13 = dst_extent(2) [r13+0x48]
55be9c2: imul   rax, r13                   ; rax = (z_hi - z_lo + 1) * nx_d * ny_d
55be9c6: lea    rax, [rax*8+0xf]
55be9ce: and    rax, 0xfffffffffffffff0
55be9d2: mov    r12, rsp
55be9d5: sub    r12, rax
55be9d8: mov    QWORD PTR [rbp-0x30], r12  ; temp_dst base
55be9dc: mov    rsp, r12

; 2. Call site #1 (0x55beb3e, 18.61%): copy-in dst(:, :, z_lo:z_hi) -> temp_dst row by row
55beb20: mov    rdi, r10                   ; temp row stride = nx_d * 8
55beb23: imul   rdi, r15                   ; r15 = iy
55beb27: add    rdi, QWORD PTR [rbp-0x60]  ; dst arg to memcpy = temp_dst + plane_off + iy_off
55beb2b: imul   rsi, r15                   ; dst_stride2 * iy
55beb2f: add    rsi, QWORD PTR [rbp-0x58]  ; src arg to memcpy = user dst(:, iy, z_lo+iz)
55beb33: lea    rdx, [rbx*8+0x0]           ; byte length = rbx * 8, rbx = dst_extent(1) ([dst+0x30])
55beb3b: vzeroupper
55beb3e: call   62f9200 <__intel_avx_rep_memcpy@plt> ; taken when rbx >= 13 (55beb62: cmp rbx, 0xd)

; 3. C++ pack kernel writes src -> temp_dst (pack_3d_box_dp, 18.31%)
55bec21: mov    r14, QWORD PTR [rbp-0x30]  ; pushes temp_dst as C dst argument
55bec3c: call   5cea190 <cp2k_hpc_pack_3d_box_dp>

; 4. Call site #2 (0x55bed1b, 18.39%): copy-out temp_dst -> dst(:, :, z_lo:z_hi) row by row
55bed00: imul   rdi, r15                   ; dst arg = user dst(:, iy, z_lo+iz)
55bed04: add    rdi, QWORD PTR [rbp-0x60]
55bed08: imul   rsi, r15                   ; src arg = temp_dst
55bed0c: add    rsi, QWORD PTR [rbp-0x58]
55bed10: lea    rdx, [rbx*8+0x0]           ; byte length = rbx * 8, rbx = dst_extent(1)
55bed18: vzeroupper
55bed1b: call   62f9200 <__intel_avx_rep_memcpy@plt> ; taken when rbx >= 13 (55bed43: cmp rbx, 0xd)
```

For `rbx < 13` doubles (`< 104` bytes), both copy loops take an inline `ymm0`/
`xmm0` path instead of calling `__intel_avx_rep_memcpy@plt`. Notice the `INTENT(OUT)`
`dst` buffer is first read and copied into `temp_dst` at `0x55beb3e` even though
`cp2k_hpc_pack_3d_box_dp` overwrites it, and then copied back out at `0x55bed1b`.
Lines 1275 (`halo_unpack_add_3d`) and 1328 (`halo_unpack_copy_3d`) pass the same
`src(:, :, INT(z_lo):INT(z_hi))` slice form for an `INTENT(IN)` `src` buffer,
matching their single copy-in call sites (`0x55befe8` and `0x55bf348`).

### Reproducible check and limitations

To verify self totals, `brstack` callers, and the `halo_pack_3d` disassembly on
[capture C2-64](README.md#capture-c2-64):

```sh
perf script -i "$pdata" --show-mmap-events | grep -E 'MMAP2.*(cp2k\.psmp|libcp2k)'
perf report -i "$pdata" --stdio --no-children --show-nr-samples --show-total-period \
  | grep -E 'Event count|__intel_avx_rep_memcpy'
perf script -i "$pdata" -G -F pid,time,period,ip,sym,symoff,dso,brstack \
  | grep -E '__intel_avx_rep_memcpy(\+0x[0-9a-f]+)?\s+\(.*/cp2k\.psmp\)'
objdump -d -Mintel --disassemble=realspace_grid_types_mp_halo_pack_3d_.DIR.OMP.PARALLEL.2 "$lib"
```

*Limitations:* LBR cycle samples + call stacks do **not** establish dynamic call
counts or total bytes transferred per call site, and `addr2line` on `C++`
`pw_ops.cpp` / `qs_dispersion_nonloc_ops.cpp` frames returns `:?` (no line
entries for those C++ objects in the measured library).

**Next test:** pass a contiguous base element `dst(lb(1), lb(2), INT(z_lo))` (or
`C_LOC` slice-offset pointer) instead of `dst(:, :, INT(z_lo):INT(z_hi))` in
[`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1228) (and `halo_unpack_*`
at lines 1275 and 1328), rebuild, and verify in `objdump` that `halo_pack_3d_.DIR.OMP.PARALLEL.2`
contains zero `call __intel_avx_rep_memcpy@plt` instructions before benchmarking.
