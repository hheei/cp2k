# Grid data movement: `__intel_avx_rep_memcpy`

**Remove compiler-generated copies at three Fortran call sites; keep the C++
packing kernels.** On two ileqm nodes the [production change](#formal-production-implementation-and-verification)
cut fixed-30-step C2 wall time by 6.54% and let Z1 run with the default
worker stack. See the [interface history](halo-pack-3d-history.md) and
[compiler comparison](halo-pack-3d-codegen.md) for the origin of the copies.
Source line numbers in the profiling and scratch sections refer to `fefa3a3`.

This runtime symbol lives in `cp2k.psmp`, not `libcp2k.so.2026.2.1`, and its
self time spans multiple subsystems. Results below separate the earlier `perf1`
capture from [capture C2-64](README.md#capture-c2-64) and the causal A/B test.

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

Rows 2 and 3 are [explicit C++ box copies](pw-pack-3d-box.md), distinct from
the wrapper temporaries in rows 1, 4 and 5. In row 6, the Fortran label on
1.83% of the period is the last recorded call before a tail jump in
`cp2k_vdw_x_fft_fw_chunk_contig`. The [vdW disassembly](vdw-plane-copies.md)
identifies the actual copy as C++ staging from `scratch_a` into `g_chunk`.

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

In the original `halo_pack_3d`, `dst` is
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

## C2-64 A/B: eliminate Fortran halo-buffer slice temporaries

Tested a single-variable scratch patch to
[`realspace_grid_types.F`](../../../src/pw/realspace_grid_types.F#L1199-L1329)
(`B0` vs. identically rebuilt unmodified control `A`, linking against the
`fefa3a3` objects into independent `libcp2k.so.2026.2.1` builds without altering
any C++ kernel, arithmetic, or MPI calls):

1. Change the halo-buffer dummy in
   [`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1199-L1233) (`dst`),
   [`halo_unpack_add_3d`](../../../src/pw/realspace_grid_types.F#L1247-L1281) (`src`),
   and [`halo_unpack_copy_3d`](../../../src/pw/realspace_grid_types.F#L1295-L1329) (`src`)
   from `CONTIGUOUS, DIMENSION(lb(1):, lb(2):, lb(3):)` assumed-shape to
   explicit-shape `DIMENSION(lb(1):ub(1), lb(2):ub(2), lb(3):ub(3))` (dropping
   `CONTIGUOUS`, which Fortran disallows on explicit-shape dummies).
2. Replace `dst(:, :, INT(z_lo):INT(z_hi))` and `src(:, :, INT(z_lo):INT(z_hi))`
   at lines 1228, 1275, and 1328 with the scalar base element
   `dst(lb(1), lb(2), INT(z_lo))` / `src(lb(1), lb(2), INT(z_lo))`, using
   standard Fortran sequence association onto the C-binding `DIMENSION(*)`
   dummy.

All eight caller actual arguments (`send_buf_3d_down/up`, `recv_buf_3d_down/up`
in `transfer_rs2pw_distributed` and `transfer_pw2rs_distributed`) are already
declared `ASYNCHRONOUS, CONTIGUOUS, DIMENSION(:, :, :), POINTER`
(original lines 1390–1392 and 1998–2000) and rank-remapped
onto contiguous 1D `halo_buf` slices, with `IF (ub < lb) RETURN` guarding empty
slices before indexing.

### Legality, multi-thread bounds, and `objdump` checks

* **`gfortran` 13.3** (`-O2 -fopenmp -Wall -Wextra -Warray-temporaries -fcheck=all,array-temps`,
  `OMP_NUM_THREADS=4`, `nz=0..13`): zero `-Warray-temporaries` warnings and zero
  runtime array temporaries when callers pass `CONTIGUOUS` pointers (a control
  pointer omitting `CONTIGUOUS` triggered `-Warray-temporaries` at the caller).
* **`ifx` 2026.2.0** (`-O2 -qopenmp -stand f08 -check arg_temp_created,bounds`),
  linked directly against compiled `pw_ops.cpp.o` (`cp2k::pw::pack_3d_box_dp`,
  `unpack_3d_box_dp`, `unpack_add_3d_box_dp`) for `nz=0..17` (covering non-divisible
  Z slices with `OMP_NUM_THREADS=1, 3, 4` and out-of-bounds guard canaries):
  passed all checks with zero `arg_temp_created` or bounds violations.
* **Production `ifx -O3` `objdump`** (`A` SHA-256 `9ff125da...` vs. `B0` SHA-256 `0dba39bd...`):
  * `halo_pack_3d_.DIR.OMP.PARALLEL.2` shrank from `0x537` bytes (`2` `memcpy`
    calls, `3` stack-temp `sub r1X,rax`/`mov rsp,r1X` ops) to `.split318` `0x183`
    bytes (`0` `memcpy`, `0` stack-temp ops), passing `&dst(lb(1), lb(2), z_lo)`
    directly to `cp2k_hpc_pack_3d_box_dp`.
  * `halo_unpack_add_3d_.DIR.OMP.PARALLEL.2` (`0x357`, `1` `memcpy`, `1`
    stack-temp) and `halo_unpack_copy_3d_.DIR.OMP.PARALLEL.2` (`0x357`, `1`
    `memcpy`, `1` stack-temp) both shrank to `0x177` bytes (`0` `memcpy`, `0`
    stack-temp ops).
  * Callers `transfer_rs2pw_distributed_` (`0x91a5` → `0x9465` B) and
    `transfer_pw2rs_distributed_` (`0x91b6` → `0x94f2` B) kept identical
    `for_contig_array` (`14`) and `__intel_avx_rep_memcpy` (`20`) call counts
    (`sub r1X,rax` stack-temp ops `6→5` and `10→6`); no temporary moved to
    callers.

### Fixed-work 2×32 C2 ABBA results (`956744`, no `perf`)

Matched [C2-64](README.md#capture-c2-64) layout (`comput[26,29]`,
`-N2 -n64 --ntasks-per-node=32 -c1 --cpu-bind=cores --distribution=block:block --mpi=pmi2`,
`OMP_NUM_THREADS=1`, `RS_GRID 8 8 1`, `case.inp` SHA-256 `d94ca0ed...`,
`cp2k.psmp` SHA-256 `1f6f6293...`), fixed 30 OT steps (**not** converged) in
`A1 → B1 → B2 → A2` order:

| Run | `CP2K` avg / max (s) | `transfer_rs2pw` (313 calls) avg / max (s) | `transfer_pw2rs` (313 calls) avg / max (s) | `ENERGY\|` (Ha) |
| --- | ---: | ---: | ---: | ---: |
| `A1` (`A`) | 44.545 / 44.549 | 4.445 / 4.880 | 4.030 / 4.038 | -1147.091367848349364 |
| `A2` (`A`) | 44.572 / 44.577 | 4.391 / 4.806 | 4.066 / 4.076 | -1147.091367848349364 |
| `B1` (`B0`) | 41.833 / 41.836 | 3.075 / 3.520 | 2.599 / 2.604 | -1147.091367848349137 |
| `B2` (`B0`) | 41.726 / 41.729 | 3.057 / 3.490 | 2.643 / 2.655 | -1147.091367848349364 |
| **Mean (`A` → `B0`)** | **44.559 → 41.780 / 44.563 → 41.782 (-2.781 s, -6.24%)** | **4.418 → 3.066 / 4.843 → 3.505 (-1.338 s, -27.63%)** | **4.048 → 2.621 / 4.057 → 2.630 (-1.428 s, -35.19%)** | **max ΔE = 2.27e-13** |

* **Timing:** Both transfer timers fell along with the `CP2K` wall time.
  Rank maxima need not occur on the same rank, so their sum is not an exact
  critical-path attribution. The wall-time ranges do not overlap (`A` `44.549–44.577 s` vs. `B0`
  `41.729–41.836 s`). Non-halo timers stayed within run-to-run noise
  (`mp_alltoall_z11v` avg `9.205 → 9.493 s`, `grid_collocate_task_list` max
  `4.551 → 4.570 s`, `grid_integrate_task_list` max `4.772 → 4.683 s`).
* **Numerical agreement** (against both `contract` and `A1`/`A2`): 30-step OT
  trajectory identical (`max ΔOT_E = 0`), all 31 CDFT atomic charge tables (57
  lines each) identical (`tables == True`), `Δstrength = 0`, `max Δconstraint ≤ 3.000e-12`
  (`≤ 2.000e-12` vs. `contract`), `max ΔE ≤ 2.270e-13 Ha` (`0.000` for `B1` vs.
  `contract`), and `max ΔF ≤ 1.000e-12 Ha/bohr` across all 603 force components
  (`2.000e-13 Ha/bohr` vs. `contract`).

**Accept for production:** explicit-shape halo-buffer dummies with scalar base
elements eliminate all compiler-emitted halo slice temporaries cleanly, cut
fixed-30-OT C2 wall time by `2.78 s` (`-6.24%`), and match the numerical
baseline to `10⁻¹²` Ha/bohr.

## Formal production implementation and verification

Landed the single-path Fortran halo-buffer fix directly in
[`realspace_grid_types.F`](../../../src/pw/realspace_grid_types.F#L1199-L1329):

* [`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1199-L1233) (`dst`),
  [`halo_unpack_add_3d`](../../../src/pw/realspace_grid_types.F#L1247-L1281) (`src`),
  and [`halo_unpack_copy_3d`](../../../src/pw/realspace_grid_types.F#L1295-L1329) (`src`)
  now take explicit-shape `DIMENSION(lb(1):ub(1), lb(2):ub(2), lb(3):ub(3))`
  buffers and pass the contiguous scalar base element `dst(lb(1), lb(2), INT(z_lo))` /
  `src(lb(1), lb(2), INT(z_lo))` into `cp2k_hpc_*_3d_box_dp`.
* Removed the dead `IF (.TRUE.) ... ELSE ... END IF` fallback branches and
  unused `y, z` locals while keeping the empty-box guard (`ub < lb`), grid
  strides, non-overlapping OpenMP Z-slice partition, and C++ kernel arithmetic
  unchanged.

### Matched `ileqm` cluster verification (`956744`, `comput[26,29]`)

Verified with same-version matched `libcp2k.so.2026.2.1` builds linking
`fefa3a3` objects plus the updated `dev` OT `res` objects (6 modified OT source
files verified bit-identical to `3da5d09`) with unmodified `realspace_grid_types.F`
(`RES_OLD`, SHA-256 `c7ddc679...`) versus formal `dev` `realspace_grid_types.F`
(`RES_NEW`, SHA-256 `316d199b...`), paired with `cp2k.psmp` (`1f6f6293...`):

* **`objdump` (`ifx -O3`):** `halo_pack_3d_.DIR.OMP.PARALLEL.2` shrank from
  `0x537` bytes (`2` `memcpy`, `3` stack-temp ops) in `RES_OLD` to `.split201`
  `0x183` bytes (`0`, `0`) in `RES_NEW`; `halo_unpack_add_3d_.DIR.OMP.PARALLEL.2`
  and `halo_unpack_copy_3d_.DIR.OMP.PARALLEL.2` shrank from `0x357` bytes (`1`,
  `1`) to `.split201` `0x177` bytes (`0`, `0`). Callers
  `transfer_rs2pw_distributed_` (`0x91a5 → 0x9465` B) and
  `transfer_pw2rs_distributed_` (`0x91b6 → 0x94f2` B) kept `14`
  `for_contig_array` and `20` `memcpy` calls (`stack_tmp` `6→5` and `10→6`).
* **Z1 `16×2` (`600 Ry` Neumann-Z, `-N2 -n32 --ntasks-per-node=16 -c2`,
  `OMP_NUM_THREADS=2`, `RS_GRID 8 4 1`, `case.inp` `0a5b932d...`, fixed 10 OT):**
  * `Z1-hotcheck-RES_NEW-unset` with `OMP_STACKSIZE`/`KMP_STACKSIZE`/`GOMP_STACKSIZE`
    explicitly unset completed (`rc=0`), resolving the prior 4 MiB OpenMP
    thread-stack `SIGSEGV` in `halo_pack_3d` ([`cupc-ileqm-hybrid.md`](../cupc-ileqm-hybrid.md)):
    `ENERGY| = -1146.762606560888798 Ha`, `CP2K = 23.644 / 23.646 s` avg / max
    (`transfer_rs2pw = 1.344 / 1.516 s`, `transfer_pw2rs = 1.252 / 1.258 s`).
  * Matched large-stack control `Z1-hotcheck-RES_OLD-64m` (`OMP_STACKSIZE=64M`):
    `ENERGY| = -1146.762606560888798 Ha`, `CP2K = 24.947 / 24.949 s`
    (`transfer_rs2pw = 1.942 / 2.117 s`, `transfer_pw2rs = 1.892 / 1.899 s`);
    `ΔE = 0.000e+00 Ha`, `max|ΔF| = 1.000e-14 Ha/bohr` across all 603 force
    components, 10 OT printed steps identical (`ΔE = 2.274e-13 Ha`,
    `max|ΔF| = 0.000` vs. `Z1-hhybrid-2-32-16x2-rs841-full-a` on `contract`).
  * Multi-thread non-divisible Z harness check (`ifx -O2 -qopenmp -stand f08 -check arg_temp_created,bounds`
    against `pw_ops.cpp.o`, `OMP_NUM_THREADS=1, 3, 4` on `comput26`): passed.
* **C2 `2×32` (`350 Ry` Hirshfeld CDFT, `-N2 -n64 --ntasks-per-node=32 -c1`,
  `OMP_NUM_THREADS=1`, `RS_GRID 8 8 1`, `case.inp` `d94ca0ed...`, fixed 30 OT, ABBA
  `RES_OLD_1 → RES_NEW_1 → RES_NEW_2 → RES_OLD_2`):**
  * Mean `CP2K`: `44.884 → 41.949 s` avg / `44.888 → 41.9515 s` max (`-6.54%`;
    OLD `45.288, 44.488 s`, NEW `41.712, 42.191 s`);
    `transfer_rs2pw` (313 calls): `4.365 → 3.039 s` avg / `4.7905 → 3.464 s` max
    (`-30.37%` / `-27.69%`); `transfer_pw2rs` (313 calls): `4.091 → 2.666 s`
    avg / `4.0975 → 2.6725 s` max (`-34.82%` / `-34.78%`). Other measured timers changed little
    (`mp_alltoall_z11v` max `10.468 → 10.462 s`,
    `grid_collocate_task_list` max `4.540 → 4.548 s`,
    `grid_integrate_task_list` max `4.684 → 4.710 s`).
  * Numerical agreement (`RES_NEW_1/2` vs. `RES_OLD_1/2` and `C2-contract-2-64-slab-full-a`):
    `ENERGY|` `-1147.091367848349137` (`RES_OLD_1`, `contract`),
    `-1147.091367848348682` (`RES_NEW_1`), `-1147.091367848349364 Ha`
    (`RES_NEW_2`, `RES_OLD_2`). Relative to `RES_OLD_1` (and `contract`):
    `max|ΔE| = 4.55e-13 Ha`, `max|Δconstraint| = 2e-12` (34 blocks).
    Across all ABBA pairings (including `RES_NEW_1` vs. `RES_OLD_2` and
    `RES_NEW_1` vs. `RES_NEW_2`): `max|ΔE| = 6.82e-13 Ha`,
    `max|ΔF| = 1.000e-11 Ha/bohr` (603 components), all 30 OT printed energies
    identical, `max|Δconstraint| = 3e-12`, `Δstrength = 0`, and all 31
    `CDFT atomic charges` tables identical.

### Local `dev` verification

* `cp2k-dev build -j 8 --target cp2k.psmp`: succeeded.
* `tools/hpc_tests/run_legality_tests.sh`: all 12 ASan+UBSan suites passed
  (including OT MPI `1x1T` and `2x2T`).
* `cp2k-dev test --no-build --ranks 4 --threads 2`: `QS/regtest-gpw-2-1` +
  `QS/regtest-gpw-2-2` (`24/24` OK), `QS/regtest-gpw-3` + `QS/regtest-ot`
  (`80/80` OK), `QS/regtest-grid` (`16/16` OK), and distributed `H2O-8` in
  `QS/regtest-gpw-4` OK.
* **Matched `4×2` same-version control** (isolated scratch relink using
  `3da5d09:src/pw/realspace_grid_types.F`, `libcp2k.so.2026.2.1` SHA-256
  `20f8f392...`, vs. formal `dev` `dc41f383...`, identical flags and dependencies
  across `QS/regtest-gpw-4`, `QS/regtest-cdft-1`, `QS/regtest-cdft-hirshfeld`):
  both produced `64 / 69` OK, `1` WRONG, `4` FAILED with identical failure
  modes and `≤ 4.4e-13 Ha` difference:
  * `h2o-otdiag.inp` (`QS/regtest-gpw-4`): first diff at `OT eigensolver`
    warning gradient (`0.1516936931E-04` vs. `...34E-04`), final `Total energy`
    `-17.09951346556715` vs. `...671` (`|ΔE| = 4.4e-13 Ha`), both `WRONG RESULT`
    (`2.77e-10 > 8e-13`).
  * `water-cdft-9.inp` (`QS/regtest-cdft-1`): first diff in outer iter 1 `Core
    Hamiltonian energy` (`1.3e-13 Ha`), outer iter 2 `Total energy`
    `-76.26808370866976` vs. `...82` (`6e-14 Ha`), constraint `9.993315307080`,
    both `CDFT SCF loop FAILED` after 23 steps (`qs_scf.F:1346`).
  * `HeH-cdft-1..3` (`QS/regtest-cdft-hirshfeld`): first diff at `Core
    Hamiltonian energy` (`3e-14 Ha`), `Total energy` `-3.01067446617599` vs.
    `...98` (`1e-14 Ha`), identical constraints (`1.135281643193`,
    `1.681172869381`, `1.197176182553`), all `CDFT SCF loop FAILED` after 1
    step (`qs_scf.F:1346`).
