# Grid data movement: post-halo `__intel_avx_rep_memcpy` attribution

**The three wrapper temporaries disappeared.** The compiled wrappers no longer
contain the copy calls, and neither the wrappers nor their immediate Fortran
callers appear as direct copy sites in the new profile. The C++ kernels still
pack and unpack the data. `__intel_avx_rep_memcpy` fell from 11.69% to 5.74%
of sampled user cycles. The 54.26% drop in that routine's sampled period
(65.93B → 30.16B) is distinct from the [6.54% wall-time reduction](intel-avx-rep-memcpy.md#formal-production-implementation-and-verification)
measured without profiling in a matched ABBA experiment. The earlier `C2-64`
profile used `contract`. `RES_NEW` includes the OT update and halo fix
(`2294a2e`), but predates the vdW alignment fix (`fca5aaf`).

## Where the remaining copies come from

| Data movement | Hits | Sampled period | Share of copy period | Share of user period |
| --- | ---: | ---: | ---: | ---: |
| [PW halo](pw-pack-3d-box.md): RS grid ↔ neighbor buffers | 6,085 | 18,321,563,774 | 60.76% | 3.49% |
| [PW redistribution](pw-pack-3d-box.md): grid ↔ peer buffers | 696 | 2,214,443,881 | 7.34% | 0.42% |
| [vdW planes](vdw-plane-copies.md): FFT output ↔ exchange layout | 1,793 | 5,710,784,466 | 18.94% | 1.09% |
| [vdW X-FFT](vdw-plane-copies.md): alignment-dependent staging | 705 | 2,227,026,681 | 7.38% | 0.42% |
| vdW metadata and spline copies | 3 | 9,646,626 | 0.03% | <0.01% |
| Other (breakdown below) | 551 | 1,672,968,554 | 5.55% | 0.32% |

For each of the 6,781 samples in the two C++ PW kernels, take the nearest
outer real-space-grid call in the recorded branch stack. The halo call sites
`0x55bf91f` and `0x55bfc23` give 4,157 pack and 1,928 unpack samples. Transfer
sites `0x55c07b8`, `0x55c15b1`, `0x55b7bc4`, `0x55b2b1c` give the remaining
247, 184, 165 and 100 samples. Each call site is an ELF virtual address in
`RES_NEW`, not a process address. These measurements describe one runtime
copy symbol; they do not count inlined copies, bytes or MPI library traffic.

## Post-fix C2 `2×32` `RES_NEW` LBR capture (`956744`)

Matched the [C2-64](README.md#capture-c2-64) capture conditions (`comput[26,29]`, `-N2 -n64 --ntasks-per-node=32 -c1 --cpu-bind=cores --distribution=block:block --mpi=pmi2`, `OMP_NUM_THREADS=1`, `RS_GRID 8 8 1`, fixed 30 OT steps, `perf record -e cycles:u -F 997 --call-graph lbr` on ranks `0, 31, 32, 63`, plus `perf stat` on ranks `1, 33`) using the formal [`realspace_grid_types.F`](../../../src/pw/realspace_grid_types.F#L1227-L1333) build `RES_NEW`:

* **Executable:** `cp2k.psmp` (SHA-256 `1f6f6293950ed6b0a56305c4b08c9337efe68f58b20811827a192b77b8f88c38`, GNU build ID `33cc6238b14205e1170e1c80bb811b184451d2d2`), `R E` segment (`vaddr 0x27aa40`, `offset 0x79a40`, bias `0x201000`), defining `_intel_fast_memcpy` (`0x325c30`, `0x16` B) and `__intel_avx_rep_memcpy` (`0x331ea0..0x333665`, `0x17c5` B).
* **Shared library (`RES_NEW`):** `libcp2k.so.2026.2.1` (SHA-256 `316d199b5716c23033cf02503807d62f2e48916c1d74e33179e15b92caa0af0f`, no GNU build ID; `R E` segment `p_vaddr = 0x225cbe0`, `p_offset = 0x225bbe0`, segment `p_vaddr - p_offset = 0x1000`), mapped `r-xp` (`@ 0x225b000`, length `0x40ce000`) at `0x14bcfbd7f000` (r0), `0x14b1b0581000` (r31), `0x14cef0d77000` (r32), and `0x1486ef2e1000` (r63). Compared against `contract` (`a0f2817a...`, `p_vaddr = 0x225c360`, `p_offset = 0x225b360`, bias `0x1000`).
* **Input & numerical verification:** `case.inp` SHA-256 `d94ca0ed9b9c4f477d806af0c3d13f075eb3385a5af701c545db401c9cf2b4d7`; `ENERGY| = -1147.091367848348909 Ha`, `CP2K = 42.319 / 42.330 s` (`transfer_rs2pw = 3.012 / 3.446 s`, `transfer_pw2rs = 2.649 / 2.656 s`), matching `C2-contract-2-64-slab-full-a` and `C2-hotcheck-RES_OLD_1` (`ΔE = 2.28e-13 Ha`, `max|ΔF| = 1.000e-13 Ha/bohr` across 603 components, `max|Δconstraint| = 2e-12`, `Δstrength = 0`, 30 OT printed steps and all 31 `CDFT atomic charges` tables identical). Hardware counters (`perfstat` on non-LBR ranks): `r1` `133.83B cycles:u` / IPC `1.93` / `190.5M` LLC load misses; `r33` `131.34B cycles:u` / IPC `1.92` / `190.5M` LLC load misses.

### Resolved ELF symbol addresses (`contract` vs. `RES_NEW`)

| Symbol (`libcp2k.so.2026.2.1`) | `contract` (`a0f2817a...`) | `RES_NEW` (`316d199b...`) | Change |
| --- | --- | --- | --- |
| `halo_pack_3d_.DIR.OMP.PARALLEL.2` | `0x55be850` (`0x537` B) | `0x55bf7b0` (`.split201`, `0x183` B) | Temp copies removed |
| `halo_unpack_add_3d_.DIR.OMP.PARALLEL.2` | `0x55bed90` (`0x357` B) | `0x55bf940` (`.split201`, `0x177` B) | Temp copy removed |
| `halo_unpack_copy_3d_.DIR.OMP.PARALLEL.2` | `0x55bf0f0` (`0x357` B) | `0x55bfac0` (`.split201`, `0x177` B) | Temp copy removed |
| `transfer_rs2pw_distributed_` | `0x55aa130` (`0x91a5` B) | `0x55aaa90` (`0x9465` B) | No added copy |
| `transfer_pw2rs_distributed_` | `0x55b3620` (`0x91b6` B) | `0x55b4240` (`0x94f2` B) | No added copy |
| `cp2k::pw::pack_3d_box_dp` (base / `.extracted.17` / `.extracted`) | `0x5ce4580` / `0x5ce6ed0` / `0x5ce6d90` | `0x5ce4ea0` / `0x5ce77f0` / `0x5ce76b0` | Unchanged |
| `cp2k::pw::unpack_3d_box_dp` (base / `.extracted.30` / `.extracted`) | `0x5ce4ad0` / `0x5ce7370` / `0x5ce7230` | `0x5ce53f0` / `0x5ce7c90` / `0x5ce7b50` | Unchanged |
| `cp2k::pw::copy_3d_box_dp` (base / `.extracted`) | `0x5ce58a0` / `0x5ce7be0` | `0x5ce61c0` / `0x5ce8500` | Unchanged |
| `cp2k_vdw_{pack_plane,unpack_plane,x_fft_bw,x_fft_fw,pack_rtile}` | `0x5d02{e10,f10,6b0,590,9d0}` | `0x5d03{730,830}`, `0x5d02{fd0,eb0}`, `0x5d032f0` | Unchanged |

### Denominators and comparison against `C2-64`

Using `perf report -n --show-total-period --no-children`, `__intel_avx_rep_memcpy` (`cp2k.psmp`) self totals are:

| Rank | `perf report` `cycles:u` | `memcpy` hits | `memcpy` self `Period` | `RES_NEW` share | `C2-64` (`fefa3a3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank 0 (`r0`) | 132,103,763,190 | 2,479 | 7,640,370,216 | 5.78% | 11.58% (5,271 / 16.48B) |
| Rank 31 (`r31`) | 132,748,590,535 | 2,354 | 7,248,936,727 | 5.46% | 11.76% (5,366 / 16.72B) |
| Rank 32 (`r32`) | 129,923,060,852 | 2,518 | 7,713,648,705 | 5.94% | 11.73% (5,296 / 16.36B) |
| Rank 63 (`r63`) | 130,654,402,384 | 2,482 | 7,553,478,334 | 5.78% | 11.70% (5,306 / 16.37B) |
| **Pooled (4 ranks)** | **525,429,816,961** | **9,833** | **30,156,433,982** | **5.74%** | **11.69% (21,239 / 65.93B)** |

Pooled matched `perf script` user-DSO totals are `164,937` samples (`510,082,486,944` cycles; `5.91%` memcpy share), and `libmpifort.so.12.0.0` `__I_MPI___intel_avx_rep_memcpy` (`104` hits, `327,261,964` cycles, `0.06%`) is excluded identically to `C2-64`. On `brstack[0]`, `95.07%` entered via `__intel_avx_rep_memcpy@plt` (`0x62f9b20`), `4.05%` tail-branched from `vdw_r2c_x_fw_2ch_` to `cp2k_vdw_x_fft_fw_chunk_contig` (`0x5d02eb0`), `0.68%` via PLT wrappers (`0x6324230`/`0x63256e0`/`0x63256c0`), and `0.19%` via `cp2k.psmp` `_intel_fast_memcpy` (`0x325c30`).

### Mutually exclusive attribution (every sample counted once)

**Top 3 by direct unmerged ELF symbol** (pooled `RES_NEW` denominator = `30,156,433,982` cycles):
1. `cp2k::pw::pack_3d_box_dp [clone .extracted.17]`: **27.75%** (`2,715` hits, `8,368,621,815` cycles; `r0` 28.40%, `r31` 28.14%, `r32` 26.73%, `r63` 27.76%).
2. `cp2k::pw::unpack_3d_box_dp [clone .extracted.30]`: **13.12%** (`1,381` hits, `3,955,930,906` cycles; `r0` 13.27%, `r31` 13.13%, `r32` 13.16%, `r63` 12.90%).
3. `cp2k::pw::pack_3d_box_dp` (base): **10.02%** (`985` hits, `3,022,573,903` cycles; `r0` 9.17%, `r31` 9.96%, `r32` 10.24%, `r63` 10.72%).

**Complete partition by logical CP2K caller vs. `C2-64` (sums to 100.00%):**

| Logical caller category | `RES_NEW` hits | `RES_NEW` period (cycles) | Share of `memcpy` self | Share of `cycles:u` (`525.43B`) | `C2-64` period (and share) | Outer / sub-category detail |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1. `halo_{pack,unpack_*}_3d` Fortran temps | **0** | **0** | **0.00%** | **0.00%** | 35,847,504,036 (54.37%) | Eliminated; `transfer_{rs2pw,pw2rs}_distributed_` direct calls also **0** hits (`0`). |
| 2. `cp2k::pw::pack_3d_box_dp` (C++ PW) | 4,588 | 14,058,629,064 | **46.62%** | 2.68% | 13,345,701,122 (20.24%) | Clones `.extracted.17` (`27.75%`) + base (`10.02%`) + `.extracted` (`8.85%`); `42.05%` called from `halo_pack_3d`, `4.57%` from local `transfer_{rs2pw,pw2rs}_distributed_`. |
| 3. `cp2k::pw::unpack_3d_box_dp` (C++ PW) | 2,193 | 6,477,378,591 | **21.48%** | 1.23% | 6,454,255,276 (9.79%) | Clones `.extracted.30` (`13.12%`) + base (`4.63%`) + `.extracted` (`3.73%`); `18.70%` called from `halo_unpack_copy_3d`, `2.78%` from local `transfer_{pw2rs,rs2pw}_distributed_`. |
| 4. vdW plane/chunk/rtile/spline | 2,501 | 7,947,457,773 | **26.35%** | 1.51% | 8,631,884,869 (13.09%) | `cp2k_vdw_pack_plane_contig` (`8.54%`), `cp2k_vdw_unpack_plane_contig` (`7.67%`), `cp2k_vdw_x_fft_fw_chunk_contig` (tail jump attributed to `vdw_r2c_x_fw_2ch_`, `4.05%`, `r31`/`r32`), `cp2k_vdw_x_fft_bw_chunk_contig` (`3.33%`, `r0`/`r63`), `cp2k_vdw_pack_rtile_plane` (`2.73%`), plus `vdw_accum_pot_plane_kn<2>`, `vdw_r2c_fw_2ch_`, `cp2k_vdw_spline_theta_plane_k2` (`0.03%`). |
| 5. **Other** (`libcp2k` & `cp2k.psmp` RTL) | 551 | 1,672,968,554 | **5.55%** | 0.32% | 1,647,668,361 (2.50%) | Breakdown below (`+1.5%` in absolute cycles vs. `C2-64`). |
| 6. Unattributed (`NO_LBR` / unresolved) | 0 | 0 | **0.00%** | 0.00% | 0 (0.00%) | Zero empty LBRs across all 9,833 samples. |

**Exact breakdown of remaining `Other` (`551` hits, `1,672,968,554` cycles, `5.55%` of `RES_NEW` `memcpy` self):**

| `Other` subgroup | Hits | Period (cycles) | Share of `memcpy` self | Representative callers (enclosing CP2K context) |
| --- | ---: | ---: | ---: | --- |
| OT / `RowSlabOp` | 274 | 821,140,646 | **2.72%** | `cp2k_hpc_ot_session::{compute_p_and_funcs,compute_dm,compute_derivative,diis_step}` (`2.39%`), `RowSlabOp::import_dbcsr` (`0.32%`), `ot_hpc_compute_dm_` (`0.01%`). |
| `cp2k::pw::copy_3d_box_dp` | 116 | 371,777,475 | **1.23%** | Direct local RS↔PW box copy (`0x5ce61c0`). |
| DBCSR / `libxs` | 68 | 210,835,786 | **0.70%** | `ensure_array_size_d_` (`0.20%`), `dbcsr_data_copy_aa2_` (`0.08%`), `prepare_buffers_d_` (`0.08%`), `hybrid_alltoall_d1` (`0.08%`), `internal_libxs_mcopy_tile_avx2` (`0.07%`), `tree_to_linear_d_` (`0.07%`), `dbcsr_copy_` (`0.03%`), iterators/work (`0.08%`). |
| Grid / FFT / CorePP / Implicit | 46 | 137,644,727 | **0.46%** | `collocate_internal` (`0.24%`), `grid_cpu_factorized_cab_to_cxyz` (`0.16%`), `build_core_ppl_` (`0.02%`), `ps_implicit_prepare_blocks_` (`0.01%`), `fft3d_ps_` (`0.01%`), `build_core_ppnl_` (`0.01%`). |
| Input / Parser / MPI util | 27 | 73,181,151 | **0.24%** | `keyword_create_`, `val_create_`, `copy_buffer_type_`, `cp_print_key_section_create_`, `parser_search_string_`, `cp_mpi_sum_long`, `cp_1d_r_sort_low_`, `section_create_`, `add_all_references_`, `mp_sum_im_`. |
| `cp2k.psmp` Fortran RTL | 20 | 58,388,769 | **0.19%** | `for_concat`, `for_trim`, `for_adjustl`, `for__cvt_value` (inside `offload_timeset_`, `cp__l_`, `cp_print_key_section_create_`, `libxc_add_sections_`, `parser_read_line_low_`, `dbcsr_copy_`). |

### Decision

Keep the C++ box kernels. [Y dominates halo packing time](pw-halo-pack-axis.md),
but [direct Y exchange](pw-halo-y-exchange.md) did not establish a wall-time
benefit. The [vdW alignment change](vdw-plane-copies.md) separately removed
all observed X-FFT staging in the C2 probe.

### Reproducible commands

```sh
perf script -i "$pdata" --show-mmap-events | grep -E 'PERF_RECORD_MMAP2.*(cp2k\.psmp|libcp2k)'
readelf -lW "$lib_res_new" | grep -E 'LOAD.*R E'
perf report -i "$pdata" -n --show-total-period --stdio --no-children \
  | grep -E 'Event count|__intel_avx_rep_memcpy'
perf script -i "$pdata" -G -F pid,time,period,ip,sym,symoff,dso,brstack \
  | grep -E '__intel_avx_rep_memcpy(\+0x[0-9a-f]+)?\s+\(.*/cp2k\.psmp\)'
```
