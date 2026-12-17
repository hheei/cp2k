# `cp2k::pw::pack_3d_box_dp` and `cp2k::pw::unpack_3d_box_dp`

* **Subject**: [`cp2k::pw::pack_3d_box_dp`](../../../src/pw/pw_ops.cpp#L67-L102) and [`cp2k::pw::unpack_3d_box_dp`](../../../src/pw/pw_ops.cpp#L104-L138) called through [`src/pw/pw_c_api.cpp`](../../../src/pw/pw_c_api.cpp#L435-L446) from [`src/pw/realspace_grid_types.F`](../../../src/pw/realspace_grid_types.F).

**Keep the C++ kernels.** In [C2-64](README.md#capture-c2-64), these two
functions account for 30.03% of `__intel_avx_rep_memcpy` self cycles. Within
that pair, 89.48% comes from halo exchange and 10.52% from redistribution
between RS and PW ownership. Both move data between strided grid boxes and
contiguous MPI buffers. The same logical transfers existed in `67b5da8` and
`57da755`. The [extra Fortran staging](intel-avx-rep-memcpy.md) was separate:
`2294a2e` removed it without changing the C++ copies.

## Caller Partition in C2-64 (`fefa3a3`, LBR Attribution)

Every `__intel_avx_rep_memcpy` self sample in `pack_3d_box_dp` and `unpack_3d_box_dp` across ranks 0, 31, 32, and 63 resolves via `brstack` to explicit `std::memcpy` call sites ([`pw_ops.cpp`](../../../src/pw/pw_ops.cpp#L75-L135)) entering `__intel_avx_rep_memcpy@plt` (`0x62f9200` in `libcp2k.so.2026.2.1`) -> `__intel_avx_rep_memcpy` (`0x331ea0..0x333665` in `cp2k.psmp`).

| Kernel (`pw_ops.cpp`) | Fortran caller (links to fixed source) | Outer routine | Samples | Self cycles | Share of `memcpy` | Copy mechanism & MPI / grid consumer |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `pack_3d_box_dp` | [`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1224-L1230) | `transfer_pw2rs_distributed` | 1,924 | 6,117,073,478 | **9.28%** | Explicit C++ `std::memcpy` (`libiomp5` `for_iz_slices` clones `.extracted.17` 6.29%, `.extracted` 1.96%, base 1.03%) writing `rs%r` into Fortran stack `temp_dst`; Fortran copies `temp_dst -> send_buf_3d_*` (`halo_scratch`) before [`isend`](../../../src/pw/realspace_grid_types.F#L2322-L2328). |
| `pack_3d_box_dp` | [`halo_pack_3d`](../../../src/pw/realspace_grid_types.F#L1224-L1230) | `transfer_rs2pw_distributed` | 1,924 | 5,956,966,399 | **9.04%** | Same (`.extracted.17` 6.27%, `.extracted` 1.66%, base 1.10%) before [`isend`](../../../src/pw/realspace_grid_types.F#L1550-L1570). |
| `unpack_3d_box_dp` | [`halo_unpack_copy_3d`](../../../src/pw/realspace_grid_types.F#L1320-L1326) | `transfer_pw2rs_distributed` | 1,834 | 5,643,829,683 | **8.56%** | Explicit C++ `std::memcpy` (`.extracted.30` 6.03%, `.extracted` 1.61%, base 0.93%) reading Fortran stack `temp_src` into `rs%r` after `mp_waitany` ([`:2335-2340`](../../../src/pw/realspace_grid_types.F#L2335-L2340)). `transfer_rs2pw_distributed` uses `halo_unpack_add_3d` (`add_vec_dp`, `0` C++ `memcpy` samples). |
| `pack_3d_box_dp` | [`pack_3d_box`](../../../src/pw/realspace_grid_types.F#L1796-L1813) (inlined into `!$OMP PARALLEL DO`) | `transfer_rs2pw_distributed` ([`:1699`](../../../src/pw/realspace_grid_types.F#L1699)) | 223 | 719,999,607 | **1.09%** | Explicit C++ `std::memcpy` in base `pack_3d_box_dp` (no observed `.extracted` or wrapper copies) packing `rs%r` into `send_bufs(i)%array` (`rs2pw_buf_scratch`) before [`isend`](../../../src/pw/realspace_grid_types.F#L1711). |
| `pack_3d_box_dp` | [`pack_3d_box`](../../../src/pw/realspace_grid_types.F#L1796-L1813) (inlined into `!$OMP PARALLEL DO`) | `transfer_pw2rs_distributed` ([`:2085`](../../../src/pw/realspace_grid_types.F#L2085)) | 171 | 551,661,638 | **0.84%** | Explicit C++ `std::memcpy` in base `pack_3d_box_dp` (no observed `.extracted` or wrapper copies) packing `pw%array` into `send_bufs(i)%array` (`rs2pw_buf_scratch`) before [`isend`](../../../src/pw/realspace_grid_types.F#L2097). |
| `unpack_3d_box_dp` | [`unpack_3d_box`](../../../src/pw/realspace_grid_types.F#L1839-L1856) (inlined into caller) | `transfer_pw2rs_distributed` ([`:2115`](../../../src/pw/realspace_grid_types.F#L2115)) | 154 | 487,885,797 | **0.74%** | Explicit C++ `std::memcpy` in base `unpack_3d_box_dp` (no observed `.extracted` or wrapper copies) unpacking `recv_bufs(completed-1)%array` (from `irecv` + `mp_waitany`) into `rs%r`. |
| `unpack_3d_box_dp` | [`unpack_3d_box`](../../../src/pw/realspace_grid_types.F#L1839-L1856) (inlined into caller) | `transfer_rs2pw_distributed` ([`:1729`](../../../src/pw/realspace_grid_types.F#L1729)) | 101 | 322,539,796 | **0.49%** | Explicit C++ `std::memcpy` in base `unpack_3d_box_dp` (no observed `.extracted` or wrapper copies) unpacking `recv_bufs(completed-1)%array` into `pw%array`. |
| **Total pair** | | | **6,331** | **19,799,956,398** | **30.03%** | `pack_3d_box_dp` **20.24%** + `unpack_3d_box_dp` **9.79%**. |

Three distinct mechanisms sit outside these two C++ functions and must not be conflated with them:
1. **Fortran ABI slice temporaries** (`54.37%` total): `halo_pack_3d` (`37.00%`), `halo_unpack_copy_3d` (`8.77%`), and `halo_unpack_add_3d` (`8.61%`) compiler-lowered copy-in/copy-out around Z-slice `DIMENSION(*)` arguments ([`intel-avx-rep-memcpy.md`](intel-avx-rep-memcpy.md)).
2. **`z_direct`**: When a Z slab covers the full local X-Y plane, [RS→PW](../../../src/pw/realspace_grid_types.F#L1541-L1544) can send it directly (received terms still require addition). [PW→RS](../../../src/pw/realspace_grid_types.F#L2155-L2157) can both send and receive in place. The `8 × 8 × 1` C2 layout has no Z neighbor exchange.
3. **`self_direct`**: skips `pack_3d_box` / `unpack_3d_box` (`CYCLE` at [`:1698`](../../../src/pw/realspace_grid_types.F#L1698)) and calls [`copy_3d_box`](../../../src/pw/realspace_grid_types.F#L1885-L1939) -> `copy_3d_box_dp` (`0.55%` of `memcpy` self).

---

## Proof of Explicit `std::memcpy` vs. OpenMP Outlining and Compiler Temps

* **C++ source (`pw_ops.cpp`)**: Both [`pack_3d_box_dp`](../../../src/pw/pw_ops.cpp#L67-L102) and [`unpack_3d_box_dp`](../../../src/pw/pw_ops.cpp#L104-L138) contain only 3 explicit `std::memcpy` paths each: contiguous whole-box (`bx == nx && by == ny`), plane-wise (`bx == nx`), and row-wise (`for (iy) std::memcpy(..., bx * 8)`). Neither allocates C++ buffers nor uses implicit `std::copy` loops.
* **Why `halo_*_3d` hits `.extracted` / `libiomp5` while `pack_3d_box` / `unpack_3d_box` stay in base**:
  * [`for_iz_slices`](../../../src/pw/pw_ops.cpp#L57-L65) checks `if (!in_omp_parallel() && box_pts >= 65536 && bz >= 4)` where `in_omp_parallel()` is `omp_in_parallel() != 0` ([`:24-30`](../../../src/pw/pw_ops.cpp#L24-L30)).
  * Under C2-64 (`OMP_NUM_THREADS=1`), OpenMP `!$OMP PARALLEL` in `halo_*_3d` is an inactive (1-thread) team, so `omp_in_parallel()` returns `0`. Because C2 Grid-1 halo boxes have `box_pts >= 65536` (`bz = 360 >= 4`), `for_iz_slices` invokes `cp2k::hpc::parallel_range` ([`cp2k_hpc_runtime.hpp:109-128`](../../../src/common/cp2k_hpc_runtime.hpp#L109-L128)), entering `libiomp5.so` and ICX's outlined lambda clones (`.extracted` `1` `std::memcpy` call site at `+0xfc`; `.extracted.17` / `.extracted.30` `4` unrolled `std::memcpy` call sites).
  * By contrast, C2 RS<->PW MPI task boxes intersect `8x8x1` RS tiles with `64x1` PW slabs (`box_pts < 65536`, see derivation below), so `for_iz_slices` executes `fn(0, bz)` in the base function directly.

---

## Representative Concrete Address and Size Derivations (Rank 0, C2-64)

Sizes below follow from representative grid bounds; branch samples do not encode the actual box dimensions. Rank 0 `PERF_RECORD_MMAP2` maps `libcp2k.so.2026.2.1` at `lib_base = 0x14be8dc98000` (`r-xp` `p_vaddr = 0x225c360`, load bias `0x14be8dc98000 - 0x225c000 = 0x14be8ba3c000`); `cp2k.psmp` is mapped at fixed VAs.

1. **Halo pack sample (`ts=16939892.991722`, `period=1,484,366`, self IP `0x331f63` = `__intel_avx_rep_memcpy+0xc3`)**:
   * `br[5]`: `0x14be90ffac3c` -> ELF `0x55bec3c` (`halo_pack_3d_.DIR.OMP.PARALLEL.2+0x3ec`, [`realspace_grid_types.F:1224`](../../../src/pw/realspace_grid_types.F#L1224-L1230)) -> `0x5cea190` (`cp2k_hpc_pack_3d_box_dp`, passing stack temp `temp_dst`).
   * `br[4]`: `0x14be9172071a` -> ELF `0x5ce471a` (`pack_3d_box_dp+0x19a`) -> `0x62fd2c0` (`__kmpc_fork_call@plt`) -> `libiomp5.so` (`br[1..3]`).
   * `br[0]`: `0x14be917230f1` -> ELF `0x5ce70f1` (`pack_3d_box_dp.extracted.17+0x221`) -> `0x62f9200` (`__intel_avx_rep_memcpy@plt`).
   * **C2 Grid-1 (`216 x 216 x 360`, `8x8x1`, `border=29`, local `rs%r = 85 x 85 x 360`) halo size**: For `rs2pw` `idir=1, n_shifts=1` after the Y exchange, `bx = 216/8 = 27` (`216 B`/row), `by = 27`, `bz = 360` → `262,440` doubles (`2.002 MiB`), triggering `box_pts >= 65536` (`for_iz_slices`) and `2.002 MiB` stack `temp_dst`.
2. **RS<->PW MPI pack sample (`ts=16939893.575443`, `period=3,165,129`, self IP `0x3322c8` = `__intel_avx_rep_memcpy+0x428`)**:
   * `br[5]`: `0x14be90fec735` -> ELF `0x55b0735` (`transfer_rs2pw_distributed_+0x6605`) -> `0x62fd2c0` (`__kmpc_fork_call@plt`).
   * `br[1]`: `0x14be90ffbfb8` -> ELF `0x55bffb8` (`transfer_rs2pw_distributed_.DIR.OMP.PARALLEL.LOOP.2.split14503+0xb68`, [`realspace_grid_types.F:1699`](../../../src/pw/realspace_grid_types.F#L1699)) -> `0x5cea190` (`cp2k_hpc_pack_3d_box_dp`).
   * `br[0]`: `0x14be91720a23` -> ELF `0x5ce4a23` (`pack_3d_box_dp+0x4a3`) -> `0x62f9200` (`__intel_avx_rep_memcpy@plt`).
   * **C2 Grid-1 RS↔PW box size**: PW `64 x 1` splits one `216`-point axis into `3..4` planes per rank (`PW_GRID| Real Space Points Min/Max = 233280 / 311040 = 216 * {3,4} * 360`). Intersecting with an `8 x 8 x 1` RS tile (`27 x 27 x 360`) gives at most `27 × (3..4) × 360` points for a complete slab intersection, or `29,160..38,880` doubles (`227.8..303.75 KiB`, `< 65536`), executing in base `pack_3d_box_dp` directly into `send_bufs(i)%array`.
3. **RS<->PW MPI unpack sample (`ts=16939894.563444`, `period=3,207,930`, self IP `0x332548` = `__intel_avx_rep_memcpy+0x6a8`)**:
   * `br[2]`: `0x14be90fe0c33` -> ELF `0x55a4c33` (`transfer_pw2rs_+0x173`) -> `br[1]`: `0x14be90ff2f84` -> ELF `0x55b6f84` (`transfer_pw2rs_distributed_+0x3964`, inlined `unpack_3d_box`, [`realspace_grid_types.F:2115`](../../../src/pw/realspace_grid_types.F#L2115)) -> `0x5cea198` (`cp2k_hpc_unpack_3d_box_dp`) -> `br[0]`: `0x14be91720f43` -> ELF `0x5ce4f43` (`unpack_3d_box_dp+0x473`) -> `0x62f9200` (`__intel_avx_rep_memcpy@plt`).

---

## Comparison vs. `67b5da8` / `57da755`: Necessary vs. Redundant Copies

| Path | Upstream `67b5da8` | `57da755` | `fefa3a3` status: necessary vs. redundant |
| --- | --- | --- | --- |
| Halo pack (`idir=1,2`) & unpack-copy | Inline 3D section `=` (`:1063`, `:1849`) | Fortran row loops in `halo_pack_3d` / `halo_unpack_copy_3d` (`:1181`, `:1267`) | **1 C++ copy each (`18.31%` + `8.56%`) is necessary** to pack/unpack non-contiguous X-Y halos into/from MPI buffers (`z_direct` already skips `idir=3`). The original Fortran slice copies were redundant. Re-entering the OpenMP runtime with a one-thread team provides no parallelism; this is not a second data copy. |
| RS<->PW MPI `pack_3d_box` / `unpack_3d_box` | Inline triple `DO` (`:1342`, `:1369`, `:1583`, `:1610`) | Fortran triple `DO` helpers (`:1696`, `:1732`) | **Necessary (`1.93%` + `1.23%`, no Fortran temps)** to marshal 3D sub-blocks between `8x8x1` RS tiles and `64x1` PW slabs for MPI `isend`/`irecv` (`self_direct` already bypasses via `copy_3d_box`). |

## Limits

* C++ clone split (`.extracted` vs `.extracted.17` / `.extracted.30`) is assigned from `brstack` call-site counts and `pw_ops.cpp` structure; `libcp2k.so.2026.2.1` ELF disassembly of `0x5ce4580..0x5ce7700` was not re-extracted in this local-only check.
* Percentages reflect pooled `cycles:u` self samples inside `__intel_avx_rep_memcpy` (`11.69%` of sampled user cycles across 4 ranks), not full-application wall time.

---

## Post-`2294a2e` C2 (`8×8×1`) Halo Volume, Corner Relay, and Necessary vs. Redundant Movement

After `2294a2e` removed the Fortran wrapper temporaries ([`memcpy-after-halo.md`](memcpy-after-halo.md)), PW halo `pack_3d_box_dp` (`4,157` hits) + `unpack_3d_box_dp` (`1,928` hits) remains at `6,085` hits (`18,321,563,774` cycles = **3.49%** of pooled `cycles:u`). Reconstructing all 5 C2 multigrid levels on `64` ranks (`8×8×1`) from [`rs_grid_create_descriptor`](../../../src/pw/realspace_grid_types.F#L250-L520), [`transfer_rs2pw_distributed`](../../../src/pw/realspace_grid_types.F#L1401-L1595), [`transfer_pw2rs_distributed`](../../../src/pw/realspace_grid_types.F#L2161-L2359), and C2 `TIMING` call counts (`65` L1, `62` L2, `62` L3, `124` L4+L5; model `mp_waitany` range `[3,810, 4,064]` vs observed `3,934`) gives exact deterministic box counts across all `64` ranks:

* **Levels 3–5 (`72×72×120`, `40×40×72`, `24×24×40`)**: `group_size = 1` (`RS_GRID| Real space fully replicated`) -> **0** distributed halo calls or boxes.
* **Levels 1–2 (`8×8×1`, `perd = [0, 0, 1]`, `neighbours = [2, 2, 0]`)**: `idir = 3` (`z_direct`) is skipped (`perd(3) = 1`); **all `64` ranks have identical per-rank box shapes and 0 empty boxes** across `idir = 1, 2` and `n_shifts = 1, 2`:

| Grid level (calls) | Dir (`axis order`) | `idir`, `n_shifts` | Box `(bx, by, bz)` | `pw_ops.cpp` mode (bytes/call) | Ops (`valid`/`empty`) | Points / call / rank | Corner-relay points (`%`) | `std::memcpy` calls / call / rank |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| L1 `216×216×360` (`b=29`, `65`) | `rs2pw` (`2→1`) | `idir=2`, `ns=1` | `(85, 27, 360)` | `plane` (`18,360` B) | `pack` (2/0), `unpack_add` (2/0) | `1,652,400` | `1,127,520` (`68.24%`) | `720` (`pack`), `0` (`add`) |
| L1 `216×216×360` (`b=29`, `65`) | `rs2pw` (`2→1`) | `idir=2`, `ns=2` | `(85, 2, 360)` | `plane` (`1,360` B) | `pack` (2/0), `unpack_add` (2/0) | `122,400` | `83,520` (`68.24%`) | `720` (`pack`), `0` (`add`) |
| L1 `216×216×360` (`b=29`, `65`) | `rs2pw` (`2→1`) | `idir=1`, `ns=1` | `(27, 27, 360)` | `row` (`216` B) | `pack` (2/0), `unpack_add` (2/0) | `524,880` | `0` (`0.00%`) | `19,440` (`pack`), `0` (`add`) |
| L1 `216×216×360` (`b=29`, `65`) | `rs2pw` (`2→1`) | `idir=1`, `ns=2` | `(2, 27, 360)` | `row` (`16` B) | `pack` (2/0), `unpack_add` (2/0) | `38,880` | `0` (`0.00%`) | `19,440` (`pack`), `0` (`add`) |
| L1 `216×216×360` (`b=29`, `65`) | `pw2rs` (`1→2`) | `idir=1`, `ns=1` | `(27, 27, 360)` | `row` (`216` B) | `pack` (2/0), `unpack_copy` (2/0) | `524,880` | `0` (`0.00%`) | `19,440` + `19,440` |
| L1 `216×216×360` (`b=29`, `65`) | `pw2rs` (`1→2`) | `idir=1`, `ns=2` | `(2, 27, 360)` | `row` (`16` B) | `pack` (2/0), `unpack_copy` (2/0) | `38,880` | `0` (`0.00%`) | `19,440` + `19,440` |
| L1 `216×216×360` (`b=29`, `65`) | `pw2rs` (`1→2`) | `idir=2`, `ns=1` | `(85, 27, 360)` | `plane` (`18,360` B) | `pack` (2/0), `unpack_copy` (2/0) | `1,652,400` | `1,127,520` (`68.24%`) | `720` + `720` |
| L1 `216×216×360` (`b=29`, `65`) | `pw2rs` (`1→2`) | `idir=2`, `ns=2` | `(85, 2, 360)` | `plane` (`1,360` B) | `pack` (2/0), `unpack_copy` (2/0) | `122,400` | `83,520` (`68.24%`) | `720` + `720` |
| L2 `120×120×200` (`b=30`, `62`) | `rs2pw` (`2→1`) | `idir=2`, `ns=1,2` | `(75, 15, 200)` | `plane` (`9,000` B) | `pack` (4/0), `unpack_add` (4/0) | `900,000` | `720,000` (`80.00%`) | `800` (`pack`), `0` (`add`) |
| L2 `120×120×200` (`b=30`, `62`) | `rs2pw` (`2→1`) | `idir=1`, `ns=1,2` | `(15, 15, 200)` | `row` (`120` B) | `pack` (4/0), `unpack_add` (4/0) | `180,000` | `0` (`0.00%`) | `12,000` (`pack`), `0` (`add`) |
| L2 `120×120×200` (`b=30`, `62`) | `pw2rs` (`1→2`) | `idir=1`, `ns=1,2` | `(15, 15, 200)` | `row` (`120` B) | `pack` (4/0), `unpack_copy` (4/0) | `180,000` | `0` (`0.00%`) | `12,000` + `12,000` |
| L2 `120×120×200` (`b=30`, `62`) | `pw2rs` (`1→2`) | `idir=2`, `ns=1,2` | `(75, 15, 200)` | `plane` (`9,000` B) | `pack` (4/0), `unpack_copy` (4/0) | `900,000` | `720,000` (`80.00%`) | `800` + `800` |

### Run Totals and Hop / Axis Breakdown (`64` ranks, `65` L1 + `62` L2 calls)

For a square interior of width `w`, border `b` and `z` planes, the Y exchange
covers the full X extent, including both X halos, while the X exchange
covers only the interior Y extent. Each direction (RS→PW or PW→RS) packs

```text
Y faces + X faces = [2b(w + 2b) + 2bw] z = [(w + 2b)² − w²] z
corner subset     = 4b² z
```

Substituting `(w,b,z) = (27,29,360)` and `(15,30,200)` with multiplicities
65 and 62 gives 218,966,400 packed doubles, of which 123,357,600 are corners.
The counts describe the MPI payload including on-node neighbors, not network
traffic. A corner contribution can travel through two ranks without requiring
another packed cell: the second exchange carries a combined value.

* **Total halo volume per rank (×64 across job)**:
  * **`pack` (`rs2pw` + `pw2rs`)**: `2,032` boxes, `437,932,800` doubles (`3.503 GB`/rank, `224.222 GB` total), `6,828,800` `std::memcpy` calls/rank.
  * **`unpack_copy` (`pw2rs` only)**: `1,016` boxes, `218,966,400` doubles (`1.752 GB`/rank, `112.111 GB` total), `3,414,400` `std::memcpy` calls/rank.
  * **`unpack_add` (`rs2pw` only)**: `1,016` boxes, `218,966,400` doubles (`1.752 GB`/rank, `112.111 GB` total), `0` `std::memcpy` calls (uses `add_vec_dp` loops).
* **Multi-hop / corner relay vs. 1-hop cardinal**:
  * **Diagonal corner entries (`2-hop` across `idir = 1 ↔ 2`)**: **`56.34%`** of halo cells/bytes (`246,715,200` doubles/rank in `pack`, `123,357,600` in `unpack_copy`, `123,357,600` in `unpack_add`).
  * **Cardinal axis entries (`1-hop` `±1, ±2` along one axis)**: **`43.66%`** (`191,217,600` doubles/rank in `pack`, `95,608,800` in `unpack_copy`, `95,608,800` in `unpack_add`).
  * Note `n_shifts = 2` sends directly to rank `±2` via `cart_shift(rs, idir, ±2)` (not relayed via `±1`), accounting for `20.08%` of halo doubles (`87.93M` pack) but `50.00%` of `std::memcpy` calls (`3.41M` pack).
* **Logical cells, bytes, and calls vs. sampled `3.49%` cycles**:
  * `pack : unpack_copy` is `2 : 1` in boxes (`2,032 : 1,016`), doubles (`437.9M : 219.0M`), and `std::memcpy` calls (`6.83M : 3.41M`), matching the `RES_NEW` sample ratio `4,157 : 1,928 = 2.16 : 1` (`42.05% : 18.70%` of `memcpy` cycles).
  * By axis, `idir = 2` moves **`78.17%`** of packed doubles (`342.3M`) with **`4.19%`** of source-level `std::memcpy` calls (`286,400`, `1,360–18,360 B`/call), whereas `idir = 1` moves **`21.83%`** of packed doubles (`95.6M`) with **`95.81%`** of those calls (`6,542,400`, `16–216 B`/call). Only boxes with `box_pts >= 65536` (`L1 idir=1,2 ns=1` and `L2 idir=2`) trigger `for_iz_slices` OpenMP outlining under `OMP=1`; smaller boxes (`L1 idir=1,2 ns=2` and `L2 idir=1`) stay in base `pack/unpack_3d_box_dp`. Neither call counts nor bytes alone determine elapsed time.

### Judgement on Eliminating Duplicate Data Movement

1. **Direct 24-neighbor 2D diagonal exchange**: **Reject (`0%` cell/byte reduction; breaks `rs2pw` FP sum order).**
   * On an `8 × 8` torus, both 2-stage 1D (`4,930 + 1,566 = 6,496 = 85² - 27²` XY columns on L1; `4,500 + 900 = 5,400 = 75² - 15²` on L2) and 24-neighbor direct 2D move **1× the rank's halo volume** per direction (`218,966,400` doubles/rank packed and unpacked in each direction).
   * In **`rs2pw`**, `halo_unpack_add_3d` folds incoming `idir = 2` corners into each neighbor's existing X-halo **before** `idir = 1` packs `bx × 27 × 360`, piggybacking forwarded corners without extra packed cells; direct 24-way summation changes the FP accumulation order (`max_rel_diff = 1.251e-12` on a 64-rank L1 Z-plane verification).
   * In **`pw2rs`**, direct 2D preserves bitwise overwrite equality (`max_abs_diff = 0.000e+00`) and avoids passing `123.36M` corner doubles through intermediate X-halos, **but** moves the exact same `123.36M` pack work onto source ranks' interiors while tripling box/MPI message counts (`8 -> 24` boxes/call) and splitting `85`-wide rows down to `27` and `2` (`16 B`).
2. **Avoiding `halo_scratch` staging**: **Unproven; only `idir = 2` send / `pw2rs` recv is single-stride.**
   * `rs2pw` receives (`unpack_add`) must accumulate into `rs%r`, and `idir = 1` (`bx < nx_local`) is doubly strided across `y` and `z`. Only `idir = 2` (`bx == nx_local`, `78.17%` of halo bytes) has contiguous `(x, y)` planes (`stride = nx_local * ny_local * 8` B across `z`). Offloading `idir = 2` sends (and `pw2rs` recvs) to `MPI_Type_vector` would replace explicit `pack_3d_box_dp`/`unpack_3d_box_dp` calls with MPI-internal strided gather/scatter and cannot be assumed faster without a controlled A/B test.
   * Separately, `for_iz_slices` OpenMP re-entry at `OMP_NUM_THREADS=1` (`omp_in_parallel() == 0`) accounts for `libiomp5` `.extracted*` dispatch on `box_pts >= 65536` boxes, which adds threading overhead rather than extra copied bytes.

```sh
# Deterministic 5-level C2 halo volume, memcpy call count, and 64-rank FP sum-order verification
python3 tmp/phase2c/affinity/halo-quant/quantify_c2_halo.py
```
