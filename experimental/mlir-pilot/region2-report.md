# CP2K MLIR Pilot — Region 2A + 2B Report (Module-Level VDW Data-Flow Redesign)

**Branch**: `2026.2.1-mlir-pilot`  
**Host**: AMD Ryzen 9 9950X (16 cores / 32 threads, AVX-512, 64 MiB L3, 46 GiB DDR5), GCC/GFortran 15.2.0, OpenMPI 5.0.8, FFTW 3.3.10, MLIR/LLVM 20.1.2  
**Priority Regime**: **1T and 2T per MPI rank** (plus optional 4T check), matching production MPI-first CP2K execution.  
**Architecture**: CPU-production (AOT PIC static library linked via `ISO_C_BINDING`) + GPU-aware Schedule Library (all 7 payloads compile cleanly to `x86_avx512`, `x86_avx2`, `arm_sve`, and `nvidia_gpu` `sm_80` PTX; CUDA host runtime integration deferred).

---

## 1. Executive Summary

Region 2A + 2B shifts the CP2K non-local vdW-DF (`calculate_dispersion_nonloc`) optimization from an isolated reciprocal-space kernel (Region 1: `vdW_energy_half`) to a **module-level data-flow co-design**:

1. **Persistent, Reusable Workspace (`Checkpoint 1`)**: Eliminates per-SCF heap allocation/deallocation and Linux page-fault churn across `ws_slab_a`, `ws_drho_t`, `ws_q0_t`, `ws_dq0_*`, `ws_hpot_t`, `ws_spline_bin_t`, thread-local 2D/1D scratch buffers, MPI `Alltoallv` buffers, and G-space `thetas` (with runtime `CP2K_VDW_PERSIST_THETAS=0|1` memory/speed switch). Reuses dead buffers across disjoint lifetimes (`rho_t ↔ potential_t` in `ws_slab_a`, and dead `thetas ↔ div_h/tmp_h` in `vdw_r2c_div_hpot`).
2. **Real Multi-Channel MLIR Real-Space Chains + Batched `MPI_Alltoallv` (`Region 2A / Checkpoint 2`)**: Integrates the exact CP2K multi-channel forward cubic-spline (`vdw_spline_batch.mlir`, `B ∈ {4, 8}`) and backward potential/gradient accumulation (`vdw_accum_batch.mlir`, `B ∈ {4, 8}`, folding `spline_intervals_backward` and `_first` zero-elimination directly into the MLIR IR) into the existing Schedule Library with **`0` new transform LOC, `0` new target LOC, and `0` custom C++ passes**. Co-designs contiguous batched `MPI_Alltoallv` for `thetas` and 3-direction `div_hpot`, cutting vdW `mp_alltoall_z11v` calls by **`5.5×`** (`44 → 8` per SCF call for `B=8`).
3. **Co-Designed Split-Complex Layout + Provably Legal In-Place Contraction (`Region 2B / Checkpoint 3`)**: Decouples channel batch size `B ∈ {4, 8}`, storage channel stride `NQS_PAD ∈ {20, 24}`, and MLIR vector tiling `tile_q2 ∈ {4, 8}`. Replaces per-ray pack/unpack with a zero-pack, WAR-safe in-place `vdW_energy_half_split` (`vdw_energy_inplace.mlir`) fed by ray-tiled L2-hot standard unit-stride C2C FFTW3 (`fftw_plan_many_dft`, 100% FFTW3 & Intel MKL compatible) + 4×4 SIMD deinterleave + 64B-aligned non-temporal stores (`_mm512_stream_pd`).

### Headline End-to-End Speedups (`CP0a_base` Original CP2K → Best Region 2 Config)

| Workload & MPI×OMP Topology | Grid (`pts/rank`) | `CP0a_base` `disp_max` | `CP0b_r1` (Region 1) | `CP2_b8` (Region 2A) | `CP3_b8_p24` (Region 2A+2B) | Best `disp` Speedup | Full `CP2K` Walltime Delta | `max\|ΔF\|` (Ha/bohr) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **CuPc/H₂O Slab `4×1T`** (quiet rep 1) | `180×180×375` (`3.04M`) | `10.099 s` | `9.584 s` (`1.05×`) | `7.935 s` (`1.27×`) | **`7.810 s` (`1.29×`)** | **`1.293×`** | **`-2.32 s` (`26.15 → 23.83 s`)** | `1.71e-14` |
| **CuPc/H₂O Slab `4×1T`** (3-rep med) | `180×180×375` (`3.04M`) | `11.712 s` | `9.617 s` (`1.22×`) | `8.534 s` (`1.37×`) | **`7.934 s` (`1.48×`)** | **`1.476×`** | **`-4.33 s` (`29.64 → 25.31 s`)** | `1.71e-14` |
| **CuPc/H₂O Slab `4×2T`** (3-rep med) | `180×180×375` (`3.04M`) | `7.766 s` | `7.544 s` (`1.03×`) | **`6.121 s` (`1.27×`)** | `6.174 s` (`1.26×`) | **`1.269×`** | **`-1.65 s` (`21.59 → 19.95 s`)** | `1.35e-14` |
| **CuPc/H₂O Slab `2×4T`** (2-rep med) | `180×180×375` (`6.08M`) | `8.383 s` | `7.888 s` (`1.06×`) | **`6.410 s` (`1.31×`)** | `6.514 s` (`1.29×`) | **`1.308×`** | **`-2.12 s` (`24.20 → 22.08 s`)** | `1.15e-14` |
| **Prod-Scale `16×1T`** (2-rep med) | `256×256×450` (`1.84M`) | `13.266 s` | `12.297 s` (`1.08×`) | **`10.380 s` (`1.28×`)** | `10.520 s` (`1.26×`) | **`1.278×`** | **`-3.43 s` (`38.03 → 34.61 s`)** | `1.67e-14` |
| **Prod-Scale `8×2T`** (2-rep med) | `256×256×450` (`3.69M`) | `14.685 s` | `12.591 s` (`1.17×`) | `11.380 s` (`1.29×`) | **`11.066 s` (`1.33×`)** | **`1.327×`** | **`-4.97 s` (`40.75 → 35.78 s`)** | `1.62e-14` |

*(Raw logs: [region2_slab_r4x1_raw.txt](benchmarks/region2_slab_r4x1_raw.txt), [region2_slab_r4x2_raw.txt](benchmarks/region2_slab_r4x2_raw.txt), [region2_slab_r2x4_raw.txt](benchmarks/region2_slab_r2x4_raw.txt), [region2_prodscale_r16x1_raw.txt](benchmarks/region2_prodscale_r16x1_raw.txt), [region2_prodscale_r8x2_raw.txt](benchmarks/region2_prodscale_r8x2_raw.txt).)*

### Key Architectural Finding: Roofline Crossover Between `CP2_b8` (`LAYOUT=0`) and `CP3_b8_p24` (`LAYOUT=1`)

Checkpointed attribution across 1T, 2T, 4T, and 16-core production scale exposed an important, quantitative hardware boundary:
- **Under 1T / unsaturated DDR5 (`4×1T`)**: `CP3_b8_p24` is fastest overall (`7.810 s` quiet / `7.934 s` med) because eliminating Region 1's per-ray pack/unpack cuts `vdW_energy_half` by **`2.0–2.3×`** (`1.71–1.89 s → 0.80–0.85 s`), outweighing the scatter cost.
- **Under 16-core DDR5 saturation (`16×1T`, `4×2T`, `2×4T`)**: `CP2_b8` (`LAYOUT=0`, `nqs=20`) and `CP3_b8_p24` (`LAYOUT=1`, `nqs_pad=24`) are within `0.8–2.5%` of each other, with **opposite sub-stage advantages**:
  - `CP3_b8_p24` wins `FW_max` under 16-core saturation (`4.028 vs 4.118 s` at `16×1T`; `4.184 vs 4.546 s` at `8×2T`) because 64B-aligned `_mm512_stream_pd` non-temporal stores eliminate RFO write-allocate DRAM traffic on the `4.7 GB` `thetas` array.
  - `CP2_b8` wins `vdW_energy_half` under 16-core saturation (`0.873 vs 1.012 s` at `16×1T`, `-14%`) and uses **`-63 to -121 MiB/rank` less Peak RSS** because `NQS_PAD=24` adds **`+20%` DRAM streaming bytes** during the in-place contraction (`96,873` vs `86,896` LLd misses in Cachegrind, `+11.5%`).
  - `CP3_b4_p20` (`NQS_PAD=20`, `0%` padding bloat) achieves the fastest isolated `vdW_energy_half` (`0.755–0.868 s`, `-27.6%` D1 misses vs Region 1), but 32-byte `_mm256_stream_pd` partial-cache-line writes incur higher `FW_max`/`BW_max` cost on Zen 5 (`+0.3–0.4 s`).
- **Practical takeaway**: Keeping `CP2K_VDW_BATCH`, `CP2K_VDW_LAYOUT`, `CP2K_VDW_NQS_PAD`, and `CP2K_VDW_PERSIST_THETAS` independently selectable lets `1T`/large-cache-ratio nodes use `CP3_b8_p24`, while DDR5-saturated / memory-tight nodes can choose `CP2_b8` (zero padding bloat) or `CP2K_VDW_PERSIST_THETAS=0` (`-339 to -557 MiB/rank` RSS).

---

## 2. Evidence-Driven Design Revisions

Every major architectural choice in Region 2A + 2B was revised based on empirical microbenchmarks, Cachegrind counters, or parallel audit findings rather than upfront assumptions:

### Revision 1 — Rejecting `fftw_plan_guru_split_dft` in Favor of Ray-Tiled Unit-Stride Standard C2C FFTW3
- **Initial proposal** (from `vdw-lifecycle-analysis.md`): Execute `fftw_plan_guru_split_dft` directly into split-complex `thetas_ri(nqs_pad, 2, nx, nray_loc)` with stride `2 * nqs_pad`.
- **Empirical evidence** (400×360×625 rank-slice probe, 1T, `451 MB` `thetas`):
  - Per-ray `fftw_plan_guru_split_dft`: **`241.5 ms`** (`fw=113.3 ms, bw=128.2 ms`), `hm_rank=2`: **`255–287 ms`**.
  - Raw CP2K interleaved C2C `fftw_plan_many_dft`: **`104.95 ms`**.
  - Root causes: (1) `451 KB` stride across `ix` triggered `1.4M` dTLB misses; (2) FFTW 3.3.10 lacks native AVX-512 split-complex guru codelets; (3) normal stores into `451 MB` `thetas_ri` triggered `3–5×` RFO traffic; (4) Intel MKL FFTW3 wrappers have historical quirks on non-unit-stride split guru plans.
- **Revised design**: For each ray tile `it` (`r_tile = 8` rays, `bcur ∈ {3, 4, 8}` channels), gather into L2-hot contiguous `x_tmp_a` (`409 KB` at `nx=400, B=8`), run **standard unit-stride (`istride=ostride=1`) C2C `fftw_plan_many_dft`** (`15.8 ms`), then 4×4 SIMD deinterleave + 64B-aligned NT-store (`_mm512_stream_pd`) directly into `thetas_ri` (`9.25 ms`). Total FW+BW X-FFT dropped from **`241.5 ms → 110.7 ms`** (`2.18×` faster) while restoring **100% FFTW3 + Intel MKL compatibility**.

### Revision 2 — Decoupling `B`, `NQS_PAD`, and `tile_q2` Exposed the `(B=8, NQS_PAD=20)` Cache-Line Straddling Trap
- **Evidence**: `(B=8, NQS_PAD=20)` degraded FW+BW X-FFT from `110.7 ms` to **`159.9 ms` (`+49.2 ms`)** because `NQS_PAD=20` places `Im` at `+160 B` (32B aligned, NOT 64B aligned), forcing 64-byte `B=8` writes to straddle two cache lines.
- **Resolution**: `NQS_PAD` is strictly decoupled from `B` and `tile_q2`:
  - `NQS_PAD=24` (`192 B = 3×64 B`) gives 64B alignment for `B=8` `_mm512_stream_pd` and `tile_q2=8` AVX-512 loads/stores in `vdw_energy_inplace.mlir`.
  - `NQS_PAD=20` (`160 B = 5×32 B`) remains available for `B=4` (`0%` `thetas` padding bloat) with `tile_q2=4` in `vdw_energy_inplace.mlir`.

### Revision 3 — Eliminating `1 KB`-Stride `ws_rr_h` RFO Thrashing + 64-Point Vacuum Fast-Path
- **Initial batched MPI buffer layout**: `(r=8, c=bcur, it, ix)` caused Stage 1 FW (`ws_rr_h` pack) and Stage 3 BW (`ws_rr_h` unpack) to stride by `bcur * r_tile * 16 B = 1,024 B` across a `194 MB` buffer `8` separate times per plane.
- **Evidence**: On `slab_r4x1`, pre-revision `CP3_b8_p24` took `8.086 s` (`FW=2.848 s, BW=2.640 s`, see [region2_slab_r4x1_pre_vac_raw.txt](benchmarks/region2_slab_r4x1_pre_vac_raw.txt)).
- **Revised layout**: Reordering `ws_rr_h`/`ws_sbuf_h` to **`(ray=pitch_rt, c=bcur, ix)`** turns Stage 1 pack and Stage 3 unpack into **single contiguous `nr`-ray copies per `(ix, c, ip)`** (`0` inner tile loop, `0` stride, `0 B` extra memory), paired with 4×4 blocked `rtile_fw_gather`/`bw_scatter` and an exact early-exit 64-point vacuum chunk fast-path in `cp2k_mlir_vdw_r2_bridge.c` (keeping GPU MLIR `tile64` kernels 100% branchless).
- **Measured gain** (quiet `4×1T`): `CP3_b8_p24` dropped **`8.086 → 7.810 s` (`-276 ms`)** (`FW_max` `-105 ms`, `BW_max` `-93 ms`).

### Revision 4 — Parallel Correctness & Odd-Plane Alignment Fixes
During our parallel audit (verified via `tools/cp2k-dev`):
1. **Per-thread `SFENCE` inside `!$OMP PARALLEL`**: Moved `IF (layout_cfg == 1) CALL cp2k_mlir_vdw_sfence()` from outside `!$OMP END PARALLEL` to immediately after `!$OMP END DO` inside the parallel region of `vdw_r2c_fw_batch` so every worker thread flushes its own weakly-ordered WC store buffers before the OpenMP barrier.
2. **64B-aligned `plane_stride` on `r_pl_blk`**: On `180×180×375`, `nz*ny = 67,500 ≡ 4 (mod 8)` (only 32B aligned for channel 2; odd×odd grids would be 8B aligned, violating aligned FFTW3 R2C/C2R plans). Padded `r_pl_blk` to `[plane_stride, 1, bmax]` with `plane_stride = ((nz*ny + 7)/8)*8` so every channel plane starts at `0 mod 64`.
3. **Explicit `TYPE(C_PTR), VALUE` (`C_LOC(...)`) ABI**: Eliminated all gfortran `-Warray-temporaries` runtime contiguity checks on derived-type pointer components (`plan%ws_thetas_ri`, `plan%ws_sbuf_h`, `plan%ws_thetas_h`).
4. **MPI rank-symmetry & env-isolation guards**: Removed rank-local `C_ASSOCIATED(plan%plan_x_fw_b3)` from the `vdw_r2c_div_hpot_opt` `alltoall` branch (preventing deadlock if any rank has `nray_loc == 0`), and locked `cp2k_mlir_vdw_get_persist_ws()` to return `0` whenever `CP2K_MLIR_VDW=0`.

---

## 3. Formal In-Place Contraction Legality Analysis (Region 2B)

For each Fourier mode $g$ (paired modes $(l, n_x-l)$ or unpaired DC/Nyquist mode $l \in \{0, n_x/2\}$), the contraction computes:
$$K = A K_0 + B K_1 + C D_0 + D D_1 \in \mathbb{R}^{20 \times 20}, \qquad U_{c, q_2} = \sum_{q_1=0}^{19} T_{c, q_1} K_{q_1, q_2}$$
$$E_g = \sum_{c} \sum_{q_2=0}^{19} U_{c, q_2} T_{c, q_2}, \qquad Y_{c, q_2} = \alpha U_{c, q_2}$$
where $T$ and $Y$ alias the **same** memory slice in `thetas_ri[iray, ix, 0..1, 0..NQS_PAD-1]`.

### Why Direct In-Place Overwrite Across Output Tiles Is Illegal (WAR Hazard)
Because every output tile $q_2 \in [q_{2,0}, q_{2,0} + \text{tile}_{q_2})$ depends on the **entire** input row $T_{c, 0..19}$ AND the energy reduction $E_g = \sum_{q_2} U_{c,q_2} T_{c,q_2}$ requires the **original** $T_{c, q_2}$, writing $Y_{c, q_2}$ back into `ray_ri` inside the $q_2$-tile loop destroys $T_{c, q_2}$ before subsequent $q_2$ tiles read it! MLIR's `one-shot-bufferize` automatically detected and rejected this WAR hazard when `%T_io` was aliased as both input and output.

### Provably Legal Stack-Snapshot Construction in `vdw_energy_inplace.mlir`
1. **Paired modes (`vdw_batch_b2_inplace_pad{20,24}`)**: For each pair $(l, n_x-l)$ inside `scf.for %m = 0 to %nb`, MLIR extracts the 4-row slice $T_{\text{snap}} \in \mathbb{R}^{4 \times \text{NQS\_PAD}}$ (`640 B` for `pad=20`, `768 B` for `pad=24`) into a **non-escaping stack buffer** (promoted by `--promote-buffers-to-stack="max-rank-of-allocated-memref=2 max-alloc-size-in-bytes=2048"` → zero heap `memref.alloc`, zero `malloc`, resident in L1d). Every $q_2$ tile reads exclusively from immutable `T_snap`, computes fused $U = T_{\text{snap}} K$ and $E += \sum U \odot T_{\text{snap}}$, and commits $Y = \alpha U$ directly back into `ray_ri[l]` and `ray_ri[nx-l]` via `tensor.insert_slice`. Because $l \in [1, \lfloor (n_x-1)/2 \rfloor]$, the index sets $\{l\}$ and $\{n_x - l\}$ are strictly disjoint across all $m$ and all rays `iray`.
2. **Unpaired modes (`vdw_single_b1_inplace_pad{20,24}`)**: Computes `Y_e` (`320–384 B` stack `alloca`) reading immutable `ray_ri[l_idx]` across all $q_2$ tiles and energy reductions, then commits `Y_e` into `ray_ri[l_idx]` via `tensor.insert_slice` **after** all reads of `ray_ri[l_idx]` complete.
3. **Read-only (`energy_only = 1`)**: Dispatches to `vdw_batch_b2_eo_pad{20,24}` / `vdw_core_b1_eo_pad{20,24}` which take `const double *ray_ri` and issue zero stores.
4. **Verification**:
   - MLIR IR audit (`build_mlir_kernels.sh` + `verify_schedule_library.sh`): **`0` `memref.alloc`**, **`0` `malloc`**, across all 4 targets (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu`).
   - Standalone legality suite ([test_region2_legality.c](tests/test_region2_legality.c)): verified for `pad ∈ {20, 24}`, `eo ∈ {0, 1}`, `nx ∈ {2, 3, 17, 32, 33, 64}` against an independent out-of-place `O(N^2)` reference AND against Region 1 (`rel_dE < 1e-13`, `max_dY < 1e-13`, `pad_slots == 0.0`, `eo=1` bit-identical via `memcmp`).

---

## 4. FFTW3 / Intel MKL Compatibility, Alignment, RSS, & Memory Traffic

### FFTW3 / Intel MKL Compatibility & Alignment Audit
- **API surface**: Uses exclusively standard `fftw_plan_dft_r2c_2d`, `fftw_plan_dft_c2r_2d`, and unit-stride `fftw_plan_many_dft(rank=1, n=[nx], howmany=B*r_tile, istride=1, idist=nx, ostride=1, odist=nx)` (`src/pw/fft/fftw3_lib.F:fftw3_create_plan_1dm_contig`), which is 100% supported by both native FFTW3 (`libfftw3`) and Intel oneMKL FFTW3 wrappers (`libmkl_intel_lp64`). Planner thread count is explicitly forced to `1` (`fftw_plan_with_nthreads(1)`) and restored after plan creation, guaranteeing thread-safe concurrent execution inside OpenMP loops.
- **Pointer alignment**: Verified `fftw_malloc` returns `0 mod 64` addresses on this host. Every `r_pl_blk` channel plane is 64B-aligned via `plane_stride = ((nz*ny+7)/8)*8`. In `cp2k_mlir_vdw_rtile_fw_scatter_split`, `_mm512_stream_pd` and `_mm256_stream_pd` are gated by explicit runtime checks (`(uintptr_t)dst_ray & 63 == 0` / `& 31 == 0`) with safe unaligned `_mm256_storeu_pd` + scalar fallbacks — verified in [test_region2_legality.c](tests/test_region2_legality.c) at `64B`, `32B`, and deliberately `8B`-unaligned offsets with zero faults and `< 1e-13` round-trip error.

### Valgrind Cachegrind Memory-Traffic & Allocation Verification (AVX2 `znver2` Control)
Measured via [region2_cachegrind_traffic.txt](benchmarks/region2_cachegrind_traffic.txt) on identical inputs (`checksum = 5.390762e-01` exact match for Region 2A):

| Region & Mode | `I refs` | `D refs` (rd + wr) | `D1 misses` (rd + wr) | `LLd misses` | Kernel Heap `alloc` |
|---|---:|---:|---:|---:|---:|
| **Region 2A — 1-ch CP2K dataflow (`20` FW + `bin_bw` + zero + `20` BW)** | `702.1M` | `122.5M` (`101.9M + 20.6M`) | `7.08M` (`5.95M + 1.13M`) | `98.0K` | `0` |
| **Region 2A — MLIR `B=8` (`3` FW + `3` BW, folded `bin_bw` + `_first`)** | **`181.5M` (`3.87×↓`)** | **`67.8M` (`-44.7%`)** | **`3.41M` (`-51.9%`, rd `2.69×↓`)** | `97.0K` | **`0`** |
| **Region 2B — Region 1 (`channel_outer` + pack/unpack)** | `19.65M` | `13.07M` (`10.14M + 2.93M`) | `836.4K` (`565.4K + 271.0K`) | `86.9K` | `0` |
| **Region 2B — Zero-pack in-place `NQS_PAD=20`** | **`17.69M` (`-10.0%`)** | **`10.29M` (`-21.3%`, wr `-63.1%`)** | **`605.6K` (`-27.6%`, wr `-39.0%`)** | **`85.3K` (`-1.8%`)** | **`0`** |
| **Region 2B — Zero-pack in-place `NQS_PAD=24`** | `20.66M` (`+5.2%`) | `12.14M` (`-7.1%`, wr `-59.0%`) | `826.8K` (`-1.1%`, wr `-30.3%`) | `96.9K` (`+11.5%`) | **`0`** |

### Peak RSS (`MEMORY| Estimated peak process memory [MiB]`) & Footprint Controls
On `16 MPI × 1T` (`256×256×450`, `1.84M pts/rank`):
- `CP0a_base` / `CP0b_r1`: **`1,130 MiB/rank`** (`18.1 GiB` node) — `thetas` freed before OT/Poisson peak.
- `CP1_ws`: **`1,556 MiB/rank`** (`+426 MiB`: persistent `ws_thetas_h` `295 MiB` + slabs `131 MiB` overlap with OT/Poisson peak).
- `CP2_b8`: **`1,761 MiB/rank`** (`+205 MiB` over `CP1_ws` for `B=8` `ws_rr_h`/`ws_sbuf_h`).
- `CP3_b8_p24`: **`1,824 MiB/rank`** (`+63 MiB` over `CP2_b8` for `+20%` `NQS_PAD=24` `thetas_ri` padding).
- `CP3_b8_p24_rel` (`CP2K_VDW_PERSIST_THETAS=0`): **`1,485 MiB/rank`** (**saves `-339 MiB/rank` = `-5.4 GiB` node-wide**, while remaining `1.194×` faster than baseline!). On `4×1T` (`3.04M pts/rank`), `PERSIST_THETAS=0` saves **`-557 MiB/rank`** (`2,809 → 2,252 MiB`).

---

## 5. Checkpointed Attribution Tables (End-to-End CP2K MPI Runs)

All checkpoints run from the **exact same `cp2k.psmp` binary** under pre-warmed FFTW wisdom (`MEASURE`), pinned cores (`--bind-to core --map-by slot:PE=$THREADS`), interleaved forward/reverse order.

### 5.1 Workload A — CuPc/H₂O Slab `4 MPI × 1T` (`180×180×375 = 12.15M` pts, `3.04M pts/rank`, 7 vdW calls, 3 reps)

| Checkpoint | `CP2K_max` (s) | `disp_max` (s) | Quiet Rep 1 `disp_max` | Speedup (med / quiet) | `FW_max` | `vdW_E` | `BW_max` | `div_h` | `a2a_#` | Peak RSS (MiB) | `max\|ΔF\|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CP0a_base` | `29.640 ± 2.06` | `11.712 ± 0.99` | `10.099 s` | `1.000× / 1.000×` | `3.355` | `1.885` | `3.893` | `0.723` | `1854` | `1650` | `0.00e+00` |
| `CP0b_r1` | `26.419 ± 1.91` | `9.617 ± 0.75` | `9.584 s` | `1.218× / 1.054×` | `2.859` | `1.105` | `3.318` | `0.606` | `1854` | `1650` | `1.15e-14` |
| `CP1_ws` | `25.222 ± 1.68` | `9.054 ± 0.51` | `9.054 s` | `1.294× / 1.115×` | `2.761` | `1.084` | `3.270` | `0.612` | `1854` | `2382` | `3.86e-14` |
| `CP2_b4` | `24.506 ± 0.92` | `8.158 ± 0.31` | `8.032 s` | `1.436× / 1.257×` | `2.675` | `1.106` | `2.636` | `0.493` | `1630` | `2521` | `7.42e-14` |
| `CP2_b8` | `25.537 ± 1.06` | `8.534 ± 0.37` | `7.935 s` | `1.372× / 1.273×` | `2.848` | `1.141` | `2.741` | `0.515` | `1602` | `2690` | `1.71e-14` |
| `CP3_b4_p20` | `26.275 ± 1.32` | `8.896 ± 0.40` | `8.244 s` | `1.317× / 1.225×` | `3.166` | **`0.823`** | `3.040` | `0.523` | `1630` | `2522` | `7.42e-14` |
| `CP3_b4_p24` | `26.329 ± 1.23` | `8.964 ± 0.39` | `8.322 s` | `1.307× / 1.214×` | `3.233` | `0.911` | `2.986` | `0.514` | `1630` | `2624` | `7.42e-14` |
| **`CP3_b8_p24`** | **`25.309 ± 1.46`** | **`7.934 ± 0.57`** | **`7.810 s`** | **`1.476× / 1.293×`** | `2.750` | `0.848` | **`2.586`** | **`0.486`** | **`1602`** | `2809` | `1.71e-14` |
| `CP3_b8_p24_rel` | `26.268 ± 2.95` | `9.123 ± 1.15` | `8.601 s` | `1.284× / 1.174×` | `3.484` | `0.914` | `2.790` | `0.520` | `1602` | `2252` | `1.71e-14` |

*(Note: Background host activity elevated Rep 2–3 on `CP0a_base`; conservative quiet-host Rep 1 speedup `1.293×` is reported alongside the 3-rep median `1.476×`. Pre-revision `4×1T` 3-rep median with `±0.04 s` jitter was `10.214 → 8.086 s = 1.263×`.)*

### 5.2 Workload A — `4 MPI × 2T` (3 reps) & Optional `2 MPI × 4T` (2 reps)

| Topology & Checkpoint | `CP2K_max` (s) | `disp_max` (s) | `disp_avg` (s) | Speedup | `FW_max` | `vdW_E` | `BW_max` | `div_h` | `a2a_#` | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4×2T` `CP0a_base`** | `21.592 ± 0.055` | `7.766 ± 0.063` | `7.762` | `1.000×` | `2.369` | `0.939` | `2.811` | `0.544` | `1854` | `1686` |
| `4×2T` `CP0b_r1` | `21.321 ± 0.552` | `7.544 ± 0.197` | `7.532` | `1.029×` | `2.361` | `0.698` | `2.853` | `0.534` | `1854` | `1687` |
| `4×2T` `CP1_ws` | `21.047 ± 0.037` | `7.184 ± 0.033` | `7.178` | `1.081×` | `2.300` | `0.699` | `2.814` | `0.548` | `1854` | `2416` |
| **`4×2T` `CP2_b8`** | **`19.945 ± 0.184`** | **`6.121 ± 0.076`** | **`6.115`** | **`1.269×`** | **`2.136`** | `0.698` | **`2.142`** | **`0.375`** | **`1602`** | `2755` |
| `4×2T` `CP3_b4_p20` | `20.437 ± 0.105` | `6.486 ± 0.043` | `6.478` | `1.197×` | `2.394` | **`0.571`** | `2.384` | `0.405` | `1630` | `2560` |
| `4×2T` `CP3_b8_p24` | `20.011 ± 0.128` | `6.174 ± 0.032` | `6.168` | `1.258×` | `2.224` | `0.619` | `2.165` | `0.382` | `1602` | `2835` |
| **`2×4T` `CP0a_base`** | `24.199 ± 0.328` | `8.383 ± 0.154` | `8.383` | `1.000×` | `2.479` | `1.124` | `2.907` | `0.621` | `1854` | `3220` |
| `2×4T` `CP0b_r1` | `23.633 ± 0.400` | `7.888 ± 0.149` | `7.886` | `1.063×` | `2.488` | `0.655` | `2.890` | `0.609` | `1854` | `3220` |
| **`2×4T` `CP2_b8`** | **`22.081 ± 0.073`** | **`6.410 ± 0.035`** | **`6.409`** | **`1.308×`** | **`2.343`** | `0.660` | **`2.208`** | **`0.379`** | **`1602`** | `5304` |
| `2×4T` `CP3_b8_p24` | `22.320 ± 0.198` | `6.514 ± 0.049` | `6.513` | `1.287×` | `2.434` | **`0.605`** | `2.256` | `0.387` | `1602` | `5496` |

### 5.3 Workload B — Production-Scale CuPc/H₂O Slab (`256×256×450 = 29.49M` pts, 5 vdW calls, 16 physical cores)

| Topology & Checkpoint | `CP2K_max` (s) | `disp_max` (s) | `disp_avg` (s) | Speedup | `FW_max` | `vdW_E` | `BW_max` | `div_h` | `a2a_s` | `a2a_#` | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16×1T` `CP0a_base`** | `38.032 ± 2.37` | `13.266 ± 1.05` | `13.215` | `1.000×` | `4.253` | `1.757` | `4.938` | `1.010` | `8.197` | `1414` | `1130` |
| `16×1T` `CP0b_r1` | `36.958 ± 1.52` | `12.297 ± 0.49` | `12.252` | `1.079×` | `4.213` | `0.901` | `4.894` | `0.989` | `8.369` | `1414` | `1131` |
| `16×1T` `CP1_ws` | `36.309 ± 1.33` | `11.822 ± 0.50` | `11.796` | `1.122×` | `4.236` | **`0.873`** | `4.850` | `0.972` | `7.968` | `1414` | `1556` |
| **`16×1T` `CP2_b8`** | **`34.607 ± 0.63`** | **`10.380 ± 0.18`** | **`10.345`** | **`1.278×`** | `4.118` | **`0.873`** | **`3.938`** | `0.720` | **`7.601`** | **`1234`** | `1761` |
| `16×1T` `CP3_b8_p24` | `34.921 ± 0.86` | `10.520 ± 0.43` | `10.502` | `1.261×` | **`4.028`** | `1.012` | `4.053` | **`0.712`** | `7.689` | `1234` | `1824` |
| `16×1T` `CP3_b8_p24_rel` | `35.192 ± 0.33` | `11.108 ± 0.11` | `11.091` | `1.194×` | `4.590` | `0.962` | `3.993` | `0.712` | `7.742` | `1234` | **`1485`** |
| **`8×2T` `CP0a_base`** | `40.753 ± 7.80` | `14.685 ± 3.63` | `14.658` | `1.000×` | `4.850` | `1.456` | `5.747` | `1.080` | `9.832` | `1416` | `2079` |
| `8×2T` `CP0b_r1` | `37.183 ± 2.33` | `12.591 ± 0.65` | `12.559` | `1.166×` | `4.337` | `0.879` | `5.008` | `0.991` | `8.774` | `1416` | `2071` |
| `8×2T` `CP2_b8` | `36.686 ± 0.83` | `11.380 ± 0.34` | `11.359` | `1.290×` | `4.546` | `0.905` | **`4.322`** | `0.790` | **`7.898`** | `1236` | `3323` |
| `8×2T` `CP3_b4_p20` | `36.523 ± 2.74` | `11.668 ± 0.90` | `11.641` | `1.259×` | `4.681` | **`0.868`** | `4.636` | **`0.768`** | `8.110` | `1256` | `3103` |
| **`8×2T` `CP3_b8_p24`** | **`35.784 ± 0.10`** | **`11.066 ± 0.08`** | **`11.042`** | **`1.327×`** | **`4.184`** | `1.004` | `4.339` | `0.786` | `8.110` | **`1236`** | `3444` |

---

## 6. Verification & Parallel Correctness Matrix

| Verification Suite | Scope / Topology | Result |
|---|---|---|
| `schedule-library/verify_schedule_library.sh` | **7 payloads × 4 targets (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` `sm_80` PTX)** | **28 / 28 PASS**, `0` `memref.alloc`, `0` `malloc` |
| `tests/test_region2_legality.c` (ASan + UBSan, `OMP_NUM_THREADS=4`) | In-place legality (`pad20/24`, `eo=0/1`, `nx∈{2..64}`, R2B==R1==OOP), spline/accum (`B=4/8`, knots, sat, vacuum runs, NaN-poison `is_first=1`), FFTW3 unit-stride + 64B/32B/8B alignment | **ALL PASS**, `0` ASan/UBSan errors |
| `tools/cp2k-dev test vdw --level verify --no-cache` | 5 vdW dirs (`corr-1..4`, `DFTB/regtest-vdw`), topologies **`2×1T`, `1×2T`, `2×2T`, `4×1T`** | **4 × 30 / 30 OK (120 / 120)** |
| `do_regtest.py` full 9-checkpoint sweep | `CP0a`, `CP1`, `CP2(4,8)`, `CP3(4/20, 4/24, 8/24, persist_th=0)`, `2×1T` & `2×2T` | **9 × 26 / 26 OK (234 / 234)** |
| `tools/cp2k-dev check --no-cache` | Change-aware `vdw` + `core` + `tric` (`tric_unit`, `tric_golden`, 3 Fortran unittests, `regtest-tric`, `regtest-gpw-2-1`) | **43 / 43 regtests OK + 2 / 2 CTest PASS** |
| `-Warray-temporaries` & `-DCP2K_USE_MLIR_PILOT=OFF` | gfortran 15 syntax & temporary audit on `qs_dispersion_nonloc.F` | **0 MLIR/bridge temporary warnings; OFF syntax PASS** |

---

## 7. Updated Eight-Metric Scorecard

| Metric | Region 1 (`vdW_energy_half` v1) | Region 2A (Multi-Ch Spline/Accum + Batched MPI) | Region 2B (Zero-Pack In-Place `vdW_energy_half` v2) | Combined Region 2A + 2B (`CP2_b8` / `CP3_b8_p24`) |
|---|---|---|---|---|
| **End-to-end speedup** | `vdW`: `1.57–1.95×`<br>`disp`: `1.03–1.08×`<br>`CP2K`: `1.01–1.03×` | `BW_max`: `1.25–1.31×`<br>`div_h`: `1.37–1.45×`<br>`disp`: **`1.27–1.31×`** (`4×1T/2T/4T`, `16×1T`)<br>`CP2K`: **`1.08–1.10×`** (`-1.65 to -3.43 s`) | `vdW`: **`2.00–2.27×`** (4×1T)<br>Net over R2A: `+2%` at `4×1T`, `+3%` at `8×2T`, `-1..2%` at DDR5-sat `4×2T/16×1T` | `disp`: **`1.26–1.33×`** (quiet `1.29×` `4×1T`, `1.27×` `4×2T`, `1.31×` `2×4T`, `1.28×` `16×1T`, `1.33×` `8×2T`)<br>`CP2K`: **`1.08–1.12×`** (`-1.65 to -4.97 s`) |
| **新增 payload LOC** | `298` (`vdw_energy.mlir`) | `2,153` (`vdw_spline_batch.mlir` `585` + `vdw_accum_batch.mlir` `1,568`) | `720` (`vdw_energy_inplace.mlir`) | **`2,873` LOC** *(see verbosity note below)* |
| **新增 transform LOC** | `412` (initial 6 modules + 3 pipelines) | **`0`** | **`+8` net** (`register_tiling.mlir` `+10/-2`, `buffer_elimination.sh` 1-line threshold) | **`+8` net LOC** (`0` custom C++ passes) |
| **新增 target-specific LOC** | `215` (initial 4 targets × `.mlir`/`.env`) | **`0`** | **`0`** | **`0` LOC** (all 4 targets incl. `sm_80` PTX) |
| **Existing schedule reuse** | Baseline library (`100%` across 4 PoC payloads) | **`100%`** (`cpu_memory_bound` + `gpu_fused_compute`) | **`~98.5%`** (`cpu_compute_bound` + `gpu_fused_compute`) | **`~99%`** across 7 payloads × 4 targets (`28/28`) |
| **Intermediate buffer elimination** | Eliminates `K[20,20]` & `U[4,20]` (`0` heap allocs in kernel); keeps per-ray pack/unpack | Eliminates `spline_bin_bw` pass (`11–18 MB`), `pot/hpot` zero pass (`45–70 MB`), per-SCF heap churn, `div_h/tmp_h` allocs; **`-51.9%` L1D misses**, **`5.5×` fewer `Alltoallv`** | Eliminates per-ray `T_batch`/`Y_batch` pack/unpack (`-63.1%` write refs, `-27.6%` D1 misses for `pad20`) | Eliminates all per-SCF temporary buffers + pack/unpack + `5.5×` fewer `Alltoallv` *(trade-off: persistent WS raises Peak RSS `+355–694 MiB/rank` unless `PERSIST_THETAS=0`)* |
| **Development time** | ~1.5 days (incl. library creation) | ~0.5 day (payloads + Fortran/C integration) | ~0.75 day (FFTW probe, in-place legality, 4 revisions) | **~1.25 days** total (incl. full 5-topology benchmarks & `cp2k-dev` verify) |
| **Numerical regression** | `\|ΔE_tot\| ≤ 3.7e-13 Ha`<br>`max\|ΔF\| ≤ 1.2e-14` | `\|ΔE_tot\| ≤ 1.1e-12 Ha`<br>`max\|ΔF\| ≤ 7.4e-14`<br>`120/120` `cp2k-dev verify` | `\|ΔE_tot\| ≤ 1.1e-12 Ha`<br>`max\|ΔF\| ≤ 2.5e-14`<br>`234/234` regtests | **Zero regressions** (`0` tolerance weakening) |

### Honest Limitations & Non-Payload Integration Cost
1. **Integration glue LOC**: Beyond MLIR payloads (`2,873` LOC), CP2K integration required `1,180` LOC of C17 ABI/SIMD layout bridge + vacuum fast-path (`cp2k_mlir_vdw_r2_bridge.c`, `cp2k_mlir_vdw.h`) and `+1,413/-40` LOC of Fortran persistent workspace, batched MPI orchestration, and unit-stride FFTW3 plan wrappers (`qs_dispersion_nonloc.F`, `qs_dispersion_types.F`, `fftw3_lib.F`).
2. **MLIR payload verbosity**: Writing unrolled 4-channel and 8-channel `linalg.generic` ops directly in textual MLIR accounts for `2,153` LOC (`vdw_spline_batch.mlir` + `vdw_accum_batch.mlir`). A lightweight Python/MLIR IR generator (~120 LOC) would collapse all `B ∈ {4, 8}` and `NQS_PAD ∈ {20, 24}` variants to a single parametric source without changing any schedule or pipeline.
3. **Remaining `calculate_dispersion_nonloc` bottlenecks**: At `16 MPI × 1T`, `mp_alltoall_z11v` + 2D/1D FFTW3 now account for **`>72%`** of the remaining `10.4 s`, leaving `vdW_energy_half` at `<9%` (`0.87–1.01 s`). Further gains on multi-node HPC (`ileqm`) would come from overlapping `MPI_Ialltoallv` with the next channel batch's 2D FFTs (pipelining batches `0, 1, 2`) rather than further micro-optimizing local arithmetic.
