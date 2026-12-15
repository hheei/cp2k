# CP2K MLIR Pilot — Region 5: Distributed FFT / PW Pipeline & Hybrid vdW Follow-Up

**Branch**: `2026.2.1-mlir-pilot` (built on integrated commit `76d37de`, merging `2026.2.1-debug` `c748fee` + Regions 1–4 `56b5a8b`)  
**Host**: AMD Ryzen 9 9950X (16c/32t, Zen 5 AVX-512), GCC/GFortran 15.2.0, OpenMPI 5.0.8, FFTW 3.3.10, MLIR/LLVM 20.1.2  
**Objective**: Redesign CP2K's distributed 3D FFT / plane-wave (`PW`) transfer pipeline (`fft3d_ps`, `pw_gather_p`/`pw_scatter_p`, spin-paired XC gradient/divergence, and `RS↔PW` halo exchange) through true half-Z R2C/C2R, cache-local plane execution, L1-aliasing elimination, fused ray-space MLIR derivatives, MPI traffic reduction, and persistent workspaces — plus evaluate a lightweight Hybrid vdW follow-up combining `P6-C2` (`2026.2.1-debug`) with Region 2's persistent workspace and 3-direction batched divergence.

---

## 1. Algorithmic & Data-Flow Redesign

### 1.1 Exact Half-Z Hermitian Theorem for BOTH `HALFSPACE` and Paired `NS-FULLSPACE`

In baseline CP2K `fft3d_ps` (`src/pw/fft_tools.F` + `src/pw/pw_methods.F`), real-to-complex (`r3d → c1d`) and complex-to-real (`c1d → r3d`) distributed 3D FFTs run full `N_y × N_z` **complex-to-complex** transforms, inflate `r3d` to a full 3D `c3d` slab, communicate all `N_y × N_z` rays via `MPI_Alltoallv`, execute full-spectrum 1D X-FFTs, and perform separate random-access `pw_gather_p` / `pw_scatter_p` passes.

Region 5 replaces this with an exact half-Z (`N_{z,h} = \lfloor N_z/2 \rfloor + 1`) real-space FFT architecture valid for **both** `HALFSPACE` and conjugate-paired `NS-FULLSPACE` grids:
- **Conjugate Ray Pairing (`src/pw/pw_grids.F`)**: In `pw_grid_distribute`'s unassigned `yz_mask(m, n) > 0` loop, rays `(m, n)` and their Hermitian conjugate `(-m, -n)` are assigned to the same MPI rank (while leaving `pre_tag` / `ref_grid`-constrained grids completely untouched; `cp2k_mlir_pw_plan_ensure` automatically verifies pairing across all ranks with zero MPI calls and falls back cleanly when unpaired).
- **Exact Non-Hermitian / Nyquist-Safe Backward Theorem**: For *any* complex 3D reciprocal-space field $F(\mathbf{k})$ (including anti-Hermitian or non-Hermitian Nyquist planes from $i G_\alpha \rho(\mathbf{G})$),
  $$\operatorname{Re}\!\left(\operatorname{IFFT}_{3D}(F)\right) \;\equiv\; \operatorname{IFFT}^{\text{C2R}}_{3D}\!\left(\left.F_{\text{sym}}\right|_{0 \le k_z \le \lfloor N_z/2 \rfloor}\right), \qquad F_{\text{sym}}(\mathbf{k}) = \tfrac{1}{2}\!\left(F(\mathbf{k}) + \overline{F(-\mathbf{k})}\right).$$
  Because every conjugate ray pair lives on the same MPI rank, $F_{\text{sym}}$ is formed **100% locally with sequential writes** into a `2×`-smaller half-Z ray buffer (`gin_half`), cutting `MPI_Alltoallv` message volume and 1D X-FFT work in half while preserving exact CP2K real-part semantics to machine precision (`≤ 5.5e-17` relative error on arbitrary non-Hermitian inputs).

### 1.2 Hardware-Guided Cache-Local Plane Execution & Adaptive X-FFT (`cp2k_mlir_pw.c`)

Zen 5 micro-probes revealed three severe architectural bottlenecks in naive FFTW3 2D/strided execution that shaped the modern C17 engine ([cp2k_mlir_pw.c](csrc/cp2k_mlir_pw.c)):
1. **Power-of-2 L1D Set Aliasing**: On `CuPc` (`256×256×450`, `ny = 256`), strided 1D-Z FFTs over `ny = 256` hit 2 KB / 4 KB L1D set conflicts (`18.21 ms` C2R and `30.19 ms` 2D C2C under `ESTIMATE`). Padding the thread-local 2D plane stride (`ny_pad_r = ny + 8` when `16 | ny`; `ny_pad_c = ny + 4` when `8 | ny`) and executing **plane-local `2×1D`** (`R2C(z) → C2C(y)` and `C2C(y) → C2R(z)` / `C2C(z) → C2C(y)`) keeps the output in exact `c_out[nz_h][ny]` ray-packing layout and speeds up YZ+pack by **`2.65×–3.02×`** (real) and **`1.71×–1.89×`** (complex).
2. **L2-Hot `8192`-Point Tiled Pack/Unpack + Contiguous `memcpy` Fast-Path**: On `256×256×450` (`ny × nz = 115,200`, `1.84 MiB`/plane), iterating across 16 destination ranks evicts `c_out` from L2 on every rank. Precomputing `8192`-point (`128 KiB`) tile boundaries (`full_tile_off`, `half_tile_off`) scans each L2-hot tile once across all ranks and dispatches contiguous segments directly to `memcpy`.
3. **Adaptive X-FFT (`B=8` L1-Tiled vs Direct Strided)**: When per-rank `sb_buf > 4 MiB` (e.g., `CuPc` `pitch = 7201`) or `nthreads > 1`, `B = 8` AVX-512 `4×4`-transposed contiguous X-FFTs avoid TLB/cache thrashing (`1.58×` over strided); when `sb_buf ≤ 4 MiB` at `1T` (e.g., `H2O-128`), direct strided FFTW3 executes zero-copy (`0.079 ms` vs `0.105 ms`).
4. **Lazy Mode-Specific Plans & Workspaces**: `cp2k_mlir_pw_plan_ensure` initializes only X-FFT plans eagerly; R2C/C2R (`ensure_r2c_plans`) and C2C (`ensure_c2c_plans`) plane buffers and FFTW3 plans are created lazily on first use, eliminating startup regressions on small/real-only grids (`Ar-2` regtest `1.14×–1.16×` faster).

### 1.3 Fused Ray-Space Spin-Paired XC Gradient & Divergence (MLIR AOT `pw_kernels`)

In `UKS` GGA calculations (`xc_pw_gradient_spin_paired` and `xc_pw_divergence_spin_paired` in `src/xc/xc_util.F`), baseline CP2K packs $(\rho_\alpha, \rho_\beta)$ into a temporary 3D complex grid `tmp_c`, performs 1 forward + 3 backward 3D FFTs for gradient (and 3 forward + 1 backward for divergence), allocating `tmp_g` and invoking `pw_gather_p`/`pw_scatter_p` on every direction.

Region 5 eliminates `tmp_c`, `tmp_g`, `pw_gather_p`, and `pw_scatter_p` completely:
- **Fused AVX-512 `4×4` Pair Pack/Unpack**: `cp2k_mlir_pw_pair_yz_fw_pack`, `cp2k_mlir_pw_xc_div_post_yz_fw_pack` (fusing `div` pre-scaling `-da/max(na, cut)` + spin-sum directly into the FFT plane), and `cp2k_mlir_pw_pair_yz_bw_unpack` pack/unpack $(\alpha, \beta)$ directly between real-space 3D slabs and padded complex YZ planes.
- **Sequential Ray-Space MLIR Derivatives**: Forward X-FFT scales `1/N` directly from L1-hot `xb` into persistent `z_rays` (`pw_scale_complex_tile64`); directional derivatives `i·g_dir` execute sequentially in ray-space via AOT MLIR kernels (`pw_ray_ig_vec_{over,accum}_tile64`, `pw_ray_ig_const_{over,accum}_tile64`) directly into L1-hot `xa` before backward X-FFT (or accumulate across all 3 directions in `z_rays` before a single backward FFT).

### 1.4 RS↔PW Transfer (`realspace_grid_types.F`) & Scatter Prefetch (`pw_copy_kernels.c`)

- Replaced repeated per-call alloc/free of `rs2pw` halo send/receive buffers in `src/pw/realspace_grid_types.F` with persistent flat `rs2pw_buf_scratch` + C17/MLIR 3D box pack/unpack/halo-add kernels (`pw_halo_add_tile64`), guarded by `CP2K_MLIR_PW_RSPW=0|1`.
- Added write-prefetch (`__builtin_prefetch(..., 1, 3)` at `+24`) to `cp2k_pw_scatter_map_c1d` (`src/pw/pw_copy_kernels.c`) for legacy fallback paths (`1.11×` standalone micro-probe).

---

## 2. MLIR Schedule Library Integration (`52/52` Matrix) & Assembly Audit

A single `216`-LOC parametric generator ([gen_pw_payloads.py](schedule-library/generators/gen_pw_payloads.py)) emits `234` LOC of pure semantic `linalg` MLIR ([pw_kernels.mlir](schedule-library/generators/gen_pw_payloads.py), 6 tile-64 kernels) reusing **`100%` (`876 / 876` LOC)** of the existing Schedule Library (`cpu_memory_bound` + `gpu_fused_compute`, **`+0` transform LOC**, **`+0` target LOC**, **`+0` pipeline LOC**, **`0` custom C++ passes**).

Full verification ([schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)) passes **`52/52`** (`13 payloads × 4 targets`), including `pw_kernels` across all 4 targets:

| Target | Pipeline | `memref.alloc` / `malloc` | Output Size | Target Vector / GPU Ops |
|---|---|---:|---:|---:|
| **`x86_avx512`** | `cpu_memory_bound` | `0` / `0` | `932` ASM LOC | `88` ZMM ops (`89.2%–95.5%` ZMM) |
| **`x86_avx2`** | `cpu_memory_bound` | `0` / `0` | `536` ASM LOC | `86` YMM ops |
| **`arm_sve`** | `cpu_memory_bound` | `0` / `0` | `476` ASM LOC | `122` SVE ops |
| **`nvidia_gpu`** (`sm_80`) | `gpu_fused_compute` | `0` / `0` | `637` PTX LOC | `6` GPU entries, `14` FP64 ops |

### Assembly Inspection (`objdump -d`, Zen 5 AVX-512)

*(Note: Host OS enforces `kernel.perf_event_paranoid = 4`, blocking user-space `perf stat` hardware counters; kernel tuning was guided by Zen 5 micro-probes and `objdump -d` disassembly.)*

- **`pw_kernels_mlir.o` (AOT MLIR)**: Zero stack spills (`rsp_refs = 0`) across all 6 kernels:
  - `pw_ray_ig_vec_over_tile64`: `116/125` ZMM (`92.8%`), `0` spills
  - `pw_ray_ig_vec_accum_tile64`: `147/154` ZMM (`95.5%`), `16 vfmadd`, `0` spills
  - `pw_ray_ig_const_over_tile64`: `100/110` ZMM (`90.9%`), `0` spills
  - `pw_ray_ig_const_accum_tile64`: `139/147` ZMM (`94.6%`), `16 vfmadd`, `0` spills
  - `pw_scale_complex_tile64`: `33/37` ZMM (`89.2%`), `0` spills
  - `pw_halo_add_tile64`: `24/26` ZMM (`92.3%`), `0` spills
- **`cp2k_mlir_pw.c.o` (Assembly-Guided Step 7 Tuning)**: Disassembly of the initial C17 build revealed `cp2k_mlir_pw_pair_yz_bw_unpack._omp_fn.0` emitted **`zmm = 0`** due to interleaved scalar stores. Adding explicit AVX-512 `4×4` complex pack/deinterleave helpers (`pack_pair4_vals_to_zmm`, `transpose_4x4_zmm`, `store_zmm_to_pair4`) raised SIMD emission to:
  - `pair_yz_bw_unpack._omp_fn.0`: `zmm = 0 → 178`, `ymm = 70`
  - `xc_div_post_yz_fw_pack._omp_fn.0`: `zmm = 163`, `ymm = 463`
  - `pair_yz_fw_pack._omp_fn.0`: `zmm = 48`, `ymm = 46`; `pair_scaled_yz_fw_pack._omp_fn.0`: `zmm = 64`, `ymm = 120`
  - `r3d_yz_fw_pack` / `r3d_yz_bw_unpack`: `zmm = 133` / `88`; `exec_x_fw_chunked` / `exec_x_bw_chunked`: `zmm = 245` / `252`

---

## 3. Correctness & Build Isolation Validation

1. **Standalone ASan + UBSan Legality Suite** ([test_region5_pw_legality.c](tests/test_region5_pw_legality.c), `-Wall -Wextra -Werror`, `OMP_NUM_THREADS=1,2,4`):
   - **17/17 tests PASS, 0 leaks, 0 UB** covering `HALFSPACE`, paired & unpaired `FULLSPACE`, spherical cutoff, even/odd/mixed dims, `8×8` AVX-512 strip (`36×24×26`), L2-tiled pack/unpack (`16×128×130`), arbitrary non-Hermitian Nyquist inputs (`fw_err ≤ 5.55e-17`, `bw_nonherm_rel ≤ 9.87e-17`), Ray-Space XC Grad+Div (`grad_err ≤ 4.62e-14`, `div_add_err ≤ 2.56e-13`), and MLIR derive + 3D box/halo kernels (`≤ 2.22e-16`).
2. **Targeted CP2K Regtests (`2×1T`, `2×2T`, `4×1T`)**:
   - `gpw-1/Ar-2` (`2×1T` / `2×2T`): **`1.139×` / `1.156×`**, `|ΔE| ≤ 3.55e-15 Ha`
   - `ps-implicit/Ar_mixed_periodic` (`2×1T` / `2×2T`): **`1.559×` / `1.429×`**, `|ΔE| ≤ 1.07e-14 Ha`
   - `ps-implicit/Ar_neumann_z` (`2×1T` / `2×2T`): **`1.228×` / `1.174×`**, `|ΔE| ≤ 3.55e-15 Ha`
   - `dft-vdw/ch4-ch4-gpw-vdw` (`2×1T` / `2×2T`): **`1.024×` / `1.028×`**, `|ΔE| = 1.07e-14 Ha`, **`max|ΔF| = 0.00e+00 Ha/Bohr`** (`nF = 30`)
   - `CuPc-small` `ENERGY_FORCE` (`4×1T` / `2×2T`, default `PW=1, VDW=1, BATCH=2`): **`1.262×` / `1.177×`**, `|ΔE| ≤ 5.68e-14 Ha`, **`max|ΔF| ≤ 3.29e-14 Ha/Bohr`** (`nF = 96`)
   - `H2O-32` `HALFSPACE` `ENERGY_FORCE` (`4×1T`): `|ΔE| = 2.27e-13 Ha`, **`max|ΔF| = 2.09e-14 Ha/Bohr`** (`nF = 288`)
3. **Production Build Isolation (`-DCP2K_USE_MLIR_PILOT=OFF`)**: All 8 modified CP2K `src/` files (`pw_grids.F`, `fft_tools.F`, `pw_methods.F`, `realspace_grid_types.F`, `xc_util.F`, `qs_dispersion_types.F`, `qs_dispersion_nonloc.F`, `pw_copy_kernels.c`) compiled with **`0` errors and `0` warnings** with `__MLIR_PILOT` undefined.

---

## 4. Production-Scale Milestone Benchmarks & Hybrid vdW Follow-Up

All runs executed on pinned physical Zen 5 cores (`mpirun --bind-to core --map-by ppr:<np>:node:PE=<nth>`) with 2 interleaved repetitions per configuration ([run_region5_prodscale_bench.py](scripts/run_region5_prodscale_bench.py), raw log: [region5_pw_prodscale_raw.txt](benchmarks/region5_pw_prodscale_raw.txt)). Baseline is integrated commit `76d37de` (`CP2K_MLIR_PW=0, CP2K_MLIR_VDW=0` = `P6-C2` vdW + Regions 3–4 enabled).

### 4.1 `CuPc 256×256×450` `optB86b-vdW` (`NS-FULLSPACE` + `IMPLICIT MIXED_PERIODIC` + `UKS`, `MEASURE` Warm Wisdom)

| Rank/Thread | Configuration | `CP2K` avg / max (s) | Speedup (`max`) | `PW_pipe` max (s) | `MPI_Alltoallv` (s) | `vdW` max (s) | Peak RSS | `max\|ΔE\|` (Ha) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`16×1T`** | `BASE_76d37de` (`PW=0, VDW=0`) | `32.211` / `32.221` | `1.000×` | `16.274` (`g+s=2.23`) | `6.785` | `9.877` | `1,651 MiB` | ref |
| **`16×1T`** | **`R5_PW_ONLY` (`PW=1, VDW=0`)** | `26.030` / `26.039` | **`1.237×` (`-19.2%`)** | **`9.604` (`1.694×`)** (`g+s=0`) | **`5.672` (`1.20×`)** | `9.742` | `1,741 MiB` (`+90`) | **`5.68e-14`** |
| **`16×1T`** | `R5 + R2B_B8` (`PW=1, VDW=1 B=8`) | `26.232` / `26.241` | `1.228×` (`-18.6%`) | `9.660` (`1.685×`) | `5.441` (`1.25×`) | `9.872` (`1.000×`) | `2,047 MiB` (`+396`) | `9.09e-13` |
| **`16×1T`** | **`R5 + VDW_HYB2` (`PW=1, VDW=1 B=2`)** | **`25.914` / `25.924`** | **`1.243×` (`-19.5%`)** | `9.755` (`1.668×`) | `5.937` (`1.14×`) | **`9.279` (`1.064×`)** | **`1,838 MiB`** (`-209` vs `B=8`) | `9.09e-13` |
| **`8×2T`** | `BASE_76d37de` (`PW=0, VDW=0`) | `31.125` / `31.136` | `1.000×` | `16.110` (`g+s=2.26`) | `7.332` | `9.827` | `3,054 MiB` | ref |
| **`8×2T`** | **`R5_PW_ONLY` (`PW=1, VDW=0`)** | `24.947` / `24.953` | **`1.248×` (`-19.9%`)** | **`9.449` (`1.705×`)** (`g+s=0`) | **`6.103` (`1.20×`)** | `9.782` | `3,220 MiB` (`+166`) | **`1.71e-13`** |
| **`8×2T`** | `R5 + R2B_B8` (`PW=1, VDW=1 B=8`) | `24.923` / `24.932` | `1.249×` (`-19.9%`) | `9.354` (`1.722×`) | `5.616` (`1.31×`) | `9.846` (`0.998×`) | `3,824 MiB` (`+770`) | `8.53e-13` |
| **`8×2T`** | **`R5 + VDW_HYB2` (`PW=1, VDW=1 B=2`)** | **`24.319` / `24.327`** | **`1.280×` (`-21.9%`)** | **`9.442` (`1.706×`)** | `6.102` (`1.20×`) | **`9.053` (`1.086×`)** | **`3,414 MiB`** (`-410` vs `B=8`) | `9.09e-13` |

### 4.2 `H2O-128` Condensed-Phase Water (`HALFSPACE`, 384 Atoms, `CUTOFF 400`, `MAX_SCF 6`)

| Workload (`HALFSPACE`, `2` interleaved reps) | Config | `CP2K` avg / max (s) | Speedup (`max`) | `PW_pipe` max (s) | `MPI_Alltoallv` (s) | Peak RSS | `max\|ΔE\|` (Ha) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H2O-128 QZV3P-GTH` `16×1T`** | `BASE` → **`R5_PW`** | `16.987`→`16.404` / `16.992`→**`16.410`** | **`1.035×` (`-3.4%`)** | `1.268`→**`0.573` (`2.213×`)** | `0.223`→**`0.148` (`1.51×`)** | `681`→`690 MiB` | `1.36e-12` |
| **`H2O-128 QZV3P-GTH` `8×2T`** | `BASE` → **`R5_PW`** | `18.252`→`17.313` / `18.259`→**`17.318`** | **`1.054×` (`-5.2%`)** | `1.284`→**`0.552` (`2.327×`)** | `0.233`→**`0.135` (`1.72×`)** | `1,161`→`1,171 MiB` | `6.82e-12`* |
| **`H2O-128 MOLOPT PBE` `16×1T`** | `BASE` → **`R5_PW`** | `75.641`→`73.479` / `75.667`→**`73.502`** | **`1.029×` (`-2.9%`)** | `3.344`→**`1.397` (`2.394×`)** | `0.773`→**`0.366` (`2.11×`)** | `667`→`673 MiB` | **`0.00e+00`** |
| **`H2O-128 MOLOPT PBE` `8×2T`** | `BASE` → **`R5_PW`** | `76.903`→`75.067` / `76.916`→**`75.086`** | **`1.024×` (`-2.4%`)** | `3.303`→**`1.366` (`2.418×`)** | `0.719`→**`0.348` (`2.07×`)** | `1,175`→**`1,169 MiB`** | `4.55e-12`* |

*\*At `8×2T`, CP2K's OpenMP grid accumulation exhibits `~10⁻¹¹ Ha` run-to-run floating-point summation variance (baseline `r1` vs `r2` itself differed by `1.18e-11 Ha`); at deterministic `16×1T`, `H2O-128 MOLOPT PBE` is bit-exact (`0.00e+00 Ha`).*

### 4.3 Hybrid vdW Follow-Up Evaluation (`CP2K_VDW_BATCH=2` Promoted to Default)

On integrated `76d37de`, `P6-C2` (`VDW=0`, `int8` vacuum-sentinel spline bins + `K=2` pairing + `B=16` X-FFT + `vdW_energy_half`) had already closed the speed gap with Region 2B (`VDW=1 B=8`, `pad24` split-complex) on `CuPc 256×256×450`: `R2B B=8` was **`9.872 s`** vs `P6-C2`'s **`9.877 s`** (`1.000×`) at `16×1T` and **`9.846 s`** vs **`9.827 s`** (`0.998×`) at `8×2T`, while costing `+306` to `+604 MiB` extra RSS!

Our lightweight **`CP2K_VDW_BATCH=2` Hybrid** (`+121/-33` LOC in `qs_dispersion_nonloc.F`, `+3` LOC in `qs_dispersion_types.F`) keeps `P6-C2`'s winning `ws_thetas_h` (`channel_outer`) layout, `int8` vacuum-sentinel `K=2` sweeps (`vdw_r2c_{fw,bw}_2ch`), and `vdW_energy_half`, and layers Region 2's **persistent workspace** (`ws_slab_a`, `ws_drho_t`, `ws_spline_bin8_t`, `ws_pbuf`, `ws_rr_h`, `ws_sbuf_h`) + **3-direction batched zero-alloc `vdw_r2c_div_hpot_opt`** (`0.945 s → 0.676 s`, `1.40×`) on top:
- **`16×1T`**: `vdW` drops **`9.877 s → 9.279 s` (`1.064×` over BOTH `P6-C2` and `B=8`)**, cutting RSS **`-209 MiB`** vs `B=8` (`1,838` vs `2,047 MiB`).
- **`8×2T`**: `vdW` drops **`9.827 s → 9.053 s` (`1.086×` over `P6-C2`, `1.088×` over `B=8`)**, cutting RSS **`-410 MiB`** vs `B=8` (`3,414` vs `3,824 MiB`), pushing total `CuPc 8×2T` speedup to **`1.280×` (`-21.9%`)**!
- **Evidence-Driven Decision**: Promoted `CP2K_VDW_BATCH=2` to the default in `cp2k_mlir_vdw_get_batch()` (while keeping `B=8/4/1` selectable via `CP2K_VDW_BATCH`).

---

## 5. Eight-Metric Scorecard (Regions 1 → 2A+2B → 3 → 4 → 5)

| Metric | Region 1 (`vdW_E`) | Region 2A+2B (vdW Module) | Region 3 (GPW XC GGA) | Region 4 (Grid Col/Int) | **Region 5 (Distributed FFT/PW + Hybrid vdW)** |
|---|---|---|---|---|---|
| **1. End-to-end speedup** | `vdW_E`: `1.39×`; CP2K `~1.01×` | `vdW`: `1.278×` vs pre-`P6-C2`; CP2K `1.058×` | **PBE UKS `16×1T`**: CP2K `1.072×`, XC `1.758×` | **`H2O-128 MOLOPT 16×1T / 8×2T`**: CP2K `1.150×` / `1.181×`, Grid `1.325×` / `1.324×` | **`CuPc 256×256×450 16×1T / 8×2T`**: **CP2K `1.237×` / `1.248×` (`-19.2%` / `-19.9%`)** pure R5, **`1.243×` / `1.280×` (`-19.5%` / `-21.9%`)** w/ Hybrid vdW; `PW_pipe` **`1.694×` / `1.705×`**<br>**`H2O-128 QZV3P 16×1T / 8×2T`**: CP2K **`1.035×` / `1.054×`**, `PW_pipe` **`2.213×` / `2.327×`**<br>**`H2O-128 MOLOPT PBE 16×1T / 8×2T`**: CP2K **`1.029×` / `1.024×`**, `PW_pipe` **`2.394×` / `2.418×`** |
| **2. New payload LOC** | `422` *(superseded)* | `689` (`gen_vdw_payloads.py`) | `477` (`gen_xc_payloads.py`) + `41` common | `847` (`gen_grid_payloads.py`, `9,474` MLIR LOC) | **`216`** (`gen_pw_payloads.py`, emitting **`234` MLIR LOC / `6` funcs**; reuses `mlir_gen_common.py`) |
| **3. New transform / pipeline LOC** | `571` *(initial)* | `0` (`100%` reuse) | `+31` (`mem_interleaved`) | `+187` (`masked_vectorization` + `cpu_masked_span`) | **`0`** (`0` custom C++ passes; `100%` reuse of `cpu_memory_bound` + `gpu_fused_compute`) |
| **4. New target-specific LOC** | `152` *(4 targets)* | `0` (`O(1)`) | `+2` (`nvidia_gpu.mlir`) | `+86` across 4 targets | **`0`** (`O(1)` across `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` `sm_80` PTX) |
| **5. Existing schedule reuse** | Baseline creation | `100%` (within vdW) | `94.6%` (`571/604`) | `68.9%` (`604/876`) | **`100.0%` (`876 / 876` LOC unchanged)**; **`52/52` matrix PASS** (`13 payloads × 4 targets`) |
| **6. Intermediate buffer / traffic elimination** | Eliminates `K[20,20]`, `U[4,20]` | Eliminates `20×` alloc/free + pack/unpack | Eliminates `3` grids (`-42 MB/rank`) | Eliminates `alpha` (`O(l⁹)→O(l⁷)`), `cxy` zeroing, `2×` grid-load | **Eliminates**: full `c3d` inflation on `r3d↔c1d`, `2×` MPI bytes & X-FFT rays on real FFTs (`MPI_Alltoallv` **`1.20×` CuPc / `2.11×` H2O-128**), `pw_gather_p`/`pw_scatter_p` (`2.26 s → 0.000 s`), XC `tmp_c`/`tmp_g` + 2 extra passes; Hybrid vdW saves **`-209` to `-410 MiB` RSS** vs `B=8` |
| **7. Development time & host glue** | ~1 session (`~350` LOC) | Multi-stage (`~2,820` LOC) | ~2.5 h (`938` C+F LOC) | ~3.5 h (`451` C + `56` C `src/`) | **~1 session**: **`3,206` modern C17 LOC** (`cp2k_mlir_pw.{h,c}`) + **`+972/-20` guarded `src/` LOC** (PW/FFT + RS↔PW + `pw_copy_kernels.c`) + **`+124/-33` LOC** Hybrid vdW (`0` warnings when `MLIR_PILOT=OFF`) |
| **8. Numerical regression** | `<1e-13` | `max\|ΔF\| ≤ 7.4e-14` | `164/164` regtests; `\|ΔF\| ≤ 2.6e-14` | `13/13` `grid_unittest`; `\|ΔF\| ≤ 4.46e-14` | **Zero regression**: `17/17` ASan+UBSan PASS (`≤ 9.9e-17` rel FFT, `0` leaks); `10/10` regtests PASS; production `16×1T` **`\|ΔE\| = 0.00e+00`** (`H2O-128 MOLOPT`) / **`5.68e-14 Ha`** (`CuPc R5`), **`max\|ΔF\| ≤ 3.29e-14 Ha/Bohr`** (`CuPc-small`, `H2O-32`, `ch4-ch4`) |

---

## 6. Architectural Takeaways & Honest Limitations

1. **Combining Algorithmic Math, Modern C17 Systems Tuning, and MLIR Schedule Reuse**: The `1.70×–2.42×` speedup on CP2K's entire distributed FFT/PW pipeline (`-19.2%` to `-21.9%` total CP2K wall time on production `CuPc 256×256×450`, and `-2.4%` to `-5.2%` on `H2O-128` where FFT is only `4%–7%` of runtime) came from synergy across layers: exact half-Z Hermitian math (halving MPI bytes and X-FFTs), cache-local `2×1D` padded plane FFTs + L2-tiled pack/unpack in C17, fused ray-space XC derivatives calling `100%`-reused MLIR AOT kernels (`0` spills, `90%–96%` ZMM), and zero-copy persistent workspaces.
2. **Honest Finding on `RS↔PW` (`transfer_rs2pw_300` / `transfer_pw2rs_300`)**: On `CuPc 256×256×450`, `rs2pw + pw2rs` moved modestly (`2.408 → 2.385 s` at `16×1T`, flat at `1.38–1.40 s` at `8×2T`), because once `rs2pw_buf_scratch` removes repeated `ALLOCATE/DEALLOCATE` churn, remaining time is bound by `MPI_Alltoallv` halo exchange (`16` ranks) and non-contiguous 3D halo volume (`300` calls). Further RS↔PW gains would require changing the distributed real-space halo decomposition itself (explicitly out of scope).
3. **Current Boundaries**: `PW_GRID` ray-space XC hooks target orthorhombic `NS-FULLSPACE` / `HALFSPACE` paired grids; non-orthorhombic cells, `ALLTOALL_SGL`, `FFTW3`-disabled builds, and unpaired `ref_grid`-constrained grids automatically fall back to CP2K's original paths without error. All paths are runtime-togglable via `CP2K_MLIR_PW`, `CP2K_MLIR_PW_HALF`, `CP2K_MLIR_PW_RAY_XC`, `CP2K_MLIR_PW_RSPW`, and `CP2K_VDW_BATCH=1|2|4|8`.
