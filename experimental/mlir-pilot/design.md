# CP2K MLIR Pilot — Phase 2: Optimization Island Design (`vdW_energy_half`)

- **Selected Region**: `vdW_energy_half` (`src/qs_dispersion_nonloc.F:1640-1790`) + `interpolate_kernel` (`:2870-2926`) + `cp2k_vdw_matvec_b2/b1` (`src/qs_dispersion_nonloc_kernels.c:41-363`)
- **Calling Site**: `calculate_dispersion_nonloc` (`src/qs_dispersion_nonloc.F:512`), invoked on every Quickstep KS matrix build for orthorhombic `NS-FULLSPACE` distributed non-local vdW-DF (`DRSLL` / `LMKLL`) calculations.
- **Scope Guard**: Applies only when `nqs == 20` (the standard `vdW_kernel_table.dat` table size for DRSLL/LMKLL), `nr_points >= 1`, `nray_loc > 0`, and `CP2K_USE_MLIR_PILOT=ON` (with runtime kill-switch `CP2K_MLIR_VDW=0`). All other cases fall back verbatim to the original Fortran implementation.

---

## 1. Original Execution Graph, Data Flow, and MPI Boundary

```mermaid
flowchart TD
    Pre["Upstream (Opaque, Unchanged):<br/>20x vdw_r2c_fw_1ch (2D R2C FFTW + MPI_Alltoallv + 1D X-FFT)"]
    Pre --> Entry["Entry: vdW_energy_half<br/>thetas_h(nx, nray_alloc, 20), kernel(20,20,0:nr), d2phi_dk2(20,20,0:nr)"]

    subgraph Island["Optimization Island (100% Rank-Local, Zero MPI, OpenMP over iray)"]
        direction TB
        RayLoop["For each ray iray = 1..nray_loc (OpenMP parallel, reduction(+:e_acc))"]
        RayLoop --> ModeLoop["For l = 0, l = 1..(nx-1)/2 (paired +l/-l), and even-nx l = nx/2"]
        ModeLoop --> Op1["Op 1: interpolate_kernel (Fortran scalar/SSE2)<br/>Writes 3.2 KB intermediate kernel_of_k(20,20)"]
        ModeLoop --> Op2["Op 2: Gather thetas_h(ix1/ix2, iray, 1:20)<br/>40 multi-MB strided streams -> t1_re/im, t2_re/im"]
        Op1 --> Op3["Op 3: cp2k_vdw_matvec_b2/b1 (C AVX-512/AVX2)<br/>Reads kernel_of_k, writes 640 B intermediates u1_re/im, u2_re/im"]
        Op2 --> Op3
        Op3 --> Op4["Op 4: Energy dot reduction (Fortran)<br/>e_acc += w * (u1.t1 + u2.t2) (serial vaddsd chain)"]
        Op2 --> Op4
        Op3 --> Op5["Op 5: If not energy_only: scaled scatter<br/>thetas_h(ix1/ix2, iray, 1:20) = inv_N * (u1, u2)<br/>40 multi-MB strided write streams"]
    end

    Entry --> RayLoop
    Op4 --> Final["Scale: vdW_xc_energy = e_acc * (0.5 * vol * inv_N^2)"]
    Final --> PostMPI["Downstream MPI Boundary (Unchanged):<br/>CALL para_env%sum(Ec_nl)"]
    Op5 --> PostFFT["Downstream FFT (Unchanged):<br/>20x vdw_r2c_bw_1ch (1D X-FFT + MPI_Alltoallv + 2D C2R FFTW)"]
```

### Memory & Traffic Audit (Original `213fd76`, `400×360×625` / 32 ranks)
- Per rank: `nx = 400`, `ny = 360`, `nz = 625`, `nz_h = 313`, `nray_loc = 3,521`, `l_half = 199` (+ `l=0` and `l=200` → `201` kernel evaluations/ray = **`707,721` G-shell evaluations per rank per KS build**; `6.37M` across 9 KS builds).
- **Intermediate memory traffic per rank per KS build**:
  - `kernel_of_k(20, 20)`: `3,200 B` written in `interpolate_kernel` + `3,200 B` read in `cp2k_vdw_matvec_*` = **`4.53 GB/rank`** (`145 GB/node`!) of pure intermediate traffic.
  - `t1/t2/u1/u2` scratch vectors: `1,280 B` written + `1,920 B` read ≈ **`2.26 GB/rank`**.
  - **40-stream strided `thetas_h` access**: `thetas_h(nx, nray_alloc, 20)` has channel stride `400 × 3,522 × 16 B = 22.54 MB` (`451 MB` total per rank). Every `l` gathers `ix1` and backward-striding `ix2` across 20 channels separated by `22.54 MB` (40 active streams > L1 dTLB 64 entries and hardware prefetcher streams), then scatters back across the same 40 streams.

---

## 2. Exact Mathematical & Numerical Specification

Let `nx, ny, nz` be the global grid dimensions, `nz_h = nz/2 + 1`, `ngpts = nx * ny * nz`, `inv_N = 1.0 / ngpts`, and `b2[0..2]` the squared reciprocal lattice vector lengths (`(2π * dh_inv(j,:) / npts(j))^2`).

For each local ray `iray ∈ [0, nray_loc - 1]` (0-based):
1. Global ray index `g_ray = ray_off_loc + iray` (0-based):
   - `iz_h0 = g_ray % nz_h`
   - `iy0 = g_ray / nz_h`
   - `ky = (iy0 > (ny - 1)/2) ? (iy0 - ny) : iy0`
   - `g2_yz = ky^2 * b2[1] + iz_h0^2 * b2[2]`
   - Hermitian weight: `w = (iz_h0 == 0 || ((nz % 2 == 0) && iz_h0 == nz/2)) ? 1.0 : 2.0`
2. For each `x`-shell along the ray:
   - **Single mode `l = 0`** (`ix = 0`, `g = sqrt(g2_yz)`)
   - **Paired modes `l = 1 .. (nx-1)/2`** (`ix1 = l`, `ix2 = nx - l`, `g = sqrt(l^2 * b2[0] + g2_yz)`): both `+kx` and `-kx` share identical `|g|` and therefore identical kernel matrix $K(g)$.
   - **Single Nyquist mode (when `nx` even) `l = nx/2`** (`ix = nx/2`, `g = sqrt((nx/2)^2 * b2[0] + g2_yz)`).
3. Cubic-spline kernel interpolation at `k = g` (matching `qs_dispersion_nonloc.F:2890-2924`):
   - Precondition: `k < nr_points * dk` (checked; returns non-zero status code if violated so Fortran aborts identically to `CPASSERT`).
   - `k_i = clamp(int(k / dk), 0, nr_points - 1)`.
   - Exact knot check: if `fmod(k, dk) == 0.0` (equivalently when `k == dk * k_i` or `fmod(k, dk) == 0.0`):
     `A = 1.0, B = 0.0, C = 0.0, D = 0.0`.
   - Otherwise:
     `const_dk = (dk * dk) / 6.0`
     `A = (dk * (k_i + 1.0) - k) / dk`
     `B = (k - dk * k_i) / dk`
     `C = (A^3 - A) * const_dk`
     `D = (B^3 - B) * const_dk`
   - Because `dispersion_env%kernel` and `dispersion_env%d2phi_dk2` are stored **symmetrically** for all `(q1, q2) ∈ [0, 19]^2` (`qs_dispersion_nonloc.F:206-207, 217-218`), in C/MLIR row-major indexing (`[k_i, q1, q2]`):
     $$K[q_1, q_2] = (A \cdot \Phi[k_i, q_1, q_2] + B \cdot \Phi[k_i+1, q_1, q_2]) + (C \cdot \Phi''[k_i, q_1, q_2] + D \cdot \Phi''[k_i+1, q_1, q_2])$$
4. Linear-algebra contraction, energy reduction, and optional scaled writeback:
   - Let $T \in \mathbb{R}^{B \times 20}$ where $B = 4$ for paired modes (`[t1_re, t1_im, t2_re, t2_im]`) and $B = 2$ for single modes (`[t1_re, t1_im]`):
     $$U[c, q_2] = \sum_{q_1 = 0}^{19} T[c, q_1] \cdot K[q_1, q_2]$$
     $$e_l = \sum_{c=0}^{B-1} \sum_{q_2=0}^{19} U[c, q_2] \cdot T[c, q_2], \qquad e_{\text{ray}} \mathrel{+}= w \cdot e_l$$
     $$\text{if } \neg\text{energy\_only}: \quad Y[c, q_2] = \text{inv\_N} \cdot U[c, q_2]$$
5. Final scaling (outside the ray loop, before `para_env%sum`):
   `vdW_xc_energy = e_acc * (0.5 * vol * inv_N * inv_N)`.

### Floating-Point Precision Expectations
- Every algebraic operation matches the original cubic spline + matrix-vector + dot product in IEEE-754 `f64` (no fast-math / unsafe reciprocal approximations).
- FMA contraction (`vfmadd231pd`) and SIMD lane reduction order (`vector.reduction <add>`) produce relative differences `< 1e-14` (`|ΔE| ≤ 1e-13 Ha`, well within CP2K's `1e-10 Ha` / regtest tolerances — zero tolerance weakening).

---

## 3. MLIR Architecture: Separation of Semantics and Schedule

We explicitly separate the optimization island into:

### 3.1 Semantic Payload IR (`mlir/vdw_energy_payload.mlir`)
Uses high-level `tensor`, `linalg`, `arith`, `scf`, `func` dialects with **zero manual SIMD intrinsics** and **zero explicit buffer allocations**:
- **Single-mode core tensor kernels** (`@vdw_kernel_b2_full`, `@vdw_kernel_b2_eo`, `@vdw_kernel_b1_full`, `@vdw_kernel_b1_eo`):
  1. **Op 1 (`linalg.generic` — Producer)**: Cubic-spline interpolation producing `%K : tensor<20x20xf64>`.
  2. **Op 2 (`linalg.matmul` — Consumer 1)**: Batched complex matrix-vector `%U = %T @ %K : tensor<4x20xf64>` (paired) or `tensor<2x20xf64>` (single).
  3. **Op 3 (`linalg.generic` — Consumer 2, `full` variants only)**: Scaled output `%Y = %inv_N * %U` writing into `{bufferization.writable = true}` `%Y_init`.
  4. **Op 4a/4b/4c (`linalg.generic` + two `linalg.reduce` — Consumer 3)**: Elementwise product `M = U * T`, vertical channel sum `P[q2] = sum_c M[c, q2]`, and horizontal scalar sum `E = sum_{q2} P[q2]`.
  - Splitting `full` vs `eo` entry points eliminates branches inside the inner loop and avoids dead writeback buffers when `energy_only` is true.
- **Batched paired-mode drivers** (`@vdw_batch_b2_full`, `@vdw_batch_b2_eo`):
  - Loop `scf.for %m = 0 to %n` (`1 <= n <= 16`) calling `@vdw_kernel_b2_full` / `@vdw_kernel_b2_eo` over contiguous `K_tab`/`D_tab` tables and `T_batch`/`Y_batch` chunks.
  - Running MLIR `--inline` prior to `--one-shot-bufferize` folds all `extract_slice` offsets directly into bare-pointer addressing, eliminating per-mode `call`/`vzeroupper` overhead, hoisting `vbroadcastsd inv_N` once per 16-mode batch, and maintaining **0 `memref.alloc` / 0 `malloc` / 0 `memcpy`**.

### 3.2 Optimization Schedules (`mlir/vdw_energy_schedule.mlir` & `mlir/vdw_energy_schedule_tile4.mlir`)
Driven by MLIR's **Transform Dialect** (`--transform-interpreter`), cleanly decoupled from payload semantics:
1. **`@fuse_and_tile` (Producer-Consumer & Sibling Fusion + Tiling + Peeling)**:
   - Tiles `dotred` (`[8]` in Schedule 1 / `[4]` in Schedule 2), fuses `dotcol`, `fill_p`, and `dotmul`, tiles `scale_out` (`[0, 8]` / `[0, 4]`), and sibling-fuses both consumers (`transform.loop.fuse_sibling`) into one `q2` loop.
   - Fuses `matvec`, `fill_u`, and `interp` into the `q2` loop, then tiles `matvec`'s reduction dimension `q1` by `1` and fuses `interp` into `q1` — completely eliminating `%K : tensor<20x20xf64>` and `%U : tensor<4x20xf64>` from memory.
   - Schedule 1 (AVX-512): peels `q2` (`0..16 step 8` + `16..20` tail) via `transform.loop.peel` and unrolls the 2-iteration main loop (`factor = 2`) into static `0..7`, `8..15`, and `16..19` tiles.
   - Schedule 2 (AVX2): keeps the exact `20 / 4 = 5` rolled loop with zero peeling (fitting cleanly in 16 YMM registers without spills on AVX2-only CPUs such as Zen 2).
2. **`@vectorize` (2-Stage SIMD Vectorization & Vertical/Tree Reduction Lowering)**:
   - Stage A vectorizes `interp`, `fill`, `matvec`, `scale_out`, `dotmul`, and 2D `dotcol`, lowering `matvec` via `outerproduct` and 2D `dotcol` via `lower_multi_reduction(innerparallel)` (vertical SIMD FMA with zero shuffles).
   - Stage B vectorizes 1D `dotred` and lowers it via `lower_multi_reduction(innerreduction)` → `vector.reduction <add>`, which `--convert-vector-to-llvm="reassociate-fp-reductions=true"` emits as a 3-step AVX-512 SIMD tree reduction (instead of 20 serial `vaddsd` instructions).
   - Runs `hoist_redundant_vector_transfers` + `--loop-invariant-subset-hoisting` so accumulators become pure SSA `vector<4x8xf64>` / `vector<4x4xf64>` `iter_args`.
3. **`@fuse_q1` (Single-Pass 16-Wide AVX-512 Sibling Loop Fusion, Schedule 1)**:
   - Sibling-fuses the `q2=0..7` and `q2=8..15` `q1=0..20` loops into ONE 16-wide (`2 × AVX-512 ZMM`) single-pass loop holding 8 ZMM accumulators in pure SSA registers and loading `T[0..3][q1]` once per `q1`, followed by the 4-wide AVX2 tail loop.
4. **Inlining, One-Shot Bufferization, & AOT Lowering (`scripts/build_mlir_kernels.sh`)**:
   - `--inline` → `--empty-tensor-to-alloc-tensor` → `--one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=false"` → `--drop-equivalent-buffer-results` → `--promote-buffers-to-stack` → `--buffer-deallocation-pipeline` → `--convert-bufferization-to-memref` → `--mem2reg`.
   - Lowers to LLVM dialect (`--convert-func-to-llvm="use-bare-ptr-memref-call-conv=1"`), translates via `mlir-translate --mlir-to-llvmir`, optimizes via `opt -O3 -mcpu=$MCPU`, and compiles AOT PIC object code via `llc -O3 -mcpu=$MCPU -fp-contract=fast -relocation-model=pic`.
   - Automated build-time assertions verify: **0 `memref.alloc`**, **0 `malloc`/`memcpy`/`memrefCopy`**, and **0 uninlined calls inside `@vdw_batch_*`**.

### 3.3 Ray-Tiled C ABI Bridge (`csrc/cp2k_mlir_vdw_bridge.c`)
- Keeps CP2K's native GCC OpenMP runtime (`libgomp`) for zero runtime conflict with `gfortran`/`libcp2k.so`.
- Allocates per-thread 64-byte-aligned SoA pair buffers (`pair_in[l_half][4][20]` and `pair_out[l_half][4][20]`, ~128 KB each for `nx=400`, L2-resident) **once per thread outside the `iray` loop** (0 allocations in hot loops).
- Packs one contiguous channel `thetas_h[iq, iray, 0..nx-1]` at a time (20 long contiguous 6.4 KB DRAM bursts instead of 40 concurrent multi-MB strided streams), computes exact-knot-guarded cubic-spline weights in batches of 16, invokes `@vdw_batch_b2_full` / `@vdw_batch_b2_eo` (and `@vdw_kernel_b1_*` for `l=0` and even-`nx` Nyquist), and unpacks contiguously per channel.

---

## 4. Minimal C ABI & Fortran `ISO_C_BINDING` Integration Contract

To prevent hidden array temporaries, implicit copies, or compiler ABI fragility, the Fortran↔C interface (`src/qs_dispersion_nonloc.F` under `#if defined(__MLIR_PILOT)`) verifies contiguity and bounds explicitly (`IS_CONTIGUOUS(dispersion_env%kernel)`, `IS_CONTIGUOUS(dispersion_env%d2phi_dk2)`, `SIZE(thetas_h, 1) == nx`, `SIZE(thetas_h, 2) >= nray_loc`, `SIZE(thetas_h, 3) == 20`), passes `C_LOC(dispersion_env%kernel(1, 1, 0))` and `C_LOC(dispersion_env%d2phi_dk2(1, 1, 0))` as `TYPE(C_PTR), VALUE`, and passes `CONTIGUOUS` `thetas_h` directly with zero copy (verified with `gfortran -Warray-temporaries`):

```c
// experimental/mlir-pilot/csrc/cp2k_mlir_vdw.h
int32_t cp2k_mlir_vdw_is_enabled(void); // runtime kill-switch (CP2K_MLIR_VDW=0 -> Fortran fallback)

int32_t cp2k_mlir_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
    int64_t nray_loc, int64_t nray_alloc, int64_t ray_off_loc,
    int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel,      // [nr_points+1][nqs][nqs], caller-owned read-only
    const double *d2phi_dk2,   // [nr_points+1][nqs][nqs], caller-owned read-only
    double *thetas_h_ri,       // interleaved [re,im], [nqs][nray_alloc][nx][2], caller-owned inout
    double *e_acc_out          // scalar rank-local accumulator output
);
```

- **Memory ownership & lifetime**:
  - `kernel`, `d2phi_dk2`, `thetas_h_ri` are owned by CP2K Fortran; zero copy at the Fortran↔C boundary.
  - Per-thread SoA scratch (`pair_in`, `pair_out`) is owned and freed by `cp2k_mlir_vdw_energy_half` before return.
- **Return status contract**: `0` = success; `1` or `3` = unsupported dimensions or scratch alloc failure (transparent fallback to original Fortran); `2` = `|G| >= nr_points * dk` (`CPABORT`, matching original `CPASSERT`).
- **Build isolation**: Controlled by `-DCP2K_USE_MLIR_PILOT=OFF` (default `OFF`). When `OFF`, zero MLIR files are compiled or linked and production CP2K builds are unchanged from `213fd76`.
