# CP2K MLIR Pilot — Engineering Comparison & Reusable Schedule Library Feasibility Study

- **Branch**: `2026.2.1-mlir-pilot`
- **Executable PoC**: [schedule-library/](schedule-library/) (`verify_schedule_library.sh`)
- **Raw Verification Output**: [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)

---

## 1. 手寫 C/C++ vs MLIR 實測工程比較

所有數字皆直接統計自本倉庫真實程式碼（`src/qs_dispersion_nonloc_kernels.c`、`experimental/mlir-pilot/tests/cpp_controls.cpp`、`experimental/mlir-pilot/mlir/` 與 `experimental/mlir-pilot/schedule-library/`）與實測 16 組編譯矩陣；括號內為「總行數 / 純程式碼行數（不含註解與空行）」。

> **對照組區分說明**：在 CP2K 實務中「手寫 C/C++」存在兩種形態：
> 1. **CP2K 既有手寫 SIMD C**（如 [src/qs_dispersion_nonloc_kernels.c](../../src/qs_dispersion_nonloc_kernels.c)）：以 `#if defined(__AVX512F__) / #elif defined(__AVX2__) / #else` 維護，才能跨編譯器穩定榨出峰值效能。
> 2. **可移植融合 C++（無 intrinsics）**（如 [tests/cpp_controls.cpp](tests/cpp_controls.cpp)）：程式碼精簡，但實測高度依賴編譯器啟發式——在 `clang++-20 -O3` 下比 MLIR 慢 **`1.48×`**（`108.5 ms` vs `73.5 ms`），且在 16 暫存器 AVX2（`g++ -march=znver2`）下因 `u[4][20]` 溢位產生 **`22.3×`** 更多核心寫入（`18.02M` vs `0.81M`）。

> **結論適用邊界聲明（已更新至 Region 2A + 2B 實測）**：本文初始表 1 的 16 組矩陣涵蓋 2 類模式 / 4 個概念 payload；現已於 **Region 2A + 2B** 擴充並接入 **3 個真實 CP2K 生產 payload**（`vdw_spline_batch.mlir`、`vdw_accum_batch.mlir`、`vdw_energy_inplace.mlir`，總計 **7 payload × 4 target = 28 / 28 PASS**，見 [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt) 與 [region2-report.md](region2-report.md)）。實測證實：含 `tensor.extract` 間接 `vgatherdpd`、飽和分支與雙輸出的真實實空間算子達成 **`100%` 既有排程重用（`0` 新增 transform/target LOC）**；原地覆寫收縮僅需 **`+8` net LOC**（`register_tiling.mlir` + 1 行 stack-promotion 上限）且 **`0` 新增 target/pipeline LOC**。進一步跨模組泛化（如 `xc.F` 或其他非規則歸約）仍須以 8 指標計分卡逐一實測。

| 指標 | 手寫 SIMD C（CP2K 實務基準：`qs_dispersion_nonloc_kernels.c`） | 可移植融合 C++（無 intrinsics：`cpp_controls.cpp`） | MLIR（單算子 Pilot v1） | MLIR（可重用 Schedule Library PoC） |
|---|---|---|---|---|
| **數學定義 LOC** | `matvec_b2/b1` 單純矩陣乘標量參考僅 `24 / 24` LOC；全檔 4 個算子（`matvec_b2/b1` + `spline_theta` + `accum_pot`）標量數學共 **`111 / 111`** LOC（但與 3 套 SIMD 副本重複實作） | `b2_full + b1_full` 融合核心 **`65 / 64`** LOC（另有 `117 / 106` LOC OpenMP ray driver） | `vdw_energy_payload.mlir` 含 `b2/b1 × full/eo` + 2 batch driver 共 **`422 / 348`** LOC（單一 `b2_full` 為 **`87 / 73`** LOC；語法較 C++ 冗長，約 `1.5–2×`） | `payloads/vdw_energy.mlir`（`b2_full + b2_eo`）：**`131 / 112`** LOC；新算子 `weighted_contraction` **`76 / 59`** LOC、`vdw_spline` **`67 / 53`** LOC、`xc_postprocess` **`39 / 29`** LOC |
| **硬件特化 LOC** | 僅 `matvec_b2/b1`（尚**未融合** interp/dot/scale）即需 **`286 / 261`** LOC（AVX-512 `140/127` + AVX2 `146/134`）；全檔 4 算子達 **`561 / 536`** LOC（佔全檔 **71.4%**），若融合 interp+matvec+dot+scale 估需 `~500+` LOC intrinsics | **`0`** LOC（但犧牲跨編譯器與 AVX2 暫存器控制，見上方實測退化） | AVX-512 排程 **`247 / 202`** LOC + AVX2 排程 **`183 / 153`** LOC（因針對 4 函式逐一複製，未抽共用模組） | 一次投入共用 `transforms/` **`355`** LOC + `pipelines/` **`58`** LOC；每個目標檔案僅 **`32–51`** LOC（4 目標合計 **`152`** LOC，均攤至 4 算子後每算子每目標 `< 10` LOC） |
| **新增 AVX2 backend 的成本** | **高（按算子線性膨脹 `O(N_ops)`）**：`qs_dispersion_nonloc_kernels.c` 實測 AVX2 需 **`146`** LOC（`matvec_b2/b1` 須手寫雙趟 `0..11` / `12..19` 避開 16 YMM 溢位）+ `54` LOC（`spline_theta`）+ `91` LOC（`accum_pot`）= **`291`** LOC，且每個新算子都要重寫 | `0` LOC 程式碼，但實測 `g++ -march=znver2` 發生嚴重暫存器溢位（`18.02M` writes），若要修復必須手寫分塊或 intrinsics | 新增 1 個排程檔（`183` LOC），payload 改 **`0`** 行 | **極低（在已測 2 類模式 / 4 個 payload 內為 `O(1)`，實測 `33` LOC）**：新增 `targets/x86_avx2.mlir`（`27` LOC，`tile_q2=4`）+ `x86_avx2.env`（`6` LOC），一次覆蓋全部 4 個已測 payload（4/4 PASS，`0` allocs）；新模式（如 gather/動態維度）仍需評估額外成本 |
| **新增 AVX-512 backend 的成本** | **高（`O(N_ops)`）**：`qs_dispersion_nonloc_kernels.c` 實測 AVX-512 需 **`140`** LOC（`matvec` 含 `__mmask8` 遮罩）+ `51` LOC（`spline_theta`）+ `86` LOC（`accum_pot`）= **`277`** LOC；每多一個算子須再寫一套 `_mm512_*` | `0` LOC 程式碼，但 `clang++-20` 未能將 `u[4][20]` 保留於 ZMM 暫存器，較 MLIR 慢 `1.48×` | 新增 1 個排程檔（`247` LOC），payload 改 **`0`** 行 | **極低（在已測 2 類模式 / 4 個 payload 內為 `O(1)`，實測 `35` LOC）**：新增 `targets/x86_avx512.mlir`（`29` LOC，`tile_q2=8` + peel + `fuse_pair_q1_loops`）+ `.env`（`6` LOC），一次覆蓋全部 4 個已測 payload（4/4 PASS，`0` allocs） |
| **新增 CUDA backend 的成本** | **極高（`O(N_ops)` 裝置核心 + 主機驅動）**：CP2K 現有範例 `src/pw/gpu/`（`137` LOC `.cu` 核心 + `523` LOC 主機 glue）與 `src/grid/gpu/`（`472–789` LOC/核心 + `655` LOC context）。每個算子須完整重寫 CUDA C 核心、shared memory / warp reduction 與主機配置 | 必須重寫為 `.cu`（或引入 OpenMP target / SYCL 語法並重調記憶體佈局） | 須新增 GPU 排程 + GPU lowering pipeline，並仍須撰寫 CP2K 主機端 CUDA 記憶體/stream 管理 | **裝置核心低（在已測 2 類模式 / 4 個 payload 內為 `O(1)`，實測 `51` LOC）；完整執行仍需主機端 runtime**：`targets/nvidia_gpu.mlir`（`46` LOC）+ `.env`（`5` LOC）+ `gpu_fused_compute.mlir`（`16` LOC）已實測將全部 4 個 payload 降階為真實 `sm_80` PTX（`102–318` 行，含 `fma.rn.f64`）。**但**納入 CP2K 執行仍需一次性 C/CUDA host 層（device alloc、H2D/D2H async stream、多 ray 批次化與跨執行緒 `gpu.all_reduce`） |
| **修改數學公式需要修改多少檔案** | **單算子 1 檔內須同步改 3–4 份實作**（`scalar` + `AVX-512` + `AVX2` + 若有 `.cu` 則再加 **第 2 檔**），極易因 intrinsics 手動重排導致數值漂移或僅改到單一架構 | **1 檔（1 份公式）**（若跨 CPU/GPU 則仍需 2 檔） | **1 檔（1 份公式）**：只改 `vdw_energy_payload.mlir`；`schedule` / `bridge` / Fortran 皆改 **`0`** 檔（註：若增刪輸入張量參數則同步更新 C ABI header） | **1 檔（1 份公式）**：只改對應 `payloads/<op>.mlir`；實測以完全不同公式與維度的 `weighted_contraction.mlir` 替換 `vdw_energy.mlir`，`transforms/`、`targets/`、`pipelines/` 全數改 **`0`** 檔且 4/4 目標直接編譯通過 |
| **Schedule 能否在其他算子重用** | **否（0% 重用）**：SIMD register blocking、masking 與公式交織寫死在每個函式內；即使同為 cubic spline，`spline_theta` 與 `accum_pot` 也必須完全重寫 2×2 套 intrinsics | **不適用**（沒有獨立 schedule 層；迴圈重排與分塊寫死在每個 C++ 函式體內） | **低（Pilot v1 綁定 `pilot_op="interp_b2_full"` 名稱）**：原本需按函式名複製 4 份 | **高（限定於已測 2 類模式、4 個 payload 內已驗證 100% 跨算子重用）**：同一組 `transforms/small_contraction` + `vector_reduction` + `targets/*` 未改半行即覆蓋 `vdw_energy`（`20×20` 兩消費/單消費）與 `weighted_contraction`（`16×16` 異公式）；同一組 `cpu_memory_bound` 覆蓋 `vdw_spline` 與 `xc_postprocess`。更廣泛適用性須靠接入更多真實 CP2K 計算區域實證 |

> **附註（ARM SVE 額外實測）**：為驗證跨 ISA 擴充性，我們同時實測新增 `targets/arm_sve.mlir`（`27` LOC）+ `arm_sve.env`（`6` LOC），共 **`33` LOC** 即讓全部 4 個 payload 產出真實 AArch64 SVE 指令（`ld1d { z*.d }`, `fmul/fmla z*.d, p0/m`），`0` `memref.alloc`、`0` `malloc`。

---

## 2. 可重用 Schedule Library 可行性研究與實測驗證

### 2.1 概念架構對應 Upstream MLIR 20.1.2 實作（零自建 C++ Pass）

使用者提出的 4 層分層架構（`payloads/`、`transforms/`、`targets/`、`pipelines/`）**高度可行**，且我們已驗證**完全不需要自寫任何 C++ MLIR Pass**：上游 MLIR 20.1.2 的 **Transform Dialect 模組庫機制**（`--transform-preload-library="a.mlir,b.mlir,..."`、`transform.include`、`!transform.param<i64>`、`transform.foreach`、`transform.alternatives`）即可原生實現此分層。

| 概念層 / 模組 | 實作檔案（[schedule-library/](schedule-library/)） | 封裝的 Upstream MLIR 20 原生原語 / Pass | 自寫 C++ Pass 數 |
|---|---|---|---:|
| `transforms/multi_consumer_fusion` | [multi_consumer_fusion.mlir](schedule-library/transforms/multi_consumer_fusion.mlir) (`56` LOC) | `transform.structured.tile_using_for`、`fuse_into_containing_op`、`transform.loop.fuse_sibling`、`apply_cse` | `0` |
| `transforms/producer_consumer_fusion` | [producer_consumer_fusion.mlir](schedule-library/transforms/producer_consumer_fusion.mlir) (`49` LOC) | `transform.structured.fuse_into_containing_op`、`tile_using_for [0,0,1]`、`fold_tensor_subset_ops` | `0` |
| `transforms/register_tiling` | [register_tiling.mlir](schedule-library/transforms/register_tiling.mlir) (`87` LOC) | `transform.alternatives`、`transform.loop.peel`、`transform.loop.unroll`、`transform.loop.fuse_sibling` | `0` |
| `transforms/small_contraction` | [small_contraction.mlir](schedule-library/transforms/small_contraction.mlir) (`76` LOC) | `transform.foreach` + `transform.include` 組合上述 3 模組，以泛型 `pilot.pattern` / `pilot.role` 匹配 | `0` |
| `transforms/vector_reduction` | [vector_reduction.mlir](schedule-library/transforms/vector_reduction.mlir) (`66` LOC) | `transform.structured.vectorize`、兩階段 `lower_multi_reduction`（2D `innerparallel` + 1D `innerreduction`）、`lower_contraction(outerproduct)`、`hoist_redundant_vector_transfers` | `0` |
| `transforms/buffer_elimination` | [buffer_elimination.sh](schedule-library/transforms/buffer_elimination.sh) (`21` LOC) | `--inline`、`--empty-tensor-to-alloc-tensor`、`--one-shot-bufferize`、`--drop-equivalent-buffer-results`、`--promote-buffers-to-stack`、`--buffer-deallocation-pipeline`、`--convert-bufferization-to-memref`、`--mem2reg` | `0` |
| `targets/{x86_avx512,x86_avx2,arm_sve,nvidia_gpu}` | [targets/](schedule-library/targets/) (`32–51` LOC / 目標) | `transform.param.constant` 注入 `tile_q2`、`transform.structured.tile_using_forall` + `--scf-forall-to-parallel --gpu-map-parallel-loops --convert-parallel-loops-to-gpu --gpu-kernel-outlining --convert-gpu-to-nvvm` + `llc` target flags | `0` |
| `pipelines/{cpu_compute_bound,cpu_memory_bound,gpu_fused_compute}` | [pipelines/](schedule-library/pipelines/) (`16–22` LOC / 管線) | 以 `transform.include` 串接 target 與 transform 階段 | `0` |

### 2.2 端對端 16 組合實測驗證矩陣（`4 Payloads × 4 Targets`）

透過 [verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) 實際執行全部 16 組編譯（見原始日誌 [schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)），**16 / 16 全部通過**：

| Payload（數學結構類別） | Pipeline | `x86_avx512` (`znver5`) | `x86_avx2` (`znver2`) | `arm_sve` (`aarch64 +sve`) | `nvidia_gpu` (`nvptx64 sm_80`) |
|---|---|---|---|---|---|
| **`vdw_energy.mlir`** (`20×20` 雙消費 + 單消費，`K=f(A,B,C,D), U=TK, E=ΣU⊙T, Y=αU`) | `cpu_compute_bound` / `gpu_fused_compute` | **PASS** (`0` alloc, `271` asm LOC, `64` ZMM ops) | **PASS** (`0` alloc, `144` asm LOC, `30` YMM ops) | **PASS** (`0` alloc, `210` asm LOC, `40` SVE `z*.d` ops) | **PASS** (`1` entry, `7` fp64 ops, `318` PTX LOC) |
| **`weighted_contraction.mlir`**（**異公式 + 異維度 `16×16`**，`K=damp*(AK0+BK1)+S`） | `cpu_compute_bound` / `gpu_fused_compute` | **PASS** (`0` alloc, `92` asm LOC, `32` ZMM ops) | **PASS** (`0` alloc, `74` asm LOC, `15` YMM ops) | **PASS** (`0` alloc, `110` asm LOC, `18` SVE `z*.d` ops) | **PASS** (`1` entry, `5` fp64 ops, `299` PTX LOC) |
| **`vdw_spline.mlir`**（CP2K 實空間 256 點三次樣條 `P*rho`，memory-bound） | `cpu_memory_bound` / `gpu_fused_compute` | **PASS** (`0` alloc, `53` asm LOC, `11` ZMM ops) | **PASS** (`0` alloc, `53` asm LOC, `11` YMM ops) | **PASS** (`0` alloc, `62` asm LOC, `18` SVE `z*.d` ops) | **PASS** (`1` entry, `13` fp64 ops, `170` PTX LOC) |
| **`xc_postprocess.mlir`**（CP2K Candidate A 256 點 `vxc + v_hartree`，memory-bound） | `cpu_memory_bound` / `gpu_fused_compute` | **PASS** (`0` alloc, `25` asm LOC, `2` ZMM ops) | **PASS** (`0` alloc, `25` asm LOC, `2` YMM ops) | **PASS** (`0` alloc, `32` asm LOC, `4` SVE `z*.d` ops) | **PASS** (`1` entry, `3` fp64 ops, `102` PTX LOC) |

**核心證明（限於上述兩類計算模式、四個已測 payload）**：
- 在「具 elementwise producer 與多 consumer 的小型靜態 tensor contraction」類別（`pilot.pattern = "contraction_2cons" / "contraction_1cons"`）下，已實測 `vdw_energy`（`20×20`）與 `weighted_contraction`（`16×16` 異公式）可 **100% 零修改重用**同一套 transforms、targets 與 pipelines。
- 在「靜態寬度元素型 producer-consumer 網格鏈」類別下，已實測 `vdw_spline` 與 `xc_postprocess` 可共用同一條 20 行 `cpu_memory_bound` 管線，跨 4 種硬體架構消除中間張量緩衝並產生目標向量/PTX 指令。
- **適用邊界**：上述 `O(1)` backend 成本與 `100%` 重用結論目前**僅經由這兩類模式、四個 payload 實證**；要確認其在 CP2K 內具有更廣泛的適用性（例如含間接查表 `gather`、條件分支、動態維度或非對稱張量收縮），必須透過繼續接入真實 CP2K 計算區域（詳見 [vdw-lifecycle-analysis.md](vdw-lifecycle-analysis.md) 路線圖與 8 指標計分卡）加以實測驗證。

---

## 3. 實作中暴露的真實技術邊界與工程風險（坦誠評估）

建立可重用 Schedule Library 在技術上完全可行，但在實際推進為 CP2K 長期基礎設施前，實作過程中發現以下 **5 個關鍵邊界**必須正視：

1. **介面契約（Role Attribute vs 結構比對）**：
   - 本 PoC 透過輕量角色屬性（`pilot.pattern`, `pilot.role`）解耦 payload 與 schedule，極簡且穩定；若完全不貼標籤而改用結構推斷（PDL / `transform.structured.match` 依 DAG 拓樸自動識別 producer/contraction/consumer），在多分支複雜算子上容易誤配。建議維持**顯式小型 role contract**（類似註解契約，對數學無侵入性）。
2. **跨檔 `transform.include` 的前置宣告與 Upstream Bug 風險**：
   - MLIR 20 的 `--transform-preload-library` 會先單獨驗證每個 `.mlir` 檔案，因此跨檔呼叫 `transform.include @foo` 須在呼叫檔宣告外部 signature（類似 C header）。
   - 更值得注意的是：實測過程中我們實際觸發了 **upstream MLIR 20.1.2 `SplitHandleOp::apply` 的整數下溢崩潰**（當 `overflow_result` 搭配 `fail_on_payload_too_small = false` 且實際 loop 數小於結果數時，`SmallVector` 請求 `UINT64_MAX` 容量而 abort），最後改以 `transform.alternatives` 避開。這代表 Transform Dialect 在不同 LLVM 主版本間仍有語法/行為微調成本，須鎖定支援的 LLVM 版本（例如 LLVM 20 LTS）並維護如 `verify_schedule_library.sh` 的回歸矩陣。
3. **動態形狀（`tensor<?xf64>`）與遮罩向量化**：
   - 本 PoC 驗證的是固定靜態維度（`20×20`、`16×16`、`256`），能直接用 bare-pointer C ABI 與零動態分配。若要推廣至 CP2K 任意動態 `nqs` 或任意平面大小 `n_plane`（例如 `vdw_spline_theta_plane` 含 `spline_bin` 間接查表 `gather` 與邊界條件分支），仍需結合 masked vectorization（`vector.mask`）或固定 tile + C/Fortran 尾端循環，且間接 gather（`_mm512_i32gather_pd`）需以 `vector.gather` / `tensor.extract` 明確建模，否則效能不一定勝過既有手寫 intrinsics。
4. **GPU Backend 並非「產出 PTX 就完成」**：
   - MLIR 已大幅降低**裝置核心開發與維護成本**（~51 LOC 目標檔即可為多算子生成 `sm_80` PTX），但真實 CP2K GPU 執行還包含：(a) 多 ray 批次維度外提至 `gpu.block<x>` 以填滿 SM、(b) 跨執行緒純量歸約（`gpu.all_reduce` / warp shuffle 處理 `E = Σ P[q2]`）、(c) 主機端與 CP2K 既有 `offload` / CUDA stream 記憶體池整合（避免每次 `vdW_energy_half` 做 430 MiB H2D/D2H 拷貝——實際上須與上下游 `vdw_r2c_fw/bw` 同駐 GPU 記憶體才有端對端加速）。
5. **漸進式落地建議（不重寫 CP2K）**：
   - **高 ROI 適用區**：(a) 小型 fused contraction 家族（`vdW_energy_half` `DRSLL`/`LMKLL`/`RVV10`、小型區塊 preconditioner/residual 鏈）、(b) 網格多算子 pointwise + reduction 鏈（`xc_postprocess`、`pw_derive_axpy`、無複雜分支的實空間網格鏈）。
   - **明確不適用區**：成熟外部庫（FFTW3、DBCSR、LIBXSMM、OpenBLAS/MKL、LibXC）與 MPI 通訊拓樸，應持續視為 opaque 邊界。
   - **建議演進路線**：先在 `experimental/mlir-pilot/` 維護 `schedule-library/` 並優先把第 2 個真實 CP2K 算子（如 `xc_postprocess` 或 `RVV10` `nqs=10`）接入驗證重用效益；待覆蓋 ≥3 個實際熱點與 ≥2 個目標架構（例如本機 Zen 5 AVX-512 + `sccpu` Zen 2 AVX2 / ARM 叢集）後，再評估納入 CP2K 正式 opt-in 建置系統。
