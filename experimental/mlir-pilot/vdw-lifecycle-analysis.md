# CP2K Non-Local vdW 模組全生命週期分析、FFT–MLIR 布局協同設計與下階段評量基準

- **Branch / Base**: `2026.2.1-mlir-pilot`（基於 `213fd76` + Pilot commit `55ddd23` / `353ff56`）
- **審計原始碼（唯讀分析，未更動正式 CP2K 程式碼）**：
  - `src/qs_dispersion_nonloc.F`（`calculate_dispersion_nonloc` `L289–971`、`vdw_r2c_plan_ensure` `L1185–1315`、`transpose_*` `L1325–1433`、`vdw_r2c_fw_1ch` `L1443–1537`、`vdw_r2c_bw_1ch` `L1557–1655`、`vdW_energy_half` `L1668–1858`、`vdw_r2c_div_hpot` `L1873–2040`、`get_q0_on_grid_vdw` `L2278–2380`、`spline_intervals[_backward]` `L2690–2742`）
  - `src/qs_dispersion_types.F`（`vdw_r2c_plan_type` `L41–57`）
  - `src/pw/fft/fftw3_lib.F`（`#include "fftw3.f03"` `L47`、`fftw3_create_guru_plan` `L790–837`、`fftw3_create_plan_1dm` `L1324–1408`、`fftw31dm` `L1450–1560`）
  - `experimental/mlir-pilot/csrc/cp2k_mlir_vdw_bridge.c`（目前 `vdW_energy_half` 的 ray pack/unpack 橋接層）
- **定量參考基準**：生產級 921-atom CuPc/ice slab（`optB86b-vdW`/`DRSLL`、`NS-FULLSPACE`、`400×360×625` = `90M` 點、32 MPI ranks × 1 OMP thread、`nqs = 20`、`nx_loc = 12–13`（均 `12.5`）、`np = 2.8125M` 點/rank、`nz_h = 313`、`nray_tot = 112,680`、`nray_loc = 3,521`、`nray_alloc = 3,524`、`pitch_loc ≈ 3,528`；`ileqm comput18` 9 KS builds 實測 `calculate_dispersion_nonloc = 35.88 s`，佔總時間 `22.3%`）。

---

## 1. 整個 VDW 模組資料流、時間占比與記憶體生命週期總覽

### 1.1 生產快速路徑（`use_r2c == .TRUE.`，`DRSLL`/`LMKLL` 正交 `NS-FULLSPACE`）端對端資料流

```mermaid
flowchart TD
    IN["Inputs: rho_r(nx_loc,ny,nz) [22.5 MB/spin]<br/>drho_tot(np,3) [67.5 MB, MOVE_ALLOC from XC]"]
    T0["Stage 1: Transpose xyz->zyx (L437-451)<br/>alloc rho_t (22.5 MB), drho_t (67.5 MB); free drho"]
    Q0["Stage 2: get_q0_on_grid_vdw (L497-508)<br/>alloc q0_t, dq0_drho_t, dq0_dgradrho_t (67.5 MB)<br/>(Note: dq0_* sit idle until Stage 6!)"]
    SB1["Stage 3: spline_intervals (L511-517)<br/>alloc spline_bin_t (11.25 MB, int4)"]
    FW["Stage 4: 20x vdw_r2c_fw_1ch (L520-538)<br/>alloc rr_h (22.5 MB), sbuf_h (22.5 MB),<br/>thetas_h (451.1 MB), pbuf (3.6 MB/th)<br/>Per ch: spline_theta -> 2D R2C -> pack rr_h<br/>-> MPI_Alltoallv (20x) -> 1D X-FFT -> thetas_h(:,:,i)<br/>free rho_t (L538)"]
    CON["Stage 5: vdW_energy_half (L540-542)<br/>[MLIR Pilot Region 1]<br/>C bridge pack -> pair_in (124 KiB/th) -> MLIR fused<br/>-> pair_out -> unpack -> thetas_h(:,:,1:20)<br/>+ para_env%sum(Ec_nl)"]
    SB2["Stage 6a: alloc potential_t, hpot_t (45 MB)<br/>spline_intervals_backward (L548-563)<br/>overwrite spline_bin_t + zero pot/hpot"]
    BW["Stage 6b: 20x vdw_r2c_bw_1ch (L564-572)<br/>Per ch: 1D X-IFFT -> MPI_Alltoallv (20x) -> unpack<br/>-> 2D C2R -> accum_pot (reads 6 arrays 20x!)<br/>free thetas_h (L570), q0_t, dq0_*, spline_bin_t (L572)"]
    DIV["Stage 7: vdw_r2c_div_hpot (L575-577)<br/>alloc div_h, tmp_h (45.1 MB)<br/>3x (hpot*drho -> 2D R2C -> Alltoallv -> 1D FFT -> -i*g)<br/>-> 1x (1D IFFT -> Alltoallv -> 2D C2R -> potential_t +=)<br/>free div_h, tmp_h, hpot_t, drho_t"]
    OUT["Stage 8: transpose_zyx_add_to_xyz (L580-600)<br/>vxc_rho(1:nspin) += potential_t<br/>free potential_t, pbuf, rr_h, sbuf_h"]

    IN --> T0 --> Q0 --> SB1 --> FW --> CON --> SB2 --> BW --> DIV --> OUT
```

> **非 R2C 後備路徑（`use_r2c == .FALSE.`，`L614–971`，適用於 `RVV10`、非正交晶胞或解析 `virial`）差異摘要**：
> - `stream_thetas == .FALSE.`（`RVV10` 或 `virial`）會在實空間完整 materialize `thetas(np, nqs)`（`450 MB/rank`）再逐 channel 複製到 `tmp_r` 做全譜 3D FFT。
> - `thetas_g(1:nqs)` 為全譜複數場（`~900 MB/rank`，為半譜 `thetas_h` 的 `2×`），透過 `pw_pool` 借還。
> - 以下生命週期與優化分析以生產主力 `use_r2c` 路徑為核心，同時標出對 `RVV10`/非 R2C 路徑的適用性。

### 1.2 實測耗時拆解與記憶體配置開銷（`ileqm` 32 ranks，9 KS builds）

| 階段 | 對應子程式 | 呼叫次數 | TOTAL Max (s) | 佔 vdW 比例 | 單次 KS Build per-rank 關鍵資料量 / 瓶頸 |
|---|---|---:|---:|---:|---|
| 1–3 & 8 + 系統缺頁 | `calculate_dispersion_nonloc` SELF（含 transpose、`get_q0`、`spline_intervals[_bw]`、`mmap`/`munmap`） | 9 | `6.451 s` | `18.0%` | 每次呼叫新配置並釋放 **`~760 MB/rank`（`24.3 GB/node`）**；`get_q0` 含標量 `pow/log/exp` |
| 4 | `vdw_r2c_fw_1ch`（`spline_theta` + 2D R2C + `Alltoallv` + 1D X-FFT） | 180 (`9×20`) | `9.909 s` | `27.6%` | `q0_t/rho_t/bin` 重複讀 **20 次（`1.13 GB/rank`）**；**20 次** `MPI_Alltoallv`；`1.66 s` 在 1D X-FFT |
| **5** | **`vdW_energy_half`（MLIR Region 1）** | **9** | **`5.273 s`** | **`14.7%`** | 基線 `4.53 GB` `kernel_of_k` 已由 MLIR 消除；但現行 C bridge 仍花 **`~44%`（1T）** 時間做 `thetas_h` pack/unpack |
| 6 | `vdw_r2c_bw_1ch`（1D X-IFFT + `Alltoallv` + 2D C2R + `accum_pot`） | 180 (`9×20`) | `11.987 s` | `33.4%` | **全模組最大熱點！** `accum_pot` 重複讀寫 6 陣列 **20 次（`3.38 GB/rank`）**；**20 次** `MPI_Alltoallv`；比 `fw` 多 `2.08 s` |
| 7 | `vdw_r2c_div_hpot`（`-div(hpot * grad rho)`） | 9 | `~2.26 s` | `6.3%` | 3 方向各獨立做 2D+1D FFT 與 `Alltoallv`（4 次 `Alltoallv`），且剛釋放 `thetas_h` 立刻重配 `div_h/tmp_h` (`45.1 MB`) |
| **總計** | **`calculate_dispersion_nonloc`** | **9** | **`35.883 s`** | **`100.0%`** | 佔完整 CP2K `160.98 s` 的 **`22.3%`**；每次呼叫 **`44` 次 `MPI_Alltoallv`** + **`~4.28 GB/rank` 重複實空間掃描** |

### 1.3 活體生命週期（Live-Range）重疊圖（單次 KS Build，per-rank）

```text
Stage:          [1:Tr] [2:q0] [3:bin] [4:20x FW] [5:Energy] [6a:bwBin] [6b:20x BW] [7:divH] [8:TrOut]
rho_t    22.5M  |====================| (freed L538)
drho_t   67.5M  |========================================================================| (freed L577)
q0_t     22.5M         |=========================================================| (freed L572)
dq0_*    45.0M         |------- IDLE ACROSS ALL 20 FW + ENERGY! -------|=========| (freed L572)
bin_t    11.3M                |==================================================| (freed L572)
rr_h     22.6M                        |==================================================| (freed L599)
sbuf_h   22.6M                        |==================================================| (freed L600)
pbuf     3.6*nt                       |==================================================| (freed L598)
thetas_h 451.1M                       |==========================================| (freed L570)
pair_*   0.25*nt                                 |========| (aligned_alloc/free inside C bridge)
pot_t    22.5M                                              |====================================| (L589)
hpot_t   22.5M                                              |============================| (L577)
div/tmp  45.1M                                                                     |=====| (L2039)
--------------------------------------------------------------------------------------------------------
Peak live ≈ 691 MB/rank (22.1 GB/node) during Stage 6b.
Fresh alloc+free churn per KS build ≈ 760 MB/rank (24.3 GB/node) => 219 GB/node over 9 KS builds!
Notice disjoint pairs: (rho_t <-> potential_t), (thetas_h <-> div_h + tmp_h)!
```

---

## 2. 每個中間資料結構的生命週期與 7 項分析

### 2.1 總覽矩陣（7 項問題逐一回答）

| 資料結構（Shape / 大小@rank） | 生死行號 (`qs_dispersion_nonloc.F`) | 讀寫次數（每 KS build） | 1. 必須 materialize？ | 2. 可延遲 / 重算？ | 3. 可直接寫入下游 layout？ | 4. 可跨 SCF 重用 buffer？ | 5. 可避免 pack/unpack？ | 6. 適合多 channel 批次？ | 7. FFT↔MLIR 布局直接銜接？ |
|---|---|---|---|---|---|---|---|---|---|
| **`rho_t`** `(nz,ny,nx_loc)` `22.5 MB` | `L437` → `L538` | 寫 `1×`、讀 `21×` (`q0` `1×` + `fw` `20×`) | 若 `B<20` 須留存；**若 `B=20` 單趟融合 `Tr→q0→fw` 可消除** | 可在 `Tr` 時按 X-plane 串流，不需先存完整 3D（僅 `B=20` 時成立） | 是（`Tr` 已轉成 2D FFT 所需的 `(nz,ny)` 平面順序） | **是**（可與 `potential_t` 共享同一持久 slab，零額外 RSS） | 是（與 `q0` 融合可省 1 次 3D 寫回） | **極適合**：`B=4/8` 將 `rho_t` 重讀由 `20×` 降至 `5×/3×` | 位於 2D R2C 上游（`r_pl` 已經直接寫入 2D FFT 輸入） |
| **`drho_t`** `(nz,ny,nx_loc,3)` `67.5 MB` | `L438` → `L577` | 寫 `1×`、讀 `2×` (`q0` + `div_hpot`) | **是**（跨整個 FW/Energy/BW 存活，重算需 3 次 3D FFT 成本更高） | 否（重算代價遠高於 `67.5 MB` 留存） | **可改善**：目前 `(nz,ny,nx_loc,3)` 導致 `get_q0` 同時開 3 條 22.5 MB 流；若改 `(3,nz,ny,nx_loc)` 或於 `xc.F` 直接產出可減 TLB 壓力（但 `div_hpot` 逐 `idir` 需搭配 3 方向批次） | **是**（持久置於 `r2c_plan` 工作區） | 可與 `xc.F` 產出 `drho_tot` 整合消除 `MOVE_ALLOC` + 3 次 `transpose` | 適合在 `div_hpot` 將 `idir=1..3` 合併為 1 批次 | 不直接接 `vdW_energy_half`；下游為 `div_hpot` 的 2D R2C |
| **`q0_t`** `(nz,ny,nx_loc)` `22.5 MB` | `L497` → `L572` | 寫 `1×`、讀 `42×` (`bin` `2×` + `fw` `20×` + `bw` `20×`) | **是**（`get_q0` 含 `cbrt/log/exp` 與 12 項多項式，跨 FW/BW 重用） | 否（重算代價為 `~4.3 s` / 9 KS builds） | 是（已是 `(nz,ny,nx_loc)`，直接對齊 `fw/bw` 平面） | **是**（持久 slab） | 是（融合 `spline_intervals` 省 1 次 `22.5 MB` 讀） | **極適合**：`B=8` 將 `40×` 重讀降為 **`6×`**（省 `765 MB/rank`） | 位於 2D R2C/C2R 兩側 |
| **`dq0_drho_t` & `dq0_dgradrho_t`** 各 `(nz,ny,nx_loc)` `45.0 MB` | `L497` → `L572` | 寫 `1×`、讀 `20×`（僅在 `bw`！FW 與 Energy 期間完全閒置） | **是**（`rho_t` 於 `L538` 已釋放，且重算須重做 `pow/log/exp`） | 僅在保留 `rho_t` 且重算超越函數時可行，**不划算** | 是（已對齊 `accum_pot` 平面） | **是**（持久 slab） | 無額外 pack | **極適合**：`B=8` 將 `20×` 重讀降為 **`3×`**（省 `765 MB/rank`） | 位於 2D C2R 下游（`accum_pot` 輸入） |
| **`spline_bin_t`** `(nz,ny,nx_loc)` `11.25 MB` (`int_4`) | `L511` → `L572`（`L552` 覆寫） | 寫 `2×`、讀 `41×` (`fw` `20×` + `bw_fix` `1×` + `bw` `20×`) | **視批次大小而定**：`B=1` 須快取省 40 次二分；**若 `B=8/20` 可選消除**（5 次無分支 `vcmp` 即可重算，或留存僅讀 `6×`） | **是！** 尤其 `spline_intervals_backward` (`L552`) 可 1 行內聯至 `accum_pot` 消除整趟 `33.8 MB` 掃描 | 是（已對齊平面） | **是**（若留存則持久置於 `r2c_plan`） | 消除 `L552` 獨立掃描 pass | **極適合**：`B=8` 降 `40×`→`6×`（或直接重算 `0 MB`） | 實空間樣條查詢索引 |
| **`pbuf%r_pl` & `%c_pl`** `(nz,ny)` & `(nz_h,ny)` `3.6 MB/th` | `L524–530` → `L592–598` | 每 channel 每 X-plane 寫讀 `1×`（L2/L3 熱區） | **是**（FFTW3 2D R2C/C2R 輸入輸出介面） | 否（FFTW3 須平面緩衝） | **已做到**：`spline_theta` 直接寫 `r_pl`，`accum_pot` 直接讀 `r_pl`（消除 3D `thetas`） | **是（立即可做、零風險）**：放進 `vdw_r2c_plan_type` 跨 SCF 重用 | 在 `c_pl ↔ rr_h` 搬運段，目前仍做 per-rank `c_flat -> rr_h` 複製（`L1519`、`L1640`） | **適合**：改為 `B` 通道平面暫存（如 `B=4`: `14.4 MB/th`，或 `iz` 分塊維持 L2 駐留） | 2D FFT ↔ MPI 邊界 |
| **`rr_h` & `sbuf_h`** `send_total` & `recv_total` `45.1 MB` | `L520–521` → `L599–600` | 每 KS build 經 **44 次 `MPI_Alltoallv`**（20 FW + 20 BW + 4 div） | **是**（MPI 分布式全對全轉置通訊緩衝） | 否（MPI 通訊必須實體緩衝） | **可協同改進！** 改為 `(B, 2, pitch_loc, nx)` 即可讓 1D FFTW3 guru 直接讀寫（`is=1`） | **是**（持久置於 `r2c_plan`；`45 MB` 低 RSS 開銷） | `sbuf_h` 尾部 padding 清零 (`L1614`) 僅在 `pitch_loc > nray_loc` 發生；`rr_h` 需重排以匹配各 rank ray 分區 | **核心槓桿！** `B=4/8` 將 `40` 次 `Alltoallv` 降為 **`10/6` 次**，且是零-RFO FFT 輸出的關鍵前提 | **關鍵！** 見第 3 節：`sbuf_h(B, 2, pitch, nx)` + `fftw_plan_guru_split_dft` 直通 MLIR 布局 |
| **`thetas_h`** `(nx, nray_alloc, nqs)` `451.1 MB` | `L522` → `L570` | FW 寫 `1×`、Energy 讀+寫 `1×`、BW 讀 `1×` | **是**（20 通道須齊備才能做 `20×20` contraction `U = T K`） | 否（所有 20 通道相互耦合） | **目前否（核心痛點！）**：channel 在最外層（stride `22.5 MB`），迫使 `vdW_energy_half` 做昂貴的 pack/unpack | **視節點記憶體而定**：持久留存可省 `451 MB` `mmap`/缺頁，但會佔用 `14.4 GB/node` 常駐 RSS（建議做成可配置開關） | **是！改為 `(lane, iblk, 2, nx, nray_alloc)` 即可 100% 消除 `pair_in/pair_out` pack/unpack** | **必須配合 `B=4/8` 批次**：避免單通道 `ostride=20` 的 `16×` RFO 寫放大 | **最關鍵介面（詳見第 3 節）**：FFTW3 split-guru 直接產出 MLIR 零拷貝 `memref<2x24xf64>`！ |
| **`pair_in` & `pair_out`** (`cp2k_mlir_vdw_bridge.c`) `248.8 KiB/th` | 每次 `vdW_energy_half` `aligned_alloc` / `free` | 每 ray pack `1×` + MLIR 讀寫 `1×` + unpack `1×` | **非本質必須！** 僅因 `thetas_h` channel-outer 布局而被迫存在 | 可透過第 3 節布局協同**100% 消除** | 若消除後，MLIR 直接以 in-place 讀寫 `thetas_ri` | 過渡期可改為 thread-local 靜態/持久工作區（立省 `aligned_alloc`） | **是（消除目標）**：目前佔 1T `vdW_energy_half` 耗時的 **`~44%`（`~57 ms`）** | 已在 ray 內部以 `PILOT_BATCH=16` 批次化 `l` 模態 | 消除本緩衝即實現 FFT 輸出與 MLIR 輸入的直接零拷貝對接 |
| **`potential_t` & `hpot_t`** 各 `(nz,ny,nx_loc)` `45.0 MB` | `L548` → `L589` (`pot`) / `L577` (`hpot`) | 清零 `1×`、**讀+寫 `20×`**（`bw` 累加）+ `div_hpot`/`TrOut` 讀 `1×` | **是**（跨 20 通道累加且供 `div_hpot` 與最終 `vxc_rho` 使用） | 否（須彙整全部 20 通道） | 是（已對齊 `accum_pot` 與 `div_hpot`；`potential_t` 最後 `transpose_zyx_add_to_xyz` 寫回 `vxc_rho`） | **是**（`potential_t` 可與已釋放的 `rho_t` 共享實體緩衝！） | 可免去開頭單獨清零 pass（首批次 `iblk=0` 直接 `=` 寫入而非 `+=`，省 `45 MB` 寫入 + 1 次全網格遍歷！） | **極適合**：`B=8` 將讀寫次數從 `20×` (`1.80 GB`) 降為 **`3×` (`0.27 GB`)**！ | `accum_pot` 多通道融合後的輸出目標 |
| **`div_h` & `tmp_h`** `(nx, nray_alloc)` `45.1 MB` | `L1922–1923` → `L2038–2039` | `tmp_h` 寫讀 `3×`；`div_h` 寫讀 `3×` + BW 讀 `1×` | `div_h` 須留存累加 3 方向；`tmp_h` 若以 `idir=1..3` 批次化則可保留或重用 | `tmp_h` 若直接融合進 1D FFT 輸出迴圈（按 ray 區塊）可縮減至 L2 級別 | 目前沿用 `plan_x_fw/bw` 的 `(nx, nray_alloc)` | **是！且生命週期與 `thetas_h` 完全互斥**（`thetas_h` 剛在 `L570` 釋放！），直接複用 `thetas_h` 前 2 channel 零配置！ | 無額外 pack | 適合將 `idir = 1..3` 打包為 1 次 `Alltoallv`（省 2 次全域通訊同步） | 若 `vdw_r2c_div_hpot` G-space `-i*g` 累加改由 MLIR 處理，可直接複用 `cpu_memory_bound` |
| **靜態核心表 `kernel`, `d2phi_dk2`** `(20,20,0:1024)` `6.56 MB` | 初始化時一次配置，常駐 `dispersion_env` | 每次 `vdW_energy_half` 隨機查詢 `~708k` 次（常駐 L3） | **是**（唯讀查詢表） | 否 | 若採用 `B=8` 零剝離布局（`nqs_pad=24`），可在初始化時建立一次 `24×24` 零填充視圖（`9.4 MB`），讓 MLIR 零遮罩全寬載入 | **已是常駐唯讀** | **無** | 原生共享於所有 ray / mode | **直接作為 MLIR 只讀輸入 `memref`** |

### 2.2 四個最常被忽略的系統級浪費（實碼審計發現）

1. **「20 通道單步迴圈」造成的 `4.28 GB/rank` 重複實空間 DRAM 流量與 `40×` 樣條多項式重算**：
   - 在 `vdw_r2c_fw_1ch`（`L1509`）與 `vdw_r2c_bw_1ch`（`L1643`）中，每個 `channel = 1..20` 都重頭掃描整塊 3D 實空間陣列並重複計算完全相同的三次樣條係數 `a, b, c, d, e, f`。
   - 單看 `vdw_r2c_bw_1ch`：每次呼叫讀 `q0_t + dq0_drho_t + dq0_dgradrho_t + spline_bin_t + potential_t + hpot_t`（`123.75 MB`）並寫 `potential_t + hpot_t`（`45.0 MB`），重複 20 次高達 **`3.375 GB/rank`（`108 GB/node`）**；加上 `fw_1ch` 的 `1.125 GB/rank`，合計 **`4.50 GB/rank`**，其中 **`4.28 GB/rank`（95%）純屬單通道循環的重複搬運**！這直接解釋了為何 `vdw_r2c_bw_1ch`（`11.99 s`）比 `vdw_r2c_fw_1ch`（`9.91 s`）慢了整整 `2.08 s`。
2. **`spline_intervals_backward`（`L552`）與 `potential_t/hpot_t = 0`（`L559–560`）的額外全網格掃描**：
   - `spline_intervals_backward` 只為了處理 `q0` 恰好落在內部節點（`q0 == x(lo+1)`，`<` vs `<=` 歷史約定差異）或 `NaN` 的極罕見點，就對 `q0_t (22.5 MB)` 與 `spline_bin_t (11.25 MB)` 執行一次獨立全網格讀寫。將 1 行判斷 `if (lo < nqs-1 && q0 >= x[lo+1]) lo++` 內聯至 `accum_pot` 首批次，即可零成本消除此 pass。
   - 同理，`potential_t` 與 `hpot_t` 在 `L559–560` 全網格清零（`45 MB` 寫入），只要首批次（`channel 1` 或 `iblk = 0`）使用直接賦值 `=` 而非累加 `+=`，即可省去此遍歷。
3. **每次 KS Build `~760 MB/rank`（`24.3 GB/node`）的 `ALLOCATE`/`fftw_alloc` 釋放與重配**：
   - `dispersion_env%r2c_plan` 本身已經跨 SCF 持久快取，但所有工作緩衝（`pbuf`, `rr_h`, `sbuf_h`, `rho_t..hpot_t`, `thetas_h`, `div_h`, `tmp_h`）都在每次呼叫 `calculate_dispersion_nonloc` 時全新配置、觸發 Linux 內核零頁缺頁（minor page fault），然後立刻 `munmap` 釋放。在 9 次 KS build 中累計 `219 GB/node` 的配置週轉（與 `ileqm` 實測 `19.97 s` sys 時間直接相關）。
   - 特別是 `div_h` / `tmp_h`（`45.1 MB`）在 `L570` 剛釋放 `thetas_h`（`451 MB`）後立刻於 `L1922–1923` 重新 `fftw_alloc`；`potential_t`（`22.5 MB`）在 `L538` 釋放 `rho_t`（`22.5 MB`）後於 `L548` 重新 `ALLOCATE`。這兩對緩衝區生命週期**完全互斥**，即使不增加任何峰值 RSS 也能立即互用。
4. **`thetas_h` 的 Channel-Outer 布局強制 `vdW_energy_half` 做 Ray Pack/Unpack**：
   - 這是決定 MLIR 區域能否突破單核心 `1.43×–1.62×` 上限、走向全管線優化的關鍵瓶頸，於下一節獨立深入分析。

---

## 3. 核心專題：FFT 輸出布局與 MLIR Contraction 輸入布局協同設計

### 3.1 現狀診斷：為何目前仍需要 C Bridge 做 Ray Pack / Unpack？

目前 CP2K 的 1D X-FFT（`vdw_r2c_plan_ensure`, `src/qs_dispersion_nonloc.F:1303–1306`）透過 `fftw3_create_plan_1dm`（`src/pw/fft/fftw3_lib.F:1374–1388`）建立轉置計畫：

- **Forward 1D X-FFT 輸入**：`sbuf_h(pitch_loc, nx)`（複數交錯，`istride = pitch_loc`, `idist = 1`）
- **Forward 1D X-FFT 輸出**：`thetas_h(nx, nray_alloc, nqs)` 的單一通道切面 `thetas_h(:, :, i)`（`ostride = 1`, `odist = nx`）
- **問題本質**：`nqs = 20` 位於最外維，相鄰通道相隔 **`nx × nray_alloc × 16 B = 22.55 MB`**！
- **被迫產生的成本**：
  - 原版 CP2K Fortran 在內層迴圈對每個 `(iray, l)` 同時從 20 個相距 `22.55 MB` 的通道抓取複數（40 條併發跨頁流 → 嚴重 dTLB thrashing）。
  - 我們的 MLIR Pilot v1 透過 `cp2k_mlir_vdw_bridge.c` (`L154–173`, `L251–271`) 改以逐通道連續讀取的方式，將整條 ray 打包進 L2 常駐的 SoA 緩衝 `pair_in[l_half][4][20]`（`124.4 KiB/th`），執行完 MLIR 後再從 `pair_out` 解包寫回 `thetas_h`。
  - **實測代價（Zen 5 單執行緒，`400×360×625` rank 切面）**：
    - 純 MLIR 計算核心（`700k` paired modes）：**`73.52 ms`**
    - 完整 `vdW_energy_half`（含 C bridge pack + unpack + 權重計算）：**`130.73 ms`**
    - **差距高達 `~57.2 ms`（佔整個區域 1T 耗時的 `43.8%`！）**，其中絕大部分消耗在 `pair_in`/`pair_out` 的 pack/unpack 與 L2 雙重讀寫。

### 3.2 關鍵硬體陷阱：為何「單純修改 `ostride = 20`（維持 1-ch-at-a-time）」會適得其反？

一個直覺但**危險**的構想是：維持外層 `DO i = 1, 20` 單通道迴圈不變，只把 `fftw_plan_guru_split_dft` 的輸出跨距改成 `ostride = 20`（直接寫入 `thetas_re(20, nx, nray_alloc)` 與 `thetas_im(20, nx, nray_alloc)`）。

**硬體 Cache-Line 實算證明這會導致災難性的 DRAM 寫放大**：
- `thetas_re`（`225.5 MB`）與 `thetas_im`（`225.5 MB`）遠大於 L3（`32 MB`）。
- 若單通道寫入 `ostride = 20` doubles = **`160 B`**（`> 64 B` cache line），每次寫入 8 B 都會觸碰一條**獨立的 64 B cache line**。
- 單一通道遍歷所有 `(ix, iray)` 共觸碰 `2 × 400 × 3,521 = 2.817M` 條 cache line = `180.3 MB`；每條 line 都觸發 **Read-For-Ownership (RFO) 讀入（`180.3 MB`）+ 髒回寫（`180.3 MB`）** = `360.5 MB/channel`。
- 20 通道合計產生 **`7.21 GB/rank` DRAM 流量**（相較現行連續寫入 `451 MB/rank` 惡化 **`16×`**！）。

> **核心結論**：要讓 FFT 輸出直接滿足 MLIR contraction 的 channel-innermost split-complex 布局，**必須將「FFT 布局協同」與「多通道批次化（Multi-Channel Batching）」一併設計**，讓每次 1D X-FFT 一次寫滿整條 64-byte cache line（或連續半條 line），徹底避免跨通道 RFO 寫放大！

### 3.3 協同設計方案比較：四種 FFT ↔ MLIR 布局量化對照

CP2K 已在 `src/pw/fft/fftw3_lib.F:47` 直接 `#include "fftw3.f03"`，原生具備 FFTW3 Guru Split-Complex 介面（`fftw_plan_guru_split_dft` / `fftw_execute_split_dft`）。特別地，FFTW3 split-DFT 透過**交換實虛指標 `(ii, ri) → (io, ro)`** 即可零成本執行精確 Backward DFT，且當 `howmany` 維度設為連續通道 `is = 1, os = 1`（FFTW3 稱為 `vrank` 向量化 multi-FFT）時，FFTW3 會原生以 SIMD 平行計算多通道 1D FFT 並以連續向量指令寫出！

下表在 `400×360×625` / 32 ranks（`nqs = 20`）下定量比較四種布局方案：

| 方案 | `thetas` 記憶體布局（由內到外） | 批次大小 `B`（批次數） | `thetas` 大小 / 額外 `rr+sbuf` RSS | 1D X-FFT 寫入行為 & RFO 放大 | `Alltoallv` 次數 (FW+BW) | 實空間 `spline+accum` DRAM 流量 | `vdW_energy_half` Pack/Unpack 與 MLIR 介面 | 綜合評價 |
|---|---|---:|---:|---|---:|---:|---|---|
| **現行基準 (Pilot v1)** | `thetas_h(nx, nray, 20)` 交錯複數 | `B=1` (`20` 批) | `451 MB` / `+0 MB` | 連續寫 `ostride=1`，無 RFO | `40` | `4.50 GB/rank` | **須 C bridge pack/unpack**（`~57 ms` 1T 成本，44% 區域時間） | 已落地基線 |
| **方案 0（反例，不推薦）** | `thetas_re/im(20, nx, nray)` 單通道寫 | `B=1` (`20` 批) | `451 MB` / `+0 MB` | **16× RFO 寫放大（`7.21 GB`！）** | `40` | `4.50 GB/rank` | 零 pack/unpack，但被 FW/BW RFO 徹底抵銷 | **否決** |
| **方案 A（零填充低記憶體）** | `thetas_ri(4, 5, 2, nx, nray)`（等同 `(20, 2, nx, nray)` 按 4 通道對齊切塊） | **`B=4`** (`5` 批：`4×5`) | **`451 MB`（0% 填充）** / **`+135 MB/rank`** (`+4.3 GB/node`) | 每批寫 32 B（半 cache line）；若採 `2` 通道交錯成 64 B 或以 L1 小磚暫存則 0 RFO | **`10`** (`4×` 降) | **`1.13 GB/rank`** (**省 `3.38 GB`**) | **零 pack/unpack！** `&thetas_ri(0,0,0,ix,iray)` 直接即為連續 `Re[0..19], Im[0..19]` (`memref<2x20xf64>`)，保留 `8+8+4` 排程 | **低 RSS 節點首選**（64–128 GB 節點） |
| **方案 B（ZMM 對齊推薦）** | `thetas_ri(8, 3, 2, nx, nray)`（即 `(24, 2, nx, nray)`，末 4 通道補零） | **`B=8`** (`3` 批：`8+8+4`) | `541 MB` (`+20%` 填充) / `+316 MB/rank` (`+10.1 GB/node`) | **100% 滿 64-byte cache line 寫入（`is=1, os=1`，`vrank=8` 原生 AVX-512 8-wide 1D FFT）！** 前兩批 0 RFO | **`6`** (`6.7×` 降) | **`0.68 GB/rank`** (**省 `3.83 GB`**) | **零 pack/unpack + 零剝離（`24 = 3×8 = 6×4`）！** 直接傳 2 個 64B 對齊指標 `&thetas_ri(..., l, iray)` 與 `(..., nx-l, iray)` 給 MLIR **in-place 覆寫** | **效能最優推薦**（256+ GB 節點 / AVX-512 & AVX2 皆零剝離） |
| **方案 C（全通道單批）** | `thetas_ri(20, 2, nx, nray)` | `B=20` (`1` 批) | `451 MB` / `+857 MB/rank` (`+27.4 GB/node`) | 一次完整連續寫入，0 RFO；甚至可**完全消除 `rho_t`**（`Tr→q0→fw` 單趟） | **`2`** (`20×` 降) | **`0.225 GB/rank`** (**省 `4.28 GB`**) | 零 pack/unpack，但 `rr_h+sbuf_h` 額外耗 `902 MB/rank` | 僅適合超大記憶體節點（≥512 GB/node） |

### 3.4 推薦架構（方案 B / 方案 A）的精確 FFTW3 ↔ MLIR 零拷貝對接細節

以**方案 B（`B=8`, `nqs_pad=24`, `thetas_ri(8, 3, 2, nx, nray_alloc)`）**為例，資料從 `rr_h` 到 `vdW_energy_half` 再到 `vdw_r2c_bw` 的完整零拷貝流動如下（方案 A 僅將 `(8, 3)` 改為 `(4, 5)`、無需填充）：

1. **實空間多通道融合 (`vdw_spline_theta_plane_b8`)**：
   - 每個 X-plane `ix` 只讀 `q0_t(:, :, ix)`, `rho_t(:, :, ix)`, `spline_bin_t(:, :, ix)` **1 次**（計算 `a, b, c, d` 1 次），一次產出 `B = 8` 個通道平面（`r_pl(nz, ny, 8)`），執行 8 次 2D R2C FFT 並打包進 split-complex `rr_h(B, 2, pitch_h(ip), nx_loc)`。
2. **批次 `MPI_Alltoallv`**：
   - 單次 `MPI_Alltoallv` 直接將 `rr_h` 轉置為 `sbuf_h(B, 2, pitch_loc, nx)`（複數實虛分開，且 `B=8` 通道位於最內層連續 64 B！）。
3. **FFTW3 Guru Split-DFT 直寫 MLIR 布局（零中介轉置緩衝）**：
   - 對每條 ray `iray`（由 OpenMP 執行緒切分外層 `iray` 迴圈，確保 `hm_rank = 1` 以同時相容原生 FFTW3 與 Intel MKL FFTW3 wrapper！）：
     - 輸入：`ri = &sbuf_h(0, 0, iray, 0)`, `ii = &sbuf_h(0, 1, iray, 0)`
     - 輸出：`ro = &thetas_ri(0, iblk, 0, 0, iray)`, `io = &thetas_ri(0, iblk, 1, 0, iray)`
     - 1D FFT 維度：`dims[0] = {n = nx, is = 2 * B * pitch_loc, os = 48}`（單位為 `double`；`48 = 2 × 24`）
     - 向量化批次維度：`howmany[0] = {n = B_cur, is = 1, os = 1}`（`B_cur = 8, 8, 4`）
     - **Forward** 呼叫 `fftw_execute_split_dft(plan_fw, ri, ii, ro, io)`；**Backward** 呼叫同一介面但交換實虛指標 `fftw_execute_split_dft(plan_bw, io, ro, ii, ri)`！
4. **MLIR `vdW_energy_half` v2 零拷貝、原地更新（In-Place）執行**：
   - 對於任意 `(iray, l)`（`l = 1..l_half`），`thetas_ri` 中：
     - `T1 = &thetas_ri(0, 0, 0, l, iray)` 已經是 **64B 對齊、連續的 `memref<2x24xf64>`**（`Re[0..23]` 緊接 `Im[0..23]`，`384 B`）！
     - `T2 = &thetas_ri(0, 0, 0, nx-l, iray)` 也是連續 `memref<2x24xf64>`（`384 B`）！
   - MLIR payload 改接收兩個獨立 `memref<2x24xf64>` 指標（`T1`, `T2`），在內層迴圈將 `T1`/`T2` 載入暫存器後，**直接把 `U1 = inv_N * (T1 K)` 覆寫回 `T1`、把 `U2 = inv_N * (T2 K)` 覆寫回 `T2`**（`l` 與 `nx-l` 嚴格互斥，零別名衝突，**零 `pair_in` / `pair_out` 緩衝**！）。
   - 記憶體存取型態由原 CP2K 的「40 條相距 22.5 MB 隨機跨頁流」降維為每執行緒僅 **2 條連續硬體可預取流**（`l` 遞增掃描 `76 KB`、`nx-l` 遞減掃描 `76 KB`）！
   - **效能上限誠實預估（Roofline）**：
     - **1T / 4T（常見 MPI 密集部署，如 `4×1`, `4×2`, `ileqm 32×1`）**：消除 `~57 ms` 的 pack/unpack 後，`vdW_energy_half` 1T 時間預估由 `130.7 ms` 降至 **`~78–85 ms`**（相較原 CP2K `187.2 ms` 達 **`~2.2×–2.4×`**！）。
     - **8T（單節點 DDR5 頻寬飽和區）**：由於 `thetas_ri` 本身仍必須從 DRAM 讀取 1 次並回寫 1 次（方案 A `902 MB` / 方案 B `1,082 MB`），在 `45 GB/s` 雙通道 DDR5 下物理頻寬地板仍為 `~20–24 ms`，因此 8T 下主要收益來自實空間 `fw/bw` 省下的 **`3.4–3.8 GB/rank`** DRAM 流量與 `Alltoallv` 次數縮減，而非 `vdW_energy_half` 單點！
5. **相容性與退回保障（工程護欄）**：
   - 在 `vdw_r2c_plan_ensure` 建立 `fftw_plan_guru_split_dft` 後必須檢查 `C_ASSOCIATED(plan)`（特別針對 Intel MKL FFTW3 wrapper）；若不支援或系統記憶體受限，自動退回現行 `B=1` 路徑（`vdW_energy_half` v1 C bridge），完全不破壞既有正確性與可移植性。

---

## 4. 下一階段成功標準（8 指標計分卡）與後續 CP2K 接入路線圖

### 4.1 下一階段標準計分卡（每完成一個新 MLIR Region 強制填寫）

以下 8 項指標將作為本分支後續每個 MLIR 計算區域的標準驗收與比較基準；**Region 1（`vdW_energy_half`）** 以已實測提交的數據預填作為基線對照：

| 指標 | 意義 | Region 1：`vdW_energy_half` (Pilot v1 / `55ddd23` + `353ff56`) | **Region 2A（已完成）**：`vdw_spline_batch` + `vdw_accum_batch` + 持久工作區/批次 MPI | **Region 2B（已完成）**：`vdW_energy_half` v2 + Ray-Tiled Unit-Stride FFTW3 原地零拷貝 | Region 3（規劃）：`xc_postprocess` |
|---|---|---|---|---|---|
| **End-to-end speedup** | 實際科學計算收益（區分 region / 模組 / 完整 CP2K） | Region **`1.62×` avg / `1.58×` max** (4×1T)、`1.35×` (4×2T)；`calculate_dispersion_nonloc` **`1.077×`**；Full CP2K **`1.022×`**（符合 Amdahl） | `BW_max` **`1.25–1.31×`**、`div_h` **`1.37–1.45×`**；`calculate_dispersion_nonloc` **`1.27–1.31×`**（`4×1T/2T/4T`, `16×1T`）；Full CP2K **`1.08–1.10×`**（`-1.65 to -3.43 s`） | `vdW_energy_half` **`2.00–2.27×`** (`4×1T`)；疊加 2A 後 `4×1T` 達 **`1.29×` quiet / `1.48×` med**、生產 `8×2T` 達 **`1.33×`**（`-4.97 s` CP2K）；16 核 DDR5 飽和下受 `+20%` `NQS_PAD=24` 流量影響與 `CP2_b8` 互見勝負（詳見 [region2-report.md](region2-report.md)） | 待實測（驗證跨模組收益） |
| **新增 payload LOC** | 數學實現成本（總行 / 純碼） | Pilot v1 完整 6 函式：`422 / 348` LOC；Schedule Library 精簡版 `vdw_energy.mlir`：`131 / 112` LOC | **`2,153` LOC**（`vdw_spline_batch.mlir` `585` + `vdw_accum_batch.mlir` `1,568`，展開 4/8 通道與 `_first/_add` 變體；含 1D `tensor.extract` 間接 `vgatherdpd` 與折疊 `spline_intervals_backward`） | **`720` LOC**（`vdw_energy_inplace.mlir`：涵蓋 `pad20`/`pad24` × `inplace`/`eo` × `b2`/`b1`；不含 C bridge `1,005` LOC 與 Fortran `+1,413/-40` LOC） | 待實測（`xc_postprocess` 概念 payload 僅 `39 / 29` LOC） |
| **新增 transform LOC** | Compiler infrastructure 成本 | 初始一次性建立共用 `transforms/` **`355`** LOC + `pipelines/` **`58`** LOC（**0** 自寫 C++ Pass） | **`0` LOC**（`cpu_memory_bound` 與 `gpu_fused_compute` 原封不動支援 `tensor.extract` gather + 條件分支 + 雙輸出！） | **`+8` net LOC**（`register_tiling.mlir` `+10/-2` 跳過無內迴圈 driver、`buffer_elimination.sh` 1 行調升 stack-promotion 上限至 rank-2/2048B；**0** 自寫 C++ Pass） | 待實測（預估 `0` LOC） |
| **新增 target-specific LOC** | 硬體特化成本 | 4 目標合計 `152` LOC（`x86_avx512` `35`、`x86_avx2` `33`、`arm_sve` `33`、`nvidia_gpu` `51`） | **`0` LOC**（4 目標含 `sm_80` PTX 全數零改動編譯通過） | **`0` LOC**（4 目標含 `sm_80` PTX 全數零改動編譯通過；`28/28` PASS） | 待實測（預估 `0` LOC） |
| **Existing schedule reuse** | 優化策略重用程度 | 基線建構期（於已測 2 類模式 / 4 個概念 payload 內重用率 100%） | **`100%`**（真實含 gather + 條件分支之 CP2K 算子 100% 重用既有排程） | **`~98.5%`**（全庫 7 payload × 4 target = `28/28` PASS，僅 `+8` net LOC） | 待實測（真實檢驗跨模組重用率） |
| **Intermediate buffer elimination** | 資料流改善程度 | 消除 `kernel_of_k(20,20)`（**`4.53 GB/call`**）與 `u1/u2`（**`0.91 GB/call`**）；0 `memref.alloc`；但 C bridge 仍殘留 `pair_in/pair_out`（`249 KiB/th`） | 消除 `spline_intervals_backward` (`11–18 MB`)、`pot/hpot` 清零 (`45–70 MB`)、per-SCF heap/page-fault、`div_h/tmp_h` 獨立配置；Cachegrind 實測 **`-51.9%` L1D misses**、**`5.5×` 更少 `Alltoallv`** | 100% 消除 `pair_in`/`pair_out` ray pack/unpack（Cachegrind 實測 **`-63.1%` 寫入次數**、`-27.6%` D1 misses for `pad20`）；`0` `memref.alloc` / `0` `malloc`；放棄 `guru_split_dft`（`241 ms`）改用 unit-stride C2C + NT-store（`110 ms`） | 預期消除 `xc.F` `WORKSHARE` `22.5 MB` 暫存與 6 趟 `drho` 讀寫 |
| **Development time** | 實際開發效率 | 含 Phase 0–5 全鏈路、C ABI、測試與排程庫 PoC 共計 ~1.5 工作日 | ~0.5 工作日（含持久工作區、實空間多通道 MLIR 與批次 MPI） | ~0.75 工作日（含 FFTW 實測修訂、原地合法性、4 輪數據驅動改進與 5 拓撲基準） | 待記錄 |
| **Numerical regression** | 科學計算可靠性（不放寬容差） | `26/26` vdW regtests PASS、`10/10` 單測 `rel_dE ≤ 2.5e-15`；端對端 `\|ΔE_tot\| = 4.26e-13 Ha`, `max\|ΔF\| = 1.78e-14 Ha/bohr` | **`120/120` `cp2k-dev test vdw --level verify`**（`2×1T/1×2T/2×2T/4×1T`）+ **`43/43` `cp2k-dev check`**；`\|ΔE_tot\| ≤ 1.08e-12 Ha`, `max\|ΔF\| ≤ 7.42e-14 Ha/bohr` | **`234/234` 全 9-checkpoint regtests PASS** + ASan/UBSan 4T 合法性測試 PASS；`\|ΔE_tot\| ≤ 1.08e-12 Ha`, `max\|ΔF\| ≤ 2.53e-14 Ha/bohr` | 目標：全部 XC regtests PASS |

> **實測修訂附註（見 [region2-report.md](region2-report.md)）**：第 3 節原先規劃的 `fftw_plan_guru_split_dft` 經實機基準測試證實為 `241.5 ms`（較 CP2K 原生 C2C `104.95 ms` 慢 `2.3×`），已依實證改用 **Ray-Tiled L2-Hot 標準 Unit-Stride C2C `fftw_plan_many_dft` + 4×4 SIMD Deinterleave + 64B 對齊 NT-Store**（`110.7 ms`，100% 相容原生 FFTW3 與 Intel MKL）。

### 4.2 推薦的下一步實作順序（兼顧「端對端科學計算收益」與「驗證 Schedule Library 泛化性」）

1. **優先項 1 — 低風險前置清理（零演算法更動，鋪路用）**：
   - 將 `pbuf`、`rr_h`、`sbuf_h`、實空間工作陣列（且共享 `rho_t ↔ potential_t`）移入 `dispersion_env%r2c_plan` 持久工作區，並讓 `vdw_r2c_div_hpot` 的 `div_h`/`tmp_h` 複用 `thetas_h` 緩衝（或持久工作區）。預期直接削去大量 `mmap`/`munmap` 系統缺頁時間。
2. **優先項 2 — Region 2A + 2B 聯動（VDW 全管線 `B=4` 或 `B=8` 批次化 + FFTW3 Split-Complex 零拷貝布局協同）**：
   - 同時打擊 `calculate_dispersion_nonloc` 裡最大的三個瓶頸：`vdw_r2c_bw`（`33.4%`）、`vdw_r2c_fw`（`27.6%`）與 `vdW_energy_half`（`14.7%`，消除其 44% pack/unpack）。
   - 更重要的是，將真實的 `vdw_spline_theta_b{4,8}` / `vdw_accum_pot_b{4,8}`（含間接查表 `spline_bin`、飽和條件分支、雙輸出累加）接入 MLIR，能**嚴格檢驗 `schedule-library` 面對非純元素型算子時的真實重用極限**，避免停留在理想化的概念 payload 上。
3. **優先項 3 — Region 3（跨模組真實 CP2K 區域：`xc.F` 後處理鏈或 `vdw_r2c_div_hpot` G-space 迴圈）**：
   - 驗證 `cpu_memory_bound` 在完全不同 CP2K 模組上的實際端對端加速、新增 LOC 與排程重用率。
4. **優先項 4 — Region 4（`RVV10` `nqs=10` 或 `vdW_energy` 通用全譜收縮）**：
   - 驗證 `small_contraction` 跨不同泛函家族與維度（`nqs=10` vs `20`）的真實泛化能力。
