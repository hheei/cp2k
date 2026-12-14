// Real CP2K Region 2B: Zero-Pack, Provably-Legal In-Place `vdW_energy_half` v2
// Operates directly on split-complex channel-innermost `thetas_ri(NQS_PAD, 2, nx, nray_alloc)`
// produced by the co-designed ray-tiled FFTW3/MKL C2C + SIMD deinterleave pipeline.
//
// Parameter decoupling:
//   - Storage padding `NQS_PAD` is independent of batch size `B` and compute tile `tile_q2`:
//     * pad20: 0% storage padding (K: 20x20, ray stride 40 doubles = 320 B)
//     * pad24: 64B-aligned padding (K: 20x24 with cols 20..23 = 0.0 -> 0 wasted q1 FLOPs,
//              0 peeling on both AVX-512 tile_q2=8 and AVX2 tile_q2=4, ray stride 48 doubles = 384 B)
//   - Compute tile `tile_q2` (8 AVX-512, 4 AVX2/SVE, 1 GPU) is injected purely by targets/*.mlir.
//
// In-Place Legality Invariant:
//   Naive in-place writeback per q2-tile would clobber T[:, 0..tile_q2-1] before subsequent
//   q2-tiles read T[:, 0..19] in their q1=0..19 contraction loop (WAR hazard).
//   Each mode pair (l, nx-l) therefore snapshots T1 (l) and T2 (nx-l) into a stack-resident
//   read-only `T_snap` (640-768 B in L1d, 0 heap allocs) BEFORE any writeback to `ray_ri`.
//   All q2-tiles and energy reductions read exclusively from `T_snap`, while `l < nx - l`
//   guarantees T1 and T2 are strictly disjoint in `ray_ri`.

#map_2d = affine_map<(d0, d1) -> (d0, d1)>

module {

  // ===========================================================================
  // Core Contractions: NQS_PAD = 24 (K: 20x24, 0 wasted q1 FLOPs, 0 peeling!)
  // ===========================================================================
  func.func @vdw_core_b2_full_pad24(
      %K0: tensor<20x24xf64>, %K1: tensor<20x24xf64>,
      %D0: tensor<20x24xf64>, %D1: tensor<20x24xf64>,
      %T_snap: tensor<4x24xf64>,
      %Y_init: tensor<4x24xf64> {bufferization.writable = true},
      %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<4x24xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %zero = arith.constant 0.0 : f64
    %T_20 = tensor.extract_slice %T_snap[0, 0] [4, 20] [1, 1] : tensor<4x24xf64> to tensor<4x20xf64>

    %K_empty = tensor.empty() : tensor<20x24xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>)
      outs(%K_empty : tensor<20x24xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x24xf64>

    %U_empty = tensor.empty() : tensor<4x24xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<4x24xf64>) -> tensor<4x24xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_20, %K : tensor<4x20xf64>, tensor<20x24xf64>)
      outs(%U_zero : tensor<4x24xf64>) -> tensor<4x24xf64>

    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<4x24xf64>) outs(%Y_init : tensor<4x24xf64>)
      attrs = {pilot.role = "consumer_scale"} {
    ^bb0(%u: f64, %o: f64):
      %s = arith.mulf %inv_N, %u : f64
      linalg.yield %s : f64
    } -> tensor<4x24xf64>

    %M_empty = tensor.empty() : tensor<4x24xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<4x24xf64>, tensor<4x24xf64>) outs(%M_empty : tensor<4x24xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<4x24xf64>

    %P_empty = tensor.empty() : tensor<24xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<24xf64>) -> tensor<24xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<4x24xf64>) outs(%P_zero : tensor<24xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<24xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<4x24xf64>, f64
  }

  func.func @vdw_core_b2_eo_pad24(
      %K0: tensor<20x24xf64>, %K1: tensor<20x24xf64>,
      %D0: tensor<20x24xf64>, %D1: tensor<20x24xf64>,
      %T_snap: tensor<4x24xf64>,
      %A: f64, %B: f64, %C: f64, %D: f64
  ) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %zero = arith.constant 0.0 : f64
    %T_20 = tensor.extract_slice %T_snap[0, 0] [4, 20] [1, 1] : tensor<4x24xf64> to tensor<4x20xf64>

    %K_empty = tensor.empty() : tensor<20x24xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>)
      outs(%K_empty : tensor<20x24xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x24xf64>

    %U_empty = tensor.empty() : tensor<4x24xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<4x24xf64>) -> tensor<4x24xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_20, %K : tensor<4x20xf64>, tensor<20x24xf64>)
      outs(%U_zero : tensor<4x24xf64>) -> tensor<4x24xf64>

    %M_empty = tensor.empty() : tensor<4x24xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<4x24xf64>, tensor<4x24xf64>) outs(%M_empty : tensor<4x24xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<4x24xf64>

    %P_empty = tensor.empty() : tensor<24xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<24xf64>) -> tensor<24xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<4x24xf64>) outs(%P_zero : tensor<24xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<24xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %E : f64
  }

  func.func @vdw_core_b1_full_pad24(
      %K0: tensor<20x24xf64>, %K1: tensor<20x24xf64>,
      %D0: tensor<20x24xf64>, %D1: tensor<20x24xf64>,
      %T_snap: tensor<2x24xf64>,
      %Y_init: tensor<2x24xf64> {bufferization.writable = true},
      %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<2x24xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %zero = arith.constant 0.0 : f64
    %T_20 = tensor.extract_slice %T_snap[0, 0] [2, 20] [1, 1] : tensor<2x24xf64> to tensor<2x20xf64>

    %K_empty = tensor.empty() : tensor<20x24xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>)
      outs(%K_empty : tensor<20x24xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x24xf64>

    %U_empty = tensor.empty() : tensor<2x24xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<2x24xf64>) -> tensor<2x24xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_20, %K : tensor<2x20xf64>, tensor<20x24xf64>)
      outs(%U_zero : tensor<2x24xf64>) -> tensor<2x24xf64>

    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<2x24xf64>) outs(%Y_init : tensor<2x24xf64>)
      attrs = {pilot.role = "consumer_scale"} {
    ^bb0(%u: f64, %o: f64):
      %s = arith.mulf %inv_N, %u : f64
      linalg.yield %s : f64
    } -> tensor<2x24xf64>

    %M_empty = tensor.empty() : tensor<2x24xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<2x24xf64>, tensor<2x24xf64>) outs(%M_empty : tensor<2x24xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<2x24xf64>

    %P_empty = tensor.empty() : tensor<24xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<24xf64>) -> tensor<24xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<2x24xf64>) outs(%P_zero : tensor<24xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<24xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<2x24xf64>, f64
  }

  func.func @vdw_core_b1_eo_pad24(
      %K0: tensor<20x24xf64>, %K1: tensor<20x24xf64>,
      %D0: tensor<20x24xf64>, %D1: tensor<20x24xf64>,
      %T_snap: tensor<2x24xf64>,
      %A: f64, %B: f64, %C: f64, %D: f64
  ) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %zero = arith.constant 0.0 : f64
    %T_20 = tensor.extract_slice %T_snap[0, 0] [2, 20] [1, 1] : tensor<2x24xf64> to tensor<2x20xf64>

    %K_empty = tensor.empty() : tensor<20x24xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>)
      outs(%K_empty : tensor<20x24xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x24xf64>

    %U_empty = tensor.empty() : tensor<2x24xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<2x24xf64>) -> tensor<2x24xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_20, %K : tensor<2x20xf64>, tensor<20x24xf64>)
      outs(%U_zero : tensor<2x24xf64>) -> tensor<2x24xf64>

    %M_empty = tensor.empty() : tensor<2x24xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<2x24xf64>, tensor<2x24xf64>) outs(%M_empty : tensor<2x24xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<2x24xf64>

    %P_empty = tensor.empty() : tensor<24xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<24xf64>) -> tensor<24xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<2x24xf64>) outs(%P_zero : tensor<24xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<24xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %E : f64
  }

  // ===========================================================================
  // Zero-Pack Batched In-Place Drivers directly on `ray_ri(nx, 2, 24)`
  // (No pair_in, no pair_out, no aligned_alloc, provably WAR-safe via T_snap!)
  // ===========================================================================
  func.func @vdw_batch_b2_inplace_pad24(
      %K_tab: tensor<1025x20x24xf64>,
      %D_tab: tensor<1025x20x24xf64>,
      %k_idx: tensor<16xi64>,
      %Av: tensor<16xf64>, %Bv: tensor<16xf64>, %Cv: tensor<16xf64>, %Dv: tensor<16xf64>,
      %ray_ri: tensor<4096x2x24xf64> {bufferization.writable = true},
      %nx: index, %l0: index, %nb: index, %inv_N: f64
  ) -> (tensor<4096x2x24xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z0 = arith.constant 0.0 : f64

    %ray_out, %e_sum = scf.for %m = %c0 to %nb step %c1
        iter_args(%rc = %ray_ri, %ea = %z0) -> (tensor<4096x2x24xf64>, f64) {
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki   = arith.index_cast %ki64 : i64 to index
      %ki1  = arith.addi %ki, %c1 : index
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>

      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>

      %l1 = arith.addi %l0, %m : index
      %l2 = arith.subi %nx, %l1 : index
      %T1 = tensor.extract_slice %rc[%l1, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %T2 = tensor.extract_slice %rc[%l2, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>

      // Immutable stack snapshot T_snap (768 B in L1d) preserves input across all q2-tiles & E!
      %T_e0 = tensor.empty() : tensor<4x24xf64>
      %T_s1 = tensor.insert_slice %T1 into %T_e0[0, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %T_sn = tensor.insert_slice %T2 into %T_s1[2, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>

      %Y_e0 = tensor.empty() : tensor<4x24xf64>
      %Y_res, %em = func.call @vdw_core_b2_full_pad24(
          %K0, %K1, %D0, %D1, %T_sn, %Y_e0, %A, %B, %C, %D, %inv_N)
          : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>,
             tensor<4x24xf64>, tensor<4x24xf64>, f64, f64, f64, f64, f64)
          -> (tensor<4x24xf64>, f64)

      %Y1 = tensor.extract_slice %Y_res[0, 0] [2, 24] [1, 1] : tensor<4x24xf64> to tensor<2x24xf64>
      %Y2 = tensor.extract_slice %Y_res[2, 0] [2, 24] [1, 1] : tensor<4x24xf64> to tensor<2x24xf64>
      %rc1 = tensor.insert_slice %Y1 into %rc[%l1, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
      %rc2 = tensor.insert_slice %Y2 into %rc1[%l2, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
      %en  = arith.addf %ea, %em : f64
      scf.yield %rc2, %en : tensor<4096x2x24xf64>, f64
    }
    return %ray_out, %e_sum : tensor<4096x2x24xf64>, f64
  }

  func.func @vdw_batch_b2_eo_pad24(
      %K_tab: tensor<1025x20x24xf64>,
      %D_tab: tensor<1025x20x24xf64>,
      %k_idx: tensor<16xi64>,
      %Av: tensor<16xf64>, %Bv: tensor<16xf64>, %Cv: tensor<16xf64>, %Dv: tensor<16xf64>,
      %ray_ri: tensor<4096x2x24xf64>,
      %nx: index, %l0: index, %nb: index
  ) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z0 = arith.constant 0.0 : f64

    %e_sum = scf.for %m = %c0 to %nb step %c1 iter_args(%ea = %z0) -> (f64) {
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki   = arith.index_cast %ki64 : i64 to index
      %ki1  = arith.addi %ki, %c1 : index
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>

      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>

      %l1 = arith.addi %l0, %m : index
      %l2 = arith.subi %nx, %l1 : index
      %T1 = tensor.extract_slice %ray_ri[%l1, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %T2 = tensor.extract_slice %ray_ri[%l2, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %T_e0 = tensor.empty() : tensor<4x24xf64>
      %T_s1 = tensor.insert_slice %T1 into %T_e0[0, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %T_sn = tensor.insert_slice %T2 into %T_s1[2, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>

      %em = func.call @vdw_core_b2_eo_pad24(%K0, %K1, %D0, %D1, %T_sn, %A, %B, %C, %D)
          : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>,
             tensor<4x24xf64>, f64, f64, f64, f64) -> f64
      %en = arith.addf %ea, %em : f64
      scf.yield %en : f64
    }
    return %e_sum : f64
  }

  func.func @vdw_single_b1_inplace_pad24(
      %K0: tensor<20x24xf64>, %K1: tensor<20x24xf64>,
      %D0: tensor<20x24xf64>, %D1: tensor<20x24xf64>,
      %ray_ri: tensor<4096x2x24xf64> {bufferization.writable = true},
      %l_idx: index, %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<4096x2x24xf64>, f64) {
    %T_s = tensor.extract_slice %ray_ri[%l_idx, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
    %Y_e = tensor.empty() : tensor<2x24xf64>
    %Y_res, %e = func.call @vdw_core_b1_full_pad24(%K0, %K1, %D0, %D1, %T_s, %Y_e, %A, %B, %C, %D, %inv_N)
        : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>,
           tensor<2x24xf64>, tensor<2x24xf64>, f64, f64, f64, f64, f64) -> (tensor<2x24xf64>, f64)
    %ray_upd = tensor.insert_slice %Y_res into %ray_ri[%l_idx, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
    return %ray_upd, %e : tensor<4096x2x24xf64>, f64
  }

  // ===========================================================================
  // Core & Drivers: NQS_PAD = 20 (0% storage padding, independent of B/tile_q2)
  // ===========================================================================
  func.func @vdw_core_b2_full_pad20(
      %K0: tensor<20x20xf64>, %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>, %D1: tensor<20x20xf64>,
      %T_snap: tensor<4x20xf64>,
      %Y_init: tensor<4x20xf64> {bufferization.writable = true},
      %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<4x20xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %zero = arith.constant 0.0 : f64
    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x20xf64>

    %U_empty = tensor.empty() : tensor<4x20xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<4x20xf64>) -> tensor<4x20xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_snap, %K : tensor<4x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<4x20xf64>) -> tensor<4x20xf64>

    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<4x20xf64>) outs(%Y_init : tensor<4x20xf64>)
      attrs = {pilot.role = "consumer_scale"} {
    ^bb0(%u: f64, %o: f64):
      %s = arith.mulf %inv_N, %u : f64
      linalg.yield %s : f64
    } -> tensor<4x20xf64>

    %M_empty = tensor.empty() : tensor<4x20xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<4x20xf64>, tensor<4x20xf64>) outs(%M_empty : tensor<4x20xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<4x20xf64>

    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<4x20xf64>) outs(%P_zero : tensor<20xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<20xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<4x20xf64>, f64
  }

  func.func @vdw_core_b2_eo_pad20(
      %K0: tensor<20x20xf64>, %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>, %D1: tensor<20x20xf64>,
      %T_snap: tensor<4x20xf64>,
      %A: f64, %B: f64, %C: f64, %D: f64
  ) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %zero = arith.constant 0.0 : f64
    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x20xf64>

    %U_empty = tensor.empty() : tensor<4x20xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<4x20xf64>) -> tensor<4x20xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_snap, %K : tensor<4x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<4x20xf64>) -> tensor<4x20xf64>

    %M_empty = tensor.empty() : tensor<4x20xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<4x20xf64>, tensor<4x20xf64>) outs(%M_empty : tensor<4x20xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<4x20xf64>

    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<4x20xf64>) outs(%P_zero : tensor<20xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<20xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %E : f64
  }

  func.func @vdw_core_b1_full_pad20(
      %K0: tensor<20x20xf64>, %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>, %D1: tensor<20x20xf64>,
      %T_snap: tensor<2x20xf64>,
      %Y_init: tensor<2x20xf64> {bufferization.writable = true},
      %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<2x20xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %zero = arith.constant 0.0 : f64
    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x20xf64>

    %U_empty = tensor.empty() : tensor<2x20xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<2x20xf64>) -> tensor<2x20xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_snap, %K : tensor<2x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<2x20xf64>) -> tensor<2x20xf64>

    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<2x20xf64>) outs(%Y_init : tensor<2x20xf64>)
      attrs = {pilot.role = "consumer_scale"} {
    ^bb0(%u: f64, %o: f64):
      %s = arith.mulf %inv_N, %u : f64
      linalg.yield %s : f64
    } -> tensor<2x20xf64>

    %M_empty = tensor.empty() : tensor<2x20xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<2x20xf64>, tensor<2x20xf64>) outs(%M_empty : tensor<2x20xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<2x20xf64>

    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<2x20xf64>) outs(%P_zero : tensor<20xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<20xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<2x20xf64>, f64
  }

  func.func @vdw_core_b1_eo_pad20(
      %K0: tensor<20x20xf64>, %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>, %D1: tensor<20x20xf64>,
      %T_snap: tensor<2x20xf64>,
      %A: f64, %B: f64, %C: f64, %D: f64
  ) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %zero = arith.constant 0.0 : f64
    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x20xf64>

    %U_empty = tensor.empty() : tensor<2x20xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"} ins(%zero : f64) outs(%U_empty : tensor<2x20xf64>) -> tensor<2x20xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T_snap, %K : tensor<2x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<2x20xf64>) -> tensor<2x20xf64>

    %M_empty = tensor.empty() : tensor<2x20xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T_snap : tensor<2x20xf64>, tensor<2x20xf64>) outs(%M_empty : tensor<2x20xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    } -> tensor<2x20xf64>

    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot.role = "fill_dotcol"} ins(%zero : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %P = linalg.reduce { arith.addf } ins(%M : tensor<2x20xf64>) outs(%P_zero : tensor<20xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<20xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %E : f64
  }

  func.func @vdw_batch_b2_inplace_pad20(
      %K_tab: tensor<1025x20x20xf64>,
      %D_tab: tensor<1025x20x20xf64>,
      %k_idx: tensor<16xi64>,
      %Av: tensor<16xf64>, %Bv: tensor<16xf64>, %Cv: tensor<16xf64>, %Dv: tensor<16xf64>,
      %ray_ri: tensor<4096x2x20xf64> {bufferization.writable = true},
      %nx: index, %l0: index, %nb: index, %inv_N: f64
  ) -> (tensor<4096x2x20xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z0 = arith.constant 0.0 : f64

    %ray_out, %e_sum = scf.for %m = %c0 to %nb step %c1
        iter_args(%rc = %ray_ri, %ea = %z0) -> (tensor<4096x2x20xf64>, f64) {
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki   = arith.index_cast %ki64 : i64 to index
      %ki1  = arith.addi %ki, %c1 : index
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>

      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>

      %l1 = arith.addi %l0, %m : index
      %l2 = arith.subi %nx, %l1 : index
      %T1 = tensor.extract_slice %rc[%l1, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %T2 = tensor.extract_slice %rc[%l2, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>

      %T_e0 = tensor.empty() : tensor<4x20xf64>
      %T_s1 = tensor.insert_slice %T1 into %T_e0[0, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %T_sn = tensor.insert_slice %T2 into %T_s1[2, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>

      %Y_e0 = tensor.empty() : tensor<4x20xf64>
      %Y_res, %em = func.call @vdw_core_b2_full_pad20(
          %K0, %K1, %D0, %D1, %T_sn, %Y_e0, %A, %B, %C, %D, %inv_N)
          : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>,
             tensor<4x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64, f64)
          -> (tensor<4x20xf64>, f64)

      %Y1 = tensor.extract_slice %Y_res[0, 0] [2, 20] [1, 1] : tensor<4x20xf64> to tensor<2x20xf64>
      %Y2 = tensor.extract_slice %Y_res[2, 0] [2, 20] [1, 1] : tensor<4x20xf64> to tensor<2x20xf64>
      %rc1 = tensor.insert_slice %Y1 into %rc[%l1, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
      %rc2 = tensor.insert_slice %Y2 into %rc1[%l2, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
      %en  = arith.addf %ea, %em : f64
      scf.yield %rc2, %en : tensor<4096x2x20xf64>, f64
    }
    return %ray_out, %e_sum : tensor<4096x2x20xf64>, f64
  }

  func.func @vdw_batch_b2_eo_pad20(
      %K_tab: tensor<1025x20x20xf64>,
      %D_tab: tensor<1025x20x20xf64>,
      %k_idx: tensor<16xi64>,
      %Av: tensor<16xf64>, %Bv: tensor<16xf64>, %Cv: tensor<16xf64>, %Dv: tensor<16xf64>,
      %ray_ri: tensor<4096x2x20xf64>,
      %nx: index, %l0: index, %nb: index
  ) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z0 = arith.constant 0.0 : f64

    %e_sum = scf.for %m = %c0 to %nb step %c1 iter_args(%ea = %z0) -> (f64) {
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki   = arith.index_cast %ki64 : i64 to index
      %ki1  = arith.addi %ki, %c1 : index
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>

      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>

      %l1 = arith.addi %l0, %m : index
      %l2 = arith.subi %nx, %l1 : index
      %T1 = tensor.extract_slice %ray_ri[%l1, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %T2 = tensor.extract_slice %ray_ri[%l2, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %T_e0 = tensor.empty() : tensor<4x20xf64>
      %T_s1 = tensor.insert_slice %T1 into %T_e0[0, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %T_sn = tensor.insert_slice %T2 into %T_s1[2, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>

      %em = func.call @vdw_core_b2_eo_pad20(%K0, %K1, %D0, %D1, %T_sn, %A, %B, %C, %D)
          : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>,
             tensor<4x20xf64>, f64, f64, f64, f64) -> f64
      %en = arith.addf %ea, %em : f64
      scf.yield %en : f64
    }
    return %e_sum : f64
  }

  func.func @vdw_single_b1_inplace_pad20(
      %K0: tensor<20x20xf64>, %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>, %D1: tensor<20x20xf64>,
      %ray_ri: tensor<4096x2x20xf64> {bufferization.writable = true},
      %l_idx: index, %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<4096x2x20xf64>, f64) {
    %T_s = tensor.extract_slice %ray_ri[%l_idx, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
    %Y_e = tensor.empty() : tensor<2x20xf64>
    %Y_res, %e = func.call @vdw_core_b1_full_pad20(%K0, %K1, %D0, %D1, %T_s, %Y_e, %A, %B, %C, %D, %inv_N)
        : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>,
           tensor<2x20xf64>, tensor<2x20xf64>, f64, f64, f64, f64, f64) -> (tensor<2x20xf64>, f64)
    %ray_upd = tensor.insert_slice %Y_res into %ray_ri[%l_idx, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
    return %ray_upd, %e : tensor<4096x2x20xf64>, f64
  }
}
