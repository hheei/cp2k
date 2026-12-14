// Semantic payload IR for CP2K vdW_energy_half optimization island (nqs = 20).
// Pure tensor/linalg mathematical semantics: zero manual SIMD intrinsics,
// zero explicit buffer allocations, zero scheduling decisions.
//
// IEEE-754 safety: only `contract` (FMA fusion, matching GCC/Clang -O3 default)
// and associative FP reduction lowering on the final energy dot product
// (binary SIMD tree sum, O(log N * eps) error, preserving NaN/Inf/signed-zero).

#map_2d = affine_map<(d0, d1) -> (d0, d1)>

module {

  // ============================================================================
  // Paired (+kx, -kx) full kernel:
  //   Op 1 (interp):      K[q1, q2] = (A*K0 + B*K1) + (C*D0 + D*D1)
  //   Op 2 (matvec):      U[c, q2]  = sum_{q1} T[c, q1] * K[q1, q2]   (c in 0..3)
  //   Op 3 (scale_out):   Y[c, q2]  = inv_N * U[c, q2]
  //   Op 4a (dot_mul):    M[c, q2]  = U[c, q2] * T[c, q2]
  //   Op 4b (dot_col):    P[q2]     = sum_{c} M[c, q2]                (vertical SIMD)
  //   Op 4c (dot_reduce): E         = sum_{q2} P[q2]                  (SIMD tree)
  // ============================================================================
  func.func @vdw_kernel_b2_full(
      %K0: tensor<20x20xf64>,
      %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>,
      %D1: tensor<20x20xf64>,
      %T:  tensor<4x20xf64>,
      %Y_init: tensor<4x20xf64> {bufferization.writable = true},
      %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<4x20xf64>, f64) {
    %c0_f64 = arith.constant 0.0 : f64

    // Op 1: Cubic-spline kernel interpolation -> intermediate K (20x20 = 3.2 KB)
    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>)
      attrs = {pilot_op = "interp_b2_full"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %out: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<20x20xf64>

    // Op 2: Batched complex matvec U = T @ K -> intermediate U (4x20 = 640 B)
    %U_empty = tensor.empty() : tensor<4x20xf64>
    %U_zero = linalg.fill {pilot_op = "fill_u_b2_full"}
      ins(%c0_f64 : f64) outs(%U_empty : tensor<4x20xf64>) -> tensor<4x20xf64>
    %U = linalg.matmul {pilot_op = "matvec_b2_full"}
      ins(%T, %K : tensor<4x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<4x20xf64>) -> tensor<4x20xf64>

    %M_empty = tensor.empty() : tensor<4x20xf64>
    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot_op = "fill_p_b2_full"}
      ins(%c0_f64 : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill {pilot_op = "fill_e_b2_full"}
      ins(%c0_f64 : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>

    // Op 3: Scaled output Y = inv_N * U
    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<4x20xf64>)
      outs(%Y_init : tensor<4x20xf64>)
      attrs = {pilot_op = "scale_b2_full"} {
    ^bb0(%u: f64, %out: f64):
      %y = arith.mulf %inv_N, %u : f64
      linalg.yield %y : f64
    } -> tensor<4x20xf64>

    // Op 4a: Elementwise product M[c, q2] = U[c, q2] * T[c, q2]
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%U, %T : tensor<4x20xf64>, tensor<4x20xf64>)
      outs(%M_empty : tensor<4x20xf64>)
      attrs = {pilot_op = "dotmul_b2_full"} {
    ^bb0(%u: f64, %t: f64, %out: f64):
      %prod = arith.mulf %u, %t : f64
      linalg.yield %prod : f64
    } -> tensor<4x20xf64>

    // Op 4b: Vertical reduction over channels c=0..3 -> P[q2]
    %P = linalg.reduce { arith.addf }
      ins(%M : tensor<4x20xf64>)
      outs(%P_zero : tensor<20xf64>)
      dimensions = [0]
      {pilot_op = "dotcol_b2_full"}

    // Op 4c: Horizontal tree reduction over q2=0..19 -> E
    %E_t = linalg.reduce { arith.addf }
      ins(%P : tensor<20xf64>)
      outs(%E_zero : tensor<f64>)
      dimensions = [0]
      {pilot_op = "dotred_b2_full"}

    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<4x20xf64>, f64
  }

  // ============================================================================
  // Paired (+kx, -kx) energy-only kernel (no scaled output writeback):
  // ============================================================================
  func.func @vdw_kernel_b2_eo(
      %K0: tensor<20x20xf64>,
      %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>,
      %D1: tensor<20x20xf64>,
      %T:  tensor<4x20xf64>,
      %A: f64, %B: f64, %C: f64, %D: f64
  ) -> f64 {
    %c0_f64 = arith.constant 0.0 : f64

    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>)
      attrs = {pilot_op = "interp_b2_eo"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %out: f64):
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
    %U_zero = linalg.fill {pilot_op = "fill_u_b2_eo"}
      ins(%c0_f64 : f64) outs(%U_empty : tensor<4x20xf64>) -> tensor<4x20xf64>
    %U = linalg.matmul {pilot_op = "matvec_b2_eo"}
      ins(%T, %K : tensor<4x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<4x20xf64>) -> tensor<4x20xf64>

    %M_empty = tensor.empty() : tensor<4x20xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%U, %T : tensor<4x20xf64>, tensor<4x20xf64>)
      outs(%M_empty : tensor<4x20xf64>)
      attrs = {pilot_op = "dotmul_b2_eo"} {
    ^bb0(%u: f64, %t: f64, %out: f64):
      %prod = arith.mulf %u, %t : f64
      linalg.yield %prod : f64
    } -> tensor<4x20xf64>

    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot_op = "fill_p_b2_eo"}
      ins(%c0_f64 : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %P = linalg.reduce { arith.addf }
      ins(%M : tensor<4x20xf64>)
      outs(%P_zero : tensor<20xf64>)
      dimensions = [0]
      {pilot_op = "dotcol_b2_eo"}

    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill {pilot_op = "fill_e_b2_eo"}
      ins(%c0_f64 : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf }
      ins(%P : tensor<20xf64>)
      outs(%E_zero : tensor<f64>)
      dimensions = [0]
      {pilot_op = "dotred_b2_eo"}

    %E = tensor.extract %E_t[] : tensor<f64>
    return %E : f64
  }

  // ============================================================================
  // Single mode (l = 0 or even-nx Nyquist l = nx/2) full kernel (2x20):
  // ============================================================================
  func.func @vdw_kernel_b1_full(
      %K0: tensor<20x20xf64>,
      %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>,
      %D1: tensor<20x20xf64>,
      %T:  tensor<2x20xf64>,
      %Y_init: tensor<2x20xf64> {bufferization.writable = true},
      %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> (tensor<2x20xf64>, f64) {
    %c0_f64 = arith.constant 0.0 : f64

    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>)
      attrs = {pilot_op = "interp_b1_full"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %out: f64):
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
    %U_zero = linalg.fill {pilot_op = "fill_u_b1_full"}
      ins(%c0_f64 : f64) outs(%U_empty : tensor<2x20xf64>) -> tensor<2x20xf64>
    %U = linalg.matmul {pilot_op = "matvec_b1_full"}
      ins(%T, %K : tensor<2x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<2x20xf64>) -> tensor<2x20xf64>

    %M_empty = tensor.empty() : tensor<2x20xf64>
    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot_op = "fill_p_b1_full"}
      ins(%c0_f64 : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill {pilot_op = "fill_e_b1_full"}
      ins(%c0_f64 : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>

    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<2x20xf64>)
      outs(%Y_init : tensor<2x20xf64>)
      attrs = {pilot_op = "scale_b1_full"} {
    ^bb0(%u: f64, %out: f64):
      %y = arith.mulf %inv_N, %u : f64
      linalg.yield %y : f64
    } -> tensor<2x20xf64>

    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%U, %T : tensor<2x20xf64>, tensor<2x20xf64>)
      outs(%M_empty : tensor<2x20xf64>)
      attrs = {pilot_op = "dotmul_b1_full"} {
    ^bb0(%u: f64, %t: f64, %out: f64):
      %prod = arith.mulf %u, %t : f64
      linalg.yield %prod : f64
    } -> tensor<2x20xf64>

    %P = linalg.reduce { arith.addf }
      ins(%M : tensor<2x20xf64>)
      outs(%P_zero : tensor<20xf64>)
      dimensions = [0]
      {pilot_op = "dotcol_b1_full"}

    %E_t = linalg.reduce { arith.addf }
      ins(%P : tensor<20xf64>)
      outs(%E_zero : tensor<f64>)
      dimensions = [0]
      {pilot_op = "dotred_b1_full"}

    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<2x20xf64>, f64
  }

  // ============================================================================
  // Single mode energy-only kernel (2x20):
  // ============================================================================
  func.func @vdw_kernel_b1_eo(
      %K0: tensor<20x20xf64>,
      %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>,
      %D1: tensor<20x20xf64>,
      %T:  tensor<2x20xf64>,
      %A: f64, %B: f64, %C: f64, %D: f64
  ) -> f64 {
    %c0_f64 = arith.constant 0.0 : f64

    %K_empty = tensor.empty() : tensor<20x20xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %D0, %D1 : tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>)
      outs(%K_empty : tensor<20x20xf64>)
      attrs = {pilot_op = "interp_b1_eo"} {
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %out: f64):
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
    %U_zero = linalg.fill {pilot_op = "fill_u_b1_eo"}
      ins(%c0_f64 : f64) outs(%U_empty : tensor<2x20xf64>) -> tensor<2x20xf64>
    %U = linalg.matmul {pilot_op = "matvec_b1_eo"}
      ins(%T, %K : tensor<2x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<2x20xf64>) -> tensor<2x20xf64>

    %M_empty = tensor.empty() : tensor<2x20xf64>
    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%U, %T : tensor<2x20xf64>, tensor<2x20xf64>)
      outs(%M_empty : tensor<2x20xf64>)
      attrs = {pilot_op = "dotmul_b1_eo"} {
    ^bb0(%u: f64, %t: f64, %out: f64):
      %prod = arith.mulf %u, %t : f64
      linalg.yield %prod : f64
    } -> tensor<2x20xf64>

    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot_op = "fill_p_b1_eo"}
      ins(%c0_f64 : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %P = linalg.reduce { arith.addf }
      ins(%M : tensor<2x20xf64>)
      outs(%P_zero : tensor<20xf64>)
      dimensions = [0]
      {pilot_op = "dotcol_b1_eo"}

    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill {pilot_op = "fill_e_b1_eo"}
      ins(%c0_f64 : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce { arith.addf }
      ins(%P : tensor<20xf64>)
      outs(%E_zero : tensor<f64>)
      dimensions = [0]
      {pilot_op = "dotred_b1_eo"}

    %E = tensor.extract %E_t[] : tensor<f64>
    return %E : f64
  }

  // ============================================================================
  // Batched paired-mode drivers (1 <= n <= 16 modes per call):
  // Inlined prior to one-shot bufferization so all slice offsets fold directly
  // into bare pointers (zero allocs, zero memcpy, zero per-mode vzeroupper,
  // inv_N broadcast hoisted once per batch).
  // ============================================================================
  func.func @vdw_batch_b2_full(
      %K_tab:   tensor<65536x20x20xf64>,
      %D_tab:   tensor<65536x20x20xf64>,
      %k_idx:   tensor<16xi64>,
      %Av:      tensor<16xf64>,
      %Bv:      tensor<16xf64>,
      %Cv:      tensor<16xf64>,
      %Dv:      tensor<16xf64>,
      %T_batch: tensor<16x4x20xf64>,
      %Y_batch: tensor<16x4x20xf64> {bufferization.writable = true},
      %n:       index,
      %inv_N:   f64
  ) -> (tensor<16x4x20xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.0 : f64
    %Y_res, %E_res = scf.for %m = %c0 to %n step %c1
        iter_args(%Y_cur = %Y_batch, %E_cur = %zero) -> (tensor<16x4x20xf64>, f64) {
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki = arith.index_cast %ki64 : i64 to index
      %ki1 = arith.addi %ki, %c1 : index
      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %T  = tensor.extract_slice %T_batch[%m, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %Yi = tensor.extract_slice %Y_cur[%m, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>
      %Yo, %Em = func.call @vdw_kernel_b2_full(%K0, %K1, %D0, %D1, %T, %Yi, %A, %B, %C, %D, %inv_N)
          : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>,
             tensor<4x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64, f64) -> (tensor<4x20xf64>, f64)
      %Y_next = tensor.insert_slice %Yo into %Y_cur[%m, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<4x20xf64> into tensor<16x4x20xf64>
      %E_next = arith.addf %E_cur, %Em : f64
      scf.yield %Y_next, %E_next : tensor<16x4x20xf64>, f64
    }
    return %Y_res, %E_res : tensor<16x4x20xf64>, f64
  }

  func.func @vdw_batch_b2_eo(
      %K_tab:   tensor<65536x20x20xf64>,
      %D_tab:   tensor<65536x20x20xf64>,
      %k_idx:   tensor<16xi64>,
      %Av:      tensor<16xf64>,
      %Bv:      tensor<16xf64>,
      %Cv:      tensor<16xf64>,
      %Dv:      tensor<16xf64>,
      %T_batch: tensor<16x4x20xf64>,
      %n:       index
  ) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.0 : f64
    %E_res = scf.for %m = %c0 to %n step %c1
        iter_args(%E_cur = %zero) -> (f64) {
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki = arith.index_cast %ki64 : i64 to index
      %ki1 = arith.addi %ki, %c1 : index
      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %T  = tensor.extract_slice %T_batch[%m, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>
      %Em = func.call @vdw_kernel_b2_eo(%K0, %K1, %D0, %D1, %T, %A, %B, %C, %D)
          : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>,
             tensor<4x20xf64>, f64, f64, f64, f64) -> f64
      %E_next = arith.addf %E_cur, %Em : f64
      scf.yield %E_next : f64
    }
    return %E_res : f64
  }
}
