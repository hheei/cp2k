// Payload 2: Generalized Weighted Small Contraction (different formula & shape: 16x16, 4x16)
// Representative of RVV10 / damped non-local kernel or small-block preconditioner:
//   K[i,j] = damp * (A * K0[i,j] + B * K1[i,j]) + S[i,j]
//   U      = T @ K
//   Y      = alpha * U
//   E      = sum(U * T)
// Reuses the EXACT SAME transforms/targets/pipelines as vdw_energy.mlir with ZERO edits!

#map_2d = affine_map<(d0, d1) -> (d0, d1)>

module {
  func.func @weighted_contraction_16(
      %K0: tensor<16x16xf64>, %K1: tensor<16x16xf64>, %S: tensor<16x16xf64>,
      %T:  tensor<4x16xf64>,
      %Y_init: tensor<4x16xf64> {bufferization.writable = true},
      %A: f64, %B: f64, %damp: f64, %alpha: f64
  ) -> (tensor<4x16xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %zero = arith.constant 0.0 : f64

    // Different elementwise producer formula than cubic spline!
    %K_empty = tensor.empty() : tensor<16x16xf64>
    %K = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d, #map_2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%K0, %K1, %S : tensor<16x16xf64>, tensor<16x16xf64>, tensor<16x16xf64>)
      outs(%K_empty : tensor<16x16xf64>) attrs = {pilot.role = "producer"} {
    ^bb0(%k0: f64, %k1: f64, %s: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %lin = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %dmp = arith.mulf %damp, %lin fastmath<contract> : f64
      %val = arith.addf %dmp, %s fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<16x16xf64>

    %U_empty = tensor.empty() : tensor<4x16xf64>
    %U_zero = linalg.fill {pilot.role = "fill_acc"}
      ins(%zero : f64) outs(%U_empty : tensor<4x16xf64>) -> tensor<4x16xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T, %K : tensor<4x16xf64>, tensor<16x16xf64>)
      outs(%U_zero : tensor<4x16xf64>) -> tensor<4x16xf64>

    %M_empty = tensor.empty() : tensor<4x16xf64>
    %P_empty = tensor.empty() : tensor<16xf64>
    %P_zero = linalg.fill {pilot.role = "fill_col"}
      ins(%zero : f64) outs(%P_empty : tensor<16xf64>) -> tensor<16xf64>
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill {pilot.role = "fill_red"}
      ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>

    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<4x16xf64>) outs(%Y_init : tensor<4x16xf64>)
      attrs = {pilot.role = "consumer_scale"} {
    ^bb0(%u: f64, %o: f64):
      %y = arith.mulf %alpha, %u : f64
      linalg.yield %y : f64
    } -> tensor<4x16xf64>

    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T : tensor<4x16xf64>, tensor<4x16xf64>) outs(%M_empty : tensor<4x16xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t : f64
      linalg.yield %p : f64
    } -> tensor<4x16xf64>

    %P = linalg.reduce { arith.addf } ins(%M : tensor<4x16xf64>) outs(%P_zero : tensor<16xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<16xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<4x16xf64>, f64
  }
}
