// Payload 1: CP2K vdW_energy_half (nqs = 20) — Pure Mathematical Semantics
// Pattern: Elementwise producer K = f(K0,K1,D0,D1) -> small contraction U = T @ K
//          -> multi-consumer Y = alpha * U and E = sum(U * T).
// Tagged ONLY with generic structural roles (`pilot.pattern`, `pilot.role`),
// zero target assumptions and zero kernel-name coupling to any schedule.

#map_2d = affine_map<(d0, d1) -> (d0, d1)>

module {
  func.func @vdw_kernel_b2_full(
      %K0: tensor<20x20xf64>, %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>, %D1: tensor<20x20xf64>,
      %T:  tensor<4x20xf64>,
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
    %U_zero = linalg.fill {pilot.role = "fill_acc"}
      ins(%zero : f64) outs(%U_empty : tensor<4x20xf64>) -> tensor<4x20xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T, %K : tensor<4x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<4x20xf64>) -> tensor<4x20xf64>

    %M_empty = tensor.empty() : tensor<4x20xf64>
    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot.role = "fill_col"}
      ins(%zero : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill {pilot.role = "fill_red"}
      ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>

    %Y = linalg.generic {
      indexing_maps = [#map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U : tensor<4x20xf64>) outs(%Y_init : tensor<4x20xf64>)
      attrs = {pilot.role = "consumer_scale"} {
    ^bb0(%u: f64, %o: f64):
      %y = arith.mulf %inv_N, %u : f64
      linalg.yield %y : f64
    } -> tensor<4x20xf64>

    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T : tensor<4x20xf64>, tensor<4x20xf64>) outs(%M_empty : tensor<4x20xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t : f64
      linalg.yield %p : f64
    } -> tensor<4x20xf64>

    %P = linalg.reduce { arith.addf } ins(%M : tensor<4x20xf64>) outs(%P_zero : tensor<20xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<20xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %Y, %E : tensor<4x20xf64>, f64
  }

  func.func @vdw_kernel_b2_eo(
      %K0: tensor<20x20xf64>, %K1: tensor<20x20xf64>,
      %D0: tensor<20x20xf64>, %D1: tensor<20x20xf64>,
      %T:  tensor<4x20xf64>, %A: f64, %B: f64, %C: f64, %D: f64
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
    %U_zero = linalg.fill {pilot.role = "fill_acc"}
      ins(%zero : f64) outs(%U_empty : tensor<4x20xf64>) -> tensor<4x20xf64>
    %U = linalg.matmul {pilot.role = "contraction"}
      ins(%T, %K : tensor<4x20xf64>, tensor<20x20xf64>)
      outs(%U_zero : tensor<4x20xf64>) -> tensor<4x20xf64>

    %M_empty = tensor.empty() : tensor<4x20xf64>
    %P_empty = tensor.empty() : tensor<20xf64>
    %P_zero = linalg.fill {pilot.role = "fill_col"}
      ins(%zero : f64) outs(%P_empty : tensor<20xf64>) -> tensor<20xf64>
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill {pilot.role = "fill_red"}
      ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>

    %M = linalg.generic {
      indexing_maps = [#map_2d, #map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    } ins(%U, %T : tensor<4x20xf64>, tensor<4x20xf64>) outs(%M_empty : tensor<4x20xf64>)
      attrs = {pilot.role = "consumer_dotmul"} {
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t : f64
      linalg.yield %p : f64
    } -> tensor<4x20xf64>

    %P = linalg.reduce { arith.addf } ins(%M : tensor<4x20xf64>) outs(%P_zero : tensor<20xf64>)
      dimensions = [0] {pilot.role = "consumer_dotcol"}
    %E_t = linalg.reduce { arith.addf } ins(%P : tensor<20xf64>) outs(%E_zero : tensor<f64>)
      dimensions = [0] {pilot.role = "consumer_dotred"}
    %E = tensor.extract %E_t[] : tensor<f64>
    return %E : f64
  }
}
