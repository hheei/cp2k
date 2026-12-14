// Payload 3: CP2K Real-Space vdW Spline Plane Evaluation (Candidate C2)
// Mirrors cp2k_vdw_spline_theta_plane arithmetic on a 256-point contiguous plane tile
// (assuming q_lo, q_hi, d2_lo, d2_hi, y_lo, y_hi pre-gathered or streamed per bin):
//   Producer (spline): P[i] = (a*y_lo + b*y_hi) + (c*d2_lo + d*d2_hi)
//   Consumer (scale):  theta[i] = P[i] * rho[i]
// Shares pipelines/cpu_memory_bound.mlir with xc_postprocess.mlir!

#map_1d = affine_map<(d0) -> (d0)>

module {
  func.func @vdw_spline_plane_256(
      %q0:    tensor<256xf64>, %rho:   tensor<256xf64>,
      %q_lo:  tensor<256xf64>, %q_hi:  tensor<256xf64>,
      %y_lo:  tensor<256xf64>, %y_hi:  tensor<256xf64>,
      %d2_lo: tensor<256xf64>, %d2_hi: tensor<256xf64>,
      %out:   tensor<256xf64> {bufferization.writable = true}
  ) -> tensor<256xf64> attributes {pilot.pattern = "mem_producer_consumer"} {
    %six = arith.constant 6.0 : f64

    // Op 1 (Producer): cubic-spline basis polynomial P[i] (2 KB intermediate if unfused)
    %P_empty = tensor.empty() : tensor<256xf64>
    %P = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%q0, %q_lo, %q_hi, %y_lo, %y_hi, %d2_lo, %d2_hi :
          tensor<256xf64>, tensor<256xf64>, tensor<256xf64>, tensor<256xf64>,
          tensor<256xf64>, tensor<256xf64>, tensor<256xf64>)
      outs(%P_empty : tensor<256xf64>) attrs = {pilot.role = "mem_producer"} {
    ^bb0(%qv: f64, %ql: f64, %qh: f64, %yl: f64, %yh: f64, %d2l: f64, %d2h: f64, %o: f64):
      %dx = arith.subf %qh, %ql : f64
      %dx2 = arith.mulf %dx, %dx : f64
      %cc = arith.divf %dx2, %six : f64
      %num_a = arith.subf %qh, %qv : f64
      %num_b = arith.subf %qv, %ql : f64
      %a = arith.divf %num_a, %dx : f64
      %b = arith.divf %num_b, %dx : f64
      %a2 = arith.mulf %a, %a : f64
      %a3 = arith.mulf %a2, %a : f64
      %am = arith.subf %a3, %a : f64
      %c = arith.mulf %am, %cc : f64
      %b2 = arith.mulf %b, %b : f64
      %b3 = arith.mulf %b2, %b : f64
      %bm = arith.subf %b3, %b : f64
      %d = arith.mulf %bm, %cc : f64
      %t1a = arith.mulf %a, %yl fastmath<contract> : f64
      %t1b = arith.mulf %b, %yh fastmath<contract> : f64
      %t1 = arith.addf %t1a, %t1b fastmath<contract> : f64
      %t2a = arith.mulf %c, %d2l fastmath<contract> : f64
      %t2b = arith.mulf %d, %d2h fastmath<contract> : f64
      %t2 = arith.addf %t2a, %t2b fastmath<contract> : f64
      %val = arith.addf %t1, %t2 fastmath<contract> : f64
      linalg.yield %val : f64
    } -> tensor<256xf64>

    // Op 2 (Consumer): modulate by electron density rho[i]
    %R = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d], iterator_types = ["parallel"]
    } ins(%P, %rho : tensor<256xf64>, tensor<256xf64>) outs(%out : tensor<256xf64>)
      attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%p: f64, %r: f64, %o: f64):
      %res = arith.mulf %p, %r : f64
      linalg.yield %res : f64
    } -> tensor<256xf64>

    return %R : tensor<256xf64>
  }
}
