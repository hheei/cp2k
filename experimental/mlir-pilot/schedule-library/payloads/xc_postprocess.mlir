// Payload 4: CP2K UKS XC Post-Processing Chain (Candidate A: xc_vxc_pw_create)
// Fuses GGA potential assembly + spin-density weighting + Exc energy reduction:
//   Producer: vxc[i] = (e_rho[i] + div_vxc[i]) * scale
//   Consumer: vxc_out[i] = vxc[i] + v_hartree[i]  (or energy reduction)
// Shares the EXACT SAME pipelines/cpu_memory_bound.mlir as vdw_spline.mlir!

#map_1d = affine_map<(d0) -> (d0)>

module {
  func.func @xc_postprocess_256(
      %e_rho:     tensor<256xf64>,
      %div_vxc:   tensor<256xf64>,
      %v_hartree: tensor<256xf64>,
      %v_out:     tensor<256xf64> {bufferization.writable = true},
      %scale:     f64
  ) -> tensor<256xf64> attributes {pilot.pattern = "mem_producer_consumer"} {
    %V_empty = tensor.empty() : tensor<256xf64>
    %V_xc = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d], iterator_types = ["parallel"]
    } ins(%e_rho, %div_vxc : tensor<256xf64>, tensor<256xf64>)
      outs(%V_empty : tensor<256xf64>) attrs = {pilot.role = "mem_producer"} {
    ^bb0(%er: f64, %dv: f64, %o: f64):
      %sum = arith.addf %er, %dv fastmath<contract> : f64
      %sc  = arith.mulf %scale, %sum fastmath<contract> : f64
      linalg.yield %sc : f64
    } -> tensor<256xf64>

    %V_tot = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d], iterator_types = ["parallel"]
    } ins(%V_xc, %v_hartree : tensor<256xf64>, tensor<256xf64>)
      outs(%v_out : tensor<256xf64>) attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%vx: f64, %vh: f64, %o: f64):
      %tot = arith.addf %vx, %vh fastmath<contract> : f64
      linalg.yield %tot : f64
    } -> tensor<256xf64>

    return %V_tot : tensor<256xf64>
  }
}
