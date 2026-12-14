// Real CP2K Region 2A (Forward): Multi-channel cubic-spline theta plane evaluation
// Directly mirrors CP2K `cp2k_vdw_spline_theta_plane` for B=4 and B=8 channels simultaneously:
//   - Amortizes q0, rho, spline_bin DRAM reads and (q_lo, q_hi, dx, a, b, c, d, is_sat)
//     computation across B channels (4x / 8x fewer sweeps vs CP2K 1-channel-at-a-time).
//   - Exact saturated-knot guard: (q0 == q_mesh[19]) && (lo0 == 18) -> (ch == 19 ? 1.0 : 0.0) * rho.
//   - Zero target-specific constants: vector width VF (8 AVX-512, 4 AVX2/SVE, 1 GPU) is
//     injected exclusively by targets/*.mlir via the existing `mem_producer_consumer` pipeline!
//   - Bare-pointer C ABI over arbitrary dynamic n_vec (multiple of 64) via static-bound memrefs.

#map_1d = affine_map<(d0) -> (d0)>

module {

  // ---------------------------------------------------------------------------
  // B = 4 channels, 64-point tile kernel (tiled & fused by targets/*.mlir)
  // ---------------------------------------------------------------------------
  func.func @vdw_spline_tile64_b4(
      %q_mesh: tensor<20xf64>,
      %d2y_blk: tensor<80xf64>,
      %q0: tensor<64xf64>,
      %rho: tensor<64xf64>,
      %bin: tensor<64xi32>,
      %ch0: i32,
      %out0: tensor<64xf64> {bufferization.writable = true},
      %out1: tensor<64xf64> {bufferization.writable = true},
      %out2: tensor<64xf64> {bufferization.writable = true},
      %out3: tensor<64xf64> {bufferization.writable = true}
  ) -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
    attributes {pilot.pattern = "mem_producer_consumer"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c18 = arith.constant 18 : i32
    %c19 = arith.constant 19 : i32
    %c20 = arith.constant 20 : i32
    %c40 = arith.constant 40 : i32
    %c60 = arith.constant 60 : i32
    %c19_idx = arith.constant 19 : index
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<20xf64>

    %ef = tensor.empty() : tensor<64xf64>
    %ei = tensor.empty() : tensor<64xi32>
    %eb = tensor.empty() : tensor<64xi1>

    // Producer: shared spline weights computed ONCE across all 4 channels
    %a_t, %b_t, %cw_t, %dw_t, %lo_t, %sat_t = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%q0, %bin : tensor<64xf64>, tensor<64xi32>)
      outs(%ef, %ef, %ef, %ef, %ei, %eb :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xi32>, tensor<64xi1>)
      attrs = {pilot.role = "mem_producer"} {
    ^bb0(%qv: f64, %braw: i32, %oa: f64, %ob: f64, %oc: f64, %od: f64, %olo: i32, %osat: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_max = arith.maxsi %lo_sub, %c0 : i32
      %lo0 = arith.minsi %lo_max, %c18 : i32
      %hi0 = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo = tensor.extract %q_mesh[%lo_idx] : tensor<20xf64>
      %q_hi = tensor.extract %q_mesh[%hi_idx] : tensor<20xf64>
      %dx = arith.subf %q_hi, %q_lo : f64
      %dx2 = arith.mulf %dx, %dx : f64
      %cc = arith.divf %dx2, %six : f64
      %na = arith.subf %q_hi, %qv : f64
      %nb = arith.subf %qv, %q_lo : f64
      %a = arith.divf %na, %dx : f64
      %b = arith.divf %nb, %dx : f64
      %a2 = arith.mulf %a, %a : f64
      %a3 = arith.mulf %a2, %a : f64
      %am = arith.subf %a3, %a : f64
      %cw = arith.mulf %am, %cc : f64
      %b2 = arith.mulf %b, %b : f64
      %b3 = arith.mulf %b2, %b : f64
      %bm = arith.subf %b3, %b : f64
      %dw = arith.mulf %bm, %cc : f64
      %q_eq = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq = arith.cmpi eq, %lo0, %c18 : i32
      %sat = arith.andi %q_eq, %lo_eq : i1
      linalg.yield %a, %b, %cw, %dw, %lo0, %sat : f64, f64, f64, f64, i32, i1
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>, tensor<64xi1>)

    %ch1 = arith.addi %ch0, %c1 : i32
    %ch2 = arith.addi %ch0, %c2 : i32
    %ch3 = arith.addi %ch0, %c3 : i32
    %is_last0 = arith.cmpi eq, %ch0, %c19 : i32
    %is_last1 = arith.cmpi eq, %ch1, %c19 : i32
    %is_last2 = arith.cmpi eq, %ch2, %c19 : i32
    %is_last3 = arith.cmpi eq, %ch3, %c19 : i32
    %ve0 = arith.select %is_last0, %one, %zero : f64
    %ve1 = arith.select %is_last1, %one, %zero : f64
    %ve2 = arith.select %is_last2, %one, %zero : f64
    %ve3 = arith.select %is_last3, %one, %zero : f64

    // Consumer: evaluate all 4 channels in registers, store directly to 4 FFT planes
    %r0, %r1, %r2, %r3 = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%a_t, %b_t, %cw_t, %dw_t, %lo_t, %sat_t, %rho :
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xf64>)
      outs(%out0, %out1, %out2, %out3 :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %lo0: i32, %sat: i1, %rv: f64,
         %o0: f64, %o1: f64, %o2: f64, %o3: f64):
      %hi0 = arith.addi %lo0, %c1 : i32

      // Channel 0
      %l0 = arith.index_cast %lo0 : i32 to index
      %h0 = arith.index_cast %hi0 : i32 to index
      %d2l0 = tensor.extract %d2y_blk[%l0] : tensor<80xf64>
      %d2h0 = tensor.extract %d2y_blk[%h0] : tensor<80xf64>
      %ml0 = arith.cmpi eq, %lo0, %ch0 : i32
      %mh0 = arith.cmpi eq, %hi0, %ch0 : i32
      %yl0 = arith.select %ml0, %one, %zero : f64
      %yh0 = arith.select %mh0, %one, %zero : f64
      %ay0 = arith.mulf %a, %yl0 fastmath<contract> : f64
      %by0 = arith.mulf %b, %yh0 fastmath<contract> : f64
      %t10 = arith.addf %ay0, %by0 fastmath<contract> : f64
      %cd0 = arith.mulf %cw, %d2l0 fastmath<contract> : f64
      %dd0 = arith.mulf %dw, %d2h0 fastmath<contract> : f64
      %t20 = arith.addf %cd0, %dd0 fastmath<contract> : f64
      %p0  = arith.addf %t10, %t20 fastmath<contract> : f64
      %v0  = arith.select %sat, %ve0, %p0 : f64
      %th0 = arith.mulf %v0, %rv : f64

      // Channel 1
      %i1l = arith.addi %lo0, %c20 : i32
      %i1h = arith.addi %hi0, %c20 : i32
      %l1 = arith.index_cast %i1l : i32 to index
      %h1 = arith.index_cast %i1h : i32 to index
      %d2l1 = tensor.extract %d2y_blk[%l1] : tensor<80xf64>
      %d2h1 = tensor.extract %d2y_blk[%h1] : tensor<80xf64>
      %ml1 = arith.cmpi eq, %lo0, %ch1 : i32
      %mh1 = arith.cmpi eq, %hi0, %ch1 : i32
      %yl1 = arith.select %ml1, %one, %zero : f64
      %yh1 = arith.select %mh1, %one, %zero : f64
      %ay1 = arith.mulf %a, %yl1 fastmath<contract> : f64
      %by1 = arith.mulf %b, %yh1 fastmath<contract> : f64
      %t11 = arith.addf %ay1, %by1 fastmath<contract> : f64
      %cd1 = arith.mulf %cw, %d2l1 fastmath<contract> : f64
      %dd1 = arith.mulf %dw, %d2h1 fastmath<contract> : f64
      %t21 = arith.addf %cd1, %dd1 fastmath<contract> : f64
      %p1  = arith.addf %t11, %t21 fastmath<contract> : f64
      %v1  = arith.select %sat, %ve1, %p1 : f64
      %th1 = arith.mulf %v1, %rv : f64

      // Channel 2
      %i2l = arith.addi %lo0, %c40 : i32
      %i2h = arith.addi %hi0, %c40 : i32
      %l2 = arith.index_cast %i2l : i32 to index
      %h2 = arith.index_cast %i2h : i32 to index
      %d2l2 = tensor.extract %d2y_blk[%l2] : tensor<80xf64>
      %d2h2 = tensor.extract %d2y_blk[%h2] : tensor<80xf64>
      %ml2 = arith.cmpi eq, %lo0, %ch2 : i32
      %mh2 = arith.cmpi eq, %hi0, %ch2 : i32
      %yl2 = arith.select %ml2, %one, %zero : f64
      %yh2 = arith.select %mh2, %one, %zero : f64
      %ay2 = arith.mulf %a, %yl2 fastmath<contract> : f64
      %by2 = arith.mulf %b, %yh2 fastmath<contract> : f64
      %t12 = arith.addf %ay2, %by2 fastmath<contract> : f64
      %cd2 = arith.mulf %cw, %d2l2 fastmath<contract> : f64
      %dd2 = arith.mulf %dw, %d2h2 fastmath<contract> : f64
      %t22 = arith.addf %cd2, %dd2 fastmath<contract> : f64
      %p2  = arith.addf %t12, %t22 fastmath<contract> : f64
      %v2  = arith.select %sat, %ve2, %p2 : f64
      %th2 = arith.mulf %v2, %rv : f64

      // Channel 3
      %i3l = arith.addi %lo0, %c60 : i32
      %i3h = arith.addi %hi0, %c60 : i32
      %l3 = arith.index_cast %i3l : i32 to index
      %h3 = arith.index_cast %i3h : i32 to index
      %d2l3 = tensor.extract %d2y_blk[%l3] : tensor<80xf64>
      %d2h3 = tensor.extract %d2y_blk[%h3] : tensor<80xf64>
      %ml3 = arith.cmpi eq, %lo0, %ch3 : i32
      %mh3 = arith.cmpi eq, %hi0, %ch3 : i32
      %yl3 = arith.select %ml3, %one, %zero : f64
      %yh3 = arith.select %mh3, %one, %zero : f64
      %ay3 = arith.mulf %a, %yl3 fastmath<contract> : f64
      %by3 = arith.mulf %b, %yh3 fastmath<contract> : f64
      %t13 = arith.addf %ay3, %by3 fastmath<contract> : f64
      %cd3 = arith.mulf %cw, %d2l3 fastmath<contract> : f64
      %dd3 = arith.mulf %dw, %d2h3 fastmath<contract> : f64
      %t23 = arith.addf %cd3, %dd3 fastmath<contract> : f64
      %p3  = arith.addf %t13, %t23 fastmath<contract> : f64
      %v3  = arith.select %sat, %ve3, %p3 : f64
      %th3 = arith.mulf %v3, %rv : f64

      linalg.yield %th0, %th1, %th2, %th3 : f64, f64, f64, f64
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)

    return %r0, %r1, %r2, %r3 : tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>
  }

  // ---------------------------------------------------------------------------
  // Full-plane dynamic driver for B=4 (inlined by buffer_elimination --inline)
  // ---------------------------------------------------------------------------
  func.func @vdw_spline_theta_b4_plane(
      %n_vec: index,
      %q_mesh: tensor<20xf64>,
      %d2y_blk: tensor<80xf64>,
      %q0: tensor<16777216xf64>,
      %rho: tensor<16777216xf64>,
      %bin: tensor<16777216xi32>,
      %ch0: i32,
      %out0: tensor<16777216xf64> {bufferization.writable = true},
      %out1: tensor<16777216xf64> {bufferization.writable = true},
      %out2: tensor<16777216xf64> {bufferization.writable = true},
      %out3: tensor<16777216xf64> {bufferization.writable = true}
  ) -> (tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>) {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %r0, %r1, %r2, %r3 = scf.for %i0 = %c0 to %n_vec step %c64
        iter_args(%o0 = %out0, %o1 = %out1, %o2 = %out2, %o3 = %out3)
        -> (tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>) {
      %q0_s  = tensor.extract_slice %q0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %rho_s = tensor.extract_slice %rho[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %bin_s = tensor.extract_slice %bin[%i0] [64] [1] : tensor<16777216xi32> to tensor<64xi32>
      %o0_s  = tensor.extract_slice %o0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o1_s  = tensor.extract_slice %o1[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o2_s  = tensor.extract_slice %o2[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o3_s  = tensor.extract_slice %o3[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %t0, %t1, %t2, %t3 = func.call @vdw_spline_tile64_b4(
          %q_mesh, %d2y_blk, %q0_s, %rho_s, %bin_s, %ch0, %o0_s, %o1_s, %o2_s, %o3_s)
          : (tensor<20xf64>, tensor<80xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>,
             i32, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
          -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      %n0 = tensor.insert_slice %t0 into %o0[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n1 = tensor.insert_slice %t1 into %o1[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n2 = tensor.insert_slice %t2 into %o2[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n3 = tensor.insert_slice %t3 into %o3[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      scf.yield %n0, %n1, %n2, %n3
        : tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>
    }
    return %r0, %r1, %r2, %r3
      : tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>
  }

  // ---------------------------------------------------------------------------
  // B = 8 channels, 64-point tile kernel (independent batch parameter B=8)
  // ---------------------------------------------------------------------------
  func.func @vdw_spline_tile64_b8(
      %q_mesh: tensor<20xf64>, %d2y_blk: tensor<160xf64>,
      %q0: tensor<64xf64>, %rho: tensor<64xf64>, %bin: tensor<64xi32>, %ch0: i32,
      %out0: tensor<64xf64> {bufferization.writable = true},
      %out1: tensor<64xf64> {bufferization.writable = true},
      %out2: tensor<64xf64> {bufferization.writable = true},
      %out3: tensor<64xf64> {bufferization.writable = true},
      %out4: tensor<64xf64> {bufferization.writable = true},
      %out5: tensor<64xf64> {bufferization.writable = true},
      %out6: tensor<64xf64> {bufferization.writable = true},
      %out7: tensor<64xf64> {bufferization.writable = true}
  ) -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
        tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
    attributes {pilot.pattern = "mem_producer_consumer"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c5 = arith.constant 5 : i32
    %c6 = arith.constant 6 : i32
    %c7 = arith.constant 7 : i32
    %c18 = arith.constant 18 : i32
    %c19 = arith.constant 19 : i32
    %c20 = arith.constant 20 : i32
    %c40 = arith.constant 40 : i32
    %c60 = arith.constant 60 : i32
    %c80 = arith.constant 80 : i32
    %c100 = arith.constant 100 : i32
    %c120 = arith.constant 120 : i32
    %c140 = arith.constant 140 : i32
    %c19_idx = arith.constant 19 : index
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<20xf64>
    %ef = tensor.empty() : tensor<64xf64>
    %ei = tensor.empty() : tensor<64xi32>
    %eb = tensor.empty() : tensor<64xi1>

    %a_t, %b_t, %cw_t, %dw_t, %lo_t, %sat_t = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%q0, %bin : tensor<64xf64>, tensor<64xi32>)
      outs(%ef, %ef, %ef, %ef, %ei, %eb :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>, tensor<64xi1>)
      attrs = {pilot.role = "mem_producer"} {
    ^bb0(%qv: f64, %braw: i32, %oa: f64, %ob: f64, %oc: f64, %od: f64, %olo: i32, %osat: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_max = arith.maxsi %lo_sub, %c0 : i32
      %lo0 = arith.minsi %lo_max, %c18 : i32
      %hi0 = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo = tensor.extract %q_mesh[%lo_idx] : tensor<20xf64>
      %q_hi = tensor.extract %q_mesh[%hi_idx] : tensor<20xf64>
      %dx = arith.subf %q_hi, %q_lo : f64
      %dx2 = arith.mulf %dx, %dx : f64
      %cc = arith.divf %dx2, %six : f64
      %na = arith.subf %q_hi, %qv : f64
      %nb = arith.subf %qv, %q_lo : f64
      %a = arith.divf %na, %dx : f64
      %b = arith.divf %nb, %dx : f64
      %a2 = arith.mulf %a, %a : f64
      %a3 = arith.mulf %a2, %a : f64
      %am = arith.subf %a3, %a : f64
      %cw = arith.mulf %am, %cc : f64
      %b2 = arith.mulf %b, %b : f64
      %b3 = arith.mulf %b2, %b : f64
      %bm = arith.subf %b3, %b : f64
      %dw = arith.mulf %bm, %cc : f64
      %q_eq = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq = arith.cmpi eq, %lo0, %c18 : i32
      %sat = arith.andi %q_eq, %lo_eq : i1
      linalg.yield %a, %b, %cw, %dw, %lo0, %sat : f64, f64, f64, f64, i32, i1
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>, tensor<64xi1>)

    %ch1 = arith.addi %ch0, %c1 : i32
    %ch2 = arith.addi %ch0, %c2 : i32
    %ch3 = arith.addi %ch0, %c3 : i32
    %ch4 = arith.addi %ch0, %c4 : i32
    %ch5 = arith.addi %ch0, %c5 : i32
    %ch6 = arith.addi %ch0, %c6 : i32
    %ch7 = arith.addi %ch0, %c7 : i32
    %is_last0 = arith.cmpi eq, %ch0, %c19 : i32
    %is_last1 = arith.cmpi eq, %ch1, %c19 : i32
    %is_last2 = arith.cmpi eq, %ch2, %c19 : i32
    %is_last3 = arith.cmpi eq, %ch3, %c19 : i32
    %is_last4 = arith.cmpi eq, %ch4, %c19 : i32
    %is_last5 = arith.cmpi eq, %ch5, %c19 : i32
    %is_last6 = arith.cmpi eq, %ch6, %c19 : i32
    %is_last7 = arith.cmpi eq, %ch7, %c19 : i32
    %ve0 = arith.select %is_last0, %one, %zero : f64
    %ve1 = arith.select %is_last1, %one, %zero : f64
    %ve2 = arith.select %is_last2, %one, %zero : f64
    %ve3 = arith.select %is_last3, %one, %zero : f64
    %ve4 = arith.select %is_last4, %one, %zero : f64
    %ve5 = arith.select %is_last5, %one, %zero : f64
    %ve6 = arith.select %is_last6, %one, %zero : f64
    %ve7 = arith.select %is_last7, %one, %zero : f64

    %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%a_t, %b_t, %cw_t, %dw_t, %lo_t, %sat_t, %rho :
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xf64>)
      outs(%out0, %out1, %out2, %out3, %out4, %out5, %out6, %out7 :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %lo0: i32, %sat: i1, %rv: f64,
         %o0: f64, %o1: f64, %o2: f64, %o3: f64, %o4: f64, %o5: f64, %o6: f64, %o7: f64):
      %hi0 = arith.addi %lo0, %c1 : i32
      // Channel 0
      %l0 = arith.index_cast %lo0 : i32 to index
      %h0 = arith.index_cast %hi0 : i32 to index
      %d2l0 = tensor.extract %d2y_blk[%l0] : tensor<160xf64>
      %d2h0 = tensor.extract %d2y_blk[%h0] : tensor<160xf64>
      %ml0 = arith.cmpi eq, %lo0, %ch0 : i32
      %mh0 = arith.cmpi eq, %hi0, %ch0 : i32
      %yl0 = arith.select %ml0, %one, %zero : f64
      %yh0 = arith.select %mh0, %one, %zero : f64
      %ay0 = arith.mulf %a, %yl0 fastmath<contract> : f64
      %by0 = arith.mulf %b, %yh0 fastmath<contract> : f64
      %t10 = arith.addf %ay0, %by0 fastmath<contract> : f64
      %cd0 = arith.mulf %cw, %d2l0 fastmath<contract> : f64
      %dd0 = arith.mulf %dw, %d2h0 fastmath<contract> : f64
      %t20 = arith.addf %cd0, %dd0 fastmath<contract> : f64
      %p0  = arith.addf %t10, %t20 fastmath<contract> : f64
      %v0  = arith.select %sat, %ve0, %p0 : f64
      %th0 = arith.mulf %v0, %rv : f64
      // Channel 1
      %i1l = arith.addi %lo0, %c20 : i32
      %i1h = arith.addi %hi0, %c20 : i32
      %l1 = arith.index_cast %i1l : i32 to index
      %h1 = arith.index_cast %i1h : i32 to index
      %d2l1 = tensor.extract %d2y_blk[%l1] : tensor<160xf64>
      %d2h1 = tensor.extract %d2y_blk[%h1] : tensor<160xf64>
      %ml1 = arith.cmpi eq, %lo0, %ch1 : i32
      %mh1 = arith.cmpi eq, %hi0, %ch1 : i32
      %yl1 = arith.select %ml1, %one, %zero : f64
      %yh1 = arith.select %mh1, %one, %zero : f64
      %ay1 = arith.mulf %a, %yl1 fastmath<contract> : f64
      %by1 = arith.mulf %b, %yh1 fastmath<contract> : f64
      %t11 = arith.addf %ay1, %by1 fastmath<contract> : f64
      %cd1 = arith.mulf %cw, %d2l1 fastmath<contract> : f64
      %dd1 = arith.mulf %dw, %d2h1 fastmath<contract> : f64
      %t21 = arith.addf %cd1, %dd1 fastmath<contract> : f64
      %p1  = arith.addf %t11, %t21 fastmath<contract> : f64
      %v1  = arith.select %sat, %ve1, %p1 : f64
      %th1 = arith.mulf %v1, %rv : f64
      // Channel 2
      %i2l = arith.addi %lo0, %c40 : i32
      %i2h = arith.addi %hi0, %c40 : i32
      %l2 = arith.index_cast %i2l : i32 to index
      %h2 = arith.index_cast %i2h : i32 to index
      %d2l2 = tensor.extract %d2y_blk[%l2] : tensor<160xf64>
      %d2h2 = tensor.extract %d2y_blk[%h2] : tensor<160xf64>
      %ml2 = arith.cmpi eq, %lo0, %ch2 : i32
      %mh2 = arith.cmpi eq, %hi0, %ch2 : i32
      %yl2 = arith.select %ml2, %one, %zero : f64
      %yh2 = arith.select %mh2, %one, %zero : f64
      %ay2 = arith.mulf %a, %yl2 fastmath<contract> : f64
      %by2 = arith.mulf %b, %yh2 fastmath<contract> : f64
      %t12 = arith.addf %ay2, %by2 fastmath<contract> : f64
      %cd2 = arith.mulf %cw, %d2l2 fastmath<contract> : f64
      %dd2 = arith.mulf %dw, %d2h2 fastmath<contract> : f64
      %t22 = arith.addf %cd2, %dd2 fastmath<contract> : f64
      %p2  = arith.addf %t12, %t22 fastmath<contract> : f64
      %v2  = arith.select %sat, %ve2, %p2 : f64
      %th2 = arith.mulf %v2, %rv : f64
      // Channel 3
      %i3l = arith.addi %lo0, %c60 : i32
      %i3h = arith.addi %hi0, %c60 : i32
      %l3 = arith.index_cast %i3l : i32 to index
      %h3 = arith.index_cast %i3h : i32 to index
      %d2l3 = tensor.extract %d2y_blk[%l3] : tensor<160xf64>
      %d2h3 = tensor.extract %d2y_blk[%h3] : tensor<160xf64>
      %ml3 = arith.cmpi eq, %lo0, %ch3 : i32
      %mh3 = arith.cmpi eq, %hi0, %ch3 : i32
      %yl3 = arith.select %ml3, %one, %zero : f64
      %yh3 = arith.select %mh3, %one, %zero : f64
      %ay3 = arith.mulf %a, %yl3 fastmath<contract> : f64
      %by3 = arith.mulf %b, %yh3 fastmath<contract> : f64
      %t13 = arith.addf %ay3, %by3 fastmath<contract> : f64
      %cd3 = arith.mulf %cw, %d2l3 fastmath<contract> : f64
      %dd3 = arith.mulf %dw, %d2h3 fastmath<contract> : f64
      %t23 = arith.addf %cd3, %dd3 fastmath<contract> : f64
      %p3  = arith.addf %t13, %t23 fastmath<contract> : f64
      %v3  = arith.select %sat, %ve3, %p3 : f64
      %th3 = arith.mulf %v3, %rv : f64
      // Channel 4
      %i4l = arith.addi %lo0, %c80 : i32
      %i4h = arith.addi %hi0, %c80 : i32
      %l4 = arith.index_cast %i4l : i32 to index
      %h4 = arith.index_cast %i4h : i32 to index
      %d2l4 = tensor.extract %d2y_blk[%l4] : tensor<160xf64>
      %d2h4 = tensor.extract %d2y_blk[%h4] : tensor<160xf64>
      %ml4 = arith.cmpi eq, %lo0, %ch4 : i32
      %mh4 = arith.cmpi eq, %hi0, %ch4 : i32
      %yl4 = arith.select %ml4, %one, %zero : f64
      %yh4 = arith.select %mh4, %one, %zero : f64
      %ay4 = arith.mulf %a, %yl4 fastmath<contract> : f64
      %by4 = arith.mulf %b, %yh4 fastmath<contract> : f64
      %t14 = arith.addf %ay4, %by4 fastmath<contract> : f64
      %cd4 = arith.mulf %cw, %d2l4 fastmath<contract> : f64
      %dd4 = arith.mulf %dw, %d2h4 fastmath<contract> : f64
      %t24 = arith.addf %cd4, %dd4 fastmath<contract> : f64
      %p4  = arith.addf %t14, %t24 fastmath<contract> : f64
      %v4  = arith.select %sat, %ve4, %p4 : f64
      %th4 = arith.mulf %v4, %rv : f64
      // Channel 5
      %i5l = arith.addi %lo0, %c100 : i32
      %i5h = arith.addi %hi0, %c100 : i32
      %l5 = arith.index_cast %i5l : i32 to index
      %h5 = arith.index_cast %i5h : i32 to index
      %d2l5 = tensor.extract %d2y_blk[%l5] : tensor<160xf64>
      %d2h5 = tensor.extract %d2y_blk[%h5] : tensor<160xf64>
      %ml5 = arith.cmpi eq, %lo0, %ch5 : i32
      %mh5 = arith.cmpi eq, %hi0, %ch5 : i32
      %yl5 = arith.select %ml5, %one, %zero : f64
      %yh5 = arith.select %mh5, %one, %zero : f64
      %ay5 = arith.mulf %a, %yl5 fastmath<contract> : f64
      %by5 = arith.mulf %b, %yh5 fastmath<contract> : f64
      %t15 = arith.addf %ay5, %by5 fastmath<contract> : f64
      %cd5 = arith.mulf %cw, %d2l5 fastmath<contract> : f64
      %dd5 = arith.mulf %dw, %d2h5 fastmath<contract> : f64
      %t25 = arith.addf %cd5, %dd5 fastmath<contract> : f64
      %p5  = arith.addf %t15, %t25 fastmath<contract> : f64
      %v5  = arith.select %sat, %ve5, %p5 : f64
      %th5 = arith.mulf %v5, %rv : f64
      // Channel 6
      %i6l = arith.addi %lo0, %c120 : i32
      %i6h = arith.addi %hi0, %c120 : i32
      %l6 = arith.index_cast %i6l : i32 to index
      %h6 = arith.index_cast %i6h : i32 to index
      %d2l6 = tensor.extract %d2y_blk[%l6] : tensor<160xf64>
      %d2h6 = tensor.extract %d2y_blk[%h6] : tensor<160xf64>
      %ml6 = arith.cmpi eq, %lo0, %ch6 : i32
      %mh6 = arith.cmpi eq, %hi0, %ch6 : i32
      %yl6 = arith.select %ml6, %one, %zero : f64
      %yh6 = arith.select %mh6, %one, %zero : f64
      %ay6 = arith.mulf %a, %yl6 fastmath<contract> : f64
      %by6 = arith.mulf %b, %yh6 fastmath<contract> : f64
      %t16 = arith.addf %ay6, %by6 fastmath<contract> : f64
      %cd6 = arith.mulf %cw, %d2l6 fastmath<contract> : f64
      %dd6 = arith.mulf %dw, %d2h6 fastmath<contract> : f64
      %t26 = arith.addf %cd6, %dd6 fastmath<contract> : f64
      %p6  = arith.addf %t16, %t26 fastmath<contract> : f64
      %v6  = arith.select %sat, %ve6, %p6 : f64
      %th6 = arith.mulf %v6, %rv : f64
      // Channel 7
      %i7l = arith.addi %lo0, %c140 : i32
      %i7h = arith.addi %hi0, %c140 : i32
      %l7 = arith.index_cast %i7l : i32 to index
      %h7 = arith.index_cast %i7h : i32 to index
      %d2l7 = tensor.extract %d2y_blk[%l7] : tensor<160xf64>
      %d2h7 = tensor.extract %d2y_blk[%h7] : tensor<160xf64>
      %ml7 = arith.cmpi eq, %lo0, %ch7 : i32
      %mh7 = arith.cmpi eq, %hi0, %ch7 : i32
      %yl7 = arith.select %ml7, %one, %zero : f64
      %yh7 = arith.select %mh7, %one, %zero : f64
      %ay7 = arith.mulf %a, %yl7 fastmath<contract> : f64
      %by7 = arith.mulf %b, %yh7 fastmath<contract> : f64
      %t17 = arith.addf %ay7, %by7 fastmath<contract> : f64
      %cd7 = arith.mulf %cw, %d2l7 fastmath<contract> : f64
      %dd7 = arith.mulf %dw, %d2h7 fastmath<contract> : f64
      %t27 = arith.addf %cd7, %dd7 fastmath<contract> : f64
      %p7  = arith.addf %t17, %t27 fastmath<contract> : f64
      %v7  = arith.select %sat, %ve7, %p7 : f64
      %th7 = arith.mulf %v7, %rv : f64
      linalg.yield %th0, %th1, %th2, %th3, %th4, %th5, %th6, %th7 : f64, f64, f64, f64, f64, f64, f64, f64
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
    return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7
      : tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
        tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>
  }

  func.func @vdw_spline_theta_b8_plane(
      %n_vec: index, %q_mesh: tensor<20xf64>, %d2y_blk: tensor<160xf64>,
      %q0: tensor<16777216xf64>, %rho: tensor<16777216xf64>, %bin: tensor<16777216xi32>, %ch0: i32,
      %out0: tensor<16777216xf64> {bufferization.writable = true},
      %out1: tensor<16777216xf64> {bufferization.writable = true},
      %out2: tensor<16777216xf64> {bufferization.writable = true},
      %out3: tensor<16777216xf64> {bufferization.writable = true},
      %out4: tensor<16777216xf64> {bufferization.writable = true},
      %out5: tensor<16777216xf64> {bufferization.writable = true},
      %out6: tensor<16777216xf64> {bufferization.writable = true},
      %out7: tensor<16777216xf64> {bufferization.writable = true}
  ) -> (tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>,
        tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>) {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 = scf.for %i0 = %c0 to %n_vec step %c64
        iter_args(%o0 = %out0, %o1 = %out1, %o2 = %out2, %o3 = %out3,
                  %o4 = %out4, %o5 = %out5, %o6 = %out6, %o7 = %out7)
        -> (tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>,
            tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>) {
      %q0_s  = tensor.extract_slice %q0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %rho_s = tensor.extract_slice %rho[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %bin_s = tensor.extract_slice %bin[%i0] [64] [1] : tensor<16777216xi32> to tensor<64xi32>
      %o0_s  = tensor.extract_slice %o0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o1_s  = tensor.extract_slice %o1[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o2_s  = tensor.extract_slice %o2[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o3_s  = tensor.extract_slice %o3[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o4_s  = tensor.extract_slice %o4[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o5_s  = tensor.extract_slice %o5[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o6_s  = tensor.extract_slice %o6[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %o7_s  = tensor.extract_slice %o7[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %t0, %t1, %t2, %t3, %t4, %t5, %t6, %t7 = func.call @vdw_spline_tile64_b8(
          %q_mesh, %d2y_blk, %q0_s, %rho_s, %bin_s, %ch0, %o0_s, %o1_s, %o2_s, %o3_s, %o4_s, %o5_s, %o6_s, %o7_s)
          : (tensor<20xf64>, tensor<160xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>, i32,
             tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
             tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
          -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
              tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      %n0 = tensor.insert_slice %t0 into %o0[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n1 = tensor.insert_slice %t1 into %o1[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n2 = tensor.insert_slice %t2 into %o2[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n3 = tensor.insert_slice %t3 into %o3[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n4 = tensor.insert_slice %t4 into %o4[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n5 = tensor.insert_slice %t5 into %o5[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n6 = tensor.insert_slice %t6 into %o6[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %n7 = tensor.insert_slice %t7 into %o7[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      scf.yield %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7
        : tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>,
          tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>
    }
    return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7
      : tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>,
        tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>, tensor<16777216xf64>
  }
}
