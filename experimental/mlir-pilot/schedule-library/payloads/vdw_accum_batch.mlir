// Real CP2K Region 2A (Backward): Multi-channel potential & hpot accumulation
// Directly mirrors CP2K `cp2k_vdw_accum_pot_plane` for B=4 channels simultaneously:
//   - Folds `spline_intervals_backward` (NaN -> 18; lo < 18 && q0 >= x[lo+1] -> lo + 1)
//     directly inside the shared producer, eliminating a 33.8 MB/rank DRAM sweep!
//   - Amortizes q0, dq0_drho, dq0_dgradrho, spline_bin, potential, hpot DRAM reads/writes
//     and shared (dq, dq_6, a, b, c, d, e, f, skip, mh) computation across 4 channels.
//   - Separate `_first` (overwrite, zero loads from pot/hpot -> eliminates 45 MB zeroing pass!)
//     and `_add` (accumulate) entry points, preserving ascending channel addition order.
//   - Reuses existing `mem_producer_consumer` Schedule Library across all 4 targets
//     (x86_avx512, x86_avx2, arm_sve, nvidia_gpu) with ZERO new transform or target LOC!

#map_1d = affine_map<(d0) -> (d0)>

module {

  // ---------------------------------------------------------------------------
  // B = 4 channels, 64-point tile kernel: FIRST batch (overwrites pot/hpot)
  // ---------------------------------------------------------------------------
  func.func @vdw_accum_tile64_b4_first(
      %q_mesh: tensor<20xf64>,
      %d2y_blk: tensor<80xf64>,
      %q0: tensor<64xf64>,
      %dr: tensor<64xf64>,
      %dg: tensor<64xf64>,
      %bin: tensor<64xi32>,
      %ch0: i32,
      %u0: tensor<64xf64>, %u1: tensor<64xf64>,
      %u2: tensor<64xf64>, %u3: tensor<64xf64>,
      %pot: tensor<64xf64> {bufferization.writable = true},
      %hpot: tensor<64xf64> {bufferization.writable = true}
  ) -> (tensor<64xf64>, tensor<64xf64>)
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
    %true_i1 = arith.constant true
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %three = arith.constant 3.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<20xf64>

    %ef = tensor.empty() : tensor<64xf64>
    %ei = tensor.empty() : tensor<64xi32>
    %eb = tensor.empty() : tensor<64xi1>

    // Producer: shared backward spline weights + folded spline_intervals_backward
    %a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%q0, %dr, %dg, %bin : tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>)
      outs(%ef, %ef, %ef, %ef, %ef, %ef, %ef, %ei, %eb, %eb :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)
      attrs = {pilot.role = "mem_producer"} {
    ^bb0(%qv: f64, %drv: f64, %dgv: f64, %braw: i32,
         %oa: f64, %ob: f64, %oc: f64, %od: f64, %oe: f64, %of: f64, %oidq: f64,
         %olo: i32, %osk: i1, %omh: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_cl0 = arith.maxsi %lo_sub, %c0 : i32
      %lo_fw  = arith.minsi %lo_cl0, %c18 : i32
      %hi_fw  = arith.addi %lo_fw, %c1 : i32
      %hif_idx = arith.index_cast %hi_fw : i32 to index
      %x_hif  = tensor.extract %q_mesh[%hif_idx] : tensor<20xf64>
      %is_nan = arith.cmpf uno, %qv, %qv : f64
      %lt_max = arith.cmpi slt, %lo_fw, %c18 : i32
      %ge_nxt = arith.cmpf oge, %qv, %x_hif : f64
      %bump   = arith.andi %lt_max, %ge_nxt : i1
      %lo_bmp = arith.select %bump, %hi_fw, %lo_fw : i32
      %lo0    = arith.select %is_nan, %c18, %lo_bmp : i32
      %hi0    = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo   = tensor.extract %q_mesh[%lo_idx] : tensor<20xf64>
      %q_hi   = tensor.extract %q_mesh[%hi_idx] : tensor<20xf64>
      %dq     = arith.subf %q_hi, %q_lo : f64
      %dq_6   = arith.divf %dq, %six : f64
      %inv_dq = arith.divf %one, %dq : f64
      %na     = arith.subf %q_hi, %qv : f64
      %nb     = arith.subf %qv, %q_lo : f64
      %a      = arith.divf %na, %dq : f64
      %b      = arith.divf %nb, %dq : f64
      %a2     = arith.mulf %a, %a : f64
      %b2     = arith.mulf %b, %b : f64
      %a3     = arith.mulf %a2, %a : f64
      %b3     = arith.mulf %b2, %b : f64
      %am     = arith.subf %a3, %a : f64
      %bm     = arith.subf %b3, %b : f64
      %amdq   = arith.mulf %am, %dq : f64
      %bmdq   = arith.mulf %bm, %dq : f64
      %cw     = arith.mulf %amdq, %dq_6 : f64
      %dw     = arith.mulf %bmdq, %dq_6 : f64
      %ta2    = arith.mulf %three, %a2 : f64
      %tb2    = arith.mulf %three, %b2 : f64
      %em     = arith.subf %ta2, %one : f64
      %fm     = arith.subf %tb2, %one : f64
      %ew     = arith.mulf %em, %dq_6 : f64
      %fw     = arith.mulf %fm, %dq_6 : f64
      %q_eq   = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq  = arith.cmpi eq, %lo0, %c18 : i32
      %dr_eq  = arith.cmpf oeq, %drv, %zero : f64
      %dg_eq  = arith.cmpf oeq, %dgv, %zero : f64
      %s1     = arith.andi %q_eq, %lo_eq : i1
      %s2     = arith.andi %dr_eq, %dg_eq : i1
      %skip   = arith.andi %s1, %s2 : i1
      %mh     = arith.cmpf une, %qv, %x_end : f64
      linalg.yield %a, %b, %cw, %dw, %ew, %fw, %inv_dq, %lo0, %skip, %mh
        : f64, f64, f64, f64, f64, f64, f64, i32, i1, i1
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)

    %ch1 = arith.addi %ch0, %c1 : i32
    %ch2 = arith.addi %ch0, %c2 : i32
    %ch3 = arith.addi %ch0, %c3 : i32
    %is_last0 = arith.cmpi eq, %ch0, %c19 : i32
    %is_last1 = arith.cmpi eq, %ch1, %c19 : i32
    %is_last2 = arith.cmpi eq, %ch2, %c19 : i32
    %is_last3 = arith.cmpi eq, %ch3, %c19 : i32

    // Consumer: sum all 4 channels in ascending order, write directly to pot/hpot (no old load!)
    %p_out, %h_out = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t,
          %dr, %dg, %u0, %u1, %u2, %u3 :
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>,
          tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      outs(%pot, %hpot : tensor<64xf64>, tensor<64xf64>)
      attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %ew: f64, %fw: f64, %idq: f64,
         %lo0: i32, %skip: i1, %mh: i1, %drv: f64, %dgv: f64,
         %uv0: f64, %uv1: f64, %uv2: f64, %uv3: f64, %po: f64, %ho: f64):
      %hi0 = arith.addi %lo0, %c1 : i32
      %not_sk = arith.xori %skip, %true_i1 : i1
      %do_h = arith.andi %not_sk, %mh : i1

      // Channel 0
      %l0 = arith.index_cast %lo0 : i32 to index
      %h0 = arith.index_cast %hi0 : i32 to index
      %d2l0 = tensor.extract %d2y_blk[%l0] : tensor<80xf64>
      %d2h0 = tensor.extract %d2y_blk[%h0] : tensor<80xf64>
      %ml0 = arith.cmpi eq, %lo0, %ch0 : i32
      %mh0 = arith.cmpi eq, %hi0, %ch0 : i32
      %yl0 = arith.select %ml0, %one, %zero : f64
      %yh0 = arith.select %mh0, %one, %zero : f64
      %yd0 = arith.subf %yh0, %yl0 : f64
      %dp00 = arith.mulf %yd0, %idq : f64
      %ed0 = arith.mulf %ew, %d2l0 fastmath<contract> : f64
      %dp01 = arith.subf %dp00, %ed0 fastmath<contract> : f64
      %fd0 = arith.mulf %fw, %d2h0 fastmath<contract> : f64
      %dP0 = arith.addf %dp01, %fd0 fastmath<contract> : f64
      %ay0 = arith.mulf %a, %yl0 fastmath<contract> : f64
      %by0 = arith.mulf %b, %yh0 fastmath<contract> : f64
      %p00 = arith.addf %ay0, %by0 fastmath<contract> : f64
      %cd0 = arith.mulf %cw, %d2l0 fastmath<contract> : f64
      %p01 = arith.addf %p00, %cd0 fastmath<contract> : f64
      %dd0 = arith.mulf %dw, %d2h0 fastmath<contract> : f64
      %P0  = arith.addf %p01, %dd0 fastmath<contract> : f64
      %dPdr0 = arith.mulf %dP0, %drv fastmath<contract> : f64
      %pt0 = arith.addf %P0, %dPdr0 fastmath<contract> : f64
      %pn0 = arith.mulf %uv0, %pt0 fastmath<contract> : f64
      %ps0 = arith.select %is_last0, %uv0, %zero : f64
      %pa0 = arith.select %skip, %ps0, %pn0 : f64
      %udp0 = arith.mulf %uv0, %dP0 : f64
      %pr0 = arith.mulf %udp0, %dgv : f64
      %ha0 = arith.select %do_h, %pr0, %zero : f64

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
      %yd1 = arith.subf %yh1, %yl1 : f64
      %dp10 = arith.mulf %yd1, %idq : f64
      %ed1 = arith.mulf %ew, %d2l1 fastmath<contract> : f64
      %dp11 = arith.subf %dp10, %ed1 fastmath<contract> : f64
      %fd1 = arith.mulf %fw, %d2h1 fastmath<contract> : f64
      %dP1 = arith.addf %dp11, %fd1 fastmath<contract> : f64
      %ay1 = arith.mulf %a, %yl1 fastmath<contract> : f64
      %by1 = arith.mulf %b, %yh1 fastmath<contract> : f64
      %p10 = arith.addf %ay1, %by1 fastmath<contract> : f64
      %cd1 = arith.mulf %cw, %d2l1 fastmath<contract> : f64
      %p11 = arith.addf %p10, %cd1 fastmath<contract> : f64
      %dd1 = arith.mulf %dw, %d2h1 fastmath<contract> : f64
      %P1  = arith.addf %p11, %dd1 fastmath<contract> : f64
      %dPdr1 = arith.mulf %dP1, %drv fastmath<contract> : f64
      %pt1 = arith.addf %P1, %dPdr1 fastmath<contract> : f64
      %pn1 = arith.mulf %uv1, %pt1 fastmath<contract> : f64
      %ps1 = arith.select %is_last1, %uv1, %zero : f64
      %pa1 = arith.select %skip, %ps1, %pn1 : f64
      %udp1 = arith.mulf %uv1, %dP1 : f64
      %pr1 = arith.mulf %udp1, %dgv : f64
      %ha1 = arith.select %do_h, %pr1, %zero : f64
      %acc_p1 = arith.addf %pa0, %pa1 : f64
      %acc_h1 = arith.addf %ha0, %ha1 : f64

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
      %yd2 = arith.subf %yh2, %yl2 : f64
      %dp20 = arith.mulf %yd2, %idq : f64
      %ed2 = arith.mulf %ew, %d2l2 fastmath<contract> : f64
      %dp21 = arith.subf %dp20, %ed2 fastmath<contract> : f64
      %fd2 = arith.mulf %fw, %d2h2 fastmath<contract> : f64
      %dP2 = arith.addf %dp21, %fd2 fastmath<contract> : f64
      %ay2 = arith.mulf %a, %yl2 fastmath<contract> : f64
      %by2 = arith.mulf %b, %yh2 fastmath<contract> : f64
      %p20 = arith.addf %ay2, %by2 fastmath<contract> : f64
      %cd2 = arith.mulf %cw, %d2l2 fastmath<contract> : f64
      %p21 = arith.addf %p20, %cd2 fastmath<contract> : f64
      %dd2 = arith.mulf %dw, %d2h2 fastmath<contract> : f64
      %P2  = arith.addf %p21, %dd2 fastmath<contract> : f64
      %dPdr2 = arith.mulf %dP2, %drv fastmath<contract> : f64
      %pt2 = arith.addf %P2, %dPdr2 fastmath<contract> : f64
      %pn2 = arith.mulf %uv2, %pt2 fastmath<contract> : f64
      %ps2 = arith.select %is_last2, %uv2, %zero : f64
      %pa2 = arith.select %skip, %ps2, %pn2 : f64
      %udp2 = arith.mulf %uv2, %dP2 : f64
      %pr2 = arith.mulf %udp2, %dgv : f64
      %ha2 = arith.select %do_h, %pr2, %zero : f64
      %acc_p2 = arith.addf %acc_p1, %pa2 : f64
      %acc_h2 = arith.addf %acc_h1, %ha2 : f64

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
      %yd3 = arith.subf %yh3, %yl3 : f64
      %dp30 = arith.mulf %yd3, %idq : f64
      %ed3 = arith.mulf %ew, %d2l3 fastmath<contract> : f64
      %dp31 = arith.subf %dp30, %ed3 fastmath<contract> : f64
      %fd3 = arith.mulf %fw, %d2h3 fastmath<contract> : f64
      %dP3 = arith.addf %dp31, %fd3 fastmath<contract> : f64
      %ay3 = arith.mulf %a, %yl3 fastmath<contract> : f64
      %by3 = arith.mulf %b, %yh3 fastmath<contract> : f64
      %p30 = arith.addf %ay3, %by3 fastmath<contract> : f64
      %cd3 = arith.mulf %cw, %d2l3 fastmath<contract> : f64
      %p31 = arith.addf %p30, %cd3 fastmath<contract> : f64
      %dd3 = arith.mulf %dw, %d2h3 fastmath<contract> : f64
      %P3  = arith.addf %p31, %dd3 fastmath<contract> : f64
      %dPdr3 = arith.mulf %dP3, %drv fastmath<contract> : f64
      %pt3 = arith.addf %P3, %dPdr3 fastmath<contract> : f64
      %pn3 = arith.mulf %uv3, %pt3 fastmath<contract> : f64
      %ps3 = arith.select %is_last3, %uv3, %zero : f64
      %pa3 = arith.select %skip, %ps3, %pn3 : f64
      %udp3 = arith.mulf %uv3, %dP3 : f64
      %pr3 = arith.mulf %udp3, %dgv : f64
      %ha3 = arith.select %do_h, %pr3, %zero : f64
      %acc_p3 = arith.addf %acc_p2, %pa3 : f64
      %acc_h3 = arith.addf %acc_h2, %ha3 : f64

      linalg.yield %acc_p3, %acc_h3 : f64, f64
    } -> (tensor<64xf64>, tensor<64xf64>)

    return %p_out, %h_out : tensor<64xf64>, tensor<64xf64>
  }

  // ---------------------------------------------------------------------------
  // B = 4 channels, 64-point tile kernel: SUBSEQUENT batch (accumulates into pot/hpot)
  // ---------------------------------------------------------------------------
  func.func @vdw_accum_tile64_b4_add(
      %q_mesh: tensor<20xf64>,
      %d2y_blk: tensor<80xf64>,
      %q0: tensor<64xf64>,
      %dr: tensor<64xf64>,
      %dg: tensor<64xf64>,
      %bin: tensor<64xi32>,
      %ch0: i32,
      %u0: tensor<64xf64>, %u1: tensor<64xf64>,
      %u2: tensor<64xf64>, %u3: tensor<64xf64>,
      %pot: tensor<64xf64> {bufferization.writable = true},
      %hpot: tensor<64xf64> {bufferization.writable = true}
  ) -> (tensor<64xf64>, tensor<64xf64>)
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
    %true_i1 = arith.constant true
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %three = arith.constant 3.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<20xf64>

    %ef = tensor.empty() : tensor<64xf64>
    %ei = tensor.empty() : tensor<64xi32>
    %eb = tensor.empty() : tensor<64xi1>

    %a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%q0, %dr, %dg, %bin : tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>)
      outs(%ef, %ef, %ef, %ef, %ef, %ef, %ef, %ei, %eb, %eb :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)
      attrs = {pilot.role = "mem_producer"} {
    ^bb0(%qv: f64, %drv: f64, %dgv: f64, %braw: i32,
         %oa: f64, %ob: f64, %oc: f64, %od: f64, %oe: f64, %of: f64, %oidq: f64,
         %olo: i32, %osk: i1, %omh: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_cl0 = arith.maxsi %lo_sub, %c0 : i32
      %lo_fw  = arith.minsi %lo_cl0, %c18 : i32
      %hi_fw  = arith.addi %lo_fw, %c1 : i32
      %hif_idx = arith.index_cast %hi_fw : i32 to index
      %x_hif  = tensor.extract %q_mesh[%hif_idx] : tensor<20xf64>
      %is_nan = arith.cmpf uno, %qv, %qv : f64
      %lt_max = arith.cmpi slt, %lo_fw, %c18 : i32
      %ge_nxt = arith.cmpf oge, %qv, %x_hif : f64
      %bump   = arith.andi %lt_max, %ge_nxt : i1
      %lo_bmp = arith.select %bump, %hi_fw, %lo_fw : i32
      %lo0    = arith.select %is_nan, %c18, %lo_bmp : i32
      %hi0    = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo   = tensor.extract %q_mesh[%lo_idx] : tensor<20xf64>
      %q_hi   = tensor.extract %q_mesh[%hi_idx] : tensor<20xf64>
      %dq     = arith.subf %q_hi, %q_lo : f64
      %dq_6   = arith.divf %dq, %six : f64
      %inv_dq = arith.divf %one, %dq : f64
      %na     = arith.subf %q_hi, %qv : f64
      %nb     = arith.subf %qv, %q_lo : f64
      %a      = arith.divf %na, %dq : f64
      %b      = arith.divf %nb, %dq : f64
      %a2     = arith.mulf %a, %a : f64
      %b2     = arith.mulf %b, %b : f64
      %a3     = arith.mulf %a2, %a : f64
      %b3     = arith.mulf %b2, %b : f64
      %am     = arith.subf %a3, %a : f64
      %bm     = arith.subf %b3, %b : f64
      %amdq   = arith.mulf %am, %dq : f64
      %bmdq   = arith.mulf %bm, %dq : f64
      %cw     = arith.mulf %amdq, %dq_6 : f64
      %dw     = arith.mulf %bmdq, %dq_6 : f64
      %ta2    = arith.mulf %three, %a2 : f64
      %tb2    = arith.mulf %three, %b2 : f64
      %em     = arith.subf %ta2, %one : f64
      %fm     = arith.subf %tb2, %one : f64
      %ew     = arith.mulf %em, %dq_6 : f64
      %fw     = arith.mulf %fm, %dq_6 : f64
      %q_eq   = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq  = arith.cmpi eq, %lo0, %c18 : i32
      %dr_eq  = arith.cmpf oeq, %drv, %zero : f64
      %dg_eq  = arith.cmpf oeq, %dgv, %zero : f64
      %s1     = arith.andi %q_eq, %lo_eq : i1
      %s2     = arith.andi %dr_eq, %dg_eq : i1
      %skip   = arith.andi %s1, %s2 : i1
      %mh     = arith.cmpf une, %qv, %x_end : f64
      linalg.yield %a, %b, %cw, %dw, %ew, %fw, %inv_dq, %lo0, %skip, %mh
        : f64, f64, f64, f64, f64, f64, f64, i32, i1, i1
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)

    %ch1 = arith.addi %ch0, %c1 : i32
    %ch2 = arith.addi %ch0, %c2 : i32
    %ch3 = arith.addi %ch0, %c3 : i32
    %is_last0 = arith.cmpi eq, %ch0, %c19 : i32
    %is_last1 = arith.cmpi eq, %ch1, %c19 : i32
    %is_last2 = arith.cmpi eq, %ch2, %c19 : i32
    %is_last3 = arith.cmpi eq, %ch3, %c19 : i32

    %p_out, %h_out = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t,
          %dr, %dg, %u0, %u1, %u2, %u3 :
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>,
          tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      outs(%pot, %hpot : tensor<64xf64>, tensor<64xf64>)
      attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %ew: f64, %fw: f64, %idq: f64,
         %lo0: i32, %skip: i1, %mh: i1, %drv: f64, %dgv: f64,
         %uv0: f64, %uv1: f64, %uv2: f64, %uv3: f64, %po: f64, %ho: f64):
      %hi0 = arith.addi %lo0, %c1 : i32
      %not_sk = arith.xori %skip, %true_i1 : i1
      %do_h = arith.andi %not_sk, %mh : i1

      // Channel 0
      %l0 = arith.index_cast %lo0 : i32 to index
      %h0 = arith.index_cast %hi0 : i32 to index
      %d2l0 = tensor.extract %d2y_blk[%l0] : tensor<80xf64>
      %d2h0 = tensor.extract %d2y_blk[%h0] : tensor<80xf64>
      %ml0 = arith.cmpi eq, %lo0, %ch0 : i32
      %mh0 = arith.cmpi eq, %hi0, %ch0 : i32
      %yl0 = arith.select %ml0, %one, %zero : f64
      %yh0 = arith.select %mh0, %one, %zero : f64
      %yd0 = arith.subf %yh0, %yl0 : f64
      %dp00 = arith.mulf %yd0, %idq : f64
      %ed0 = arith.mulf %ew, %d2l0 fastmath<contract> : f64
      %dp01 = arith.subf %dp00, %ed0 fastmath<contract> : f64
      %fd0 = arith.mulf %fw, %d2h0 fastmath<contract> : f64
      %dP0 = arith.addf %dp01, %fd0 fastmath<contract> : f64
      %ay0 = arith.mulf %a, %yl0 fastmath<contract> : f64
      %by0 = arith.mulf %b, %yh0 fastmath<contract> : f64
      %p00 = arith.addf %ay0, %by0 fastmath<contract> : f64
      %cd0 = arith.mulf %cw, %d2l0 fastmath<contract> : f64
      %p01 = arith.addf %p00, %cd0 fastmath<contract> : f64
      %dd0 = arith.mulf %dw, %d2h0 fastmath<contract> : f64
      %P0  = arith.addf %p01, %dd0 fastmath<contract> : f64
      %dPdr0 = arith.mulf %dP0, %drv fastmath<contract> : f64
      %pt0 = arith.addf %P0, %dPdr0 fastmath<contract> : f64
      %pn0 = arith.mulf %uv0, %pt0 fastmath<contract> : f64
      %ps0 = arith.select %is_last0, %uv0, %zero : f64
      %pa0 = arith.select %skip, %ps0, %pn0 : f64
      %udp0 = arith.mulf %uv0, %dP0 : f64
      %pr0 = arith.mulf %udp0, %dgv : f64
      %ha0 = arith.select %do_h, %pr0, %zero : f64
      %acc_p0 = arith.addf %po, %pa0 : f64
      %acc_h0 = arith.addf %ho, %ha0 : f64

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
      %yd1 = arith.subf %yh1, %yl1 : f64
      %dp10 = arith.mulf %yd1, %idq : f64
      %ed1 = arith.mulf %ew, %d2l1 fastmath<contract> : f64
      %dp11 = arith.subf %dp10, %ed1 fastmath<contract> : f64
      %fd1 = arith.mulf %fw, %d2h1 fastmath<contract> : f64
      %dP1 = arith.addf %dp11, %fd1 fastmath<contract> : f64
      %ay1 = arith.mulf %a, %yl1 fastmath<contract> : f64
      %by1 = arith.mulf %b, %yh1 fastmath<contract> : f64
      %p10 = arith.addf %ay1, %by1 fastmath<contract> : f64
      %cd1 = arith.mulf %cw, %d2l1 fastmath<contract> : f64
      %p11 = arith.addf %p10, %cd1 fastmath<contract> : f64
      %dd1 = arith.mulf %dw, %d2h1 fastmath<contract> : f64
      %P1  = arith.addf %p11, %dd1 fastmath<contract> : f64
      %dPdr1 = arith.mulf %dP1, %drv fastmath<contract> : f64
      %pt1 = arith.addf %P1, %dPdr1 fastmath<contract> : f64
      %pn1 = arith.mulf %uv1, %pt1 fastmath<contract> : f64
      %ps1 = arith.select %is_last1, %uv1, %zero : f64
      %pa1 = arith.select %skip, %ps1, %pn1 : f64
      %udp1 = arith.mulf %uv1, %dP1 : f64
      %pr1 = arith.mulf %udp1, %dgv : f64
      %ha1 = arith.select %do_h, %pr1, %zero : f64
      %acc_p1 = arith.addf %acc_p0, %pa1 : f64
      %acc_h1 = arith.addf %acc_h0, %ha1 : f64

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
      %yd2 = arith.subf %yh2, %yl2 : f64
      %dp20 = arith.mulf %yd2, %idq : f64
      %ed2 = arith.mulf %ew, %d2l2 fastmath<contract> : f64
      %dp21 = arith.subf %dp20, %ed2 fastmath<contract> : f64
      %fd2 = arith.mulf %fw, %d2h2 fastmath<contract> : f64
      %dP2 = arith.addf %dp21, %fd2 fastmath<contract> : f64
      %ay2 = arith.mulf %a, %yl2 fastmath<contract> : f64
      %by2 = arith.mulf %b, %yh2 fastmath<contract> : f64
      %p20 = arith.addf %ay2, %by2 fastmath<contract> : f64
      %cd2 = arith.mulf %cw, %d2l2 fastmath<contract> : f64
      %p21 = arith.addf %p20, %cd2 fastmath<contract> : f64
      %dd2 = arith.mulf %dw, %d2h2 fastmath<contract> : f64
      %P2  = arith.addf %p21, %dd2 fastmath<contract> : f64
      %dPdr2 = arith.mulf %dP2, %drv fastmath<contract> : f64
      %pt2 = arith.addf %P2, %dPdr2 fastmath<contract> : f64
      %pn2 = arith.mulf %uv2, %pt2 fastmath<contract> : f64
      %ps2 = arith.select %is_last2, %uv2, %zero : f64
      %pa2 = arith.select %skip, %ps2, %pn2 : f64
      %udp2 = arith.mulf %uv2, %dP2 : f64
      %pr2 = arith.mulf %udp2, %dgv : f64
      %ha2 = arith.select %do_h, %pr2, %zero : f64
      %acc_p2 = arith.addf %acc_p1, %pa2 : f64
      %acc_h2 = arith.addf %acc_h1, %ha2 : f64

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
      %yd3 = arith.subf %yh3, %yl3 : f64
      %dp30 = arith.mulf %yd3, %idq : f64
      %ed3 = arith.mulf %ew, %d2l3 fastmath<contract> : f64
      %dp31 = arith.subf %dp30, %ed3 fastmath<contract> : f64
      %fd3 = arith.mulf %fw, %d2h3 fastmath<contract> : f64
      %dP3 = arith.addf %dp31, %fd3 fastmath<contract> : f64
      %ay3 = arith.mulf %a, %yl3 fastmath<contract> : f64
      %by3 = arith.mulf %b, %yh3 fastmath<contract> : f64
      %p30 = arith.addf %ay3, %by3 fastmath<contract> : f64
      %cd3 = arith.mulf %cw, %d2l3 fastmath<contract> : f64
      %p31 = arith.addf %p30, %cd3 fastmath<contract> : f64
      %dd3 = arith.mulf %dw, %d2h3 fastmath<contract> : f64
      %P3  = arith.addf %p31, %dd3 fastmath<contract> : f64
      %dPdr3 = arith.mulf %dP3, %drv fastmath<contract> : f64
      %pt3 = arith.addf %P3, %dPdr3 fastmath<contract> : f64
      %pn3 = arith.mulf %uv3, %pt3 fastmath<contract> : f64
      %ps3 = arith.select %is_last3, %uv3, %zero : f64
      %pa3 = arith.select %skip, %ps3, %pn3 : f64
      %udp3 = arith.mulf %uv3, %dP3 : f64
      %pr3 = arith.mulf %udp3, %dgv : f64
      %ha3 = arith.select %do_h, %pr3, %zero : f64
      %acc_p3 = arith.addf %acc_p2, %pa3 : f64
      %acc_h3 = arith.addf %acc_h2, %ha3 : f64

      linalg.yield %acc_p3, %acc_h3 : f64, f64
    } -> (tensor<64xf64>, tensor<64xf64>)

    return %p_out, %h_out : tensor<64xf64>, tensor<64xf64>
  }

  // ---------------------------------------------------------------------------
  // Full-plane dynamic drivers (inlined by buffer_elimination --inline)
  // ---------------------------------------------------------------------------
  func.func @vdw_accum_pot_b4_first_plane(
      %n_vec: index,
      %q_mesh: tensor<20xf64>, %d2y_blk: tensor<80xf64>,
      %q0: tensor<16777216xf64>, %dr: tensor<16777216xf64>,
      %dg: tensor<16777216xf64>, %bin: tensor<16777216xi32>,
      %ch0: i32,
      %u0: tensor<16777216xf64>, %u1: tensor<16777216xf64>,
      %u2: tensor<16777216xf64>, %u3: tensor<16777216xf64>,
      %pot: tensor<16777216xf64> {bufferization.writable = true},
      %hpot: tensor<16777216xf64> {bufferization.writable = true}
  ) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %pr, %hr = scf.for %i0 = %c0 to %n_vec step %c64
        iter_args(%pc = %pot, %hc = %hpot) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
      %q0_s = tensor.extract_slice %q0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dr_s = tensor.extract_slice %dr[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dg_s = tensor.extract_slice %dg[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %bn_s = tensor.extract_slice %bin[%i0] [64] [1] : tensor<16777216xi32> to tensor<64xi32>
      %u0_s = tensor.extract_slice %u0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u1_s = tensor.extract_slice %u1[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u2_s = tensor.extract_slice %u2[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u3_s = tensor.extract_slice %u3[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %p_s  = tensor.extract_slice %pc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %h_s  = tensor.extract_slice %hc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %pn, %hn = func.call @vdw_accum_tile64_b4_first(
          %q_mesh, %d2y_blk, %q0_s, %dr_s, %dg_s, %bn_s, %ch0, %u0_s, %u1_s, %u2_s, %u3_s, %p_s, %h_s)
          : (tensor<20xf64>, tensor<80xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>,
             i32, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
             tensor<64xf64>, tensor<64xf64>) -> (tensor<64xf64>, tensor<64xf64>)
      %p_ins = tensor.insert_slice %pn into %pc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %h_ins = tensor.insert_slice %hn into %hc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      scf.yield %p_ins, %h_ins : tensor<16777216xf64>, tensor<16777216xf64>
    }
    return %pr, %hr : tensor<16777216xf64>, tensor<16777216xf64>
  }

  func.func @vdw_accum_pot_b4_add_plane(
      %n_vec: index,
      %q_mesh: tensor<20xf64>, %d2y_blk: tensor<80xf64>,
      %q0: tensor<16777216xf64>, %dr: tensor<16777216xf64>,
      %dg: tensor<16777216xf64>, %bin: tensor<16777216xi32>,
      %ch0: i32,
      %u0: tensor<16777216xf64>, %u1: tensor<16777216xf64>,
      %u2: tensor<16777216xf64>, %u3: tensor<16777216xf64>,
      %pot: tensor<16777216xf64> {bufferization.writable = true},
      %hpot: tensor<16777216xf64> {bufferization.writable = true}
  ) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %pr, %hr = scf.for %i0 = %c0 to %n_vec step %c64
        iter_args(%pc = %pot, %hc = %hpot) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
      %q0_s = tensor.extract_slice %q0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dr_s = tensor.extract_slice %dr[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dg_s = tensor.extract_slice %dg[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %bn_s = tensor.extract_slice %bin[%i0] [64] [1] : tensor<16777216xi32> to tensor<64xi32>
      %u0_s = tensor.extract_slice %u0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u1_s = tensor.extract_slice %u1[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u2_s = tensor.extract_slice %u2[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u3_s = tensor.extract_slice %u3[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %p_s  = tensor.extract_slice %pc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %h_s  = tensor.extract_slice %hc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %pn, %hn = func.call @vdw_accum_tile64_b4_add(
          %q_mesh, %d2y_blk, %q0_s, %dr_s, %dg_s, %bn_s, %ch0, %u0_s, %u1_s, %u2_s, %u3_s, %p_s, %h_s)
          : (tensor<20xf64>, tensor<80xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>,
             i32, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
             tensor<64xf64>, tensor<64xf64>) -> (tensor<64xf64>, tensor<64xf64>)
      %p_ins = tensor.insert_slice %pn into %pc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %h_ins = tensor.insert_slice %hn into %hc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      scf.yield %p_ins, %h_ins : tensor<16777216xf64>, tensor<16777216xf64>
    }
    return %pr, %hr : tensor<16777216xf64>, tensor<16777216xf64>
  }

  func.func @vdw_accum_tile64_b8_first(
      %q_mesh: tensor<20xf64>, %d2y_blk: tensor<160xf64>,
      %q0: tensor<64xf64>, %dr: tensor<64xf64>, %dg: tensor<64xf64>, %bin: tensor<64xi32>, %ch0: i32,
      %u0: tensor<64xf64>, %u1: tensor<64xf64>, %u2: tensor<64xf64>, %u3: tensor<64xf64>,
      %u4: tensor<64xf64>, %u5: tensor<64xf64>, %u6: tensor<64xf64>, %u7: tensor<64xf64>,
      %pot: tensor<64xf64> {bufferization.writable = true},
      %hpot: tensor<64xf64> {bufferization.writable = true}
  ) -> (tensor<64xf64>, tensor<64xf64>)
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
    %true_i1 = arith.constant true
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %three = arith.constant 3.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<20xf64>
    %ef = tensor.empty() : tensor<64xf64>
    %ei = tensor.empty() : tensor<64xi32>
    %eb = tensor.empty() : tensor<64xi1>

    %a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%q0, %dr, %dg, %bin : tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>)
      outs(%ef, %ef, %ef, %ef, %ef, %ef, %ef, %ei, %eb, %eb :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)
      attrs = {pilot.role = "mem_producer"} {
    ^bb0(%qv: f64, %drv: f64, %dgv: f64, %braw: i32,
         %oa: f64, %ob: f64, %oc: f64, %od: f64, %oe: f64, %of: f64, %oidq: f64,
         %olo: i32, %osk: i1, %omh: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_cl0 = arith.maxsi %lo_sub, %c0 : i32
      %lo_fw  = arith.minsi %lo_cl0, %c18 : i32
      %hi_fw  = arith.addi %lo_fw, %c1 : i32
      %hif_idx = arith.index_cast %hi_fw : i32 to index
      %x_hif  = tensor.extract %q_mesh[%hif_idx] : tensor<20xf64>
      %is_nan = arith.cmpf uno, %qv, %qv : f64
      %lt_max = arith.cmpi slt, %lo_fw, %c18 : i32
      %ge_nxt = arith.cmpf oge, %qv, %x_hif : f64
      %bump   = arith.andi %lt_max, %ge_nxt : i1
      %lo_bmp = arith.select %bump, %hi_fw, %lo_fw : i32
      %lo0    = arith.select %is_nan, %c18, %lo_bmp : i32
      %hi0    = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo   = tensor.extract %q_mesh[%lo_idx] : tensor<20xf64>
      %q_hi   = tensor.extract %q_mesh[%hi_idx] : tensor<20xf64>
      %dq     = arith.subf %q_hi, %q_lo : f64
      %dq_6   = arith.divf %dq, %six : f64
      %inv_dq = arith.divf %one, %dq : f64
      %na     = arith.subf %q_hi, %qv : f64
      %nb     = arith.subf %qv, %q_lo : f64
      %a      = arith.divf %na, %dq : f64
      %b      = arith.divf %nb, %dq : f64
      %a2     = arith.mulf %a, %a : f64
      %b2     = arith.mulf %b, %b : f64
      %a3     = arith.mulf %a2, %a : f64
      %b3     = arith.mulf %b2, %b : f64
      %am     = arith.subf %a3, %a : f64
      %bm     = arith.subf %b3, %b : f64
      %amdq   = arith.mulf %am, %dq : f64
      %bmdq   = arith.mulf %bm, %dq : f64
      %cw     = arith.mulf %amdq, %dq_6 : f64
      %dw     = arith.mulf %bmdq, %dq_6 : f64
      %ta2    = arith.mulf %three, %a2 : f64
      %tb2    = arith.mulf %three, %b2 : f64
      %em     = arith.subf %ta2, %one : f64
      %fm     = arith.subf %tb2, %one : f64
      %ew     = arith.mulf %em, %dq_6 : f64
      %fw     = arith.mulf %fm, %dq_6 : f64
      %q_eq   = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq  = arith.cmpi eq, %lo0, %c18 : i32
      %dr_eq  = arith.cmpf oeq, %drv, %zero : f64
      %dg_eq  = arith.cmpf oeq, %dgv, %zero : f64
      %s1     = arith.andi %q_eq, %lo_eq : i1
      %s2     = arith.andi %dr_eq, %dg_eq : i1
      %skip   = arith.andi %s1, %s2 : i1
      %mh     = arith.cmpf une, %qv, %x_end : f64
      linalg.yield %a, %b, %cw, %dw, %ew, %fw, %inv_dq, %lo0, %skip, %mh
        : f64, f64, f64, f64, f64, f64, f64, i32, i1, i1
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)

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

    %p_out, %h_out = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t,
          %dr, %dg, %u0, %u1, %u2, %u3, %u4, %u5, %u6, %u7 :
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>,
          tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      outs(%pot, %hpot : tensor<64xf64>, tensor<64xf64>)
      attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %ew: f64, %fw: f64, %idq: f64,
         %lo0: i32, %skip: i1, %mh: i1, %drv: f64, %dgv: f64,
         %uv0: f64, %uv1: f64, %uv2: f64, %uv3: f64,
         %uv4: f64, %uv5: f64, %uv6: f64, %uv7: f64, %po: f64, %ho: f64):
      %hi0 = arith.addi %lo0, %c1 : i32
      %not_sk = arith.xori %skip, %true_i1 : i1
      %do_h = arith.andi %not_sk, %mh : i1
      // Channel 0
      %l0 = arith.index_cast %lo0 : i32 to index
      %h0 = arith.index_cast %hi0 : i32 to index
      %d2l0 = tensor.extract %d2y_blk[%l0] : tensor<160xf64>
      %d2h0 = tensor.extract %d2y_blk[%h0] : tensor<160xf64>
      %ml0 = arith.cmpi eq, %lo0, %ch0 : i32
      %mh0 = arith.cmpi eq, %hi0, %ch0 : i32
      %yl0 = arith.select %ml0, %one, %zero : f64
      %yh0 = arith.select %mh0, %one, %zero : f64
      %yd0 = arith.subf %yh0, %yl0 : f64
      %dp00 = arith.mulf %yd0, %idq : f64
      %ed0 = arith.mulf %ew, %d2l0 fastmath<contract> : f64
      %dp01 = arith.subf %dp00, %ed0 fastmath<contract> : f64
      %fd0 = arith.mulf %fw, %d2h0 fastmath<contract> : f64
      %dP0 = arith.addf %dp01, %fd0 fastmath<contract> : f64
      %ay0 = arith.mulf %a, %yl0 fastmath<contract> : f64
      %by0 = arith.mulf %b, %yh0 fastmath<contract> : f64
      %p00 = arith.addf %ay0, %by0 fastmath<contract> : f64
      %cd0 = arith.mulf %cw, %d2l0 fastmath<contract> : f64
      %p01 = arith.addf %p00, %cd0 fastmath<contract> : f64
      %dd0 = arith.mulf %dw, %d2h0 fastmath<contract> : f64
      %P0  = arith.addf %p01, %dd0 fastmath<contract> : f64
      %dPdr0 = arith.mulf %dP0, %drv fastmath<contract> : f64
      %pt0 = arith.addf %P0, %dPdr0 fastmath<contract> : f64
      %pn0 = arith.mulf %uv0, %pt0 fastmath<contract> : f64
      %ps0 = arith.select %is_last0, %uv0, %zero : f64
      %pa0 = arith.select %skip, %ps0, %pn0 : f64
      %udp0 = arith.mulf %uv0, %dP0 : f64
      %pr0 = arith.mulf %udp0, %dgv : f64
      %ha0 = arith.select %do_h, %pr0, %zero : f64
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
      %yd1 = arith.subf %yh1, %yl1 : f64
      %dp10 = arith.mulf %yd1, %idq : f64
      %ed1 = arith.mulf %ew, %d2l1 fastmath<contract> : f64
      %dp11 = arith.subf %dp10, %ed1 fastmath<contract> : f64
      %fd1 = arith.mulf %fw, %d2h1 fastmath<contract> : f64
      %dP1 = arith.addf %dp11, %fd1 fastmath<contract> : f64
      %ay1 = arith.mulf %a, %yl1 fastmath<contract> : f64
      %by1 = arith.mulf %b, %yh1 fastmath<contract> : f64
      %p10 = arith.addf %ay1, %by1 fastmath<contract> : f64
      %cd1 = arith.mulf %cw, %d2l1 fastmath<contract> : f64
      %p11 = arith.addf %p10, %cd1 fastmath<contract> : f64
      %dd1 = arith.mulf %dw, %d2h1 fastmath<contract> : f64
      %P1  = arith.addf %p11, %dd1 fastmath<contract> : f64
      %dPdr1 = arith.mulf %dP1, %drv fastmath<contract> : f64
      %pt1 = arith.addf %P1, %dPdr1 fastmath<contract> : f64
      %pn1 = arith.mulf %uv1, %pt1 fastmath<contract> : f64
      %ps1 = arith.select %is_last1, %uv1, %zero : f64
      %pa1 = arith.select %skip, %ps1, %pn1 : f64
      %udp1 = arith.mulf %uv1, %dP1 : f64
      %pr1 = arith.mulf %udp1, %dgv : f64
      %ha1 = arith.select %do_h, %pr1, %zero : f64
      %acc_p1 = arith.addf %pa0, %pa1 : f64
      %acc_h1 = arith.addf %ha0, %ha1 : f64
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
      %yd2 = arith.subf %yh2, %yl2 : f64
      %dp20 = arith.mulf %yd2, %idq : f64
      %ed2 = arith.mulf %ew, %d2l2 fastmath<contract> : f64
      %dp21 = arith.subf %dp20, %ed2 fastmath<contract> : f64
      %fd2 = arith.mulf %fw, %d2h2 fastmath<contract> : f64
      %dP2 = arith.addf %dp21, %fd2 fastmath<contract> : f64
      %ay2 = arith.mulf %a, %yl2 fastmath<contract> : f64
      %by2 = arith.mulf %b, %yh2 fastmath<contract> : f64
      %p20 = arith.addf %ay2, %by2 fastmath<contract> : f64
      %cd2 = arith.mulf %cw, %d2l2 fastmath<contract> : f64
      %p21 = arith.addf %p20, %cd2 fastmath<contract> : f64
      %dd2 = arith.mulf %dw, %d2h2 fastmath<contract> : f64
      %P2  = arith.addf %p21, %dd2 fastmath<contract> : f64
      %dPdr2 = arith.mulf %dP2, %drv fastmath<contract> : f64
      %pt2 = arith.addf %P2, %dPdr2 fastmath<contract> : f64
      %pn2 = arith.mulf %uv2, %pt2 fastmath<contract> : f64
      %ps2 = arith.select %is_last2, %uv2, %zero : f64
      %pa2 = arith.select %skip, %ps2, %pn2 : f64
      %udp2 = arith.mulf %uv2, %dP2 : f64
      %pr2 = arith.mulf %udp2, %dgv : f64
      %ha2 = arith.select %do_h, %pr2, %zero : f64
      %acc_p2 = arith.addf %acc_p1, %pa2 : f64
      %acc_h2 = arith.addf %acc_h1, %ha2 : f64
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
      %yd3 = arith.subf %yh3, %yl3 : f64
      %dp30 = arith.mulf %yd3, %idq : f64
      %ed3 = arith.mulf %ew, %d2l3 fastmath<contract> : f64
      %dp31 = arith.subf %dp30, %ed3 fastmath<contract> : f64
      %fd3 = arith.mulf %fw, %d2h3 fastmath<contract> : f64
      %dP3 = arith.addf %dp31, %fd3 fastmath<contract> : f64
      %ay3 = arith.mulf %a, %yl3 fastmath<contract> : f64
      %by3 = arith.mulf %b, %yh3 fastmath<contract> : f64
      %p30 = arith.addf %ay3, %by3 fastmath<contract> : f64
      %cd3 = arith.mulf %cw, %d2l3 fastmath<contract> : f64
      %p31 = arith.addf %p30, %cd3 fastmath<contract> : f64
      %dd3 = arith.mulf %dw, %d2h3 fastmath<contract> : f64
      %P3  = arith.addf %p31, %dd3 fastmath<contract> : f64
      %dPdr3 = arith.mulf %dP3, %drv fastmath<contract> : f64
      %pt3 = arith.addf %P3, %dPdr3 fastmath<contract> : f64
      %pn3 = arith.mulf %uv3, %pt3 fastmath<contract> : f64
      %ps3 = arith.select %is_last3, %uv3, %zero : f64
      %pa3 = arith.select %skip, %ps3, %pn3 : f64
      %udp3 = arith.mulf %uv3, %dP3 : f64
      %pr3 = arith.mulf %udp3, %dgv : f64
      %ha3 = arith.select %do_h, %pr3, %zero : f64
      %acc_p3 = arith.addf %acc_p2, %pa3 : f64
      %acc_h3 = arith.addf %acc_h2, %ha3 : f64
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
      %yd4 = arith.subf %yh4, %yl4 : f64
      %dp40 = arith.mulf %yd4, %idq : f64
      %ed4 = arith.mulf %ew, %d2l4 fastmath<contract> : f64
      %dp41 = arith.subf %dp40, %ed4 fastmath<contract> : f64
      %fd4 = arith.mulf %fw, %d2h4 fastmath<contract> : f64
      %dP4 = arith.addf %dp41, %fd4 fastmath<contract> : f64
      %ay4 = arith.mulf %a, %yl4 fastmath<contract> : f64
      %by4 = arith.mulf %b, %yh4 fastmath<contract> : f64
      %p40 = arith.addf %ay4, %by4 fastmath<contract> : f64
      %cd4 = arith.mulf %cw, %d2l4 fastmath<contract> : f64
      %p41 = arith.addf %p40, %cd4 fastmath<contract> : f64
      %dd4 = arith.mulf %dw, %d2h4 fastmath<contract> : f64
      %P4  = arith.addf %p41, %dd4 fastmath<contract> : f64
      %dPdr4 = arith.mulf %dP4, %drv fastmath<contract> : f64
      %pt4 = arith.addf %P4, %dPdr4 fastmath<contract> : f64
      %pn4 = arith.mulf %uv4, %pt4 fastmath<contract> : f64
      %ps4 = arith.select %is_last4, %uv4, %zero : f64
      %pa4 = arith.select %skip, %ps4, %pn4 : f64
      %udp4 = arith.mulf %uv4, %dP4 : f64
      %pr4 = arith.mulf %udp4, %dgv : f64
      %ha4 = arith.select %do_h, %pr4, %zero : f64
      %acc_p4 = arith.addf %acc_p3, %pa4 : f64
      %acc_h4 = arith.addf %acc_h3, %ha4 : f64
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
      %yd5 = arith.subf %yh5, %yl5 : f64
      %dp50 = arith.mulf %yd5, %idq : f64
      %ed5 = arith.mulf %ew, %d2l5 fastmath<contract> : f64
      %dp51 = arith.subf %dp50, %ed5 fastmath<contract> : f64
      %fd5 = arith.mulf %fw, %d2h5 fastmath<contract> : f64
      %dP5 = arith.addf %dp51, %fd5 fastmath<contract> : f64
      %ay5 = arith.mulf %a, %yl5 fastmath<contract> : f64
      %by5 = arith.mulf %b, %yh5 fastmath<contract> : f64
      %p50 = arith.addf %ay5, %by5 fastmath<contract> : f64
      %cd5 = arith.mulf %cw, %d2l5 fastmath<contract> : f64
      %p51 = arith.addf %p50, %cd5 fastmath<contract> : f64
      %dd5 = arith.mulf %dw, %d2h5 fastmath<contract> : f64
      %P5  = arith.addf %p51, %dd5 fastmath<contract> : f64
      %dPdr5 = arith.mulf %dP5, %drv fastmath<contract> : f64
      %pt5 = arith.addf %P5, %dPdr5 fastmath<contract> : f64
      %pn5 = arith.mulf %uv5, %pt5 fastmath<contract> : f64
      %ps5 = arith.select %is_last5, %uv5, %zero : f64
      %pa5 = arith.select %skip, %ps5, %pn5 : f64
      %udp5 = arith.mulf %uv5, %dP5 : f64
      %pr5 = arith.mulf %udp5, %dgv : f64
      %ha5 = arith.select %do_h, %pr5, %zero : f64
      %acc_p5 = arith.addf %acc_p4, %pa5 : f64
      %acc_h5 = arith.addf %acc_h4, %ha5 : f64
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
      %yd6 = arith.subf %yh6, %yl6 : f64
      %dp60 = arith.mulf %yd6, %idq : f64
      %ed6 = arith.mulf %ew, %d2l6 fastmath<contract> : f64
      %dp61 = arith.subf %dp60, %ed6 fastmath<contract> : f64
      %fd6 = arith.mulf %fw, %d2h6 fastmath<contract> : f64
      %dP6 = arith.addf %dp61, %fd6 fastmath<contract> : f64
      %ay6 = arith.mulf %a, %yl6 fastmath<contract> : f64
      %by6 = arith.mulf %b, %yh6 fastmath<contract> : f64
      %p60 = arith.addf %ay6, %by6 fastmath<contract> : f64
      %cd6 = arith.mulf %cw, %d2l6 fastmath<contract> : f64
      %p61 = arith.addf %p60, %cd6 fastmath<contract> : f64
      %dd6 = arith.mulf %dw, %d2h6 fastmath<contract> : f64
      %P6  = arith.addf %p61, %dd6 fastmath<contract> : f64
      %dPdr6 = arith.mulf %dP6, %drv fastmath<contract> : f64
      %pt6 = arith.addf %P6, %dPdr6 fastmath<contract> : f64
      %pn6 = arith.mulf %uv6, %pt6 fastmath<contract> : f64
      %ps6 = arith.select %is_last6, %uv6, %zero : f64
      %pa6 = arith.select %skip, %ps6, %pn6 : f64
      %udp6 = arith.mulf %uv6, %dP6 : f64
      %pr6 = arith.mulf %udp6, %dgv : f64
      %ha6 = arith.select %do_h, %pr6, %zero : f64
      %acc_p6 = arith.addf %acc_p5, %pa6 : f64
      %acc_h6 = arith.addf %acc_h5, %ha6 : f64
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
      %yd7 = arith.subf %yh7, %yl7 : f64
      %dp70 = arith.mulf %yd7, %idq : f64
      %ed7 = arith.mulf %ew, %d2l7 fastmath<contract> : f64
      %dp71 = arith.subf %dp70, %ed7 fastmath<contract> : f64
      %fd7 = arith.mulf %fw, %d2h7 fastmath<contract> : f64
      %dP7 = arith.addf %dp71, %fd7 fastmath<contract> : f64
      %ay7 = arith.mulf %a, %yl7 fastmath<contract> : f64
      %by7 = arith.mulf %b, %yh7 fastmath<contract> : f64
      %p70 = arith.addf %ay7, %by7 fastmath<contract> : f64
      %cd7 = arith.mulf %cw, %d2l7 fastmath<contract> : f64
      %p71 = arith.addf %p70, %cd7 fastmath<contract> : f64
      %dd7 = arith.mulf %dw, %d2h7 fastmath<contract> : f64
      %P7  = arith.addf %p71, %dd7 fastmath<contract> : f64
      %dPdr7 = arith.mulf %dP7, %drv fastmath<contract> : f64
      %pt7 = arith.addf %P7, %dPdr7 fastmath<contract> : f64
      %pn7 = arith.mulf %uv7, %pt7 fastmath<contract> : f64
      %ps7 = arith.select %is_last7, %uv7, %zero : f64
      %pa7 = arith.select %skip, %ps7, %pn7 : f64
      %udp7 = arith.mulf %uv7, %dP7 : f64
      %pr7 = arith.mulf %udp7, %dgv : f64
      %ha7 = arith.select %do_h, %pr7, %zero : f64
      %acc_p7 = arith.addf %acc_p6, %pa7 : f64
      %acc_h7 = arith.addf %acc_h6, %ha7 : f64
      linalg.yield %acc_p7, %acc_h7 : f64, f64
    } -> (tensor<64xf64>, tensor<64xf64>)
    return %p_out, %h_out : tensor<64xf64>, tensor<64xf64>
  }

  func.func @vdw_accum_pot_b8_first_plane(
      %n_vec: index, %q_mesh: tensor<20xf64>, %d2y_blk: tensor<160xf64>,
      %q0: tensor<16777216xf64>, %dr: tensor<16777216xf64>,
      %dg: tensor<16777216xf64>, %bin: tensor<16777216xi32>, %ch0: i32,
      %u0: tensor<16777216xf64>, %u1: tensor<16777216xf64>, %u2: tensor<16777216xf64>, %u3: tensor<16777216xf64>,
      %u4: tensor<16777216xf64>, %u5: tensor<16777216xf64>, %u6: tensor<16777216xf64>, %u7: tensor<16777216xf64>,
      %pot: tensor<16777216xf64> {bufferization.writable = true},
      %hpot: tensor<16777216xf64> {bufferization.writable = true}
  ) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %pr, %hr = scf.for %i0 = %c0 to %n_vec step %c64
        iter_args(%pc = %pot, %hc = %hpot) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
      %q0_s = tensor.extract_slice %q0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dr_s = tensor.extract_slice %dr[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dg_s = tensor.extract_slice %dg[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %bn_s = tensor.extract_slice %bin[%i0] [64] [1] : tensor<16777216xi32> to tensor<64xi32>
      %u0_s = tensor.extract_slice %u0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u1_s = tensor.extract_slice %u1[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u2_s = tensor.extract_slice %u2[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u3_s = tensor.extract_slice %u3[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u4_s = tensor.extract_slice %u4[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u5_s = tensor.extract_slice %u5[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u6_s = tensor.extract_slice %u6[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u7_s = tensor.extract_slice %u7[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %p_s  = tensor.extract_slice %pc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %h_s  = tensor.extract_slice %hc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %pn, %hn = func.call @vdw_accum_tile64_b8_first(
          %q_mesh, %d2y_blk, %q0_s, %dr_s, %dg_s, %bn_s, %ch0,
          %u0_s, %u1_s, %u2_s, %u3_s, %u4_s, %u5_s, %u6_s, %u7_s, %p_s, %h_s)
          : (tensor<20xf64>, tensor<160xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>, i32,
             tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
             tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
             tensor<64xf64>, tensor<64xf64>) -> (tensor<64xf64>, tensor<64xf64>)
      %p_ins = tensor.insert_slice %pn into %pc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %h_ins = tensor.insert_slice %hn into %hc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      scf.yield %p_ins, %h_ins : tensor<16777216xf64>, tensor<16777216xf64>
    }
    return %pr, %hr : tensor<16777216xf64>, tensor<16777216xf64>
  }

  func.func @vdw_accum_tile64_b8_add(
      %q_mesh: tensor<20xf64>, %d2y_blk: tensor<160xf64>,
      %q0: tensor<64xf64>, %dr: tensor<64xf64>, %dg: tensor<64xf64>, %bin: tensor<64xi32>, %ch0: i32,
      %u0: tensor<64xf64>, %u1: tensor<64xf64>, %u2: tensor<64xf64>, %u3: tensor<64xf64>,
      %u4: tensor<64xf64>, %u5: tensor<64xf64>, %u6: tensor<64xf64>, %u7: tensor<64xf64>,
      %pot: tensor<64xf64> {bufferization.writable = true},
      %hpot: tensor<64xf64> {bufferization.writable = true}
  ) -> (tensor<64xf64>, tensor<64xf64>)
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
    %true_i1 = arith.constant true
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %three = arith.constant 3.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<20xf64>
    %ef = tensor.empty() : tensor<64xf64>
    %ei = tensor.empty() : tensor<64xi32>
    %eb = tensor.empty() : tensor<64xi1>

    %a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%q0, %dr, %dg, %bin : tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>)
      outs(%ef, %ef, %ef, %ef, %ef, %ef, %ef, %ei, %eb, %eb :
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
           tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)
      attrs = {pilot.role = "mem_producer"} {
    ^bb0(%qv: f64, %drv: f64, %dgv: f64, %braw: i32,
         %oa: f64, %ob: f64, %oc: f64, %od: f64, %oe: f64, %of: f64, %oidq: f64,
         %olo: i32, %osk: i1, %omh: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_cl0 = arith.maxsi %lo_sub, %c0 : i32
      %lo_fw  = arith.minsi %lo_cl0, %c18 : i32
      %hi_fw  = arith.addi %lo_fw, %c1 : i32
      %hif_idx = arith.index_cast %hi_fw : i32 to index
      %x_hif  = tensor.extract %q_mesh[%hif_idx] : tensor<20xf64>
      %is_nan = arith.cmpf uno, %qv, %qv : f64
      %lt_max = arith.cmpi slt, %lo_fw, %c18 : i32
      %ge_nxt = arith.cmpf oge, %qv, %x_hif : f64
      %bump   = arith.andi %lt_max, %ge_nxt : i1
      %lo_bmp = arith.select %bump, %hi_fw, %lo_fw : i32
      %lo0    = arith.select %is_nan, %c18, %lo_bmp : i32
      %hi0    = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo   = tensor.extract %q_mesh[%lo_idx] : tensor<20xf64>
      %q_hi   = tensor.extract %q_mesh[%hi_idx] : tensor<20xf64>
      %dq     = arith.subf %q_hi, %q_lo : f64
      %dq_6   = arith.divf %dq, %six : f64
      %inv_dq = arith.divf %one, %dq : f64
      %na     = arith.subf %q_hi, %qv : f64
      %nb     = arith.subf %qv, %q_lo : f64
      %a      = arith.divf %na, %dq : f64
      %b      = arith.divf %nb, %dq : f64
      %a2     = arith.mulf %a, %a : f64
      %b2     = arith.mulf %b, %b : f64
      %a3     = arith.mulf %a2, %a : f64
      %b3     = arith.mulf %b2, %b : f64
      %am     = arith.subf %a3, %a : f64
      %bm     = arith.subf %b3, %b : f64
      %amdq   = arith.mulf %am, %dq : f64
      %bmdq   = arith.mulf %bm, %dq : f64
      %cw     = arith.mulf %amdq, %dq_6 : f64
      %dw     = arith.mulf %bmdq, %dq_6 : f64
      %ta2    = arith.mulf %three, %a2 : f64
      %tb2    = arith.mulf %three, %b2 : f64
      %em     = arith.subf %ta2, %one : f64
      %fm     = arith.subf %tb2, %one : f64
      %ew     = arith.mulf %em, %dq_6 : f64
      %fw     = arith.mulf %fm, %dq_6 : f64
      %q_eq   = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq  = arith.cmpi eq, %lo0, %c18 : i32
      %dr_eq  = arith.cmpf oeq, %drv, %zero : f64
      %dg_eq  = arith.cmpf oeq, %dgv, %zero : f64
      %s1     = arith.andi %q_eq, %lo_eq : i1
      %s2     = arith.andi %dr_eq, %dg_eq : i1
      %skip   = arith.andi %s1, %s2 : i1
      %mh     = arith.cmpf une, %qv, %x_end : f64
      linalg.yield %a, %b, %cw, %dw, %ew, %fw, %inv_dq, %lo0, %skip, %mh
        : f64, f64, f64, f64, f64, f64, f64, i32, i1, i1
    } -> (tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>)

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

    %p_out, %h_out = linalg.generic {
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d,
                       #map_1d, #map_1d],
      iterator_types = ["parallel"]
    } ins(%a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t,
          %dr, %dg, %u0, %u1, %u2, %u3, %u4, %u5, %u6, %u7 :
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xi32>, tensor<64xi1>, tensor<64xi1>,
          tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
          tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>)
      outs(%pot, %hpot : tensor<64xf64>, tensor<64xf64>)
      attrs = {pilot.role = "mem_consumer"} {
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %ew: f64, %fw: f64, %idq: f64,
         %lo0: i32, %skip: i1, %mh: i1, %drv: f64, %dgv: f64,
         %uv0: f64, %uv1: f64, %uv2: f64, %uv3: f64,
         %uv4: f64, %uv5: f64, %uv6: f64, %uv7: f64, %po: f64, %ho: f64):
      %hi0 = arith.addi %lo0, %c1 : i32
      %not_sk = arith.xori %skip, %true_i1 : i1
      %do_h = arith.andi %not_sk, %mh : i1
      // Channel 0
      %l0 = arith.index_cast %lo0 : i32 to index
      %h0 = arith.index_cast %hi0 : i32 to index
      %d2l0 = tensor.extract %d2y_blk[%l0] : tensor<160xf64>
      %d2h0 = tensor.extract %d2y_blk[%h0] : tensor<160xf64>
      %ml0 = arith.cmpi eq, %lo0, %ch0 : i32
      %mh0 = arith.cmpi eq, %hi0, %ch0 : i32
      %yl0 = arith.select %ml0, %one, %zero : f64
      %yh0 = arith.select %mh0, %one, %zero : f64
      %yd0 = arith.subf %yh0, %yl0 : f64
      %dp00 = arith.mulf %yd0, %idq : f64
      %ed0 = arith.mulf %ew, %d2l0 fastmath<contract> : f64
      %dp01 = arith.subf %dp00, %ed0 fastmath<contract> : f64
      %fd0 = arith.mulf %fw, %d2h0 fastmath<contract> : f64
      %dP0 = arith.addf %dp01, %fd0 fastmath<contract> : f64
      %ay0 = arith.mulf %a, %yl0 fastmath<contract> : f64
      %by0 = arith.mulf %b, %yh0 fastmath<contract> : f64
      %p00 = arith.addf %ay0, %by0 fastmath<contract> : f64
      %cd0 = arith.mulf %cw, %d2l0 fastmath<contract> : f64
      %p01 = arith.addf %p00, %cd0 fastmath<contract> : f64
      %dd0 = arith.mulf %dw, %d2h0 fastmath<contract> : f64
      %P0  = arith.addf %p01, %dd0 fastmath<contract> : f64
      %dPdr0 = arith.mulf %dP0, %drv fastmath<contract> : f64
      %pt0 = arith.addf %P0, %dPdr0 fastmath<contract> : f64
      %pn0 = arith.mulf %uv0, %pt0 fastmath<contract> : f64
      %ps0 = arith.select %is_last0, %uv0, %zero : f64
      %pa0 = arith.select %skip, %ps0, %pn0 : f64
      %udp0 = arith.mulf %uv0, %dP0 : f64
      %pr0 = arith.mulf %udp0, %dgv : f64
      %ha0 = arith.select %do_h, %pr0, %zero : f64
      %acc_p0 = arith.addf %po, %pa0 : f64
      %acc_h0 = arith.addf %ho, %ha0 : f64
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
      %yd1 = arith.subf %yh1, %yl1 : f64
      %dp10 = arith.mulf %yd1, %idq : f64
      %ed1 = arith.mulf %ew, %d2l1 fastmath<contract> : f64
      %dp11 = arith.subf %dp10, %ed1 fastmath<contract> : f64
      %fd1 = arith.mulf %fw, %d2h1 fastmath<contract> : f64
      %dP1 = arith.addf %dp11, %fd1 fastmath<contract> : f64
      %ay1 = arith.mulf %a, %yl1 fastmath<contract> : f64
      %by1 = arith.mulf %b, %yh1 fastmath<contract> : f64
      %p10 = arith.addf %ay1, %by1 fastmath<contract> : f64
      %cd1 = arith.mulf %cw, %d2l1 fastmath<contract> : f64
      %p11 = arith.addf %p10, %cd1 fastmath<contract> : f64
      %dd1 = arith.mulf %dw, %d2h1 fastmath<contract> : f64
      %P1  = arith.addf %p11, %dd1 fastmath<contract> : f64
      %dPdr1 = arith.mulf %dP1, %drv fastmath<contract> : f64
      %pt1 = arith.addf %P1, %dPdr1 fastmath<contract> : f64
      %pn1 = arith.mulf %uv1, %pt1 fastmath<contract> : f64
      %ps1 = arith.select %is_last1, %uv1, %zero : f64
      %pa1 = arith.select %skip, %ps1, %pn1 : f64
      %udp1 = arith.mulf %uv1, %dP1 : f64
      %pr1 = arith.mulf %udp1, %dgv : f64
      %ha1 = arith.select %do_h, %pr1, %zero : f64
      %acc_p1 = arith.addf %acc_p0, %pa1 : f64
      %acc_h1 = arith.addf %acc_h0, %ha1 : f64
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
      %yd2 = arith.subf %yh2, %yl2 : f64
      %dp20 = arith.mulf %yd2, %idq : f64
      %ed2 = arith.mulf %ew, %d2l2 fastmath<contract> : f64
      %dp21 = arith.subf %dp20, %ed2 fastmath<contract> : f64
      %fd2 = arith.mulf %fw, %d2h2 fastmath<contract> : f64
      %dP2 = arith.addf %dp21, %fd2 fastmath<contract> : f64
      %ay2 = arith.mulf %a, %yl2 fastmath<contract> : f64
      %by2 = arith.mulf %b, %yh2 fastmath<contract> : f64
      %p20 = arith.addf %ay2, %by2 fastmath<contract> : f64
      %cd2 = arith.mulf %cw, %d2l2 fastmath<contract> : f64
      %p21 = arith.addf %p20, %cd2 fastmath<contract> : f64
      %dd2 = arith.mulf %dw, %d2h2 fastmath<contract> : f64
      %P2  = arith.addf %p21, %dd2 fastmath<contract> : f64
      %dPdr2 = arith.mulf %dP2, %drv fastmath<contract> : f64
      %pt2 = arith.addf %P2, %dPdr2 fastmath<contract> : f64
      %pn2 = arith.mulf %uv2, %pt2 fastmath<contract> : f64
      %ps2 = arith.select %is_last2, %uv2, %zero : f64
      %pa2 = arith.select %skip, %ps2, %pn2 : f64
      %udp2 = arith.mulf %uv2, %dP2 : f64
      %pr2 = arith.mulf %udp2, %dgv : f64
      %ha2 = arith.select %do_h, %pr2, %zero : f64
      %acc_p2 = arith.addf %acc_p1, %pa2 : f64
      %acc_h2 = arith.addf %acc_h1, %ha2 : f64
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
      %yd3 = arith.subf %yh3, %yl3 : f64
      %dp30 = arith.mulf %yd3, %idq : f64
      %ed3 = arith.mulf %ew, %d2l3 fastmath<contract> : f64
      %dp31 = arith.subf %dp30, %ed3 fastmath<contract> : f64
      %fd3 = arith.mulf %fw, %d2h3 fastmath<contract> : f64
      %dP3 = arith.addf %dp31, %fd3 fastmath<contract> : f64
      %ay3 = arith.mulf %a, %yl3 fastmath<contract> : f64
      %by3 = arith.mulf %b, %yh3 fastmath<contract> : f64
      %p30 = arith.addf %ay3, %by3 fastmath<contract> : f64
      %cd3 = arith.mulf %cw, %d2l3 fastmath<contract> : f64
      %p31 = arith.addf %p30, %cd3 fastmath<contract> : f64
      %dd3 = arith.mulf %dw, %d2h3 fastmath<contract> : f64
      %P3  = arith.addf %p31, %dd3 fastmath<contract> : f64
      %dPdr3 = arith.mulf %dP3, %drv fastmath<contract> : f64
      %pt3 = arith.addf %P3, %dPdr3 fastmath<contract> : f64
      %pn3 = arith.mulf %uv3, %pt3 fastmath<contract> : f64
      %ps3 = arith.select %is_last3, %uv3, %zero : f64
      %pa3 = arith.select %skip, %ps3, %pn3 : f64
      %udp3 = arith.mulf %uv3, %dP3 : f64
      %pr3 = arith.mulf %udp3, %dgv : f64
      %ha3 = arith.select %do_h, %pr3, %zero : f64
      %acc_p3 = arith.addf %acc_p2, %pa3 : f64
      %acc_h3 = arith.addf %acc_h2, %ha3 : f64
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
      %yd4 = arith.subf %yh4, %yl4 : f64
      %dp40 = arith.mulf %yd4, %idq : f64
      %ed4 = arith.mulf %ew, %d2l4 fastmath<contract> : f64
      %dp41 = arith.subf %dp40, %ed4 fastmath<contract> : f64
      %fd4 = arith.mulf %fw, %d2h4 fastmath<contract> : f64
      %dP4 = arith.addf %dp41, %fd4 fastmath<contract> : f64
      %ay4 = arith.mulf %a, %yl4 fastmath<contract> : f64
      %by4 = arith.mulf %b, %yh4 fastmath<contract> : f64
      %p40 = arith.addf %ay4, %by4 fastmath<contract> : f64
      %cd4 = arith.mulf %cw, %d2l4 fastmath<contract> : f64
      %p41 = arith.addf %p40, %cd4 fastmath<contract> : f64
      %dd4 = arith.mulf %dw, %d2h4 fastmath<contract> : f64
      %P4  = arith.addf %p41, %dd4 fastmath<contract> : f64
      %dPdr4 = arith.mulf %dP4, %drv fastmath<contract> : f64
      %pt4 = arith.addf %P4, %dPdr4 fastmath<contract> : f64
      %pn4 = arith.mulf %uv4, %pt4 fastmath<contract> : f64
      %ps4 = arith.select %is_last4, %uv4, %zero : f64
      %pa4 = arith.select %skip, %ps4, %pn4 : f64
      %udp4 = arith.mulf %uv4, %dP4 : f64
      %pr4 = arith.mulf %udp4, %dgv : f64
      %ha4 = arith.select %do_h, %pr4, %zero : f64
      %acc_p4 = arith.addf %acc_p3, %pa4 : f64
      %acc_h4 = arith.addf %acc_h3, %ha4 : f64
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
      %yd5 = arith.subf %yh5, %yl5 : f64
      %dp50 = arith.mulf %yd5, %idq : f64
      %ed5 = arith.mulf %ew, %d2l5 fastmath<contract> : f64
      %dp51 = arith.subf %dp50, %ed5 fastmath<contract> : f64
      %fd5 = arith.mulf %fw, %d2h5 fastmath<contract> : f64
      %dP5 = arith.addf %dp51, %fd5 fastmath<contract> : f64
      %ay5 = arith.mulf %a, %yl5 fastmath<contract> : f64
      %by5 = arith.mulf %b, %yh5 fastmath<contract> : f64
      %p50 = arith.addf %ay5, %by5 fastmath<contract> : f64
      %cd5 = arith.mulf %cw, %d2l5 fastmath<contract> : f64
      %p51 = arith.addf %p50, %cd5 fastmath<contract> : f64
      %dd5 = arith.mulf %dw, %d2h5 fastmath<contract> : f64
      %P5  = arith.addf %p51, %dd5 fastmath<contract> : f64
      %dPdr5 = arith.mulf %dP5, %drv fastmath<contract> : f64
      %pt5 = arith.addf %P5, %dPdr5 fastmath<contract> : f64
      %pn5 = arith.mulf %uv5, %pt5 fastmath<contract> : f64
      %ps5 = arith.select %is_last5, %uv5, %zero : f64
      %pa5 = arith.select %skip, %ps5, %pn5 : f64
      %udp5 = arith.mulf %uv5, %dP5 : f64
      %pr5 = arith.mulf %udp5, %dgv : f64
      %ha5 = arith.select %do_h, %pr5, %zero : f64
      %acc_p5 = arith.addf %acc_p4, %pa5 : f64
      %acc_h5 = arith.addf %acc_h4, %ha5 : f64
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
      %yd6 = arith.subf %yh6, %yl6 : f64
      %dp60 = arith.mulf %yd6, %idq : f64
      %ed6 = arith.mulf %ew, %d2l6 fastmath<contract> : f64
      %dp61 = arith.subf %dp60, %ed6 fastmath<contract> : f64
      %fd6 = arith.mulf %fw, %d2h6 fastmath<contract> : f64
      %dP6 = arith.addf %dp61, %fd6 fastmath<contract> : f64
      %ay6 = arith.mulf %a, %yl6 fastmath<contract> : f64
      %by6 = arith.mulf %b, %yh6 fastmath<contract> : f64
      %p60 = arith.addf %ay6, %by6 fastmath<contract> : f64
      %cd6 = arith.mulf %cw, %d2l6 fastmath<contract> : f64
      %p61 = arith.addf %p60, %cd6 fastmath<contract> : f64
      %dd6 = arith.mulf %dw, %d2h6 fastmath<contract> : f64
      %P6  = arith.addf %p61, %dd6 fastmath<contract> : f64
      %dPdr6 = arith.mulf %dP6, %drv fastmath<contract> : f64
      %pt6 = arith.addf %P6, %dPdr6 fastmath<contract> : f64
      %pn6 = arith.mulf %uv6, %pt6 fastmath<contract> : f64
      %ps6 = arith.select %is_last6, %uv6, %zero : f64
      %pa6 = arith.select %skip, %ps6, %pn6 : f64
      %udp6 = arith.mulf %uv6, %dP6 : f64
      %pr6 = arith.mulf %udp6, %dgv : f64
      %ha6 = arith.select %do_h, %pr6, %zero : f64
      %acc_p6 = arith.addf %acc_p5, %pa6 : f64
      %acc_h6 = arith.addf %acc_h5, %ha6 : f64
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
      %yd7 = arith.subf %yh7, %yl7 : f64
      %dp70 = arith.mulf %yd7, %idq : f64
      %ed7 = arith.mulf %ew, %d2l7 fastmath<contract> : f64
      %dp71 = arith.subf %dp70, %ed7 fastmath<contract> : f64
      %fd7 = arith.mulf %fw, %d2h7 fastmath<contract> : f64
      %dP7 = arith.addf %dp71, %fd7 fastmath<contract> : f64
      %ay7 = arith.mulf %a, %yl7 fastmath<contract> : f64
      %by7 = arith.mulf %b, %yh7 fastmath<contract> : f64
      %p70 = arith.addf %ay7, %by7 fastmath<contract> : f64
      %cd7 = arith.mulf %cw, %d2l7 fastmath<contract> : f64
      %p71 = arith.addf %p70, %cd7 fastmath<contract> : f64
      %dd7 = arith.mulf %dw, %d2h7 fastmath<contract> : f64
      %P7  = arith.addf %p71, %dd7 fastmath<contract> : f64
      %dPdr7 = arith.mulf %dP7, %drv fastmath<contract> : f64
      %pt7 = arith.addf %P7, %dPdr7 fastmath<contract> : f64
      %pn7 = arith.mulf %uv7, %pt7 fastmath<contract> : f64
      %ps7 = arith.select %is_last7, %uv7, %zero : f64
      %pa7 = arith.select %skip, %ps7, %pn7 : f64
      %udp7 = arith.mulf %uv7, %dP7 : f64
      %pr7 = arith.mulf %udp7, %dgv : f64
      %ha7 = arith.select %do_h, %pr7, %zero : f64
      %acc_p7 = arith.addf %acc_p6, %pa7 : f64
      %acc_h7 = arith.addf %acc_h6, %ha7 : f64
      linalg.yield %acc_p7, %acc_h7 : f64, f64
    } -> (tensor<64xf64>, tensor<64xf64>)
    return %p_out, %h_out : tensor<64xf64>, tensor<64xf64>
  }

  func.func @vdw_accum_pot_b8_add_plane(
      %n_vec: index, %q_mesh: tensor<20xf64>, %d2y_blk: tensor<160xf64>,
      %q0: tensor<16777216xf64>, %dr: tensor<16777216xf64>,
      %dg: tensor<16777216xf64>, %bin: tensor<16777216xi32>, %ch0: i32,
      %u0: tensor<16777216xf64>, %u1: tensor<16777216xf64>, %u2: tensor<16777216xf64>, %u3: tensor<16777216xf64>,
      %u4: tensor<16777216xf64>, %u5: tensor<16777216xf64>, %u6: tensor<16777216xf64>, %u7: tensor<16777216xf64>,
      %pot: tensor<16777216xf64> {bufferization.writable = true},
      %hpot: tensor<16777216xf64> {bufferization.writable = true}
  ) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %pr, %hr = scf.for %i0 = %c0 to %n_vec step %c64
        iter_args(%pc = %pot, %hc = %hpot) -> (tensor<16777216xf64>, tensor<16777216xf64>) {
      %q0_s = tensor.extract_slice %q0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dr_s = tensor.extract_slice %dr[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %dg_s = tensor.extract_slice %dg[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %bn_s = tensor.extract_slice %bin[%i0] [64] [1] : tensor<16777216xi32> to tensor<64xi32>
      %u0_s = tensor.extract_slice %u0[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u1_s = tensor.extract_slice %u1[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u2_s = tensor.extract_slice %u2[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u3_s = tensor.extract_slice %u3[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u4_s = tensor.extract_slice %u4[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u5_s = tensor.extract_slice %u5[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u6_s = tensor.extract_slice %u6[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %u7_s = tensor.extract_slice %u7[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %p_s  = tensor.extract_slice %pc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %h_s  = tensor.extract_slice %hc[%i0] [64] [1] : tensor<16777216xf64> to tensor<64xf64>
      %pn, %hn = func.call @vdw_accum_tile64_b8_add(
          %q_mesh, %d2y_blk, %q0_s, %dr_s, %dg_s, %bn_s, %ch0,
          %u0_s, %u1_s, %u2_s, %u3_s, %u4_s, %u5_s, %u6_s, %u7_s, %p_s, %h_s)
          : (tensor<20xf64>, tensor<160xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xi32>, i32,
             tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
             tensor<64xf64>, tensor<64xf64>, tensor<64xf64>, tensor<64xf64>,
             tensor<64xf64>, tensor<64xf64>) -> (tensor<64xf64>, tensor<64xf64>)
      %p_ins = tensor.insert_slice %pn into %pc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      %h_ins = tensor.insert_slice %hn into %hc[%i0] [64] [1] : tensor<64xf64> into tensor<16777216xf64>
      scf.yield %p_ins, %h_ins : tensor<16777216xf64>, tensor<16777216xf64>
    }
    return %pr, %hr : tensor<16777216xf64>, tensor<16777216xf64>
  }
}
