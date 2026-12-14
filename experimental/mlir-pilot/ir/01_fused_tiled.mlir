#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @vdw_kernel_b2_full(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: tensor<4x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4x20xf64>, f64) {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<4x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = tensor.empty() : tensor<f64>
    %4 = linalg.fill {pilot_op = "fill_e_b2_full"} ins(%cst : f64) outs(%3 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %5 = linalg.fill {pilot_op = "fill_u_b2_full"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %6 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %5) -> (tensor<4x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_3[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_0[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_1[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_2[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b2_full"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %22 = arith.mulf %arg6, %in fastmath<contract> : f64
        %23 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %26 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %27 = arith.addf %25, %26 fastmath<contract> : f64
        %28 = arith.addf %24, %27 fastmath<contract> : f64
        linalg.yield %28 : f64
      } -> tensor<1x8xf64>
      %21 = linalg.matmul {pilot_op = "matvec_b2_full"} ins(%extracted_slice_33, %20 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %21 : tensor<4x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg5[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %7 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%6 : tensor<4x8xf64>) outs(%extracted_slice_5 : tensor<4x8xf64>) attrs =  {pilot_op = "scale_b2_full"} {
    ^bb0(%in: f64, %out: f64):
      %20 = arith.mulf %arg10, %in : f64
      linalg.yield %20 : f64
    } -> tensor<4x8xf64>
    %inserted_slice = tensor.insert_slice %7 into %arg5[0, 0] [4, 8] [1, 1] : tensor<4x8xf64> into tensor<4x20xf64>
    %extracted_slice_6 = tensor.extract_slice %arg4[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%6, %extracted_slice_6 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_4 : tensor<4x8xf64>) attrs =  {pilot_op = "dotmul_b2_full"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %20 = arith.mulf %in, %in_33 : f64
      linalg.yield %20 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_7 = tensor.extract_slice %2[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %9 = linalg.fill {pilot_op = "fill_p_b2_full"} ins(%cst : f64) outs(%extracted_slice_7 : tensor<8xf64>) -> tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%8 : tensor<4x8xf64>) outs(%9 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b2_full"}
    %reduced_8 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%4 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b2_full"}
    %extracted_slice_9 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %1[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %10 = linalg.fill {pilot_op = "fill_u_b2_full"} ins(%cst : f64) outs(%extracted_slice_14 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %11 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %10) -> (tensor<4x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_13[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_9[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_10[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_11[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_12[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b2_full"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %22 = arith.mulf %arg6, %in fastmath<contract> : f64
        %23 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %26 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %27 = arith.addf %25, %26 fastmath<contract> : f64
        %28 = arith.addf %24, %27 fastmath<contract> : f64
        linalg.yield %28 : f64
      } -> tensor<1x8xf64>
      %21 = linalg.matmul {pilot_op = "matvec_b2_full"} ins(%extracted_slice_33, %20 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %21 : tensor<4x8xf64>
    }
    %extracted_slice_15 = tensor.extract_slice %inserted_slice[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<4x8xf64>) outs(%extracted_slice_15 : tensor<4x8xf64>) attrs =  {pilot_op = "scale_b2_full"} {
    ^bb0(%in: f64, %out: f64):
      %20 = arith.mulf %arg10, %in : f64
      linalg.yield %20 : f64
    } -> tensor<4x8xf64>
    %inserted_slice_16 = tensor.insert_slice %12 into %inserted_slice[0, 8] [4, 8] [1, 1] : tensor<4x8xf64> into tensor<4x20xf64>
    %extracted_slice_17 = tensor.extract_slice %arg4[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%11, %extracted_slice_17 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_14 : tensor<4x8xf64>) attrs =  {pilot_op = "dotmul_b2_full"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %20 = arith.mulf %in, %in_33 : f64
      linalg.yield %20 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_18 = tensor.extract_slice %2[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %14 = linalg.fill {pilot_op = "fill_p_b2_full"} ins(%cst : f64) outs(%extracted_slice_18 : tensor<8xf64>) -> tensor<8xf64>
    %reduced_19 = linalg.reduce { arith.addf } ins(%13 : tensor<4x8xf64>) outs(%14 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b2_full"}
    %reduced_20 = linalg.reduce { arith.addf } ins(%reduced_19 : tensor<8xf64>) outs(%reduced_8 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b2_full"}
    %extracted_slice_21 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_24 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_25 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_26 = tensor.extract_slice %1[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %15 = linalg.fill {pilot_op = "fill_u_b2_full"} ins(%cst : f64) outs(%extracted_slice_26 : tensor<4x4xf64>) -> tensor<4x4xf64>
    %16 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %15) -> (tensor<4x4xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_25[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_21[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_22[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_23[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_24[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_34 : tensor<1x4xf64>) attrs =  {pilot_op = "interp_b2_full"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %22 = arith.mulf %arg6, %in fastmath<contract> : f64
        %23 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %26 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %27 = arith.addf %25, %26 fastmath<contract> : f64
        %28 = arith.addf %24, %27 fastmath<contract> : f64
        linalg.yield %28 : f64
      } -> tensor<1x4xf64>
      %21 = linalg.matmul {pilot_op = "matvec_b2_full"} ins(%extracted_slice_33, %20 : tensor<4x1xf64>, tensor<1x4xf64>) outs(%arg12 : tensor<4x4xf64>) -> tensor<4x4xf64>
      scf.yield %21 : tensor<4x4xf64>
    }
    %extracted_slice_27 = tensor.extract_slice %inserted_slice_16[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %17 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%16 : tensor<4x4xf64>) outs(%extracted_slice_27 : tensor<4x4xf64>) attrs =  {pilot_op = "scale_b2_full"} {
    ^bb0(%in: f64, %out: f64):
      %20 = arith.mulf %arg10, %in : f64
      linalg.yield %20 : f64
    } -> tensor<4x4xf64>
    %inserted_slice_28 = tensor.insert_slice %17 into %inserted_slice_16[0, 16] [4, 4] [1, 1] : tensor<4x4xf64> into tensor<4x20xf64>
    %extracted_slice_29 = tensor.extract_slice %arg4[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%16, %extracted_slice_29 : tensor<4x4xf64>, tensor<4x4xf64>) outs(%extracted_slice_26 : tensor<4x4xf64>) attrs =  {pilot_op = "dotmul_b2_full"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %20 = arith.mulf %in, %in_33 : f64
      linalg.yield %20 : f64
    } -> tensor<4x4xf64>
    %extracted_slice_30 = tensor.extract_slice %2[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %19 = linalg.fill {pilot_op = "fill_p_b2_full"} ins(%cst : f64) outs(%extracted_slice_30 : tensor<4xf64>) -> tensor<4xf64>
    %reduced_31 = linalg.reduce { arith.addf } ins(%18 : tensor<4x4xf64>) outs(%19 : tensor<4xf64>) dimensions = [0]  {pilot_op = "dotcol_b2_full"}
    %reduced_32 = linalg.reduce { arith.addf } ins(%reduced_31 : tensor<4xf64>) outs(%reduced_20 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b2_full"}
    %extracted = tensor.extract %reduced_32[] : tensor<f64>
    return %inserted_slice_28, %extracted : tensor<4x20xf64>, f64
  }
  func.func @vdw_kernel_b2_eo(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<4x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = tensor.empty() : tensor<f64>
    %4 = linalg.fill {pilot_op = "fill_e_b2_eo"} ins(%cst : f64) outs(%3 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %5 = linalg.fill {pilot_op = "fill_u_b2_eo"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %6 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %5) -> (tensor<4x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_3[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_0[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_1[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_2[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b2_eo"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %19 = arith.mulf %arg5, %in fastmath<contract> : f64
        %20 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %21 = arith.addf %19, %20 fastmath<contract> : f64
        %22 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.addf %21, %24 fastmath<contract> : f64
        linalg.yield %25 : f64
      } -> tensor<1x8xf64>
      %18 = linalg.matmul {pilot_op = "matvec_b2_eo"} ins(%extracted_slice_28, %17 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %18 : tensor<4x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg4[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %7 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%6, %extracted_slice_5 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_4 : tensor<4x8xf64>) attrs =  {pilot_op = "dotmul_b2_eo"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %17 = arith.mulf %in, %in_28 : f64
      linalg.yield %17 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_6 = tensor.extract_slice %2[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %8 = linalg.fill {pilot_op = "fill_p_b2_eo"} ins(%cst : f64) outs(%extracted_slice_6 : tensor<8xf64>) -> tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%7 : tensor<4x8xf64>) outs(%8 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b2_eo"}
    %reduced_7 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%4 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b2_eo"}
    %extracted_slice_8 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_9 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %1[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %9 = linalg.fill {pilot_op = "fill_u_b2_eo"} ins(%cst : f64) outs(%extracted_slice_13 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %10 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %9) -> (tensor<4x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_12[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_8[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_9[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_10[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_11[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b2_eo"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %19 = arith.mulf %arg5, %in fastmath<contract> : f64
        %20 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %21 = arith.addf %19, %20 fastmath<contract> : f64
        %22 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.addf %21, %24 fastmath<contract> : f64
        linalg.yield %25 : f64
      } -> tensor<1x8xf64>
      %18 = linalg.matmul {pilot_op = "matvec_b2_eo"} ins(%extracted_slice_28, %17 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %18 : tensor<4x8xf64>
    }
    %extracted_slice_14 = tensor.extract_slice %arg4[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_14 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_13 : tensor<4x8xf64>) attrs =  {pilot_op = "dotmul_b2_eo"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %17 = arith.mulf %in, %in_28 : f64
      linalg.yield %17 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_15 = tensor.extract_slice %2[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %12 = linalg.fill {pilot_op = "fill_p_b2_eo"} ins(%cst : f64) outs(%extracted_slice_15 : tensor<8xf64>) -> tensor<8xf64>
    %reduced_16 = linalg.reduce { arith.addf } ins(%11 : tensor<4x8xf64>) outs(%12 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b2_eo"}
    %reduced_17 = linalg.reduce { arith.addf } ins(%reduced_16 : tensor<8xf64>) outs(%reduced_7 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b2_eo"}
    %extracted_slice_18 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_19 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_20 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_21 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %1[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %13 = linalg.fill {pilot_op = "fill_u_b2_eo"} ins(%cst : f64) outs(%extracted_slice_23 : tensor<4x4xf64>) -> tensor<4x4xf64>
    %14 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %13) -> (tensor<4x4xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_22[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_18[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_19[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_20[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_21[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_29 : tensor<1x4xf64>) attrs =  {pilot_op = "interp_b2_eo"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %19 = arith.mulf %arg5, %in fastmath<contract> : f64
        %20 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %21 = arith.addf %19, %20 fastmath<contract> : f64
        %22 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.addf %21, %24 fastmath<contract> : f64
        linalg.yield %25 : f64
      } -> tensor<1x4xf64>
      %18 = linalg.matmul {pilot_op = "matvec_b2_eo"} ins(%extracted_slice_28, %17 : tensor<4x1xf64>, tensor<1x4xf64>) outs(%arg10 : tensor<4x4xf64>) -> tensor<4x4xf64>
      scf.yield %18 : tensor<4x4xf64>
    }
    %extracted_slice_24 = tensor.extract_slice %arg4[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%14, %extracted_slice_24 : tensor<4x4xf64>, tensor<4x4xf64>) outs(%extracted_slice_23 : tensor<4x4xf64>) attrs =  {pilot_op = "dotmul_b2_eo"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %17 = arith.mulf %in, %in_28 : f64
      linalg.yield %17 : f64
    } -> tensor<4x4xf64>
    %extracted_slice_25 = tensor.extract_slice %2[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %16 = linalg.fill {pilot_op = "fill_p_b2_eo"} ins(%cst : f64) outs(%extracted_slice_25 : tensor<4xf64>) -> tensor<4xf64>
    %reduced_26 = linalg.reduce { arith.addf } ins(%15 : tensor<4x4xf64>) outs(%16 : tensor<4xf64>) dimensions = [0]  {pilot_op = "dotcol_b2_eo"}
    %reduced_27 = linalg.reduce { arith.addf } ins(%reduced_26 : tensor<4xf64>) outs(%reduced_17 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b2_eo"}
    %extracted = tensor.extract %reduced_27[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_kernel_b1_full(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: tensor<2x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<2x20xf64>, f64) {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<2x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = tensor.empty() : tensor<f64>
    %4 = linalg.fill {pilot_op = "fill_e_b1_full"} ins(%cst : f64) outs(%3 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %5 = linalg.fill {pilot_op = "fill_u_b1_full"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %6 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %5) -> (tensor<2x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_3[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_0[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_1[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_2[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b1_full"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %22 = arith.mulf %arg6, %in fastmath<contract> : f64
        %23 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %26 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %27 = arith.addf %25, %26 fastmath<contract> : f64
        %28 = arith.addf %24, %27 fastmath<contract> : f64
        linalg.yield %28 : f64
      } -> tensor<1x8xf64>
      %21 = linalg.matmul {pilot_op = "matvec_b1_full"} ins(%extracted_slice_33, %20 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %21 : tensor<2x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg5[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %7 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%6 : tensor<2x8xf64>) outs(%extracted_slice_5 : tensor<2x8xf64>) attrs =  {pilot_op = "scale_b1_full"} {
    ^bb0(%in: f64, %out: f64):
      %20 = arith.mulf %arg10, %in : f64
      linalg.yield %20 : f64
    } -> tensor<2x8xf64>
    %inserted_slice = tensor.insert_slice %7 into %arg5[0, 0] [2, 8] [1, 1] : tensor<2x8xf64> into tensor<2x20xf64>
    %extracted_slice_6 = tensor.extract_slice %arg4[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%6, %extracted_slice_6 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_4 : tensor<2x8xf64>) attrs =  {pilot_op = "dotmul_b1_full"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %20 = arith.mulf %in, %in_33 : f64
      linalg.yield %20 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_7 = tensor.extract_slice %2[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %9 = linalg.fill {pilot_op = "fill_p_b1_full"} ins(%cst : f64) outs(%extracted_slice_7 : tensor<8xf64>) -> tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%8 : tensor<2x8xf64>) outs(%9 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b1_full"}
    %reduced_8 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%4 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b1_full"}
    %extracted_slice_9 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %1[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %10 = linalg.fill {pilot_op = "fill_u_b1_full"} ins(%cst : f64) outs(%extracted_slice_14 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %11 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %10) -> (tensor<2x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_13[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_9[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_10[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_11[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_12[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b1_full"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %22 = arith.mulf %arg6, %in fastmath<contract> : f64
        %23 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %26 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %27 = arith.addf %25, %26 fastmath<contract> : f64
        %28 = arith.addf %24, %27 fastmath<contract> : f64
        linalg.yield %28 : f64
      } -> tensor<1x8xf64>
      %21 = linalg.matmul {pilot_op = "matvec_b1_full"} ins(%extracted_slice_33, %20 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %21 : tensor<2x8xf64>
    }
    %extracted_slice_15 = tensor.extract_slice %inserted_slice[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<2x8xf64>) outs(%extracted_slice_15 : tensor<2x8xf64>) attrs =  {pilot_op = "scale_b1_full"} {
    ^bb0(%in: f64, %out: f64):
      %20 = arith.mulf %arg10, %in : f64
      linalg.yield %20 : f64
    } -> tensor<2x8xf64>
    %inserted_slice_16 = tensor.insert_slice %12 into %inserted_slice[0, 8] [2, 8] [1, 1] : tensor<2x8xf64> into tensor<2x20xf64>
    %extracted_slice_17 = tensor.extract_slice %arg4[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%11, %extracted_slice_17 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_14 : tensor<2x8xf64>) attrs =  {pilot_op = "dotmul_b1_full"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %20 = arith.mulf %in, %in_33 : f64
      linalg.yield %20 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_18 = tensor.extract_slice %2[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %14 = linalg.fill {pilot_op = "fill_p_b1_full"} ins(%cst : f64) outs(%extracted_slice_18 : tensor<8xf64>) -> tensor<8xf64>
    %reduced_19 = linalg.reduce { arith.addf } ins(%13 : tensor<2x8xf64>) outs(%14 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b1_full"}
    %reduced_20 = linalg.reduce { arith.addf } ins(%reduced_19 : tensor<8xf64>) outs(%reduced_8 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b1_full"}
    %extracted_slice_21 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_24 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_25 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_26 = tensor.extract_slice %1[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %15 = linalg.fill {pilot_op = "fill_u_b1_full"} ins(%cst : f64) outs(%extracted_slice_26 : tensor<2x4xf64>) -> tensor<2x4xf64>
    %16 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %15) -> (tensor<2x4xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_25[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_21[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_22[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_23[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_24[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %20 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_34 : tensor<1x4xf64>) attrs =  {pilot_op = "interp_b1_full"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %22 = arith.mulf %arg6, %in fastmath<contract> : f64
        %23 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %26 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %27 = arith.addf %25, %26 fastmath<contract> : f64
        %28 = arith.addf %24, %27 fastmath<contract> : f64
        linalg.yield %28 : f64
      } -> tensor<1x4xf64>
      %21 = linalg.matmul {pilot_op = "matvec_b1_full"} ins(%extracted_slice_33, %20 : tensor<2x1xf64>, tensor<1x4xf64>) outs(%arg12 : tensor<2x4xf64>) -> tensor<2x4xf64>
      scf.yield %21 : tensor<2x4xf64>
    }
    %extracted_slice_27 = tensor.extract_slice %inserted_slice_16[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %17 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%16 : tensor<2x4xf64>) outs(%extracted_slice_27 : tensor<2x4xf64>) attrs =  {pilot_op = "scale_b1_full"} {
    ^bb0(%in: f64, %out: f64):
      %20 = arith.mulf %arg10, %in : f64
      linalg.yield %20 : f64
    } -> tensor<2x4xf64>
    %inserted_slice_28 = tensor.insert_slice %17 into %inserted_slice_16[0, 16] [2, 4] [1, 1] : tensor<2x4xf64> into tensor<2x20xf64>
    %extracted_slice_29 = tensor.extract_slice %arg4[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%16, %extracted_slice_29 : tensor<2x4xf64>, tensor<2x4xf64>) outs(%extracted_slice_26 : tensor<2x4xf64>) attrs =  {pilot_op = "dotmul_b1_full"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %20 = arith.mulf %in, %in_33 : f64
      linalg.yield %20 : f64
    } -> tensor<2x4xf64>
    %extracted_slice_30 = tensor.extract_slice %2[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %19 = linalg.fill {pilot_op = "fill_p_b1_full"} ins(%cst : f64) outs(%extracted_slice_30 : tensor<4xf64>) -> tensor<4xf64>
    %reduced_31 = linalg.reduce { arith.addf } ins(%18 : tensor<2x4xf64>) outs(%19 : tensor<4xf64>) dimensions = [0]  {pilot_op = "dotcol_b1_full"}
    %reduced_32 = linalg.reduce { arith.addf } ins(%reduced_31 : tensor<4xf64>) outs(%reduced_20 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b1_full"}
    %extracted = tensor.extract %reduced_32[] : tensor<f64>
    return %inserted_slice_28, %extracted : tensor<2x20xf64>, f64
  }
  func.func @vdw_kernel_b1_eo(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<2x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = tensor.empty() : tensor<f64>
    %4 = linalg.fill {pilot_op = "fill_e_b1_eo"} ins(%cst : f64) outs(%3 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %5 = linalg.fill {pilot_op = "fill_u_b1_eo"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %6 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %5) -> (tensor<2x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_3[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_0[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_1[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_2[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b1_eo"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %19 = arith.mulf %arg5, %in fastmath<contract> : f64
        %20 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %21 = arith.addf %19, %20 fastmath<contract> : f64
        %22 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.addf %21, %24 fastmath<contract> : f64
        linalg.yield %25 : f64
      } -> tensor<1x8xf64>
      %18 = linalg.matmul {pilot_op = "matvec_b1_eo"} ins(%extracted_slice_28, %17 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %18 : tensor<2x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg4[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %7 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%6, %extracted_slice_5 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_4 : tensor<2x8xf64>) attrs =  {pilot_op = "dotmul_b1_eo"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %17 = arith.mulf %in, %in_28 : f64
      linalg.yield %17 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_6 = tensor.extract_slice %2[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %8 = linalg.fill {pilot_op = "fill_p_b1_eo"} ins(%cst : f64) outs(%extracted_slice_6 : tensor<8xf64>) -> tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%7 : tensor<2x8xf64>) outs(%8 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b1_eo"}
    %reduced_7 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%4 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b1_eo"}
    %extracted_slice_8 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_9 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %1[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %9 = linalg.fill {pilot_op = "fill_u_b1_eo"} ins(%cst : f64) outs(%extracted_slice_13 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %10 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %9) -> (tensor<2x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_12[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_8[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_9[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_10[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_11[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot_op = "interp_b1_eo"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %19 = arith.mulf %arg5, %in fastmath<contract> : f64
        %20 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %21 = arith.addf %19, %20 fastmath<contract> : f64
        %22 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.addf %21, %24 fastmath<contract> : f64
        linalg.yield %25 : f64
      } -> tensor<1x8xf64>
      %18 = linalg.matmul {pilot_op = "matvec_b1_eo"} ins(%extracted_slice_28, %17 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %18 : tensor<2x8xf64>
    }
    %extracted_slice_14 = tensor.extract_slice %arg4[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_14 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_13 : tensor<2x8xf64>) attrs =  {pilot_op = "dotmul_b1_eo"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %17 = arith.mulf %in, %in_28 : f64
      linalg.yield %17 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_15 = tensor.extract_slice %2[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %12 = linalg.fill {pilot_op = "fill_p_b1_eo"} ins(%cst : f64) outs(%extracted_slice_15 : tensor<8xf64>) -> tensor<8xf64>
    %reduced_16 = linalg.reduce { arith.addf } ins(%11 : tensor<2x8xf64>) outs(%12 : tensor<8xf64>) dimensions = [0]  {pilot_op = "dotcol_b1_eo"}
    %reduced_17 = linalg.reduce { arith.addf } ins(%reduced_16 : tensor<8xf64>) outs(%reduced_7 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b1_eo"}
    %extracted_slice_18 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_19 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_20 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_21 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %1[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %13 = linalg.fill {pilot_op = "fill_u_b1_eo"} ins(%cst : f64) outs(%extracted_slice_23 : tensor<2x4xf64>) -> tensor<2x4xf64>
    %14 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %13) -> (tensor<2x4xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_22[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_18[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_19[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_20[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_21[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_29 : tensor<1x4xf64>) attrs =  {pilot_op = "interp_b1_eo"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %19 = arith.mulf %arg5, %in fastmath<contract> : f64
        %20 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %21 = arith.addf %19, %20 fastmath<contract> : f64
        %22 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %24 = arith.addf %22, %23 fastmath<contract> : f64
        %25 = arith.addf %21, %24 fastmath<contract> : f64
        linalg.yield %25 : f64
      } -> tensor<1x4xf64>
      %18 = linalg.matmul {pilot_op = "matvec_b1_eo"} ins(%extracted_slice_28, %17 : tensor<2x1xf64>, tensor<1x4xf64>) outs(%arg10 : tensor<2x4xf64>) -> tensor<2x4xf64>
      scf.yield %18 : tensor<2x4xf64>
    }
    %extracted_slice_24 = tensor.extract_slice %arg4[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%14, %extracted_slice_24 : tensor<2x4xf64>, tensor<2x4xf64>) outs(%extracted_slice_23 : tensor<2x4xf64>) attrs =  {pilot_op = "dotmul_b1_eo"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %17 = arith.mulf %in, %in_28 : f64
      linalg.yield %17 : f64
    } -> tensor<2x4xf64>
    %extracted_slice_25 = tensor.extract_slice %2[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %16 = linalg.fill {pilot_op = "fill_p_b1_eo"} ins(%cst : f64) outs(%extracted_slice_25 : tensor<4xf64>) -> tensor<4xf64>
    %reduced_26 = linalg.reduce { arith.addf } ins(%15 : tensor<2x4xf64>) outs(%16 : tensor<4xf64>) dimensions = [0]  {pilot_op = "dotcol_b1_eo"}
    %reduced_27 = linalg.reduce { arith.addf } ins(%reduced_26 : tensor<4xf64>) outs(%reduced_17 : tensor<f64>) dimensions = [0]  {pilot_op = "dotred_b1_eo"}
    %extracted = tensor.extract %reduced_27[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_batch_b2_full(%arg0: tensor<65536x20x20xf64>, %arg1: tensor<65536x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<16x4x20xf64>, %arg8: tensor<16x4x20xf64> {bufferization.writable = true}, %arg9: index, %arg10: f64) -> (tensor<16x4x20xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0:2 = scf.for %arg11 = %c0 to %arg9 step %c1 iter_args(%arg12 = %arg8, %arg13 = %cst) -> (tensor<16x4x20xf64>, f64) {
      %extracted = tensor.extract %arg2[%arg11] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_0 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_1 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_2 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_3 = tensor.extract_slice %arg7[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %extracted_slice_4 = tensor.extract_slice %arg12[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %extracted_5 = tensor.extract %arg3[%arg11] : tensor<16xf64>
      %extracted_6 = tensor.extract %arg4[%arg11] : tensor<16xf64>
      %extracted_7 = tensor.extract %arg5[%arg11] : tensor<16xf64>
      %extracted_8 = tensor.extract %arg6[%arg11] : tensor<16xf64>
      %3:2 = func.call @vdw_kernel_b2_full(%extracted_slice, %extracted_slice_0, %extracted_slice_1, %extracted_slice_2, %extracted_slice_3, %extracted_slice_4, %extracted_5, %extracted_6, %extracted_7, %extracted_8, %arg10) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64, f64) -> (tensor<4x20xf64>, f64)
      %inserted_slice = tensor.insert_slice %3#0 into %arg12[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<4x20xf64> into tensor<16x4x20xf64>
      %4 = arith.addf %arg13, %3#1 : f64
      scf.yield %inserted_slice, %4 : tensor<16x4x20xf64>, f64
    }
    return %0#0, %0#1 : tensor<16x4x20xf64>, f64
  }
  func.func @vdw_batch_b2_eo(%arg0: tensor<65536x20x20xf64>, %arg1: tensor<65536x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<16x4x20xf64>, %arg8: index) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = scf.for %arg9 = %c0 to %arg8 step %c1 iter_args(%arg10 = %cst) -> (f64) {
      %extracted = tensor.extract %arg2[%arg9] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_0 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_1 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_2 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_3 = tensor.extract_slice %arg7[%arg9, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %extracted_4 = tensor.extract %arg3[%arg9] : tensor<16xf64>
      %extracted_5 = tensor.extract %arg4[%arg9] : tensor<16xf64>
      %extracted_6 = tensor.extract %arg5[%arg9] : tensor<16xf64>
      %extracted_7 = tensor.extract %arg6[%arg9] : tensor<16xf64>
      %3 = func.call @vdw_kernel_b2_eo(%extracted_slice, %extracted_slice_0, %extracted_slice_1, %extracted_slice_2, %extracted_slice_3, %extracted_4, %extracted_5, %extracted_6, %extracted_7) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64) -> f64
      %4 = arith.addf %arg10, %3 : f64
      scf.yield %4 : f64
    }
    return %0 : f64
  }
}

