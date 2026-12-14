#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @vdw_core_b2_full_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<4x24xf64>, %arg5: tensor<4x24xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4x24xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %extracted_slice = tensor.extract_slice %arg4[0, 0] [4, 20] [1, 1] : tensor<4x24xf64> to tensor<4x20xf64>
    %0 = tensor.empty() : tensor<20x24xf64>
    %1 = tensor.empty() : tensor<4x24xf64>
    %2 = tensor.empty() : tensor<24xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<24xf64>) -> tensor<24xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice_0 = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_5 = tensor.extract_slice %1[0, 0] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_5 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %7 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %6) -> (tensor<4x8xf64>) {
      %extracted_slice_34 = tensor.extract_slice %extracted_slice[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_0[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_1[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_2[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_3[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_39 = tensor.extract_slice %extracted_slice_4[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_39 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_40: f64, %in_41: f64, %in_42: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_40 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_41 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_42 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_34, %18 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %19 : tensor<4x8xf64>
    }
    %extracted_slice_6 = tensor.extract_slice %arg5[0, 0] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<4x8xf64>) outs(%extracted_slice_6 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %inserted_slice = tensor.insert_slice %8 into %arg5[0, 0] [4, 8] [1, 1] : tensor<4x8xf64> into tensor<4x24xf64>
    %extracted_slice_7 = tensor.extract_slice %arg4[0, 0] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %9 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_7 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_5 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_34: f64, %out: f64):
      %18 = arith.mulf %in, %in_34 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_8 = tensor.extract_slice %3[0] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%9 : tensor<4x8xf64>) outs(%extracted_slice_8 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_9 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_10 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_15 = tensor.extract_slice %1[0, 8] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %10 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_15 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %11 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %10) -> (tensor<4x8xf64>) {
      %extracted_slice_34 = tensor.extract_slice %extracted_slice[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_10[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_11[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_12[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_13[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_39 = tensor.extract_slice %extracted_slice_14[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_39 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_40: f64, %in_41: f64, %in_42: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_40 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_41 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_42 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_34, %18 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %19 : tensor<4x8xf64>
    }
    %extracted_slice_16 = tensor.extract_slice %inserted_slice[0, 8] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<4x8xf64>) outs(%extracted_slice_16 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %inserted_slice_17 = tensor.insert_slice %12 into %inserted_slice[0, 8] [4, 8] [1, 1] : tensor<4x8xf64> into tensor<4x24xf64>
    %extracted_slice_18 = tensor.extract_slice %arg4[0, 8] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%11, %extracted_slice_18 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_15 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_34: f64, %out: f64):
      %18 = arith.mulf %in, %in_34 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_19 = tensor.extract_slice %3[8] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_20 = linalg.reduce { arith.addf } ins(%13 : tensor<4x8xf64>) outs(%extracted_slice_19 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_21 = linalg.reduce { arith.addf } ins(%reduced_20 : tensor<8xf64>) outs(%reduced_9 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_22 = tensor.extract_slice %arg0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_23 = tensor.extract_slice %arg1[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_24 = tensor.extract_slice %arg2[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_25 = tensor.extract_slice %arg3[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_26 = tensor.extract_slice %0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_27 = tensor.extract_slice %1[0, 16] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %14 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_27 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %15 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %14) -> (tensor<4x8xf64>) {
      %extracted_slice_34 = tensor.extract_slice %extracted_slice[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_22[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_23[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_24[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_25[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_39 = tensor.extract_slice %extracted_slice_26[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_39 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_40: f64, %in_41: f64, %in_42: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_40 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_41 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_42 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_34, %18 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %19 : tensor<4x8xf64>
    }
    %extracted_slice_28 = tensor.extract_slice %inserted_slice_17[0, 16] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<4x8xf64>) outs(%extracted_slice_28 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %inserted_slice_29 = tensor.insert_slice %16 into %inserted_slice_17[0, 16] [4, 8] [1, 1] : tensor<4x8xf64> into tensor<4x24xf64>
    %extracted_slice_30 = tensor.extract_slice %arg4[0, 16] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%15, %extracted_slice_30 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_27 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_34: f64, %out: f64):
      %18 = arith.mulf %in, %in_34 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_31 = tensor.extract_slice %3[16] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_32 = linalg.reduce { arith.addf } ins(%17 : tensor<4x8xf64>) outs(%extracted_slice_31 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_33 = linalg.reduce { arith.addf } ins(%reduced_32 : tensor<8xf64>) outs(%reduced_21 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_33[] : tensor<f64>
    return %inserted_slice_29, %extracted : tensor<4x24xf64>, f64
  }
  func.func @vdw_core_b2_eo_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<4x24xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %extracted_slice = tensor.extract_slice %arg4[0, 0] [4, 20] [1, 1] : tensor<4x24xf64> to tensor<4x20xf64>
    %0 = tensor.empty() : tensor<20x24xf64>
    %1 = tensor.empty() : tensor<4x24xf64>
    %2 = tensor.empty() : tensor<24xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<24xf64>) -> tensor<24xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice_0 = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_5 = tensor.extract_slice %1[0, 0] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_5 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %7 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %6) -> (tensor<4x8xf64>) {
      %extracted_slice_29 = tensor.extract_slice %extracted_slice[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_0[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_1[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_2[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_3[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_4[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_35: f64, %in_36: f64, %in_37: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_35 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_36 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_37 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_29, %15 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %16 : tensor<4x8xf64>
    }
    %extracted_slice_6 = tensor.extract_slice %arg4[0, 0] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_6 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_5 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_29: f64, %out: f64):
      %15 = arith.mulf %in, %in_29 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_7 = tensor.extract_slice %3[0] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%8 : tensor<4x8xf64>) outs(%extracted_slice_7 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_8 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_9 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %1[0, 8] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %9 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_14 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %10 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %9) -> (tensor<4x8xf64>) {
      %extracted_slice_29 = tensor.extract_slice %extracted_slice[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_9[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_10[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_11[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_12[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_13[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_35: f64, %in_36: f64, %in_37: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_35 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_36 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_37 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_29, %15 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %16 : tensor<4x8xf64>
    }
    %extracted_slice_15 = tensor.extract_slice %arg4[0, 8] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_15 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_14 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_29: f64, %out: f64):
      %15 = arith.mulf %in, %in_29 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_16 = tensor.extract_slice %3[8] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_17 = linalg.reduce { arith.addf } ins(%11 : tensor<4x8xf64>) outs(%extracted_slice_16 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_18 = linalg.reduce { arith.addf } ins(%reduced_17 : tensor<8xf64>) outs(%reduced_8 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_19 = tensor.extract_slice %arg0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_20 = tensor.extract_slice %arg1[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_21 = tensor.extract_slice %arg2[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_22 = tensor.extract_slice %arg3[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_23 = tensor.extract_slice %0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_24 = tensor.extract_slice %1[0, 16] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %12 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_24 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %13 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %12) -> (tensor<4x8xf64>) {
      %extracted_slice_29 = tensor.extract_slice %extracted_slice[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_19[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_20[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_21[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_22[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_23[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_35: f64, %in_36: f64, %in_37: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_35 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_36 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_37 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_29, %15 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %16 : tensor<4x8xf64>
    }
    %extracted_slice_25 = tensor.extract_slice %arg4[0, 16] [4, 8] [1, 1] : tensor<4x24xf64> to tensor<4x8xf64>
    %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%13, %extracted_slice_25 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_24 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_29: f64, %out: f64):
      %15 = arith.mulf %in, %in_29 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_26 = tensor.extract_slice %3[16] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_27 = linalg.reduce { arith.addf } ins(%14 : tensor<4x8xf64>) outs(%extracted_slice_26 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_28 = linalg.reduce { arith.addf } ins(%reduced_27 : tensor<8xf64>) outs(%reduced_18 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_28[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_core_b1_full_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<2x24xf64>, %arg5: tensor<2x24xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<2x24xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %extracted_slice = tensor.extract_slice %arg4[0, 0] [2, 20] [1, 1] : tensor<2x24xf64> to tensor<2x20xf64>
    %0 = tensor.empty() : tensor<20x24xf64>
    %1 = tensor.empty() : tensor<2x24xf64>
    %2 = tensor.empty() : tensor<24xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<24xf64>) -> tensor<24xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice_0 = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_5 = tensor.extract_slice %1[0, 0] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_5 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %7 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %6) -> (tensor<2x8xf64>) {
      %extracted_slice_34 = tensor.extract_slice %extracted_slice[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_0[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_1[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_2[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_3[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_39 = tensor.extract_slice %extracted_slice_4[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_39 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_40: f64, %in_41: f64, %in_42: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_40 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_41 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_42 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_34, %18 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %19 : tensor<2x8xf64>
    }
    %extracted_slice_6 = tensor.extract_slice %arg5[0, 0] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<2x8xf64>) outs(%extracted_slice_6 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %inserted_slice = tensor.insert_slice %8 into %arg5[0, 0] [2, 8] [1, 1] : tensor<2x8xf64> into tensor<2x24xf64>
    %extracted_slice_7 = tensor.extract_slice %arg4[0, 0] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %9 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_7 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_5 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_34: f64, %out: f64):
      %18 = arith.mulf %in, %in_34 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_8 = tensor.extract_slice %3[0] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%9 : tensor<2x8xf64>) outs(%extracted_slice_8 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_9 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_10 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_15 = tensor.extract_slice %1[0, 8] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %10 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_15 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %11 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %10) -> (tensor<2x8xf64>) {
      %extracted_slice_34 = tensor.extract_slice %extracted_slice[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_10[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_11[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_12[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_13[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_39 = tensor.extract_slice %extracted_slice_14[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_39 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_40: f64, %in_41: f64, %in_42: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_40 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_41 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_42 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_34, %18 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %19 : tensor<2x8xf64>
    }
    %extracted_slice_16 = tensor.extract_slice %inserted_slice[0, 8] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<2x8xf64>) outs(%extracted_slice_16 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %inserted_slice_17 = tensor.insert_slice %12 into %inserted_slice[0, 8] [2, 8] [1, 1] : tensor<2x8xf64> into tensor<2x24xf64>
    %extracted_slice_18 = tensor.extract_slice %arg4[0, 8] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%11, %extracted_slice_18 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_15 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_34: f64, %out: f64):
      %18 = arith.mulf %in, %in_34 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_19 = tensor.extract_slice %3[8] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_20 = linalg.reduce { arith.addf } ins(%13 : tensor<2x8xf64>) outs(%extracted_slice_19 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_21 = linalg.reduce { arith.addf } ins(%reduced_20 : tensor<8xf64>) outs(%reduced_9 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_22 = tensor.extract_slice %arg0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_23 = tensor.extract_slice %arg1[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_24 = tensor.extract_slice %arg2[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_25 = tensor.extract_slice %arg3[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_26 = tensor.extract_slice %0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_27 = tensor.extract_slice %1[0, 16] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %14 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_27 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %15 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %14) -> (tensor<2x8xf64>) {
      %extracted_slice_34 = tensor.extract_slice %extracted_slice[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_22[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_23[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_24[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_25[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_39 = tensor.extract_slice %extracted_slice_26[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_39 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_40: f64, %in_41: f64, %in_42: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_40 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_41 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_42 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_34, %18 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %19 : tensor<2x8xf64>
    }
    %extracted_slice_28 = tensor.extract_slice %inserted_slice_17[0, 16] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<2x8xf64>) outs(%extracted_slice_28 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %inserted_slice_29 = tensor.insert_slice %16 into %inserted_slice_17[0, 16] [2, 8] [1, 1] : tensor<2x8xf64> into tensor<2x24xf64>
    %extracted_slice_30 = tensor.extract_slice %arg4[0, 16] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%15, %extracted_slice_30 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_27 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_34: f64, %out: f64):
      %18 = arith.mulf %in, %in_34 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_31 = tensor.extract_slice %3[16] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_32 = linalg.reduce { arith.addf } ins(%17 : tensor<2x8xf64>) outs(%extracted_slice_31 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_33 = linalg.reduce { arith.addf } ins(%reduced_32 : tensor<8xf64>) outs(%reduced_21 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_33[] : tensor<f64>
    return %inserted_slice_29, %extracted : tensor<2x24xf64>, f64
  }
  func.func @vdw_core_b1_eo_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<2x24xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %extracted_slice = tensor.extract_slice %arg4[0, 0] [2, 20] [1, 1] : tensor<2x24xf64> to tensor<2x20xf64>
    %0 = tensor.empty() : tensor<20x24xf64>
    %1 = tensor.empty() : tensor<2x24xf64>
    %2 = tensor.empty() : tensor<24xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<24xf64>) -> tensor<24xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice_0 = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_5 = tensor.extract_slice %1[0, 0] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_5 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %7 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %6) -> (tensor<2x8xf64>) {
      %extracted_slice_29 = tensor.extract_slice %extracted_slice[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_0[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_1[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_2[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_3[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_4[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_35: f64, %in_36: f64, %in_37: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_35 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_36 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_37 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_29, %15 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %16 : tensor<2x8xf64>
    }
    %extracted_slice_6 = tensor.extract_slice %arg4[0, 0] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_6 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_5 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_29: f64, %out: f64):
      %15 = arith.mulf %in, %in_29 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_7 = tensor.extract_slice %3[0] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%8 : tensor<2x8xf64>) outs(%extracted_slice_7 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_8 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_9 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %1[0, 8] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %9 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_14 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %10 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %9) -> (tensor<2x8xf64>) {
      %extracted_slice_29 = tensor.extract_slice %extracted_slice[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_9[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_10[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_11[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_12[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_13[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_35: f64, %in_36: f64, %in_37: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_35 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_36 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_37 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_29, %15 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %16 : tensor<2x8xf64>
    }
    %extracted_slice_15 = tensor.extract_slice %arg4[0, 8] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_15 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_14 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_29: f64, %out: f64):
      %15 = arith.mulf %in, %in_29 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_16 = tensor.extract_slice %3[8] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_17 = linalg.reduce { arith.addf } ins(%11 : tensor<2x8xf64>) outs(%extracted_slice_16 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_18 = linalg.reduce { arith.addf } ins(%reduced_17 : tensor<8xf64>) outs(%reduced_8 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_19 = tensor.extract_slice %arg0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_20 = tensor.extract_slice %arg1[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_21 = tensor.extract_slice %arg2[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_22 = tensor.extract_slice %arg3[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_23 = tensor.extract_slice %0[0, 16] [20, 8] [1, 1] : tensor<20x24xf64> to tensor<20x8xf64>
    %extracted_slice_24 = tensor.extract_slice %1[0, 16] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %12 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_24 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %13 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %12) -> (tensor<2x8xf64>) {
      %extracted_slice_29 = tensor.extract_slice %extracted_slice[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_19[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_20[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_21[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_22[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_23[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_35: f64, %in_36: f64, %in_37: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_35 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_36 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_37 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_29, %15 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %16 : tensor<2x8xf64>
    }
    %extracted_slice_25 = tensor.extract_slice %arg4[0, 16] [2, 8] [1, 1] : tensor<2x24xf64> to tensor<2x8xf64>
    %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%13, %extracted_slice_25 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_24 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_29: f64, %out: f64):
      %15 = arith.mulf %in, %in_29 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_26 = tensor.extract_slice %3[16] [8] [1] : tensor<24xf64> to tensor<8xf64>
    %reduced_27 = linalg.reduce { arith.addf } ins(%14 : tensor<2x8xf64>) outs(%extracted_slice_26 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_28 = linalg.reduce { arith.addf } ins(%reduced_27 : tensor<8xf64>) outs(%reduced_18 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_28[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_batch_b2_inplace_pad24(%arg0: tensor<1025x20x24xf64>, %arg1: tensor<1025x20x24xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x24xf64> {bufferization.writable = true}, %arg8: index, %arg9: index, %arg10: index, %arg11: f64) -> (tensor<4096x2x24xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0:2 = scf.for %arg12 = %c0 to %arg10 step %c1 iter_args(%arg13 = %arg7, %arg14 = %cst) -> (tensor<4096x2x24xf64>, f64) {
      %extracted = tensor.extract %arg2[%arg12] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg12] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg12] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg12] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg12] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %3 = arith.addi %arg9, %arg12 : index
      %4 = arith.subi %arg8, %3 : index
      %extracted_slice_7 = tensor.extract_slice %arg13[%3, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %extracted_slice_8 = tensor.extract_slice %arg13[%4, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %5 = tensor.empty() : tensor<4x24xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %5[0, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %6:2 = func.call @vdw_core_b2_full_pad24(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %5, %extracted_0, %extracted_1, %extracted_2, %extracted_3, %arg11) : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<4x24xf64>, tensor<4x24xf64>, f64, f64, f64, f64, f64) -> (tensor<4x24xf64>, f64)
      %extracted_slice_10 = tensor.extract_slice %6#0[0, 0] [2, 24] [1, 1] : tensor<4x24xf64> to tensor<2x24xf64>
      %extracted_slice_11 = tensor.extract_slice %6#0[2, 0] [2, 24] [1, 1] : tensor<4x24xf64> to tensor<2x24xf64>
      %inserted_slice_12 = tensor.insert_slice %extracted_slice_10 into %arg13[%3, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
      %inserted_slice_13 = tensor.insert_slice %extracted_slice_11 into %inserted_slice_12[%4, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
      %7 = arith.addf %arg14, %6#1 : f64
      scf.yield %inserted_slice_13, %7 : tensor<4096x2x24xf64>, f64
    }
    return %0#0, %0#1 : tensor<4096x2x24xf64>, f64
  }
  func.func @vdw_batch_b2_eo_pad24(%arg0: tensor<1025x20x24xf64>, %arg1: tensor<1025x20x24xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x24xf64>, %arg8: index, %arg9: index, %arg10: index) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = scf.for %arg11 = %c0 to %arg10 step %c1 iter_args(%arg12 = %cst) -> (f64) {
      %extracted = tensor.extract %arg2[%arg11] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg11] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg11] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg11] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg11] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %3 = arith.addi %arg9, %arg11 : index
      %4 = arith.subi %arg8, %3 : index
      %extracted_slice_7 = tensor.extract_slice %arg7[%3, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %extracted_slice_8 = tensor.extract_slice %arg7[%4, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %5 = tensor.empty() : tensor<4x24xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %5[0, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %6 = func.call @vdw_core_b2_eo_pad24(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %extracted_0, %extracted_1, %extracted_2, %extracted_3) : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<4x24xf64>, f64, f64, f64, f64) -> f64
      %7 = arith.addf %arg12, %6 : f64
      scf.yield %7 : f64
    }
    return %0 : f64
  }
  func.func @vdw_single_b1_inplace_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<4096x2x24xf64> {bufferization.writable = true}, %arg5: index, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4096x2x24xf64>, f64) {
    %extracted_slice = tensor.extract_slice %arg4[%arg5, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
    %0 = tensor.empty() : tensor<2x24xf64>
    %1:2 = call @vdw_core_b1_full_pad24(%arg0, %arg1, %arg2, %arg3, %extracted_slice, %0, %arg6, %arg7, %arg8, %arg9, %arg10) : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<2x24xf64>, tensor<2x24xf64>, f64, f64, f64, f64, f64) -> (tensor<2x24xf64>, f64)
    %inserted_slice = tensor.insert_slice %1#0 into %arg4[%arg5, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
    return %inserted_slice, %1#1 : tensor<4096x2x24xf64>, f64
  }
  func.func @vdw_core_b2_full_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: tensor<4x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4x20xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<4x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<20xf64>) -> tensor<20xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %7 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %6) -> (tensor<4x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_3[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_0[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_1[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_2[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_33, %18 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %19 : tensor<4x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg5[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<4x8xf64>) outs(%extracted_slice_5 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %inserted_slice = tensor.insert_slice %8 into %arg5[0, 0] [4, 8] [1, 1] : tensor<4x8xf64> into tensor<4x20xf64>
    %extracted_slice_6 = tensor.extract_slice %arg4[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %9 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_6 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_4 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %18 = arith.mulf %in, %in_33 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_7 = tensor.extract_slice %3[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%9 : tensor<4x8xf64>) outs(%extracted_slice_7 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_8 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_9 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %1[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %10 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_14 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %11 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %10) -> (tensor<4x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_13[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_9[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_10[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_11[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_12[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_33, %18 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %19 : tensor<4x8xf64>
    }
    %extracted_slice_15 = tensor.extract_slice %inserted_slice[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<4x8xf64>) outs(%extracted_slice_15 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %inserted_slice_16 = tensor.insert_slice %12 into %inserted_slice[0, 8] [4, 8] [1, 1] : tensor<4x8xf64> into tensor<4x20xf64>
    %extracted_slice_17 = tensor.extract_slice %arg4[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%11, %extracted_slice_17 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_14 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %18 = arith.mulf %in, %in_33 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_18 = tensor.extract_slice %3[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced_19 = linalg.reduce { arith.addf } ins(%13 : tensor<4x8xf64>) outs(%extracted_slice_18 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_20 = linalg.reduce { arith.addf } ins(%reduced_19 : tensor<8xf64>) outs(%reduced_8 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_21 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_24 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_25 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_26 = tensor.extract_slice %1[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %14 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_26 : tensor<4x4xf64>) -> tensor<4x4xf64>
    %15 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %14) -> (tensor<4x4xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_25[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_21[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_22[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_23[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_24[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_34 : tensor<1x4xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x4xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_33, %18 : tensor<4x1xf64>, tensor<1x4xf64>) outs(%arg12 : tensor<4x4xf64>) -> tensor<4x4xf64>
      scf.yield %19 : tensor<4x4xf64>
    }
    %extracted_slice_27 = tensor.extract_slice %inserted_slice_16[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<4x4xf64>) outs(%extracted_slice_27 : tensor<4x4xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<4x4xf64>
    %inserted_slice_28 = tensor.insert_slice %16 into %inserted_slice_16[0, 16] [4, 4] [1, 1] : tensor<4x4xf64> into tensor<4x20xf64>
    %extracted_slice_29 = tensor.extract_slice %arg4[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%15, %extracted_slice_29 : tensor<4x4xf64>, tensor<4x4xf64>) outs(%extracted_slice_26 : tensor<4x4xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %18 = arith.mulf %in, %in_33 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<4x4xf64>
    %extracted_slice_30 = tensor.extract_slice %3[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %reduced_31 = linalg.reduce { arith.addf } ins(%17 : tensor<4x4xf64>) outs(%extracted_slice_30 : tensor<4xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_32 = linalg.reduce { arith.addf } ins(%reduced_31 : tensor<4xf64>) outs(%reduced_20 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_32[] : tensor<f64>
    return %inserted_slice_28, %extracted : tensor<4x20xf64>, f64
  }
  func.func @vdw_core_b2_eo_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<4x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<20xf64>) -> tensor<20xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %7 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %6) -> (tensor<4x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_3[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_0[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_1[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_2[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_28, %15 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %16 : tensor<4x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg4[0, 0] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_5 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_4 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %15 = arith.mulf %in, %in_28 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_6 = tensor.extract_slice %3[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%8 : tensor<4x8xf64>) outs(%extracted_slice_6 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_7 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_8 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_9 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %1[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %9 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_13 : tensor<4x8xf64>) -> tensor<4x8xf64>
    %10 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %9) -> (tensor<4x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_12[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_8[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_9[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_10[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_11[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_28, %15 : tensor<4x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<4x8xf64>) -> tensor<4x8xf64>
      scf.yield %16 : tensor<4x8xf64>
    }
    %extracted_slice_14 = tensor.extract_slice %arg4[0, 8] [4, 8] [1, 1] : tensor<4x20xf64> to tensor<4x8xf64>
    %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_14 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%extracted_slice_13 : tensor<4x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %15 = arith.mulf %in, %in_28 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<4x8xf64>
    %extracted_slice_15 = tensor.extract_slice %3[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced_16 = linalg.reduce { arith.addf } ins(%11 : tensor<4x8xf64>) outs(%extracted_slice_15 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_17 = linalg.reduce { arith.addf } ins(%reduced_16 : tensor<8xf64>) outs(%reduced_7 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_18 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_19 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_20 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_21 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %1[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %12 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_23 : tensor<4x4xf64>) -> tensor<4x4xf64>
    %13 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %12) -> (tensor<4x4xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [4, 1] [1, 1] : tensor<4x20xf64> to tensor<4x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_22[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_18[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_19[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_20[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_21[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_29 : tensor<1x4xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x4xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_28, %15 : tensor<4x1xf64>, tensor<1x4xf64>) outs(%arg10 : tensor<4x4xf64>) -> tensor<4x4xf64>
      scf.yield %16 : tensor<4x4xf64>
    }
    %extracted_slice_24 = tensor.extract_slice %arg4[0, 16] [4, 4] [1, 1] : tensor<4x20xf64> to tensor<4x4xf64>
    %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%13, %extracted_slice_24 : tensor<4x4xf64>, tensor<4x4xf64>) outs(%extracted_slice_23 : tensor<4x4xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %15 = arith.mulf %in, %in_28 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<4x4xf64>
    %extracted_slice_25 = tensor.extract_slice %3[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %reduced_26 = linalg.reduce { arith.addf } ins(%14 : tensor<4x4xf64>) outs(%extracted_slice_25 : tensor<4xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_27 = linalg.reduce { arith.addf } ins(%reduced_26 : tensor<4xf64>) outs(%reduced_17 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_27[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_core_b1_full_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: tensor<2x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<2x20xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<2x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<20xf64>) -> tensor<20xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %7 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %6) -> (tensor<2x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_3[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_0[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_1[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_2[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_33, %18 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %19 : tensor<2x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg5[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<2x8xf64>) outs(%extracted_slice_5 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %inserted_slice = tensor.insert_slice %8 into %arg5[0, 0] [2, 8] [1, 1] : tensor<2x8xf64> into tensor<2x20xf64>
    %extracted_slice_6 = tensor.extract_slice %arg4[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %9 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_6 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_4 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %18 = arith.mulf %in, %in_33 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_7 = tensor.extract_slice %3[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%9 : tensor<2x8xf64>) outs(%extracted_slice_7 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_8 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_9 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_14 = tensor.extract_slice %1[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %10 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_14 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %11 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %10) -> (tensor<2x8xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_13[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_9[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_10[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_11[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_12[%arg11, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_34 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x8xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_33, %18 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg12 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %19 : tensor<2x8xf64>
    }
    %extracted_slice_15 = tensor.extract_slice %inserted_slice[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<2x8xf64>) outs(%extracted_slice_15 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %inserted_slice_16 = tensor.insert_slice %12 into %inserted_slice[0, 8] [2, 8] [1, 1] : tensor<2x8xf64> into tensor<2x20xf64>
    %extracted_slice_17 = tensor.extract_slice %arg4[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%11, %extracted_slice_17 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_14 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %18 = arith.mulf %in, %in_33 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_18 = tensor.extract_slice %3[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced_19 = linalg.reduce { arith.addf } ins(%13 : tensor<2x8xf64>) outs(%extracted_slice_18 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_20 = linalg.reduce { arith.addf } ins(%reduced_19 : tensor<8xf64>) outs(%reduced_8 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_21 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_24 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_25 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_26 = tensor.extract_slice %1[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %14 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_26 : tensor<2x4xf64>) -> tensor<2x4xf64>
    %15 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %14) -> (tensor<2x4xf64>) {
      %extracted_slice_33 = tensor.extract_slice %arg4[0, %arg11] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_34 = tensor.extract_slice %extracted_slice_25[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_35 = tensor.extract_slice %extracted_slice_21[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_36 = tensor.extract_slice %extracted_slice_22[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_37 = tensor.extract_slice %extracted_slice_23[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_38 = tensor.extract_slice %extracted_slice_24[%arg11, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %18 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_35, %extracted_slice_36, %extracted_slice_37, %extracted_slice_38 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_34 : tensor<1x4xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_39: f64, %in_40: f64, %in_41: f64, %out: f64):
        %20 = arith.mulf %arg6, %in fastmath<contract> : f64
        %21 = arith.mulf %arg7, %in_39 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.mulf %arg8, %in_40 fastmath<contract> : f64
        %24 = arith.mulf %arg9, %in_41 fastmath<contract> : f64
        %25 = arith.addf %23, %24 fastmath<contract> : f64
        %26 = arith.addf %22, %25 fastmath<contract> : f64
        linalg.yield %26 : f64
      } -> tensor<1x4xf64>
      %19 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_33, %18 : tensor<2x1xf64>, tensor<1x4xf64>) outs(%arg12 : tensor<2x4xf64>) -> tensor<2x4xf64>
      scf.yield %19 : tensor<2x4xf64>
    }
    %extracted_slice_27 = tensor.extract_slice %inserted_slice_16[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<2x4xf64>) outs(%extracted_slice_27 : tensor<2x4xf64>) attrs =  {pilot.role = "consumer_scale"} {
    ^bb0(%in: f64, %out: f64):
      %18 = arith.mulf %arg10, %in : f64
      linalg.yield %18 : f64
    } -> tensor<2x4xf64>
    %inserted_slice_28 = tensor.insert_slice %16 into %inserted_slice_16[0, 16] [2, 4] [1, 1] : tensor<2x4xf64> into tensor<2x20xf64>
    %extracted_slice_29 = tensor.extract_slice %arg4[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%15, %extracted_slice_29 : tensor<2x4xf64>, tensor<2x4xf64>) outs(%extracted_slice_26 : tensor<2x4xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_33: f64, %out: f64):
      %18 = arith.mulf %in, %in_33 fastmath<contract> : f64
      linalg.yield %18 : f64
    } -> tensor<2x4xf64>
    %extracted_slice_30 = tensor.extract_slice %3[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %reduced_31 = linalg.reduce { arith.addf } ins(%17 : tensor<2x4xf64>) outs(%extracted_slice_30 : tensor<4xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_32 = linalg.reduce { arith.addf } ins(%reduced_31 : tensor<4xf64>) outs(%reduced_20 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_32[] : tensor<f64>
    return %inserted_slice_28, %extracted : tensor<2x20xf64>, f64
  }
  func.func @vdw_core_b1_eo_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<20x20xf64>
    %1 = tensor.empty() : tensor<2x20xf64>
    %2 = tensor.empty() : tensor<20xf64>
    %3 = linalg.fill {pilot.role = "fill_dotcol"} ins(%cst : f64) outs(%2 : tensor<20xf64>) -> tensor<20xf64>
    %4 = tensor.empty() : tensor<f64>
    %5 = linalg.fill ins(%cst : f64) outs(%4 : tensor<f64>) -> tensor<f64>
    %extracted_slice = tensor.extract_slice %arg0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_1 = tensor.extract_slice %arg2[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_2 = tensor.extract_slice %arg3[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_3 = tensor.extract_slice %0[0, 0] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %6 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_4 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %7 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %6) -> (tensor<2x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_3[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_0[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_1[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_2[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_28, %15 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %16 : tensor<2x8xf64>
    }
    %extracted_slice_5 = tensor.extract_slice %arg4[0, 0] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %extracted_slice_5 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_4 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %15 = arith.mulf %in, %in_28 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_6 = tensor.extract_slice %3[0] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced = linalg.reduce { arith.addf } ins(%8 : tensor<2x8xf64>) outs(%extracted_slice_6 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_7 = linalg.reduce { arith.addf } ins(%reduced : tensor<8xf64>) outs(%5 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_8 = tensor.extract_slice %arg0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_9 = tensor.extract_slice %arg1[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_10 = tensor.extract_slice %arg2[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_11 = tensor.extract_slice %arg3[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_12 = tensor.extract_slice %0[0, 8] [20, 8] [1, 1] : tensor<20x20xf64> to tensor<20x8xf64>
    %extracted_slice_13 = tensor.extract_slice %1[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %9 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_13 : tensor<2x8xf64>) -> tensor<2x8xf64>
    %10 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %9) -> (tensor<2x8xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_12[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_8[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_9[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_10[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_11[%arg9, 0] [1, 8] [1, 1] : tensor<20x8xf64> to tensor<1x8xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) outs(%extracted_slice_29 : tensor<1x8xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x8xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_28, %15 : tensor<2x1xf64>, tensor<1x8xf64>) outs(%arg10 : tensor<2x8xf64>) -> tensor<2x8xf64>
      scf.yield %16 : tensor<2x8xf64>
    }
    %extracted_slice_14 = tensor.extract_slice %arg4[0, 8] [2, 8] [1, 1] : tensor<2x20xf64> to tensor<2x8xf64>
    %11 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %extracted_slice_14 : tensor<2x8xf64>, tensor<2x8xf64>) outs(%extracted_slice_13 : tensor<2x8xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %15 = arith.mulf %in, %in_28 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<2x8xf64>
    %extracted_slice_15 = tensor.extract_slice %3[8] [8] [1] : tensor<20xf64> to tensor<8xf64>
    %reduced_16 = linalg.reduce { arith.addf } ins(%11 : tensor<2x8xf64>) outs(%extracted_slice_15 : tensor<8xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_17 = linalg.reduce { arith.addf } ins(%reduced_16 : tensor<8xf64>) outs(%reduced_7 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted_slice_18 = tensor.extract_slice %arg0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_19 = tensor.extract_slice %arg1[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_20 = tensor.extract_slice %arg2[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_21 = tensor.extract_slice %arg3[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_22 = tensor.extract_slice %0[0, 16] [20, 4] [1, 1] : tensor<20x20xf64> to tensor<20x4xf64>
    %extracted_slice_23 = tensor.extract_slice %1[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %12 = linalg.fill {pilot.role = "fill_acc"} ins(%cst : f64) outs(%extracted_slice_23 : tensor<2x4xf64>) -> tensor<2x4xf64>
    %13 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %12) -> (tensor<2x4xf64>) {
      %extracted_slice_28 = tensor.extract_slice %arg4[0, %arg9] [2, 1] [1, 1] : tensor<2x20xf64> to tensor<2x1xf64>
      %extracted_slice_29 = tensor.extract_slice %extracted_slice_22[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_30 = tensor.extract_slice %extracted_slice_18[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_31 = tensor.extract_slice %extracted_slice_19[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_32 = tensor.extract_slice %extracted_slice_20[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %extracted_slice_33 = tensor.extract_slice %extracted_slice_21[%arg9, 0] [1, 4] [1, 1] : tensor<20x4xf64> to tensor<1x4xf64>
      %15 = linalg.generic {indexing_maps = [#map, #map, #map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice_30, %extracted_slice_31, %extracted_slice_32, %extracted_slice_33 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) outs(%extracted_slice_29 : tensor<1x4xf64>) attrs =  {pilot.role = "producer"} {
      ^bb0(%in: f64, %in_34: f64, %in_35: f64, %in_36: f64, %out: f64):
        %17 = arith.mulf %arg5, %in fastmath<contract> : f64
        %18 = arith.mulf %arg6, %in_34 fastmath<contract> : f64
        %19 = arith.addf %17, %18 fastmath<contract> : f64
        %20 = arith.mulf %arg7, %in_35 fastmath<contract> : f64
        %21 = arith.mulf %arg8, %in_36 fastmath<contract> : f64
        %22 = arith.addf %20, %21 fastmath<contract> : f64
        %23 = arith.addf %19, %22 fastmath<contract> : f64
        linalg.yield %23 : f64
      } -> tensor<1x4xf64>
      %16 = linalg.matmul {pilot.role = "contraction"} ins(%extracted_slice_28, %15 : tensor<2x1xf64>, tensor<1x4xf64>) outs(%arg10 : tensor<2x4xf64>) -> tensor<2x4xf64>
      scf.yield %16 : tensor<2x4xf64>
    }
    %extracted_slice_24 = tensor.extract_slice %arg4[0, 16] [2, 4] [1, 1] : tensor<2x20xf64> to tensor<2x4xf64>
    %14 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%13, %extracted_slice_24 : tensor<2x4xf64>, tensor<2x4xf64>) outs(%extracted_slice_23 : tensor<2x4xf64>) attrs =  {pilot.role = "consumer_dotmul"} {
    ^bb0(%in: f64, %in_28: f64, %out: f64):
      %15 = arith.mulf %in, %in_28 fastmath<contract> : f64
      linalg.yield %15 : f64
    } -> tensor<2x4xf64>
    %extracted_slice_25 = tensor.extract_slice %3[16] [4] [1] : tensor<20xf64> to tensor<4xf64>
    %reduced_26 = linalg.reduce { arith.addf } ins(%14 : tensor<2x4xf64>) outs(%extracted_slice_25 : tensor<4xf64>) dimensions = [0]  {pilot.role = "consumer_dotcol"}
    %reduced_27 = linalg.reduce { arith.addf } ins(%reduced_26 : tensor<4xf64>) outs(%reduced_17 : tensor<f64>) dimensions = [0]  {pilot.role = "consumer_dotred"}
    %extracted = tensor.extract %reduced_27[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_batch_b2_inplace_pad20(%arg0: tensor<1025x20x20xf64>, %arg1: tensor<1025x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x20xf64> {bufferization.writable = true}, %arg8: index, %arg9: index, %arg10: index, %arg11: f64) -> (tensor<4096x2x20xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0:2 = scf.for %arg12 = %c0 to %arg10 step %c1 iter_args(%arg13 = %arg7, %arg14 = %cst) -> (tensor<4096x2x20xf64>, f64) {
      %extracted = tensor.extract %arg2[%arg12] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg12] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg12] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg12] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg12] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %3 = arith.addi %arg9, %arg12 : index
      %4 = arith.subi %arg8, %3 : index
      %extracted_slice_7 = tensor.extract_slice %arg13[%3, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %extracted_slice_8 = tensor.extract_slice %arg13[%4, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %5 = tensor.empty() : tensor<4x20xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %5[0, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %6:2 = func.call @vdw_core_b2_full_pad20(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %5, %extracted_0, %extracted_1, %extracted_2, %extracted_3, %arg11) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64, f64) -> (tensor<4x20xf64>, f64)
      %extracted_slice_10 = tensor.extract_slice %6#0[0, 0] [2, 20] [1, 1] : tensor<4x20xf64> to tensor<2x20xf64>
      %extracted_slice_11 = tensor.extract_slice %6#0[2, 0] [2, 20] [1, 1] : tensor<4x20xf64> to tensor<2x20xf64>
      %inserted_slice_12 = tensor.insert_slice %extracted_slice_10 into %arg13[%3, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
      %inserted_slice_13 = tensor.insert_slice %extracted_slice_11 into %inserted_slice_12[%4, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
      %7 = arith.addf %arg14, %6#1 : f64
      scf.yield %inserted_slice_13, %7 : tensor<4096x2x20xf64>, f64
    }
    return %0#0, %0#1 : tensor<4096x2x20xf64>, f64
  }
  func.func @vdw_batch_b2_eo_pad20(%arg0: tensor<1025x20x20xf64>, %arg1: tensor<1025x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x20xf64>, %arg8: index, %arg9: index, %arg10: index) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = scf.for %arg11 = %c0 to %arg10 step %c1 iter_args(%arg12 = %cst) -> (f64) {
      %extracted = tensor.extract %arg2[%arg11] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg11] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg11] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg11] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg11] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %3 = arith.addi %arg9, %arg11 : index
      %4 = arith.subi %arg8, %3 : index
      %extracted_slice_7 = tensor.extract_slice %arg7[%3, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %extracted_slice_8 = tensor.extract_slice %arg7[%4, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %5 = tensor.empty() : tensor<4x20xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %5[0, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %6 = func.call @vdw_core_b2_eo_pad20(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %extracted_0, %extracted_1, %extracted_2, %extracted_3) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64) -> f64
      %7 = arith.addf %arg12, %6 : f64
      scf.yield %7 : f64
    }
    return %0 : f64
  }
  func.func @vdw_single_b1_inplace_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4096x2x20xf64> {bufferization.writable = true}, %arg5: index, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4096x2x20xf64>, f64) {
    %extracted_slice = tensor.extract_slice %arg4[%arg5, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
    %0 = tensor.empty() : tensor<2x20xf64>
    %1:2 = call @vdw_core_b1_full_pad20(%arg0, %arg1, %arg2, %arg3, %extracted_slice, %0, %arg6, %arg7, %arg8, %arg9, %arg10) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<2x20xf64>, tensor<2x20xf64>, f64, f64, f64, f64, f64) -> (tensor<2x20xf64>, f64)
    %inserted_slice = tensor.insert_slice %1#0 into %arg4[%arg5, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
    return %inserted_slice, %1#1 : tensor<4096x2x20xf64>, f64
  }
}

