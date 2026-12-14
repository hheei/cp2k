// Alternative Transform Dialect optimization schedule (uniform q2=4, zero peeling, AVX2-friendly).
// Demonstrates schedule-payload separation: the exact same semantic payload IR
// (`vdw_energy_payload.mlir`) is re-scheduled for 256-bit AVX2 targets (e.g., Zen 2 `sccpu`)
// with 5 uniform tiles of width 4 (20 / 4 = 5, no remainder tail) fused into ONE single-pass q1 loop!

module attributes {transform.with_named_sequence} {

  transform.named_sequence @fuse_and_tile(%root: !transform.any_op {transform.readonly}) {
    // === 1. @vdw_kernel_b2_full ===
    %f_b2f = transform.structured.match ops{["func.func"]} attributes{sym_name = "vdw_kernel_b2_full"} in %root : (!transform.any_op) -> !transform.any_op
    %in_b2f = transform.structured.match attributes{pilot_op = "interp_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op
    %fu_b2f = transform.structured.match attributes{pilot_op = "fill_u_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op
    %mm_b2f = transform.structured.match attributes{pilot_op = "matvec_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op
    %fp_b2f = transform.structured.match attributes{pilot_op = "fill_p_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op
    %sc_b2f = transform.structured.match attributes{pilot_op = "scale_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op
    %dm_b2f = transform.structured.match attributes{pilot_op = "dotmul_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op
    %dc_b2f = transform.structured.match attributes{pilot_op = "dotcol_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op
    %dr_b2f = transform.structured.match attributes{pilot_op = "dotred_b2_full"} in %f_b2f : (!transform.any_op) -> !transform.any_op

    %dr_b2f_t, %loop_dr_b2f = transform.structured.tile_using_for %dr_b2f tile_sizes [4] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %dc_b2f_t, %loop_dr_b2f_1 = transform.structured.fuse_into_containing_op %dc_b2f into %loop_dr_b2f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fp_b2f_t, %loop_dr_b2f_2 = transform.structured.fuse_into_containing_op %fp_b2f into %loop_dr_b2f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %dm_b2f_t, %loop_dr_b2f_3 = transform.structured.fuse_into_containing_op %dm_b2f into %loop_dr_b2f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)

    %sc_b2f_t, %loop_sc_b2f = transform.structured.tile_using_for %sc_b2f tile_sizes [0, 4] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    transform.apply_cse to %f_b2f : !transform.any_op
    %loop_b2f = transform.loop.fuse_sibling %loop_sc_b2f into %loop_dr_b2f : (!transform.op<"scf.for">, !transform.op<"scf.for">) -> !transform.op<"scf.for">
    transform.apply_cse to %f_b2f : !transform.any_op

    %mm_b2f_q2, %loop_b2f_1 = transform.structured.fuse_into_containing_op %mm_b2f into %loop_b2f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fu_b2f_q2, %loop_b2f_2 = transform.structured.fuse_into_containing_op %fu_b2f into %loop_b2f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %in_b2f_q2, %loop_b2f_3 = transform.structured.fuse_into_containing_op %in_b2f into %loop_b2f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %mm_b2f_q1, %loop_q1_b2f = transform.structured.tile_using_for %mm_b2f_q2 tile_sizes [0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %in_b2f_q1, %loop_q1_b2f_1 = transform.structured.fuse_into_containing_op %in_b2f_q2 into %loop_q1_b2f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)

    transform.apply_patterns to %f_b2f {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.tensor.fold_tensor_subset_ops
    } : !transform.any_op
    transform.apply_cse to %f_b2f : !transform.any_op

    // === 2. @vdw_kernel_b2_eo ===
    %f_b2eo = transform.structured.match ops{["func.func"]} attributes{sym_name = "vdw_kernel_b2_eo"} in %root : (!transform.any_op) -> !transform.any_op
    %in_b2eo = transform.structured.match attributes{pilot_op = "interp_b2_eo"} in %f_b2eo : (!transform.any_op) -> !transform.any_op
    %fu_b2eo = transform.structured.match attributes{pilot_op = "fill_u_b2_eo"} in %f_b2eo : (!transform.any_op) -> !transform.any_op
    %mm_b2eo = transform.structured.match attributes{pilot_op = "matvec_b2_eo"} in %f_b2eo : (!transform.any_op) -> !transform.any_op
    %fp_b2eo = transform.structured.match attributes{pilot_op = "fill_p_b2_eo"} in %f_b2eo : (!transform.any_op) -> !transform.any_op
    %dm_b2eo = transform.structured.match attributes{pilot_op = "dotmul_b2_eo"} in %f_b2eo : (!transform.any_op) -> !transform.any_op
    %dc_b2eo = transform.structured.match attributes{pilot_op = "dotcol_b2_eo"} in %f_b2eo : (!transform.any_op) -> !transform.any_op
    %dr_b2eo = transform.structured.match attributes{pilot_op = "dotred_b2_eo"} in %f_b2eo : (!transform.any_op) -> !transform.any_op

    %dr_b2eo_t, %loop_b2eo = transform.structured.tile_using_for %dr_b2eo tile_sizes [4] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %dc_b2eo_t, %loop_b2eo_1 = transform.structured.fuse_into_containing_op %dc_b2eo into %loop_b2eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fp_b2eo_t, %loop_b2eo_2 = transform.structured.fuse_into_containing_op %fp_b2eo into %loop_b2eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %dm_b2eo_t, %loop_b2eo_3 = transform.structured.fuse_into_containing_op %dm_b2eo into %loop_b2eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %mm_b2eo_q2, %loop_b2eo_4 = transform.structured.fuse_into_containing_op %mm_b2eo into %loop_b2eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fu_b2eo_q2, %loop_b2eo_5 = transform.structured.fuse_into_containing_op %fu_b2eo into %loop_b2eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %in_b2eo_q2, %loop_b2eo_6 = transform.structured.fuse_into_containing_op %in_b2eo into %loop_b2eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %mm_b2eo_q1, %loop_q1_b2eo = transform.structured.tile_using_for %mm_b2eo_q2 tile_sizes [0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %in_b2eo_q1, %loop_q1_b2eo_1 = transform.structured.fuse_into_containing_op %in_b2eo_q2 into %loop_q1_b2eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.apply_patterns to %f_b2eo {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.tensor.fold_tensor_subset_ops
    } : !transform.any_op
    transform.apply_cse to %f_b2eo : !transform.any_op

    // === 3. @vdw_kernel_b1_full ===
    %f_b1f = transform.structured.match ops{["func.func"]} attributes{sym_name = "vdw_kernel_b1_full"} in %root : (!transform.any_op) -> !transform.any_op
    %in_b1f = transform.structured.match attributes{pilot_op = "interp_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op
    %fu_b1f = transform.structured.match attributes{pilot_op = "fill_u_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op
    %mm_b1f = transform.structured.match attributes{pilot_op = "matvec_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op
    %fp_b1f = transform.structured.match attributes{pilot_op = "fill_p_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op
    %sc_b1f = transform.structured.match attributes{pilot_op = "scale_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op
    %dm_b1f = transform.structured.match attributes{pilot_op = "dotmul_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op
    %dc_b1f = transform.structured.match attributes{pilot_op = "dotcol_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op
    %dr_b1f = transform.structured.match attributes{pilot_op = "dotred_b1_full"} in %f_b1f : (!transform.any_op) -> !transform.any_op

    %dr_b1f_t, %loop_dr_b1f = transform.structured.tile_using_for %dr_b1f tile_sizes [4] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %dc_b1f_t, %loop_dr_b1f_1 = transform.structured.fuse_into_containing_op %dc_b1f into %loop_dr_b1f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fp_b1f_t, %loop_dr_b1f_2 = transform.structured.fuse_into_containing_op %fp_b1f into %loop_dr_b1f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %dm_b1f_t, %loop_dr_b1f_3 = transform.structured.fuse_into_containing_op %dm_b1f into %loop_dr_b1f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %sc_b1f_t, %loop_sc_b1f = transform.structured.tile_using_for %sc_b1f tile_sizes [0, 4] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    transform.apply_cse to %f_b1f : !transform.any_op
    %loop_b1f = transform.loop.fuse_sibling %loop_sc_b1f into %loop_dr_b1f : (!transform.op<"scf.for">, !transform.op<"scf.for">) -> !transform.op<"scf.for">
    transform.apply_cse to %f_b1f : !transform.any_op
    %mm_b1f_q2, %loop_b1f_1 = transform.structured.fuse_into_containing_op %mm_b1f into %loop_b1f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fu_b1f_q2, %loop_b1f_2 = transform.structured.fuse_into_containing_op %fu_b1f into %loop_b1f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %in_b1f_q2, %loop_b1f_3 = transform.structured.fuse_into_containing_op %in_b1f into %loop_b1f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %mm_b1f_q1, %loop_q1_b1f = transform.structured.tile_using_for %mm_b1f_q2 tile_sizes [0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %in_b1f_q1, %loop_q1_b1f_1 = transform.structured.fuse_into_containing_op %in_b1f_q2 into %loop_q1_b1f : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.apply_patterns to %f_b1f {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.tensor.fold_tensor_subset_ops
    } : !transform.any_op
    transform.apply_cse to %f_b1f : !transform.any_op

    // === 4. @vdw_kernel_b1_eo ===
    %f_b1eo = transform.structured.match ops{["func.func"]} attributes{sym_name = "vdw_kernel_b1_eo"} in %root : (!transform.any_op) -> !transform.any_op
    %in_b1eo = transform.structured.match attributes{pilot_op = "interp_b1_eo"} in %f_b1eo : (!transform.any_op) -> !transform.any_op
    %fu_b1eo = transform.structured.match attributes{pilot_op = "fill_u_b1_eo"} in %f_b1eo : (!transform.any_op) -> !transform.any_op
    %mm_b1eo = transform.structured.match attributes{pilot_op = "matvec_b1_eo"} in %f_b1eo : (!transform.any_op) -> !transform.any_op
    %fp_b1eo = transform.structured.match attributes{pilot_op = "fill_p_b1_eo"} in %f_b1eo : (!transform.any_op) -> !transform.any_op
    %dm_b1eo = transform.structured.match attributes{pilot_op = "dotmul_b1_eo"} in %f_b1eo : (!transform.any_op) -> !transform.any_op
    %dc_b1eo = transform.structured.match attributes{pilot_op = "dotcol_b1_eo"} in %f_b1eo : (!transform.any_op) -> !transform.any_op
    %dr_b1eo = transform.structured.match attributes{pilot_op = "dotred_b1_eo"} in %f_b1eo : (!transform.any_op) -> !transform.any_op

    %dr_b1eo_t, %loop_b1eo = transform.structured.tile_using_for %dr_b1eo tile_sizes [4] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %dc_b1eo_t, %loop_b1eo_1 = transform.structured.fuse_into_containing_op %dc_b1eo into %loop_b1eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fp_b1eo_t, %loop_b1eo_2 = transform.structured.fuse_into_containing_op %fp_b1eo into %loop_b1eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %dm_b1eo_t, %loop_b1eo_3 = transform.structured.fuse_into_containing_op %dm_b1eo into %loop_b1eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %mm_b1eo_q2, %loop_b1eo_4 = transform.structured.fuse_into_containing_op %mm_b1eo into %loop_b1eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fu_b1eo_q2, %loop_b1eo_5 = transform.structured.fuse_into_containing_op %fu_b1eo into %loop_b1eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %in_b1eo_q2, %loop_b1eo_6 = transform.structured.fuse_into_containing_op %in_b1eo into %loop_b1eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %mm_b1eo_q1, %loop_q1_b1eo = transform.structured.tile_using_for %mm_b1eo_q2 tile_sizes [0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %in_b1eo_q1, %loop_q1_b1eo_1 = transform.structured.fuse_into_containing_op %in_b1eo_q2 into %loop_q1_b1eo : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.apply_patterns to %f_b1eo {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.tensor.fold_tensor_subset_ops
    } : !transform.any_op
    transform.apply_cse to %f_b1eo : !transform.any_op

    transform.yield
  }

  transform.named_sequence @vectorize(%root: !transform.any_op {transform.readonly}) {
    %all_funcs = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op

    %non_red = transform.structured.match ops{["linalg.generic", "linalg.matmul", "linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %dc1 = transform.structured.match attributes{pilot_op = "dotcol_b2_full"} in %root : (!transform.any_op) -> !transform.any_op
    %dc2 = transform.structured.match attributes{pilot_op = "dotcol_b2_eo"} in %root : (!transform.any_op) -> !transform.any_op
    %dc3 = transform.structured.match attributes{pilot_op = "dotcol_b1_full"} in %root : (!transform.any_op) -> !transform.any_op
    %dc4 = transform.structured.match attributes{pilot_op = "dotcol_b1_eo"} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %non_red : !transform.any_op
    transform.structured.vectorize %dc1 : !transform.any_op
    transform.structured.vectorize %dc2 : !transform.any_op
    transform.structured.vectorize %dc3 : !transform.any_op
    transform.structured.vectorize %dc4 : !transform.any_op

    transform.apply_patterns to %all_funcs {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.vector.lower_contraction lowering_strategy = "outerproduct"
      transform.apply_patterns.vector.lower_outerproduct
      transform.apply_patterns.vector.lower_multi_reduction lowering_strategy = "innerparallel"
      transform.apply_patterns.vector.lower_transpose lowering_strategy = "shuffle_16x16"
      transform.apply_patterns.vector.lower_broadcast
      transform.apply_patterns.vector.lower_shape_cast
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op

    %rem_linalg = transform.structured.match interface{LinalgOp} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %rem_linalg : !transform.any_op
    transform.apply_patterns to %all_funcs {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.vector.lower_multi_reduction lowering_strategy = "innerreduction"
      transform.apply_patterns.vector.lower_broadcast
      transform.apply_patterns.vector.lower_shape_cast
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op
    transform.apply_cse to %all_funcs : !transform.any_op

    %hoisted = transform.structured.hoist_redundant_vector_transfers %all_funcs : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hoisted {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.tensor.fold_tensor_subset_ops
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op
    transform.apply_cse to %hoisted : !transform.any_op

    transform.yield
  }

  transform.named_sequence @fuse_q1(%root: !transform.any_op {transform.readonly}) {
    // No-op for uniform q2=4 loop (already a single rolled 5-iteration AVX2 loop,
    // fitting cleanly in 16 YMM registers without spills on AVX2-only CPUs like Zen 2).
    transform.yield
  }
}
