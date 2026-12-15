// Transform Module 7: Reusable Masked Dynamic-Span Vectorization & Zero-Spill
// Masked Reduction (Upstream MLIR transform wrappers, zero custom C++ passes).
// Reused by Region 4 CP2K Grid kernels (Ruffini-Horner move_center, fused
// cxy->grid collocate, fused grid->cxy integrate) and future irregular-span ops.

module attributes {transform.with_named_sequence} {

  // 1D dynamic-span masked tiling + vectorization (e.g., fused ortho cxy->grid).
  transform.named_sequence @tile_and_mask_vectorize_1d(
      %root: !transform.any_op {transform.readonly},
      %vf: !transform.param<i64> {transform.readonly}
  ) {
    %funcs = transform.structured.match ops{["func.func"]}
        attributes{pilot.pattern = "grid_masked_1d"} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %op = transform.structured.match attributes{pilot.role = "masked_1d_op"} in %f
          : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_for %op tile_sizes [%vf]
          : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
      transform.structured.vectorize %tiled vector_sizes [%vf]
          : !transform.any_op, !transform.param<i64>
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.vector.lower_masked_transfers
        transform.apply_patterns.vector.lower_broadcast
        transform.apply_patterns.vector.transfer_permutation_patterns
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
    }
    transform.yield
  }

  // 2D static-row x dynamic-col masked tiling + vectorization (e.g., Ruffini-Horner
  // move_center for l=1..4 with nc in {4, 10, 20, 35} rows and dynamic column count).
  transform.named_sequence @tile_and_mask_vectorize_2d(
      %root: !transform.any_op {transform.readonly},
      %vf: !transform.param<i64> {transform.readonly}
  ) {
    %funcs = transform.structured.match ops{["func.func"]}
        attributes{pilot.pattern = "grid_masked_2d"} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %op4  = transform.structured.match attributes{pilot.role = "masked_2d_op", pilot.nc = 4 : i64}  in %f : (!transform.any_op) -> !transform.any_op
      transform.foreach %op4 : !transform.any_op {
      ^bb1(%o: !transform.any_op):
        %t, %l = transform.structured.tile_using_for %o tile_sizes [0, %vf] : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
        transform.structured.vectorize %t vector_sizes [4, %vf] : !transform.any_op, !transform.param<i64>
      }
      %op10 = transform.structured.match attributes{pilot.role = "masked_2d_op", pilot.nc = 10 : i64} in %f : (!transform.any_op) -> !transform.any_op
      transform.foreach %op10 : !transform.any_op {
      ^bb1(%o: !transform.any_op):
        %t, %l = transform.structured.tile_using_for %o tile_sizes [0, %vf] : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
        transform.structured.vectorize %t vector_sizes [10, %vf] : !transform.any_op, !transform.param<i64>
      }
      %op20 = transform.structured.match attributes{pilot.role = "masked_2d_op", pilot.nc = 20 : i64} in %f : (!transform.any_op) -> !transform.any_op
      transform.foreach %op20 : !transform.any_op {
      ^bb1(%o: !transform.any_op):
        %t, %l = transform.structured.tile_using_for %o tile_sizes [0, %vf] : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
        transform.structured.vectorize %t vector_sizes [20, %vf] : !transform.any_op, !transform.param<i64>
      }
      %op35 = transform.structured.match attributes{pilot.role = "masked_2d_op", pilot.nc = 35 : i64} in %f : (!transform.any_op) -> !transform.any_op
      transform.foreach %op35 : !transform.any_op {
      ^bb1(%o: !transform.any_op):
        %t, %l = transform.structured.tile_using_for %o tile_sizes [0, %vf] : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
        transform.structured.vectorize %t vector_sizes [35, %vf] : !transform.any_op, !transform.param<i64>
      }

      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.vector.lower_masked_transfers
        transform.apply_patterns.vector.lower_broadcast
        transform.apply_patterns.vector.lower_transpose lowering_strategy = "shuffle_16x16"
        transform.apply_patterns.vector.transfer_permutation_patterns
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
    }
    transform.yield
  }

  // Peeled unmasked-main + masked-tail 1D plane collocate vectorization
  // (reused by mlir_grid_plane_col_lp0..5 across AVX-512, AVX2, ARM SVE).
  transform.named_sequence @vectorize_plane_col(
      %root: !transform.any_op {transform.readonly},
      %vf: !transform.param<i64> {transform.readonly}
  ) {
    %funcs = transform.structured.match ops{["func.func"]}
        attributes{pilot.pattern = "grid_plane_col"} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %tails = transform.structured.match attributes{pilot.role = "tail_masked_op"} in %f
          : (!transform.any_op) -> !transform.any_op
      transform.foreach %tails : !transform.any_op {
      ^bb1(%t: !transform.any_op):
        transform.structured.vectorize %t vector_sizes [%vf]
            : !transform.any_op, !transform.param<i64>
      }
      %rest = transform.structured.match interface{LinalgOp} in %f
          : (!transform.any_op) -> !transform.any_op
      transform.structured.vectorize %rest : !transform.any_op
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.vector.lower_masked_transfers
        transform.apply_patterns.vector.lower_broadcast
        transform.apply_patterns.vector.transfer_permutation_patterns
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
    }
    transform.yield
  }

  // Zero-spill peeled + static-padded masked reduction vectorization (e.g., fused
  // ortho grid->cxy integrate for lp=0..6: unmasked main loop + masked tail in regs).
  transform.named_sequence @vectorize_masked_reduction(
      %root: !transform.any_op {transform.readonly},
      %vf: !transform.param<i64> {transform.readonly}
  ) {
    %funcs = transform.structured.match ops{["func.func"]}
        attributes{pilot.pattern = "grid_masked_red"} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %pads = transform.structured.match ops{["tensor.pad"]} in %f
          : (!transform.any_op) -> !transform.any_op
      transform.foreach %pads : !transform.any_op {
      ^bb1(%p: !transform.any_op):
        transform.structured.vectorize %p vector_sizes [%vf]
            : !transform.any_op, !transform.param<i64>
      }
      %lops = transform.structured.match interface{LinalgOp} in %f
          : (!transform.any_op) -> !transform.any_op
      transform.structured.vectorize %lops : !transform.any_op
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.vector.lower_masked_transfers
        transform.apply_patterns.vector.lower_multi_reduction lowering_strategy = "innerreduction"
        transform.apply_patterns.vector.lower_broadcast
        transform.apply_patterns.vector.lower_shape_cast
        transform.apply_patterns.vector.cast_away_vector_leading_one_dim
        transform.apply_patterns.vector.transfer_permutation_patterns
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
      %h = transform.structured.hoist_redundant_vector_transfers %f
          : (!transform.any_op) -> !transform.any_op
      transform.apply_patterns to %h {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
        transform.apply_patterns.vector.transfer_permutation_patterns
      } : !transform.any_op
      transform.apply_cse to %h : !transform.any_op
    }
    transform.yield
  }
}
