// Target: NVIDIA GPU (NVVM -> PTX sm_80 via upstream gpu.module + convert-gpu-to-nvvm)
// Parallelizes output columns q2 across GPU threads via scf.forall, keeping K[q1,q2]
// and U[c,q2] fused in per-thread GPU registers with zero global intermediate buffers.

module attributes {transform.with_named_sequence} {
  transform.named_sequence @target_gpu_compute(%root: !transform.any_op {transform.readonly}) {
    %f2 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "contraction_2cons"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f2 : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %in = transform.structured.match attributes{pilot.role = "producer"} in %f : (!transform.any_op) -> !transform.any_op
      %fu = transform.structured.match attributes{pilot.role = "fill_acc"} in %f : (!transform.any_op) -> !transform.any_op
      %mm = transform.structured.match attributes{pilot.role = "contraction"} in %f : (!transform.any_op) -> !transform.any_op
      %sc = transform.structured.match attributes{pilot.role = "consumer_scale"} in %f : (!transform.any_op) -> !transform.any_op

      %sc_t, %fa = transform.structured.tile_using_forall %sc tile_sizes [0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %mm_t, %fa1 = transform.structured.fuse_into_containing_op %mm into %fa : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %fu_t, %fa2 = transform.structured.fuse_into_containing_op %fu into %fa : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %in_t, %fa3 = transform.structured.fuse_into_containing_op %in into %fa : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %mm_q1, %lq1 = transform.structured.tile_using_for %mm_t tile_sizes [0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
      %in_q1, %lq1_1 = transform.structured.fuse_into_containing_op %in_t into %lq1 : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
    }
    transform.yield
  }

  transform.named_sequence @target_gpu_memory(%root: !transform.any_op {transform.readonly}) {
    %fm1 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "mem_producer_consumer"} in %root : (!transform.any_op) -> !transform.any_op
    %fm2 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "mem_interleaved"} in %root : (!transform.any_op) -> !transform.any_op
    %fm = transform.merge_handles %fm1, %fm2 : !transform.any_op
    transform.foreach %fm : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %prod = transform.structured.match attributes{pilot.role = "mem_producer"} in %f : (!transform.any_op) -> !transform.any_op
      %cons = transform.structured.match attributes{pilot.role = "mem_consumer"} in %f : (!transform.any_op) -> !transform.any_op
      %cons_t, %fa = transform.structured.tile_using_forall %cons tile_sizes [1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %prod_t, %fa1 = transform.structured.fuse_into_containing_op %prod into %fa : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
    }
    transform.yield
  }

  transform.named_sequence @target_gpu_grid(%root: !transform.any_op {transform.readonly}) {
    %f_mc = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "grid_masked_2d"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f_mc : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %op = transform.structured.match attributes{pilot.role = "masked_2d_op"} in %f : (!transform.any_op) -> !transform.any_op
      %t, %fa = transform.structured.tile_using_forall %op tile_sizes [0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
    }
    %f_col = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "grid_masked_1d"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f_col : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %op = transform.structured.match attributes{pilot.role = "masked_1d_op"} in %f : (!transform.any_op) -> !transform.any_op
      %t, %fa = transform.structured.tile_using_forall %op tile_sizes [1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
    }
    %f_int = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "grid_gpu_int"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f_int : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %red = transform.structured.match attributes{pilot.role = "grid_int_contract"} in %f : (!transform.any_op) -> !transform.any_op
      %t, %fa = transform.structured.tile_using_forall %red tile_sizes [1, 1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %vp = transform.structured.match attributes{pilot.role = "grid_view_p"} in %f : (!transform.any_op) -> !transform.any_op
      %vg = transform.structured.match attributes{pilot.role = "grid_view_g"} in %f : (!transform.any_op) -> !transform.any_op
      %vp1, %fa1 = transform.structured.fuse_into_containing_op %vp into %fa : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %vg1, %fa2 = transform.structured.fuse_into_containing_op %vg into %fa : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      %t_k, %lk = transform.structured.tile_using_for %t tile_sizes [0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
      %vp2, %lk1 = transform.structured.fuse_into_containing_op %vp1 into %lk : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
      %vg2, %lk2 = transform.structured.fuse_into_containing_op %vg1 into %lk : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
    }
    transform.yield
  }
}
