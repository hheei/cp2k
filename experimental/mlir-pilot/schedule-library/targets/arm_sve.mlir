// Target: AArch64 ARM SVE (256-bit SVE z*.d, 32 Z registers — e.g. Grace / A64FX / Neoverse V1/V2)
module attributes {transform.with_named_sequence} {
  transform.named_sequence @schedule_small_contraction_uniform(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @fuse_1d_producer_consumer(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @tile_and_mask_vectorize_1d(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @tile_and_mask_vectorize_2d(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @vectorize_plane_col(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @vectorize_masked_reduction(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})

  transform.named_sequence @target_tile_compute(%root: !transform.any_op {transform.readonly}) {
    %ts = transform.param.constant 4 : i64 -> !transform.param<i64>
    transform.include @schedule_small_contraction_uniform failures(propagate) (%root, %ts)
        : (!transform.any_op, !transform.param<i64>) -> ()
    transform.yield
  }

  transform.named_sequence @target_post_hoist(%root: !transform.any_op {transform.readonly}) {
    transform.yield
  }

  transform.named_sequence @target_tile_memory(%root: !transform.any_op {transform.readonly}) {
    %ts = transform.param.constant 4 : i64 -> !transform.param<i64>
    %funcs = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "mem_producer_consumer"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      transform.include @fuse_1d_producer_consumer failures(propagate) (%f, %ts)
          : (!transform.any_op, !transform.param<i64>) -> ()
    }
    transform.yield
  }

  transform.named_sequence @target_vectorize_masked(%root: !transform.any_op {transform.readonly}) {
    %vf = transform.param.constant 4 : i64 -> !transform.param<i64>
    transform.include @tile_and_mask_vectorize_1d failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.include @tile_and_mask_vectorize_2d failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.include @vectorize_plane_col failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.include @vectorize_masked_reduction failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.yield
  }
}
