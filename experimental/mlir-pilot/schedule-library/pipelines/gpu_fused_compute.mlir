// Pipeline 3: GPU Fused Compute / Memory-Bound (vdw_energy, weighted_contraction, vdw_spline, xc_postprocess)
// Delegates to NVIDIA GPU scf.forall fusion before upstream GPU kernel outlining -> NVVM -> PTX.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @target_gpu_compute(!transform.any_op {transform.readonly})
  transform.named_sequence @target_gpu_memory(!transform.any_op {transform.readonly})
  transform.named_sequence @target_gpu_grid(!transform.any_op {transform.readonly})

  transform.named_sequence @stage1_gpu_compute(%root: !transform.any_op {transform.readonly}) {
    transform.include @target_gpu_compute failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @stage1_gpu_memory(%root: !transform.any_op {transform.readonly}) {
    transform.include @target_gpu_memory failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @stage1_gpu_grid(%root: !transform.any_op {transform.readonly}) {
    transform.include @target_gpu_grid failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }
}
