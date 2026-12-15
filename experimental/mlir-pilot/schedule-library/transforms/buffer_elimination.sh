# Transform Module 6: Bufferization & Allocation Elimination (Upstream MLIR passes)
# Reused identically across all CPU targets (x86_avx512, x86_avx2, arm_sve).
# Zero custom C++ compiler passes required.

MLIR_BUFFER_ELIM_PASSES=(
  --inline
  --canonicalize
  --cse
  --empty-tensor-to-alloc-tensor
  --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=false"
  --canonicalize
  --cse
  --drop-equivalent-buffer-results
  --promote-buffers-to-stack="max-rank-of-allocated-memref=2 max-alloc-size-in-bytes=2048"
  --buffer-deallocation-pipeline
  --convert-bufferization-to-memref
  --mem2reg
  --convert-linalg-to-loops
  --canonicalize
  --cse
  --loop-invariant-code-motion
)
