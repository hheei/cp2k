/* Compatibility forwarding shim; production SIMD transpose lives in src/pw/pw_simd_transpose.hpp */
#ifndef CP2K_MLIR_SIMD_TRANSPOSE_HPP
#define CP2K_MLIR_SIMD_TRANSPOSE_HPP

#include "../../../src/pw/pw_simd_transpose.hpp"

namespace cp2k::mlir {
namespace simd = cp2k::pw::simd;
} // namespace cp2k::mlir

#endif /* CP2K_MLIR_SIMD_TRANSPOSE_HPP */
