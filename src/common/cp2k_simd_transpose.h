/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Canonical AVX-512F 8x8 FP64 In-Register Transpose Primitive (C99 / C++).  */
/*  Shared by PW plane FFTs (pw_simd_transpose.hpp) and non-local vdW         */
/*  3D transposes (qs_dispersion_nonloc_kernels.c).                           */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_SIMD_TRANSPOSE_H
#define CP2K_SIMD_TRANSPOSE_H

#if defined(__AVX512F__)
#include <immintrin.h>

/* Core 8x8 FP64 in-register transpose (24 ZMM shuffle/unpack insns, 0 const
 * loads). Operates in-place on 8 ZMM registers passed by pointer. */
static inline void cp2k_transpose_8x8_zmm(__m512d *r0, __m512d *r1,
                                          __m512d *r2, __m512d *r3,
                                          __m512d *r4, __m512d *r5,
                                          __m512d *r6, __m512d *r7) {
  const __m512d t0 = _mm512_unpacklo_pd(*r0, *r1);
  const __m512d t1 = _mm512_unpackhi_pd(*r0, *r1);
  const __m512d t2 = _mm512_unpacklo_pd(*r2, *r3);
  const __m512d t3 = _mm512_unpackhi_pd(*r2, *r3);
  const __m512d t4 = _mm512_unpacklo_pd(*r4, *r5);
  const __m512d t5 = _mm512_unpackhi_pd(*r4, *r5);
  const __m512d t6 = _mm512_unpacklo_pd(*r6, *r7);
  const __m512d t7 = _mm512_unpackhi_pd(*r6, *r7);

  const __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x44);
  const __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x44);
  const __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xee);
  const __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xee);
  const __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x44);
  const __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x44);
  const __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xee);
  const __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xee);

  *r0 = _mm512_shuffle_f64x2(s0, s4, 0x88);
  *r1 = _mm512_shuffle_f64x2(s1, s5, 0x88);
  *r2 = _mm512_shuffle_f64x2(s0, s4, 0xdd);
  *r3 = _mm512_shuffle_f64x2(s1, s5, 0xdd);
  *r4 = _mm512_shuffle_f64x2(s2, s6, 0x88);
  *r5 = _mm512_shuffle_f64x2(s3, s7, 0x88);
  *r6 = _mm512_shuffle_f64x2(s2, s6, 0xdd);
  *r7 = _mm512_shuffle_f64x2(s3, s7, 0xdd);
}
#endif /* __AVX512F__ */

#endif /* CP2K_SIMD_TRANSPOSE_H */
