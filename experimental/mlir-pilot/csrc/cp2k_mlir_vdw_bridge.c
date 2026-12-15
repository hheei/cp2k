/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Unified C ABI Bridge for Non-Local vdW (Regions 1+2A+2B)*/
/*  - Runtime controls & fallback switch (CP2K_MLIR_VDW=0)                    */
/*  - Region 2A: Multi-channel MLIR spline/accum wrappers + exact tail/vacuum */
/*  - Co-designed ray-tiled L2-hot FFTW3 <-> MLIR layout bridge               */
/*  - Region 1 (packed) + Region 2B (zero-pack in-place) vdW_energy_half      */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_vdw.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#define PILOT_NQS 20
#define PILOT_BATCH 16

/* ============================================================================
 * 1. Runtime Attribution Controls
 * ============================================================================ */
static int parse_env_int(const char *name, int def_val) {
  const char *env = getenv(name);
  if (env == NULL || env[0] == '\0')
    return def_val;
  if (strcmp(env, "false") == 0 || strcmp(env, "FALSE") == 0 ||
      strcmp(env, "off") == 0)
    return 0;
  if (strcmp(env, "true") == 0 || strcmp(env, "TRUE") == 0 ||
      strcmp(env, "on") == 0)
    return 1;
  return atoi(env);
}

int32_t cp2k_mlir_vdw_is_enabled(void) {
  return parse_env_int("CP2K_MLIR_VDW", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_vdw_get_persist_ws(void) {
  if (!cp2k_mlir_vdw_is_enabled())
    return 0;
  return parse_env_int("CP2K_VDW_PERSIST_WS", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_vdw_get_persist_thetas(void) {
  if (!cp2k_mlir_vdw_get_persist_ws())
    return 0;
  return parse_env_int("CP2K_VDW_PERSIST_THETAS", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_vdw_get_batch(void) {
  if (!cp2k_mlir_vdw_is_enabled())
    return 1;
  int b = parse_env_int("CP2K_VDW_BATCH", 8);
  return (b == 8 || b == 4 || b == 1) ? b : 1;
}

int32_t cp2k_mlir_vdw_get_layout(int32_t batch) {
  if (!cp2k_mlir_vdw_is_enabled() || batch < 4)
    return 0;
  return parse_env_int("CP2K_VDW_LAYOUT", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_vdw_get_nqs_pad(int32_t batch) {
  int def_pad = (batch == 8) ? 24 : 20;
  int p = parse_env_int("CP2K_VDW_NQS_PAD", def_pad);
  return (p == 20 || p == 24) ? p : def_pad;
}

/* ============================================================================
 * 2. Region 2A: Real Multi-Channel Spline & Potential Accumulation Wrappers
 * ============================================================================ */
static void spline_theta_scalar_range(int32_t i_start, int32_t n_plane,
                                      int32_t plane_stride, int32_t nqs,
                                      int32_t ch0, int32_t bcur,
                                      const double *restrict q_mesh,
                                      const double *restrict d2y_blk,
                                      const double *restrict q0,
                                      const double *restrict rho,
                                      const int32_t *restrict bin,
                                      double *restrict r_pl_blk) {
  const int32_t max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  for (int32_t i = i_start; i < n_plane; i++) {
    int32_t lo0 = bin[i] - 1;
    if (lo0 < 0)
      lo0 = 0;
    if (lo0 > max_lo0)
      lo0 = max_lo0;
    const double qv = q0[i];
    const double rv = rho[i];
    if (qv == x_end && lo0 == max_lo0) {
      for (int32_t c = 0; c < bcur; c++) {
        const double ve = ((ch0 + c) == nqs - 1) ? 1.0 : 0.0;
        r_pl_blk[(size_t)c * (size_t)plane_stride + (size_t)i] = ve * rv;
      }
      continue;
    }
    const int32_t hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double dx = q_hi - q_lo;
    const double cc = (dx * dx) / 6.0;
    const double a = (q_hi - qv) / dx;
    const double b = (qv - q_lo) / dx;
    const double cw = (a * a * a - a) * cc;
    const double dw = (b * b * b - b) * cc;
    for (int32_t c = 0; c < bcur; c++) {
      const int32_t ch = ch0 + c;
      const double *d2c = d2y_blk + (size_t)c * (size_t)nqs;
      const double val = (a * (ch == lo0) + b * (ch == hi0)) +
                         (cw * d2c[lo0] + dw * d2c[hi0]);
      r_pl_blk[(size_t)c * (size_t)plane_stride + (size_t)i] = val * rv;
    }
  }
}

static void accum_pot_scalar_range(
    int32_t i_start, int32_t n_plane, int32_t plane_stride, int32_t nqs,
    int32_t ch0, int32_t bcur, int32_t is_first, const double *restrict q_mesh,
    const double *restrict d2y_blk, const double *restrict q0,
    const double *restrict dq0_drho, const double *restrict dq0_dgradrho,
    const int32_t *restrict bin, const double *restrict r_pl_blk,
    double *restrict pot, double *restrict hpot) {
  const int32_t max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  for (int32_t i = i_start; i < n_plane; i++) {
    const double qv = q0[i];
    int32_t lo0 = bin[i] - 1;
    if (lo0 < 0)
      lo0 = 0;
    if (lo0 > max_lo0)
      lo0 = max_lo0;
    if (isnan(qv)) {
      lo0 = max_lo0;
    } else if (lo0 < max_lo0 && qv >= q_mesh[lo0 + 1]) {
      lo0 = lo0 + 1;
    }
    const double dr = dq0_drho[i];
    const double dg = dq0_dgradrho[i];
    double p_acc = is_first ? 0.0 : pot[i];
    double h_acc = is_first ? 0.0 : hpot[i];

    if (qv == x_end && lo0 == max_lo0 && dr == 0.0 && dg == 0.0) {
      for (int32_t c = 0; c < bcur; c++) {
        if (ch0 + c == nqs - 1)
          p_acc += r_pl_blk[(size_t)c * (size_t)plane_stride + (size_t)i];
      }
      pot[i] = p_acc;
      hpot[i] = h_acc;
      continue;
    }
    const int32_t hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double dq = q_hi - q_lo;
    const double dq_6 = dq / 6.0;
    const double inv_dq = 1.0 / dq;
    const double a = (q_hi - qv) / dq;
    const double b = (qv - q_lo) / dq;
    const double a2 = a * a;
    const double b2 = b * b;
    const double cw = ((a2 * a - a) * dq) * dq_6;
    const double dw = ((b2 * b - b) * dq) * dq_6;
    const double ew = (3.0 * a2 - 1.0) * dq_6;
    const double fw = (3.0 * b2 - 1.0) * dq_6;
    const int do_h = (qv != x_end);
    for (int32_t c = 0; c < bcur; c++) {
      const int32_t ch = ch0 + c;
      const double u_val =
          r_pl_blk[(size_t)c * (size_t)plane_stride + (size_t)i];
      const double *d2c = d2y_blk + (size_t)c * (size_t)nqs;
      const double y_lo = (ch == lo0) ? 1.0 : 0.0;
      const double y_hi = (ch == hi0) ? 1.0 : 0.0;
      const double dP_dq0 =
          (((y_hi - y_lo) * inv_dq) - ew * d2c[lo0]) + fw * d2c[hi0];
      const double P =
          (((a * y_lo) + (b * y_hi)) + (cw * d2c[lo0])) + (dw * d2c[hi0]);
      p_acc += u_val * (P + dP_dq0 * dr);
      if (do_h)
        h_acc += (u_val * dP_dq0) * dg;
    }
    pot[i] = p_acc;
    hpot[i] = h_acc;
  }
}

/* Early-exit 64-pt vacuum chunk checks (exact saturated-knot contract) */
static inline int is_vacuum_chunk64_fw(const double *restrict q0,
                                       const int32_t *restrict bin,
                                       double x_end) {
#if defined(__AVX512F__)
  const __m512d vx = _mm512_set1_pd(x_end);
  const __m256i v19 = _mm256_set1_epi32(PILOT_NQS - 1);
  for (int i = 0; i < 64; i += 8) {
    if (_mm512_cmp_pd_mask(_mm512_loadu_pd(q0 + i), vx, _CMP_EQ_OQ) != 0xFF)
      return 0;
    __m256i vb = _mm256_loadu_si256((const __m256i *)(bin + i));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vb, v19))) != 0xFF)
      return 0;
  }
  return 1;
#else
  for (int i = 0; i < 64; i++) {
    if (bin[i] != PILOT_NQS - 1 || q0[i] != x_end)
      return 0;
  }
  return 1;
#endif
}

static inline int is_vacuum_chunk64_bw(const double *restrict q0,
                                       const double *restrict dr,
                                       const double *restrict dg,
                                       const int32_t *restrict bin,
                                       double x_end) {
  if (!is_vacuum_chunk64_fw(q0, bin, x_end))
    return 0;
#if defined(__AVX512F__)
  const __m512d vz = _mm512_setzero_pd();
  for (int i = 0; i < 64; i += 8) {
    if (_mm512_cmp_pd_mask(_mm512_loadu_pd(dr + i), vz, _CMP_EQ_OQ) != 0xFF)
      return 0;
    if (_mm512_cmp_pd_mask(_mm512_loadu_pd(dg + i), vz, _CMP_EQ_OQ) != 0xFF)
      return 0;
  }
  return 1;
#else
  for (int i = 0; i < 64; i++) {
    if (dr[i] != 0.0 || dg[i] != 0.0)
      return 0;
  }
  return 1;
#endif
}

void cp2k_mlir_vdw_spline_theta_batch(int32_t n_plane, int32_t plane_stride,
                                      int32_t nqs, int32_t ch0, int32_t bcur,
                                      const double *q_mesh,
                                      const double *d2y_blk, const double *q0,
                                      const double *rho, const int32_t *bin,
                                      double *r_pl_blk) {
  if (n_plane <= 0 || plane_stride < n_plane || nqs < 2 || bcur <= 0)
    return;
  int32_t i_done = 0;
  if (nqs == PILOT_NQS && n_plane >= 64 && (bcur == 4 || bcur == 8)) {
    const int32_t n_vec = (n_plane / 64) * 64;
    const size_t ps = (size_t)plane_stride;
    const double x_end = q_mesh[PILOT_NQS - 1];
    int32_t pos = 0;
    while (pos < n_vec) {
      if (is_vacuum_chunk64_fw(q0 + pos, bin + pos, x_end)) {
        int32_t v_end = pos + 64;
        while (v_end < n_vec &&
               is_vacuum_chunk64_fw(q0 + v_end, bin + v_end, x_end))
          v_end += 64;
        const size_t v_bytes = (size_t)(v_end - pos) * sizeof(double);
        for (int32_t c = 0; c < bcur; c++) {
          double *dst = r_pl_blk + (size_t)c * ps + (size_t)pos;
          if (ch0 + c == PILOT_NQS - 1)
            memcpy(dst, rho + pos, v_bytes);
          else
            memset(dst, 0, v_bytes);
        }
        pos = v_end;
      } else {
        int32_t a_end = pos + 64;
        while (a_end < n_vec &&
               !is_vacuum_chunk64_fw(q0 + a_end, bin + a_end, x_end))
          a_end += 64;
        double *o = r_pl_blk + pos;
        if (bcur == 8) {
          vdw_spline_theta_b8_plane((int64_t)(a_end - pos), q_mesh, d2y_blk,
                                    q0 + pos, rho + pos, bin + pos, ch0,
                                    o + 0 * ps, o + 1 * ps, o + 2 * ps,
                                    o + 3 * ps, o + 4 * ps, o + 5 * ps,
                                    o + 6 * ps, o + 7 * ps);
        } else {
          vdw_spline_theta_b4_plane((int64_t)(a_end - pos), q_mesh, d2y_blk,
                                    q0 + pos, rho + pos, bin + pos, ch0,
                                    o + 0 * ps, o + 1 * ps, o + 2 * ps,
                                    o + 3 * ps);
        }
        pos = a_end;
      }
    }
    i_done = n_vec;
  }
  if (i_done < n_plane) {
    spline_theta_scalar_range(i_done, n_plane, plane_stride, nqs, ch0, bcur,
                              q_mesh, d2y_blk, q0, rho, bin, r_pl_blk);
  }
}

void cp2k_mlir_vdw_accum_pot_batch(int32_t n_plane, int32_t plane_stride,
                                   int32_t nqs, int32_t ch0, int32_t bcur,
                                   int32_t is_first, const double *q_mesh,
                                   const double *d2y_blk, const double *q0,
                                   const double *dq0_drho,
                                   const double *dq0_dgradrho,
                                   const int32_t *bin, const double *r_pl_blk,
                                   double *pot, double *hpot) {
  if (n_plane <= 0 || plane_stride < n_plane || nqs < 2 || bcur <= 0)
    return;
  int32_t i_done = 0;
  if (nqs == PILOT_NQS && n_plane >= 64 && (bcur == 4 || bcur == 8)) {
    const int32_t n_vec = (n_plane / 64) * 64;
    const size_t ps = (size_t)plane_stride;
    const double x_end = q_mesh[PILOT_NQS - 1];
    const int has_last = (ch0 + bcur == PILOT_NQS);
    const size_t last_off = (size_t)(bcur - 1) * ps;
    int32_t pos = 0;
    while (pos < n_vec) {
      if (is_vacuum_chunk64_bw(q0 + pos, dq0_drho + pos, dq0_dgradrho + pos,
                               bin + pos, x_end)) {
        int32_t v_end = pos + 64;
        while (v_end < n_vec &&
               is_vacuum_chunk64_bw(q0 + v_end, dq0_drho + v_end,
                                    dq0_dgradrho + v_end, bin + v_end, x_end))
          v_end += 64;
        const int32_t v_len = v_end - pos;
        const size_t v_bytes = (size_t)v_len * sizeof(double);
        if (is_first) {
          if (has_last)
            memcpy(pot + pos, r_pl_blk + last_off + pos, v_bytes);
          else
            memset(pot + pos, 0, v_bytes);
          memset(hpot + pos, 0, v_bytes);
        } else if (has_last) {
          const double *restrict u_last = r_pl_blk + last_off + pos;
          double *restrict pd = pot + pos;
          for (int32_t i = 0; i < v_len; i++)
            pd[i] += u_last[i];
        }
        pos = v_end;
      } else {
        int32_t a_end = pos + 64;
        while (a_end < n_vec &&
               !is_vacuum_chunk64_bw(q0 + a_end, dq0_drho + a_end,
                                     dq0_dgradrho + a_end, bin + a_end, x_end))
          a_end += 64;
        const int64_t len = (int64_t)(a_end - pos);
        const double *u = r_pl_blk + pos;
        if (bcur == 8) {
          void (*fn)(int64_t, const double *, const double *, const double *,
                     const double *, const double *, const int32_t *, int32_t,
                     const double *, const double *, const double *,
                     const double *, const double *, const double *,
                     const double *, const double *, double *, double *) =
              is_first ? vdw_accum_pot_b8_first_plane
                       : vdw_accum_pot_b8_add_plane;
          fn(len, q_mesh, d2y_blk, q0 + pos, dq0_drho + pos, dq0_dgradrho + pos,
             bin + pos, ch0, u + 0 * ps, u + 1 * ps, u + 2 * ps, u + 3 * ps,
             u + 4 * ps, u + 5 * ps, u + 6 * ps, u + 7 * ps, pot + pos,
             hpot + pos);
        } else {
          void (*fn)(int64_t, const double *, const double *, const double *,
                     const double *, const double *, const int32_t *, int32_t,
                     const double *, const double *, const double *,
                     const double *, double *, double *) =
              is_first ? vdw_accum_pot_b4_first_plane
                       : vdw_accum_pot_b4_add_plane;
          fn(len, q_mesh, d2y_blk, q0 + pos, dq0_drho + pos, dq0_dgradrho + pos,
             bin + pos, ch0, u + 0 * ps, u + 1 * ps, u + 2 * ps, u + 3 * ps,
             pot + pos, hpot + pos);
        }
        pos = a_end;
      }
    }
    i_done = n_vec;
  }
  if (i_done < n_plane) {
    accum_pot_scalar_range(i_done, n_plane, plane_stride, nqs, ch0, bcur,
                           is_first, q_mesh, d2y_blk, q0, dq0_drho,
                           dq0_dgradrho, bin, r_pl_blk, pot, hpot);
  }
}

/* ============================================================================
 * 3. Co-Designed Ray-Tiled L2-Hot FFTW3 <-> MLIR Layout Bridge
 *    Compact SIMD 4x4 helpers replace 4x duplicated AVX-512/AVX2 shuffle blocks
 *    while preserving full non-temporal streaming throughput (~25 ms / 451 MB).
 * ============================================================================ */
#if defined(__AVX2__)
static inline void transpose_4x4_pd(__m256d r0, __m256d r1, __m256d r2,
                                    __m256d r3, __m256d out[4]) {
  __m256d t0 = _mm256_unpacklo_pd(r0, r1);
  __m256d t1 = _mm256_unpackhi_pd(r0, r1);
  __m256d t2 = _mm256_unpacklo_pd(r2, r3);
  __m256d t3 = _mm256_unpackhi_pd(r2, r3);
  out[0] = _mm256_permute2f128_pd(t0, t2, 0x20);
  out[1] = _mm256_permute2f128_pd(t1, t3, 0x20);
  out[2] = _mm256_permute2f128_pd(t0, t2, 0x31);
  out[3] = _mm256_permute2f128_pd(t1, t3, 0x31);
}

static inline void load_deinterleave_t4x4(const double *restrict tmp_b_ri,
                                          int32_t r_tile, int32_t r,
                                          int32_t nx, int32_t ix, int32_t c_off,
                                          __m256d tr[4], __m256d ti[4]) {
  __m256d re[4], im[4];
  for (int k = 0; k < 4; k++) {
    const double *p =
        tmp_b_ri + ((size_t)((c_off + k) * r_tile + r) * (size_t)nx + (size_t)ix) * 2U;
    __m256d a = _mm256_loadu_pd(p);
    __m256d b = _mm256_loadu_pd(p + 4);
    re[k] = _mm256_permute4x64_pd(_mm256_unpacklo_pd(a, b), 0xD8);
    im[k] = _mm256_permute4x64_pd(_mm256_unpackhi_pd(a, b), 0xD8);
  }
  transpose_4x4_pd(re[0], re[1], re[2], re[3], tr);
  transpose_4x4_pd(im[0], im[1], im[2], im[3], ti);
}

static inline void store_4rows_avx2(double *restrict dst_ray, int32_t ix,
                                    size_t mode_stride, int32_t nqs_pad,
                                    int32_t col_off, int aligned32,
                                    const __m256d tr[4], const __m256d ti[4]) {
  for (int k = 0; k < 4; k++) {
    double *d = dst_ray + (size_t)(ix + k) * mode_stride + (size_t)col_off;
    if (aligned32) {
      _mm256_stream_pd(d, tr[k]);
      _mm256_stream_pd(d + nqs_pad, ti[k]);
    } else {
      _mm256_storeu_pd(d, tr[k]);
      _mm256_storeu_pd(d + nqs_pad, ti[k]);
    }
  }
}

static inline void gather_t4x4_interleave(const double *restrict src_ray,
                                          int32_t ix, size_t mode_stride,
                                          int32_t nqs_pad, int32_t col_off,
                                          double *restrict tmp_b_ri,
                                          int32_t r_tile, int32_t r,
                                          int32_t nx, int32_t c_off) {
  const double *s0 = src_ray + (size_t)(ix + 0) * mode_stride + (size_t)col_off;
  const double *s1 = src_ray + (size_t)(ix + 1) * mode_stride + (size_t)col_off;
  const double *s2 = src_ray + (size_t)(ix + 2) * mode_stride + (size_t)col_off;
  const double *s3 = src_ray + (size_t)(ix + 3) * mode_stride + (size_t)col_off;
  __m256d tr[4], ti[4];
  transpose_4x4_pd(_mm256_loadu_pd(s0), _mm256_loadu_pd(s1),
                   _mm256_loadu_pd(s2), _mm256_loadu_pd(s3), tr);
  transpose_4x4_pd(_mm256_loadu_pd(s0 + nqs_pad), _mm256_loadu_pd(s1 + nqs_pad),
                   _mm256_loadu_pd(s2 + nqs_pad), _mm256_loadu_pd(s3 + nqs_pad),
                   ti);
  for (int k = 0; k < 4; k++) {
    double *p =
        tmp_b_ri + ((size_t)((c_off + k) * r_tile + r) * (size_t)nx + (size_t)ix) * 2U;
    __m256d r_p = _mm256_permute4x64_pd(tr[k], 0xD8);
    __m256d i_p = _mm256_permute4x64_pd(ti[k], 0xD8);
    _mm256_storeu_pd(p, _mm256_unpacklo_pd(r_p, i_p));
    _mm256_storeu_pd(p + 4, _mm256_unpackhi_pd(r_p, i_p));
  }
}
#endif

void cp2k_mlir_vdw_rtile_fw_gather(int32_t nx, int32_t nrt, int32_t it,
                                   int32_t bcur, int32_t r_tile,
                                   const double *restrict sbuf_ri,
                                   double *restrict tmp_a_ri) {
  const size_t ch_stride = (size_t)nrt * (size_t)r_tile * 2U;
  const size_t x_stride = (size_t)bcur * ch_stride;
  const size_t tile_off = (size_t)it * (size_t)r_tile * 2U;
  const int32_t nx4 = (nx / 4) * 4;
  for (int32_t c = 0; c < bcur; c++) {
    const double *restrict s_c = sbuf_ri + (size_t)c * ch_stride + tile_off;
    double *restrict t_c =
        tmp_a_ri + (size_t)c * (size_t)r_tile * (size_t)nx * 2U;
    int32_t ix = 0;
    for (; ix < nx4; ix += 4) {
      const double *restrict s0 = s_c + (size_t)(ix + 0) * x_stride;
      const double *restrict s1 = s_c + (size_t)(ix + 1) * x_stride;
      const double *restrict s2 = s_c + (size_t)(ix + 2) * x_stride;
      const double *restrict s3 = s_c + (size_t)(ix + 3) * x_stride;
      for (int32_t r = 0; r < r_tile; r++) {
        double *restrict dst = t_c + ((size_t)r * (size_t)nx + (size_t)ix) * 2U;
        const size_t ro = (size_t)r * 2U;
        dst[0] = s0[ro]; dst[1] = s0[ro + 1U];
        dst[2] = s1[ro]; dst[3] = s1[ro + 1U];
        dst[4] = s2[ro]; dst[5] = s2[ro + 1U];
        dst[6] = s3[ro]; dst[7] = s3[ro + 1U];
      }
    }
    for (; ix < nx; ix++) {
      const double *restrict src = s_c + (size_t)ix * x_stride;
      for (int32_t r = 0; r < r_tile; r++) {
        double *restrict dst = t_c + ((size_t)r * (size_t)nx + (size_t)ix) * 2U;
        dst[0] = src[(size_t)r * 2U];
        dst[1] = src[(size_t)r * 2U + 1U];
      }
    }
  }
}

void cp2k_mlir_vdw_rtile_bw_scatter(int32_t nx, int32_t nrt, int32_t it,
                                    int32_t bcur, int32_t r_tile,
                                    const double *restrict tmp_a_ri,
                                    double *restrict sbuf_ri) {
  const size_t ch_stride = (size_t)nrt * (size_t)r_tile * 2U;
  const size_t x_stride = (size_t)bcur * ch_stride;
  const size_t tile_off = (size_t)it * (size_t)r_tile * 2U;
  const int32_t nx4 = (nx / 4) * 4;
  for (int32_t c = 0; c < bcur; c++) {
    double *restrict d_c = sbuf_ri + (size_t)c * ch_stride + tile_off;
    const double *restrict t_c =
        tmp_a_ri + (size_t)c * (size_t)r_tile * (size_t)nx * 2U;
    int32_t ix = 0;
    for (; ix < nx4; ix += 4) {
      double *restrict d0 = d_c + (size_t)(ix + 0) * x_stride;
      double *restrict d1 = d_c + (size_t)(ix + 1) * x_stride;
      double *restrict d2 = d_c + (size_t)(ix + 2) * x_stride;
      double *restrict d3 = d_c + (size_t)(ix + 3) * x_stride;
      for (int32_t r = 0; r < r_tile; r++) {
        const double *restrict src =
            t_c + ((size_t)r * (size_t)nx + (size_t)ix) * 2U;
        const size_t ro = (size_t)r * 2U;
        d0[ro] = src[0]; d0[ro + 1U] = src[1];
        d1[ro] = src[2]; d1[ro + 1U] = src[3];
        d2[ro] = src[4]; d2[ro + 1U] = src[5];
        d3[ro] = src[6]; d3[ro + 1U] = src[7];
      }
    }
    for (; ix < nx; ix++) {
      double *restrict dst = d_c + (size_t)ix * x_stride;
      for (int32_t r = 0; r < r_tile; r++) {
        const double *restrict src =
            t_c + ((size_t)r * (size_t)nx + (size_t)ix) * 2U;
        dst[(size_t)r * 2U] = src[0];
        dst[(size_t)r * 2U + 1U] = src[1];
      }
    }
  }
}

void cp2k_mlir_vdw_rtile_fw_scatter(int32_t nx, int32_t nray_alloc,
                                    int32_t layout_cfg, int32_t nqs_pad,
                                    int32_t ch0, int32_t bcur, int32_t ir0,
                                    int32_t rcur, int32_t r_tile,
                                    const double *restrict tmp_b_ri,
                                    double *restrict thetas_buf) {
  if (layout_cfg == 0) {
    const size_t ch_stride = (size_t)nray_alloc * (size_t)nx * 2U;
    const size_t ray_bytes = (size_t)rcur * (size_t)nx * 2U * sizeof(double);
    for (int32_t c = 0; c < bcur; c++) {
      const double *src = tmp_b_ri + (size_t)c * (size_t)r_tile * (size_t)nx * 2U;
      double *dst = thetas_buf + (size_t)(ch0 + c) * ch_stride +
                    (size_t)ir0 * (size_t)nx * 2U;
      memcpy(dst, src, ray_bytes);
    }
    return;
  }

  const int zero_pad_tail = (ch0 + bcur == PILOT_NQS && nqs_pad > PILOT_NQS);
  const int32_t nx4 = (nx / 4) * 4;
  const size_t mode_stride = (size_t)2 * (size_t)nqs_pad;

  for (int32_t r = 0; r < rcur; r++) {
    double *restrict dst_ray =
        thetas_buf + (size_t)(ir0 + r) * (size_t)nx * mode_stride + (size_t)ch0;
    int32_t ix = 0;
#if defined(__AVX512F__)
    const int aligned64 =
        (((uintptr_t)dst_ray & 63U) == 0U) && ((nqs_pad & 7) == 0);
    if ((bcur == 8 || (bcur == 4 && zero_pad_tail)) && aligned64) {
      for (; ix < nx4; ix += 4) {
        __m256d tr0[4], ti0[4], tr1[4], ti1[4];
        load_deinterleave_t4x4(tmp_b_ri, r_tile, r, nx, ix, 0, tr0, ti0);
        if (bcur == 8) {
          load_deinterleave_t4x4(tmp_b_ri, r_tile, r, nx, ix, 4, tr1, ti1);
        } else {
          for (int k = 0; k < 4; k++)
            tr1[k] = ti1[k] = _mm256_setzero_pd();
        }
        for (int k = 0; k < 4; k++) {
          double *dk = dst_ray + (size_t)(ix + k) * mode_stride;
          _mm512_stream_pd(
              dk, _mm512_insertf64x4(_mm512_castpd256_pd512(tr0[k]), tr1[k], 1));
          _mm512_stream_pd(
              dk + nqs_pad,
              _mm512_insertf64x4(_mm512_castpd256_pd512(ti0[k]), ti1[k], 1));
        }
      }
    }
#endif
#if defined(__AVX2__)
    if (ix == 0 && (bcur == 4 || bcur == 8)) {
      const int aligned32 =
          (((uintptr_t)dst_ray & 31U) == 0U) && ((nqs_pad & 3) == 0);
      const __m256d zv[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(),
                             _mm256_setzero_pd(), _mm256_setzero_pd()};
      for (; ix < nx4; ix += 4) {
        __m256d tr[4], ti[4];
        load_deinterleave_t4x4(tmp_b_ri, r_tile, r, nx, ix, 0, tr, ti);
        store_4rows_avx2(dst_ray, ix, mode_stride, nqs_pad, 0, aligned32, tr, ti);
        if (bcur == 8) {
          load_deinterleave_t4x4(tmp_b_ri, r_tile, r, nx, ix, 4, tr, ti);
          store_4rows_avx2(dst_ray, ix, mode_stride, nqs_pad, 4, aligned32, tr, ti);
        } else if (zero_pad_tail) {
          store_4rows_avx2(dst_ray, ix, mode_stride, nqs_pad, 4, aligned32, zv, zv);
        }
      }
    }
#endif
    for (; ix < nx; ix++) {
      double *dk = dst_ray + (size_t)ix * mode_stride;
      for (int32_t c = 0; c < bcur; c++) {
        const double *src =
            tmp_b_ri + ((size_t)(c * r_tile + r) * (size_t)nx + (size_t)ix) * 2U;
        dk[c] = src[0];
        dk[nqs_pad + c] = src[1];
      }
      if (zero_pad_tail) {
        for (int32_t c = bcur; c < nqs_pad - ch0; c++) {
          dk[c] = 0.0;
          dk[nqs_pad + c] = 0.0;
        }
      }
    }
  }
}

void cp2k_mlir_vdw_rtile_bw_gather(int32_t nx, int32_t nray_alloc,
                                   int32_t layout_cfg, int32_t nqs_pad,
                                   int32_t ch0, int32_t bcur, int32_t ir0,
                                   int32_t rcur, int32_t r_tile,
                                   const double *restrict thetas_buf,
                                   double *restrict tmp_b_ri) {
  if (layout_cfg == 0) {
    const size_t ch_stride = (size_t)nray_alloc * (size_t)nx * 2U;
    const size_t ray_bytes = (size_t)rcur * (size_t)nx * 2U * sizeof(double);
    for (int32_t c = 0; c < bcur; c++) {
      const double *src = thetas_buf + (size_t)(ch0 + c) * ch_stride +
                          (size_t)ir0 * (size_t)nx * 2U;
      double *dst = tmp_b_ri + (size_t)c * (size_t)r_tile * (size_t)nx * 2U;
      memcpy(dst, src, ray_bytes);
      if (rcur < r_tile) {
        memset(dst + (size_t)rcur * (size_t)nx * 2U, 0,
               (size_t)(r_tile - rcur) * (size_t)nx * 2U * sizeof(double));
      }
    }
    return;
  }

  const int32_t nx4 = (nx / 4) * 4;
  const size_t mode_stride = (size_t)2 * (size_t)nqs_pad;

  for (int32_t r = 0; r < rcur; r++) {
    const double *restrict src_ray =
        thetas_buf + (size_t)(ir0 + r) * (size_t)nx * mode_stride + (size_t)ch0;
    int32_t ix = 0;
#if defined(__AVX2__)
    if (bcur == 4 || bcur == 8) {
      for (; ix < nx4; ix += 4) {
        gather_t4x4_interleave(src_ray, ix, mode_stride, nqs_pad, 0, tmp_b_ri,
                               r_tile, r, nx, 0);
        if (bcur == 8) {
          gather_t4x4_interleave(src_ray, ix, mode_stride, nqs_pad, 4, tmp_b_ri,
                                 r_tile, r, nx, 4);
        }
      }
    }
#endif
    for (; ix < nx; ix++) {
      const double *sk = src_ray + (size_t)ix * mode_stride;
      for (int32_t c = 0; c < bcur; c++) {
        double *dst =
            tmp_b_ri + ((size_t)(c * r_tile + r) * (size_t)nx + (size_t)ix) * 2U;
        dst[0] = sk[c];
        dst[1] = sk[nqs_pad + c];
      }
    }
  }
  if (rcur < r_tile) {
    for (int32_t c = 0; c < bcur; c++) {
      memset(tmp_b_ri + ((size_t)c * (size_t)r_tile + (size_t)rcur) *
                            (size_t)nx * 2U,
             0, (size_t)(r_tile - rcur) * (size_t)nx * 2U * sizeof(double));
    }
  }
}

void cp2k_mlir_vdw_sfence(void) {
#if defined(__AVX512F__) || defined(__AVX2__)
  _mm_sfence();
#endif
}

/* ============================================================================
 * 4. Shared Reciprocal-Space Kernel Spline & Ray Geometry Helpers
 * ============================================================================ */
static inline int compute_spline_weights(double g, double dk, double inv_dk,
                                         double dk2_6, double nr_points_dk,
                                         int64_t nr_points, int64_t *k_i_out,
                                         double *A_out, double *B_out,
                                         double *C_out, double *D_out) {
  if (!(g < nr_points_dk))
    return 2;
  int64_t k_i = (int64_t)(g * inv_dk);
  if (k_i < 0)
    k_i = 0;
  if (k_i > nr_points - 1)
    k_i = nr_points - 1;
  if (__builtin_expect(g < dk * (double)k_i && k_i > 0, 0))
    k_i--;
  else if (__builtin_expect(g >= dk * (double)(k_i + 1) && k_i < nr_points - 1,
                            0))
    k_i++;
  *k_i_out = k_i;

  const double rem_lo = g - dk * (double)k_i;
  const double rem_hi = dk * (double)(k_i + 1) - g;
  const double tol = 1e-12 * dk;
  if (__builtin_expect(fabs(rem_lo) <= tol || fabs(rem_hi) <= tol, 0)) {
    if (fmod(g, dk) == 0.0) {
      *A_out = 1.0;
      *B_out = *C_out = *D_out = 0.0;
      return 0;
    }
  }
  const double A = rem_hi * inv_dk;
  const double B = rem_lo * inv_dk;
  *A_out = A;
  *B_out = B;
  *C_out = ((A * A) * A - A) * dk2_6;
  *D_out = ((B * B) * B - B) * dk2_6;
  return 0;
}

static inline void compute_ray_yz(int64_t g_ray, int64_t ny, int64_t ny_half,
                                  int64_t nz_h, int64_t nz_half, int even_nz,
                                  double b2_1, double b2_2, double *g2_yz_out,
                                  double *w_out) {
  const int64_t iz_h0 = g_ray % nz_h;
  int64_t ky = g_ray / nz_h;
  if (ky > ny_half)
    ky -= ny;
  *g2_yz_out = (double)ky * (double)ky * b2_1 +
               (double)iz_h0 * (double)iz_h0 * b2_2;
  *w_out = (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;
}

/* ============================================================================
 * 5. Unified Reciprocal-Space Contraction Driver (Region 1 Packed + Region 2B)
 * ============================================================================ */
static inline double eval_single_mode_split(int64_t nqs_pad, int32_t energy_only,
                                            const double *K0, const double *D0,
                                            size_t k_plane, double *ray_ptr,
                                            int64_t l_idx, double A, double B,
                                            double C, double D, double inv_N) {
  const double *mode_ptr = ray_ptr + (size_t)l_idx * 2U * (size_t)nqs_pad;
  if (nqs_pad == 24) {
    return (!energy_only)
               ? vdw_single_b1_inplace_pad24(K0, K0 + k_plane, D0, D0 + k_plane,
                                             ray_ptr, l_idx, A, B, C, D, inv_N)
               : vdw_core_b1_eo_pad24(K0, K0 + k_plane, D0, D0 + k_plane,
                                      mode_ptr, A, B, C, D);
  }
  return (!energy_only)
             ? vdw_single_b1_inplace_pad20(K0, K0 + k_plane, D0, D0 + k_plane,
                                           ray_ptr, l_idx, A, B, C, D, inv_N)
             : vdw_core_b1_eo_pad20(K0, K0 + k_plane, D0, D0 + k_plane,
                                    mode_ptr, A, B, C, D);
}

static inline void pack_ray_outer(const double *restrict thetas_h_ri,
                                  size_t ch_stride, size_t ray_off, int64_t nx,
                                  int64_t l_half, int even_nx, int64_t nx_half,
                                  double *restrict t0_in,
                                  double *restrict pair_in,
                                  double *restrict tnyq_in) {
  for (int iq = 0; iq < PILOT_NQS; iq++) {
    const double *restrict src =
        thetas_h_ri + (size_t)iq * ch_stride + ray_off;
    t0_in[iq] = src[0];
    t0_in[PILOT_NQS + iq] = src[1];
    for (int64_t l = 1; l <= l_half; l++) {
      double *restrict dst = pair_in + (size_t)(l - 1) * (4U * PILOT_NQS);
      const size_t p1 = (size_t)l * 2U, p2 = (size_t)(nx - l) * 2U;
      dst[iq] = src[p1];
      dst[PILOT_NQS + iq] = src[p1 + 1U];
      dst[2 * PILOT_NQS + iq] = src[p2];
      dst[3 * PILOT_NQS + iq] = src[p2 + 1U];
    }
    if (even_nx) {
      const size_t pn = (size_t)nx_half * 2U;
      tnyq_in[iq] = src[pn];
      tnyq_in[PILOT_NQS + iq] = src[pn + 1U];
    }
  }
}

static inline void unpack_ray_outer(double *restrict thetas_h_ri,
                                    size_t ch_stride, size_t ray_off,
                                    int64_t nx, int64_t l_half, int even_nx,
                                    int64_t nx_half,
                                    const double *restrict t0_out,
                                    const double *restrict pair_out,
                                    const double *restrict tnyq_out) {
  for (int iq = 0; iq < PILOT_NQS; iq++) {
    double *restrict dst = thetas_h_ri + (size_t)iq * ch_stride + ray_off;
    dst[0] = t0_out[iq];
    dst[1] = t0_out[PILOT_NQS + iq];
    for (int64_t l = 1; l <= l_half; l++) {
      const double *restrict src =
          pair_out + (size_t)(l - 1) * (4U * PILOT_NQS);
      const size_t p1 = (size_t)l * 2U, p2 = (size_t)(nx - l) * 2U;
      dst[p1] = src[iq];
      dst[p1 + 1U] = src[PILOT_NQS + iq];
      dst[p2] = src[2 * PILOT_NQS + iq];
      dst[p2 + 1U] = src[3 * PILOT_NQS + iq];
    }
    if (even_nx) {
      const size_t pn = (size_t)nx_half * 2U;
      dst[pn] = tnyq_out[iq];
      dst[pn + 1U] = tnyq_out[PILOT_NQS + iq];
    }
  }
}

static int32_t run_energy_half_common(
    int is_split, int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
    int64_t nray_loc, int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs,
    int64_t nqs_pad, int64_t nr_points, double dk, const double *b2,
    double inv_N, int32_t energy_only, const double *kernel,
    const double *d2phi_dk2, double *thetas_buf, double *e_acc_out) {
  if (nqs != PILOT_NQS || nr_points < 1 || nx <= 0 || ny <= 0 || nz <= 0 ||
      nz_h <= 0 || nray_alloc < nray_loc)
    return 1;
  if (is_split &&
      ((nqs_pad != 20 && nqs_pad != 24) || nr_points > 1024 || nx > 4096))
    return 1;
  if (nray_loc <= 0) {
    *e_acc_out = 0.0;
    return 0;
  }

  const int even_nx = ((nx & 1) == 0);
  const int even_nz = ((nz & 1) == 0);
  const int64_t l_half = (nx - 1) / 2;
  const int64_t ny_half = (ny - 1) / 2;
  const int64_t nz_half = nz / 2;
  const int64_t nx_half = nx / 2;
  const double b2_0 = b2[0], b2_1 = b2[1], b2_2 = b2[2];
  const double inv_dk = 1.0 / dk;
  const double dk2_6 = (dk * dk) / 6.0;
  const double nr_points_dk = (double)nr_points * dk;
  const size_t ch_stride = (size_t)nray_alloc * (size_t)nx * 2U;
  const size_t k_plane = (size_t)PILOT_NQS * (size_t)nqs_pad;
  const size_t ray_stride = (size_t)nx * 2U * (size_t)nqs_pad;

  double e_acc = 0.0;
  int32_t err_flag = 0;

#if defined(_OPENMP)
#pragma omp parallel default(none)                                             \
    shared(is_split, nx, ny, nz, nz_h, nray_loc, ray_off_loc, nqs_pad,         \
           nr_points, dk, inv_dk, dk2_6, nr_points_dk, b2_0, b2_1, b2_2,       \
           inv_N, energy_only, kernel, d2phi_dk2, thetas_buf, even_nx,         \
           even_nz, l_half, ny_half, nz_half, nx_half, ch_stride, k_plane,     \
           ray_stride)                                                         \
    reduction(+ : e_acc) reduction(| : err_flag)
#endif
  {
    double *pair_in = NULL;
    double *pair_out = NULL;
    if (!is_split) {
      const size_t pair_elems =
          (l_half > 0) ? ((size_t)l_half * 4U * PILOT_NQS) : 80U;
      const size_t pair_bytes =
          ((pair_elems * sizeof(double) + 63U) / 64U) * 64U;
      pair_in = (double *)aligned_alloc(64, pair_bytes);
      pair_out = (!energy_only) ? (double *)aligned_alloc(64, pair_bytes) : NULL;
    }

    int64_t k_idx[PILOT_BATCH] __attribute__((aligned(64)));
    double Av[PILOT_BATCH] __attribute__((aligned(64)));
    double Bv[PILOT_BATCH] __attribute__((aligned(64)));
    double Cv[PILOT_BATCH] __attribute__((aligned(64)));
    double Dv[PILOT_BATCH] __attribute__((aligned(64)));
    double t0_in[2 * PILOT_NQS] __attribute__((aligned(64)));
    double t0_out[2 * PILOT_NQS] __attribute__((aligned(64)));
    double tnyq_in[2 * PILOT_NQS] __attribute__((aligned(64)));
    double tnyq_out[2 * PILOT_NQS] __attribute__((aligned(64)));

    if (!is_split && (pair_in == NULL || (!energy_only && pair_out == NULL))) {
      err_flag |= 3;
    } else {
      int32_t local_err = 0;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int64_t iray = 0; iray < nray_loc; iray++) {
        if (local_err != 0)
          continue;

        double g2_yz, w;
        compute_ray_yz(ray_off_loc + iray, ny, ny_half, nz_h, nz_half, even_nz,
                       b2_1, b2_2, &g2_yz, &w);

        const size_t ray_off = (size_t)iray * (size_t)nx * 2U;
        double *ray_ptr = is_split ? (thetas_buf + (size_t)iray * ray_stride)
                                   : NULL;
        if (!is_split) {
          pack_ray_outer(thetas_buf, ch_stride, ray_off, nx, l_half, even_nx,
                         nx_half, t0_in, pair_in, tnyq_in);
        }

        double e_ray = 0.0, A = 0.0, B = 0.0, C = 0.0, D = 0.0;
        int64_t k_i = 0;

        /* 1. Mode l = 0 */
        local_err = compute_spline_weights(sqrt(g2_yz), dk, inv_dk, dk2_6,
                                           nr_points_dk, nr_points, &k_i, &A,
                                           &B, &C, &D);
        if (local_err != 0)
          continue;
        {
          const double *K0 = kernel + (size_t)k_i * k_plane;
          const double *D0 = d2phi_dk2 + (size_t)k_i * k_plane;
          if (is_split) {
            e_ray += eval_single_mode_split(nqs_pad, energy_only, K0, D0,
                                            k_plane, ray_ptr, 0, A, B, C, D,
                                            inv_N);
          } else {
            e_ray += (!energy_only)
                         ? vdw_kernel_b1_full(K0, K0 + k_plane, D0,
                                              D0 + k_plane, t0_in, t0_out, A, B,
                                              C, D, inv_N)
                         : vdw_kernel_b1_eo(K0, K0 + k_plane, D0, D0 + k_plane,
                                            t0_in, A, B, C, D);
          }
        }

        /* 2. Paired modes l = 1..l_half */
        for (int64_t l0 = 1; l0 <= l_half; l0 += PILOT_BATCH) {
          const int64_t nb = (l_half - l0 + 1 < PILOT_BATCH)
                                 ? (l_half - l0 + 1)
                                 : PILOT_BATCH;
          for (int64_t m = 0; m < nb; m++) {
            const double ld = (double)(l0 + m);
            local_err = compute_spline_weights(
                sqrt(ld * ld * b2_0 + g2_yz), dk, inv_dk, dk2_6, nr_points_dk,
                nr_points, &k_idx[m], &Av[m], &Bv[m], &Cv[m], &Dv[m]);
            if (local_err != 0)
              break;
          }
          if (local_err != 0)
            break;
          if (is_split) {
            if (nqs_pad == 24) {
              e_ray += (!energy_only)
                           ? vdw_batch_b2_inplace_pad24(
                                 kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                                 ray_ptr, nx, l0, nb, inv_N)
                           : vdw_batch_b2_eo_pad24(kernel, d2phi_dk2, k_idx, Av,
                                                   Bv, Cv, Dv, ray_ptr, nx, l0,
                                                   nb);
            } else {
              e_ray += (!energy_only)
                           ? vdw_batch_b2_inplace_pad20(
                                 kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                                 ray_ptr, nx, l0, nb, inv_N)
                           : vdw_batch_b2_eo_pad20(kernel, d2phi_dk2, k_idx, Av,
                                                   Bv, Cv, Dv, ray_ptr, nx, l0,
                                                   nb);
            }
          } else {
            const size_t batch_off = (size_t)(l0 - 1) * (4U * PILOT_NQS);
            e_ray += (!energy_only)
                         ? vdw_batch_b2_full(kernel, d2phi_dk2, k_idx, Av, Bv,
                                             Cv, Dv, pair_in + batch_off,
                                             pair_out + batch_off, nb, inv_N)
                         : vdw_batch_b2_eo(kernel, d2phi_dk2, k_idx, Av, Bv, Cv,
                                           Dv, pair_in + batch_off, nb);
          }
        }
        if (local_err != 0)
          continue;

        /* 3. Even-nx Nyquist mode l = nx/2 */
        if (even_nx) {
          const double ld = (double)nx_half;
          local_err = compute_spline_weights(
              sqrt(ld * ld * b2_0 + g2_yz), dk, inv_dk, dk2_6, nr_points_dk,
              nr_points, &k_i, &A, &B, &C, &D);
          if (local_err != 0)
            continue;
          const double *K0 = kernel + (size_t)k_i * k_plane;
          const double *D0 = d2phi_dk2 + (size_t)k_i * k_plane;
          if (is_split) {
            e_ray += eval_single_mode_split(nqs_pad, energy_only, K0, D0,
                                            k_plane, ray_ptr, nx_half, A, B, C,
                                            D, inv_N);
          } else {
            e_ray += (!energy_only)
                         ? vdw_kernel_b1_full(K0, K0 + k_plane, D0,
                                              D0 + k_plane, tnyq_in, tnyq_out,
                                              A, B, C, D, inv_N)
                         : vdw_kernel_b1_eo(K0, K0 + k_plane, D0, D0 + k_plane,
                                            tnyq_in, A, B, C, D);
          }
        }

        e_acc += w * e_ray;

        if (!is_split && !energy_only) {
          unpack_ray_outer(thetas_buf, ch_stride, ray_off, nx, l_half, even_nx,
                           nx_half, t0_out, pair_out, tnyq_out);
        }
      }
      err_flag |= local_err;
    }

    free(pair_in);
    free(pair_out);
  }

  if (err_flag != 0)
    return err_flag;
  *e_acc_out = e_acc;
  return 0;
}

int32_t cp2k_mlir_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *e_acc_out) {
  return run_energy_half_common(0, nx, ny, nz, nz_h, nray_loc, nray_alloc,
                                ray_off_loc, nqs, PILOT_NQS, nr_points, dk, b2,
                                inv_N, energy_only, kernel, d2phi_dk2,
                                thetas_h_ri, e_acc_out);
}

int32_t cp2k_mlir_vdw_energy_half_split(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nqs_pad,
    int64_t nr_points, double dk, const double *b2, double inv_N,
    int32_t energy_only, const double *kernel_tab, const double *d2phi_tab,
    double *thetas_ri, double *e_acc_out) {
  return run_energy_half_common(1, nx, ny, nz, nz_h, nray_loc, nray_alloc,
                                ray_off_loc, nqs, nqs_pad, nr_points, dk, b2,
                                inv_N, energy_only, kernel_tab, d2phi_tab,
                                thetas_ri, e_acc_out);
}
