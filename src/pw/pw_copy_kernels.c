/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief Real/complex pack-unpack, orthorhombic i*G multiplication, indirect
 *        G-space gather/scatter, and ray-tile kernels for plane-wave FFTs.
 *
 *        Dense elementwise/pack/unpack/i*G kernels delegate unconditionally
 *        to portable C++20 kernels (pw_ops.hpp).
 *        Indirect 16-byte complex gather/scatter kernels use portable C11
 *        16-byte memcpy + software prefetch where beneficial.
 ******************************************************************************/

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#if !defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma STDC FP_CONTRACT OFF
#endif

#include <complex.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/*******************************************************************************
 * \brief Gather 1D complex G-space coefficients from 0-based ray map:
 *          pw[i] = c[gmap[i]]  (or scale * c[gmap[i]] when has_scale != 0).
 *        Uses 16-byte memcpy + read prefetch (avoids split vgatherqpd).
 ******************************************************************************/
void cp2k_pw_gather_map_c1d(const int64_t ngpts, const int *restrict gmap,
                            const double _Complex *restrict c,
                            double _Complex *restrict pw, const int has_scale,
                            const double scale) {
  if (ngpts <= 0)
    return;
  const double *cd = (const double *)c;
  double *pwd = (double *)pw;
  for (int64_t i = 0; i < ngpts; i++) {
#if defined(__GNUC__) || defined(__clang__)
    if (i + 12 < ngpts)
      __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 12], 0, 0);
#endif
    double v[2];
    memcpy(v, cd + 2 * (int64_t)gmap[i], sizeof(v));
    if (has_scale) {
      v[0] = scale * v[0];
      v[1] = scale * v[1];
    }
    memcpy(pwd + 2 * i, v, sizeof(v));
  }
}

/*******************************************************************************
 * \brief Scatter 1D complex G-space coefficients to 0-based ray map:
 *          c[gmap[i]] = [scale *] [CONJG(] pw[i] [)]
 *        Uses 16-byte memcpy (avoids split vscatterqpd).
 ******************************************************************************/
void cp2k_pw_scatter_map_c1d(const int64_t ngpts, const int *restrict gmap,
                             const double _Complex *restrict pw,
                             double _Complex *restrict c, const int negative,
                             const int has_scale, const double scale) {
  if (ngpts <= 0)
    return;
  const double *pwd = (const double *)pw;
  double *cd = (double *)c;
  for (int64_t i = 0; i < ngpts; i++) {
#if defined(__GNUC__) || defined(__clang__)
    if (i + 24 < ngpts)
      __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
#endif
    double v[2];
    memcpy(v, pwd + 2 * i, sizeof(v));
    if (negative)
      v[1] = -v[1];
    if (has_scale) {
      v[0] = scale * v[0];
      v[1] = scale * v[1];
    }
    memcpy(cd + 2 * (int64_t)gmap[i], v, sizeof(v));
  }
}

/*******************************************************************************
 * \brief Scatter one tile of rays into a yz plane using 1-based yz_lin offsets:
 *          tb_plane[yz_lin[k] - 1] = rr_seg[k]  for 0 <= k < len.
 ******************************************************************************/
void cp2k_rays_to_yz_tile_dp(const int64_t len, const int *restrict yz_lin,
                             const double _Complex *restrict rr_seg,
                             double _Complex *restrict tb_plane,
                             const int strictly_increasing) {
  if (len <= 0) {
    return;
  }
  if (strictly_increasing &&
      ((int64_t)yz_lin[len - 1] - (int64_t)yz_lin[0] == len - 1)) {
    memcpy(tb_plane + ((int64_t)yz_lin[0] - 1), rr_seg,
           (size_t)len * sizeof(double _Complex));
    return;
  }
  const double *src = (const double *)rr_seg;
  double *dst = (double *)tb_plane;
  for (int64_t k = 0; k < len; k++) {
    memcpy(dst + 2 * ((int64_t)yz_lin[k] - 1), src + 2 * k, 2 * sizeof(double));
  }
}

/*******************************************************************************
 * \brief Gather one tile of rays from a yz plane using 1-based yz_lin offsets:
 *          rr_seg[k] = tb_plane[yz_lin[k] - 1]  for 0 <= k < len.
 ******************************************************************************/
void cp2k_yz_to_rays_tile_dp(const int64_t len, const int *restrict yz_lin,
                             const double _Complex *restrict tb_plane,
                             double _Complex *restrict rr_seg,
                             const int strictly_increasing) {
  if (len <= 0) {
    return;
  }
  if (strictly_increasing &&
      ((int64_t)yz_lin[len - 1] - (int64_t)yz_lin[0] == len - 1)) {
    memcpy(rr_seg, tb_plane + ((int64_t)yz_lin[0] - 1),
           (size_t)len * sizeof(double _Complex));
    return;
  }
  const double *src = (const double *)tb_plane;
  double *dst = (double *)rr_seg;
  for (int64_t k = 0; k < len; k++) {
    memcpy(dst + 2 * k, src + 2 * ((int64_t)yz_lin[k] - 1), 2 * sizeof(double));
  }
}

static int cp2k_effective_access(const char *path, const int mode) {
#if defined(AT_EACCESS) && defined(AT_FDCWD)
  return faccessat(AT_FDCWD, path, mode, AT_EACCESS);
#else
  return access(path, mode);
#endif
}

/*******************************************************************************
 * \brief Check whether path can be opened for writing without creating it.
 ******************************************************************************/
int cp2k_path_can_write(const char *path) {
  if (path == NULL || path[0] == '\0') {
    return 0;
  }

  size_t cur_len = strlen(path);
  char *cur = (char *)malloc(cur_len + 1);
  if (cur == NULL) {
    return 0;
  }
  memcpy(cur, path, cur_len + 1);

  int ok = 0;
  const int max_hops = 40;
  for (int hop = 0; hop <= max_hops; hop++) {
    cur_len = strlen(cur);
    if (cur_len == 0 || cur[cur_len - 1] == '/') {
      ok = 0;
      break;
    }

    struct stat st;
    if (lstat(cur, &st) == 0) {
      if (S_ISLNK(st.st_mode)) {
        if (hop == max_hops) {
          ok = 0;
          break;
        }
        size_t cap = (st.st_size > 0 && (size_t)st.st_size < (size_t)65536)
                         ? ((size_t)st.st_size + 2)
                         : (size_t)256;
        char *link_buf = NULL;
        ssize_t nread = -1;
        for (;;) {
          char *tmp = (char *)realloc(link_buf, cap);
          if (tmp == NULL) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          link_buf = tmp;
          nread = readlink(cur, link_buf, cap - 1);
          if (nread < 0) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          if ((size_t)nread < cap - 1) {
            link_buf[nread] = '\0';
            break;
          }
          if (cap > ((size_t)1 << 20)) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          cap *= 2;
        }
        if (link_buf == NULL || nread == 0) {
          free(link_buf);
          ok = 0;
          break;
        }

        char *next = NULL;
        if (link_buf[0] == '/') {
          next = link_buf;
        } else {
          const char *slash = strrchr(cur, '/');
          if (slash == NULL) {
            next = link_buf;
          } else {
            const size_t prefix_len = (size_t)(slash - cur) + 1;
            const size_t target_len = (size_t)nread;
            next = (char *)malloc(prefix_len + target_len + 1);
            if (next != NULL) {
              memcpy(next, cur, prefix_len);
              memcpy(next + prefix_len, link_buf, target_len + 1);
            }
            free(link_buf);
          }
        }
        if (next == NULL) {
          ok = 0;
          break;
        }
        free(cur);
        cur = next;
        continue;
      }

      if (S_ISDIR(st.st_mode)) {
        ok = 0;
      } else {
        ok = (cp2k_effective_access(cur, W_OK) == 0) ? 1 : 0;
      }
      break;
    }

    if (errno != ENOENT) {
      ok = 0;
      break;
    }

    const char *slash = strrchr(cur, '/');
    const char *dir = ".";
    char *dir_buf = NULL;
    if (slash != NULL) {
      if (slash == cur) {
        dir = "/";
      } else {
        const size_t dir_len = (size_t)(slash - cur);
        dir_buf = (char *)malloc(dir_len + 1);
        if (dir_buf == NULL) {
          ok = 0;
          break;
        }
        memcpy(dir_buf, cur, dir_len);
        dir_buf[dir_len] = '\0';
        dir = dir_buf;
      }
    }

    struct stat dst;
    ok = (stat(dir, &dst) == 0 && S_ISDIR(dst.st_mode) &&
          cp2k_effective_access(dir, W_OK | X_OK) == 0)
             ? 1
             : 0;
    free(dir_buf);
    break;
  }

  free(cur);
  return ok;
}

// EOF
