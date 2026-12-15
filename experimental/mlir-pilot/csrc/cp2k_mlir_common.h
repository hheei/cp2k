/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Shared Host Runtime Helpers (reused by vdW + XC)        */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_MLIR_COMMON_H
#define CP2K_MLIR_COMMON_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline int cp2k_mlir_parse_env_int(const char *name, int def_val) {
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

/* Partition [0, n_chunks) contiguous 64-element chunks evenly across threads. */
static inline void cp2k_mlir_omp_chunk_bounds(int64_t n_chunks, int tid,
                                              int nthr, int64_t *c_beg,
                                              int64_t *c_end) {
  const int64_t q = n_chunks / nthr;
  const int64_t r = n_chunks % nthr;
  *c_beg = (int64_t)tid * q + (tid < r ? tid : r);
  *c_end = *c_beg + q + (tid < r ? 1 : 0);
}

#endif /* CP2K_MLIR_COMMON_H */
