/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief Opt-in BLAS thread guard for top-level ScaLAPACK dense calls.
 *
 * Activated ONLY when CP2K_FM_BLAS_THREADS is explicitly set to "auto"/"omp"
 * or an integer N > 1, outside OpenMP parallel regions, with
 * omp_get_max_threads() > 1, clamped to Linux CPU affinity.
 *
 * For OpenBLAS (weak ELF symbols), activates ONLY on pthread builds
 * (openblas_get_parallel() == 1) whose current thread count is 1.
 * For Intel MKL (weak ELF symbol), uses mkl_set_num_threads_local().
 ******************************************************************************/

#if defined(__linux__)
#undef _GNU_SOURCE
#define _GNU_SOURCE
#include <sched.h>
#endif

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

void cp_blas_threads_push(int *prev);
void cp_blas_threads_pop(int prev);

#if defined(_OPENMP) && defined(__GNUC__) && defined(__ELF__)

extern int openblas_get_parallel(void) __attribute__((weak));
extern int openblas_get_num_threads(void) __attribute__((weak));
extern void openblas_set_num_threads(int num_threads) __attribute__((weak));
extern int mkl_set_num_threads_local(int nth) __attribute__((weak));

/* Cached policy: INT_MIN = uninitialized, 0 = off, -1 = auto/omp, >1 = cap */
static int g_blas_threads_policy = INT_MIN;

static int str_eq_ci(const char *a, const char *b) {
  while (*a != '\0' && *b != '\0') {
    if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
      return 0;
    }
    ++a;
    ++b;
  }
  return (*a == '\0' && *b == '\0');
}

static int parse_policy_env(void) {
  const char *val = getenv("CP2K_FM_BLAS_THREADS");
  if (val == NULL) {
    return 0;
  }
  while (*val != '\0' && isspace((unsigned char)*val)) {
    ++val;
  }
  if (*val == '\0') {
    return 0;
  }
  const char *end = val + strlen(val);
  while (end > val && isspace((unsigned char)*(end - 1))) {
    --end;
  }
  const size_t len = (size_t)(end - val);
  if (len == 0 || len >= 32) {
    return 0;
  }
  char buf[32];
  memcpy(buf, val, len);
  buf[len] = '\0';

  if (str_eq_ci(buf, "off") || str_eq_ci(buf, "0") || str_eq_ci(buf, "1")) {
    return 0;
  }
  if (str_eq_ci(buf, "auto") || str_eq_ci(buf, "omp")) {
    return -1;
  }
  if (!isdigit((unsigned char)buf[0])) {
    return 0;
  }
  errno = 0;
  char *parse_end = NULL;
  const long n = strtol(buf, &parse_end, 10);
  if (errno != 0 || parse_end == NULL || *parse_end != '\0' || n <= 1) {
    return 0;
  }
  return (n > INT_MAX) ? INT_MAX : (int)n;
}

static int get_policy(void) {
  int policy = __atomic_load_n(&g_blas_threads_policy, __ATOMIC_ACQUIRE);
  if (policy != INT_MIN) {
    return policy;
  }
  policy = parse_policy_env();
  __atomic_store_n(&g_blas_threads_policy, policy, __ATOMIC_RELEASE);
  return policy;
}

#if defined(__linux__)
static int get_affinity_cpus(void) {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    const int n = CPU_COUNT(&set);
    if (n > 0) {
      return n;
    }
  }
  return 0;
}
#endif

#endif /* _OPENMP && __GNUC__ && __ELF__ */

/*******************************************************************************
 * \brief Temporarily raise BLAS thread count for a top-level ScaLAPACK call.
 * \param prev opaque token (0 = no-op, >0 = OpenBLAS prev, <0 = -(MKL prev+1))
 ******************************************************************************/
void cp_blas_threads_push(int *prev) {
  if (prev == NULL) {
    return;
  }
  *prev = 0;

#if defined(_OPENMP) && defined(__GNUC__) && defined(__ELF__)
  const int policy = get_policy();
  if (policy == 0) {
    return;
  }
  if (omp_in_parallel() != 0) {
    return;
  }
  const int omp_max = omp_get_max_threads();
  if (omp_max <= 1) {
    return;
  }

  int target = (policy < 0 || policy > omp_max) ? omp_max : policy;
#if defined(__linux__)
  const int aff = get_affinity_cpus();
  if (aff > 0 && target > aff) {
    target = aff;
  }
#endif
  if (target <= 1) {
    return;
  }

  /* OpenBLAS pthread build only (openblas_get_parallel() == 1) */
  if (openblas_get_parallel != NULL && openblas_get_num_threads != NULL &&
      openblas_set_num_threads != NULL) {
    if (openblas_get_parallel() == 1) {
      const int cur = openblas_get_num_threads();
      if (cur == 1) {
        openblas_set_num_threads(target);
        *prev = cur;
      }
    }
    return;
  }

  /* Intel MKL thread-local fallback */
  if (mkl_set_num_threads_local != NULL) {
    const int cur = mkl_set_num_threads_local(target);
    *prev = -(cur + 1);
  }
#endif
}

/*******************************************************************************
 * \brief Restore BLAS thread count saved by cp_blas_threads_push().
 ******************************************************************************/
void cp_blas_threads_pop(int prev) {
  if (prev == 0) {
    return;
  }
#if defined(_OPENMP) && defined(__GNUC__) && defined(__ELF__)
  if (prev > 0) {
    if (openblas_set_num_threads != NULL) {
      openblas_set_num_threads(prev);
    }
  } else {
    if (mkl_set_num_threads_local != NULL) {
      (void)mkl_set_num_threads_local(-prev - 1);
    }
  }
#else
  (void)prev;
#endif
}
