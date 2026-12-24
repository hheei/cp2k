/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief Lets BLAS use the OpenMP threads during ScaLAPACK calls.
 *        Supports MKL and OpenBLAS with pthreads. OpenBLAS with OpenMP follows
 *        the OpenMP settings already.
 ******************************************************************************/

#if defined(_OPENMP) && defined(__MKL)

#include <mkl_service.h>
#include <omp.h>

static int is_supported(void) { return 1; }

static int get_threads(void) { return mkl_get_max_threads(); }

static int set_threads(const int nthreads) {
  return mkl_set_num_threads_local(nthreads);
}

#elif defined(_OPENMP) && defined(__OPENBLAS)

#if defined(__linux__)
#define _GNU_SOURCE 1
#include <sched.h>
#endif
#include <omp.h>

int openblas_get_parallel(void);
int openblas_get_num_threads(void);
void openblas_set_num_threads(int num_threads);

static int is_supported(void) {
  return openblas_get_parallel() == 1; // 0 = serial, 1 = pthreads, 2 = OpenMP
}

static int get_threads(void) { return openblas_get_num_threads(); }

/*******************************************************************************
 * \brief Sets the number of threads and returns the previous one.
 *        New OpenBLAS threads inherit the CPUs of the calling thread, which
 *        OMP_PROC_BIND restricts to a single place. Hence, create them with
 *        access to all places.
 ******************************************************************************/
static int set_threads(const int nthreads) {
  static int nthreads_created = 1;
  const int previous = openblas_get_num_threads();
  if (nthreads <= nthreads_created) {
    openblas_set_num_threads(nthreads);
    return previous;
  }
  nthreads_created = nthreads;
#if defined(__linux__)
  cpu_set_t own_cpus, all_cpus;
  CPU_ZERO(&all_cpus);
  for (int place = 0; place < omp_get_num_places(); place++) {
    const int ncpus = omp_get_place_num_procs(place);
    int cpus[ncpus];
    omp_get_place_proc_ids(place, cpus);
    for (int i = 0; i < ncpus; i++) {
      CPU_SET(cpus[i], &all_cpus);
    }
  }
  const int rebind = CPU_COUNT(&all_cpus) > 0 &&
                     sched_getaffinity(0, sizeof(cpu_set_t), &own_cpus) == 0 &&
                     sched_setaffinity(0, sizeof(cpu_set_t), &all_cpus) == 0;
  openblas_set_num_threads(nthreads);
  if (rebind) {
    (void)sched_setaffinity(0, sizeof(cpu_set_t),
                            &own_cpus); // best-effort restore
  }
#else
  openblas_set_num_threads(nthreads);
#endif
  return previous;
}

#endif

#if defined(_OPENMP) && (defined(__MKL) || defined(__OPENBLAS))

// Number of threads during ScaLAPACK calls, 1 = do not change anything.
static int nthreads_scalapack = 1;

// Setting to restore, -1 = nothing to restore.
// The OpenBLAS path mutates process-global thread state (nthreads_previous,
// nthreads_created, and openblas_set_num_threads) and assumes no concurrent
// independent host threads enter cp_blas_threads_{raise,restore}
// simultaneously.
static int nthreads_previous = -1;

/*******************************************************************************
 * \brief Allows BLAS to use more threads. Only if it is limited to one thread
 *        and outside of OpenMP regions, where BLAS has to stay serial.
 ******************************************************************************/
void cp_blas_threads_raise(void) {
  if (nthreads_scalapack > 1 && omp_get_level() == 0 && get_threads() == 1) {
    nthreads_previous = set_threads(nthreads_scalapack);
  }
}

/*******************************************************************************
 * \brief Undoes cp_blas_threads_raise.
 ******************************************************************************/
void cp_blas_threads_restore(void) {
  if (nthreads_previous >= 0) {
    set_threads(nthreads_previous);
    nthreads_previous = -1;
  }
}

/*******************************************************************************
 * \brief Switches the additional threads on or off.
 * \return Number of threads that BLAS may use during ScaLAPACK calls.
 ******************************************************************************/
int cp_blas_threads_setup(const int enable) {
  nthreads_scalapack = (enable && is_supported()) ? omp_get_max_threads() : 1;
  cp_blas_threads_raise();
  const int nthreads = get_threads();
  cp_blas_threads_restore();
  return nthreads;
}

#else

void cp_blas_threads_raise(void) {}
void cp_blas_threads_restore(void) {}
int cp_blas_threads_setup(const int enable) {
  (void)enable;
  return 1;
}

#endif

// EOF
