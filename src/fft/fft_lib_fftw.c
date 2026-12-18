/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_lib_fftw.h"
#include "fft_key.h"
#include "fft_timer.h"
#include "fft_utils.h"

#include "../base/cp_assert.h"
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__FFTW3)
#include <fftw3.h>

/*******************************************************************************
 * \brief Static variables for retaining objects that are expensive to create.
 * \author Ole Schuett, Frederick Stein
 ******************************************************************************/
typedef struct {
  // The key contains
  // 0: rank (see below), R2C, direction
  // 1: associated Fortran communicator handle (to store it as an integer)
  // 2: Number of associated OpenMP threads
  // 3, 4, 5: FFT sizes (or FFT sizes and number of FFTs)
  // 6, 7, 8: input stride
  // 0, 10, 11: output strides
  fft_key_t key;
  fftw_plan *plan;
} cache_entry;

// We need to reserve more space because of the different combinations
// (local/distributed, C2C/R2C) and potential overlap from OpenMP. This works to
// run all tests.
#define FFTW_CACHE_SIZE 256

// A single FFTW plan cannot be executed concurrently by several OpenMP threads.
// Keep one independent plan cache per thread so that every worker reuses only
// its own plans. The caches are allocated once at initialization.
static cache_entry *caches = NULL;
static int *cache_oldest_entries = NULL;
static int number_of_caches = 0;

static bool is_initialized = false;

static omp_nest_lock_t cache_lock;

static int fftw_planning_mode = -1;

/*******************************************************************************
 * \brief Index of the cache that belongs to the calling thread.
 * \return cache index, clamped to a valid range
 * \author Frederick Stein
 ******************************************************************************/
static inline int current_cache_id(void) {
  int thread_id = omp_get_thread_num();
  if (thread_id < 0 || thread_id >= number_of_caches)
    thread_id = 0;
  return thread_id;
}

/*******************************************************************************
 * \brief Cache of the calling thread.
 * \return pointer to the thread-local cache entries
 * \author Frederick Stein
 ******************************************************************************/
static inline cache_entry *current_cache(void) {
  return &caches[current_cache_id() * FFTW_CACHE_SIZE];
}

/*******************************************************************************
 * \brief FIFO position of the calling thread's cache.
 * \return pointer to the thread-local FIFO index
 * \author Frederick Stein
 ******************************************************************************/
static inline int *current_cache_oldest_entry(void) {
  return &cache_oldest_entries[current_cache_id()];
}

/*******************************************************************************
 * \brief Fetches an fft plan from the cache. Returns NULL if not found.
 * \param key Encoded FFT key.
 * \author Ole Schuett, Frederick Stein
 ******************************************************************************/
static fftw_plan *lookup_plan_from_cache(const fft_key_t key) {
  cp_assert(is_initialized);
  omp_set_nest_lock(&cache_lock);
  cache_entry *cache = current_cache();
  fftw_plan *plan = NULL;
  for (int i = 0; i < FFTW_CACHE_SIZE; i++) {
    const int *x = cache[i].key;
    if (memcmp(key, x, sizeof(fft_key_t)) == 0) {
      plan = cache[i].plan;
      break;
    }
  }
  omp_unset_nest_lock(&cache_lock);
  return plan;
}

/*******************************************************************************
 * \brief Adds an fft plan to the cache. Assumes ownership of plan's memory.
 * \param key Encoded FFT key.
 * \param plan FFT plan handle.
 * \author Ole Schuett, Frederick Stein
 ******************************************************************************/
static void add_plan_to_cache(const fft_key_t key, fftw_plan *plan) {
  omp_set_nest_lock(&cache_lock);
  cache_entry *cache = current_cache();
  int *cache_oldest_entry = current_cache_oldest_entry();
  const int i = *cache_oldest_entry;
  *cache_oldest_entry = (*cache_oldest_entry + 1) % FFTW_CACHE_SIZE;
  if (cache[i].plan != NULL) {
    fftw_destroy_plan(*cache[i].plan);
    free(cache[i].plan);
  }
  memcpy(cache[i].key, key, sizeof(fft_key_t));
  cache[i].plan = plan;
  omp_unset_nest_lock(&cache_lock);
}

static inline size_t max_size3(const size_t a, const size_t b, const size_t c) {
  const size_t m = (a > b) ? a : b;
  return (m > c) ? m : c;
}

/*******************************************************************************
 * \brief Check whether caller pointers and thread-chunk steps are SIMD-aligned.
 ******************************************************************************/
static inline bool fft_ptrs_aligned(const void *in, const void *out,
                                    const size_t step_in_bytes,
                                    const size_t step_out_bytes) {
  if (in == NULL || out == NULL) {
    return false;
  }
  if (fftw_alignment_of((double *)in) != 0 ||
      fftw_alignment_of((double *)out) != 0) {
    return false;
  }
  if (step_in_bytes != 0 &&
      fftw_alignment_of((double *)((const char *)in + step_in_bytes)) != 0) {
    return false;
  }
  if (step_out_bytes != 0 &&
      fftw_alignment_of((double *)((const char *)out + step_out_bytes)) != 0) {
    return false;
  }
  return true;
}

/*******************************************************************************
 * \brief Decide whether FFTW_ESTIMATE can plan directly on caller pointers.
 ******************************************************************************/
static inline bool can_plan_with_caller_buffers(const fft_key_t key,
                                                const void *grid_in,
                                                const void *grid_out,
                                                const bool inplace) {
  return (fftw_planning_mode == FFTW_ESTIMATE) && (grid_in != NULL) &&
         (grid_out != NULL) && ((grid_in == grid_out) == inplace) &&
         (is_key_unaligned(key) ||
          (fftw_alignment_of((double *)grid_in) == 0 &&
           fftw_alignment_of((double *)grid_out) == 0));
}

/*******************************************************************************
 * \brief Allocate temporary C2C planning buffers matching the FFT key.
 ******************************************************************************/
static void alloc_c2c_plan_buffers(const fft_key_t key, const bool inplace,
                                   double complex **plan_in,
                                   double complex **plan_out) {
  size_t in_elems = 0, out_elems = 0;
  get_buffer_sizes_from_key(key, &in_elems, &out_elems);
  *plan_in = fftw_alloc_complex(in_elems > 0 ? in_elems : 1);
  cp_assert(*plan_in != NULL);
  if (inplace) {
    *plan_out = *plan_in;
  } else {
    *plan_out = fftw_alloc_complex(out_elems > 0 ? out_elems : 1);
    cp_assert(*plan_out != NULL);
  }
}

/*******************************************************************************
 * \brief Allocate temporary R2C/C2R planning buffers matching the FFT key.
 ******************************************************************************/
static void alloc_r2c_plan_buffers(const fft_key_t key, const bool direction,
                                   const bool inplace, void **plan_in,
                                   void **plan_out, double **alloc1,
                                   double complex **alloc2) {
  size_t in_elems = 0, out_elems = 0;
  get_buffer_sizes_from_key(key, &in_elems, &out_elems);
  const size_t real_doubles = direction ? in_elems : out_elems;
  const size_t complex_elems = direction ? out_elems : in_elems;
  *alloc1 = NULL;
  *alloc2 = NULL;
  if (inplace) {
    *alloc1 = fftw_alloc_real(max_size3(real_doubles, 2 * complex_elems, 2));
    cp_assert(*alloc1 != NULL);
    *plan_in = *alloc1;
    *plan_out = *alloc1;
  } else {
    *alloc1 = fftw_alloc_real(real_doubles > 0 ? real_doubles : 1);
    *alloc2 = fftw_alloc_complex(complex_elems > 0 ? complex_elems : 1);
    cp_assert(*alloc1 != NULL);
    cp_assert(*alloc2 != NULL);
    *plan_in = direction ? (void *)*alloc1 : (void *)*alloc2;
    *plan_out = direction ? (void *)*alloc2 : (void *)*alloc1;
  }
}

/*******************************************************************************
 * \brief Wrap, validate, and insert a newly created FFTW plan into the cache.
 ******************************************************************************/
static fftw_plan *finalize_cached_plan(const fft_key_t key, fftw_plan created) {
  cp_assert(created != NULL);
  fftw_plan *plan = malloc(sizeof(fftw_plan));
  if (plan == NULL) {
    fftw_destroy_plan(created);
    cp_assert(false);
  }
  *plan = created;
  add_plan_to_cache(key, plan);
  return plan;
}
#endif

static bool has_guru_interface = false;

#if defined(__FFTW3)
/*******************************************************************************
 * \brief Check whether the FFTW guru interface is available.
 * \return True when a minimal guru plan can be created.
 * \author Frederick Stein
 ******************************************************************************/
bool is_guru_interface_available() {
  fftw_iodim dims[1];
  dims[0].n = 1;
  dims[0].is = 1;
  dims[0].os = 1;
  fftw_iodim howmany_dims[2];
  howmany_dims[0].n = 1;
  howmany_dims[0].is = 1;
  howmany_dims[0].os = 1;
  howmany_dims[1].n = 1;
  howmany_dims[1].is = 1;
  howmany_dims[1].os = 1;
  double complex buffer1;
  fftw_plan plan =
      fftw_plan_guru_dft(1, dims, 2, howmany_dims, &buffer1, &buffer1,
                         FFTW_FORWARD, fftw_planning_mode);

  if (plan != NULL) {
    fftw_destroy_plan(plan);
    return true;
  } else {
    return false;
  }
}
#endif

#if defined(__FFTW3)
/*******************************************************************************
 * \brief Decide whether a 3D FFT should be split into threaded 1D batches.
 * \param fft_size Size of the 3D transform.
 * \param transpose_in Whether the input layout is transposed.
 * \param transpose_out Whether the output layout is transposed.
 * \param in_place Whether the transform is in-place.
 * \return True when the threaded batched implementation should be used.
 * \author Frederick Stein
 ******************************************************************************/
static bool use_threaded_3d(const int fft_size[3], const bool transpose_in,
                            const bool transpose_out, const bool in_place) {
  return !transpose_in && !transpose_out && has_guru_interface &&
         ((((fft_size[0] >= 256 || fft_size[1] >= 256 || fft_size[2] >= 256) &&
            !in_place) ||
           ((fft_size[0] >= 128 || fft_size[1] >= 128 || fft_size[2] >= 128) &&
            in_place)) &&
          fft_team_size() > 1) &&
         (fftw_planning_mode == FFTW_ESTIMATE);
}
#endif

#if defined(__FFTW3)
static fftw_plan *create_nd_plan(const fft_key_t key, double complex *grid_in,
                                 double complex *grid_out);
static fftw_plan *create_nd_plan_r2c(const fft_key_t key, void *grid_in,
                                     void *grid_out);
static fftw_plan *create_guru_plan(const fft_key_t key, double complex *grid_in,
                                   double complex *grid_out);
static fftw_plan *create_guru_plan_r2c(const fft_key_t key, void *grid_in,
                                       void *grid_out);

static inline fftw_plan *get_nd_plan(const fft_key_t key,
                                     double complex *grid_in,
                                     double complex *grid_out) {
  fftw_plan *plan = lookup_plan_from_cache(key);
  return (plan != NULL) ? plan : create_nd_plan(key, grid_in, grid_out);
}

static inline fftw_plan *get_nd_plan_r2c(const fft_key_t key, void *grid_in,
                                         void *grid_out) {
  fftw_plan *plan = lookup_plan_from_cache(key);
  return (plan != NULL) ? plan : create_nd_plan_r2c(key, grid_in, grid_out);
}

static inline fftw_plan *get_guru_plan(const fft_key_t key,
                                       double complex *grid_in,
                                       double complex *grid_out) {
  fftw_plan *plan = lookup_plan_from_cache(key);
  return (plan != NULL) ? plan : create_guru_plan(key, grid_in, grid_out);
}

static inline fftw_plan *get_guru_plan_r2c(const fft_key_t key, void *grid_in,
                                           void *grid_out) {
  fftw_plan *plan = lookup_plan_from_cache(key);
  return (plan != NULL) ? plan : create_guru_plan_r2c(key, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Acquire full and tail FFTW plans for a threaded batched 3D FFT.
 ******************************************************************************/
static void acquire_threaded_3d_plans(
    const bool is_r2c, const bool direction, const int fft_size[3],
    const int number_of_ffts, const bool in_place, void *grid_in,
    void *grid_out, int *block_size_out, int *full_blocks_out,
    int *total_blocks_out, fftw_plan **plan_out, fftw_plan **plan_tail_out) {
  const int number_of_threads = fft_team_size();
  const int block_size =
      (number_of_ffts + number_of_threads - 1) / number_of_threads;
  const int full_blocks = number_of_ffts / block_size;
  const int tail = number_of_ffts % block_size;
  const int total_blocks = full_blocks + (tail != 0);
  const size_t plane = (size_t)fft_size[0] * (size_t)fft_size[1];
  size_t step_in = 0, step_out = 0;
  if (total_blocks > 1) {
    if (is_r2c) {
      const size_t complex_vol = plane * (size_t)(fft_size[2] / 2 + 1);
      const size_t real_vol =
          in_place ? 2 * complex_vol : plane * (size_t)fft_size[2];
      const size_t step_real = (size_t)block_size * real_vol * sizeof(double);
      const size_t step_complex =
          (size_t)block_size * complex_vol * sizeof(double complex);
      step_in = direction ? step_real : step_complex;
      step_out = direction ? step_complex : step_real;
    } else {
      step_in = (size_t)block_size * plane * (size_t)fft_size[2] *
                sizeof(double complex);
      step_out = step_in;
    }
  }
  const bool unaligned =
      !fft_ptrs_aligned(grid_in, grid_out, step_in, step_out);
  fft_key_t key;
  fftw_plan *plan = NULL, *plan_tail = NULL;
  if (is_r2c) {
    get_key_3d_r2c(direction, fft_size, block_size, false, false, 1, in_place,
                   key);
    set_key_unaligned(key, unaligned);
    plan = get_nd_plan_r2c(key, grid_in, grid_out);
    if (tail != 0) {
      get_key_3d_r2c(direction, fft_size, tail, false, false, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plan_tail = get_nd_plan_r2c(key, grid_in, grid_out);
    }
  } else {
    get_key_3d(direction, fft_size, block_size, false, false, 1, in_place, key);
    set_key_unaligned(key, unaligned);
    plan =
        get_nd_plan(key, (double complex *)grid_in, (double complex *)grid_out);
    if (tail != 0) {
      get_key_3d(direction, fft_size, tail, false, false, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plan_tail = get_nd_plan(key, (double complex *)grid_in,
                              (double complex *)grid_out);
    }
  }
  if (block_size_out != NULL)
    *block_size_out = block_size;
  if (full_blocks_out != NULL)
    *full_blocks_out = full_blocks;
  if (total_blocks_out != NULL)
    *total_blocks_out = total_blocks;
  if (plan_out != NULL)
    *plan_out = plan;
  if (plan_tail_out != NULL)
    *plan_tail_out = plan_tail;
}

/*******************************************************************************
 * \brief Execute a threaded batched complex-to-complex 3D FFT.
 * \param direction FFT direction.
 * \param fft_size Size of the 3D transform.
 * \param number_of_ffts Number of batched transforms.
 * \param in_place Whether the transform is in-place.
 * \param grid_in Input complex grid buffer.
 * \param grid_out Output complex grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
static void execute_threaded_3d_c2c(const bool direction, const int fft_size[3],
                                    const int number_of_ffts,
                                    const bool in_place,
                                    double complex *grid_in,
                                    double complex *grid_out) {
  const int number_of_threads = fft_team_size();
  int block_size, number_of_full_blocks, total_number_of_blocks;
  fftw_plan *plan = NULL, *plan_tail = NULL;
  acquire_threaded_3d_plans(false, direction, fft_size, number_of_ffts,
                            in_place, grid_in, grid_out, &block_size,
                            &number_of_full_blocks, &total_number_of_blocks,
                            &plan, &plan_tail);
  const size_t volume =
      (size_t)fft_size[0] * (size_t)fft_size[1] * (size_t)fft_size[2];
#pragma omp parallel default(none) num_threads(number_of_threads)              \
    shared(block_size, number_of_full_blocks, total_number_of_blocks, plan,    \
               plan_tail, grid_in, grid_out, volume)
  {
    const int thread_id = omp_get_thread_num();
    const int active_threads = omp_get_num_threads();
    for (int block = thread_id; block < total_number_of_blocks;
         block += active_threads) {
      fftw_plan *p = (block < number_of_full_blocks) ? plan : plan_tail;
      const ptrdiff_t offset =
          (ptrdiff_t)block * (ptrdiff_t)block_size * (ptrdiff_t)volume;
      fftw_execute_dft(*p, grid_in + offset, grid_out + offset);
    }
  }
}

/*******************************************************************************
 * \brief Execute a threaded batched real-to-complex 3D FFT.
 * \param direction FFT direction.
 * \param fft_size Size of the 3D transform.
 * \param number_of_ffts Number of batched transforms.
 * \param in_place Whether the transform is in-place.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
static void execute_threaded_3d_r2c(const bool direction, const int fft_size[3],
                                    const int number_of_ffts,
                                    const bool in_place, void *grid_in,
                                    void *grid_out) {
  const int number_of_threads = fft_team_size();
  int block_size, number_of_full_blocks, total_number_of_blocks;
  fftw_plan *plan = NULL, *plan_tail = NULL;
  acquire_threaded_3d_plans(true, direction, fft_size, number_of_ffts, in_place,
                            grid_in, grid_out, &block_size,
                            &number_of_full_blocks, &total_number_of_blocks,
                            &plan, &plan_tail);
  const size_t real_volume =
      (size_t)fft_size[0] * (size_t)fft_size[1] * (size_t)fft_size[2];
  const size_t complex_volume =
      (size_t)fft_size[0] * (size_t)fft_size[1] * (size_t)(fft_size[2] / 2 + 1);
  const size_t real_offset = in_place ? 2 * complex_volume : real_volume;
#pragma omp parallel default(none) num_threads(number_of_threads) shared(      \
        block_size, number_of_full_blocks, total_number_of_blocks, direction,  \
            plan, plan_tail, grid_in, grid_out, complex_volume, real_offset)
  {
    const int thread_id = omp_get_thread_num();
    const int active_threads = omp_get_num_threads();
    for (int block = thread_id; block < total_number_of_blocks;
         block += active_threads) {
      fftw_plan *p = (block < number_of_full_blocks) ? plan : plan_tail;
      const ptrdiff_t start = (ptrdiff_t)block * (ptrdiff_t)block_size;
      if (direction) {
        fftw_execute_dft_r2c(
            *p, (double *)grid_in + start * (ptrdiff_t)real_offset,
            (double complex *)grid_out + start * (ptrdiff_t)complex_volume);
      } else {
        fftw_execute_dft_c2r(
            *p, (double complex *)grid_in + start * (ptrdiff_t)complex_volume,
            (double *)grid_out + start * (ptrdiff_t)real_offset);
      }
    }
  }
}

/*******************************************************************************
 * \brief Acquire the plans for a thread-split 1D chain of a single R2C/C2R FFT.
 ******************************************************************************/
static void acquire_threaded_3d_r2c_1d(
    const bool direction, const int fft_size[3], const bool in_place,
    double *grid_real, double complex *grid_complex, double complex *input_c,
    double complex *output_c, int block_sizes[3], fftw_plan *plans[3],
    fftw_plan *plans_last_thread[3], int number_of_full_blocks[3],
    int total_number_of_blocks[3]) {
  const int number_of_threads = fft_team_size();
  const int half = fft_size[2] / 2 + 1;
  const int ny_half = checked_int_prod2(fft_size[1], (int64_t)half);
  const int nxy = checked_int_prod2(fft_size[0], (int64_t)fft_size[1]);
  for (int stage = 0; stage < 3; stage++) {
    plans[stage] = NULL;
    plans_last_thread[stage] = NULL;
    const int extent = stage == 0 ? ny_half : stage == 1 ? fft_size[0] : nxy;
    block_sizes[stage] = (extent + number_of_threads - 1) / number_of_threads;
    number_of_full_blocks[stage] = extent / block_sizes[stage];
    total_number_of_blocks[stage] =
        (extent + block_sizes[stage] - 1) / block_sizes[stage];
    const int tail = extent % block_sizes[stage];
    const bool needs_tail = tail != 0;
    if (stage == 0) {
      const size_t step = (total_number_of_blocks[0] > 1)
                              ? (size_t)block_sizes[0] * sizeof(double complex)
                              : 0;
      const void *chk_in = (input_c != NULL) ? input_c : grid_complex;
      const void *chk_out = (output_c != NULL) ? output_c : grid_complex;
      const bool unaligned = !fft_ptrs_aligned(chk_in, chk_out, step, step);
      fft_iodim dim = {.n = fft_size[0], .is = ny_half, .os = ny_half};
      fft_iodim howmany = {.n = block_sizes[0], .is = 1, .os = 1};
      fft_key_t key;
      get_key_guru(direction, 1, &dim, 1, &howmany, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plans[0] = get_guru_plan(key, input_c, output_c);
      if (needs_tail) {
        howmany.n = tail;
        get_key_guru(direction, 1, &dim, 1, &howmany, 1, in_place, key);
        set_key_unaligned(key, unaligned);
        plans_last_thread[0] = get_guru_plan(key, input_c, output_c);
      }
    } else if (stage == 1) {
      const size_t step = (total_number_of_blocks[1] > 1)
                              ? (size_t)block_sizes[1] * (size_t)fft_size[1] *
                                    (size_t)half * sizeof(double complex)
                              : 0;
      const void *chk_in = (output_c != NULL) ? output_c : grid_complex;
      const void *chk_out = (input_c != NULL) ? input_c : grid_complex;
      const bool unaligned = !fft_ptrs_aligned(chk_in, chk_out, step, step);
      fft_iodim dim = {.n = fft_size[1], .is = half, .os = half};
      fft_iodim howmany[2] = {
          {.n = block_sizes[1], .is = ny_half, .os = ny_half},
          {.n = half, .is = 1, .os = 1}};
      fft_key_t key;
      get_key_guru(direction, 1, &dim, 2, howmany, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plans[1] = get_guru_plan(key, output_c, input_c);
      if (needs_tail) {
        howmany[0].n = tail;
        get_key_guru(direction, 1, &dim, 2, howmany, 1, in_place, key);
        set_key_unaligned(key, unaligned);
        plans_last_thread[1] = get_guru_plan(key, output_c, input_c);
      }
    } else {
      const int real_stride = in_place ? 2 * half : fft_size[2];
      const int complex_stride = half;
      void *stage_in = direction ? (void *)grid_real : (void *)grid_complex;
      void *stage_out = direction ? (void *)grid_complex : (void *)grid_real;
      const size_t step_real =
          (total_number_of_blocks[2] > 1)
              ? (size_t)block_sizes[2] * (size_t)real_stride * sizeof(double)
              : 0;
      const size_t step_complex = (total_number_of_blocks[2] > 1)
                                      ? (size_t)block_sizes[2] *
                                            (size_t)complex_stride *
                                            sizeof(double complex)
                                      : 0;
      const size_t step_in = direction ? step_real : step_complex;
      const size_t step_out = direction ? step_complex : step_real;
      const bool unaligned =
          !fft_ptrs_aligned(stage_in, stage_out, step_in, step_out);
      fft_iodim dim = {.n = fft_size[2], .is = 1, .os = 1};
      fft_iodim howmany = {.n = block_sizes[2],
                           .is = direction ? real_stride : complex_stride,
                           .os = direction ? complex_stride : real_stride};
      fft_key_t key;
      get_key_guru_r2c(direction, 1, &dim, 1, &howmany, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plans[2] = get_guru_plan_r2c(key, stage_in, stage_out);
      if (needs_tail) {
        howmany.n = tail;
        get_key_guru_r2c(direction, 1, &dim, 1, &howmany, 1, in_place, key);
        set_key_unaligned(key, unaligned);
        plans_last_thread[2] = get_guru_plan_r2c(key, stage_in, stage_out);
      }
    }
  }
}

/*******************************************************************************
 * \brief Register the thread-split 1D chain for a single real/complex 3D FFT.
 ******************************************************************************/
static void register_threaded_3d_r2c_1d(const bool direction,
                                        const int fft_size[3],
                                        const bool in_place, double *grid_real,
                                        double complex *grid_complex) {
  double complex *stage_ptr = in_place ? grid_complex : NULL;
  int block_sizes[3];
  int number_of_full_blocks[3];
  int total_number_of_blocks[3];
  fftw_plan *plans[3], *plans_last_thread[3];
  acquire_threaded_3d_r2c_1d(direction, fft_size, in_place, grid_real,
                             grid_complex, stage_ptr, stage_ptr, block_sizes,
                             plans, plans_last_thread, number_of_full_blocks,
                             total_number_of_blocks);
}

static inline void run_r2c_stage0(const int thread_id, const int active_threads,
                                  const int full_blocks, const int total_blocks,
                                  const int block_size, fftw_plan *plan,
                                  fftw_plan *plan_tail, double complex *in,
                                  double complex *out) {
  for (int block = thread_id; block < total_blocks; block += active_threads) {
    fftw_plan *p = (block < full_blocks) ? plan : plan_tail;
    const ptrdiff_t offset = (ptrdiff_t)block_size * (ptrdiff_t)block;
    fftw_execute_dft(*p, in + offset, out + offset);
  }
}

static inline void run_r2c_stage1(const int thread_id, const int active_threads,
                                  const int full_blocks, const int total_blocks,
                                  const int block_size, const int ny,
                                  const int half, fftw_plan *plan,
                                  fftw_plan *plan_tail, double complex *in,
                                  double complex *out) {
  const ptrdiff_t slice_elems = (ptrdiff_t)ny * (ptrdiff_t)half;
  for (int block = thread_id; block < total_blocks; block += active_threads) {
    fftw_plan *p = (block < full_blocks) ? plan : plan_tail;
    const ptrdiff_t offset =
        (ptrdiff_t)block_size * slice_elems * (ptrdiff_t)block;
    fftw_execute_dft(*p, in + offset, out + offset);
  }
}

static inline void run_r2c_stage2(const bool direction, const int thread_id,
                                  const int active_threads,
                                  const int full_blocks, const int total_blocks,
                                  const int block_size, const int real_stride,
                                  const int complex_stride, fftw_plan *plan,
                                  fftw_plan *plan_tail, double *grid_real,
                                  double complex *grid_complex) {
  for (int block = thread_id; block < total_blocks; block += active_threads) {
    fftw_plan *p = (block < full_blocks) ? plan : plan_tail;
    const ptrdiff_t start = (ptrdiff_t)block_size * (ptrdiff_t)block;
    if (direction) {
      fftw_execute_dft_r2c(*p, grid_real + start * (ptrdiff_t)real_stride,
                           grid_complex + start * (ptrdiff_t)complex_stride);
    } else {
      fftw_execute_dft_c2r(*p, grid_complex + start * (ptrdiff_t)complex_stride,
                           grid_real + start * (ptrdiff_t)real_stride);
    }
  }
}

/*******************************************************************************
 * \brief Execute the thread-split 1D chain for a single real/complex 3D FFT.
 ******************************************************************************/
static void execute_threaded_3d_r2c_1d(const bool direction,
                                       const int fft_size[3],
                                       const bool in_place, double *grid_real,
                                       double complex *grid_complex) {
  const int half = fft_size[2] / 2 + 1;
  double complex *buffer =
      in_place ? grid_complex
               : fftw_alloc_complex((size_t)fft_size[0] * (size_t)fft_size[1] *
                                    (size_t)half);
  double complex *input_c = direction ? buffer : grid_complex;
  double complex *output_c = direction ? grid_complex : buffer;
  int block_sizes[3];
  int number_of_full_blocks[3] = {0, 0, 0};
  int total_number_of_blocks[3] = {0, 0, 0};
  fftw_plan *plans[3], *plans_last_thread[3];
  acquire_threaded_3d_r2c_1d(direction, fft_size, in_place, grid_real,
                             grid_complex, input_c, output_c, block_sizes,
                             plans, plans_last_thread, number_of_full_blocks,
                             total_number_of_blocks);
  const int real_stride = in_place ? 2 * half : fft_size[2];
  const int complex_stride = half;
#pragma omp parallel default(none)                                             \
    shared(number_of_full_blocks, total_number_of_blocks, plans,               \
               plans_last_thread, block_sizes, fft_size, half, grid_real,      \
               grid_complex, direction, input_c, output_c, real_stride,        \
               complex_stride)
  {
    const int thread_id = omp_get_thread_num();
    const int active_threads = omp_get_num_threads();
    if (direction) {
      run_r2c_stage2(true, thread_id, active_threads, number_of_full_blocks[2],
                     total_number_of_blocks[2], block_sizes[2], real_stride,
                     complex_stride, plans[2], plans_last_thread[2], grid_real,
                     grid_complex);
#pragma omp barrier
      run_r2c_stage1(thread_id, active_threads, number_of_full_blocks[1],
                     total_number_of_blocks[1], block_sizes[1], fft_size[1],
                     half, plans[1], plans_last_thread[1], output_c, input_c);
#pragma omp barrier
      run_r2c_stage0(thread_id, active_threads, number_of_full_blocks[0],
                     total_number_of_blocks[0], block_sizes[0], plans[0],
                     plans_last_thread[0], input_c, output_c);
    } else {
      run_r2c_stage0(thread_id, active_threads, number_of_full_blocks[0],
                     total_number_of_blocks[0], block_sizes[0], plans[0],
                     plans_last_thread[0], input_c, output_c);
#pragma omp barrier
      run_r2c_stage1(thread_id, active_threads, number_of_full_blocks[1],
                     total_number_of_blocks[1], block_sizes[1], fft_size[1],
                     half, plans[1], plans_last_thread[1], output_c, input_c);
#pragma omp barrier
      run_r2c_stage2(false, thread_id, active_threads, number_of_full_blocks[2],
                     total_number_of_blocks[2], block_sizes[2], real_stride,
                     complex_stride, plans[2], plans_last_thread[2], grid_real,
                     grid_complex);
    }
  }
  if (!in_place)
    fftw_free(buffer);
}

/*******************************************************************************
 * \brief Acquire the plans for a thread-split single C2C 3D FFT.
 ******************************************************************************/
static void acquire_threaded_3d_c2c_1d(
    const bool direction, const int fft_size[3], const bool in_place,
    double complex *grid_in, double complex *grid_out, int block_sizes[3],
    fftw_plan *plans[3], fftw_plan *plans_last_thread[3],
    int number_of_full_blocks[3], int total_number_of_blocks[3]) {
  const int number_of_threads = fft_team_size();
  const int nyz = checked_int_prod2(fft_size[1], (int64_t)fft_size[2]);
  const int nxy = checked_int_prod2(fft_size[0], (int64_t)fft_size[1]);
  for (int stage = 0; stage < 3; stage++) {
    plans[stage] = NULL;
    plans_last_thread[stage] = NULL;
    const int extent = stage == 0 ? nyz : stage == 1 ? fft_size[0] : nxy;
    block_sizes[stage] = (extent + number_of_threads - 1) / number_of_threads;
    number_of_full_blocks[stage] = extent / block_sizes[stage];
    total_number_of_blocks[stage] =
        (extent + block_sizes[stage] - 1) / block_sizes[stage];
    const int tail = extent % block_sizes[stage];
    const bool needs_tail = tail != 0;

    fft_iodim dim[1];
    fft_iodim howmany[2];
    int rank = 1;
    int howmany_rank = 1;
    size_t step_bytes = 0;
    double complex *stage_in = grid_in;
    double complex *stage_out = grid_out;
    if (stage == 0) {
      dim[0] = (fft_iodim){.n = fft_size[0], .is = nyz, .os = nyz};
      howmany[0] = (fft_iodim){.n = block_sizes[0], .is = 1, .os = 1};
      if (total_number_of_blocks[0] > 1)
        step_bytes = (size_t)block_sizes[0] * sizeof(double complex);
    } else if (stage == 1) {
      dim[0] =
          (fft_iodim){.n = fft_size[1], .is = fft_size[2], .os = fft_size[2]};
      howmany[0] = (fft_iodim){.n = block_sizes[1], .is = nyz, .os = nyz};
      howmany[1] = (fft_iodim){.n = fft_size[2], .is = 1, .os = 1};
      howmany_rank = 2;
      stage_in = grid_out;
      stage_out = grid_in;
      if (total_number_of_blocks[1] > 1)
        step_bytes = (size_t)block_sizes[1] * (size_t)fft_size[1] *
                     (size_t)fft_size[2] * sizeof(double complex);
    } else {
      dim[0] = (fft_iodim){.n = fft_size[2], .is = 1, .os = 1};
      howmany[0] = (fft_iodim){
          .n = block_sizes[2], .is = fft_size[2], .os = fft_size[2]};
      if (total_number_of_blocks[2] > 1)
        step_bytes = (size_t)block_sizes[2] * (size_t)fft_size[2] *
                     sizeof(double complex);
    }

    const bool unaligned =
        !fft_ptrs_aligned(stage_in, stage_out, step_bytes, step_bytes);
    fft_key_t key;
    get_key_guru(direction, rank, dim, howmany_rank, howmany, 1, in_place, key);
    set_key_unaligned(key, unaligned);
    plans[stage] = get_guru_plan(key, stage_in, stage_out);
    if (needs_tail) {
      howmany[0].n = tail;
      get_key_guru(direction, rank, dim, howmany_rank, howmany, 1, in_place,
                   key);
      set_key_unaligned(key, unaligned);
      plans_last_thread[stage] = get_guru_plan(key, stage_in, stage_out);
    }
  }
}

/*******************************************************************************
 * \brief Register the thread-split 1D chain for a single C2C 3D FFT.
 ******************************************************************************/
static void register_threaded_3d_c2c_1d(const bool direction,
                                        const int fft_size[3],
                                        const bool in_place,
                                        double complex *grid_in,
                                        double complex *grid_out) {
  int block_sizes[3];
  int number_of_full_blocks[3];
  int total_number_of_blocks[3];
  fftw_plan *plans[3], *plans_last_thread[3];
  acquire_threaded_3d_c2c_1d(direction, fft_size, in_place, grid_in, grid_out,
                             block_sizes, plans, plans_last_thread,
                             number_of_full_blocks, total_number_of_blocks);
}

/*******************************************************************************
 * \brief Execute the thread-split 1D chain for a single C2C 3D FFT.
 ******************************************************************************/
static void execute_threaded_3d_c2c_1d(const bool direction,
                                       const int fft_size[3],
                                       const bool in_place,
                                       double complex *grid_in,
                                       double complex *grid_out) {
  int block_sizes[3];
  int number_of_full_blocks[3];
  int total_number_of_blocks[3];
  fftw_plan *plans[3], *plans_last_thread[3];
  acquire_threaded_3d_c2c_1d(direction, fft_size, in_place, grid_in, grid_out,
                             block_sizes, plans, plans_last_thread,
                             number_of_full_blocks, total_number_of_blocks);
#pragma omp parallel default(none)                                             \
    shared(number_of_full_blocks, total_number_of_blocks, plans,               \
               plans_last_thread, block_sizes, fft_size, grid_in, grid_out)
  {
    const int thread_id = omp_get_thread_num();
    const int active_threads = omp_get_num_threads();
    for (int block = thread_id; block < total_number_of_blocks[2];
         block += active_threads) {
      fftw_plan *p =
          (block < number_of_full_blocks[2]) ? plans[2] : plans_last_thread[2];
      const ptrdiff_t offset2 =
          (ptrdiff_t)block_sizes[2] * (ptrdiff_t)fft_size[2] * (ptrdiff_t)block;
      fftw_execute_dft(*p, grid_in + offset2, grid_out + offset2);
    }
#pragma omp barrier
    for (int block = thread_id; block < total_number_of_blocks[1];
         block += active_threads) {
      fftw_plan *p =
          (block < number_of_full_blocks[1]) ? plans[1] : plans_last_thread[1];
      const ptrdiff_t offset = (ptrdiff_t)block_sizes[1] *
                               (ptrdiff_t)fft_size[1] * (ptrdiff_t)fft_size[2] *
                               (ptrdiff_t)block;
      fftw_execute_dft(*p, grid_out + offset, grid_in + offset);
    }
#pragma omp barrier
    for (int block = thread_id; block < total_number_of_blocks[0];
         block += active_threads) {
      fftw_plan *p =
          (block < number_of_full_blocks[0]) ? plans[0] : plans_last_thread[0];
      const ptrdiff_t offset0 = (ptrdiff_t)block_sizes[0] * (ptrdiff_t)block;
      fftw_execute_dft(*p, grid_in + offset0, grid_out + offset0);
    }
  }
}

/*******************************************************************************
 * \brief Gather FFTW wisdom from all ranks in comm to rank 0 and export it.
 * \param wisdom_file Path to the FFTW wisdom file.
 * \param comm MPI communicator spanning ranks participating in finalization.
 ******************************************************************************/
static void merge_and_export_wisdom(const char *wisdom_file,
                                    const cp_mpi_comm_t comm) {
  const int nprocs = cp_mpi_comm_size(comm);
  const int my_rank = cp_mpi_comm_rank(comm);
  if (nprocs > 1) {
    char *local_str = NULL;
    int send_len = 0;
    if (my_rank != 0) {
      local_str = fftw_export_wisdom_to_string();
      if (local_str != NULL) {
        const size_t len = strlen(local_str);
        if (len < (size_t)INT_MAX) {
          send_len = (int)(len + 1);
        } else {
          fprintf(stderr,
                  "Exporting FFTW wisdom from rank %d skipped: wisdom string "
                  "exceeds INT_MAX.\n",
                  my_rank);
          fftw_free(local_str);
          local_str = NULL;
          send_len = 0;
        }
      }
    }

    int *const sendcounts = calloc((size_t)nprocs, sizeof(int));
    int *const recvcounts = calloc((size_t)nprocs, sizeof(int));
    int *const sdispls = calloc((size_t)nprocs, sizeof(int));
    int *const rdispls = calloc((size_t)nprocs, sizeof(int));
    cp_assert(sendcounts != NULL && recvcounts != NULL && sdispls != NULL &&
              rdispls != NULL);

    sendcounts[0] = send_len;
    cp_mpi_alltoall_int(sendcounts, 1, recvcounts, 1, comm);

    int do_gather = 1;
    char *recvbuf = NULL;
    if (my_rank == 0) {
      size_t total = 0;
      for (int r = 1; r < nprocs; r++) {
        if (recvcounts[r] > 0) {
          if (total > (size_t)INT_MAX - (size_t)recvcounts[r]) {
            fprintf(stderr,
                    "Merging FFTW wisdom skipped: total wisdom size exceeds "
                    "INT_MAX.\n");
            do_gather = 0;
            break;
          }
          rdispls[r] = (int)total;
          total += (size_t)recvcounts[r];
        }
      }
      if (do_gather && total > 0) {
        recvbuf = malloc(total);
        if (recvbuf == NULL) {
          fprintf(stderr,
                  "Merging FFTW wisdom skipped: memory allocation failed.\n");
          do_gather = 0;
        }
      }
    }

    cp_mpi_bcast_int(&do_gather, 1, 0, comm);

    if (do_gather) {
      char dummy = '\0';
      const void *const sendbuf = (local_str != NULL) ? local_str : &dummy;
      void *const rbuf = (recvbuf != NULL) ? recvbuf : &dummy;
      cp_mpi_alltoallv_byte(sendbuf, sendcounts, sdispls, rbuf, recvcounts,
                            rdispls, comm);
      if (my_rank == 0 && recvbuf != NULL) {
        int import_failures = 0;
        for (int r = 1; r < nprocs; r++) {
          if (recvcounts[r] > 0) {
            recvbuf[rdispls[r] + recvcounts[r] - 1] = '\0';
            if (fftw_import_wisdom_from_string(recvbuf + rdispls[r]) == 0) {
              import_failures++;
            }
          }
        }
        if (import_failures > 0) {
          fprintf(stderr, "Importing FFTW wisdom from %d MPI rank(s) failed.\n",
                  import_failures);
        }
      }
    }

    free(recvbuf);
    free(rdispls);
    free(sdispls);
    free(recvcounts);
    free(sendcounts);
    if (local_str != NULL) {
      fftw_free(local_str);
    }
  }

  if (my_rank == 0) {
    if (fftw_export_wisdom_to_filename(wisdom_file) == 0) {
      fprintf(stderr,
              "Exporting FFTW wisdom to '%s' failed! Maybe writing access is "
              "missing.\n",
              wisdom_file);
    }
  }
}

#endif

/*******************************************************************************
 * \\brief Initialize the FFT library (if not done externally).
 * \param fftw_planning_flag FFTW planning mode.
 * \param use_guru_interface Whether the FFTW Guru interface may be used.
 * \param wisdom_file Path to the FFTW wisdom file.
 * \author Frederick Stein
 ******************************************************************************/
int fft_fftw_init_lib(const fftw_plan_type fftw_planning_flag,
                      const bool use_guru_interface, const char *wisdom_file) {
#if defined(__FFTW3)
  cp_assert(omp_get_num_threads() == 1);
  if (is_initialized) {
    return 0;
  }
  number_of_caches =
      imax(1, omp_get_max_threads()); // NOLINT: per-thread caches
  caches =
      calloc((size_t)number_of_caches * FFTW_CACHE_SIZE, sizeof(cache_entry));
  cache_oldest_entries = calloc((size_t)number_of_caches, sizeof(int));
  cp_assert(caches != NULL && cache_oldest_entries != NULL);
  omp_init_nest_lock(&cache_lock);

  fftw_planning_mode = fftw_planning_flag;
  switch (fftw_planning_flag) {
  case FFT_ESTIMATE:
    fftw_planning_mode = FFTW_ESTIMATE;
    break;
  case FFT_MEASURE:
    fftw_planning_mode = FFTW_MEASURE;
    break;
  case FFT_PATIENT:
    fftw_planning_mode = FFTW_PATIENT;
    break;
  case FFT_EXHAUSTIVE:
    fftw_planning_mode = FFTW_EXHAUSTIVE;
    break;
  default:
    cp_assert(0 && "Unknown FFTW planning flag.");
  }

  // We need a threaded library!
  const int status = fftw_init_threads();
  if (status == 0)
    return 1;

  has_guru_interface = use_guru_interface;
  if (has_guru_interface) {
    has_guru_interface = is_guru_interface_available();
  }

  // Import wisdom after initializing the library to ensure correct threading
  // etc.
  if (wisdom_file != NULL && wisdom_file[0] != '\0') {
    const int status_wisdom = fftw_import_wisdom_from_filename(wisdom_file);
    if (status_wisdom == 0 && cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
      FILE *const f = fopen(wisdom_file, "r");
      if (f != NULL) {
        (void)fclose(f);
        fprintf(stderr,
                "Importing FFTW wisdom from '%s' failed! The file may be "
                "corrupted or incompatible.\n",
                wisdom_file);
      }
    }
  }

  is_initialized = true;
  return 0;
#else
  cp_assert(false && "The grid library was not compiled with FFTW support.");
  (void)fftw_planning_flag;
  (void)use_guru_interface;
  (void)wisdom_file;
  return 0;
#endif
}

/*******************************************************************************
 * \brief Finalize the FFT library (if not done externally).
 * \param wisdom_file Path to the FFTW wisdom file.
 * \param comm MPI communicator spanning ranks participating in finalization.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_finalize_lib(const char *wisdom_file, const cp_mpi_comm_t comm) {
#if defined(__FFTW3)
  cp_assert(omp_get_num_threads() == 1);
  if (!is_initialized) {
    return;
  }
  for (int t = 0; t < number_of_caches; t++) {
    cache_entry *cache = &caches[t * FFTW_CACHE_SIZE];
    for (int i = 0; i < FFTW_CACHE_SIZE; i++) {
      if (cache[i].plan != NULL) {
        fftw_destroy_plan(*cache[i].plan);
        free(cache[i].plan);
      }
    }
  }
  free(caches);
  caches = NULL;
  free(cache_oldest_entries);
  cache_oldest_entries = NULL;
  number_of_caches = 0;
  omp_destroy_nest_lock(&cache_lock);
  // Export wisdom before finalizing the library to ensure storing the correct
  // threading etc.
  if (wisdom_file != NULL && wisdom_file[0] != '\0') {
    merge_and_export_wisdom(wisdom_file, comm);
  }
  is_initialized = false;
  fftw_planning_mode = -1;
  fftw_cleanup_threads();
#else
  cp_assert(false && "The grid library was not compiled with FFTW support.");
  (void)wisdom_file;
  (void)comm;
#endif
}

/*******************************************************************************
 * \brief Whether a distributed FFT implementation is available.
 * \author Frederick Stein
 ******************************************************************************/
bool fft_fftw_lib_has_guru_interface() { return has_guru_interface; }

/*******************************************************************************
 * \brief Whether the FFTW library can export and import wisdom. The FFTW
 *        interface of MKL has these functions, but they export nothing.
 ******************************************************************************/
bool fft_fftw_lib_has_wisdom() {
#if defined(__FFTW3)
  char *const wisdom = fftw_export_wisdom_to_string();
  const bool has_wisdom = (wisdom != NULL);
  free(wisdom);
  return has_wisdom;
#else
  return false;
#endif
}

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_allocate_double(const int length, double **buffer) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  cp_assert(buffer != NULL);
  cp_assert(*buffer == NULL);
  *buffer = fftw_alloc_real(imax(1, length));
#else
  (void)length;
  (void)buffer;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_allocate_complex(const int length, double complex **buffer) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  cp_assert(buffer != NULL);
  cp_assert(*buffer == NULL);
  *buffer = fftw_alloc_complex(imax(1, length));
#else
  (void)length;
  (void)buffer;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Free buffer of type double.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_free_double(double *buffer) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  fftw_free(buffer);
#else
  (void)buffer;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Free buffer of type double complex.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_free_complex(double complex *buffer) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  fftw_free(buffer);
#else
  (void)buffer;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

#if defined(__FFTW3)

/*******************************************************************************
 * \brief Create plan of a local C2C 1D/2D/3D FFT.
 * \param key Encoded FFT key.
 * \param grid_in Input grid buffer (may be NULL).
 * \param grid_out Output grid buffer (may be NULL).
 * \author Frederick Stein
 ******************************************************************************/
static fftw_plan *create_nd_plan(const fft_key_t key, double complex *grid_in,
                                 double complex *grid_out) {
  omp_set_nest_lock(&cache_lock);
  fftw_plan *cached_plan = lookup_plan_from_cache(key);
  if (cached_plan != NULL) {
    omp_unset_nest_lock(&cache_lock);
    return cached_plan;
  }
  int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
  bool direction, inplace;
  int fft_size[3], inembed[3], onembed[3];
  fetch_data_from_key_nd(key, &rank, fft_size, &number_of_ffts,
                         &number_of_threads, &direction, &inplace, inembed,
                         onembed, &idist, &odist, &istride, &ostride);
  cp_assert(rank >= 1 && rank <= 3);
  fftw_plan_with_nthreads(number_of_threads);
  if (inplace) {
    cp_assert(istride == ostride);
    cp_assert(idist == odist);
  }
  if (grid_in != NULL && grid_out != NULL) {
    cp_assert((grid_in == grid_out) == inplace);
  }
  const unsigned flags = (unsigned)fftw_planning_mode |
                         (is_key_unaligned(key) ? FFTW_UNALIGNED : 0U);
  double complex *plan_in = NULL, *plan_out = NULL;
  const bool use_caller =
      can_plan_with_caller_buffers(key, grid_in, grid_out, inplace);
  if (use_caller) {
    plan_in = grid_in;
    plan_out = grid_out;
  } else {
    alloc_c2c_plan_buffers(key, inplace, &plan_in, &plan_out);
  }
  fftw_plan created =
      fftw_plan_many_dft(rank, fft_size, number_of_ffts, plan_in, inembed,
                         istride, idist, plan_out, onembed, ostride, odist,
                         direction ? FFTW_FORWARD : FFTW_BACKWARD, flags);
  if (!use_caller) {
    fftw_free(plan_in);
    if (!inplace)
      fftw_free(plan_out);
  }
  fftw_plan *plan = finalize_cached_plan(key, created);
  omp_unset_nest_lock(&cache_lock);
  return plan;
}

/*******************************************************************************
 * \brief Create plan of a local R2C/C2R 1D/2D/3D FFT.
 * \param key Encoded FFT key.
 * \param grid_in Input grid buffer (may be NULL).
 * \param grid_out Output grid buffer (may be NULL).
 * \author Frederick Stein
 ******************************************************************************/
static fftw_plan *create_nd_plan_r2c(const fft_key_t key, void *grid_in,
                                     void *grid_out) {
  omp_set_nest_lock(&cache_lock);
  fftw_plan *cached_plan = lookup_plan_from_cache(key);
  if (cached_plan != NULL) {
    omp_unset_nest_lock(&cache_lock);
    return cached_plan;
  }
  int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
  bool direction, inplace;
  int fft_size[3], inembed[3], onembed[3];
  fetch_data_from_key_nd(key, &rank, fft_size, &number_of_ffts,
                         &number_of_threads, &direction, &inplace, inembed,
                         onembed, &idist, &odist, &istride, &ostride);
  cp_assert(rank >= 1 && rank <= 3);
  fftw_plan_with_nthreads(number_of_threads);
  if (inplace) {
    if (istride == 1) {
      if (direction) {
        cp_assert(idist == 2 * odist);
      } else {
        cp_assert(odist == 2 * idist);
      }
    }
    cp_assert(istride == ostride);
  }
  if (grid_in != NULL && grid_out != NULL) {
    cp_assert((grid_in == grid_out) == inplace);
  }
  const unsigned flags = (unsigned)fftw_planning_mode |
                         (is_key_unaligned(key) ? FFTW_UNALIGNED : 0U);
  void *plan_in = NULL, *plan_out = NULL;
  double *alloc1 = NULL;
  double complex *alloc2 = NULL;
  const bool use_caller =
      can_plan_with_caller_buffers(key, grid_in, grid_out, inplace);
  if (use_caller) {
    plan_in = grid_in;
    plan_out = grid_out;
  } else {
    alloc_r2c_plan_buffers(key, direction, inplace, &plan_in, &plan_out,
                           &alloc1, &alloc2);
  }
  fftw_plan created = NULL;
  if (direction) {
    created = fftw_plan_many_dft_r2c(
        rank, fft_size, number_of_ffts, (double *)plan_in, inembed, istride,
        idist, (double complex *)plan_out, onembed, ostride, odist, flags);
  } else {
    created = fftw_plan_many_dft_c2r(
        rank, fft_size, number_of_ffts, (double complex *)plan_in, inembed,
        istride, idist, (double *)plan_out, onembed, ostride, odist, flags);
  }
  if (!use_caller) {
    if (alloc2 != NULL)
      fftw_free(alloc2);
    if (alloc1 != NULL)
      fftw_free(alloc1);
  }
  fftw_plan *plan = finalize_cached_plan(key, created);
  omp_unset_nest_lock(&cache_lock);
  return plan;
}

/*******************************************************************************
 * \brief Create plan of a local C2C Guru FFT.
 * \param key Encoded FFT key.
 * \param grid_in Input grid buffer (may be NULL).
 * \param grid_out Output grid buffer (may be NULL).
 * \author Frederick Stein
 ******************************************************************************/
static fftw_plan *create_guru_plan(const fft_key_t key, double complex *grid_in,
                                   double complex *grid_out) {
  cp_assert(has_guru_interface);
  omp_set_nest_lock(&cache_lock);
  fftw_plan *cached_plan = lookup_plan_from_cache(key);
  if (cached_plan != NULL) {
    omp_unset_nest_lock(&cache_lock);
    return cached_plan;
  }
  bool direction, inplace;
  int rank, howmany_rank, number_of_threads;
  fft_iodim dims[3], howmany_dims[3];
  fetch_data_from_key_guru(key, &direction, &rank, dims, &howmany_rank,
                           howmany_dims, &number_of_threads, &inplace);

  fftw_plan_with_nthreads(number_of_threads);
  if (inplace) {
    for (int r = 0; r < rank; r++)
      cp_assert(dims[r].is == dims[r].os);
    for (int r = 0; r < howmany_rank; r++)
      cp_assert(howmany_dims[r].is == howmany_dims[r].os);
  }
  if (grid_in != NULL && grid_out != NULL) {
    cp_assert((grid_in == grid_out) == inplace);
  }
  const unsigned flags = (unsigned)fftw_planning_mode |
                         (is_key_unaligned(key) ? FFTW_UNALIGNED : 0U);
  double complex *plan_in = NULL, *plan_out = NULL;
  const bool use_caller =
      can_plan_with_caller_buffers(key, grid_in, grid_out, inplace);
  if (use_caller) {
    plan_in = grid_in;
    plan_out = grid_out;
  } else {
    alloc_c2c_plan_buffers(key, inplace, &plan_in, &plan_out);
  }
  fftw_plan created = fftw_plan_guru_dft(
      rank, dims, howmany_rank, howmany_dims, plan_in, plan_out,
      direction ? FFTW_FORWARD : FFTW_BACKWARD, flags);
  if (!use_caller) {
    fftw_free(plan_in);
    if (!inplace)
      fftw_free(plan_out);
  }
  fftw_plan *plan = finalize_cached_plan(key, created);
  omp_unset_nest_lock(&cache_lock);
  return plan;
}

/*******************************************************************************
 * \brief Create plan of a local R2C/C2R Guru FFT.
 * \param key Encoded FFT key.
 * \param grid_in Input grid buffer (may be NULL).
 * \param grid_out Output grid buffer (may be NULL).
 * \author Frederick Stein
 ******************************************************************************/
static fftw_plan *create_guru_plan_r2c(const fft_key_t key, void *grid_in,
                                       void *grid_out) {
  cp_assert(has_guru_interface);
  omp_set_nest_lock(&cache_lock);
  fftw_plan *cached_plan = lookup_plan_from_cache(key);
  if (cached_plan != NULL) {
    omp_unset_nest_lock(&cache_lock);
    return cached_plan;
  }
  bool direction, inplace;
  int rank, howmany_rank, number_of_threads;
  fft_iodim dims[3], howmany_dims[3];
  fetch_data_from_key_guru(key, &direction, &rank, dims, &howmany_rank,
                           howmany_dims, &number_of_threads, &inplace);

  fftw_plan_with_nthreads(number_of_threads);
  if (inplace) {
    if (direction) {
      for (int r = 0; r < rank; r++)
        cp_assert(dims[r].is == 2 * dims[r].os ||
                  (dims[r].is == 1 && dims[r].os == 1));
      for (int r = 0; r < howmany_rank; r++)
        cp_assert(howmany_dims[r].is == 2 * howmany_dims[r].os);
    } else {
      for (int r = 0; r < rank; r++)
        cp_assert(2 * dims[r].is == dims[r].os ||
                  (dims[r].is == 1 && dims[r].os == 1));
      for (int r = 0; r < howmany_rank; r++)
        cp_assert(2 * howmany_dims[r].is == howmany_dims[r].os);
    }
  }
  if (grid_in != NULL && grid_out != NULL) {
    cp_assert((grid_in == grid_out) == inplace);
  }
  const unsigned flags = (unsigned)fftw_planning_mode |
                         (is_key_unaligned(key) ? FFTW_UNALIGNED : 0U);
  void *plan_in = NULL, *plan_out = NULL;
  double *alloc1 = NULL;
  double complex *alloc2 = NULL;
  const bool use_caller =
      can_plan_with_caller_buffers(key, grid_in, grid_out, inplace);
  if (use_caller) {
    plan_in = grid_in;
    plan_out = grid_out;
  } else {
    alloc_r2c_plan_buffers(key, direction, inplace, &plan_in, &plan_out,
                           &alloc1, &alloc2);
  }
  fftw_plan created = NULL;
  if (direction) {
    created = fftw_plan_guru_dft_r2c(rank, dims, howmany_rank, howmany_dims,
                                     (double *)plan_in,
                                     (double complex *)plan_out, flags);
  } else {
    created = fftw_plan_guru_dft_c2r(rank, dims, howmany_rank, howmany_dims,
                                     (double complex *)plan_in,
                                     (double *)plan_out, flags);
  }
  if (!use_caller) {
    if (alloc2 != NULL)
      fftw_free(alloc2);
    if (alloc1 != NULL)
      fftw_free(alloc1);
  }
  fftw_plan *plan = finalize_cached_plan(key, created);
  omp_unset_nest_lock(&cache_lock);
  return plan;
}

/*******************************************************************************
 * \brief Acquire full and optional tail plans for a local 1D batched FFT.
 ******************************************************************************/
static void
acquire_1d_plans(const bool is_r2c, const bool direction, const int fft_size,
                 const int number_of_ffts, const bool transpose_in,
                 const bool transpose_out, const int leading_dimension_in,
                 const int leading_dimension_out, const bool in_place,
                 const bool use_blocked, void *grid_in, void *grid_out,
                 int *full_blocks_out, int *total_blocks_out,
                 ptrdiff_t *offset_in_out, ptrdiff_t *offset_out_out,
                 fftw_plan **plan_out, fftw_plan **plan_tail_out) {
  const int number_of_threads = fft_team_size();
  const size_t in_elem =
      (is_r2c && direction) ? sizeof(double) : sizeof(double complex);
  const size_t out_elem =
      (is_r2c && !direction) ? sizeof(double) : sizeof(double complex);
  fftw_plan *plan = NULL, *plan_tail = NULL;
  int full_blocks = 0, total_blocks = 0;
  ptrdiff_t offset_in = 0, offset_out = 0;
  fft_key_t key;
  if (use_blocked) {
    const int block_size =
        (number_of_ffts + number_of_threads - 1) / number_of_threads;
    full_blocks = number_of_ffts / block_size;
    const int tail = number_of_ffts % block_size;
    total_blocks = full_blocks + (tail != 0);
    offset_in = transpose_in
                    ? (ptrdiff_t)block_size
                    : (ptrdiff_t)block_size * (ptrdiff_t)leading_dimension_in;
    offset_out = transpose_out
                     ? (ptrdiff_t)block_size
                     : (ptrdiff_t)block_size * (ptrdiff_t)leading_dimension_out;
    const size_t step_in = (total_blocks > 1) ? (size_t)offset_in * in_elem : 0;
    const size_t step_out =
        (total_blocks > 1) ? (size_t)offset_out * out_elem : 0;
    const bool unaligned =
        !fft_ptrs_aligned(grid_in, grid_out, step_in, step_out);
    if (is_r2c) {
      get_key_1d_r2c(direction, fft_size, block_size, transpose_in,
                     transpose_out, leading_dimension_in, leading_dimension_out,
                     1, in_place, key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan_r2c(key, grid_in, grid_out);
      if (tail != 0) {
        get_key_1d_r2c(direction, fft_size, tail, transpose_in, transpose_out,
                       leading_dimension_in, leading_dimension_out, 1, in_place,
                       key);
        set_key_unaligned(key, unaligned);
        plan_tail = get_nd_plan_r2c(key, grid_in, grid_out);
      }
    } else {
      get_key_1d(direction, fft_size, block_size, transpose_in, transpose_out,
                 leading_dimension_in, leading_dimension_out, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan(key, (double complex *)grid_in,
                         (double complex *)grid_out);
      if (tail != 0) {
        get_key_1d(direction, fft_size, tail, transpose_in, transpose_out,
                   leading_dimension_in, leading_dimension_out, 1, in_place,
                   key);
        set_key_unaligned(key, unaligned);
        plan_tail = get_nd_plan(key, (double complex *)grid_in,
                                (double complex *)grid_out);
      }
    }
  } else {
    const bool unaligned = !fft_ptrs_aligned(grid_in, grid_out, 0, 0);
    if (is_r2c) {
      get_key_1d_r2c(direction, fft_size, number_of_ffts, transpose_in,
                     transpose_out, leading_dimension_in, leading_dimension_out,
                     number_of_threads, in_place, key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan_r2c(key, grid_in, grid_out);
    } else {
      get_key_1d(direction, fft_size, number_of_ffts, transpose_in,
                 transpose_out, leading_dimension_in, leading_dimension_out,
                 number_of_threads, in_place, key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan(key, (double complex *)grid_in,
                         (double complex *)grid_out);
    }
  }
  if (full_blocks_out != NULL)
    *full_blocks_out = full_blocks;
  if (total_blocks_out != NULL)
    *total_blocks_out = total_blocks;
  if (offset_in_out != NULL)
    *offset_in_out = offset_in;
  if (offset_out_out != NULL)
    *offset_out_out = offset_out;
  if (plan_out != NULL)
    *plan_out = plan;
  if (plan_tail_out != NULL)
    *plan_tail_out = plan_tail;
}

/*******************************************************************************
 * \brief Acquire full and optional tail plans for a local 2D batched FFT.
 ******************************************************************************/
static void acquire_2d_plans(const bool is_r2c, const bool direction,
                             const int fft_size[2], const int number_of_ffts,
                             const bool transpose_in, const bool transpose_out,
                             const bool in_place, const bool use_blocked,
                             void *grid_in, void *grid_out,
                             int *full_blocks_out, int *total_blocks_out,
                             ptrdiff_t *offset_in_out,
                             ptrdiff_t *offset_out_out, fftw_plan **plan_out,
                             fftw_plan **plan_tail_out) {
  const int number_of_threads = fft_team_size();
  const int full_slice = checked_int_prod2(fft_size[0], (int64_t)fft_size[1]);
  const int64_t half = (int64_t)(fft_size[1] / 2) + 1;
  const int complex_slice = checked_int_prod2(fft_size[0], half);
  const int real_slice = checked_int_prod2(
      fft_size[0], in_place ? 2 * half : (int64_t)fft_size[1]);
  const int in_slice = !is_r2c     ? full_slice
                       : direction ? real_slice
                                   : complex_slice;
  const int out_slice = !is_r2c     ? full_slice
                        : direction ? complex_slice
                                    : real_slice;
  const int ld_in = transpose_in ? number_of_ffts : in_slice;
  const int ld_out = transpose_out ? number_of_ffts : out_slice;
  const size_t in_elem =
      (is_r2c && direction) ? sizeof(double) : sizeof(double complex);
  const size_t out_elem =
      (is_r2c && !direction) ? sizeof(double) : sizeof(double complex);
  fftw_plan *plan = NULL, *plan_tail = NULL;
  int full_blocks = 0, total_blocks = 0;
  ptrdiff_t offset_in = 0, offset_out = 0;
  fft_key_t key;
  if (use_blocked) {
    const int block_size =
        (number_of_ffts + number_of_threads - 1) / number_of_threads;
    full_blocks = number_of_ffts / block_size;
    const int tail = number_of_ffts % block_size;
    total_blocks = full_blocks + (tail != 0);
    offset_in = transpose_in ? (ptrdiff_t)block_size
                             : (ptrdiff_t)block_size * (ptrdiff_t)in_slice;
    offset_out = transpose_out ? (ptrdiff_t)block_size
                               : (ptrdiff_t)block_size * (ptrdiff_t)out_slice;
    const size_t step_in = (total_blocks > 1) ? (size_t)offset_in * in_elem : 0;
    const size_t step_out =
        (total_blocks > 1) ? (size_t)offset_out * out_elem : 0;
    const bool unaligned =
        !fft_ptrs_aligned(grid_in, grid_out, step_in, step_out);
    if (is_r2c) {
      get_key_2d_r2c(direction, fft_size, block_size, transpose_in,
                     transpose_out, ld_in, ld_out, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan_r2c(key, grid_in, grid_out);
      if (tail != 0) {
        get_key_2d_r2c(direction, fft_size, tail, transpose_in, transpose_out,
                       ld_in, ld_out, 1, in_place, key);
        set_key_unaligned(key, unaligned);
        plan_tail = get_nd_plan_r2c(key, grid_in, grid_out);
      }
    } else {
      get_key_2d(direction, fft_size, block_size, transpose_in, transpose_out,
                 ld_in, ld_out, 1, in_place, key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan(key, (double complex *)grid_in,
                         (double complex *)grid_out);
      if (tail != 0) {
        get_key_2d(direction, fft_size, tail, transpose_in, transpose_out,
                   ld_in, ld_out, 1, in_place, key);
        set_key_unaligned(key, unaligned);
        plan_tail = get_nd_plan(key, (double complex *)grid_in,
                                (double complex *)grid_out);
      }
    }
  } else {
    const bool unaligned = !fft_ptrs_aligned(grid_in, grid_out, 0, 0);
    if (is_r2c) {
      get_key_2d_r2c(direction, fft_size, number_of_ffts, transpose_in,
                     transpose_out, ld_in, ld_out, number_of_threads, in_place,
                     key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan_r2c(key, grid_in, grid_out);
    } else {
      get_key_2d(direction, fft_size, number_of_ffts, transpose_in,
                 transpose_out, ld_in, ld_out, number_of_threads, in_place,
                 key);
      set_key_unaligned(key, unaligned);
      plan = get_nd_plan(key, (double complex *)grid_in,
                         (double complex *)grid_out);
    }
  }
  if (full_blocks_out != NULL)
    *full_blocks_out = full_blocks;
  if (total_blocks_out != NULL)
    *total_blocks_out = total_blocks;
  if (offset_in_out != NULL)
    *offset_in_out = offset_in;
  if (offset_out_out != NULL)
    *offset_out_out = offset_out;
  if (plan_out != NULL)
    *plan_out = plan;
  if (plan_tail_out != NULL)
    *plan_tail_out = plan_tail;
}
#endif

/*******************************************************************************
 * \brief Performs a local C2C 1D FFT.
 * \param direction FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_1d_local(
    const bool direction, const int fft_size, const int number_of_ffts,
    const bool transpose_in, const bool transpose_out,
    const int leading_dimension_in, const int leading_dimension_out,
    double complex *grid_in, double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == grid_out;
  const bool use_blocked = (fftw_planning_mode == FFTW_ESTIMATE);
  acquire_1d_plans(false, direction, fft_size, number_of_ffts, transpose_in,
                   transpose_out, leading_dimension_in, leading_dimension_out,
                   in_place, use_blocked, grid_in, grid_out, NULL, NULL, NULL,
                   NULL, NULL, NULL);
#else
  (void)direction;
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local forward R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_1d_r2c_local(const int fft_size,
                                    const int number_of_ffts,
                                    const bool transpose_in,
                                    const bool transpose_out,
                                    const int leading_dimension_in,
                                    const int leading_dimension_out,
                                    double *grid_in, double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == (double *)grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  acquire_1d_plans(true, true, fft_size, number_of_ffts, transpose_in,
                   transpose_out, leading_dimension_in, leading_dimension_out,
                   in_place, use_blocked, grid_in, grid_out, NULL, NULL, NULL,
                   NULL, NULL, NULL);
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local backwards C2R 1D FFT
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_1d_c2r_local(const int fft_size,
                                    const int number_of_ffts,
                                    const bool transpose_in,
                                    const bool transpose_out,
                                    const int leading_dimension_in,
                                    const int leading_dimension_out,
                                    double complex *grid_in, double *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size == 0 || number_of_ffts == 0)
    return;
  const bool in_place = (double *)grid_in == grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  acquire_1d_plans(true, false, fft_size, number_of_ffts, transpose_in,
                   transpose_out, leading_dimension_in, leading_dimension_out,
                   in_place, use_blocked, grid_in, grid_out, NULL, NULL, NULL,
                   NULL, NULL, NULL);
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local C2C 2D FFT
 * \param direction FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_2d_local(const bool direction, const int fft_size[2],
                                const int number_of_ffts,
                                const bool transpose_in,
                                const bool transpose_out,
                                double complex *grid_in,
                                double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == grid_out;
  const bool use_blocked = (fftw_planning_mode == FFTW_ESTIMATE);
  acquire_2d_plans(false, direction, fft_size, number_of_ffts, transpose_in,
                   transpose_out, in_place, use_blocked, grid_in, grid_out,
                   NULL, NULL, NULL, NULL, NULL, NULL);
#else
  (void)direction;
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local forward R2C 2D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_2d_r2c_local(const int fft_size[2],
                                    const int number_of_ffts,
                                    const bool transpose_in,
                                    const bool transpose_out, double *grid_in,
                                    double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == (double *)grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  acquire_2d_plans(true, true, fft_size, number_of_ffts, transpose_in,
                   transpose_out, in_place, use_blocked, grid_in, grid_out,
                   NULL, NULL, NULL, NULL, NULL, NULL);
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local backwards C2R 2D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_2d_c2r_local(const int fft_size[2],
                                    const int number_of_ffts,
                                    const bool transpose_in,
                                    const bool transpose_out,
                                    double complex *grid_in, double *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || number_of_ffts == 0)
    return;
  const bool in_place = (double *)grid_in == grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  acquire_2d_plans(true, false, fft_size, number_of_ffts, transpose_in,
                   transpose_out, in_place, use_blocked, grid_in, grid_out,
                   NULL, NULL, NULL, NULL, NULL, NULL);
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local C2C 3D FFT.
 * \param direction FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_3d_local(const bool direction, const int fft_size[3],
                                const int number_of_ffts,
                                const bool transpose_in,
                                const bool transpose_out,
                                double complex *grid_in,
                                double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || fft_size[2] == 0 ||
      number_of_ffts == 0)
    return;
  const bool in_place = grid_in == grid_out;
  if (number_of_ffts > 1 &&
      use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    acquire_threaded_3d_plans(false, direction, fft_size, number_of_ffts,
                              in_place, grid_in, grid_out, NULL, NULL, NULL,
                              NULL, NULL);
  } else if (number_of_ffts == 1 &&
             use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    register_threaded_3d_c2c_1d(direction, fft_size, in_place, grid_in,
                                grid_out);
  } else {
    fft_key_t key;
    get_key_3d(direction, fft_size, number_of_ffts, transpose_in, transpose_out,
               fft_team_size(), in_place, key);
    set_key_unaligned(key, !fft_ptrs_aligned(grid_in, grid_out, 0, 0));
    (void)get_nd_plan(key, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local forward R2C 3D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_3d_r2c_local(const int fft_size[3],
                                    const int number_of_ffts,
                                    const bool transpose_in,
                                    const bool transpose_out, double *grid_in,
                                    double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || fft_size[2] == 0 ||
      number_of_ffts == 0)
    return;
  const bool in_place = grid_in == (double *)grid_out;
  if (number_of_ffts > 1 &&
      use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    acquire_threaded_3d_plans(true, true, fft_size, number_of_ffts, in_place,
                              grid_in, grid_out, NULL, NULL, NULL, NULL, NULL);
  } else if (number_of_ffts == 1 &&
             use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    register_threaded_3d_r2c_1d(true, fft_size, in_place, grid_in, grid_out);
  } else {
    fft_key_t key;
    get_key_3d_r2c(true, fft_size, number_of_ffts, transpose_in, transpose_out,
                   fft_team_size(), in_place, key);
    set_key_unaligned(key, !fft_ptrs_aligned(grid_in, grid_out, 0, 0));
    (void)get_nd_plan_r2c(key, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local backwards R2C 3D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_register_3d_c2r_local(const int fft_size[3],
                                    const int number_of_ffts,
                                    const bool transpose_in,
                                    const bool transpose_out,
                                    double complex *grid_in, double *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || fft_size[2] == 0 ||
      number_of_ffts == 0)
    return;
  const bool in_place = (double *)grid_in == grid_out;
  if (number_of_ffts > 1 &&
      use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    acquire_threaded_3d_plans(true, false, fft_size, number_of_ffts, in_place,
                              grid_in, grid_out, NULL, NULL, NULL, NULL, NULL);
  } else if (number_of_ffts == 1 &&
             use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    register_threaded_3d_r2c_1d(false, fft_size, in_place, grid_out, grid_in);
  } else {
    fft_key_t key;
    get_key_3d_r2c(false, fft_size, number_of_ffts, transpose_in, transpose_out,
                   fft_team_size(), in_place, key);
    set_key_unaligned(key, !fft_ptrs_aligned(grid_in, grid_out, 0, 0));
    (void)get_nd_plan_r2c(key, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local forward C2C 1D FFT.
 * \param direction FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_1d_local(const bool direction, const int fft_size,
                       const int number_of_ffts, const bool transpose_in,
                       const bool transpose_out, const int leading_dimension_in,
                       const int leading_dimension_out, double complex *grid_in,
                       double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == grid_out;
  const int number_of_threads = fft_team_size();
  const bool use_blocked =
      (number_of_threads == 1 && fftw_planning_mode == FFTW_ESTIMATE);
  int number_of_full_blocks, total_number_of_blocks;
  ptrdiff_t offset_in, offset_out;
  fftw_plan *plan = NULL, *plan_last_thread = NULL;
  acquire_1d_plans(false, direction, fft_size, number_of_ffts, transpose_in,
                   transpose_out, leading_dimension_in, leading_dimension_out,
                   in_place, use_blocked, grid_in, grid_out,
                   &number_of_full_blocks, &total_number_of_blocks, &offset_in,
                   &offset_out, &plan, &plan_last_thread);
  if (use_blocked) {
    // Called from inside an OpenMP region: use the original batched strategy.
#pragma omp parallel num_threads(number_of_threads) default(none)              \
    shared(number_of_full_blocks, plan, grid_in, grid_out, offset_in,          \
               offset_out, plan_last_thread, total_number_of_blocks)
    {
      const int thread_id = omp_get_thread_num();
      const int active_threads = omp_get_num_threads();
      for (int block = thread_id; block < total_number_of_blocks;
           block += active_threads) {
        fftw_plan *p =
            (block < number_of_full_blocks) ? plan : plan_last_thread;
        fftw_execute_dft(*p, grid_in + (ptrdiff_t)block * offset_in,
                         grid_out + (ptrdiff_t)block * offset_out);
      }
    }
  } else {
    fftw_execute_dft(*plan, grid_in, grid_out);
  }
#else
  (void)direction;
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local forward R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_1d_r2c_local(const int fft_size, const int number_of_ffts,
                           const bool transpose_in, const bool transpose_out,
                           const int leading_dimension_in,
                           const int leading_dimension_out, double *grid_in,
                           double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == (double *)grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  int number_of_full_blocks, total_number_of_blocks;
  ptrdiff_t offset_in, offset_out;
  fftw_plan *plan = NULL, *plan_last_thread = NULL;
  acquire_1d_plans(true, true, fft_size, number_of_ffts, transpose_in,
                   transpose_out, leading_dimension_in, leading_dimension_out,
                   in_place, use_blocked, grid_in, grid_out,
                   &number_of_full_blocks, &total_number_of_blocks, &offset_in,
                   &offset_out, &plan, &plan_last_thread);
  if (use_blocked) {
#pragma omp parallel default(none)                                             \
    shared(number_of_full_blocks, plan, grid_in, grid_out, offset_in,          \
               offset_out, plan_last_thread, total_number_of_blocks)
    {
      const int thread_id = omp_get_thread_num();
      const int active_threads = omp_get_num_threads();
      for (int block = thread_id; block < total_number_of_blocks;
           block += active_threads) {
        fftw_plan *p =
            (block < number_of_full_blocks) ? plan : plan_last_thread;
        fftw_execute_dft_r2c(*p, grid_in + (ptrdiff_t)block * offset_in,
                             grid_out + (ptrdiff_t)block * offset_out);
      }
    }
  } else {
    cp_assert(plan != NULL);
    fftw_execute_dft_r2c(*plan, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local backwards C2R 1D FFT
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_1d_c2r_local(const int fft_size, const int number_of_ffts,
                           const bool transpose_in, const bool transpose_out,
                           const int leading_dimension_in,
                           const int leading_dimension_out,
                           double complex *grid_in, double *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size == 0 || number_of_ffts == 0)
    return;
  const bool in_place = (double *)grid_in == grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  int number_of_full_blocks, total_number_of_blocks;
  ptrdiff_t offset_in, offset_out;
  fftw_plan *plan = NULL, *plan_last_thread = NULL;
  acquire_1d_plans(true, false, fft_size, number_of_ffts, transpose_in,
                   transpose_out, leading_dimension_in, leading_dimension_out,
                   in_place, use_blocked, grid_in, grid_out,
                   &number_of_full_blocks, &total_number_of_blocks, &offset_in,
                   &offset_out, &plan, &plan_last_thread);
  if (use_blocked) {
#pragma omp parallel default(none)                                             \
    shared(number_of_full_blocks, plan, grid_in, grid_out, offset_in,          \
               offset_out, plan_last_thread, total_number_of_blocks)
    {
      const int thread_id = omp_get_thread_num();
      const int active_threads = omp_get_num_threads();
      for (int block = thread_id; block < total_number_of_blocks;
           block += active_threads) {
        fftw_plan *p =
            (block < number_of_full_blocks) ? plan : plan_last_thread;
        fftw_execute_dft_c2r(*p, grid_in + (ptrdiff_t)block * offset_in,
                             grid_out + (ptrdiff_t)block * offset_out);
      }
    }
  } else {
    cp_assert(plan != NULL);
    fftw_execute_dft_c2r(*plan, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local C2C 2D FFT
 * \param direction FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_2d_local(const bool direction, const int fft_size[2],
                       const int number_of_ffts, const bool transpose_in,
                       const bool transpose_out, double complex *grid_in,
                       double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == grid_out;
  const bool use_blocked = (fftw_planning_mode == FFTW_ESTIMATE);
  int number_of_full_blocks, total_number_of_blocks;
  ptrdiff_t offset_in, offset_out;
  fftw_plan *plan = NULL, *plan_last_thread = NULL;
  acquire_2d_plans(false, direction, fft_size, number_of_ffts, transpose_in,
                   transpose_out, in_place, use_blocked, grid_in, grid_out,
                   &number_of_full_blocks, &total_number_of_blocks, &offset_in,
                   &offset_out, &plan, &plan_last_thread);
  if (use_blocked) {
#pragma omp parallel default(none)                                             \
    shared(number_of_full_blocks, plan, grid_in, grid_out, offset_in,          \
               offset_out, plan_last_thread, total_number_of_blocks)
    {
      const int thread_id = omp_get_thread_num();
      const int active_threads = omp_get_num_threads();
      for (int block = thread_id; block < total_number_of_blocks;
           block += active_threads) {
        fftw_plan *p =
            (block < number_of_full_blocks) ? plan : plan_last_thread;
        fftw_execute_dft(*p, grid_in + (ptrdiff_t)block * offset_in,
                         grid_out + (ptrdiff_t)block * offset_out);
      }
    }
  } else {
    fftw_execute_dft(*plan, grid_in, grid_out);
  }
#else
  (void)direction;
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local forward R2C 2D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_2d_r2c_local(const int fft_size[2], const int number_of_ffts,
                           const bool transpose_in, const bool transpose_out,
                           double *grid_in, double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || number_of_ffts == 0)
    return;
  const bool in_place = grid_in == (double *)grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  int number_of_full_blocks, total_number_of_blocks;
  ptrdiff_t offset_in, offset_out;
  fftw_plan *plan = NULL, *plan_last_thread = NULL;
  acquire_2d_plans(true, true, fft_size, number_of_ffts, transpose_in,
                   transpose_out, in_place, use_blocked, grid_in, grid_out,
                   &number_of_full_blocks, &total_number_of_blocks, &offset_in,
                   &offset_out, &plan, &plan_last_thread);
  if (use_blocked) {
#pragma omp parallel default(none)                                             \
    shared(number_of_full_blocks, plan, grid_in, grid_out, offset_in,          \
               offset_out, plan_last_thread, total_number_of_blocks)
    {
      const int thread_id = omp_get_thread_num();
      const int active_threads = omp_get_num_threads();
      for (int block = thread_id; block < total_number_of_blocks;
           block += active_threads) {
        fftw_plan *p =
            (block < number_of_full_blocks) ? plan : plan_last_thread;
        fftw_execute_dft_r2c(*p, grid_in + (ptrdiff_t)block * offset_in,
                             grid_out + (ptrdiff_t)block * offset_out);
      }
    }
  } else {
    fftw_execute_dft_r2c(*plan, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local backwards C2R 2D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_2d_c2r_local(const int fft_size[2], const int number_of_ffts,
                           const bool transpose_in, const bool transpose_out,
                           double complex *grid_in, double *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || number_of_ffts == 0)
    return;
  const bool in_place = (double *)grid_in == grid_out;
  // The self-written plans do not work with in-place transforms using the
  // transposed format
  const bool use_blocked =
      (fftw_planning_mode == FFTW_ESTIMATE && (!in_place || !transpose_in));
  int number_of_full_blocks, total_number_of_blocks;
  ptrdiff_t offset_in, offset_out;
  fftw_plan *plan = NULL, *plan_last_thread = NULL;
  acquire_2d_plans(true, false, fft_size, number_of_ffts, transpose_in,
                   transpose_out, in_place, use_blocked, grid_in, grid_out,
                   &number_of_full_blocks, &total_number_of_blocks, &offset_in,
                   &offset_out, &plan, &plan_last_thread);
  if (use_blocked) {
#pragma omp parallel default(none)                                             \
    shared(number_of_full_blocks, plan, grid_in, grid_out, offset_in,          \
               offset_out, plan_last_thread, total_number_of_blocks)
    {
      const int thread_id = omp_get_thread_num();
      const int active_threads = omp_get_num_threads();
      for (int block = thread_id; block < total_number_of_blocks;
           block += active_threads) {
        fftw_plan *p =
            (block < number_of_full_blocks) ? plan : plan_last_thread;
        fftw_execute_dft_c2r(*p, grid_in + (ptrdiff_t)block * offset_in,
                             grid_out + (ptrdiff_t)block * offset_out);
      }
    }
  } else {
    fftw_execute_dft_c2r(*plan, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  (void)transpose_in;
  (void)transpose_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local C2C 3D FFT.
 * \param direction FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_3d_local(const bool direction, const int fft_size[3],
                       const int number_of_ffts, const bool transpose_in,
                       const bool transpose_out, double complex *grid_in,
                       double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || fft_size[2] == 0 ||
      number_of_ffts == 0)
    return;
  const bool in_place = grid_in == grid_out;
  if (number_of_ffts > 1 &&
      use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    execute_threaded_3d_c2c(direction, fft_size, number_of_ffts, in_place,
                            grid_in, grid_out);
  } else if (number_of_ffts == 1 &&
             use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    execute_threaded_3d_c2c_1d(direction, fft_size, in_place, grid_in,
                               grid_out);
  } else {
    fft_key_t key;
    get_key_3d(direction, fft_size, number_of_ffts, transpose_in, transpose_out,
               fft_team_size(), in_place, key);
    set_key_unaligned(key, !fft_ptrs_aligned(grid_in, grid_out, 0, 0));
    fftw_plan *plan = get_nd_plan(key, grid_in, grid_out);
    cp_assert(plan != NULL);
    cp_assert(grid_in != NULL);
    cp_assert(grid_out != NULL);
    fftw_execute_dft(*plan, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local forward R2C 3D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_3d_r2c_local(const int fft_size[3], const int number_of_ffts,
                           const bool transpose_in, const bool transpose_out,
                           double *grid_in, double complex *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || fft_size[2] == 0 ||
      number_of_ffts == 0)
    return;
  const bool in_place = grid_in == (double *)grid_out;
  if (number_of_ffts > 1 &&
      use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    execute_threaded_3d_r2c(true, fft_size, number_of_ffts, in_place, grid_in,
                            grid_out);
  } else if (number_of_ffts == 1 &&
             use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    execute_threaded_3d_r2c_1d(true, fft_size, in_place, grid_in, grid_out);
  } else {
    fft_key_t key;
    get_key_3d_r2c(true, fft_size, number_of_ffts, transpose_in, transpose_out,
                   fft_team_size(), in_place, key);
    set_key_unaligned(key, !fft_ptrs_aligned(grid_in, grid_out, 0, 0));
    fftw_plan *plan = get_nd_plan_r2c(key, grid_in, grid_out);
    cp_assert(plan != NULL);
    cp_assert(grid_in != NULL);
    cp_assert(grid_out != NULL);
    fftw_execute_dft_r2c(*plan, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

/*******************************************************************************
 * \brief Performs a local backwards R2C 3D FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_fftw_3d_c2r_local(const int fft_size[3], const int number_of_ffts,
                           const bool transpose_in, const bool transpose_out,
                           double complex *grid_in, double *grid_out) {
#if defined(__FFTW3)
  cp_assert(is_initialized);
  if (fft_size[0] == 0 || fft_size[1] == 0 || fft_size[2] == 0 ||
      number_of_ffts == 0)
    return;
  const bool in_place = (double *)grid_in == grid_out;
  if (number_of_ffts > 1 &&
      use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    execute_threaded_3d_r2c(false, fft_size, number_of_ffts, in_place, grid_in,
                            grid_out);
  } else if (number_of_ffts == 1 &&
             use_threaded_3d(fft_size, transpose_in, transpose_out, in_place)) {
    execute_threaded_3d_r2c_1d(false, fft_size, in_place, grid_out, grid_in);
  } else {
    fft_key_t key;
    get_key_3d_r2c(false, fft_size, number_of_ffts, transpose_in, transpose_out,
                   fft_team_size(), in_place, key);
    set_key_unaligned(key, !fft_ptrs_aligned(grid_in, grid_out, 0, 0));
    fftw_plan *plan = get_nd_plan_r2c(key, grid_in, grid_out);
    cp_assert(plan != NULL);
    cp_assert(grid_in != NULL);
    cp_assert(grid_out != NULL);
    fftw_execute_dft_c2r(*plan, grid_in, grid_out);
  }
#else
  (void)fft_size;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "The grid library was not compiled with FFTW support.");
#endif
}

// EOF
