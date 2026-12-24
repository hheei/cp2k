/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_lib_test.h"
#include "fft_utils.h"

#include "../mpiwrap/cp_mpi.h"
#include "fft_key.h"
#include "fft_lib.h"
#include "fft_utils.h"

#include "../base/cp_assert.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*******************************************************************************
 * \brief Compute the linear index of a point in a batched 3D grid.
 * \param fft_size Size of the transform in each dimension.
 * \param x Index along the first dimension.
 * \param y Index along the second dimension.
 * \param z Index along the third dimension.
 * \param batch Index of the transform batch.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \return Linear index into the grid buffer.
 ******************************************************************************/
static inline int fft3d_index(const int fft_size[3], const int x, const int y,
                              const int z, const int batch,
                              const int number_of_ffts, const bool transpose) {
  const int spatial = (x * fft_size[1] + y) * fft_size[2] + z;
  return transpose
             ? spatial * number_of_ffts + batch
             : batch * (fft_size[0] * fft_size[1] * fft_size[2]) + spatial;
}

/*******************************************************************************
 * \brief Compute the linear index of a point in a batched 3D complex
 * half-spectrum grid.
 * \param fft_size Size of the transform in each dimension.
 * \param x Index along the first dimension.
 * \param y Index along the second dimension.
 * \param z Index along the third dimension.
 * \param batch Index of the transform batch.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \return Linear index into the grid buffer.
 ******************************************************************************/
static inline int fft3d_index_complex(const int fft_size[3], const int x,
                                      const int y, const int z, const int batch,
                                      const int number_of_ffts,
                                      const bool transpose) {
  const int spatial = (x * fft_size[1] + y) * (fft_size[2] / 2 + 1) + z;
  return transpose
             ? spatial * number_of_ffts + batch
             : batch * (fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1)) +
                   spatial;
}

/*******************************************************************************
 * \brief Compute the linear index of a point in a padded batched 3D grid.
 * \param fft_size Size of the transform in each dimension.
 * \param x Index along the first dimension.
 * \param y Index along the second dimension.
 * \param z Index along the third dimension.
 * \param batch Index of the transform batch.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \return Linear index into the grid buffer.
 ******************************************************************************/
static inline int fft3d_index_padded(const int fft_size[3], const int x,
                                     const int y, const int z, const int batch,
                                     const int number_of_ffts,
                                     const bool transpose) {
  const int spatial = (x * fft_size[1] + y) * 2 * (fft_size[2] / 2 + 1) + z;
  return transpose
             ? spatial * number_of_ffts + batch
             : batch * (2 * fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1)) +
                   spatial;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_1d_local_low(const int fft_size, const int number_of_ffts,
                          const int transpose_rs, const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL, *output_array = NULL;
  fft_allocate_complex(fft_size * number_of_ffts, &input_array);
  fft_allocate_complex(fft_size * number_of_ffts, &output_array);

  fft_register_1d_local(true, fft_size, number_of_ffts, transpose_rs,
                        transpose_gs, transpose_rs ? number_of_ffts : fft_size,
                        transpose_gs ? number_of_ffts : fft_size, input_array,
                        output_array);
  fft_register_1d_local(false, fft_size, number_of_ffts, transpose_gs,
                        transpose_rs, transpose_gs ? number_of_ffts : fft_size,
                        transpose_rs ? number_of_ffts : fft_size, output_array,
                        input_array);

  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) + number_of_fft * fft_size] = 1.0;
    }
  }

  fft_1d_local(true, fft_size, number_of_ffts, transpose_rs, transpose_gs,
               transpose_rs ? number_of_ffts : fft_size,
               transpose_gs ? number_of_ffts : fft_size, input_array,
               output_array);

  double max_error = 0.0;
  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            output_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            output_array[number_of_fft * fft_size + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-4) {
    if (my_process == 0) {
      printf("The fw 1D-FFT does not work correctly (%i %i): %f!\n", fft_size,
             number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft + number_of_fft % fft_size * number_of_ffts] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft * fft_size + number_of_fft % fft_size] = 1.0;
    }
  }

  fft_1d_local(false, fft_size, number_of_ffts, transpose_gs, transpose_rs,
               transpose_gs ? number_of_ffts : fft_size,
               transpose_rs ? number_of_ffts : fft_size, output_array,
               input_array);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index + number_of_fft * fft_size];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 1D FFT does not work correctly (%i %i): %f!\n", fft_size,
             number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 1D FFT does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend (inplace).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_1d_local_inplace_low(const int fft_size, const int number_of_ffts,
                                  const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL;
  fft_allocate_complex(fft_size * number_of_ffts, &input_array);

  fft_register_1d_local(true, fft_size, number_of_ffts, transpose, transpose,
                        transpose ? number_of_ffts : fft_size,
                        transpose ? number_of_ffts : fft_size, input_array,
                        input_array);
  fft_register_1d_local(false, fft_size, number_of_ffts, transpose, transpose,
                        transpose ? number_of_ffts : fft_size,
                        transpose ? number_of_ffts : fft_size, input_array,
                        input_array);

  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) + number_of_fft * fft_size] = 1.0;
    }
  }

  fft_1d_local(true, fft_size, number_of_ffts, transpose, transpose,
               transpose ? number_of_ffts : fft_size,
               transpose ? number_of_ffts : fft_size, input_array, input_array);

  double max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[number_of_fft * fft_size + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-4) {
    if (my_process == 0) {
      printf("The fw 1D-FFT (inplace) does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft + number_of_fft % fft_size * number_of_ffts] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft * fft_size + number_of_fft % fft_size] = 1.0;
    }
  }

  fft_1d_local(false, fft_size, number_of_ffts, transpose, transpose,
               transpose ? number_of_ffts : fft_size,
               transpose ? number_of_ffts : fft_size, input_array, input_array);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index + number_of_fft * fft_size];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 1D FFT (inplace) does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 1D FFT (inplace) does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_1d_local_r2c_low(const int fft_size, const int number_of_ffts,
                              const int transpose_rs, const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *input_array = NULL;
  double complex *output_array = NULL;
  fft_allocate_double(2 * (fft_size / 2 + 1) * number_of_ffts, &input_array);
  fft_allocate_complex((fft_size / 2 + 1) * number_of_ffts + 4, &output_array);

  fft_register_1d_r2c_local(fft_size, number_of_ffts, transpose_rs,
                            transpose_gs,
                            transpose_rs ? number_of_ffts : fft_size,
                            transpose_gs ? number_of_ffts : fft_size / 2 + 1,
                            input_array, output_array);
  fft_register_1d_c2r_local(
      fft_size, number_of_ffts, transpose_gs, transpose_rs,
      transpose_gs ? number_of_ffts : fft_size / 2 + 1,
      transpose_rs ? number_of_ffts : fft_size, output_array, input_array);

  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double));
  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) + number_of_fft * fft_size] = 1.0;
    }
  }

  fft_1d_r2c_local(fft_size, number_of_ffts, transpose_rs, transpose_gs,
                   transpose_rs ? number_of_ffts : fft_size,
                   transpose_gs ? number_of_ffts : fft_size / 2 + 1,
                   input_array, output_array);

  double max_error = 0.0;
  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft * (fft_size / 2 + 1) + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-8) {
    if (my_process == 0) {
      printf("The fw R2C 1D-FFT does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         (fft_size / 2 + 1) * number_of_ffts * sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none) collapse(2)                             \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft + index * number_of_ffts] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft * (fft_size / 2 + 1) + index] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  }

  fft_1d_c2r_local(fft_size, number_of_ffts, transpose_gs, transpose_rs,
                   transpose_gs ? number_of_ffts : fft_size / 2 + 1,
                   transpose_rs ? number_of_ffts : fft_size, output_array,
                   input_array);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value = input_array[index + number_of_fft * fft_size];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf("The bw C2R-1D FFT does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  fft_free_double(input_array);
  fft_free_complex(output_array);

  if (errors == 0 && my_process == 0)
    printf("The 1D R/C FFT does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_1d_local_r2c_inplace_low(const int fft_size,
                                      const int number_of_ffts,
                                      const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *input_array = NULL;
  fft_allocate_double(2 * (fft_size / 2 + 1) * number_of_ffts, &input_array);
  double complex *output_array = (double complex *)input_array;

  fft_register_1d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                            transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                            transpose ? number_of_ffts : fft_size / 2 + 1,
                            input_array, output_array);
  fft_register_1d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                            transpose ? number_of_ffts : fft_size / 2 + 1,
                            transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                            output_array, input_array);

  memset(input_array, 0,
         2 * (fft_size / 2 + 1) * number_of_ffts * sizeof(double));
  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) +
                  number_of_fft * 2 * (fft_size / 2 + 1)] = 1.0;
    }
  }

  fft_1d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                   transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                   transpose ? number_of_ffts : fft_size / 2 + 1, input_array,
                   output_array);

  double max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft * (fft_size / 2 + 1) + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-8) {
    if (my_process == 0) {
      printf(
          "The fw R2C 1D-FFT (inplace) does not work correctly (%i %i): %f!\n",
          fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         (fft_size / 2 + 1) * number_of_ffts * sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none) collapse(2)                             \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft + index * number_of_ffts] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft * (fft_size / 2 + 1) + index] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  }

  fft_1d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                   transpose ? number_of_ffts : fft_size / 2 + 1,
                   transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                   output_array, input_array);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value =
            input_array[index + number_of_fft * 2 * (fft_size / 2 + 1)];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf(
          "The bw C2R-1D FFT (inplace) does not work correctly (%i %i): %f!\n",
          fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  fft_free_double(input_array);

  if (errors == 0 && my_process == 0)
    printf("The 1D R2C FFT (inplace) does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_2d_local_low(const int fft_size[2], const int number_of_ffts,
                          const int transpose_rs, const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL, *output_array = NULL;
  const int elements_per_fft = fft_size[0] * fft_size[1];
  fft_allocate_complex(elements_per_fft * number_of_ffts, &input_array);
  fft_allocate_complex(elements_per_fft * number_of_ffts, &output_array);

  fft_register_2d_local(true, fft_size, number_of_ffts, transpose_rs,
                        transpose_gs, input_array, output_array);
  fft_register_2d_local(false, fft_size, number_of_ffts, transpose_gs,
                        transpose_rs, output_array, input_array);

  memset(input_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));
  double max_error = 0.0;
  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft * number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft +
                  number_of_fft * elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(true, fft_size, number_of_ffts, transpose_rs, transpose_gs,
               input_array, output_array);

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[number_of_fft +
                           (index_0 * fft_size[1] + index_1) * number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-4)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[(number_of_fft * fft_size[0] + index_0) *
                               fft_size[1] +
                           index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-3)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-3) {
    if (my_process == 0) {
      printf("The fw 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft +
                   (number_of_fft % elements_per_fft) * number_of_ffts] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft * elements_per_fft +
                   number_of_fft % elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(false, fft_size, number_of_ffts, transpose_gs, transpose_rs,
               output_array, input_array);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[(index_0 * fft_size[1] + index_1) * number_of_ffts +
                          number_of_fft];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[index_0 * fft_size[1] + index_1 +
                          number_of_fft * fft_size[0] * fft_size[1]];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D FFT does work correctly (%i %i/%i)!\n", fft_size[0],
           fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_2d_local_inplace_low(const int fft_size[2],
                                  const int number_of_ffts,
                                  const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL;
  const int elements_per_fft = fft_size[0] * fft_size[1];
  fft_allocate_complex(elements_per_fft * number_of_ffts, &input_array);
  double complex *output_array = input_array;

  fft_register_2d_local(true, fft_size, number_of_ffts, transpose, transpose,
                        input_array, output_array);
  fft_register_2d_local(false, fft_size, number_of_ffts, transpose, transpose,
                        output_array, input_array);

  memset(input_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));
  double max_error = 0.0;
  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft * number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft +
                  number_of_fft * elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(true, fft_size, number_of_ffts, transpose, transpose,
               input_array, output_array);

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[number_of_fft +
                           (index_0 * fft_size[1] + index_1) * number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-4)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[(number_of_fft * fft_size[0] + index_0) *
                               fft_size[1] +
                           index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-3)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-3) {
    if (my_process == 0) {
      printf(
          "The fw 2D-FFT (inplace) does not work correctly (%i %i/%i): %f!\n",
          fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft +
                   (number_of_fft % elements_per_fft) * number_of_ffts] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft * elements_per_fft +
                   number_of_fft % elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(false, fft_size, number_of_ffts, transpose, transpose,
               output_array, input_array);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[(index_0 * fft_size[1] + index_1) * number_of_ffts +
                          number_of_fft];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[index_0 * fft_size[1] + index_1 +
                          number_of_fft * fft_size[0] * fft_size[1]];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf(
          "The bw 2D-FFT (inplace) does not work correctly (%i %i/%i): %f!\n",
          fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D FFT (inplace) does work correctly (%i %i/%i)!\n",
           fft_size[0], fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_2d_local_r2c_low(const int fft_size[2], const int number_of_ffts,
                              const int transpose_rs, const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *real_buffer = NULL;
  double complex *complex_buffer = NULL;
  fft_allocate_double(2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts,
                      &real_buffer);
  fft_allocate_complex((fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts,
                       &complex_buffer);

  fft_register_2d_r2c_local(fft_size, number_of_ffts, transpose_rs,
                            transpose_gs, real_buffer, complex_buffer);
  fft_register_2d_c2r_local(fft_size, number_of_ffts, transpose_gs,
                            transpose_rs, complex_buffer, real_buffer);

  memset(real_buffer, 0,
         2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts *
             sizeof(double));

  double max_error = 0.0;
  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * fft_size[1] +
                   number_of_fft % fft_size[1]) *
                      number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * fft_size[1] +
                   number_of_fft % fft_size[1]) +
                  number_of_fft * (fft_size[0] * fft_size[1])] = 1.0;
    }
  }

  fft_2d_r2c_local(fft_size, number_of_ffts, transpose_rs, transpose_gs,
                   real_buffer, complex_buffer);

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft +
                             (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                                 number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft * fft_size[0] *
                                 (fft_size[1] / 2 + 1) +
                             index_0 * (fft_size[1] / 2 + 1) + index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf("The fw R2C 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(complex_buffer, 0,
         fft_size[0] * (fft_size[1] / 2 + 1) * number_of_ffts *
             sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft +
                         (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                             number_of_ffts] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft * fft_size[0] * (fft_size[1] / 2 + 1) +
                         index_0 * (fft_size[1] / 2 + 1) + index_1] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  }

  fft_2d_c2r_local(fft_size, number_of_ffts, transpose_gs, transpose_rs,
                   complex_buffer, real_buffer);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
      for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
        for (int number_of_fft = 0; number_of_fft < number_of_ffts;
             number_of_fft++) {
          const double my_value =
              real_buffer[(index_0 * fft_size[1] + index_1) * number_of_ffts +
                          number_of_fft];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          const double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double my_value =
              real_buffer[index_0 * fft_size[1] + index_1 +
                          number_of_fft * fft_size[0] * fft_size[1]];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(real_buffer);
  fft_free_complex(complex_buffer);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf("The bw C2R 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D R2C/C2R FFT does work correctly (%i %i/%i)!\n", fft_size[0],
           fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_2d_local_r2c_inplace_low(const int fft_size[2],
                                      const int number_of_ffts,
                                      const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *real_buffer = NULL;
  fft_allocate_double(2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts,
                      &real_buffer);
  double complex *complex_buffer = (double complex *)real_buffer;

  fft_register_2d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                            real_buffer, complex_buffer);
  fft_register_2d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                            complex_buffer, real_buffer);

  memset(real_buffer, 0,
         2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts *
             sizeof(double));

  double max_error = 0.0;
  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * 2 *
                       (fft_size[1] / 2 + 1) +
                   number_of_fft % fft_size[1]) *
                      number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * 2 *
                       (fft_size[1] / 2 + 1) +
                   number_of_fft % fft_size[1]) +
                  number_of_fft * (fft_size[0] * 2 * (fft_size[1] / 2 + 1))] =
          1.0;
    }
  }

  fft_2d_r2c_local(fft_size, number_of_ffts, transpose, transpose, real_buffer,
                   complex_buffer);

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft +
                             (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                                 number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft * fft_size[0] *
                                 (fft_size[1] / 2 + 1) +
                             index_0 * (fft_size[1] / 2 + 1) + index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf("The fw R2C 2D-FFT (inplace) does not work correctly (%i %i/%i): "
             "%f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(complex_buffer, 0,
         fft_size[0] * (fft_size[1] / 2 + 1) * number_of_ffts *
             sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft +
                         (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                             number_of_ffts] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft * fft_size[0] * (fft_size[1] / 2 + 1) +
                         index_0 * (fft_size[1] / 2 + 1) + index_1] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  }

  fft_2d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                   complex_buffer, real_buffer);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
      for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
        for (int number_of_fft = 0; number_of_fft < number_of_ffts;
             number_of_fft++) {
          const double my_value =
              real_buffer[(index_0 * 2 * (fft_size[1] / 2 + 1) + index_1) *
                              number_of_ffts +
                          number_of_fft];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          const double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double my_value =
              real_buffer[index_0 * 2 * (fft_size[1] / 2 + 1) + index_1 +
                          number_of_fft * fft_size[0] * 2 *
                              (fft_size[1] / 2 + 1)];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(real_buffer);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf("The bw C2R 2D-FFT (inplace) does not work correctly (%i %i/%i): "
             "%f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D R2C/C2R FFT (inplace) does work correctly (%i %i/%i)!\n",
           fft_size[0], fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_3d_local_low(const int fft_size[3], const int test_every,
                          const bool transpose_in, const bool transpose_out) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int number_of_ffts = (volume + test_every - 1) / test_every;

  double complex *input_array = NULL, *output_array = NULL;
  fft_allocate_complex(volume * number_of_ffts, &input_array);
  fft_allocate_complex(volume * number_of_ffts, &output_array);

  fft_register_3d_local(true, fft_size, number_of_ffts, transpose_in,
                        transpose_out, input_array, output_array);
  fft_register_3d_local(false, fft_size, number_of_ffts, transpose_out,
                        transpose_in, output_array, input_array);

  double max_error = 0.0;
  memset(input_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        input_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                transpose_in)] = 1.0;
      }
    }
  }
  fft_3d_local(true, fft_size, number_of_ffts, transpose_in, transpose_out,
               input_array, output_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(output_array, fft_size, pi, my_process, volume, number_of_ffts)     \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = output_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_out)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf("The fw 3D-FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
  memset(output_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        output_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                 transpose_out)] = 1.0;
      }
    }
  }
  fft_3d_local(false, fft_size, number_of_ffts, transpose_out, transpose_in,
               output_array, input_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(input_array, fft_size, pi, my_process, volume, number_of_ffts)      \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = input_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_in)];
              const double complex ref_value =
                  cexp(2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 3D-FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D FFT does work correctly (%i %i %i)!\n", fft_size[0],
           fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_3d_local_inplace_low(const int fft_size[3], const int test_every,
                                  const bool transpose) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int number_of_ffts = (volume + test_every - 1) / test_every;

  double complex *input_array = NULL;
  fft_allocate_complex(volume * number_of_ffts, &input_array);
  double complex *output_array = input_array;

  fft_register_3d_local(true, fft_size, number_of_ffts, transpose, transpose,
                        input_array, output_array);
  fft_register_3d_local(false, fft_size, number_of_ffts, transpose, transpose,
                        output_array, input_array);

  double max_error = 0.0;
  memset(input_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        input_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                transpose)] = 1.0;
      }
    }
  }
  fft_3d_local(true, fft_size, number_of_ffts, transpose, transpose,
               input_array, output_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose)                                                    \
    shared(output_array, fft_size, pi, volume, number_of_ffts)                 \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = output_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              max_error = fmax(max_error, cabs(my_value - ref_value));
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf(
          "The fw 3D-FFT (inplace) does not work correctly (%i %i %i): %f!\n",
          fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
  memset(output_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        output_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                 transpose)] = 1.0;
      }
    }
  }
  fft_3d_local(false, fft_size, number_of_ffts, transpose, transpose,
               output_array, input_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose)                                                    \
    shared(input_array, fft_size, pi, volume, number_of_ffts)                  \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = input_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double complex ref_value =
                  cexp(2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              max_error = fmax(max_error, cabs(my_value - ref_value));
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf(
          "The bw 3D-FFT (inplace) does not work correctly (%i %i %i): %f!\n",
          fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D FFT (inplace) does work correctly (%i %i %i)!\n",
           fft_size[0], fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_3d_local_r2c_low(const int fft_size[3], const int test_every,
                              const bool transpose_in,
                              const bool transpose_out) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int complex_volume = fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1);
  const int number_of_ffts = (volume + test_every - 1) / test_every;

  double *double_buffer = NULL;
  double complex *complex_buffer = NULL;
  fft_allocate_double(volume * number_of_ffts, &double_buffer);
  fft_allocate_complex(complex_volume * number_of_ffts, &complex_buffer);

  fft_register_3d_r2c_local(fft_size, number_of_ffts, transpose_in,
                            transpose_out, double_buffer, complex_buffer);
  fft_register_3d_c2r_local(fft_size, number_of_ffts, transpose_out,
                            transpose_in, complex_buffer, double_buffer);

  double max_error = 0.0;
  memset(double_buffer, 0, volume * number_of_ffts * sizeof(double));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        double_buffer[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                  transpose_in)] = 1.0;
      }
    }
  }
  fft_3d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out,
                   double_buffer, complex_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(complex_buffer, fft_size, pi, my_process, volume, complex_volume,   \
               number_of_ffts) reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              const double complex my_value =
                  complex_buffer[fft3d_index_complex(fft_size, nx, ny, nz,
                                                     batch, number_of_ffts,
                                                     transpose_out)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-6) {
    if (my_process == 0) {
      printf("The fw R2C 3D-FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20250200 &&     \
    __INTEL_LLVM_COMPILER < 20260200
            // Affected icx versions can overwrite kz=0 when vectorizing.
#pragma clang loop vectorize(disable)
#endif
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              complex_buffer[fft3d_index_complex(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_out)] =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
            }
          }
        }
      }
    }
  }
  fft_3d_c2r_local(fft_size, number_of_ffts, transpose_out, transpose_in,
                   complex_buffer, double_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(double_buffer, fft_size, volume, number_of_ffts, my_process)        \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double my_value = double_buffer[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_in)];
              const double ref_value =
                  (nx == mx && ny == my && nz == mz) ? (double)volume : 0.0;
              const double current_error = fabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: %f %f\n", nx, ny, nz, mx, my,
                       mz, my_value, ref_value);
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(double_buffer);
  fft_free_complex(complex_buffer);

  if (max_error > 1e-6) {
    if (my_process == 0) {
      printf("The bw 3D C2R FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D R2C/C2R FFT does work correctly (%i %i %i)!\n", fft_size[0],
           fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_3d_local_r2c_inplace_low(const int fft_size[3],
                                      const int test_every,
                                      const bool transpose) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int complex_volume = fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1);
  const int number_of_ffts = (volume + test_every - 1) / test_every;
  const int buffer_size = complex_volume * number_of_ffts;
  double *double_buffer = NULL;
  fft_allocate_double(2 * buffer_size, &double_buffer);
  double complex *complex_buffer = (double complex *)double_buffer;

  fft_register_3d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                            double_buffer, complex_buffer);
  fft_register_3d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                            complex_buffer, double_buffer);

  double max_error = 0.0;
  memset(double_buffer, 0, 2 * buffer_size * sizeof(double));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        double_buffer[fft3d_index_padded(fft_size, mx, my, mz, batch,
                                         number_of_ffts, transpose)] = 1.0;
      }
    }
  }
  fft_3d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                   double_buffer, complex_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose) shared(complex_buffer, fft_size, pi, my_process,   \
                                       complex_volume, number_of_ffts)         \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              const double complex my_value =
                  complex_buffer[fft3d_index_complex(
                      fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-6) {
    if (my_process == 0) {
      printf("The fw R2C 3D-FFT (inplace) does not work correctly (%i %i %i): "
             "%f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20250200 &&     \
    __INTEL_LLVM_COMPILER < 20260200
            // Affected icx versions can overwrite kz=0 when vectorizing.
#pragma clang loop vectorize(disable)
#endif
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              complex_buffer[fft3d_index_complex(fft_size, nx, ny, nz, batch,
                                                 number_of_ffts, transpose)] =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
            }
          }
        }
      }
    }
  }
  fft_3d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                   complex_buffer, double_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose)                                                    \
    shared(double_buffer, fft_size, volume, complex_volume, number_of_ffts,    \
               my_process) reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double my_value = double_buffer[fft3d_index_padded(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double ref_value =
                  (nx == mx && ny == my && nz == mz) ? (double)volume : 0.0;
              const double current_error = fabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: %f %f\n", nx, ny, nz, mx, my,
                       mz, my_value, ref_value);
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(double_buffer);

  if (max_error > 1e-6) {
    if (my_process == 0) {
      printf("The bw 3D C2R FFT (inplace) does not work correctly (%i %i %i): "
             "%f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D R2C/C2R FFT (inplace) does work correctly (%i %i %i)!\n",
           fft_size[0], fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 1D C2C FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_1d_local_omp(void) {
  const int fft_size = 15;
  const int number_of_ffts = 2;
  int errors = 0;

#pragma omp parallel default(none) shared(errors, fft_size, number_of_ffts)
  {
    const int thread_id = omp_get_thread_num();
    double complex *input = NULL, *output = NULL, *reference = NULL;
    fft_allocate_complex(fft_size * number_of_ffts, &input);
    fft_allocate_complex(fft_size * number_of_ffts, &output);
    fft_allocate_complex(fft_size * number_of_ffts, &reference);
    fft_register_1d_local(true, fft_size, number_of_ffts, false, false,
                          fft_size, fft_size, input, output);
    fft_register_1d_local(false, fft_size, number_of_ffts, false, false,
                          fft_size, fft_size, output, input);

    for (int i = 0; i < fft_size * number_of_ffts; i++)
      input[i] = cexp(I * (0.11 * (i + 1) + 0.37 * thread_id));
    memcpy(reference, input,
           fft_size * number_of_ffts * sizeof(double complex));

    fft_1d_local(true, fft_size, number_of_ffts, false, false, fft_size,
                 fft_size, input, output);
    fft_1d_local(false, fft_size, number_of_ffts, false, false, fft_size,
                 fft_size, output, input);

    int thread_errors = 0;
    for (int i = 0; i < fft_size * number_of_ffts; i++)
      if (cabs(input[i] - (double)fft_size * reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_complex(input);
    fft_free_complex(output);
    fft_free_complex(reference);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 1D R2C/C2R FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_1d_local_omp_r2c(void) {
  const int fft_size = 15;
  const int number_of_ffts = 2;
  const int complex_size = fft_size / 2 + 1;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, complex_size)
  {
    const int thread_id = omp_get_thread_num();
    double *input = NULL, *reference = NULL;
    double complex *output = NULL;
    fft_allocate_double(fft_size * number_of_ffts, &input);
    fft_allocate_double(fft_size * number_of_ffts, &reference);
    fft_allocate_complex(complex_size * number_of_ffts, &output);
    fft_register_1d_r2c_local(fft_size, number_of_ffts, false, false, fft_size,
                              complex_size, input, output);
    fft_register_1d_c2r_local(fft_size, number_of_ffts, false, false,
                              complex_size, fft_size, output, input);

    for (int i = 0; i < fft_size * number_of_ffts; i++)
      input[i] = sin(0.13 * (i + 1) + 0.29 * thread_id);
    memcpy(reference, input, fft_size * number_of_ffts * sizeof(double));

    fft_1d_r2c_local(fft_size, number_of_ffts, false, false, fft_size,
                     complex_size, input, output);
    fft_1d_c2r_local(fft_size, number_of_ffts, false, false, complex_size,
                     fft_size, output, input);

    int thread_errors = 0;
    for (int i = 0; i < fft_size * number_of_ffts; i++)
      if (fabs(input[i] - (double)fft_size * reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_double(input);
    fft_free_double(reference);
    fft_free_complex(output);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 2D C2C FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_2d_local_omp(void) {
  const int fft_size[2] = {8, 9};
  const int number_of_ffts = 2;
  const int total_size = fft_size[0] * fft_size[1] * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, total_size)
  {
    const int thread_id = omp_get_thread_num();
    double complex *input = NULL, *output = NULL, *reference = NULL;
    fft_allocate_complex(total_size, &input);
    fft_allocate_complex(total_size, &output);
    fft_allocate_complex(total_size, &reference);
    fft_register_2d_local(true, fft_size, number_of_ffts, false, false, input,
                          output);
    fft_register_2d_local(false, fft_size, number_of_ffts, false, false, output,
                          input);

    for (int i = 0; i < total_size; i++)
      input[i] = cexp(I * (0.09 * (i + 1) + 0.31 * thread_id));
    memcpy(reference, input, total_size * sizeof(double complex));

    fft_2d_local(true, fft_size, number_of_ffts, false, false, input, output);
    fft_2d_local(false, fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < total_size; i++)
      if (cabs(input[i] - (double)(fft_size[0] * fft_size[1]) * reference[i]) >
          1.0E-8)
        thread_errors = 1;

    fft_free_complex(input);
    fft_free_complex(output);
    fft_free_complex(reference);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 2D R2C/C2R FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_2d_local_omp_r2c(void) {
  const int fft_size[2] = {8, 9};
  const int number_of_ffts = 2;
  const int real_size = fft_size[0] * fft_size[1] * number_of_ffts;
  const int complex_size = fft_size[0] * (fft_size[1] / 2 + 1) * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, real_size, complex_size)
  {
    const int thread_id = omp_get_thread_num();
    double *input = NULL, *reference = NULL;
    double complex *output = NULL;
    fft_allocate_double(real_size, &input);
    fft_allocate_double(real_size, &reference);
    fft_allocate_complex(complex_size, &output);
    fft_register_2d_r2c_local(fft_size, number_of_ffts, false, false, input,
                              output);
    fft_register_2d_c2r_local(fft_size, number_of_ffts, false, false, output,
                              input);

    for (int i = 0; i < real_size; i++)
      input[i] = cos(0.08 * (i + 1) + 0.23 * thread_id);
    memcpy(reference, input, real_size * sizeof(double));

    fft_2d_r2c_local(fft_size, number_of_ffts, false, false, input, output);
    fft_2d_c2r_local(fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < real_size; i++)
      if (fabs(input[i] - (double)(fft_size[0] * fft_size[1]) * reference[i]) >
          1.0E-8)
        thread_errors = 1;

    fft_free_double(input);
    fft_free_double(reference);
    fft_free_complex(output);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 3D C2C FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_3d_local_omp(void) {
  const int fft_size[3] = {5, 4, 6};
  const int number_of_ffts = 2;
  const int total_size =
      fft_size[0] * fft_size[1] * fft_size[2] * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, total_size)
  {
    const int thread_id = omp_get_thread_num();
    double complex *input = NULL, *output = NULL, *reference = NULL;
    fft_allocate_complex(total_size, &input);
    fft_allocate_complex(total_size, &output);
    fft_allocate_complex(total_size, &reference);
    fft_register_3d_local(true, fft_size, number_of_ffts, false, false, input,
                          output);
    fft_register_3d_local(false, fft_size, number_of_ffts, false, false, output,
                          input);

    for (int i = 0; i < total_size; i++)
      input[i] = cexp(I * (0.07 * (i + 1) + 0.27 * thread_id));
    memcpy(reference, input, total_size * sizeof(double complex));

    fft_3d_local(true, fft_size, number_of_ffts, false, false, input, output);
    fft_3d_local(false, fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < total_size; i++)
      if (cabs(input[i] - (double)(fft_size[0] * fft_size[1] * fft_size[2]) *
                              reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_complex(input);
    fft_free_complex(output);
    fft_free_complex(reference);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 3D R2C/C2R FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_3d_local_omp_r2c(void) {
  const int fft_size[3] = {5, 4, 6};
  const int number_of_ffts = 2;
  const int real_size =
      fft_size[0] * fft_size[1] * fft_size[2] * number_of_ffts;
  const int complex_size =
      fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1) * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, real_size, complex_size)
  {
    const int thread_id = omp_get_thread_num();
    double *input = NULL, *reference = NULL;
    double complex *output = NULL;
    fft_allocate_double(real_size, &input);
    fft_allocate_double(real_size, &reference);
    fft_allocate_complex(complex_size, &output);
    fft_register_3d_r2c_local(fft_size, number_of_ffts, false, false, input,
                              output);
    fft_register_3d_c2r_local(fft_size, number_of_ffts, false, false, output,
                              input);

    for (int i = 0; i < real_size; i++)
      input[i] = sin(0.06 * (i + 1) + 0.19 * thread_id);
    memcpy(reference, input, real_size * sizeof(double));

    fft_3d_r2c_local(fft_size, number_of_ffts, false, false, input, output);
    fft_3d_c2r_local(fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < real_size; i++)
      if (fabs(input[i] - (double)(fft_size[0] * fft_size[1] * fft_size[2]) *
                              reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_double(input);
    fft_free_double(reference);
    fft_free_complex(output);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

#if defined(__FFTW3)
static int check_key_sizes(const char *label, const fft_key_t key,
                           const size_t expected_in,
                           const size_t expected_out) {
  size_t in_elems = 0, out_elems = 0;
  get_buffer_sizes_from_key(key, &in_elems, &out_elems);
  if (in_elems != expected_in || out_elems != expected_out) {
    printf("KEY %s size mismatch: got (%zu, %zu), expected (%zu, %zu)\n", label,
           in_elems, out_elems, expected_in, expected_out);
    return 1;
  }
  return 0;
}

static int test_key_buffer_sizes(void) {
  int errors = 0;
  fft_key_t key;

  // 1D C2C and R2C: non-unit leading dimensions, contiguous & transposed.
  get_key_1d(true, 17, 5, false, false, 20, 22, 1, false, key);
  errors += check_key_sizes("1D C2C contig", key, 97, 105);

  get_key_1d(true, 17, 5, true, false, 7, 20, 1, false, key);
  errors += check_key_sizes("1D C2C trans-in", key, 117, 97);

  get_key_1d_r2c(true, 17, 5, false, false, 20, 11, 1, false, key);
  errors += check_key_sizes("1D R2C oop", key, 97, 53);

  get_key_1d_r2c(true, 17, 5, false, false, 18, 9, 1, true, key);
  errors += check_key_sizes("1D R2C inplace", key, 90, 45);

  // 2D C2C and R2C: contiguous, transposed, out-of-place & in-place.
  const int s2[2] = {5, 7};
  get_key_2d(true, s2, 4, false, false, 35, 35, 1, false, key);
  errors += check_key_sizes("2D C2C contig", key, 140, 140);

  get_key_2d(false, s2, 4, true, false, 4, 35, 1, false, key);
  errors += check_key_sizes("2D C2C trans-in", key, 140, 140);

  get_key_2d_r2c(true, s2, 4, false, false, 35, 20, 1, false, key);
  errors += check_key_sizes("2D R2C oop", key, 140, 80);

  get_key_2d_r2c(true, s2, 4, false, false, 40, 20, 1, true, key);
  errors += check_key_sizes("2D R2C inplace", key, 160, 80);

  get_key_2d_r2c(false, s2, 4, false, false, 20, 40, 1, true, key);
  errors += check_key_sizes("2D C2R inplace", key, 80, 160);

  // 3D C2C and R2C/C2R: odd/even, tail batch, out-of-place & in-place.
  const int k_size[3] = {6, 4, 129};
  const int k_batch = 5;
  const size_t real_elems =
      (size_t)k_size[0] * (size_t)k_size[1] * (size_t)k_size[2] * k_batch;
  const size_t half = (size_t)(k_size[2] / 2 + 1);
  const size_t complex_elems =
      (size_t)k_size[0] * (size_t)k_size[1] * half * k_batch;
  const size_t padded_real_elems = 2 * complex_elems;

  get_key_3d(true, k_size, k_batch, false, false, 1, false, key);
  errors += check_key_sizes("3D C2C oop", key, real_elems, real_elems);

  get_key_3d_r2c(true, k_size, k_batch, false, false, 1, false, key);
  errors += check_key_sizes("3D R2C oop", key, real_elems, complex_elems);

  get_key_3d_r2c(true, k_size, k_batch, false, false, 1, true, key);
  errors +=
      check_key_sizes("3D R2C inplace", key, padded_real_elems, complex_elems);

  get_key_3d_r2c(false, k_size, k_batch, false, false, 1, false, key);
  errors += check_key_sizes("3D C2R oop", key, complex_elems, real_elems);

  get_key_3d_r2c(false, k_size, k_batch, false, false, 1, true, key);
  errors +=
      check_key_sizes("3D C2R inplace", key, complex_elems, padded_real_elems);

  get_key_3d_r2c(true, k_size, 2, false, false, 1, false, key);
  errors +=
      check_key_sizes("3D R2C tail", key, 6 * 4 * 129 * 2, 6 * 4 * 65 * 2);

  // Guru C2C (2D howmany with non-unit strides) & Guru R2C in-place.
  const fftw_iodim g_c2c_dim = {.n = 4, .is = 129, .os = 129};
  const fftw_iodim g_c2c_hm[2] = {{.n = 2, .is = 516, .os = 516},
                                  {.n = 129, .is = 1, .os = 1}};
  get_key_guru(true, 1, &g_c2c_dim, 2, g_c2c_hm, 1, false, key);
  errors += check_key_sizes("Guru C2C 2D-howmany", key, 1032, 1032);

  const fftw_iodim g_r2c_dim = {.n = 129, .is = 1, .os = 1};
  const fftw_iodim g_r2c_hm = {.n = 7, .is = 130, .os = 65};
  get_key_guru_r2c(true, 1, &g_r2c_dim, 1, &g_r2c_hm, 1, true, key);
  errors += check_key_sizes("Guru R2C inplace", key, 910, 455);

  return errors;
}
#endif

/*******************************************************************************
 * \brief Verify FFTW pointer alignment class when SIMD alignment differs.
 ******************************************************************************/
#if defined(__FFTW3)
static int check_fftw_ptr_alignment(const char *label, const char *kind,
                                    double *raw, void *ptr, const int shift) {
  if (fft_lib_backend_in_use() != FFT_LIB_FFTW) {
    return 0;
  }
  const bool has_distinct_alignment =
      (fftw_alignment_of(raw) != fftw_alignment_of(raw + 1));
  if (has_distinct_alignment &&
      ((fftw_alignment_of((double *)ptr) != 0) != (shift != 0))) {
    printf("%s %s unexpected alignment shift=%d\n", label, kind, shift);
    return 1;
  }
  return 0;
}
#endif

/*******************************************************************************
 * \brief Test threaded 3D C2C, out-of-place R2C/C2R, and in-place R2C/C2R
 *        transforms at a given double-precision pointer alignment offset.
 * \param shift Element offset in doubles (0 = aligned, 1 = +8B misaligned).
 * \return Number of errors detected.
 ******************************************************************************/
static int run_3d_local_threaded_cases(const int shift) {
  int errors = 0;
  const double two_pi = 2.0 * acos(-1.0);
  const char *label = (shift != 0) ? "UNALIGNED" : "ALIGNED";
  const int sizes[4][3] = {
      {3, 3, 257},
      {6, 4, 129},
      {3, 3, 129},
      {6, 4, 128},
  };
  const int batch_counts[2] = {5, 1};

  for (int s = 0; s < 4; s++) {
    const int *fft_size = sizes[s];
    const int volume = fft_size[0] * fft_size[1] * fft_size[2];
    const int half = fft_size[2] / 2 + 1;
    const int complex_volume = fft_size[0] * fft_size[1] * half;
    const int padded_real_volume = 2 * complex_volume;
    const double tol = 1.0E-8 * (double)volume;

    for (int b = 0; b < 2; b++) {
      const int number_of_ffts = batch_counts[b];
      const size_t total_c = (size_t)volume * (size_t)number_of_ffts;
      const size_t total_r = (size_t)volume * (size_t)number_of_ffts;
      const size_t total_rc = (size_t)complex_volume * (size_t)number_of_ffts;
      const size_t total_padded_r =
          (size_t)padded_real_volume * (size_t)number_of_ffts;

      double *c_in_raw = NULL, *c_out_raw = NULL;
      double complex *c_ref = NULL, *c_out_ref = NULL;
      fft_allocate_double(2 * (int)total_c + 8, &c_in_raw);
      fft_allocate_double(2 * (int)total_c + 8, &c_out_raw);
      fft_allocate_complex((int)total_c, &c_ref);
      fft_allocate_complex((int)total_c, &c_out_ref);
      double complex *c_in = (double complex *)(c_in_raw + shift);
      double complex *c_out = (double complex *)(c_out_raw + shift);
#if defined(__FFTW3)
      errors +=
          check_fftw_ptr_alignment(label, "C2C in", c_in_raw, c_in, shift);
      errors +=
          check_fftw_ptr_alignment(label, "C2C out", c_out_raw, c_out, shift);
#endif

      for (int batch = 0; batch < number_of_ffts; batch++) {
        for (int x = 0; x < fft_size[0]; x++) {
          for (int y = 0; y < fft_size[1]; y++) {
            for (int z = 0; z < fft_size[2]; z++) {
              const int idx =
                  fft3d_index(fft_size, x, y, z, batch, number_of_ffts, false);
              const double phase =
                  two_pi * ((double)x / (double)fft_size[0] +
                            2.0 * (double)y / (double)fft_size[1] +
                            (double)z / (double)fft_size[2]);
              c_in[idx] = (1.0 + 0.25 * (double)batch) * cexp(I * phase);
              c_ref[idx] = c_in[idx];
            }
          }
        }
      }
      for (size_t i = 0; i < total_c; i++) {
        c_out[i] = (-2.5 + 0.1 * (double)(i % 31)) +
                   I * (1.25 - 0.07 * (double)(i % 29));
        c_out_ref[i] = c_out[i];
      }
      fft_register_3d_local(true, fft_size, number_of_ffts, false, false, c_in,
                            c_out);
      fft_register_3d_local(false, fft_size, number_of_ffts, false, false,
                            c_out, c_in);
      if (memcmp(c_in, c_ref, total_c * sizeof(double complex)) != 0 ||
          memcmp(c_out, c_out_ref, total_c * sizeof(double complex)) != 0) {
        printf("%s LIVE C2C register clobber s=%d b=%d\n", label, s, b);
        errors++;
      }
      fft_3d_local(true, fft_size, number_of_ffts, false, false, c_in, c_out);
      for (int batch = 0; batch < number_of_ffts; batch++) {
        const int peak =
            fft3d_index(fft_size, 1, 2, 1, batch, number_of_ffts, false);
        const double complex expected =
            (1.0 + 0.25 * (double)batch) * (double)volume;
        const double perr = cabs(c_out[peak] - expected);
        const int zero_idx =
            fft3d_index(fft_size, 0, 0, 0, batch, number_of_ffts, false);
        const double zerr = cabs(c_out[zero_idx]);
        if (!isfinite(perr) || perr > tol || !isfinite(zerr) || zerr > tol) {
          printf("%s C2C spectrum error s=%d b=%d batch=%d perr=%g zerr=%g\n",
                 label, s, b, batch, perr, zerr);
          errors++;
          break;
        }
      }
      fft_3d_local(false, fft_size, number_of_ffts, false, false, c_out, c_in);
      for (size_t i = 0; i < total_c; i++) {
        const double err = cabs(c_in[i] - (double)volume * c_ref[i]);
        if (!isfinite(err) || err > tol) {
          printf("%s C2C roundtrip s=%d b=%d idx=%zu err=%g\n", label, s, b, i,
                 err);
          errors++;
          break;
        }
      }

      fft_free_double(c_in_raw);
      fft_free_double(c_out_raw);
      fft_free_complex(c_ref);
      fft_free_complex(c_out_ref);

      double *r_in_raw = NULL, *r_ref = NULL, *r_out_raw = NULL;
      double complex *r_out_ref = NULL;
      fft_allocate_double((int)total_r + 8, &r_in_raw);
      fft_allocate_double((int)total_r, &r_ref);
      fft_allocate_double(2 * (int)total_rc + 8, &r_out_raw);
      fft_allocate_complex((int)total_rc, &r_out_ref);
      double *r_in = r_in_raw + shift;
      double complex *r_out = (double complex *)(r_out_raw + shift);
#if defined(__FFTW3)
      errors +=
          check_fftw_ptr_alignment(label, "R2C in", r_in_raw, r_in, shift);
      errors +=
          check_fftw_ptr_alignment(label, "R2C out", r_out_raw, r_out, shift);
#endif

      for (int batch = 0; batch < number_of_ffts; batch++) {
        for (int x = 0; x < fft_size[0]; x++) {
          for (int y = 0; y < fft_size[1]; y++) {
            for (int z = 0; z < fft_size[2]; z++) {
              const int idx =
                  fft3d_index(fft_size, x, y, z, batch, number_of_ffts, false);
              const double phase = two_pi * ((double)x / (double)fft_size[0] +
                                             (double)z / (double)fft_size[2]);
              r_in[idx] = (1.0 + 0.25 * (double)batch) * cos(phase);
              r_ref[idx] = r_in[idx];
            }
          }
        }
      }
      for (size_t i = 0; i < total_rc; i++) {
        r_out[i] = (3.25 - 0.13 * (double)(i % 23)) +
                   I * (-1.75 + 0.09 * (double)(i % 19));
        r_out_ref[i] = r_out[i];
      }
      fft_register_3d_r2c_local(fft_size, number_of_ffts, false, false, r_in,
                                r_out);
      fft_register_3d_c2r_local(fft_size, number_of_ffts, false, false, r_out,
                                r_in);
      if (memcmp(r_in, r_ref, total_r * sizeof(double)) != 0 ||
          memcmp(r_out, r_out_ref, total_rc * sizeof(double complex)) != 0) {
        printf("%s LIVE R2C register clobber s=%d b=%d\n", label, s, b);
        errors++;
      }
      fft_3d_r2c_local(fft_size, number_of_ffts, false, false, r_in, r_out);
      for (int batch = 0; batch < number_of_ffts; batch++) {
        const int peak = fft3d_index_complex(fft_size, 1, 0, 1, batch,
                                             number_of_ffts, false);
        const int swap_idx = fft3d_index_complex(fft_size, 0, 1, 1, batch,
                                                 number_of_ffts, false);
        const double complex expected =
            0.5 * (1.0 + 0.25 * (double)batch) * (double)volume;
        const double perr = cabs(r_out[peak] - expected);
        const double serr = cabs(r_out[swap_idx]);
        if (!isfinite(perr) || perr > tol || !isfinite(serr) || serr > tol) {
          printf("%s R2C out-of-place spectrum s=%d b=%d batch=%d perr=%g "
                 "serr=%g\n",
                 label, s, b, batch, perr, serr);
          errors++;
          break;
        }
      }
      fft_3d_c2r_local(fft_size, number_of_ffts, false, false, r_out, r_in);
      for (size_t i = 0; i < total_r; i++) {
        const double err = fabs(r_in[i] - (double)volume * r_ref[i]);
        if (!isfinite(err) || err > tol) {
          printf("%s R2C out-of-place roundtrip s=%d b=%d idx=%zu err=%g\n",
                 label, s, b, i, err);
          errors++;
          break;
        }
      }

      fft_free_double(r_in_raw);
      fft_free_double(r_ref);
      fft_free_double(r_out_raw);
      fft_free_complex(r_out_ref);

      double *ip_raw = NULL, *ip_ref = NULL;
      fft_allocate_double((int)total_padded_r + 8, &ip_raw);
      fft_allocate_double((int)total_padded_r, &ip_ref);
      double *ip_r = ip_raw + shift;
      double complex *ip_c = (double complex *)ip_r;
#if defined(__FFTW3)
      errors +=
          check_fftw_ptr_alignment(label, "INPLACE R2C", ip_raw, ip_r, shift);
#endif

      for (size_t i = 0; i < total_padded_r; i++) {
        ip_r[i] = -7.5 + 0.11 * (double)(i % 37);
      }
      for (int batch = 0; batch < number_of_ffts; batch++) {
        for (int x = 0; x < fft_size[0]; x++) {
          for (int y = 0; y < fft_size[1]; y++) {
            for (int z = 0; z < fft_size[2]; z++) {
              const int pidx = fft3d_index_padded(fft_size, x, y, z, batch,
                                                  number_of_ffts, false);
              const int ridx =
                  fft3d_index(fft_size, x, y, z, batch, number_of_ffts, false);
              const double phase = two_pi * ((double)x / (double)fft_size[0] +
                                             (double)z / (double)fft_size[2]);
              ip_r[pidx] = (1.0 + 0.25 * (double)batch) * cos(phase) +
                           0.15 * sin(0.03 * (double)(ridx % 67));
            }
          }
        }
      }
      memcpy(ip_ref, ip_r, total_padded_r * sizeof(double));
      fft_register_3d_r2c_local(fft_size, number_of_ffts, false, false, ip_r,
                                ip_c);
      fft_register_3d_c2r_local(fft_size, number_of_ffts, false, false, ip_c,
                                ip_r);
      if (memcmp(ip_r, ip_ref, total_padded_r * sizeof(double)) != 0) {
        printf("%s LIVE INPLACE R2C register clobber s=%d b=%d\n", label, s, b);
        errors++;
        goto next_inplace_iter;
      }
      for (int batch = 0; batch < number_of_ffts; batch++) {
        for (int x = 0; x < fft_size[0]; x++) {
          for (int y = 0; y < fft_size[1]; y++) {
            for (int z = 0; z < fft_size[2]; z++) {
              const int pidx = fft3d_index_padded(fft_size, x, y, z, batch,
                                                  number_of_ffts, false);
              const double phase = two_pi * ((double)x / (double)fft_size[0] +
                                             (double)z / (double)fft_size[2]);
              ip_r[pidx] = (1.0 + 0.25 * (double)batch) * cos(phase);
            }
          }
        }
      }
      fft_3d_r2c_local(fft_size, number_of_ffts, false, false, ip_r, ip_c);
      for (int batch = 0; batch < number_of_ffts; batch++) {
        const int peak = fft3d_index_complex(fft_size, 1, 0, 1, batch,
                                             number_of_ffts, false);
        const int swap_idx = fft3d_index_complex(fft_size, 0, 1, 1, batch,
                                                 number_of_ffts, false);
        const double complex expected =
            0.5 * (1.0 + 0.25 * (double)batch) * (double)volume;
        const double perr = cabs(ip_c[peak] - expected);
        const double serr = cabs(ip_c[swap_idx]);
        if (!isfinite(perr) || perr > tol || !isfinite(serr) || serr > tol) {
          printf("%s INPLACE R2C spectrum s=%d b=%d batch=%d perr=%g serr=%g\n",
                 label, s, b, batch, perr, serr);
          errors++;
          goto next_inplace_iter;
        }
      }
      fft_3d_c2r_local(fft_size, number_of_ffts, false, false, ip_c, ip_r);
      for (int batch = 0; batch < number_of_ffts; batch++) {
        for (int x = 0; x < fft_size[0]; x++) {
          for (int y = 0; y < fft_size[1]; y++) {
            for (int z = 0; z < fft_size[2]; z++) {
              const int pidx = fft3d_index_padded(fft_size, x, y, z, batch,
                                                  number_of_ffts, false);
              const double phase = two_pi * ((double)x / (double)fft_size[0] +
                                             (double)z / (double)fft_size[2]);
              const double expected =
                  (double)volume * (1.0 + 0.25 * (double)batch) * cos(phase);
              const double err = fabs(ip_r[pidx] - expected);
              if (!isfinite(err) || err > tol) {
                printf("%s INPLACE R2C roundtrip s=%d b=%d err=%g\n", label, s,
                       b, err);
                errors++;
                goto next_inplace_iter;
              }
            }
          }
        }
      }
    next_inplace_iter:
      fft_free_double(ip_raw);
      fft_free_double(ip_ref);
    }
  }
  return errors;
}

/*******************************************************************************
 * \brief Test +8B misaligned 1D and 2D C2C/R2C/C2R live-buffer preservation
 *        and roundtrip accuracy.
 ******************************************************************************/
static int test_1d_2d_unaligned(void) {
  int errors = 0;
  const int n1 = 15, s2[2] = {6, 9}, batch = 5;
  for (int dim = 1; dim <= 2; dim++) {
    const int vol = (dim == 1) ? n1 : s2[0] * s2[1];
    const int half = (dim == 1 ? n1 : s2[1]) / 2 + 1;
    const int c_vol = (dim == 1) ? half : s2[0] * half;
    const int nc = vol * batch, nrc = c_vol * batch;
    const double tol = 1.0E-8 * (double)vol;
    double *cin_raw = NULL, *cout_raw = NULL;
    double complex *cin_ref = NULL, *cout_ref = NULL;
    fft_allocate_double(2 * nc + 8, &cin_raw);
    fft_allocate_double(2 * nc + 8, &cout_raw);
    fft_allocate_complex(nc, &cin_ref);
    fft_allocate_complex(nc, &cout_ref);
    double complex *cin = (double complex *)(cin_raw + 1);
    double complex *cout = (double complex *)(cout_raw + 1);
#if defined(__FFTW3)
    errors +=
        check_fftw_ptr_alignment("UNALIGNED", "1D/2D C2C in", cin_raw, cin, 1);
    errors += check_fftw_ptr_alignment("UNALIGNED", "1D/2D C2C out", cout_raw,
                                       cout, 1);
#endif
    for (int i = 0; i < nc; i++) {
      cin[i] = cexp(I * (0.11 * (double)(i + 1)));
      cout[i] = (-1.5 + 0.07 * (double)(i % 19)) +
                I * (0.75 - 0.05 * (double)(i % 17));
      cin_ref[i] = cin[i];
      cout_ref[i] = cout[i];
    }
    if (dim == 1) {
      fft_register_1d_local(true, n1, batch, false, false, n1, n1, cin, cout);
      fft_register_1d_local(false, n1, batch, false, false, n1, n1, cout, cin);
    } else {
      fft_register_2d_local(true, s2, batch, false, false, cin, cout);
      fft_register_2d_local(false, s2, batch, false, false, cout, cin);
    }
    if (memcmp(cin, cin_ref, (size_t)nc * sizeof(double complex)) != 0 ||
        memcmp(cout, cout_ref, (size_t)nc * sizeof(double complex)) != 0) {
      printf("UNALIGNED LIVE %dD C2C register clobber\n", dim);
      errors++;
    }
    if (dim == 1) {
      fft_1d_local(true, n1, batch, false, false, n1, n1, cin, cout);
      fft_1d_local(false, n1, batch, false, false, n1, n1, cout, cin);
    } else {
      fft_2d_local(true, s2, batch, false, false, cin, cout);
      fft_2d_local(false, s2, batch, false, false, cout, cin);
    }
    for (int i = 0; i < nc; i++) {
      const double err = cabs(cin[i] - (double)vol * cin_ref[i]);
      if (!isfinite(err) || err > tol) {
        printf("UNALIGNED %dD C2C roundtrip idx=%d err=%g\n", dim, i, err);
        errors++;
        break;
      }
    }
    fft_free_double(cin_raw);
    fft_free_double(cout_raw);
    fft_free_complex(cin_ref);
    fft_free_complex(cout_ref);

    double *rin_raw = NULL, *rin_ref = NULL, *rout_raw = NULL;
    double complex *rout_ref = NULL;
    fft_allocate_double(nc + 8, &rin_raw);
    fft_allocate_double(nc, &rin_ref);
    fft_allocate_double(2 * nrc + 8, &rout_raw);
    fft_allocate_complex(nrc, &rout_ref);
    double *rin = rin_raw + 1;
    double complex *rout = (double complex *)(rout_raw + 1);
#if defined(__FFTW3)
    errors +=
        check_fftw_ptr_alignment("UNALIGNED", "1D/2D R2C in", rin_raw, rin, 1);
    errors += check_fftw_ptr_alignment("UNALIGNED", "1D/2D R2C out", rout_raw,
                                       rout, 1);
#endif
    for (int i = 0; i < nc; i++) {
      rin[i] = sin(0.13 * (double)(i + 1)) + 0.25 * cos(0.07 * (double)(i + 3));
      rin_ref[i] = rin[i];
    }
    for (int i = 0; i < nrc; i++) {
      rout[i] = (2.25 - 0.09 * (double)(i % 23)) +
                I * (-0.75 + 0.06 * (double)(i % 13));
      rout_ref[i] = rout[i];
    }
    if (dim == 1) {
      fft_register_1d_r2c_local(n1, batch, false, false, n1, half, rin, rout);
      fft_register_1d_c2r_local(n1, batch, false, false, half, n1, rout, rin);
    } else {
      fft_register_2d_r2c_local(s2, batch, false, false, rin, rout);
      fft_register_2d_c2r_local(s2, batch, false, false, rout, rin);
    }
    if (memcmp(rin, rin_ref, (size_t)nc * sizeof(double)) != 0 ||
        memcmp(rout, rout_ref, (size_t)nrc * sizeof(double complex)) != 0) {
      printf("UNALIGNED LIVE %dD R2C register clobber\n", dim);
      errors++;
    }
    if (dim == 1) {
      fft_1d_r2c_local(n1, batch, false, false, n1, half, rin, rout);
      fft_1d_c2r_local(n1, batch, false, false, half, n1, rout, rin);
    } else {
      fft_2d_r2c_local(s2, batch, false, false, rin, rout);
      fft_2d_c2r_local(s2, batch, false, false, rout, rin);
    }
    for (int i = 0; i < nc; i++) {
      const double err = fabs(rin[i] - (double)vol * rin_ref[i]);
      if (!isfinite(err) || err > tol) {
        printf("UNALIGNED %dD R2C roundtrip idx=%d err=%g\n", dim, i, err);
        errors++;
        break;
      }
    }
    fft_free_double(rin_raw);
    fft_free_double(rin_ref);
    fft_free_double(rout_raw);
    fft_free_complex(rout_ref);
  }
  return errors;
}

/*******************************************************************************
 * \brief Test key buffer sizing, unaligned key tracking, and aligned/+8B
 *        misaligned threaded 3D C2C/R2C/C2R transforms.
 ******************************************************************************/
int fft_test_3d_local_threaded_r2c(void) {
  int errors = 0;

#if defined(__FFTW3)
  errors += test_key_buffer_sizes();
  {
    const int k_size[3] = {6, 4, 129};
    const int k_batch = 5;
    const size_t real_elems =
        (size_t)k_size[0] * (size_t)k_size[1] * (size_t)k_size[2] * k_batch;
    const size_t half = (size_t)(k_size[2] / 2 + 1);
    const size_t complex_elems =
        (size_t)k_size[0] * (size_t)k_size[1] * half * k_batch;
    fft_key_t key;

    get_key_3d(true, k_size, k_batch, false, false, 1, false, key);
    if (is_key_unaligned(key))
      errors++;
    set_key_unaligned(key, true);
    if (!is_key_unaligned(key))
      errors++;
    errors += check_key_sizes("UNALIGNED 3D C2C", key, real_elems, real_elems);
    set_key_unaligned(key, false);
    if (is_key_unaligned(key))
      errors++;

    get_key_3d_r2c(true, k_size, k_batch, false, false, 1, false, key);
    set_key_unaligned(key, true);
    if (!is_key_unaligned(key))
      errors++;
    errors +=
        check_key_sizes("UNALIGNED 3D R2C", key, real_elems, complex_elems);
  }
#endif

  errors += run_3d_local_threaded_cases(0);
  errors += run_3d_local_threaded_cases(1);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend (1-3D).
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_local() {
  int errors = 0;

  clock_t begin = clock();
  errors += fft_test_1d_local_low(15, 13, true, true);
  errors += fft_test_1d_local_low(9, 11, true, false);
  errors += fft_test_1d_local_low(10, 14, false, true);
  errors += fft_test_1d_local_low(14, 13, false, false);

  errors += fft_test_1d_local_inplace_low(15, 13, true);
  errors += fft_test_1d_local_inplace_low(14, 13, false);

  errors += fft_test_1d_local_r2c_low(15, 13, true, false);
  errors += fft_test_1d_local_r2c_low(9, 11, false, false);
  errors += fft_test_1d_local_r2c_low(10, 14, false, true);
  errors += fft_test_1d_local_r2c_low(14, 13, true, true);

  errors += fft_test_1d_local_r2c_inplace_low(15, 11, false);
  errors += fft_test_1d_local_r2c_inplace_low(14, 13, true);

  errors += fft_test_2d_local_low((const int[2]){10, 10}, 10, true, true);
  errors += fft_test_2d_local_low((const int[2]){8, 9}, 10, true, false);
  errors += fft_test_2d_local_low((const int[2]){7, 10}, 11, false, true);
  errors += fft_test_2d_local_low((const int[2]){6, 7}, 10, false, false);

  errors += fft_test_2d_local_inplace_low((const int[2]){8, 9}, 10, true);
  errors += fft_test_2d_local_inplace_low((const int[2]){7, 10}, 11, false);

  errors += fft_test_2d_local_r2c_low((const int[2]){10, 10}, 10, true, true);
  errors += fft_test_2d_local_r2c_low((const int[2]){8, 9}, 10, true, false);
  errors += fft_test_2d_local_r2c_low((const int[2]){7, 10}, 10, false, true);
  errors += fft_test_2d_local_r2c_low((const int[2]){6, 7}, 11, false, false);

  errors += fft_test_2d_local_r2c_inplace_low((const int[2]){8, 9}, 10, true);
  errors += fft_test_2d_local_r2c_inplace_low((const int[2]){7, 10}, 10, false);

  // Reduce tests to ca 10 per set
  errors += fft_test_3d_local_low((const int[3]){8, 8, 8}, 10, false, false);
  errors += fft_test_3d_local_low((const int[3]){7, 5, 3}, 10, true, true);

  errors += fft_test_3d_local_inplace_low((const int[3]){8, 8, 8}, 10, false);
  errors += fft_test_3d_local_inplace_low((const int[3]){7, 5, 3}, 10, true);

  errors +=
      fft_test_3d_local_r2c_low((const int[3]){8, 8, 8}, 10, false, false);
  errors += fft_test_3d_local_r2c_low((const int[3]){7, 5, 3}, 10, true, true);

  errors +=
      fft_test_3d_local_r2c_inplace_low((const int[3]){8, 8, 8}, 10, false);
  errors +=
      fft_test_3d_local_r2c_inplace_low((const int[3]){7, 5, 3}, 10, true);

  errors += fft_test_1d_local_omp();
  errors += fft_test_1d_local_omp_r2c();
  errors += fft_test_2d_local_omp();
  errors += fft_test_2d_local_omp_r2c();
  errors += fft_test_3d_local_omp();
  errors += fft_test_3d_local_omp_r2c();
  errors += test_1d_2d_unaligned();
  errors += fft_test_3d_local_threaded_r2c();

  clock_t end = clock();
  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0)
    printf("Time to test local FFTs: %f\n",
           (double)(end - begin) / CLOCKS_PER_SEC);

  return errors;
}

// EOF
