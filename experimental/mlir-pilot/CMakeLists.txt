#!-------------------------------------------------------------------------------------------------!
#!   CP2K MLIR Optimization Island Pilot — Isolated CMake Integration                              !
#!   Opt-in only via -DCP2K_USE_MLIR_PILOT=ON (default OFF in top-level CMakeLists.txt).           !
#!-------------------------------------------------------------------------------------------------!

cmake_minimum_required(VERSION 3.22)

project(cp2k_mlir_pilot LANGUAGES C CXX)

set(CP2K_MLIR_PILOT_TARGET
    "x86_avx512"
    CACHE STRING "Schedule Library target (x86_avx512, x86_avx2, arm_sve)")
set(CP2K_MLIR_PILOT_MCPU
    "native"
    CACHE STRING "Target CPU passed to LLVM opt/llc for AOT MLIR codegen")
set(CP2K_MLIR_ROOT
    "/home/chlo/.local/share/cp2k/dependencies/mlir-20/root"
    CACHE PATH "Optional local prefix containing usr/lib/llvm-20/bin/mlir-opt")

set(_mlir_ir_dir "${CMAKE_CURRENT_BINARY_DIR}/ir")
set(_mlir_objs
    "${_mlir_ir_dir}/vdw_energy_mlir.o"
    "${_mlir_ir_dir}/vdw_q0_kernels_mlir.o"
    "${_mlir_ir_dir}/xc_gga_kernels_mlir.o"
    "${_mlir_ir_dir}/xc_libxc_kernels_mlir.o"
    "${_mlir_ir_dir}/xc_pbe_kernels_mlir.o"
    "${_mlir_ir_dir}/grid_move_center_mlir.o"
    "${_mlir_ir_dir}/grid_collocate_mlir.o"
    "${_mlir_ir_dir}/grid_integrate_mlir.o"
    "${_mlir_ir_dir}/pw_kernels_mlir.o"
    "${_mlir_ir_dir}/ot_kernels_mlir.o"
    "${_mlir_ir_dir}/core_kernels_mlir.o"
)
set(_mlir_build_script "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_mlir_kernels.sh")
set(_mlir_deps
    "${_mlir_build_script}"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/mlir_gen_common.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/mlir_math_ops.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/gen_vdw_payloads.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/gen_xc_payloads.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/gen_pbe_payloads.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/gen_grid_payloads.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/gen_pw_payloads.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/gen_ot_payloads.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/generators/gen_core_payloads.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/transforms/multi_consumer_fusion.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/transforms/producer_consumer_fusion.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/transforms/register_tiling.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/transforms/small_contraction.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/transforms/vector_reduction.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/transforms/masked_vectorization.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/transforms/buffer_elimination.sh"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/targets/${CP2K_MLIR_PILOT_TARGET}.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/targets/${CP2K_MLIR_PILOT_TARGET}.env"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/pipelines/cpu_compute_bound.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/pipelines/cpu_memory_bound.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/pipelines/cpu_masked_span.mlir"
)

add_custom_command(
  OUTPUT ${_mlir_objs}
  COMMAND ${CMAKE_COMMAND} -E env
          "MLIR_ROOT=${CP2K_MLIR_ROOT}"
          "TARGET=${CP2K_MLIR_PILOT_TARGET}"
          "MCPU=${CP2K_MLIR_PILOT_MCPU}"
          bash "${_mlir_build_script}" "${_mlir_ir_dir}"
  DEPENDS ${_mlir_deps}
  COMMENT "AOT compiling MLIR Regions 1-8 (vdW + XC + PBE + Grid + PW + OT + Core) kernels (${CP2K_MLIR_PILOT_TARGET}, ${CP2K_MLIR_PILOT_MCPU})"
  VERBATIM
)

set_source_files_properties(
  ${_mlir_objs}
  PROPERTIES
    GENERATED TRUE
    EXTERNAL_OBJECT TRUE
)

add_library(mlir_pilot STATIC
  csrc/cp2k_mlir_vdw_bridge.cpp
  csrc/cp2k_mlir_xc_bridge.cpp
  csrc/cp2k_mlir_grid_bridge.cpp
  csrc/cp2k_mlir_pw.cpp
  csrc/cp2k_mlir_ot.cpp
  csrc/cp2k_mlir_core.cpp
  ${_mlir_objs}
)
add_library(cp2k::mlir_pilot ALIAS mlir_pilot)

set_target_properties(mlir_pilot PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(mlir_pilot
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/csrc>
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(mlir_pilot PRIVATE -Wall -Wextra)
endif()

if(TARGET OpenMP::OpenMP_CXX)
  target_link_libraries(mlir_pilot PRIVATE OpenMP::OpenMP_CXX)
elseif(TARGET OpenMP::OpenMP_C)
  target_link_libraries(mlir_pilot PRIVATE OpenMP::OpenMP_C)
endif()

if(CP2K_USE_MPI AND TARGET MPI::MPI_CXX)
  target_compile_definitions(mlir_pilot PRIVATE __parallel)
  target_link_libraries(mlir_pilot PRIVATE MPI::MPI_CXX)
endif()

if(CP2K_USE_FFTW3_)
  target_compile_definitions(mlir_pilot PRIVATE __FFTW3)
  target_link_libraries(mlir_pilot PRIVATE cp2k::FFTW3::fftw3)
  if(CP2K_ENABLE_FFTW3_OPENMP_SUPPORT AND TARGET cp2k::FFTW3::fftw3_omp)
    target_compile_definitions(mlir_pilot PRIVATE CP2K_MLIR_PW_HAVE_FFTW_THREADS)
    target_link_libraries(mlir_pilot PRIVATE cp2k::FFTW3::fftw3_omp)
  elseif(CP2K_ENABLE_FFTW3_THREADS_SUPPORT AND TARGET cp2k::FFTW3::fftw3_threads)
    target_compile_definitions(mlir_pilot PRIVATE CP2K_MLIR_PW_HAVE_FFTW_THREADS)
    target_link_libraries(mlir_pilot PRIVATE cp2k::FFTW3::fftw3_threads)
  endif()
elseif(CP2K_USE_FFTW3_MKL_)
  target_compile_definitions(mlir_pilot PRIVATE __FFTW3)
  target_include_directories(mlir_pilot PRIVATE ${CP2K_FFTW3_INCLUDE_DIRS})
endif()

find_library(_mlir_pilot_math_lib m)
if(_mlir_pilot_math_lib)
  target_link_libraries(mlir_pilot PRIVATE ${_mlir_pilot_math_lib})
endif()
