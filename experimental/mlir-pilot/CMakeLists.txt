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

# Host-neutral discovery for the Python interpreter providing official MLIR 20 Python bindings.
set(_default_mlir_python "")
if(DEFINED ENV{MLIR_PYTHON} AND EXISTS "$ENV{MLIR_PYTHON}")
  set(_default_mlir_python "$ENV{MLIR_PYTHON}")
else()
  set(_search_dir "${CMAKE_CURRENT_SOURCE_DIR}")
  while(TRUE)
    set(_cand "${_search_dir}/dependencies/mlir-20-python/.pixi/envs/default/bin/python3")
    if(EXISTS "${_cand}")
      set(_default_mlir_python "${_cand}")
      break()
    endif()
    get_filename_component(_parent "${_search_dir}" DIRECTORY)
    if(_parent STREQUAL _search_dir)
      break()
    endif()
    set(_search_dir "${_parent}")
  endwhile()
endif()
if(NOT _default_mlir_python)
  find_program(_default_mlir_python NAMES python3)
endif()

set(CP2K_MLIR_PYTHON
    "${_default_mlir_python}"
    CACHE FILEPATH "Python interpreter with official MLIR 20 Python bindings (import mlir.ir)")
set(CP2K_MLIR_TOOLCHAIN_BIN
    "$ENV{MLIR_TOOLCHAIN_BIN}"
    CACHE PATH "Optional coherent LLVM 20 bin/ prefix ({mlir-translate, opt, llc}); auto-discovered when empty")
set(CP2K_MLIR_ROOT
    "$ENV{MLIR_ROOT}"
    CACHE PATH "Optional self-contained LLVM/MLIR 20 root prefix; auto-discovered when empty")

# Derive AOT object outputs and generator dependencies from the single payload registry (`registry.py`).
set(_mlir_compiler_py "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/compile_mlir.py")
set(_mlir_registry_py "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/registry.py")
set(_mlir_build_script "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_mlir_kernels.sh")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_mlir_registry_py}")

set(_mlir_ir_dir "${CMAKE_CURRENT_BINARY_DIR}/ir")
execute_process(
  COMMAND "${CP2K_MLIR_PYTHON}" "${_mlir_compiler_py}" manifest --ir-dir "${_mlir_ir_dir}"
  OUTPUT_VARIABLE _mlir_manifest_out
  RESULT_VARIABLE _mlir_manifest_rc
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT _mlir_manifest_rc EQUAL 0)
  message(FATAL_ERROR
    "Failed to query MLIR payload manifest via '${CP2K_MLIR_PYTHON} ${_mlir_compiler_py} manifest'. "
    "Provision experimental/mlir-pilot/toolchain/pixi.toml or set -DCP2K_MLIR_PYTHON=...")
endif()

set(_mlir_objs "")
set(_mlir_deps "")
set(_mlir_abi_header "")
string(REGEX REPLACE "\r?\n" ";" _mlir_manifest_lines "${_mlir_manifest_out}")
foreach(_line IN LISTS _mlir_manifest_lines)
  if(_line MATCHES "^OBJ:(.+)$")
    list(APPEND _mlir_objs "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "^DEP:(.+)$")
    list(APPEND _mlir_deps "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "^HEADER:(.+)$")
    set(_mlir_abi_header "${CMAKE_MATCH_1}")
  endif()
endforeach()
if(NOT _mlir_objs)
  message(FATAL_ERROR "MLIR payload manifest returned no AOT object files.")
endif()

set(_mlir_env_args
  "MLIR_PYTHON=${CP2K_MLIR_PYTHON}"
  "TARGET=${CP2K_MLIR_PILOT_TARGET}"
  "MCPU=${CP2K_MLIR_PILOT_MCPU}"
)
if(CP2K_MLIR_TOOLCHAIN_BIN)
  list(APPEND _mlir_env_args "MLIR_TOOLCHAIN_BIN=${CP2K_MLIR_TOOLCHAIN_BIN}")
endif()
if(CP2K_MLIR_ROOT)
  list(APPEND _mlir_env_args "MLIR_ROOT=${CP2K_MLIR_ROOT}")
endif()

add_custom_command(
  OUTPUT ${_mlir_objs} ${_mlir_abi_header}
  COMMAND ${CMAKE_COMMAND} -E env
          ${_mlir_env_args}
          bash "${_mlir_build_script}" "${_mlir_ir_dir}"
  DEPENDS ${_mlir_deps}
  COMMENT "AOT compiling MLIR Regions 1-8 (vdW + XC/PBE + Grid + PW + Linalg + OT + Core) via MLIR Python bindings (${CP2K_MLIR_PILOT_TARGET}, ${CP2K_MLIR_PILOT_MCPU})"
  VERBATIM
)

add_custom_target(mlir_pilot_codegen DEPENDS ${_mlir_objs} ${_mlir_abi_header})

set_source_files_properties(
  ${_mlir_objs}
  PROPERTIES
    GENERATED TRUE
    EXTERNAL_OBJECT TRUE
)

add_library(mlir_pilot STATIC
  csrc/cp2k_mlir_vdw_bridge.cpp
  csrc/cp2k_mlir_grid_bridge.cpp
  ${_mlir_objs}
)
add_dependencies(mlir_pilot mlir_pilot_codegen)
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
    $<BUILD_INTERFACE:${_mlir_ir_dir}>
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
