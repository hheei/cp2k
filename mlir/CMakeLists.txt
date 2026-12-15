#!-------------------------------------------------------------------------------------------------!
#!   CP2K MLIR AOT Kernel Library — Isolated CMake Integration                                     !
#!   Opt-in via -DCP2K_USE_MLIR=ON (default OFF in top-level CMakeLists.txt).                      !
#!-------------------------------------------------------------------------------------------------!

cmake_minimum_required(VERSION 3.22)

project(cp2k_mlir LANGUAGES C CXX)

set(CP2K_MLIR_TARGET
    "auto"
    CACHE STRING "Schedule Library target (auto, x86_avx512, x86_avx2, arm_sve)")
set(CP2K_MLIR_MCPU
    ""
    CACHE STRING "Optional LLVM opt/llc -mcpu override (empty = portable target ISA: x86-64-v4/x86-64-v3/+sve; e.g. native, znver5, sapphirerapids)")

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
    "Provision mlir/toolchain/pixi.toml or set -DCP2K_MLIR_PYTHON=...")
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
  "TARGET=${CP2K_MLIR_TARGET}"
  "MCPU=${CP2K_MLIR_MCPU}"
)
if(CP2K_MLIR_TOOLCHAIN_BIN)
  list(APPEND _mlir_env_args "MLIR_TOOLCHAIN_BIN=${CP2K_MLIR_TOOLCHAIN_BIN}")
endif()
if(CP2K_MLIR_ROOT)
  list(APPEND _mlir_env_args "MLIR_ROOT=${CP2K_MLIR_ROOT}")
endif()

if(CP2K_MLIR_MCPU)
  set(_mlir_mcpu_label "${CP2K_MLIR_MCPU}")
else()
  set(_mlir_mcpu_label "portable")
endif()

add_custom_command(
  OUTPUT ${_mlir_objs} ${_mlir_abi_header}
  COMMAND ${CMAKE_COMMAND} -E env
          ${_mlir_env_args}
          bash "${_mlir_build_script}" "${_mlir_ir_dir}"
  DEPENDS ${_mlir_deps}
  COMMENT "AOT compiling CP2K MLIR kernels (vdW, XC/PBE, Grid, PW, Linalg, OT, Core PP) via MLIR Python bindings (target=${CP2K_MLIR_TARGET}, mcpu=${_mlir_mcpu_label})"
  VERBATIM
)

add_custom_target(cp2k_mlir_codegen DEPENDS ${_mlir_objs} ${_mlir_abi_header})

set_source_files_properties(
  ${_mlir_objs}
  PROPERTIES
    GENERATED TRUE
    EXTERNAL_OBJECT TRUE
)

add_library(cp2k_mlir STATIC
  csrc/cp2k_mlir_vdw_bridge.cpp
  csrc/cp2k_mlir_grid_bridge.cpp
  ${_mlir_objs}
)
add_dependencies(cp2k_mlir cp2k_mlir_codegen)
add_library(cp2k::mlir ALIAS cp2k_mlir)

set_target_properties(cp2k_mlir PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(cp2k_mlir
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/csrc>
    $<BUILD_INTERFACE:${_mlir_ir_dir}>
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(cp2k_mlir PRIVATE -Wall -Wextra)
endif()

if(TARGET OpenMP::OpenMP_CXX)
  target_link_libraries(cp2k_mlir PRIVATE OpenMP::OpenMP_CXX)
elseif(TARGET OpenMP::OpenMP_C)
  target_link_libraries(cp2k_mlir PRIVATE OpenMP::OpenMP_C)
endif()

find_library(_cp2k_mlir_math_lib m)
if(_cp2k_mlir_math_lib)
  target_link_libraries(cp2k_mlir PRIVATE ${_cp2k_mlir_math_lib})
endif()
