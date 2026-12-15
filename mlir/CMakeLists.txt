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

# Host-neutral, environment-manager-agnostic discovery for Python with MLIR 20 bindings
# (matches mlir/schedule-library/_find_mlir_python.sh and tools/cp2k_dev_lib/env_doctor.py):
#   1. Explicit -DCP2K_MLIR_PYTHON=<path> or $MLIR_PYTHON override (fail clearly if invalid)
#   2. Active `python3` on PATH with `import mlir.ir` (honors activated Pixi/Conda/Spack/venv/modules)
#   3. Optional repo-provisioned `<ancestor>/dependencies/mlir-20-python/.pixi/envs/default/bin/python3`
set(_default_mlir_python "")
if(NOT DEFINED CP2K_MLIR_PYTHON OR CP2K_MLIR_PYTHON STREQUAL "")
  if(DEFINED ENV{MLIR_PYTHON} AND NOT "$ENV{MLIR_PYTHON}" STREQUAL "")
    if(NOT EXISTS "$ENV{MLIR_PYTHON}")
      message(FATAL_ERROR
        "Explicit MLIR_PYTHON='$ENV{MLIR_PYTHON}' does not exist. "
        "Provide a valid Python interpreter with 'mlir.ir' bindings or unset MLIR_PYTHON.")
    endif()
    set(_default_mlir_python "$ENV{MLIR_PYTHON}")
  endif()
  if(NOT _default_mlir_python)
    find_program(_path_python3 NAMES python3)
    if(_path_python3)
      execute_process(
        COMMAND "${_path_python3}" -c "import mlir.ir"
        RESULT_VARIABLE _path_py_mlir_rc
        OUTPUT_QUIET
        ERROR_QUIET
      )
      if(_path_py_mlir_rc EQUAL 0)
        set(_default_mlir_python "${_path_python3}")
      endif()
    endif()
  endif()
  if(NOT _default_mlir_python)
    set(_search_dir "${CMAKE_CURRENT_SOURCE_DIR}")
    while(TRUE)
      set(_cand "${_search_dir}/dependencies/mlir-20-python/.pixi/envs/default/bin/python3")
      if(EXISTS "${_cand}")
        execute_process(
          COMMAND "${_cand}" -c "import mlir.ir"
          RESULT_VARIABLE _cand_py_mlir_rc
          OUTPUT_QUIET
          ERROR_QUIET
        )
        if(_cand_py_mlir_rc EQUAL 0)
          set(_default_mlir_python "${_cand}")
          break()
        endif()
      endif()
      get_filename_component(_parent "${_search_dir}" DIRECTORY)
      if(_parent STREQUAL _search_dir)
        break()
      endif()
      set(_search_dir "${_parent}")
    endwhile()
  endif()
endif()

set(CP2K_MLIR_PYTHON
    "${_default_mlir_python}"
    CACHE FILEPATH "Python interpreter with official MLIR 20 Python bindings (import mlir.ir)")

if(NOT CP2K_MLIR_PYTHON)
  message(FATAL_ERROR
    "Python interpreter with official MLIR 20 bindings ('import mlir.ir') not found. "
    "Activate an environment providing mlir.ir, provision mlir/toolchain/pixi.toml "
    "('tools/cp2k-dev configure --mlir --setup-mlir'), or pass -DCP2K_MLIR_PYTHON=/path/to/python3.")
endif()
if(NOT EXISTS "${CP2K_MLIR_PYTHON}")
  message(FATAL_ERROR
    "CP2K_MLIR_PYTHON='${CP2K_MLIR_PYTHON}' does not exist. "
    "Pass a valid interpreter via -DCP2K_MLIR_PYTHON=/path/to/python3.")
endif()
execute_process(
  COMMAND "${CP2K_MLIR_PYTHON}" -c "import mlir.ir"
  RESULT_VARIABLE _mlir_py_check_rc
  ERROR_VARIABLE _mlir_py_check_err
  OUTPUT_QUIET
  ERROR_STRIP_TRAILING_WHITESPACE
)
if(NOT _mlir_py_check_rc EQUAL 0)
  message(FATAL_ERROR
    "CP2K_MLIR_PYTHON='${CP2K_MLIR_PYTHON}' cannot import 'mlir.ir' (exit ${_mlir_py_check_rc}): "
    "${_mlir_py_check_err}\n"
    "Activate an environment providing mlir-python-bindings == 20.1.7, run "
    "'tools/cp2k-dev configure --mlir --setup-mlir', or set -DCP2K_MLIR_PYTHON=/path/to/python3.")
endif()
set(CP2K_MLIR_TOOLCHAIN_BIN
    "$ENV{MLIR_TOOLCHAIN_BIN}"
    CACHE PATH "Optional coherent LLVM 20 bin/ prefix ({mlir-translate, opt, llc}); auto-discovered when empty")
set(CP2K_MLIR_ROOT
    "$ENV{MLIR_ROOT}"
    CACHE PATH "Optional self-contained LLVM/MLIR 20 root prefix; auto-discovered when empty")
set(CP2K_MLIR_CACHE_DIR
    "$ENV{CP2K_MLIR_CACHE_DIR}"
    CACHE PATH "Optional content-addressed MLIR AOT .o cache directory (empty disables caching)")

# Derive per-payload AOT object outputs, dependencies, and content-stable ABI header from `registry.py`.
set(_mlir_compiler_py "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/compile_mlir.py")
set(_mlir_registry_py "${CMAKE_CURRENT_SOURCE_DIR}/schedule-library/registry.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_mlir_registry_py}")

set(_mlir_ir_dir "${CMAKE_CURRENT_BINARY_DIR}/ir")
execute_process(
  COMMAND "${CP2K_MLIR_PYTHON}" "${_mlir_compiler_py}" manifest --per-payload --ir-dir "${_mlir_ir_dir}"
  OUTPUT_VARIABLE _mlir_manifest_out
  RESULT_VARIABLE _mlir_manifest_rc
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT _mlir_manifest_rc EQUAL 0)
  message(FATAL_ERROR
    "Failed to query MLIR payload manifest via '${CP2K_MLIR_PYTHON} ${_mlir_compiler_py} manifest --per-payload'. "
    "Provision mlir/toolchain/pixi.toml or set -DCP2K_MLIR_PYTHON=...")
endif()

set(_mlir_env_args "PYTHONDONTWRITEBYTECODE=1")
if(CP2K_MLIR_TOOLCHAIN_BIN)
  list(APPEND _mlir_env_args "MLIR_TOOLCHAIN_BIN=${CP2K_MLIR_TOOLCHAIN_BIN}")
endif()
if(CP2K_MLIR_ROOT)
  list(APPEND _mlir_env_args "MLIR_ROOT=${CP2K_MLIR_ROOT}")
endif()
if(CP2K_MLIR_CACHE_DIR)
  list(APPEND _mlir_env_args "CP2K_MLIR_CACHE_DIR=${CP2K_MLIR_CACHE_DIR}")
endif()

if(CP2K_MLIR_MCPU)
  set(_mlir_mcpu_label "${CP2K_MLIR_MCPU}")
else()
  set(_mlir_mcpu_label "portable")
endif()

set(_mlir_payload_names "")
set(_mlir_objs "")
set(_mlir_abi_header "")
set(_mlir_abi_stamp "")
set(_mlir_abi_deps "")
string(REGEX REPLACE "\r?\n" ";" _mlir_manifest_rows "${_mlir_manifest_out}")
foreach(_row IN LISTS _mlir_manifest_rows)
  if(_row MATCHES "^PAYLOAD:([^|]+)\\|(.+)$")
    set(_p_name "${CMAKE_MATCH_1}")
    set(_p_obj "${CMAKE_MATCH_2}")
    list(APPEND _mlir_payload_names "${_p_name}")
    set(_mlir_obj_${_p_name} "${_p_obj}")
    set(_mlir_deps_${_p_name} "")
    list(APPEND _mlir_objs "${_p_obj}")
  elseif(_row MATCHES "^PDEP:([^|]+)\\|(.+)$")
    list(APPEND _mlir_deps_${CMAKE_MATCH_1} "${CMAKE_MATCH_2}")
  elseif(_row MATCHES "^ABI_HEADER:([^|]+)\\|(.+)$")
    set(_mlir_abi_header "${CMAKE_MATCH_1}")
    set(_mlir_abi_stamp "${CMAKE_MATCH_2}")
  elseif(_row MATCHES "^ADEP:(.+)$")
    list(APPEND _mlir_abi_deps "${CMAKE_MATCH_1}")
  endif()
endforeach()
if(NOT _mlir_objs OR NOT _mlir_abi_header)
  message(FATAL_ERROR "MLIR per-payload manifest returned incomplete outputs.")
endif()

foreach(_p_name IN LISTS _mlir_payload_names)
  set(_p_obj "${_mlir_obj_${_p_name}}")
  set(_p_deps "${_mlir_deps_${_p_name}}")
  add_custom_command(
    OUTPUT "${_p_obj}"
    COMMAND ${CMAKE_COMMAND} -E env
            ${_mlir_env_args}
            "${CP2K_MLIR_PYTHON}" "${_mlir_compiler_py}" build
            --out-dir "${_mlir_ir_dir}"
            --target "${CP2K_MLIR_TARGET}"
            --mcpu "${CP2K_MLIR_MCPU}"
            --payload "${_p_name}"
            --jobs 1
            --no-dump-ir
            --no-asm-verify
            --skip-abi-header
    DEPENDS ${_p_deps}
    COMMENT "AOT compiling MLIR payload ${_p_name} (target=${CP2K_MLIR_TARGET}, mcpu=${_mlir_mcpu_label})"
    VERBATIM
  )
endforeach()

# Content-stable ABI header generation: always updates the stamp so Ninja restat=1 keeps
# no-op builds clean while leaving the header mtime untouched when declarations are unchanged.
add_custom_command(
  OUTPUT "${_mlir_abi_header}" "${_mlir_abi_stamp}"
  COMMAND ${CMAKE_COMMAND} -E env
          ${_mlir_env_args}
          "${CP2K_MLIR_PYTHON}" "${_mlir_compiler_py}" abi-header
          --target "${CP2K_MLIR_TARGET}"
          --mcpu "${CP2K_MLIR_MCPU}"
          --out "${_mlir_abi_header}"
          --stamp "${_mlir_abi_stamp}"
  DEPENDS ${_mlir_abi_deps}
  COMMENT "Checking/updating CP2K MLIR C ABI header (target=${CP2K_MLIR_TARGET}, mcpu=${_mlir_mcpu_label})"
  VERBATIM
)

add_custom_target(cp2k_mlir_abi DEPENDS "${_mlir_abi_header}" "${_mlir_abi_stamp}")
add_custom_target(cp2k_mlir_codegen DEPENDS ${_mlir_objs} "${_mlir_abi_header}" "${_mlir_abi_stamp}")
set(CP2K_MLIR_ABI_HEADER "${_mlir_abi_header}" PARENT_SCOPE)

set_source_files_properties(
  ${_mlir_objs}
  PROPERTIES
    GENERATED TRUE
    EXTERNAL_OBJECT TRUE
)

set_source_files_properties(
  csrc/cp2k_mlir_vdw_bridge.cpp
  csrc/cp2k_mlir_grid_bridge.cpp
  PROPERTIES
    OBJECT_DEPENDS "${_mlir_abi_header}"
)

add_library(cp2k_mlir STATIC
  csrc/cp2k_mlir_vdw_bridge.cpp
  csrc/cp2k_mlir_grid_bridge.cpp
  ${_mlir_objs}
)
add_dependencies(cp2k_mlir cp2k_mlir_abi)
add_library(cp2k::mlir ALIAS cp2k_mlir)

set_target_properties(cp2k_mlir PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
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
