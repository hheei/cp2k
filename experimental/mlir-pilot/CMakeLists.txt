#!-------------------------------------------------------------------------------------------------!
#!   CP2K MLIR Optimization Island Pilot — Isolated CMake Integration                              !
#!   Opt-in only via -DCP2K_USE_MLIR_PILOT=ON (default OFF in top-level CMakeLists.txt).           !
#!-------------------------------------------------------------------------------------------------!

cmake_minimum_required(VERSION 3.22)

project(cp2k_mlir_pilot LANGUAGES C)

set(CP2K_MLIR_PILOT_SCHEDULE
    "${CMAKE_CURRENT_SOURCE_DIR}/mlir/vdw_energy_schedule.mlir"
    CACHE FILEPATH "Transform Dialect schedule for MLIR vdW_energy_half kernels")
set(CP2K_MLIR_PILOT_MCPU
    "native"
    CACHE STRING "Target CPU passed to LLVM opt/llc for AOT MLIR codegen")
set(CP2K_MLIR_ROOT
    "/home/chlo/.local/share/cp2k/dependencies/mlir-20/root"
    CACHE PATH "Optional local prefix containing usr/lib/llvm-20/bin/mlir-opt")

set(_mlir_ir_dir "${CMAKE_CURRENT_BINARY_DIR}/ir")
set(_mlir_obj "${_mlir_ir_dir}/vdw_energy_mlir.o")
set(_mlir_build_script "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_mlir_kernels.sh")
set(_mlir_payload "${CMAKE_CURRENT_SOURCE_DIR}/mlir/vdw_energy_payload.mlir")

add_custom_command(
  OUTPUT "${_mlir_obj}"
  COMMAND ${CMAKE_COMMAND} -E env
          "MLIR_ROOT=${CP2K_MLIR_ROOT}"
          "SCHEDULE=${CP2K_MLIR_PILOT_SCHEDULE}"
          "MCPU=${CP2K_MLIR_PILOT_MCPU}"
          bash "${_mlir_build_script}" "${_mlir_ir_dir}"
  DEPENDS "${_mlir_build_script}" "${_mlir_payload}" "${CP2K_MLIR_PILOT_SCHEDULE}"
  COMMENT "AOT compiling MLIR vdW_energy_half kernels (${CP2K_MLIR_PILOT_MCPU})"
  VERBATIM
)

set_source_files_properties(
  "${_mlir_obj}"
  PROPERTIES
    GENERATED TRUE
    EXTERNAL_OBJECT TRUE
)

add_library(mlir_pilot STATIC
  csrc/cp2k_mlir_vdw_bridge.c
  "${_mlir_obj}"
)
add_library(cp2k::mlir_pilot ALIAS mlir_pilot)

set_target_properties(mlir_pilot PROPERTIES
  C_STANDARD 17
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(mlir_pilot
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/csrc>
)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(mlir_pilot PRIVATE -Wall -Wextra)
endif()

if(TARGET OpenMP::OpenMP_C)
  target_link_libraries(mlir_pilot PRIVATE OpenMP::OpenMP_C)
endif()

find_library(_mlir_pilot_math_lib m)
if(_mlir_pilot_math_lib)
  target_link_libraries(mlir_pilot PRIVATE ${_mlir_pilot_math_lib})
endif()
