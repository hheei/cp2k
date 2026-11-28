#!-------------------------------------------------------------------------------------------------!
#!   CP2K: A general program to perform molecular dynamics simulations                             !
#!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                  !
#!                                                                                                 !
#!   SPDX-License-Identifier: GPL-2.0-or-later                                                     !
#!-------------------------------------------------------------------------------------------------!

cmake_minimum_required(VERSION 3.22)

project(libtric LANGUAGES C)

set(_tric_is_top_level FALSE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_tric_is_top_level TRUE)
endif()

option(TRIC_BUILD_SHARED "Build standalone libtric as a shared library" OFF)
option(TRIC_BUILD_TESTS "Build standalone libtric numerical tests" ${_tric_is_top_level})
option(TRIC_BLAS_ILP64 "Use 64-bit BLAS/LAPACK integer ABI" OFF)

set(_tric_use_ilp64 FALSE)
if(TRIC_BLAS_ILP64)
  set(_tric_use_ilp64 TRUE)
elseif(DEFINED CP2K_BLAS_INTERFACE AND CP2K_BLAS_INTERFACE MATCHES "64bits")
  set(_tric_use_ilp64 TRUE)
endif()

set(_tric_sources
  src/linalg.c
  src/topology.c
  src/rotation.c
  src/primitives.c
  src/dlc.c
  src/backend.c
  src/api.c
)

if(NOT _tric_is_top_level)
  # Include the objects in libcp2k, including when libcp2k is a static archive.
  add_library(tric OBJECT ${_tric_sources})
elseif(TRIC_BUILD_SHARED)
  add_library(tric SHARED ${_tric_sources})
else()
  add_library(tric STATIC ${_tric_sources})
endif()

add_library(cp2k::tric ALIAS tric)

set_target_properties(tric PROPERTIES
  C_STANDARD 17
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(tric
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(_tric_use_ilp64)
  target_compile_definitions(tric PRIVATE TRIC_BLAS_ILP64=1)
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(tric PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Link BLAS/LAPACK following CP2K's targets when embedded, or FindLAPACK standalone.
if(TARGET cp2k::LAPACK::lapack AND TARGET cp2k::BLAS::blas)
  target_link_libraries(tric PRIVATE cp2k::LAPACK::lapack cp2k::BLAS::blas)
elseif(TARGET LAPACK::LAPACK AND TARGET BLAS::BLAS)
  target_link_libraries(tric PRIVATE LAPACK::LAPACK BLAS::BLAS)
elseif(DEFINED CP2K_LAPACK_LINK_LIBRARIES OR DEFINED CP2K_BLAS_LINK_LIBRARIES)
  target_link_libraries(tric PRIVATE ${CP2K_LAPACK_LINK_LIBRARIES} ${CP2K_BLAS_LINK_LIBRARIES})
else()
  find_package(BLAS REQUIRED)
  find_package(LAPACK REQUIRED)
  target_link_libraries(tric PRIVATE LAPACK::LAPACK BLAS::BLAS)
endif()

find_library(TRIC_MATH_LIB m)
if(TRIC_MATH_LIB)
  target_link_libraries(tric PRIVATE ${TRIC_MATH_LIB})
endif()

include(GNUInstallDirs)
install(FILES README.md THIRD_PARTY.md
  DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/libtric)

if(_tric_is_top_level)
  install(TARGETS tric
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )
  install(FILES include/tric.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

if(TRIC_BUILD_TESTS)
  enable_testing()
  add_executable(test_tric_unit tests/test_tric_unit.c)
  set_target_properties(test_tric_unit PROPERTIES
    C_STANDARD 17
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_include_directories(test_tric_unit PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_link_libraries(test_tric_unit PRIVATE tric)
  if(TRIC_MATH_LIB)
    target_link_libraries(test_tric_unit PRIVATE ${TRIC_MATH_LIB})
  endif()
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    target_compile_options(test_tric_unit PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME tric_unit COMMAND test_tric_unit)

  add_executable(test_tric_golden tests/test_tric_golden.c)
  set_target_properties(test_tric_golden PROPERTIES
    C_STANDARD 17
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_include_directories(test_tric_golden PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_link_libraries(test_tric_golden PRIVATE tric)
  if(TRIC_MATH_LIB)
    target_link_libraries(test_tric_golden PRIVATE ${TRIC_MATH_LIB})
  endif()
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    target_compile_options(test_tric_golden PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME tric_golden COMMAND test_tric_golden)
endif()
