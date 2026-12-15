#!-------------------------------------------------------------------------------------------------!
#!   CP2K: A general program to perform molecular dynamics simulations                             !
#!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                  !
#!                                                                                                 !
#!   SPDX-License-Identifier: GPL-2.0-or-later                                                     !
#!-------------------------------------------------------------------------------------------------!

if(NOT TARGET fypp)
  add_custom_target(fypp) # common target for all fypp calls
endif()

# Use a system-provided fypp if available, otherwise the bundled one
find_program(
  FYPP_EXECUTABLE fypp
  DOC "The FYPP preprocessor"
  PATHS ../tools/build_utils)
if(NOT FYPP_EXECUTABLE)
  message(FATAL_ERROR "Failed to find the FYPP preprocessor.")
else()
  message(STATUS "FYPP preprocessor found.")
endif()

# https://gitlab.kitware.com/cmake/cmake/issues/18188
if((CMAKE_Fortran_COMPILER_ID STREQUAL "GNU") AND (CMAKE_VERSION
                                                   VERSION_GREATER_EQUAL 3.16))
  set(fypp_flags --line-numbering --line-marker-format=gfortran5)
endif()

option(
  CP2K_FYPP_SKIP_PLAIN
  "Compile Fortran .F files without fypp directives directly without invoking fypp"
  ON)

function(CP2K_RESOLVE_FYPP_SOURCE OUTVAR RELPATH)
  get_property(_resolved DIRECTORY PROPERTY "CP2K_FYPP_SRC_${RELPATH}")
  if(_resolved)
    set(${OUTVAR}
        "${_resolved}"
        PARENT_SCOPE)
  else()
    set(${OUTVAR}
        "${CMAKE_CURRENT_BINARY_DIR}/${RELPATH}"
        PARENT_SCOPE)
  endif()
endfunction()

function(ADD_FYPP_SOURCES OUTVAR)
  set(outfiles)
  set(_fypp_count 0)
  set(_direct_count 0)

  foreach(f ${ARGN})
    # first we might need to make the input file absolute
    get_filename_component(f "${f}" ABSOLUTE)
    get_filename_component(ext "${f}" EXT)
    # get the relative path of the file to the current source dir
    file(RELATIVE_PATH rf "${CMAKE_CURRENT_SOURCE_DIR}" "${f}")
    # set the output filename of fypped sources
    set(of "${CMAKE_CURRENT_BINARY_DIR}/${rf}")

    if("${f}" MATCHES "\\.F$")
      set(_needs_fypp TRUE)
      if(CP2K_FYPP_SKIP_PLAIN)
        file(READ "${f}" _fypp_src_content)
        if(NOT _fypp_src_content MATCHES "(^|\n)[ \t]*(#:|\\$:|@:|#!)|\\$\\{|@\\{")
          set(_needs_fypp FALSE)
        endif()
      endif()

      if(_needs_fypp)
        get_filename_component(d "${of}" PATH)
        if(NOT IS_DIRECTORY "${d}")
          file(MAKE_DIRECTORY "${d}")
        endif()
        list(APPEND outfiles "${of}")
        set_property(DIRECTORY PROPERTY "CP2K_FYPP_SRC_${rf}" "${of}")
        add_custom_command(
          OUTPUT "${of}"
          COMMAND ${Python_EXECUTABLE} ${FYPP_EXECUTABLE} ARGS ${fypp_flags}
                  "${f}" "${of}"
          MAIN_DEPENDENCY "${f}"
          VERBATIM)
        math(EXPR _fypp_count "${_fypp_count} + 1")
      else()
        list(APPEND outfiles "${f}")
        set_property(DIRECTORY PROPERTY "CP2K_FYPP_SRC_${rf}" "${f}")
        math(EXPR _direct_count "${_direct_count} + 1")
      endif()
    elseif("${f}" MATCHES "\\.h$")
      get_filename_component(d "${of}" PATH)
      if(NOT IS_DIRECTORY "${d}")
        file(MAKE_DIRECTORY "${d}")
      endif()
      list(APPEND outfiles "${of}")
      set_property(DIRECTORY PROPERTY "CP2K_FYPP_SRC_${rf}" "${of}")
      add_custom_command(
        OUTPUT "${of}"
        COMMAND ${Python_EXECUTABLE} ${FYPP_EXECUTABLE} ARGS "-F" "${f}" "${of}"
        DEPENDS "${f}")
    else()
      get_filename_component(d "${of}" PATH)
      if(NOT IS_DIRECTORY "${d}")
        file(MAKE_DIRECTORY "${d}")
      endif()
      configure_file("${f}" "${of}" COPYONLY)
    endif()
  endforeach()

  if(_fypp_count GREATER 0 OR _direct_count GREATER 0)
    message(
      STATUS
        "FYPP source routing (${OUTVAR}): ${_fypp_count} via fypp, ${_direct_count} direct Fortran"
    )
  endif()

  # set the output list in the calling scope
  set(${OUTVAR}
      ${outfiles}
      PARENT_SCOPE)
endfunction()
