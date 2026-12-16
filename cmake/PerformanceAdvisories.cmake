#!-------------------------------------------------------------------------------------------------!
#!   CP2K Performance Advisories                                                                   !
#!   Library-first policy: point users at mature libraries and compiler flags they left off       !
#!   instead of building custom fallback code. Configure-time STATUS messages only.               !
#!-------------------------------------------------------------------------------------------------!

function(cp2k_report_performance_advisories)
  set(_advice "")

  if(CP2K_USE_MPI AND NOT CP2K_USE_ELPA AND NOT CP2K_USE_DLAF)
    list(APPEND _advice
         "ELPA/DLA-Future are OFF in MPI build: dense eigensolvers use ScaLAPACK only (-DCP2K_USE_ELPA=ON or -DCP2K_USE_DLAF=ON)")
  endif()
  if(NOT CP2K_USE_LIBXSMM)
    list(APPEND _advice
         "LIBXSMM is OFF: no JIT small-GEMM kernels (-DCP2K_USE_LIBXS=ON -DCP2K_USE_LIBXSMM=ON)")
  endif()
  if(NOT CP2K_USE_FFTW3)
    list(APPEND _advice "FFTW3 is OFF: FFTs fall back to built-in FFTSG (-DCP2K_USE_FFTW3=ON)")
  endif()

  string(TOUPPER "${CMAKE_BUILD_TYPE}" _btype)
  if(_btype STREQUAL "RELEASE")
    if(NOT CP2K_MLIR_MCPU)
      list(APPEND _advice
           "CP2K_MLIR_MCPU is empty: MLIR AOT kernels use the portable ${CP2K_MLIR_TARGET} ISA baseline (-DCP2K_MLIR_MCPU=native for host-tuned kernels)")
    endif()
    foreach(_lang IN ITEMS C CXX Fortran)
      # GNU Release builds receive -march=native/-mcpu=native from CompilerConfiguration.cmake.
      if(CMAKE_${_lang}_COMPILER_ID AND NOT CMAKE_${_lang}_COMPILER_ID STREQUAL "GNU")
        set(_flags "${CMAKE_${_lang}_FLAGS} ${CMAKE_${_lang}_FLAGS_RELEASE}")
        if(NOT _flags MATCHES "(^| )(-march=|-mcpu=|-xHost|-x[A-Z]|-tp=|-hcpu=)")
          list(APPEND _advice
               "${_lang} compiler ${CMAKE_${_lang}_COMPILER_ID} has no -march/-mcpu in CMAKE_${_lang}_FLAGS (add a host ISA flag, e.g. -march=native)")
        endif()
      endif()
    endforeach()
  endif()

  if(_advice)
    message(STATUS "Performance advisories (optional, no fallback code is built):")
    foreach(_line IN LISTS _advice)
      message(STATUS "  - ${_line}")
    endforeach()
  endif()
endfunction()
