#!-------------------------------------------------------------------------------------------------!
#!   CP2K Build Performance & Resource-Aware Compilation Controls                                  !
#!   Orthogonal native CMake options with automatic host discovery and explicit overrides.         !
#!-------------------------------------------------------------------------------------------------!

include(CheckLinkerFlag)

# -------------------------------------------------------------------------------------------------
# 1. Dependency graph & incremental relink optimizations (Ninja / Makefiles)
# -------------------------------------------------------------------------------------------------
option(
  CP2K_OPTIMIZE_DEPENDENCIES
  "Allow CMake/Ninja to parallelize target compilations across non-Fortran static library links"
  ON)
if(CP2K_OPTIMIZE_DEPENDENCIES)
  set(CMAKE_OPTIMIZE_DEPENDENCIES ON)
endif()

option(
  CP2K_LINK_DEPENDS_NO_SHARED
  "Avoid relinking executables solely because libcp2k.so was relinked without interface changes"
  ON)
if(CP2K_LINK_DEPENDS_NO_SHARED AND BUILD_SHARED_LIBS)
  set(CMAKE_LINK_DEPENDS_NO_SHARED ON)
endif()

# Export compile_commands.json by default for clangd, clang-tidy, and IDE navigation.
if(NOT DEFINED CMAKE_EXPORT_COMPILE_COMMANDS OR CMAKE_EXPORT_COMPILE_COMMANDS STREQUAL "")
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# -------------------------------------------------------------------------------------------------
# 2. Automatic C/C++ compiler cache discovery (ccache / sccache)
#    Fortran is intentionally excluded because ccache does not reliably cache Fortran .mod files.
# -------------------------------------------------------------------------------------------------
set(CP2K_COMPILER_CACHE
    "auto"
    CACHE STRING "C/C++ compiler cache launcher (auto, ON, OFF)")
set_property(CACHE CP2K_COMPILER_CACHE PROPERTY STRINGS "auto" "ON" "OFF")

set(CP2K_RESOLVED_COMPILER_CACHE "off")
if(CMAKE_C_COMPILER_LAUNCHER OR CMAKE_CXX_COMPILER_LAUNCHER)
  set(CP2K_RESOLVED_COMPILER_CACHE
      "user (${CMAKE_C_COMPILER_LAUNCHER};${CMAKE_CXX_COMPILER_LAUNCHER})")
elseif(NOT CP2K_COMPILER_CACHE STREQUAL "OFF"
       AND NOT CP2K_COMPILER_CACHE STREQUAL "FALSE"
       AND NOT "$ENV{CCACHE_DISABLE}" MATCHES "^(1|true|TRUE|yes|YES)$")
  find_program(_cp2k_cache_exe NAMES ccache sccache)
  if(_cp2k_cache_exe)
    set(CMAKE_C_COMPILER_LAUNCHER "${_cp2k_cache_exe}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${_cp2k_cache_exe}")
    if(CP2K_USE_ACCEL MATCHES "CUDA" AND NOT CMAKE_CUDA_COMPILER_LAUNCHER)
      set(CMAKE_CUDA_COMPILER_LAUNCHER "${_cp2k_cache_exe}")
    endif()
    set(CP2K_RESOLVED_COMPILER_CACHE "${_cp2k_cache_exe} (C/CXX)")
  elseif(CP2K_COMPILER_CACHE STREQUAL "ON" OR CP2K_COMPILER_CACHE STREQUAL "TRUE")
    message(
      FATAL_ERROR
        "CP2K_COMPILER_CACHE=ON requested, but neither ccache nor sccache was found on PATH. "
        "Install ccache/sccache or set -DCP2K_COMPILER_CACHE=auto|OFF."
    )
  endif()
endif()

# -------------------------------------------------------------------------------------------------
# 3. Automatic fast linker selection (mold -> lld -> system default)
#    Respects explicit CMAKE_LINKER_TYPE or -fuse-ld= flags supplied by the user.
# -------------------------------------------------------------------------------------------------
set(CP2K_LINKER
    "auto"
    CACHE STRING "Linker selection (auto, default, mold, lld, gold, bfd)")
set_property(CACHE CP2K_LINKER PROPERTY STRINGS "auto" "default" "mold" "lld"
                                        "gold" "bfd")

set(_cp2k_user_linker_override FALSE)
if(CMAKE_LINKER_TYPE)
  set(_cp2k_user_linker_override TRUE)
endif()
foreach(_flag_var CMAKE_EXE_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS
                  CMAKE_MODULE_LINKER_FLAGS)
  if("${${_flag_var}}" MATCHES "-fuse-ld=")
    set(_cp2k_user_linker_override TRUE)
  endif()
endforeach()

set(CP2K_RESOLVED_LINKER "default")
if(_cp2k_user_linker_override AND CP2K_LINKER STREQUAL "auto")
  set(CP2K_RESOLVED_LINKER "user-override")
elseif(NOT CP2K_LINKER STREQUAL "default"
       AND NOT APPLE
       AND UNIX
       AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  if(CP2K_LINKER STREQUAL "auto")
    set(_cp2k_linker_candidates mold lld)
  else()
    set(_cp2k_linker_candidates "${CP2K_LINKER}")
  endif()

  foreach(_cand IN LISTS _cp2k_linker_candidates)
    set(_cand_prog "")
    if(_cand STREQUAL "mold")
      find_program(_cp2k_linker_prog_mold NAMES mold)
      set(_cand_prog "${_cp2k_linker_prog_mold}")
    elseif(_cand STREQUAL "lld")
      find_program(_cp2k_linker_prog_lld NAMES ld.lld lld)
      set(_cand_prog "${_cp2k_linker_prog_lld}")
    elseif(_cand STREQUAL "gold")
      find_program(_cp2k_linker_prog_gold NAMES ld.gold)
      set(_cand_prog "${_cp2k_linker_prog_gold}")
    elseif(_cand STREQUAL "bfd")
      find_program(_cp2k_linker_prog_bfd NAMES ld.bfd ld)
      set(_cand_prog "${_cp2k_linker_prog_bfd}")
    endif()

    if(_cand_prog)
      string(TOUPPER "${_cand}" _cand_upper)
      check_linker_flag(CXX "-fuse-ld=${_cand}"
                        CP2K_CXX_SUPPORTS_LD_${_cand_upper})
      check_linker_flag(Fortran "-fuse-ld=${_cand}"
                        CP2K_FORTRAN_SUPPORTS_LD_${_cand_upper})
      if(CP2K_CXX_SUPPORTS_LD_${_cand_upper}
         AND CP2K_FORTRAN_SUPPORTS_LD_${_cand_upper})
        add_link_options(
          "$<$<LINK_LANGUAGE:C,CXX,Fortran>:-fuse-ld=${_cand}>")
        set(CP2K_RESOLVED_LINKER "${_cand} (${_cand_prog})")
        break()
      endif()
    endif()
  endforeach()

  if(NOT CP2K_LINKER STREQUAL "auto"
     AND CP2K_RESOLVED_LINKER STREQUAL "default")
    message(
      FATAL_ERROR
        "CP2K_LINKER=${CP2K_LINKER} requested, but the linker was not found or is unsupported by both C++ and Fortran drivers. "
        "Install '${CP2K_LINKER}' or set -DCP2K_LINKER=auto|default."
    )
  endif()
endif()

# -------------------------------------------------------------------------------------------------
# 4. Resource-aware Ninja job pools (prevent link/compile OOM on laptops & CI runners)
# -------------------------------------------------------------------------------------------------
set(CP2K_LINK_JOBS
    "auto"
    CACHE STRING "Max concurrent link jobs under Ninja (auto, positive int, or 0 to disable)")
set(CP2K_COMPILE_JOBS
    "0"
    CACHE STRING "Optional Ninja compile job-pool cap (0 disables; useful on RAM-constrained hosts)")

set(CP2K_LINK_JOB_POOL "")
set(CP2K_COMPILE_JOB_POOL "")
if(CMAKE_GENERATOR MATCHES "Ninja")
  cmake_host_system_information(RESULT _cp2k_ram_mib
                                QUERY TOTAL_PHYSICAL_MEMORY)
  if(CP2K_LINK_JOBS STREQUAL "auto")
    if(_cp2k_ram_mib GREATER 0 AND _cp2k_ram_mib LESS 16384)
      set(_cp2k_eff_link_jobs 1)
    else()
      set(_cp2k_eff_link_jobs 2)
    endif()
  elseif(CP2K_LINK_JOBS MATCHES "^[0-9]+$")
    set(_cp2k_eff_link_jobs "${CP2K_LINK_JOBS}")
  else()
    message(
      FATAL_ERROR
        "Invalid CP2K_LINK_JOBS='${CP2K_LINK_JOBS}' (expected 'auto' or non-negative integer)."
    )
  endif()

  if(_cp2k_eff_link_jobs GREATER 0)
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS
                                        "cp2k_link=${_cp2k_eff_link_jobs}")
    set(CP2K_LINK_JOB_POOL "cp2k_link")
  endif()

  if(CP2K_COMPILE_JOBS MATCHES "^[0-9]+$")
    if(CP2K_COMPILE_JOBS GREATER 0)
      set_property(GLOBAL APPEND PROPERTY JOB_POOLS
                                          "cp2k_compile=${CP2K_COMPILE_JOBS}")
      set(CP2K_COMPILE_JOB_POOL "cp2k_compile")
    endif()
  else()
    message(
      FATAL_ERROR
        "Invalid CP2K_COMPILE_JOBS='${CP2K_COMPILE_JOBS}' (expected non-negative integer; 0 disables)."
    )
  endif()
endif()

message(
  STATUS
    "CP2K build performance: linker=${CP2K_RESOLVED_LINKER}, "
    "cache=${CP2K_RESOLVED_COMPILER_CACHE}, "
    "opt_deps=${CP2K_OPTIMIZE_DEPENDENCIES}, "
    "no_shared_relink=${CP2K_LINK_DEPENDS_NO_SHARED}, "
    "link_pool=${CP2K_LINK_JOB_POOL}")
