#!/usr/bin/env bash
# Local CP2K worktrees: <root>/source/<branch>/worktree. Run from any directory.
set -euo pipefail
src=$(cd "$(dirname "$0")/../.." && pwd -P)
variant=$(dirname "$src")
profile=${variant##*/}
root=$(realpath "$variant/../..")
share=$(dirname "$root")
build=$variant/build
deps=$variant/deps
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-12}
export CCACHE_DIR="$variant/cache/ccache" CUDA_CACHE_PATH="$variant/cache/cuda"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$build" "$CCACHE_DIR" "$CUDA_CACHE_PATH"
exec 9>"$build/local.lock"
flock -n 9 || { echo "Build in progress: $profile" >&2; exit 1; }
export PATH=/usr/bin:/bin
unset LD_LIBRARY_PATH LIBRARY_PATH CPATH CMAKE_PREFIX_PATH PKG_CONFIG_PATH FC CC CXX FFLAGS CFLAGS CXXFLAGS
common=(-G Ninja -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
extra=()
case "$profile" in
  2026.2.1-debug|2026.2.1-cpu)
    cc=/usr/bin/gcc cxx=/usr/bin/g++ fc=/usr/bin/gfortran
    blas=/usr/lib/x86_64-linux-gnu/libopenblas.so
    lapack=$blas
    scalapack=/usr/lib/x86_64-linux-gnu/libscalapack-openmpi.so
    rpath="\$ORIGIN/../lib;$deps/lib"
    extra+=(-DCP2K_USE_ACCEL=NONE)
    if [[ $profile == 2026.2.1-debug ]]; then
      common+=(-DCMAKE_BUILD_TYPE=RelWithDebInfo)
      for lang in C CXX Fortran; do common+=("-DCMAKE_${lang}_FLAGS_RELWITHDEBINFO=-O1 -g"); done
      arch=''
    else
      common+=(-DCMAKE_BUILD_TYPE=Release)
      arch=-march=native
    fi
    farch=$arch ;;
  2026.2.1-amd-cuda)
    aocc=$share/aocc/5.2.0/opt/AMD/aocc-compiler-5.2.0
    aocl=$share/aocl/5.2.0/opt/AMD/aocl/aocl-linux-aocc-5.2.0/aocc/lib_LP64
    mpi=$share/openmpi/install/4.1.8-aocc
    cuda=/usr/local/cuda-13.2
    export PATH="$mpi/bin:$aocc/bin:$PATH"
    cc=$aocc/bin/clang cxx=$aocc/bin/clang++ fc=$aocc/bin/flang
    # Classic flang accepts -march on compilation but rejects it on -E.
    arch=-march=znver5 farch=''
    blas=$aocl/libblis.so
    lapack="$aocl/libflame.so;$blas;-Wl,--no-as-needed;$aocl/libaoclutils.so;$aocl/libblis-mt.so;-Wl,--as-needed"
    scalapack=$aocl/libscalapack.so
    rpath="\$ORIGIN/../lib;$deps/lib;$mpi/lib;$aocl;$aocc/lib;$cuda/targets/x86_64-linux/lib"
    common+=(-DCMAKE_BUILD_TYPE=Release -DMPI_HOME="$mpi" -DCMAKE_BUILD_RPATH="$rpath"
             -DCMAKE_Fortran_COMPILER_LAUNCHER="$src/tools/build_utils/flang-mod.py;$arch"
             -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags)
    for lang in C CXX Fortran; do
      common+=("-DMPI_${lang}_LINK_FLAGS=-Wl,-rpath -Wl,$mpi/lib -Wl,--disable-new-dtags")
    done
    extra+=(-DCP2K_USE_ACCEL=CUDA -DCP2K_DBCSR_USE_CPU_ONLY=ON -DCMAKE_CUDA_ARCHITECTURES=120
            -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++
            -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache) ;;
  *) echo "Unknown worktree: $variant" >&2; exit 2 ;;
esac
common+=(-DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_Fortran_COMPILER="$fc"
         -DCMAKE_C_FLAGS="$arch" -DCMAKE_CXX_FLAGS="$arch" -DCMAKE_INSTALL_RPATH="$rpath")
# Leave an existing cache alone. Ninja tracks CMake inputs, this tracks CLI changes.
configure() {
  local dir=$1 source=$2 args
  shift 2
  printf -v args '%q ' "$source" "${common[@]}" "$@"
  if [[ ! -f $dir/build.ninja || ! -f $dir/CMakeCache.txt || ! -f $dir/local.args || $(<"$dir/local.args") != "$args" || ${RECONFIGURE:-0} == 1 ]]; then
    cmake -S "$source" -B "$dir" "${common[@]}" "$@"
    printf '%s\n' "$args" > "$dir/local.args"
  fi
}
dbcsr_extra=()
if [[ $profile == 2026.2.1-cpu && -d $root/dependencies/fftw-3.3.10 ]]; then
  fftw_cfg=(--prefix="$deps" --enable-shared --enable-static --enable-openmp --enable-threads
            --enable-sse2 --enable-avx --enable-avx2 --enable-avx512 --enable-avx-128-fma)
  printf -v fftw_args '%q ' "$cc" "$fc" "-O3 $arch" "${fftw_cfg[@]}"
  if [[ ! -f $deps/lib/libfftw3.so || ! -f $deps/lib/libfftw3_omp.so || ! -f $build/fftw3/local.args || $(<"$build/fftw3/local.args") != "$fftw_args" || ${RECONFIGURE:-0} == 1 ]]; then
    mkdir -p "$build/fftw3"
    (cd "$build/fftw3" && CC="$cc" F77="$fc" CFLAGS="-O3 $arch" "$root/dependencies/fftw-3.3.10/configure" \
      "${fftw_cfg[@]}" \
      > "$build/fftw3-configure.log" 2>&1 && \
     make -j "$jobs" > "$build/fftw3-build.log" 2>&1 && \
     make install > "$build/fftw3-install.log" 2>&1)
    printf '%s\n' "$fftw_args" > "$build/fftw3/local.args"
  fi
fi
if [[ $profile == 2026.2.1-cpu && -d $root/dependencies/libxs-1.0.0 && -d $root/dependencies/libxsmm-2.0.0 ]]; then
  configure "$build/libxs" "$root/dependencies/libxs-1.0.0" -DCMAKE_INSTALL_PREFIX="$deps" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_Fortran_FLAGS="$farch" -DBUILD_SHARED_LIBS=ON -DLIBXS_FORTRAN=ON
  cmake --build "$build/libxs" -j "$jobs"
  cmake --install "$build/libxs" > "$build/libxs-install.log"
  configure "$build/libxsmm" "$root/dependencies/libxsmm-2.0.0" -DCMAKE_INSTALL_PREFIX="$deps" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_Fortran_FLAGS="$farch" -DBUILD_SHARED_LIBS=ON -DLIBXSMM_FORTRAN=ON
  cmake --build "$build/libxsmm" -j "$jobs"
  cmake --install "$build/libxsmm" > "$build/libxsmm-install.log"
  dbcsr_extra+=(-DCMAKE_PREFIX_PATH="$deps" -DUSE_LIBXS=ON -DUSE_LIBXSMM=ON)
  extra+=(-DCP2K_USE_LIBXS=ON -DCP2K_USE_LIBXSMM=ON)
else
  dbcsr_extra+=(-DUSE_LIBXS=OFF -DUSE_LIBXSMM=OFF)
  extra+=(-DCP2K_USE_LIBXS=OFF -DCP2K_USE_LIBXSMM=OFF)
fi
export PKG_CONFIG_PATH="$deps/lib/pkgconfig"
configure "$build/dbcsr" "$share/dbcsr/dbcsr-2.10.0" -DCMAKE_INSTALL_PREFIX="$deps" \
  -DCMAKE_Fortran_FLAGS="$farch" -DPython_EXECUTABLE=/usr/bin/python3 -DFYPP_EXECUTABLE="$src/tools/build_utils/fypp" \
  -DUSE_MPI=ON -DUSE_OPENMP=ON -DUSE_ACCEL=none -DWITH_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DBLAS_LIBRARIES="$blas" -DLAPACK_LIBRARIES="$lapack" "${dbcsr_extra[@]}"
cmake --build "$build/dbcsr" -j "$jobs"
cmake --install "$build/dbcsr" --prefix "$deps" > "$build/dbcsr-install.log"
configure "$build/libxc" "$root/dependencies/libxc-7.0.0" -DCMAKE_INSTALL_PREFIX="$deps" \
  -DCMAKE_Fortran_FLAGS="$farch" -DENABLE_FORTRAN=ON -DENABLE_XHOST=OFF -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF
cmake --build "$build/libxc" -j "$jobs"
cmake --install "$build/libxc" > "$build/libxc-install.log"
[[ ${1:-} != deps ]] || exit 0
configure "$build/cp2k" "$src" -DCMAKE_INSTALL_PREFIX="$variant/install" -DCMAKE_PREFIX_PATH="$deps" \
  -DCMAKE_Fortran_FLAGS="$farch -ffree-form -I$build/dbcsr/src" -DBUILD_SHARED_LIBS=ON \
  -DCP2K_USE_EVERYTHING=OFF -DCP2K_USE_MPI=ON -DCP2K_USE_DBCSR_CONFIG=ON -DDBCSR_DIR="$deps/lib/cmake/dbcsr" \
  -DCP2K_USE_FFTW3=ON -DCP2K_USE_TRIC=ON -DTRIC_BUILD_TESTS=ON -DCP2K_USE_LIBXC=ON -DLibxc_DIR="$deps/lib/cmake/Libxc" \
  -DCP2K_BLAS_VENDOR=CUSTOM -DCP2K_BLAS_LINK_LIBRARIES="$blas" -DCP2K_LAPACK_LINK_LIBRARIES="$lapack" \
  -DCP2K_SCALAPACK_VENDOR=GENERIC -DCP2K_SCALAPACK_LINK_LIBRARIES="$scalapack" "${extra[@]}"
cmake --build "$build/cp2k" -j "$jobs" --target cp2k-bin tric_unittest test_tric_unit test_tric_golden
if [[ ${1:-} == install ]]; then
  cmake --build "$build/cp2k" -j "$jobs"
  cmake --install "$build/cp2k" > "$build/cp2k-install.log"
  "$variant/install/bin/cp2k.psmp" --version
fi
