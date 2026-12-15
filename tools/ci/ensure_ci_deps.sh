#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Minimal cacheable dependency builder for CI and clean Linux environments where
# distro packages (e.g. Ubuntu 24.04 libdbcsr-dev 2.6, libxc-dev 5.2) are older
# than CP2K's minimum floors (DBCSR >= 2.9, Libxc >= 7.0).
set -euo pipefail

PREFIX="${1:-$HOME/.cache/cp2k-deps}"
WITH_LIBXC="${WITH_LIBXC:-1}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
CC="${CC:-gcc-13}"
CXX="${CXX:-g++-13}"
FC="${FC:-gfortran-13}"

DBCSR_VER="${DBCSR_VER:-2.10.0}"
LIBXC_VER="${LIBXC_VER:-7.0.0}"

mkdir -p "$PREFIX"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/cp2k-ci-deps.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

if [[ ! -f "$PREFIX/lib/cmake/dbcsr/DBCSRConfig.cmake" && ! -f "$PREFIX/lib64/cmake/dbcsr/DBCSRConfig.cmake" ]]; then
  echo "[ci-deps] Building DBCSR ${DBCSR_VER} -> ${PREFIX}"
  curl -fsSL "https://github.com/cp2k/dbcsr/releases/download/v${DBCSR_VER}/dbcsr-${DBCSR_VER}.tar.gz" \
    | tar -xz -C "$WORK"
  cmake -S "$WORK/dbcsr-${DBCSR_VER}" -B "$WORK/build-dbcsr" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_Fortran_COMPILER="$FC" \
    -DUSE_MPI=ON \
    -DUSE_OPENMP=ON \
    -DUSE_ACCEL=none \
    -DUSE_SMM=blas \
    -DWITH_EXAMPLES=OFF \
    -DBUILD_TESTING=OFF
  cmake --build "$WORK/build-dbcsr" -j "$JOBS"
  cmake --install "$WORK/build-dbcsr"
else
  echo "[ci-deps] Reusing cached DBCSR in ${PREFIX}"
fi

if [[ "$WITH_LIBXC" == "1" ]]; then
  if [[ ! -f "$PREFIX/lib/cmake/Libxc/LibxcConfig.cmake" && ! -f "$PREFIX/lib64/cmake/Libxc/LibxcConfig.cmake" ]]; then
    echo "[ci-deps] Building Libxc ${LIBXC_VER} -> ${PREFIX}"
    curl -fsSL "https://gitlab.com/libxc/libxc/-/archive/${LIBXC_VER}/libxc-${LIBXC_VER}.tar.gz" \
      | tar -xz -C "$WORK"
    cmake -S "$WORK/libxc-${LIBXC_VER}" -B "$WORK/build-libxc" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DCMAKE_INSTALL_LIBDIR=lib \
      -DCMAKE_C_COMPILER="$CC" \
      -DCMAKE_Fortran_COMPILER="$FC" \
      -DENABLE_FORTRAN=ON \
      -DENABLE_XHOST=OFF \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_TESTING=OFF
    cmake --build "$WORK/build-libxc" -j "$JOBS"
    cmake --install "$WORK/build-libxc"
  else
    echo "[ci-deps] Reusing cached Libxc in ${PREFIX}"
  fi
fi
