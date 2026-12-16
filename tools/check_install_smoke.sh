#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Public ABI & installation integrity smoke test for CP2K.
# Verifies:
#   1. cmake --install populates bin/, lib*/, include/cp2k/, cmake/cp2k/, pkgconfig/, data/
#   2. Installed cp2k.<ext> executes outside the build tree with installed data/
#   3. Installed libcp2k keeps internal C++20 HPC headers and symbols hidden from public ABI
#   4. pkg-config libcp2k compiles and runs an external C client against libcp2k
#   5. find_package(cp2k REQUIRED) configures, links cp2k::cp2k, and runs the C client
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"

BUILD_DIR="${1:-}"
if [[ -z "$BUILD_DIR" ]]; then
  for cand in "$REPO_ROOT/../build/cp2k" "$REPO_ROOT/../build" "$REPO_ROOT/build"; do
    if [[ -f "$cand/CMakeCache.txt" ]]; then
      BUILD_DIR="$(cd "$cand" && pwd -P)"
      break
    fi
  done
fi
if [[ -z "$BUILD_DIR" || ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
  echo "ERROR: Could not locate configured CMake build directory. Pass <build_dir> as arg 1." >&2
  exit 2
fi

mkdir -p "$REPO_ROOT/tmp"
STAGE_DIR="${2:-$(mktemp -d "$REPO_ROOT/tmp/install-smoke.XXXXXX")}"
PREFIX="$STAGE_DIR/prefix"
CLIENT_SRC="$STAGE_DIR/client"
CLIENT_BLD="$STAGE_DIR/client-build"
mkdir -p "$PREFIX" "$CLIENT_SRC" "$CLIENT_BLD"

echo "=== [1/5] cmake --install into $PREFIX ==="
cmake --install "$BUILD_DIR" --prefix "$PREFIX" >/dev/null

LIBDIR=""
for d in "$PREFIX/lib" "$PREFIX/lib64"; do
  if [[ -d "$d/cmake/cp2k" ]]; then
    LIBDIR="$d"
    break
  fi
done
if [[ -z "$LIBDIR" ]]; then
  echo "ERROR: Installed cmake/cp2k package directory not found under $PREFIX/lib*" >&2
  exit 1
fi

CP2K_BIN=""
for cand in "$PREFIX/bin/cp2k.psmp" "$PREFIX/bin/cp2k.ssmp" "$PREFIX/bin/cp2k.popt" "$PREFIX/bin/cp2k.sopt"; do
  if [[ -x "$cand" ]]; then
    CP2K_BIN="$cand"
    break
  fi
done
if [[ -z "$CP2K_BIN" ]]; then
  echo "ERROR: Installed cp2k executable not found in $PREFIX/bin" >&2
  exit 1
fi

test -f "$PREFIX/include/cp2k/libcp2k.h"
test -f "$LIBDIR/cmake/cp2k/cp2kConfig.cmake"
test -f "$LIBDIR/pkgconfig/libcp2k.pc"
DATA_DIR="$PREFIX/share/cp2k/data"
test -f "$DATA_DIR/GTH_POTENTIALS"
test -f "$DATA_DIR/BASIS_SET"

echo "=== [2/5] Verify installed executable outside build tree ==="
# Do not inject workspace-specific ../deps/lib paths here: rely on the caller's configured
# external runtime environment, adding only the staged installation's own $LIBDIR.
export LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Verify `--version` works with native installed layout (no synthetic CP2K_DATA_DIR override).
VER_OUT="$(cd "$STAGE_DIR" && "$CP2K_BIN" --version)"
echo "$VER_OUT" | grep -q "CP2K version"

echo "=== [3/5] Verify HPC ABI hygiene in installed libcp2k ==="
LIBCP2K_SO="$(find "$LIBDIR" -maxdepth 1 -name 'libcp2k.so*' -o -name 'libcp2k.a' | head -n 1)"
test -n "$LIBCP2K_SO"
if find "$PREFIX/include" \( -name 'cp2k_hpc*' -o -name 'cp2k_simd_math*' \) | grep -q .; then
  echo "ERROR: Internal HPC headers must not be installed under $PREFIX/include" >&2
  exit 1
fi
if command -v nm >/dev/null 2>&1 && [[ "$LIBCP2K_SO" == *.so* ]]; then
  NM_SYMS="$(nm -D --defined-only "$LIBCP2K_SO")"
  if grep -Eq ' (cp2k_hpc_|grid_cpu_|vdw_q0_dyn|core_ppl_aux_tile8|xc_pbe_rks_d0_tile64|ot_axpy_tile64)' <<<"$NM_SYMS"; then
    echo "ERROR: Installed $LIBCP2K_SO leaks internal HPC symbols into public dynamic ABI!" >&2
    grep -E ' (cp2k_hpc_|grid_cpu_|vdw_q0_dyn|core_ppl_aux_tile8|xc_pbe_rks_d0_tile64|ot_axpy_tile64)' <<<"$NM_SYMS" | head -n 10 >&2
    exit 1
  fi
fi

cat > "$CLIENT_SRC/smoke_client.c" <<'EOF'
#include <libcp2k.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  char ver[256];
  memset(ver, 0, sizeof(ver));
  cp2k_get_version(ver, (int)sizeof(ver));
  if (strstr(ver, "CP2K") == NULL) {
    fprintf(stderr, "Unexpected cp2k_get_version output: '%s'\n", ver);
    return 1;
  }
  printf("libcp2k client OK: %s\n", ver);
  return 0;
}
EOF

echo "=== [4/5] Verify pkg-config libcp2k compilation & runtime ==="
if command -v pkg-config >/dev/null 2>&1; then
  PKG_CONFIG_PATH="$LIBDIR/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
    pkg-config --validate libcp2k
  PC_CFLAGS="$(PKG_CONFIG_PATH="$LIBDIR/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" pkg-config --define-variable=prefix="$PREFIX" --cflags libcp2k)"
  PC_LIBS="$(PKG_CONFIG_PATH="$LIBDIR/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" pkg-config --define-variable=prefix="$PREFIX" --libs libcp2k)"
  # shellcheck disable=SC2086
  "${CC:-gcc}" -std=c11 "$CLIENT_SRC/smoke_client.c" $PC_CFLAGS $PC_LIBS -Wl,-rpath,"$LIBDIR" \
    -o "$CLIENT_BLD/client_pc"
  "$CLIENT_BLD/client_pc"
else
  echo "SKIP: pkg-config not installed on PATH"
fi

echo "=== [5/5] Verify CMake find_package(cp2k REQUIRED) consumer build & runtime ==="
cat > "$CLIENT_SRC/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.24)
project(cp2k_install_smoke LANGUAGES C CXX Fortran)
find_package(cp2k REQUIRED)
message(STATUS "Consumer found cp2k ${cp2k_VERSION}")
add_executable(client_cmake smoke_client.c)
target_link_libraries(client_cmake PRIVATE cp2k::cp2k)
EOF

CMAKE_PREFIX_EXTRA="$PREFIX"
# Forward inherited CMAKE_PREFIX_PATH and the original build's CMAKE_PREFIX_PATH
# so transitive find_dependency() calls (DBCSR, Libxc, etc.) resolve cleanly without
# hardcoding workspace-specific ../deps or ../build/dbcsr paths.
[[ -n "${CMAKE_PREFIX_PATH:-}" ]] && CMAKE_PREFIX_EXTRA="${CMAKE_PREFIX_EXTRA};${CMAKE_PREFIX_PATH//:/;}"
ORIG_PREFIX="$(grep '^CMAKE_PREFIX_PATH:' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2- || true)"
[[ -n "$ORIG_PREFIX" ]] && CMAKE_PREFIX_EXTRA="${CMAKE_PREFIX_EXTRA};${ORIG_PREFIX}"

cmake -S "$CLIENT_SRC" -B "$CLIENT_BLD" -G Ninja \
  "-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_EXTRA}" \
  "-DCMAKE_BUILD_RPATH=${LIBDIR}" >/dev/null
cmake --build "$CLIENT_BLD" --target client_cmake >/dev/null
"$CLIENT_BLD/client_cmake"

echo "INSTALL SMOKE TEST PASSED (prefix=$PREFIX)"
