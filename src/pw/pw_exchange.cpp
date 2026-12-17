/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_mpi.hpp"
#include "../common/cp2k_hpc_runtime.hpp"
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

#if defined(__parallel) && MPI_VERSION >= 3
#if defined(__linux__)
#include <sys/statvfs.h>
#endif

namespace {
constexpr MPI_Aint alignment = 64;
constexpr MPI_Aint element = 2 * sizeof(double);

// The team and its window have a collective lifetime, never an LRU lifetime.
struct Workspace {
  MPI_Comm team = MPI_COMM_NULL;
  MPI_Win window = MPI_WIN_NULL;
  void *base = nullptr;
  int64_t capacity = 0;
  int rank = 0;
};

void check(int rc, MPI_Comm comm) {
  if (rc != MPI_SUCCESS) {
    MPI_Abort(comm, rc);
    std::abort();
  }
}

bool unanimous(MPI_Comm comm, bool ok) {
  int flag = ok;
  check(MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MIN, comm), comm);
  return flag != 0;
}

// Linux MPI implementations can successfully map sparse files which later
// SIGBUS on first touch in a small container /dev/shm. Preflight before use.
bool fits_shared_storage(MPI_Aint bytes) {
#if defined(__linux__)
  struct statvfs fs {};
  if (statvfs("/dev/shm", &fs) == 0 && fs.f_frsize != 0)
    return static_cast<uint64_t>(bytes) / fs.f_frsize < fs.f_bavail;
#else
  (void)bytes;
#endif
  return true;
}

void free_window(Workspace &w) {
  if (w.window == MPI_WIN_NULL)
    return;
  check(MPI_Win_unlock_all(w.window), w.team);
  check(MPI_Win_free(&w.window), w.team);
  if (w.rank == 0)
    cp2k::hpc::runtime_diag().record_free(cp2k::hpc::MemTag::SharedExchange,
                                          w.capacity * element + alignment);
  w.base = nullptr;
  w.capacity = 0;
}
} // namespace

extern "C" void *cp2k_pw_exchange_create(int comm) {
  cp2k::hpc::MpiComm group;
  group.init(comm);
  if (group.nprocs < 2)
    return nullptr;
  MPI_Comm team = MPI_COMM_NULL;
  check(MPI_Comm_split_type(group.comm, MPI_COMM_TYPE_SHARED, group.myrank,
                            MPI_INFO_NULL, &team),
        group.comm);
  int size = 0;
  check(MPI_Comm_size(team, &size), team);
  // Every proper subset independently sees size < nprocs.
  if (size != group.nprocs) {
    check(MPI_Comm_free(&team), group.comm);
    return nullptr;
  }
  auto *work = new (std::nothrow) Workspace;
  if (!unanimous(team, work != nullptr)) {
    delete work;
    check(MPI_Comm_free(&team), group.comm);
    return nullptr;
  }
  check(MPI_Comm_set_errhandler(team, MPI_ERRORS_RETURN), team);
  work->team = team;
  work->rank = group.myrank;
  return work;
}

extern "C" void *cp2k_pw_exchange_reserve(void *handle, int64_t count) {
  auto &w = *static_cast<Workspace *>(handle);
  constexpr auto limit =
      (std::numeric_limits<MPI_Aint>::max() - alignment) / element;
  // The layout supplies a global extent. Reject inconsistent or invalid
  // requests before any process takes a different allocation branch.
  const int64_t n = count > 0 && count <= limit ? count : 0;
  int64_t bounds[] = {n, -n};
  check(MPI_Allreduce(MPI_IN_PLACE, bounds, 2, MPI_INT64_T, MPI_MIN, w.team),
        w.team);
  if (bounds[0] == 0 || bounds[0] != -bounds[1])
    return nullptr;
  if (n <= w.capacity)
    return w.base;

  free_window(w);
  const MPI_Aint bytes = static_cast<MPI_Aint>(n) * element + alignment;
  if (!unanimous(w.team, fits_shared_storage(bytes)))
    return nullptr;
  void *base = nullptr;
  MPI_Win win = MPI_WIN_NULL;
  const int rc = MPI_Win_allocate_shared(w.rank == 0 ? bytes : 0, 1,
                                         MPI_INFO_NULL, w.team, &base, &win);
  if (!unanimous(w.team, rc == MPI_SUCCESS)) {
    // A partially successful collective cannot be torn down on a subset.
    if (!unanimous(w.team, rc != MPI_SUCCESS))
      check(MPI_ERR_WIN, w.team);
    return nullptr;
  }
  MPI_Aint extent = 0;
  int unit, present, *model = nullptr;
  check(MPI_Win_shared_query(win, 0, &extent, &unit, &base), w.team);
  check(MPI_Win_get_attr(win, MPI_WIN_MODEL, &model, &present), w.team);
  // Virtual addresses may differ. All ranks must use the same byte offset.
  int shift =
      (alignment - reinterpret_cast<uintptr_t>(base) % alignment) % alignment;
  check(MPI_Bcast(&shift, 1, MPI_INT, 0, w.team), w.team);
  const bool usable =
      base && extent >= bytes && present && model &&
      *model == MPI_WIN_UNIFIED &&
      (reinterpret_cast<uintptr_t>(base) + shift) % alignment == 0;
  if (!unanimous(w.team, usable)) {
    check(MPI_Win_free(&win), w.team);
    return nullptr;
  }
  check(MPI_Win_lock_all(0, win), w.team);
  w.window = win;
  w.base = static_cast<char *>(base) + shift;
  w.capacity = n;
  // Only the allocating rank accounts for the mapping, regardless of how
  // many processes touch its pages.
  if (w.rank == 0)
    cp2k::hpc::runtime_diag().record_alloc(cp2k::hpc::MemTag::SharedExchange,
                                           bytes);
  return w.base;
}

extern "C" void cp2k_pw_exchange_sync(void *handle) {
  auto &w = *static_cast<Workspace *>(handle);
  check(MPI_Win_sync(w.window), w.team);
  check(MPI_Barrier(w.team), w.team);
  check(MPI_Win_sync(w.window), w.team);
}

extern "C" void cp2k_pw_exchange_destroy(void *handle) {
  auto *w = static_cast<Workspace *>(handle);
  free_window(*w);
  check(MPI_Comm_free(&w->team), MPI_COMM_SELF);
  delete w;
}
#else
extern "C" void *cp2k_pw_exchange_create(int) { return nullptr; }
extern "C" void *cp2k_pw_exchange_reserve(void *, int64_t) { return nullptr; }
extern "C" void cp2k_pw_exchange_sync(void *) {}
extern "C" void cp2k_pw_exchange_destroy(void *) {}
#endif
