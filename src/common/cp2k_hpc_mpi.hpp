/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Zero-Overhead MPI Communicator Wrapper (Serial Fallback when !__parallel) */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_HPC_MPI_HPP
#define CP2K_HPC_MPI_HPP

#include <cstddef>
#include <cstring>

#ifdef __parallel
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#include <mpi.h>
#endif

namespace cp2k::hpc {

struct MpiComm {
#ifdef __parallel
  MPI_Comm comm = MPI_COMM_SELF;
#endif
  int nprocs = 1;
  int myrank = 0;

  void init(int f_comm) noexcept {
#ifdef __parallel
    comm = MPI_Comm_f2c(static_cast<MPI_Fint>(f_comm));
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &myrank);
#else
    (void)f_comm;
    nprocs = 1;
    myrank = 0;
#endif
  }

  void allreduce_sum(double *buf, int count) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Allreduce(MPI_IN_PLACE, buf, count, MPI_DOUBLE, MPI_SUM, comm);
    }
#else
    (void)buf;
    (void)count;
#endif
  }

  void allreduce_max(double *buf, int count) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Allreduce(MPI_IN_PLACE, buf, count, MPI_DOUBLE, MPI_MAX, comm);
    }
#else
    (void)buf;
    (void)count;
#endif
  }

  void reduce_sum(const double *sendbuf, double *recvbuf, int count,
                  int root) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Reduce(sendbuf, recvbuf, count, MPI_DOUBLE, MPI_SUM, root, comm);
      return;
    }
#else
    (void)root;
#endif
    if (count > 0 && recvbuf && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf,
                  static_cast<size_t>(count) * sizeof(double));
    }
  }

  void reduce_sum_root0(const double *sendbuf, double *recvbuf,
                        int count) const {
    reduce_sum(sendbuf, recvbuf, count, 0);
  }

  void bcast_double(double *buf, int count, int root = 0) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Bcast(buf, count, MPI_DOUBLE, root, comm);
    }
#else
    (void)buf;
    (void)count;
    (void)root;
#endif
  }

  void bcast_int(int *buf, int count, int root = 0) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Bcast(buf, count, MPI_INT, root, comm);
    }
#else
    (void)buf;
    (void)count;
    (void)root;
#endif
  }

  int allreduce_land(int flag) const {
#ifdef __parallel
    if (nprocs > 1) {
      int out = 0;
      MPI_Allreduce(&flag, &out, 1, MPI_INT, MPI_LAND, comm);
      return out;
    }
#endif
    return flag;
  }

  int allreduce_lor(int flag) const {
#ifdef __parallel
    if (nprocs > 1) {
      int out = 0;
      MPI_Allreduce(&flag, &out, 1, MPI_INT, MPI_LOR, comm);
      return out;
    }
#endif
    return flag;
  }

  void allgatherv_double(const double *sendbuf, int sendcount, double *recvbuf,
                         const int *recvcounts, const int *displs) const {
#ifdef __parallel
    if (nprocs > 1) {
      MPI_Allgatherv(sendbuf, sendcount, MPI_DOUBLE, recvbuf, recvcounts,
                     displs, MPI_DOUBLE, comm);
      return;
    }
#else
    (void)recvcounts;
    (void)displs;
#endif
    if (sendcount > 0 && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf,
                  static_cast<size_t>(sendcount) * sizeof(double));
    }
  }

  void alltoall_int(const int *sendbuf, int *recvbuf, int count = 1) const {
#ifdef __parallel
    if (nprocs > 1) {
      MPI_Alltoall(sendbuf, count, MPI_INT, recvbuf, count, MPI_INT, comm);
      return;
    }
#endif
    if (count > 0 && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf,
                  static_cast<size_t>(count) * sizeof(int));
    }
  }

  void alltoallv_int(const int *sendbuf, const int *scnt, const int *sdisp,
                     int *recvbuf, const int *rcnt, const int *rdisp) const {
#ifdef __parallel
    if (nprocs > 1) {
      MPI_Alltoallv(sendbuf, scnt, sdisp, MPI_INT, recvbuf, rcnt, rdisp,
                    MPI_INT, comm);
      return;
    }
#else
    (void)scnt;
#endif
    const int n = rcnt[0];
    if (n > 0 && (sendbuf + sdisp[0]) != (recvbuf + rdisp[0])) {
      std::memcpy(recvbuf + rdisp[0], sendbuf + sdisp[0],
                  static_cast<size_t>(n) * sizeof(int));
    }
  }

  void alltoallv_double(const double *sendbuf, const int *scnt,
                        const int *sdisp, double *recvbuf, const int *rcnt,
                        const int *rdisp) const {
#ifdef __parallel
    if (nprocs > 1) {
      MPI_Alltoallv(sendbuf, scnt, sdisp, MPI_DOUBLE, recvbuf, rcnt, rdisp,
                    MPI_DOUBLE, comm);
      return;
    }
#else
    (void)scnt;
#endif
    const int n = rcnt[0];
    if (n > 0 && (sendbuf + sdisp[0]) != (recvbuf + rdisp[0])) {
      std::memcpy(recvbuf + rdisp[0], sendbuf + sdisp[0],
                  static_cast<size_t>(n) * sizeof(double));
    }
  }

  void sendrecv_double(const double *sendbuf, int sendcount, int dest,
                       int sendtag, double *recvbuf, int recvcount, int source,
                       int recvtag) const {
#ifdef __parallel
    if (nprocs > 1) {
      MPI_Sendrecv(sendbuf, sendcount, MPI_DOUBLE, dest, sendtag, recvbuf,
                   recvcount, MPI_DOUBLE, source, recvtag, comm,
                   MPI_STATUS_IGNORE);
      return;
    }
#else
    (void)dest;
    (void)sendtag;
    (void)source;
    (void)recvtag;
#endif
    if (sendcount > 0 && recvcount > 0 && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf,
                  static_cast<size_t>(sendcount) * sizeof(double));
    }
  }
};

} // namespace cp2k::hpc

#endif /* CP2K_HPC_MPI_HPP */
