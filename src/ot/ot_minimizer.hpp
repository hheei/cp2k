/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Persistent Multi-Spin OT Session & Minimizer Algorithms    */
/*----------------------------------------------------------------------------*/
#ifndef OT_MINIMIZER_HPP
#define OT_MINIMIZER_HPP

#include "cp2k_ot_c_api.h"
#include "ot_distributed_ops.hpp"
#include "ot_preconditioner.hpp"

#include <vector>

namespace cp2k::ot {

struct SpinState {
  int k = 0;
  int diis_m = 0;
  bool use_dx = false;
  bool use_gx_old = false;
  bool os_valid = false;
  bool do_taylor = true;
  int taylor_order = 0;
  double largest_eval_ub = 0.0;
  bool hc_ready = false;
  bool hc_ever_set = false;
  int diag_kc0 = 0;
  int diag_kc1 = 0;

  cp2k_mlir_ot_precond_t *precond = nullptr;
  RowSlabOp H_op;

  std::vector<int> ag_counts;
  std::vector<int> ag_displs;

  /* Row-major [my_nrows x k] orbital arrays */
  cp2k::hpc::AlignedBuf<double> C0{cp2k::hpc::MemTag::OtPersistent},
      SC0{cp2k::hpc::MemTag::OtPersistent},
      PSC0{cp2k::hpc::MemTag::OtPersistent}, C{cp2k::hpc::MemTag::OtPersistent},
      X{cp2k::hpc::MemTag::OtPersistent}, SX{cp2k::hpc::MemTag::OtPersistent},
      HC{cp2k::hpc::MemTag::OtPersistent}, GX{cp2k::hpc::MemTag::OtPersistent},
      DX{cp2k::hpc::MemTag::OtPersistent},
      GX_old{cp2k::hpc::MemTag::OtPersistent};
  std::vector<cp2k::hpc::AlignedBuf<double>> H_X, H_E;

  /* Column-major replicated [k x k] subspace arrays */
  cp2k::hpc::AlignedBuf<double> P{cp2k::hpc::MemTag::OtPersistent},
      R{cp2k::hpc::MemTag::OtPersistent}, cosp{cp2k::hpc::MemTag::OtPersistent},
      sinp{cp2k::hpc::MemTag::OtPersistent},
      cosp_b{cp2k::hpc::MemTag::OtPersistent},
      sinp_b{cp2k::hpc::MemTag::OtPersistent},
      OS{cp2k::hpc::MemTag::OtPersistent};
  cp2k::hpc::AlignedBuf<double> buf1{cp2k::hpc::MemTag::OtTemp},
      buf2{cp2k::hpc::MemTag::OtTemp}, buf3{cp2k::hpc::MemTag::OtTemp},
      buf4{cp2k::hpc::MemTag::OtTemp};
  std::vector<double> evals;

  void allocate(const RowPartition &part, int k_in, int diis_m_in, bool udx,
                bool ugx);
};

} // namespace cp2k::ot

struct cp2k_mlir_ot_session {
  cp2k::ot::RowPartition part;
  int nspin = 0;
  int ot_method_id = 0; /* 0=DIIS, 1=CG, 2=SD */
  int diis_m = 0;
  bool safer_diis = true;
  double ds_min = 0.15;
  double eps_taylor = 1e-16;
  int max_taylor = 4;
  bool has_unit_metric = false;
  bool occupation_precond = false;
  bool active = false;

  cp2k::ot::RowSlabOp S_op;
  cp2k::ot::ImportScratch h_import_scratch;
  std::vector<cp2k::ot::SpinState> spins;
  cp2k::hpc::AlignedBuf<double> full_buf{cp2k::hpc::MemTag::OtTemp};
  int full_buf_c_spin = -1;

  int set_overlap(int is_sym, int nblk_loc, const int *row_blk,
                  const int *col_blk, const int *row_off, const int *col_off,
                  const int *row_sz, const int *col_sz,
                  const double *const *blk_ptrs);
  int init_spin(int ispin, int nblk_loc, const int *row_off, const int *col_off,
                const int *row_sz, const int *col_sz,
                const double *const *blk_ptrs);
  void set_precond(int ispin, cp2k_mlir_ot_precond_t *precond);
  int calc_hc(int ispin, int is_sym, int nblk_loc, const int *row_blk,
              const int *col_blk, const int *row_off, const int *col_off,
              const int *row_sz, const int *col_sz,
              const double *const *blk_ptrs);
  int import_hc(int ispin, int nblk_loc, const int *row_off, const int *col_off,
                const int *row_sz, const int *col_sz,
                const double *const *blk_ptrs);
  int compute_p_and_funcs(int ispin);
  int compute_derivative(int ispin, const double *scaling_factor, int use_dx,
                         double *grad_contrib);
  int diis_step(int *diis_iter_inout, double ds_min_in, double *ls_diis,
                int ld_diis, double *gnorm_out, double *delta_out,
                double *gradient_out, int *is_sd_out, int *singular_out,
                int *neg_prec_out);
  int cg_direction(double *gnorm_inout, double *gnorm_old_inout,
                   double *delta_out, double *gradient_inout,
                   int *neg_prec_out);
  int sd_direction(int use_dx, double *gnorm_out, double *delta_out,
                   double *gradient_out, int *neg_prec_out);
  void take_step(double ds, int use_dx);
  int update_orbitals(int ispin);
  int compute_dm(int ispin, int uniform_occ, double maxocc,
                 const double *occ_numbers, int nblk_loc, const int *row_off,
                 const int *col_off, const int *row_sz, const int *col_sz,
                 double *const *blk_ptrs);
  int sync_nk_to_dbcsr(int ispin, const double *src_loc, bool use_cached_c,
                       int nblk_loc, const int *row_off, const int *col_off,
                       const int *row_sz, const int *col_sz,
                       double *const *blk_ptrs);
};

#endif /* OT_MINIMIZER_HPP */
