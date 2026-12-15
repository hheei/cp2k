/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 3 GPW XC GGA & LibXC UKS Modern C++20 Bridge     */
/*  - Uses shared cp2k::mlir::parallel_tile (zero duplicated OMP boilerplate) */
/*  - Adds target-agnostic MLIR LibXC 7.0.0 UKS drivers (LDA_C_PW & OPTB86B)  */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_xc.h"
#include "cp2k_mlir_runtime.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr int64_t kXcTile = 64;
constexpr int64_t kXcOmpMinChunks = 32; /* 2048 points */

extern "C" {
void xc_grad_norm_lsd_full_tile64(const double *, const double *, const double *,
                                  const double *, const double *, const double *,
                                  double *, double *, double *, double *,
                                  double *, double *);
void xc_grad_norm_lsd_vdw_tile64(const double *, const double *, const double *,
                                 const double *, const double *, const double *,
                                 double *, double *, double *, double *,
                                 double *);
void xc_grad_norm_lsd_pbe_tile64(const double *, const double *, const double *,
                                 const double *, const double *, const double *,
                                 double *, double *, double *);
void xc_grad_norm_lsd_spin_tile64(const double *, const double *, const double *,
                                  const double *, const double *, const double *,
                                  double *, double *);
void xc_grad_norm_rks_vdw_tile64(const double *, const double *, const double *,
                                 double *, double *, double *, double *);
void xc_grad_norm_rks_tile64(const double *, const double *, const double *,
                             double *);
void xc_post_div_pack_spin_chunk64(const double *, const double *, double,
                                   const double *, const double *, double *,
                                   double *, double *);
void xc_post_div_pack_full_chunk64(const double *, const double *, const double *,
                                   double, const double *, const double *,
                                   double *, double *, double *, double *);
void xc_post_mul_pack_spin_tile64(const double *, const double *, const double *,
                                  const double *, double *);
void xc_post_mul_pack_full_tile64(const double *, const double *, const double *,
                                  const double *, const double *, double *);
void xc_post_div_scale_rks_tile64(const double *, const double *, double,
                                  double *, double *, double *);
void xc_ig_mul_ortho_over_tile64(const int32_t *, const double *, int64_t,
                                 double, int32_t, double *);
void xc_ig_mul_ortho_accum_tile64(const int32_t *, const double *, int64_t,
                                  double, int32_t, double *);

void xc_lda_c_pw_pol_tile64(const double *ra, const double *rb, double *zk,
                            double *vra, double *vrb);
void xc_gga_x_optb86b_pol_tile64(const double *ra, const double *rb,
                                 const double *saa, const double *sbb,
                                 double *zk, double *vra, double *vrb,
                                 double *vsa, double *vsb, int8_t *edge);

void xc_pbe_lda_d1_tile64(const double *rho, const double *ndrho,
                          double eps_rho, double kappa, double beta, double mu,
                          double scale_ex, double scale_ec,
                          double *e0, double *erho, double *endrho);
void xc_pbe_lsd_d1_tile64(const double *rhoa, const double *rhob,
                          const double *ndrho, const double *ndrhoa,
                          const double *ndrhob,
                          double eps_rho, double kappa, double beta, double mu,
                          double scale_ex, double scale_ec,
                          double *e0, double *era, double *erb,
                          double *endr, double *endra, double *endrb);
}

constexpr double kPbePi = 3.141592653589793238462643383279502884197;
constexpr double kPbeInvPi = 1.0 / kPbePi;
constexpr double kPbeGamma = 0.03109069086965489503494086371273; /* (1 - ln 2)/pi^2 */
constexpr double kPbeInvGamma = 1.0 / kPbeGamma;
constexpr double kPbeCRs = 0.62035049089940001666800681204778;   /* (3/(4*pi))^(1/3) */
constexpr double kPbeCKf = 3.09366772628013593096537806725814;   /* (3*pi^2)^(1/3) */
constexpr double kPbeCbrt2 = 1.25992104989487316476721060727823; /* 2^(1/3) */
constexpr double kPbeEpsClamp = 2.2204460492503131e-16 * 1.0e4;

inline void pw92_eval(double rs, double rs_h, double inv_rsh, double rs_32,
                      double rs_sq, double A, double a1, double b1, double b2,
                      double b3, double b4, double sign, double &val,
                      double &dval_drs) noexcept {
  const double gp = b1 * rs_h + b2 * rs + b3 * rs_32 + b4 * rs_sq;
  const double inv_gp = 1.0 / gp;
  const double arg = 1.0 + (0.5 / A) * inv_gp;
  const double lg = std::log(arg);
  const double t_lin = 1.0 + a1 * rs;
  val = sign * 2.0 * A * t_lin * lg;
  const double dgp = 0.5 * b1 * inv_rsh + b2 + 1.5 * b3 * rs_h + 2.0 * b4 * rs;
  const double term_q = t_lin * (inv_gp * inv_gp) * dgp / arg;
  const double term_l = 2.0 * A * a1 * lg;
  dval_drs = (sign > 0.0) ? (term_l - term_q) : (term_q - term_l);
}

inline void pbe_lda_point(double r, double nd, double eps_rho, double kappa,
                          double beta, double mu, double scale_ex,
                          double scale_ec, bool do_e0, bool do_d1,
                          double *e0_p, double *er_p, double *end_p) noexcept {
  if (!(r > eps_rho)) return;
  const double r13 = std::cbrt(r);
  const double inv_r = 1.0 / r;
  const double rs = kPbeCRs / r13;
  const double rs_rho = -(1.0 / 3.0) * rs * inv_r;
  const double rs_h = std::sqrt(rs);
  const double inv_rsh = 1.0 / rs_h;
  const double rs_32 = rs_h * rs;
  const double rs_sq = rs * rs;

  double ec0 = 0.0, dec0_drs = 0.0;
  pw92_eval(rs, rs_h, inv_rsh, rs_32, rs_sq,
            0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, -1.0,
            ec0, dec0_drs);
  const double ec0_rho = dec0_drs * rs_rho;

  const double kf = kPbeCKf * r13;
  const double inv_kf = 1.0 / kf;
  const double ks = 2.0 * std::sqrt(kf * kPbeInvPi);
  const double t_nd = 0.5 / (ks * r);
  const double t = nd * t_nd;
  const double t_rho = -(7.0 / 6.0) * t * inv_r;

  const double beta_ov_g = beta * kPbeInvGamma;
  const double e_val = std::exp(-ec0 * kPbeInvGamma);
  const double em1 = e_val - 1.0;
  const double inv_em1 = 1.0 / em1;
  const double A = beta_ov_g * inv_em1;
  const double A_rho = (A * kPbeInvGamma) * (e_val * inv_em1) * ec0_rho;

  const double t2 = t * t;
  const double y = A * t2;
  const double num_q = 1.0 + y;
  const double den_q = num_q + y * y;
  const double inv_den_q = 1.0 / den_q;
  const double t94 = 1.0 + beta_ov_g * t2 * (num_q * inv_den_q);
  const double ec_gga = ec0 + kPbeGamma * std::log(t94);

  const double ex_unif = -0.75 * kPbeInvPi * kf;
  const double s_nd = 0.5 * inv_kf * inv_r;
  const double s = nd * s_nd;
  const double t105 = 1.0 + (mu / kappa) * (s * s);
  const double inv_t105 = 1.0 / t105;
  const double Fx = 1.0 + kappa - kappa * inv_t105;
  const double r_ex = r * ex_unif;

  if (do_e0) {
    *e0_p += scale_ex * (r_ex * Fx) + scale_ec * (r * ec_gga);
  }
  if (do_d1) {
    const double beta_inv_t94 = beta / t94;
    const double dh_dt = (2.0 * beta_inv_t94) * (t * inv_den_q) * ((1.0 + 2.0 * y) * inv_den_q);
    const double dh_da = -beta_inv_t94 * (t2 * (y * inv_den_q)) * (t2 * ((2.0 + y) * inv_den_q));
    const double ec_gga_rho = ec0_rho + dh_dt * t_rho + dh_da * A_rho;
    const double h_ndrho = dh_dt * t_nd;
    const double s_rho = -(4.0 / 3.0) * s * inv_r;
    const double dFx_ds = 2.0 * mu * s * (inv_t105 * inv_t105);
    *er_p += scale_ex * ((4.0 / 3.0) * ex_unif * Fx + r_ex * dFx_ds * s_rho) +
             scale_ec * (ec_gga + r * ec_gga_rho);
    *end_p += scale_ex * (r_ex * dFx_ds * s_nd) + scale_ec * (r * h_ndrho);
  }
}

inline void pbe_lsd_point(double rhoa_in, double rhob_in, double ndt,
                          double nda, double ndb, double eps_rho, double kappa,
                          double beta, double mu, double scale_ex,
                          double scale_ec, bool do_e0, bool do_d1,
                          double *e0_p, double *era_p, double *erb_p,
                          double *endr_p, double *endra_p, double *endrb_p) noexcept {
  double ra = (rhoa_in > 0.0) ? rhoa_in : 0.0;
  double rb = (rhob_in > 0.0) ? rhob_in : 0.0;
  if (!(ra + rb > eps_rho)) return;
  if (ra < kPbeEpsClamp) ra = kPbeEpsClamp;
  if (rb < kPbeEpsClamp) rb = kPbeEpsClamp;

  const double r = ra + rb;
  const double inv_r = 1.0 / r;
  const double inv_r2 = inv_r * inv_r;
  const double chi = (ra - rb) * inv_r;
  const double dchi_dra = 2.0 * rb * inv_r2;
  const double dchi_drb = -2.0 * ra * inv_r2;

  const double r13 = std::cbrt(r);
  const double ra13 = std::cbrt(ra);
  const double rb13 = std::cbrt(rb);
  const double inv_r13 = 1.0 / r13;
  const double op_chi = 2.0 * ra * inv_r;
  const double om_chi = 2.0 * rb * inv_r;
  const double t71 = kPbeCbrt2 * ra13 * inv_r13;
  const double t74 = kPbeCbrt2 * rb13 * inv_r13;

  const double rs = kPbeCRs * inv_r13;
  const double rs_rho = -(1.0 / 3.0) * rs * inv_r;
  const double rs_h = std::sqrt(rs);
  const double inv_rsh = 1.0 / rs_h;
  const double rs_32 = rs_h * rs;
  const double rs_sq = rs * rs;

  double ec0 = 0.0, dec0 = 0.0, ec1 = 0.0, dec1 = 0.0, alc = 0.0, dalc = 0.0;
  pw92_eval(rs, rs_h, inv_rsh, rs_32, rs_sq,
            0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, -1.0, ec0, dec0);
  pw92_eval(rs, rs_h, inv_rsh, rs_32, rs_sq,
            0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, -1.0, ec1, dec1);
  pw92_eval(rs, rs_h, inv_rsh, rs_32, rs_sq,
            0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, 1.0, alc, dalc);

  const double f_den_inv = 1.0 / (2.0 * kPbeCbrt2 - 2.0);
  const double c_fpp0_inv = (9.0 / 8.0) / f_den_inv;
  const double f_spin = (t71 * op_chi + t74 * om_chi - 2.0) * f_den_inv;
  const double df_dchi = (4.0 / 3.0) * (t71 - t74) * f_den_inv;
  const double chi2 = chi * chi, chi3 = chi2 * chi, chi4 = chi2 * chi2;
  const double om_chi4 = 1.0 - chi4;
  const double diff_ec = ec1 - ec0;
  const double ec_unif = ec0 + alc * f_spin * c_fpp0_inv * om_chi4 + diff_ec * f_spin * chi4;

  const double phi = 0.5 * (t71 * t71 + t74 * t74);
  const double phi2 = phi * phi, phi3 = phi2 * phi;
  const double inv_phi = 1.0 / phi, inv_phi3 = 1.0 / phi3;
  const double kf = kPbeCKf * r13;
  const double ks = 2.0 * std::sqrt(kf * kPbeInvPi);
  const double t_nd = 0.5 * inv_phi / (ks * r);
  const double t = ndt * t_nd;

  const double beta_ov_g = beta * kPbeInvGamma;
  const double e_val = std::exp(-(ec_unif * kPbeInvGamma) * inv_phi3);
  const double em1 = e_val - 1.0;
  const double inv_em1 = 1.0 / em1;
  const double A = beta_ov_g * inv_em1;
  const double t2 = t * t, y = A * t2;
  const double num_q = 1.0 + y, den_q = num_q + y * y;
  const double inv_den_q = 1.0 / den_q;
  const double t122 = 1.0 + beta_ov_g * t2 * (num_q * inv_den_q);
  const double t123 = std::log(t122);
  const double ec_gga = ec_unif + (kPbeGamma * phi3) * t123;

  const double mu_ov_k = mu / kappa;
  auto x_eval = [&](double rs_v, double rs13_v, double nd_v,
                    double &e0x, double &erx, double &endx) {
    const double inv_rs = 1.0 / rs_v;
    const double kf_s = (kPbeCKf * kPbeCbrt2) * rs13_v;
    const double ex_u = -0.75 * kPbeInvPi * kf_s;
    const double s_nd = 0.5 / (kf_s * rs_v);
    const double s = nd_v * s_nd;
    const double den_x = 1.0 + mu_ov_k * (s * s);
    const double inv_dx = 1.0 / den_x;
    const double Fx = 1.0 + kappa - kappa * inv_dx;
    const double r_ex = rs_v * ex_u;
    e0x = r_ex * Fx;
    if (do_d1) {
      const double dFx_ds = 2.0 * mu * s * (inv_dx * inv_dx);
      const double s_drs = -(4.0 / 3.0) * s * inv_rs;
      erx = (4.0 / 3.0) * ex_u * Fx + r_ex * dFx_ds * s_drs;
      endx = r_ex * dFx_ds * s_nd;
    }
  };
  double e0_xa = 0.0, er_xa = 0.0, end_xa = 0.0;
  double e0_xb = 0.0, er_xb = 0.0, end_xb = 0.0;
  x_eval(ra, ra13, nda, e0_xa, er_xa, end_xa);
  x_eval(rb, rb13, ndb, e0_xb, er_xb, end_xb);

  if (do_e0) {
    *e0_p += scale_ex * (e0_xa + e0_xb) + scale_ec * (r * ec_gga);
  }
  if (do_d1) {
    const double dec_u_drs = dec0 + dalc * f_spin * c_fpp0_inv * om_chi4 + (dec1 - dec0) * f_spin * chi4;
    const double dec_u_dchi = alc * c_fpp0_inv * (df_dchi * om_chi4 - 4.0 * f_spin * chi3) +
                              diff_ec * (df_dchi * chi4 + 4.0 * f_spin * chi3);
    const double dec_u_dr = dec_u_drs * rs_rho;
    const double dec_u_dra = dec_u_dr + dec_u_dchi * dchi_dra;
    const double dec_u_drb = dec_u_dr + dec_u_dchi * dchi_drb;

    const double dphi_dchi = (1.0 / 3.0) * (1.0 / t71 - 1.0 / t74);
    const double dphi_dra = dphi_dchi * dchi_dra;
    const double dphi_drb = dphi_dchi * dchi_drb;
    const double t_dr = -(7.0 / 6.0) * t * inv_r;
    const double dt_dphi = -t * inv_phi;
    const double t_dra = t_dr + dt_dphi * dphi_dra;
    const double t_drb = t_dr + dt_dphi * dphi_drb;

    const double da_dx = -A * e_val * inv_em1;
    const double sx = -kPbeInvGamma * inv_phi3;
    const double a_dra = da_dx * sx * (dec_u_dra - 3.0 * ec_unif * inv_phi * dphi_dra);
    const double a_drb = da_dx * sx * (dec_u_drb - 3.0 * ec_unif * inv_phi * dphi_drb);

    const double b_phi3_inv_t122 = beta * phi3 / t122;
    const double dh_dt = (2.0 * b_phi3_inv_t122) * (t * inv_den_q) * ((1.0 + 2.0 * y) * inv_den_q);
    const double dh_da = -b_phi3_inv_t122 * (t2 * (y * inv_den_q)) * (t2 * ((2.0 + y) * inv_den_q));
    const double dh_dphi = 3.0 * kPbeGamma * phi2 * t123;
    const double ec_gga_dra = dec_u_dra + dh_dphi * dphi_dra + dh_dt * t_dra + dh_da * a_dra;
    const double ec_gga_drb = dec_u_drb + dh_dphi * dphi_drb + dh_dt * t_drb + dh_da * a_drb;

    *era_p += scale_ex * er_xa + scale_ec * (ec_gga + r * ec_gga_dra);
    *erb_p += scale_ex * er_xb + scale_ec * (ec_gga + r * ec_gga_drb);
    *endr_p += scale_ec * (r * dh_dt * t_nd);
    *endra_p += scale_ex * end_xa;
    *endrb_p += scale_ex * end_xb;
  }
}

} // namespace

extern "C" {

int32_t cp2k_mlir_xc_is_enabled(void) {
  return cp2k::mlir::parse_env_int("CP2K_MLIR_XC", 1) != 0 ? 1 : 0;
}

void cp2k_mlir_xc_grad_norm_lsd(
    int64_t n, int32_t has_nt, int32_t has_drho_tot,
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb, double *nt, double *tx, double *ty, double *tz) {
  auto tail = [&](int64_t i) {
    const double vx = ax[i], vy = ay[i], vz = az[i];
    const double wx = bx[i], wy = by[i], wz = bz[i];
    na[i] = std::sqrt(vx * vx + vy * vy + vz * vz);
    nb[i] = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (has_nt || has_drho_tot) {
      const double sx = vx + wx, sy = vy + wy, sz = vz + wz;
      if (has_nt) nt[i] = std::sqrt(sx * sx + sy * sy + sz * sz);
      if (has_drho_tot) { tx[i] = sx; ty[i] = sy; tz[i] = sz; }
    }
  };
  if (has_nt && has_drho_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_full_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                   bz + o, na + o, nb + o, nt + o, tx + o,
                                   ty + o, tz + o);
    }, tail);
  } else if (has_drho_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_vdw_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                  bz + o, na + o, nb + o, tx + o, ty + o,
                                  tz + o);
    }, tail);
  } else if (has_nt) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_pbe_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                  bz + o, na + o, nb + o, nt + o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_spin_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                   bz + o, na + o, nb + o);
    }, tail);
  }
}

void cp2k_mlir_xc_grad_norm_rks(int64_t n, int32_t has_drho_tot,
                                const double *dx, const double *dy,
                                const double *dz, double *nt, double *tx,
                                double *ty, double *tz) {
  auto tail = [&](int64_t i) {
    const double vx = dx[i], vy = dy[i], vz = dz[i];
    nt[i] = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (has_drho_tot) { tx[i] = vx; ty[i] = vy; tz[i] = vz; }
  };
  if (has_drho_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_rks_vdw_tile64(dx + o, dy + o, dz + o, nt + o, tx + o,
                                  ty + o, tz + o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_rks_tile64(dx + o, dy + o, dz + o, nt + o);
    }, tail);
  }
}

void cp2k_mlir_xc_post_div_pack_lsd(
    int64_t n, int32_t is_first, int32_t has_tot, double drho_cutoff,
    double *da, const double *na, double *db, const double *nb, double *dt,
    const double *nt, const double *dra, const double *drb, double *tmp_c) {
  auto tail = [&](int64_t i) {
    double fa = da[i], fb = db[i];
    if (is_first) {
      fa = -fa / ((na[i] > drho_cutoff) ? na[i] : drho_cutoff);
      fb = -fb / ((nb[i] > drho_cutoff) ? nb[i] : drho_cutoff);
      da[i] = fa;
      db[i] = fb;
    }
    const double va = dra[i], vb = drb[i];
    if (has_tot) {
      double ft = dt[i];
      if (is_first) {
        ft = -ft / ((nt[i] > drho_cutoff) ? nt[i] : drho_cutoff);
        dt[i] = ft;
      }
      const double tt = ft * (va + vb);
      tmp_c[2 * i] = fa * va + tt;
      tmp_c[2 * i + 1] = fb * vb + tt;
    } else {
      tmp_c[2 * i] = fa * va;
      tmp_c[2 * i + 1] = fb * vb;
    }
  };
  if (is_first && has_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_div_pack_full_chunk64(na + o, nb + o, nt + o, drho_cutoff,
                                    dra + o, drb + o, da + o, db + o, dt + o,
                                    tmp_c + 2 * o);
    }, tail);
  } else if (is_first) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_div_pack_spin_chunk64(na + o, nb + o, drho_cutoff, dra + o,
                                    drb + o, da + o, db + o, tmp_c + 2 * o);
    }, tail);
  } else if (has_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_mul_pack_full_tile64(da + o, db + o, dt + o, dra + o, drb + o,
                                   tmp_c + 2 * o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_mul_pack_spin_tile64(da + o, db + o, dra + o, drb + o,
                                   tmp_c + 2 * o);
    }, tail);
  }
}

void cp2k_mlir_xc_post_div_scale_rks(int64_t n, double drho_cutoff,
                                     const double *dt, const double *nt,
                                     double *dx, double *dy, double *dz) {
  cp2k::mlir::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t o) {
        xc_post_div_scale_rks_tile64(dt + o, nt + o, drho_cutoff, dx + o,
                                     dy + o, dz + o);
      },
      [&](int64_t i) {
        const double ft = -dt[i] / ((nt[i] > drho_cutoff) ? nt[i] : drho_cutoff);
        dx[i] *= ft;
        dy[i] *= ft;
        dz[i] *= ft;
      });
}

void cp2k_mlir_xc_ig_mul_ortho(int64_t ng, int32_t dir0, double b_dir,
                               int32_t nyq, const int32_t *g_hat,
                               const double *z_in, double *z_out,
                               int32_t accum) {
  const int64_t d64 = static_cast<int64_t>(dir0);
  auto tail = [&](int64_t i) {
    const int32_t k = g_hat[3 * i + dir0];
    const double g = (k == nyq) ? 0.0 : b_dir * static_cast<double>(k);
    const double zr = z_in[2 * i], zi = z_in[2 * i + 1];
    if (accum) {
      z_out[2 * i] += -g * zi;
      z_out[2 * i + 1] += g * zr;
    } else {
      z_out[2 * i] = -g * zi;
      z_out[2 * i + 1] = g * zr;
    }
  };
  if (accum) {
    cp2k::mlir::parallel_tile<kXcTile>(ng, kXcOmpMinChunks, [&](int64_t o) {
      xc_ig_mul_ortho_accum_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir, nyq,
                                   z_out + 2 * o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(ng, kXcOmpMinChunks, [&](int64_t o) {
      xc_ig_mul_ortho_over_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir, nyq,
                                  z_out + 2 * o);
    }, tail);
  }
}

void cp2k_mlir_xc_lda_c_pw_pol_fast(const void *func, size_t np,
                                    const double *rho, double *zk,
                                    double *vrho,
                                    cp2k_mlir_xc_lda_fallback_fn fallback_fn) {
  alignas(64) double ra[kXcTile], rb[kXcTile], vra[kXcTile], vrb[kXcTile];
  alignas(64) uint8_t ok_arr[kXcTile];
  size_t i = 0;
  for (; i + kXcTile <= np; i += kXcTile) {
    const double *rp = rho + 2 * i;
    unsigned any_ok = 0, all_ok = 1;
    for (int l = 0; l < kXcTile; ++l) {
      const double a = rp[2 * l], b = rp[2 * l + 1];
      const unsigned ok = static_cast<unsigned>(
          (a > 1e-15) & (a < 1e50) & (b > 1e-15) & (b < 1e50) &
          ((a < b ? a : b) > 1e-2 * (a + b)));
      ra[l] = ok ? a : 1.0;
      rb[l] = ok ? b : 1.0;
      ok_arr[l] = static_cast<uint8_t>(ok);
      any_ok |= ok;
      all_ok &= ok;
    }
    if (__builtin_expect(!any_ok, 0)) {
      fallback_fn(func, kXcTile, rp, zk + i, vrho + 2 * i);
      continue;
    }
    xc_lda_c_pw_pol_tile64(ra, rb, zk + i, vra, vrb);
    double *vp = vrho + 2 * i;
    for (int l = 0; l < kXcTile; ++l) {
      vp[2 * l] = vra[l];
      vp[2 * l + 1] = vrb[l];
    }
    if (__builtin_expect(!all_ok, 0)) {
      for (int l = 0; l < kXcTile; ++l) {
        if (!ok_arr[l]) {
          fallback_fn(func, 1, rp + 2 * l, zk + i + l, vp + 2 * l);
        }
      }
    }
  }
  if (i < np) {
    fallback_fn(func, np - i, rho + 2 * i, zk + i, vrho + 2 * i);
  }
}

void cp2k_mlir_xc_gga_x_optb86b_pol_fast(
    const void *func, size_t np, const double *rho, const double *sigma,
    double *zk, double *vrho, double *vsigma,
    cp2k_mlir_xc_gga_fallback_fn fallback_fn) {
  alignas(64) double ra[kXcTile], rb[kXcTile], saa[kXcTile], sbb[kXcTile];
  alignas(64) double vra[kXcTile], vrb[kXcTile], vsa[kXcTile], vsb[kXcTile];
  alignas(64) uint8_t ok_arr[kXcTile];
  alignas(64) int8_t edge[kXcTile];
  size_t i = 0;
  for (; i + kXcTile <= np; i += kXcTile) {
    const double *rp = rho + 2 * i;
    const double *sp = sigma + 3 * i;
    unsigned any_ok = 0, all_ok = 1;
    for (int l = 0; l < kXcTile; ++l) {
      const double a = rp[2 * l], b = rp[2 * l + 1];
      const double sa = sp[3 * l], sab = sp[3 * l + 1], sb = sp[3 * l + 2];
      const unsigned ok = static_cast<unsigned>(
          (a > 1e-15) & (a < 1e50) & (b > 1e-15) & (b < 1e50) &
          (sa >= 1e-38) & (sa <= 1e60) & (sb >= 1e-38) & (sb <= 1e60) &
          (sab >= -1e300) & (sab <= 1e300) &
          ((a < b ? a : b) > 1e-2 * (a + b)));
      ra[l] = ok ? a : 1.0;
      rb[l] = ok ? b : 1.0;
      saa[l] = ok ? sa : 1.0;
      sbb[l] = ok ? sb : 1.0;
      ok_arr[l] = static_cast<uint8_t>(ok);
      any_ok |= ok;
      all_ok &= ok;
    }
    if (__builtin_expect(!any_ok, 0)) {
      fallback_fn(func, kXcTile, rp, sp, zk + i, vrho + 2 * i, vsigma + 3 * i);
      continue;
    }
    xc_gga_x_optb86b_pol_tile64(ra, rb, saa, sbb, zk + i, vra, vrb, vsa, vsb,
                                edge);
    double *vp = vrho + 2 * i;
    double *vsp = vsigma + 3 * i;
    for (int l = 0; l < kXcTile; ++l) {
      vp[2 * l] = vra[l];
      vp[2 * l + 1] = vrb[l];
      vsp[3 * l] = vsa[l];
      vsp[3 * l + 1] = 0.0;
      vsp[3 * l + 2] = vsb[l];
    }
    uint64_t any_e = 0;
    for (int k = 0; k < kXcTile; k += 8) {
      uint64_t word;
      std::memcpy(&word, edge + k, sizeof(word));
      any_e |= word;
    }
    if (__builtin_expect(!all_ok || any_e != 0, 0)) {
      for (int l = 0; l < kXcTile; ++l) {
        if (!ok_arr[l] || edge[l]) {
          fallback_fn(func, 1, rp + 2 * l, sp + 3 * l, zk + i + l, vp + 2 * l,
                      vsp + 3 * l);
        }
      }
    }
  }
  if (i < np) {
    fallback_fn(func, np - i, rho + 2 * i, sigma + 3 * i, zk + i, vrho + 2 * i,
                vsigma + 3 * i);
  }
}

void cp2k_mlir_xc_pbe_lda(
    int64_t n, int32_t grad_deriv,
    double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec,
    const double *rho, const double *norm_drho,
    double *e_0, double *e_rho, double *e_ndrho) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1)) return;

  auto tail = [&](int64_t i) {
    pbe_lda_point(rho[i], norm_drho[i], eps_rho, kappa, beta, mu,
                  scale_ex, scale_ec, do_e0, do_d1,
                  do_e0 ? (e_0 + i) : nullptr,
                  do_d1 ? (e_rho + i) : nullptr,
                  do_d1 ? (e_ndrho + i) : nullptr);
  };

  if (do_e0 && do_d1) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_pbe_lda_d1_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, e_0 + o, e_rho + o, e_ndrho + o);
    }, tail);
  } else if (do_e0) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      alignas(64) double sr[kXcTile] = {}, snd[kXcTile] = {};
      xc_pbe_lda_d1_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, e_0 + o, sr, snd);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      alignas(64) double s0[kXcTile] = {};
      xc_pbe_lda_d1_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, s0, e_rho + o, e_ndrho + o);
    }, tail);
  }
}

void cp2k_mlir_xc_pbe_lsd(
    int64_t n, int32_t grad_deriv,
    double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec,
    const double *rhoa, const double *rhob,
    const double *norm_drho, const double *norm_drhoa, const double *norm_drhob,
    double *e_0, double *e_ra, double *e_rb,
    double *e_ndr, double *e_ndra, double *e_ndrb) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1)) return;

  auto tail = [&](int64_t i) {
    pbe_lsd_point(rhoa[i], rhob[i], norm_drho[i], norm_drhoa[i], norm_drhob[i],
                  eps_rho, kappa, beta, mu, scale_ex, scale_ec, do_e0, do_d1,
                  do_e0 ? (e_0 + i) : nullptr,
                  do_d1 ? (e_ra + i) : nullptr,
                  do_d1 ? (e_rb + i) : nullptr,
                  do_d1 ? (e_ndr + i) : nullptr,
                  do_d1 ? (e_ndra + i) : nullptr,
                  do_d1 ? (e_ndrb + i) : nullptr);
  };

  if (do_e0 && do_d1) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_pbe_lsd_d1_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                           norm_drhob + o, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, e_0 + o, e_ra + o, e_rb + o,
                           e_ndr + o, e_ndra + o, e_ndrb + o);
    }, tail);
  } else if (do_e0) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      alignas(64) double s1[kXcTile] = {}, s2[kXcTile] = {}, s3[kXcTile] = {},
                         s4[kXcTile] = {}, s5[kXcTile] = {};
      xc_pbe_lsd_d1_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                           norm_drhob + o, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, e_0 + o, s1, s2, s3, s4, s5);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      alignas(64) double s0[kXcTile] = {};
      xc_pbe_lsd_d1_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                           norm_drhob + o, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, s0, e_ra + o, e_rb + o,
                           e_ndr + o, e_ndra + o, e_ndrb + o);
    }, tail);
  }
}

} // extern "C"
