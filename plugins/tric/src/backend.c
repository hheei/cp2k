/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/* Reference-source notices: ../THIRD_PARTY.md. */

#include "internal.h"

#include <float.h>
#include <stdlib.h>
#include <string.h>

static void solve_shifted_eig(int n, const double *evecs, const double *evals,
                              const double *gt, double lam, double *dq,
                              double *work) {
  for (int i = 0; i < n; ++i) {
    work[i] = -gt[i] / (evals[i] + lam);
  }
  tric_dgemm_nn(n, 1, n, 1.0, evecs, n, work, n, 0.0, dq, n);
}

int tric_trust_region_step(int n, const double *grad, const double *hessian,
                           double trust, double initial_hessian_diag,
                           double *dq_out, double *expected_de_out) {
  if (n <= 0 || trust <= 0.0) {
    if (n > 0)
      memset(dq_out, 0, (size_t)n * sizeof(double));
    if (expected_de_out)
      *expected_de_out = 0.0;
    return TRIC_OK;
  }

  double *h_sym = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
  double *evecs = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
  double *evals = (double *)malloc((size_t)n * sizeof(double));
  double *gt = (double *)malloc((size_t)n * sizeof(double));
  double *work = malloc((size_t)n * sizeof(*work));
  if (!h_sym || !evecs || !evals || !gt || !work) {
    free(h_sym);
    free(evecs);
    free(evals);
    free(gt);
    free(work);
    return TRIC_ERR_ALLOC;
  }

  if (hessian) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        double val = 0.5 * (hessian[i + (size_t)j * (size_t)n] +
                            hessian[j + (size_t)i * (size_t)n]);
        h_sym[i + (size_t)j * (size_t)n] = val;
        evecs[i + (size_t)j * (size_t)n] = val;
      }
    }
  } else {
    memset(h_sym, 0, (size_t)n * (size_t)n * sizeof(double));
    memset(evecs, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
      h_sym[i + (size_t)i * (size_t)n] = initial_hessian_diag;
      evecs[i + (size_t)i * (size_t)n] = initial_hessian_diag;
    }
  }

  int status = tric_dsyev_asc(n, evecs, evals);
  if (status != TRIC_OK) {
    free(h_sym);
    free(evecs);
    free(evals);
    free(gt);
    free(work);
    return status;
  }

  double floor_val = initial_hessian_diag * 1.0e-3;
  for (int i = 0; i < n; ++i) {
    if (evals[i] < floor_val)
      evals[i] = floor_val;
  }
  tric_dgemm_tn(n, 1, n, 1.0, evecs, n, grad, n, 0.0, gt, n);

  solve_shifted_eig(n, evecs, evals, gt, 0.0, dq_out, work);
  if (tric_norm2(n, dq_out) > trust) {
    double lo = 0.0, hi = 1.0;
    for (;;) {
      solve_shifted_eig(n, evecs, evals, gt, hi, dq_out, work);
      if (tric_norm2(n, dq_out) <= trust || hi > 1.0e12)
        break;
      hi *= 2.0;
    }
    for (int iter = 0; iter < 80; ++iter) {
      double mid = 0.5 * (lo + hi);
      solve_shifted_eig(n, evecs, evals, gt, mid, dq_out, work);
      if (tric_norm2(n, dq_out) > trust) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    solve_shifted_eig(n, evecs, evals, gt, hi, dq_out, work);
  }

  if (expected_de_out) {
    tric_dgemm_nn(n, 1, n, 1.0, h_sym, n, dq_out, n, 0.0, work, n);
    *expected_de_out =
        tric_dot(n, grad, dq_out) + 0.5 * tric_dot(n, dq_out, work);
  }

  free(h_sym);
  free(evecs);
  free(evals);
  free(gt);
  free(work);
  return TRIC_OK;
}

static void free_lbfgs_pair(tric_lbfgs_pair *p) {
  free(p->step);
  free(p->grad_change);
  free(p->b_step);
  memset(p, 0, sizeof(*p));
}

static void hessian_action(const tric_backend *be, const double *v,
                           double *out) {
  int q = be->q_size;
  if (be->hessian_mode == TRIC_HESSIAN_DENSE) {
    if (!be->hessian) {
      for (int i = 0; i < q; ++i)
        out[i] = be->initial_diag_vec[i] * v[i];
    } else {
      tric_dgemm_nn(q, 1, q, 1.0, be->hessian, q, v, q, 0.0, out, q);
    }
    return;
  }

  for (int i = 0; i < q; ++i) {
    out[i] = be->lbfgs_init_diag[i] * v[i];
  }
  for (int k = 0; k < be->lbfgs_count; ++k) {
    const tric_lbfgs_pair *p = &be->lbfgs_pairs[k];
    double s_res = tric_dot(q, p->step, out) / p->step_b_step;
    double y_v = tric_dot(q, p->grad_change, v) / p->step_grad_change;
    for (int i = 0; i < q; ++i) {
      out[i] = out[i] - p->b_step[i] * s_res + p->grad_change[i] * y_v;
    }
  }
}

static int lbfgs_inverse_action(const tric_backend *be, const double *grad,
                                double *out) {
  int q = be->q_size;
  int m = be->lbfgs_count;
  double *alpha = (m > 0) ? (double *)malloc((size_t)m * sizeof(double)) : NULL;
  if (m > 0 && !alpha)
    return TRIC_ERR_ALLOC;

  memcpy(out, grad, (size_t)q * sizeof(double));
  for (int k = m - 1; k >= 0; --k) {
    const tric_lbfgs_pair *p = &be->lbfgs_pairs[k];
    double a = tric_dot(q, p->step, out) / p->step_grad_change;
    alpha[k] = a;
    for (int i = 0; i < q; ++i) {
      out[i] -= a * p->grad_change[i];
    }
  }
  for (int i = 0; i < q; ++i) {
    out[i] /= be->lbfgs_init_diag[i];
  }
  for (int k = 0; k < m; ++k) {
    const tric_lbfgs_pair *p = &be->lbfgs_pairs[k];
    double beta = tric_dot(q, p->grad_change, out) / p->step_grad_change;
    double coeff = alpha[k] - beta;
    for (int i = 0; i < q; ++i) {
      out[i] += p->step[i] * coeff;
    }
  }
  free(alpha);
  return TRIC_OK;
}

static double predicted_change(const tric_backend *be, const double *grad,
                               const double *dq) {
  int q = be->q_size;
  double *hdq = (double *)malloc((size_t)q * sizeof(double));
  if (!hdq)
    return NAN;
  hessian_action(be, dq, hdq);
  double val = tric_dot(q, grad, dq) + 0.5 * tric_dot(q, dq, hdq);
  free(hdq);
  return val;
}

static double quality_ratio(double actual_de, double pred_de) {
  if (pred_de == 0.0) {
    if (actual_de > 0.0)
      return INFINITY;
    if (actual_de < 0.0)
      return -INFINITY;
    return 0.0;
  }
  return actual_de / pred_de;
}

static tric_step_quality classify_quality(double actual_de, double pred_de) {
  double r = quality_ratio(actual_de, pred_de);
  if (r > 0.75)
    return TRIC_QUALITY_GOOD;
  if (r > 0.25)
    return TRIC_QUALITY_OKAY;
  if (r > 0.0)
    return TRIC_QUALITY_POOR;
  return (r < -1.0) ? TRIC_QUALITY_REJECT : TRIC_QUALITY_POOR;
}

static int update_lbfgs(tric_backend *be, const double *s, const double *y) {
  int q = be->q_size;
  double sy = tric_dot(q, s, y);
  double sn = tric_norm2(q, s);
  double yn = tric_norm2(q, y);
  if (sy <= 1.0e-10 || sn == 0.0 || yn == 0.0 || sy <= 1.0e-4 * sn * yn) {
    return TRIC_OK;
  }

  double *bs = (double *)malloc((size_t)q * sizeof(double));
  if (!bs)
    return TRIC_ERR_ALLOC;
  hessian_action(be, s, bs);
  double sbs = tric_dot(q, s, bs);
  if (!isfinite(sbs) || sbs <= 1.0e-10) {
    free(bs);
    return TRIC_OK;
  }

  if (be->lbfgs_count < be->lbfgs_history) {
    tric_lbfgs_pair *slot = &be->lbfgs_pairs[be->lbfgs_count];
    slot->step = (double *)malloc((size_t)q * sizeof(double));
    slot->grad_change = (double *)malloc((size_t)q * sizeof(double));
    if (!slot->step || !slot->grad_change) {
      free(slot->step);
      free(slot->grad_change);
      free(bs);
      memset(slot, 0, sizeof(*slot));
      return TRIC_ERR_ALLOC;
    }
    memcpy(slot->step, s, (size_t)q * sizeof(double));
    memcpy(slot->grad_change, y, (size_t)q * sizeof(double));
    slot->b_step = bs;
    slot->step_b_step = sbs;
    slot->step_grad_change = sy;
    be->lbfgs_count++;
    return TRIC_OK;
  }

  /* History full: drop oldest pair and rebuild b_step sequentially for retained
   * pairs */
  free(bs);
  free_lbfgs_pair(&be->lbfgs_pairs[0]);
  for (int k = 1; k < be->lbfgs_history; ++k) {
    be->lbfgs_pairs[k - 1] = be->lbfgs_pairs[k];
  }
  tric_lbfgs_pair *last = &be->lbfgs_pairs[be->lbfgs_history - 1];
  memset(last, 0, sizeof(*last));
  last->step = (double *)malloc((size_t)q * sizeof(double));
  last->grad_change = (double *)malloc((size_t)q * sizeof(double));
  last->b_step = (double *)malloc((size_t)q * sizeof(double));
  if (!last->step || !last->grad_change || !last->b_step) {
    free_lbfgs_pair(last);
    be->lbfgs_count = be->lbfgs_history - 1;
    return TRIC_ERR_ALLOC;
  }
  memcpy(last->step, s, (size_t)q * sizeof(double));
  memcpy(last->grad_change, y, (size_t)q * sizeof(double));
  last->step_grad_change = sy;

  /* Recompute b_step and step_b_step sequentially from lbfgs_init_diag */
  int target_count = be->lbfgs_history;
  be->lbfgs_count = 0;
  for (int k = 0; k < target_count; ++k) {
    tric_lbfgs_pair *p = &be->lbfgs_pairs[k];
    hessian_action(be, p->step, p->b_step);
    p->step_b_step = tric_dot(q, p->step, p->b_step);
    p->step_grad_change = tric_dot(q, p->step, p->grad_change);
    be->lbfgs_count = k + 1;
  }
  return TRIC_OK;
}

static int update_dense_bfgs(tric_backend *be, const double *s, const double *y,
                             double min_sy, double min_shs) {
  int q = be->q_size;
  if (!be->hessian) {
    be->hessian = (double *)calloc((size_t)q * (size_t)q, sizeof(double));
    if (!be->hessian)
      return TRIC_ERR_ALLOC;
    for (int i = 0; i < q; ++i) {
      be->hessian[i + (size_t)i * (size_t)q] = be->initial_diag_vec[i];
    }
  }
  double sy = tric_dot(q, s, y);
  if (sy <= min_sy)
    return TRIC_OK;
  double *hs = (double *)malloc((size_t)q * sizeof(double));
  if (!hs)
    return TRIC_ERR_ALLOC;
  tric_dgemm_nn(q, 1, q, 1.0, be->hessian, q, s, q, 0.0, hs, q);
  double shs = tric_dot(q, s, hs);
  if (shs <= min_shs) {
    free(hs);
    return TRIC_OK;
  }
  for (int j = 0; j < q; ++j) {
    for (int i = 0; i < q; ++i) {
      double upd = (y[i] * y[j]) / sy - (hs[i] * hs[j]) / shs;
      be->hessian[i + (size_t)j * (size_t)q] += upd;
    }
  }
  /* Symmetrize and verify finiteness */
  for (int j = 0; j < q; ++j) {
    for (int i = j; i < q; ++i) {
      double avg = 0.5 * (be->hessian[i + (size_t)j * (size_t)q] +
                          be->hessian[j + (size_t)i * (size_t)q]);
      if (!isfinite(avg)) {
        free(hs);
        return TRIC_ERR_NUMERICAL;
      }
      be->hessian[i + (size_t)j * (size_t)q] = avg;
      be->hessian[j + (size_t)i * (size_t)q] = avg;
    }
  }
  free(hs);
  return TRIC_OK;
}

static int accept_point(tric_backend *be, double energy, const double *grad,
                        const double *step, double min_sy, double min_shs) {
  int q = be->q_size;
  double *dg = malloc((size_t)q * sizeof(*dg));
  if (!dg)
    return TRIC_ERR_ALLOC;
  for (int i = 0; i < q; ++i)
    dg[i] = grad[i] - be->accepted_grad[i];
  int status = be->hessian_mode == TRIC_HESSIAN_LBFGS
                   ? update_lbfgs(be, step, dg)
                   : update_dense_bfgs(be, step, dg, min_sy, min_shs);
  free(dg);
  if (status != TRIC_OK)
    return status;
  be->accepted_e = energy;
  memcpy(be->accepted_grad, grad, (size_t)q * sizeof(*grad));
  return TRIC_OK;
}

int tric_backend_init(tric_backend *be, int q_size, int hessian_mode,
                      int lbfgs_history, double trust_initial, double trust_min,
                      double trust_max, double energy_tolerance,
                      const double *init_hessian_dense,
                      const double *init_hessian_diag) {
  memset(be, 0, sizeof(*be));
  be->q_size = q_size;
  be->hessian_mode = hessian_mode;
  be->lbfgs_history = lbfgs_history;
  be->trust = trust_initial;
  be->trust_min = trust_min;
  be->trust_max = trust_max;
  be->initial_hessian_diag = TRIC_INITIAL_HESS_DIAG;
  be->energy_tolerance = energy_tolerance;

  be->accepted_grad = (double *)calloc((size_t)q_size, sizeof(double));
  be->pending_dq = (double *)calloc((size_t)q_size, sizeof(double));
  be->initial_diag_vec = (double *)malloc((size_t)q_size * sizeof(double));
  if (!be->accepted_grad || !be->pending_dq || !be->initial_diag_vec) {
    tric_backend_free(be);
    return TRIC_ERR_ALLOC;
  }

  for (int i = 0; i < q_size; ++i) {
    if (init_hessian_diag) {
      if (!isfinite(init_hessian_diag[i]) || init_hessian_diag[i] <= 0.0) {
        tric_backend_free(be);
        return TRIC_ERR_NUMERICAL;
      }
      be->initial_diag_vec[i] = init_hessian_diag[i];
    } else {
      be->initial_diag_vec[i] = TRIC_INITIAL_HESS_DIAG;
    }
  }

  if (hessian_mode == TRIC_HESSIAN_DENSE) {
    be->hessian =
        (double *)malloc((size_t)q_size * (size_t)q_size * sizeof(double));
    if (!be->hessian) {
      tric_backend_free(be);
      return TRIC_ERR_ALLOC;
    }
    if (init_hessian_dense) {
      memcpy(be->hessian, init_hessian_dense,
             (size_t)q_size * (size_t)q_size * sizeof(double));
    } else {
      memset(be->hessian, 0, (size_t)q_size * (size_t)q_size * sizeof(double));
      for (int i = 0; i < q_size; ++i) {
        be->hessian[i + (size_t)i * (size_t)q_size] = be->initial_diag_vec[i];
      }
    }
  } else {
    be->lbfgs_init_diag = (double *)malloc((size_t)q_size * sizeof(double));
    be->lbfgs_pairs = (tric_lbfgs_pair *)calloc((size_t)lbfgs_history,
                                                sizeof(tric_lbfgs_pair));
    if (!be->lbfgs_init_diag || !be->lbfgs_pairs) {
      tric_backend_free(be);
      return TRIC_ERR_ALLOC;
    }
    memcpy(be->lbfgs_init_diag, be->initial_diag_vec,
           (size_t)q_size * sizeof(double));
  }

  return TRIC_OK;
}

void tric_backend_free(tric_backend *be) {
  if (!be)
    return;
  free(be->accepted_grad);
  free(be->pending_dq);
  free(be->initial_diag_vec);
  free(be->hessian);
  free(be->lbfgs_init_diag);
  if (be->lbfgs_pairs) {
    for (int k = 0; k < be->lbfgs_history; ++k) {
      free_lbfgs_pair(&be->lbfgs_pairs[k]);
    }
    free(be->lbfgs_pairs);
  }
  memset(be, 0, sizeof(*be));
}

int tric_backend_reset_hessian_history(tric_backend *be) {
  if (be->hessian_mode == TRIC_HESSIAN_DENSE) {
    if (!be->hessian) {
      be->hessian = (double *)malloc((size_t)be->q_size * (size_t)be->q_size *
                                     sizeof(double));
      if (!be->hessian)
        return TRIC_ERR_ALLOC;
    }
    memset(be->hessian, 0,
           (size_t)be->q_size * (size_t)be->q_size * sizeof(double));
    for (int i = 0; i < be->q_size; ++i) {
      be->hessian[i + (size_t)i * (size_t)be->q_size] = be->initial_diag_vec[i];
    }
  } else {
    for (int k = 0; k < be->lbfgs_count; ++k) {
      free_lbfgs_pair(&be->lbfgs_pairs[k]);
    }
    be->lbfgs_count = 0;
  }
  return TRIC_OK;
}

int tric_backend_observe_initial(tric_backend *be, double energy,
                                 const double *grad) {
  if (be->has_accepted || be->has_pending)
    return TRIC_ERR_STATE;
  be->accepted_e = energy;
  memcpy(be->accepted_grad, grad, (size_t)be->q_size * sizeof(double));
  be->has_accepted = true;
  be->last_accepted = true;
  return TRIC_OK;
}

static int scale_with_linear_estimate(int q, const double *raw, double target,
                                      double initial_scale,
                                      tric_metric_fn metric_fn, void *ctx,
                                      double *best_out) {
  double scale = (initial_scale > DBL_EPSILON) ? initial_scale : DBL_EPSILON;
  double *cand = (double *)malloc((size_t)q * sizeof(double));
  if (!cand)
    return TRIC_ERR_ALLOC;

  for (int i = 0; i < q; ++i)
    cand[i] = raw[i] * scale;
  double rms = 0.0;
  bool bork = true;
  int st = metric_fn(ctx, cand, &rms, &bork);

  double low = 0.0, high = scale;
  memset(best_out, 0, (size_t)q * sizeof(double));
  if (st == TRIC_OK && !bork && isfinite(rms) && rms >= 0.0 && rms <= target) {
    if (scale >= 1.0) {
      memcpy(best_out, raw, (size_t)q * sizeof(double));
      free(cand);
      return TRIC_OK;
    }
    low = scale;
    memcpy(best_out, cand, (size_t)q * sizeof(double));
    double denom = (rms > DBL_EPSILON) ? rms : DBL_EPSILON;
    double growth = 1.05 * target / denom;
    if (growth < 1.25)
      growth = 1.25;
    high = scale * growth;
    if (high > 1.0)
      high = 1.0;
  }

  for (int iter = 0; iter < 5; ++iter) {
    double mid = 0.5 * (low + high);
    for (int i = 0; i < q; ++i)
      cand[i] = raw[i] * mid;
    rms = 0.0;
    bork = true;
    st = metric_fn(ctx, cand, &rms, &bork);
    if (st == TRIC_OK && !bork && isfinite(rms) && rms >= 0.0 &&
        rms <= target) {
      low = mid;
      memcpy(best_out, cand, (size_t)q * sizeof(double));
    } else {
      high = mid;
    }
  }
  free(cand);
  return (low > 0.0) ? TRIC_OK : TRIC_ERR_UNREALIZABLE;
}

int tric_backend_propose(tric_backend *be, tric_metric_fn metric_fn,
                         tric_linear_metric_fn linear_fn, void *ctx,
                         double *dq_out, double *expected_de_out) {
  if (!be->has_accepted || be->has_pending)
    return TRIC_ERR_STATE;
  int q = be->q_size;
  double target = (be->trust <= be->trust_min) ? be->trust_min : be->trust;

  double *raw = (double *)malloc((size_t)q * sizeof(double));
  double *cand = (double *)malloc((size_t)q * sizeof(double));
  if (!raw || !cand) {
    free(raw);
    free(cand);
    return TRIC_ERR_ALLOC;
  }

  int status = TRIC_OK;
  if (be->hessian_mode == TRIC_HESSIAN_LBFGS) {
    status = lbfgs_inverse_action(be, be->accepted_grad, raw);
    if (status == TRIC_OK) {
      for (int i = 0; i < q; ++i)
        raw[i] = -raw[i];
    }
  } else {
    status = tric_trust_region_step(q, be->accepted_grad, be->hessian, 1.0e12,
                                    be->initial_hessian_diag, raw, NULL);
  }
  if (status != TRIC_OK) {
    free(raw);
    free(cand);
    return status;
  }

  for (int i = 0; i < q; ++i) {
    if (!isfinite(raw[i])) {
      free(raw);
      free(cand);
      return TRIC_ERR_NUMERICAL;
    }
  }

  if (tric_norm2(q, raw) == 0.0) {
    memset(dq_out, 0, (size_t)q * sizeof(double));
    if (expected_de_out)
      *expected_de_out = 0.0;
    be->has_pending = true;
    free(raw);
    free(cand);
    return TRIC_OK;
  }

  bool scaled_done = false;
  if (linear_fn) {
    double est = 0.0;
    if (linear_fn(ctx, raw, &est) == TRIC_OK && isfinite(est) && est > 0.0) {
      double init_scale = target / est;
      if (init_scale > 1.0)
        init_scale = 1.0;
      status = scale_with_linear_estimate(q, raw, target, init_scale, metric_fn,
                                          ctx, dq_out);
      scaled_done = true;
    }
  }

  if (!scaled_done) {
    double rms = 0.0;
    bool bork = true;
    int st = metric_fn(ctx, raw, &rms, &bork);
    if (st == TRIC_OK && !bork && isfinite(rms) && rms >= 0.0 &&
        rms <= target) {
      memcpy(dq_out, raw, (size_t)q * sizeof(double));
      status = TRIC_OK;
    } else {
      double low = 0.0, high = 1.0;
      memset(dq_out, 0, (size_t)q * sizeof(double));
      for (int iter = 0; iter < 80; ++iter) {
        double mid = 0.5 * (low + high);
        if (mid == low || mid == high)
          break;
        for (int i = 0; i < q; ++i)
          cand[i] = raw[i] * mid;
        rms = 0.0;
        bork = true;
        st = metric_fn(ctx, cand, &rms, &bork);
        if (st == TRIC_OK && !bork && isfinite(rms) && rms >= 0.0 &&
            rms <= target) {
          low = mid;
          memcpy(dq_out, cand, (size_t)q * sizeof(double));
        } else {
          high = mid;
        }
      }
      status = (low > 0.0) ? TRIC_OK : TRIC_ERR_UNREALIZABLE;
    }
  }

  free(raw);
  free(cand);
  if (status != TRIC_OK)
    return status;

  if (expected_de_out) {
    *expected_de_out = predicted_change(be, be->accepted_grad, dq_out);
    if (!isfinite(*expected_de_out))
      return TRIC_ERR_NUMERICAL;
  }
  be->has_pending = true;
  return TRIC_OK;
}

int tric_backend_propose_cell(tric_backend *be, int nstrain, double *dq) {
  if (!be->has_accepted || be->has_pending)
    return TRIC_ERR_STATE;

  /* JointTricCellOptimizer uses a regularized Newton direction followed by
   * an internal-coordinate norm cap and a separate strain cap. */
  int q = be->q_size;
  int status;
  double direction = -1.0;
  if (be->hessian_mode == TRIC_HESSIAN_LBFGS) {
    status = lbfgs_inverse_action(be, be->accepted_grad, dq);
  } else {
    status =
        tric_solve_shifted_spd(q, be->hessian, be->accepted_grad, 1.0e-4, dq);
  }
  if (status != TRIC_OK)
    return status;

  double norm = fabs(direction) * tric_norm2(q, dq);
  if (!isfinite(norm))
    return TRIC_ERR_NUMERICAL;
  if (norm > be->trust)
    direction *= be->trust / norm;
  for (int i = 0; i < q; ++i)
    dq[i] *= direction;

  double *strain = dq + q - nstrain;
  norm = tric_norm2(nstrain, strain);
  if (norm > TRIC_MAX_STRAIN_STEP) {
    for (int k = 0; k < nstrain; ++k)
      strain[k] *= TRIC_MAX_STRAIN_STEP / norm;
  }

  memcpy(be->pending_dq, dq, (size_t)q * sizeof(*dq));
  be->has_pending = true;
  return TRIC_OK;
}

int tric_backend_observe_cell(tric_backend *be, double energy,
                              const double *grad) {
  if (!be->has_accepted || !be->has_pending)
    return TRIC_ERR_STATE;
  int status = accept_point(be, energy, grad, be->pending_dq, 1.0e-8, 1.0e-12);
  if (status == TRIC_OK)
    be->has_pending = false;
  return status;
}

int tric_backend_observe_trial(tric_backend *be, double energy,
                               const double *grad, const double *realized_dq,
                               double actual_rms, bool *accepted_out) {
  if (!be->has_accepted || !be->has_pending)
    return TRIC_ERR_STATE;
  if (!isfinite(energy) || !isfinite(actual_rms) || actual_rms < 0.0) {
    return TRIC_ERR_INVALID_INPUT;
  }

  double old_e = be->accepted_e;
  double actual_de = energy - old_e;
  double pred_de = predicted_change(be, be->accepted_grad, realized_dq);
  if (!isfinite(pred_de))
    return TRIC_ERR_NUMERICAL;

  tric_step_quality quality = classify_quality(actual_de, pred_de);
  bool reject_retained = (quality == TRIC_QUALITY_REJECT) &&
                         (energy < old_e ||
                          fabs(actual_de) < be->energy_tolerance);
  bool accepted = (quality != TRIC_QUALITY_REJECT) || reject_retained;

  double step_trust = (be->trust < actual_rms) ? be->trust : actual_rms;
  if (accepted) {
    int status = accept_point(be, energy, grad, realized_dq, 1.0e-10, 1.0e-10);
    if (status != TRIC_OK)
      return status;
  }

  if (quality == TRIC_QUALITY_GOOD && (be->hessian_mode != TRIC_HESSIAN_LBFGS ||
                                       actual_rms >= 0.75 * be->trust)) {
    double next_trust = sqrt(2.0) * be->trust;
    be->trust = (next_trust < be->trust_max) ? next_trust : be->trust_max;
  } else if (quality == TRIC_QUALITY_POOR || quality == TRIC_QUALITY_REJECT) {
    double next_trust = step_trust * 0.5;
    be->trust = (next_trust > be->trust_min) ? next_trust : be->trust_min;
  }

  be->last_quality = quality;
  be->last_reject_retained = reject_retained;
  be->last_accepted = accepted;
  be->has_pending = false;
  *accepted_out = accepted;
  return TRIC_OK;
}
