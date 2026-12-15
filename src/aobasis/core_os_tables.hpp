/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Immutable Precomputed Obara-Saika VRR/HRR/Derivative Recurrence Tables    */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_AOBASIS_CORE_OS_TABLES_HPP
#define CP2K_AOBASIS_CORE_OS_TABLES_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace cp2k::aobasis {

constexpr int kOsMaxM = 12;        /* up to h-orbitals + forces (5+5+2=12) */
constexpr int kOsMaxL = 6;         /* max single-center L after +1 deriv   */
constexpr int kOsMaxCosetM = 455;  /* ncoset(12)                           */
constexpr int kOsMaxCosetL = 84;   /* ncoset(6)                            */

constexpr int ncoset(int l) noexcept {
  return (l < 0) ? 0 : ((l + 1) * (l + 2) * (l + 3)) / 6;
}

constexpr int coset0(int lx, int ly, int lz) noexcept {
  const int l = lx + ly + lz;
  return ncoset(l - 1) + ((l - lx) * (l - lx + 1)) / 2 + lz;
}

struct VrrStep {
  uint16_t ir;
  uint16_t ir1;
  uint16_t ir2;
  uint8_t axis;
  uint8_t n_m1;
};

struct HrrStep {
  uint16_t ib;
  uint16_t ibm;
  uint8_t axis;
};

struct DerivInfo {
  uint16_t cop[3];
  uint16_t com[3];
  double coef[3];
};

/* Precomputed, read-only Obara-Saika recurrence schedule (thread-safe static) */
struct OsTables {
  std::array<uint8_t, kOsMaxCosetM> shell_of{};
  std::array<std::array<uint16_t, 3>, kOsMaxCosetM> iiap{};
  std::array<std::vector<VrrStep>, kOsMaxM + 1> vrr_steps{};
  std::array<std::vector<HrrStep>, kOsMaxL + 1> hrr_steps{};
  std::array<std::array<uint16_t, kOsMaxCosetM>, kOsMaxM + 1> vrr_off{};
  std::array<int, kOsMaxM + 1> vrr_size{};
  std::array<std::array<int32_t, kOsMaxCosetL>, kOsMaxM + 1> hrr_col_off{};
  std::array<DerivInfo, kOsMaxCosetL> deriv{};

  OsTables() {
    for (int l = 0; l <= kOsMaxM; ++l) {
      for (int lx = 0; lx <= l; ++lx) {
        for (int ly = 0; ly <= l - lx; ++ly) {
          const int lz = l - lx - ly;
          const int idx = coset0(lx, ly, lz);
          shell_of[idx] = static_cast<uint8_t>(l);
          if (l < kOsMaxM) {
            iiap[idx][0] = static_cast<uint16_t>(coset0(lx + 1, ly, lz));
            iiap[idx][1] = static_cast<uint16_t>(coset0(lx, ly + 1, lz));
            iiap[idx][2] = static_cast<uint16_t>(coset0(lx, ly, lz + 1));
          }
          if (l > 0) {
            /* Choose axis with smallest positive exponent so n_m1 == 0
             * whenever any axis has exponent 1 (saves ~25% VRR FLOPs). */
            const int e[3] = {lx, ly, lz};
            int best_ax = 0, best_val = 999;
            for (int d = 0; d < 3; ++d) {
              if (e[d] > 0 && e[d] < best_val) {
                best_val = e[d];
                best_ax = d;
              }
            }
            int e1[3] = {lx, ly, lz};
            e1[best_ax] -= 1;
            const int ir1 = coset0(e1[0], e1[1], e1[2]);
            const int nm1 = e1[best_ax];
            int ir2 = 0;
            if (nm1 > 0) {
              int e2[3] = {e1[0], e1[1], e1[2]};
              e2[best_ax] -= 1;
              ir2 = coset0(e2[0], e2[1], e2[2]);
            }
            vrr_steps[l].push_back({static_cast<uint16_t>(idx),
                                    static_cast<uint16_t>(ir1),
                                    static_cast<uint16_t>(ir2),
                                    static_cast<uint8_t>(best_ax),
                                    static_cast<uint8_t>(nm1)});
          }
          if (l > 0 && l <= kOsMaxL) {
            const int ax = (lx > 0) ? 0 : ((ly > 0) ? 1 : 2);
            int e1[3] = {lx, ly, lz};
            e1[ax] -= 1;
            const int ibm = coset0(e1[0], e1[1], e1[2]);
            hrr_steps[l].push_back({static_cast<uint16_t>(idx),
                                    static_cast<uint16_t>(ibm),
                                    static_cast<uint8_t>(ax)});
          }
          if (l < kOsMaxL) {
            deriv[idx].cop[0] = static_cast<uint16_t>(coset0(lx + 1, ly, lz));
            deriv[idx].cop[1] = static_cast<uint16_t>(coset0(lx, ly + 1, lz));
            deriv[idx].cop[2] = static_cast<uint16_t>(coset0(lx, ly, lz + 1));
            deriv[idx].com[0] = (lx > 0) ? static_cast<uint16_t>(coset0(lx - 1, ly, lz)) : 0;
            deriv[idx].com[1] = (ly > 0) ? static_cast<uint16_t>(coset0(lx, ly - 1, lz)) : 0;
            deriv[idx].com[2] = (lz > 0) ? static_cast<uint16_t>(coset0(lx, ly, lz - 1)) : 0;
            deriv[idx].coef[0] = static_cast<double>(lx);
            deriv[idx].coef[1] = static_cast<double>(ly);
            deriv[idx].coef[2] = static_cast<double>(lz);
          }
        }
      }
      std::sort(vrr_steps[l].begin(), vrr_steps[l].end(),
                [](const VrrStep &a, const VrrStep &b) { return a.ir < b.ir; });
      if (l <= kOsMaxL) {
        std::sort(hrr_steps[l].begin(), hrr_steps[l].end(),
                  [](const HrrStep &a, const HrrStep &b) { return a.ib < b.ib; });
      }
    }

    for (int mm = 0; mm <= kOsMaxM; ++mm) {
      int cur = 0;
      const int nc = ncoset(mm);
      for (int ir = 0; ir < nc; ++ir) {
        vrr_off[mm][ir] = static_cast<uint16_t>(cur);
        cur += (mm - shell_of[ir] + 1);
      }
      vrr_size[mm] = cur;

      int32_t hcur = 0;
      const int lb_lim = std::min(mm, kOsMaxL);
      const int ncb = ncoset(lb_lim);
      for (int ib = 0; ib < ncb; ++ib) {
        hrr_col_off[mm][ib] = hcur;
        hcur += ncoset(mm - shell_of[ib]);
      }
    }
  }
};

inline const OsTables &os_tables() {
  static const OsTables tab;
  return tab;
}

} // namespace cp2k::aobasis

#endif /* CP2K_AOBASIS_CORE_OS_TABLES_HPP */
