// Port of the EoS3f table lookup (src/MS/eo3.cpp) and of EoS::s (src/MS/eos.cpp).
//
// The arithmetic is kept expression by expression as in the original,
// including its quirks (e.g. a negative energy density is zeroed but the
// lookup still runs; getun clamps n with the lower energy row's bounds and
// reuses the clamped value for the upper row), so that results are bit-identical.
#pragma once
#include <cmath>
#include "common/hd.h"

namespace epos4gpu {

// Read-only view of the tables of an EoS3f object. ngrid is stored as one
// contiguous ne x nn row-major array (EoS3f uses an array of row pointers;
// the values are the same).
struct EoSTableView {
  int ne, nn;
  const double* egrid;  // [ne]
  const double* ngrid;  // [ne*nn]
  const double* T;      // [ne*nn^3], index ie + ne*ib + ne*nn*iq + ne*nn*nn*is
  const double* pre;
  const double* mub;
  const double* muq;
  const double* mus;

  EPOS4GPU_HDI int index(int ie, int ib, int iq, int is) const {
    return ie + ne * ib + ne * nn * iq + ne * nn * nn * is;
  }
  EPOS4GPU_HDI double ng(int ie, int k) const { return ngrid[ie * nn + k]; }
};

// std::min / std::max semantics (first argument wins ties and NaNs), which
// differ from fmin/fmax for signed zeros and NaN.
EPOS4GPU_HDI double vmin(double a, double b) { return (b < a) ? b : a; }
EPOS4GPU_HDI double vmax(double a, double b) { return (a < b) ? b : a; }

// EoS3f::getue: bracketing energy-grid index (bisection) and the weight.
EPOS4GPU_HDI void eosGetue(const EoSTableView& t, double e, int& ixe, double& ue) {
  int k, k1, k2;
  k1 = 0;
  k2 = t.ne - 1;
  for (; k2 - k1 > 1;) { k = (k1 + k2) / 2; if (e < t.egrid[k]) k2 = k; else k1 = k; }
  ixe = k1;
  if (ixe > t.ne - 2) ixe = t.ne - 2;
  double dxe = t.egrid[k2] - t.egrid[k1];
  double xem = e - t.egrid[k1];
  ue = xem / dxe;
}

// EoS3f::getun: density-grid brackets on the energy rows ie and ie+1.
EPOS4GPU_HDI void eosGetun(const EoSTableView& t, int ie, double n, int& ixn_low, int& ixn_up,
                           double& un_low, double& un_up) {
  int k, k1, k2;
  const int nn = t.nn;
  k1 = 0;
  k2 = nn - 1;
  if (n > t.ng(ie, nn - 1)) n = t.ng(ie, nn - 1);
  if (n < t.ng(ie, 0)) n = t.ng(ie, 0);
  for (; k2 - k1 > 1;) { k = (k1 + k2) / 2; if (n < t.ng(ie, k)) k2 = k; else k1 = k; }
  ixn_low = k1;
  if (ixn_low > nn - 2) ixn_low = nn - 2;
  if (ixn_low < 0) ixn_low = 0;
  double dxn = t.ng(ie, k2) - t.ng(ie, k1);
  double xnm = n - t.ng(ie, k1);
  un_low = 0;
  if (dxn > 0.) un_low = xnm / dxn;
  k1 = 0;
  k2 = nn - 1;
  for (; k2 - k1 > 1;) { k = (k1 + k2) / 2; if (n < t.ng(ie + 1, k)) k2 = k; else k1 = k; }
  ixn_up = k1;
  if (ixn_up > nn - 2) ixn_up = nn - 2;
  if (ixn_up < 0) ixn_up = 0;
  dxn = t.ng(ie + 1, k2) - t.ng(ie + 1, k1);
  xnm = n - t.ng(ie + 1, k1);
  un_up = 0;
  if (dxn > 0.) un_up = xnm / dxn;
}

// ------------------------------------------------- warm-started bracket search
//
// The Newton iteration of transformPV looks the table up at points that move
// very little from one iteration to the next, and upstream restarts every
// bisection from scratch (about 7 dependent loads for the energy and 6 for each
// of the 6 density rows). For a non-decreasing grid the bisection's answer is
// unique: the largest k in 1..n-2 with !(x < g[k]), or 0 if there is none
// (for x = NaN the predicate holds everywhere and the answer is n-2). Starting
// from the previous answer and stepping to the first index where the predicate
// changes finds the same k, usually after one comparison, and the first loads
// of the seven searches are independent of each other. EoSTable::loadBinary
// rejects tables whose grids are not non-decreasing.
template <class G>
EPOS4GPU_HDI int bracketWalk(const G& g, int n, double x, int k) {
  if (k > n - 2) k = n - 2;
  if (k < 0) k = 0;
  if (k >= 1 && x < g(k)) {
    do k--; while (k >= 1 && x < g(k));
  } else {
    while (k + 1 <= n - 2 && !(x < g(k + 1))) k++;
  }
  return k;
}

// Bracket indices of the last lookup, reused as starting points (-1: none).
struct EoSHint {
  int e = -1;
  int n[6] = {0, 0, 0, 0, 0, 0};  // nb low/up row, nq low/up, ns low/up
};

struct GridRow {
  const double* g;
  EPOS4GPU_HDI double operator()(int k) const { return g[k]; }
};

// EoS3f::eos: multilinear interpolation in (e, nb, nq, ns), 16 table corners.
EPOS4GPU_HDI void eosLookup(const EoSTableView& t, double e, double nb, double nq, double ns,
                            double& _T, double& _mub, double& _muq, double& _mus, double& _p) {
  if (e < 0.) { _T = _mub = _muq = _mus = _p = 0.; }  // as upstream: no return here
  int ixe, ixnb_low, ixnb_up, ixnq_low, ixnq_up, ixns_low, ixns_up;
  double ue, ub_low, ub_up, uq_low, uq_up, us_low, us_up;
  eosGetue(t, e, ixe, ue);
  eosGetun(t, ixe, nb, ixnb_low, ixnb_up, ub_low, ub_up);
  eosGetun(t, ixe, nq, ixnq_low, ixnq_up, uq_low, uq_up);
  eosGetun(t, ixe, ns, ixns_low, ixns_up, us_low, us_up);

  const double we[2] = {1. - ue, ue};
  const double wnb[2][2] = {{1. - ub_low, ub_low}, {1. - ub_up, ub_up}};
  const double wnq[2][2] = {{1. - uq_low, uq_low}, {1. - uq_up, uq_up}};
  const double wns[2][2] = {{1. - us_low, us_low}, {1. - us_up, us_up}};
  const int ixnb[2] = {ixnb_low, ixnb_up};
  const int ixnq[2] = {ixnq_low, ixnq_up};
  const int ixns[2] = {ixns_low, ixns_up};

  _T = _mub = _muq = _mus = _p = 0.;
  for (int je = 0; je < 2; je++)
    for (int jnb = 0; jnb < 2; jnb++)
      for (int jnq = 0; jnq < 2; jnq++)
        for (int jns = 0; jns < 2; jns++) {
          const int i = t.index(ixe + je, ixnb[je] + jnb, ixnq[je] + jnq, ixns[je] + jns);
          if (t.pre[i] == 999. && t.T[i] == 999.) {  // "NOSOL" corner: no solution
            _T = _mub = _muq = _mus = _p = 0.;
            return;
          }
          _p += we[je] * wnb[je][jnb] * wnq[je][jnq] * wns[je][jns] * t.pre[i];
          _T += we[je] * wnb[je][jnb] * wnq[je][jnq] * wns[je][jns] * t.T[i];
          _mub += we[je] * wnb[je][jnb] * wnq[je][jnq] * wns[je][jns] * t.mub[i];
          _muq += we[je] * wnb[je][jnb] * wnq[je][jnq] * wns[je][jns] * t.muq[i];
          _mus += we[je] * wnb[je][jnb] * wnq[je][jnq] * wns[je][jns] * t.mus[i];
        }
  if (_p < 0.) _p = 0.;
}

// Same brackets as eosGetue / eosGetun, searched from the hint (see bracketWalk).
EPOS4GPU_HDI void eosGetueWarm(const EoSTableView& t, double e, int& ixe, double& ue, EoSHint& h) {
  if (h.e < 0) {
    eosGetue(t, e, ixe, ue);
    h.e = ixe;
    return;
  }
  const int k1 = bracketWalk(GridRow{t.egrid}, t.ne, e, h.e);
  const int k2 = k1 + 1;
  ixe = k1;
  if (ixe > t.ne - 2) ixe = t.ne - 2;
  double dxe = t.egrid[k2] - t.egrid[k1];
  double xem = e - t.egrid[k1];
  ue = xem / dxe;
  h.e = ixe;
}

EPOS4GPU_HDI void eosGetunWarm(const EoSTableView& t, int ie, double n, int& ixn_low, int& ixn_up,
                               double& un_low, double& un_up, int& hlo, int& hup) {
  int k1, k2;
  const int nn = t.nn;
  if (n > t.ng(ie, nn - 1)) n = t.ng(ie, nn - 1);
  if (n < t.ng(ie, 0)) n = t.ng(ie, 0);
  k1 = bracketWalk(GridRow{t.ngrid + (long)ie * nn}, nn, n, hlo);
  k2 = k1 + 1;
  ixn_low = k1;
  if (ixn_low > nn - 2) ixn_low = nn - 2;
  if (ixn_low < 0) ixn_low = 0;
  double dxn = t.ng(ie, k2) - t.ng(ie, k1);
  double xnm = n - t.ng(ie, k1);
  un_low = 0;
  if (dxn > 0.) un_low = xnm / dxn;
  k1 = bracketWalk(GridRow{t.ngrid + (long)(ie + 1) * nn}, nn, n, hup);
  k2 = k1 + 1;
  ixn_up = k1;
  if (ixn_up > nn - 2) ixn_up = nn - 2;
  if (ixn_up < 0) ixn_up = 0;
  dxn = t.ng(ie + 1, k2) - t.ng(ie + 1, k1);
  xnm = n - t.ng(ie + 1, k1);
  un_up = 0;
  if (dxn > 0.) un_up = xnm / dxn;
  hlo = ixn_low;
  hup = ixn_up;
}

// EoS3f::p with warm-started brackets: bit-identical to eosP (below).
EPOS4GPU_HDI double eosPWarm(const EoSTableView& t, double e, double nb, double nq, double ns, EoSHint& h) {
  int ixe, ixnb_low, ixnb_up, ixnq_low, ixnq_up, ixns_low, ixns_up;
  double ue, ub_low, ub_up, uq_low, uq_up, us_low, us_up;
  const bool cold = h.e < 0;
  eosGetueWarm(t, e, ixe, ue, h);
  if (cold) {
    eosGetun(t, ixe, nb, ixnb_low, ixnb_up, ub_low, ub_up);
    eosGetun(t, ixe, nq, ixnq_low, ixnq_up, uq_low, uq_up);
    eosGetun(t, ixe, ns, ixns_low, ixns_up, us_low, us_up);
    h.n[0] = ixnb_low; h.n[1] = ixnb_up; h.n[2] = ixnq_low; h.n[3] = ixnq_up; h.n[4] = ixns_low; h.n[5] = ixns_up;
  } else {
    eosGetunWarm(t, ixe, nb, ixnb_low, ixnb_up, ub_low, ub_up, h.n[0], h.n[1]);
    eosGetunWarm(t, ixe, nq, ixnq_low, ixnq_up, uq_low, uq_up, h.n[2], h.n[3]);
    eosGetunWarm(t, ixe, ns, ixns_low, ixns_up, us_low, us_up, h.n[4], h.n[5]);
  }
  const double we[2] = {1. - ue, ue};
  const double wnb[2][2] = {{1. - ub_low, ub_low}, {1. - ub_up, ub_up}};
  const double wnq[2][2] = {{1. - uq_low, uq_low}, {1. - uq_up, uq_up}};
  const double wns[2][2] = {{1. - us_low, us_low}, {1. - us_up, us_up}};
  const int ixnb[2] = {ixnb_low, ixnb_up};
  const int ixnq[2] = {ixnq_low, ixnq_up};
  const int ixns[2] = {ixns_low, ixns_up};
  double _p = 0.;
  for (int je = 0; je < 2; je++)
    for (int jnb = 0; jnb < 2; jnb++)
      for (int jnq = 0; jnq < 2; jnq++)
        for (int jns = 0; jns < 2; jns++) {
          const int i = t.index(ixe + je, ixnb[je] + jnb, ixnq[je] + jnq, ixns[je] + jns);
          if (t.pre[i] == 999. && t.T[i] == 999.) return 0.;  // NOSOL
          _p += we[je] * wnb[je][jnb] * wnq[je][jnq] * wns[je][jns] * t.pre[i];
        }
  if (_p < 0.) _p = 0.;
  return _p;
}

// EoS3f::p. Upstream calls the full eos() and discards T and the chemical
// potentials; here only the pressure is accumulated (16 table loads, not 80),
// with the same corners, order, NOSOL exit and clamp: bit-identical.
EPOS4GPU_HDI double eosP(const EoSTableView& t, double e, double nb, double nq, double ns) {
  EoSHint h;  // cold: plain bisections
  return eosPWarm(t, e, nb, nq, ns, h);
}

// EoS::s: entropy density from the thermodynamic relation.
EPOS4GPU_HDI double eosS(const EoSTableView& t, double e, double nb, double nq, double ns) {
  double T, mub, muq, mus, p;
  eosLookup(t, e, nb, nq, ns, T, mub, muq, mus, p);
  if (T > 0.0) return (e + p - mub * nb - muq * nq - mus * ns) / T;
  else return 0.;
}

// EoS::cs2 / EoS::cs: constant speed of sound used by the HLLE wave estimates.
EPOS4GPU_HDI double eosCs2() { return 1. / 3.; }
EPOS4GPU_HDI double eosCs() { return sqrt(1. / 3.); }

}  // namespace epos4gpu
