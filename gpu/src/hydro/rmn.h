// Port of the conserved-to-primitive inversion (srcext/YK/rmn.cpp).
//
// Given Q = T^{0mu} and the charge densities (without the tau factor), find
// the flow speed v by a safeguarded Newton iteration (Numerical Recipes'
// rtsafe: Newton step unless it leaves the bracket [vl, vh] or converges too
// slowly, then bisection), with the pressure from the EoS table at every
// iteration. Upstream's diagnostic printouts are dropped; the arithmetic is unchanged.
#pragma once
#include <cmath>
#include "common/hd.h"
#include "hydro/eos3f.h"
#include "hydro/state.h"

namespace epos4gpu {

// Primitive variables of one cell (energy density, pressure, charges, velocity).
struct Prim {
  double e, p, nb, nq, ns, vx, vy, vz;
};

// transformPV / transformPVBulk share all but the bulk term; Bulk=true adds Pi
// to the pressure inside the iteration (not in the final p), as upstream does.
// Q is modified in place (momentum rescaled if |M| > Q[T_]), as upstream.
// Returns false where transformPVBulk would call handler() (nb is NaN).
template <bool Bulk>
EPOS4GPU_HDI bool transformPVImpl(const EoSTableView& eos, double Pi, double* Q, Prim& r) {
  const int MAXIT = 100;
  const double dpe = 1. / 3.;
  const double corrf = 0.9999;
  double v, vl = 0., vh = 1., dvold, dv, f, df;
  double& e = r.e; double& p = r.p; double& nb = r.nb; double& nq = r.nq; double& ns = r.ns;
  double& vx = r.vx; double& vy = r.vy; double& vz = r.vz;
  EoSHint hint;  // the lookups of one inversion start from the previous brackets
  double M = sqrt(Q[X_] * Q[X_] + Q[Y_] * Q[Y_] + Q[Z_] * Q[Z_]);
  if (Q[T_] <= 0.) { e = 0.; p = 0.; vx = vy = vz = 0.; nb = nq = ns = 0.; return true; }
  if (M == 0.) {
    e = Q[T_]; vx = 0.; vy = 0.; vz = 0.; nb = Q[NB_]; nq = Q[NQ_]; ns = Q[NS_];
    p = Bulk ? eosPWarm(eos, e, nb, nq, ns, hint) + Pi : eosPWarm(eos, e, nb, nq, ns, hint);
    return true;
  }
  if (M > Q[T_]) {
    Q[X_] *= corrf * Q[T_] / M;
    Q[Y_] *= corrf * Q[T_] / M;
    Q[Z_] *= corrf * Q[T_] / M;
    M = Q[T_] * corrf;
  }

  v = 0.5 * (vl + vh);
  e = Q[T_] - M * v;
  if (e < 0.) e = 0.;
  nb = Q[NB_] * sqrt(1 - v * v);
  nq = Q[NQ_] * sqrt(1 - v * v);
  ns = Q[NS_] * sqrt(1 - v * v);
  p = Bulk ? eosPWarm(eos, e, nb, nq, ns, hint) + Pi : eosPWarm(eos, e, nb, nq, ns, hint);
  f = (Q[T_] + p) * v - M;
  df = (Q[T_] + p) - M * v * dpe;
  dvold = vh - vl;
  dv = dvold;
  for (int i = 0; i < MAXIT; i++) {
    if ((f + df * (vh - v)) * (f + df * (vl - v)) > 0. || fabs(2. * f) > fabs(dvold * df)) {  // bisection
      dvold = dv;
      dv = 0.5 * (vh - vl);
      v = vl + dv;
    } else {  // Newton
      dvold = dv;
      dv = f / df;
      v -= dv;
    }
    if (fabs(dv) < 0.00001) break;

    e = Q[T_] - M * v;
    if (e < 0.) e = 0.;
    nb = Q[NB_] * sqrt(1 - v * v);
    nq = Q[NQ_] * sqrt(1 - v * v);
    ns = Q[NS_] * sqrt(1 - v * v);
    p = Bulk ? eosPWarm(eos, e, nb, nq, ns, hint) + Pi : eosPWarm(eos, e, nb, nq, ns, hint);
    f = (Q[T_] + p) * v - M;
    df = (Q[T_] + p) - M * v * dpe;

    if (f > 0.) vh = v;
    else vl = v;
  }
  vx = v * Q[X_] / M;
  vy = v * Q[Y_] / M;
  vz = v * Q[Z_] / M;
  e = Q[T_] - M * v;
  p = eosPWarm(eos, e, nb, nq, ns, hint);
  nb = Q[NB_] * sqrt(1 - vx * vx - vy * vy - vz * vz);
  nq = Q[NQ_] * sqrt(1 - vx * vx - vy * vy - vz * vz);
  ns = Q[NS_] * sqrt(1 - vx * vx - vy * vy - vz * vz);
  if (Bulk && !(nb < 0. || nb >= 0.)) return false;
  return true;
}

EPOS4GPU_HDI void transformPV(const EoSTableView& eos, double* Q, Prim& r) {
  transformPVImpl<false>(eos, 0., Q, r);
}

EPOS4GPU_HDI bool transformPVBulk(const EoSTableView& eos, double Pi, double* Q, Prim& r) {
  return transformPVImpl<true>(eos, Pi, Q, r);
}

}  // namespace epos4gpu
