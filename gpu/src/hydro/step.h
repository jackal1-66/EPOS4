// Port of Hydro::performStep (srcext/YK/hdo.cpp) and the Cell/Fluid methods it
// uses (cll.cpp, fld.cpp, trancoeff.cpp), as per-face and per-cell functions.
//
// Why the step is cut this way
// ----------------------------
// vHLLE walks the faces direction by direction and *scatters* each face flux
// into both neighbouring cells (left -= F, right += F). On a GPU a scatter
// needs atomics, whose order of additions is not reproducible, so the results
// would not be bit-identical to the CPU. Instead:
//   1. a face function computes the flux through one face and whether vHLLE
//      would add it at all (it returns early in several cases);
//   2. a cell function *gathers* the fluxes of its six faces in the order the
//      CPU loops deliver them: +F(x, left face), -F(x, right face), then y, then z.
// Floating-point addition is not associative, so the order matters; with it
// preserved every cell sees the same sequence of roundings as on the CPU.
//
// Each function reads only data that the CPU code leaves unchanged during the
// corresponding loop, which is what makes the cells (or faces) independent.
// Every expression is kept as written upstream (same operand order, same
// parenthesisation), because a*b/c and a*(b/c) round differently.
#pragma once
#include <cmath>
#include "common/hd.h"
#include "hydro/eos3f.h"
#include "hydro/rmn.h"
#include "hydro/state.h"

namespace epos4gpu {

// ---------------------------------------------------------------- utilities

// index44 (cll.cpp): position of pi^{mu nu} in the 10-component symmetric storage
EPOS4GPU_HDI int index44(int i, int j) {
  if (j < i) return (i * (i + 1)) / 2 + j;
  else return (j * (j + 1)) / 2 + i;
}

// minmod limiter (cll.cpp)
EPOS4GPU_HDI double minmod(double a, double b) {
  if (a * b <= 0.) return 0.;
  if (fabs(a) > fabs(b)) return b;
  else return a;
}

// sign (eo3.cpp)
EPOS4GPU_HDI double sign(double x) {
  if (x > 0) return 1.;
  else if (x < 0.) return -1.;
  else return 0.;
}

template <class C>
EPOS4GPU_HDI double getLM(const C& c) { return vmax(c.m[0], vmax(c.m[1], c.m[2])); }

// Cell::addFlux: the component-wise += with the exact arguments vHLLE passes
EPOS4GPU_HDI void addFlux(double* acc, double Ft, double Fx, double Fy, double Fz, double Fnb,
                          double Fnq, double Fns) {
  acc[T_] += Ft; acc[X_] += Fx; acc[Y_] += Fy; acc[Z_] += Fz;
  acc[NB_] += Fnb; acc[NQ_] += Fnq; acc[NS_] += Fns;
}

// Cell::addM: grow the fill fraction; once above 0.9 in any direction the cell is full
template <class C>
EPOS4GPU_HDI void addM(C&& c, int dir, double inc) {
  c.m[dir - 1] += inc;
  if (c.m[dir - 1] > 0.9) for (int i = 0; i < 3; i++) c.m[i] = 1.;
}

// Unit step along direction dir (1=x, 2=y, 3=z)
EPOS4GPU_HDI void dirStep(int dir, int& sx, int& sy, int& sz) {
  sx = dir == X_ ? 1 : 0; sy = dir == Y_ ? 1 : 0; sz = dir == Z_ ? 1 : 0;
}

// ------------------------------------------------- primitive-variable getters

// Cell::getPrimVar / getPrimVarHCenter / getPrimVarPrev: transformPV of Q/tau
template <class A>
EPOS4GPU_HDI void primCenter(const EoSTableView& eos, const A& Qsrc, double tau, Prim& r) {
  double _Q[7];
  for (int i = 0; i < 7; i++) _Q[i] = Qsrc[i] / tau;
  transformPV(eos, _Q, r);
}

// Cell::getPrimVarLeft/Right (and the H variants): minmod-limited linear
// reconstruction at the left (side=-1) or right (side=+1) face of the cell.
template <class A, class B, class C>
EPOS4GPU_HDI void primFace(const EoSTableView& eos, const A& Q, const B& Qnext, const C& Qprev, double tau,
                           int side, Prim& r) {
  double dQ[7], Qf[7];
  for (int i = 0; i < 7; i++) dQ[i] = minmod((Qnext[i] - Q[i]) / 2., (Q[i] - Qprev[i]) / 2.);
  if (side < 0) for (int i = 0; i < 7; i++) Qf[i] = (Q[i] - dQ[i]) / tau;
  else for (int i = 0; i < 7; i++) Qf[i] = (Q[i] + dQ[i]) / tau;
  transformPV(eos, Qf, r);
}

// Cell::getPrimVarFull: inversion of the ideal part of Qfull, with the bulk pressure
template <class C>
EPOS4GPU_HDI bool primFull(const EoSTableView& eos, const C& c, double tau, Prim& r) {
  double Qideal[7];
  for (int i = 0; i < 4; i++) Qideal[i] = c.Qfull[i] / tau - c.pi[index44(0, i)];
  for (int i = 4; i < 7; i++) Qideal[i] = c.Qfull[i] / tau;
  return transformPVBulk(eos, c.Pi, Qideal, r);
}

// ------------------------------------------------------------ updateM (fld.cpp)

// Fluid::updateM, first loop: dm of one cell from the neighbours' m.
template <class FV>
EPOS4GPU_HDI void updateMDelta(const FV& f, const Grid& g, int ix, int iy, int iz, double tau,
                               double dt) {
  auto&& c = f(ix, iy, iz);
  c.dm[0] = 0.; c.dm[1] = 0.; c.dm[2] = 0.;
  if (getLM(c) < 1.) {
    if (f(ix + 1, iy, iz).m[0] >= 1. || f(ix - 1, iy, iz).m[0] >= 1.) c.dm[0] = dt / g.dx;
    if (f(ix, iy + 1, iz).m[1] >= 1. || f(ix, iy - 1, iz).m[1] >= 1.) c.dm[1] = dt / g.dy;
    if (f(ix, iy, iz + 1).m[2] >= 1. || f(ix, iy, iz - 1).m[2] >= 1.) c.dm[2] = dt / g.dz / tau;
    if (c.dm[0] == 0. && c.dm[1] == 0.) {
      if (getLM(f(ix + 1, iy + 1, iz)) >= 1. || getLM(f(ix + 1, iy - 1, iz)) >= 1. ||
          getLM(f(ix - 1, iy + 1, iz)) >= 1. || getLM(f(ix - 1, iy - 1, iz)) >= 1.) {
        c.dm[0] = 0.707 * dt / g.dx;
        c.dm[1] = 0.707 * dt / g.dy;
      }
    }
  }
}

// Fluid::updateM, second loop
template <class C>
EPOS4GPU_HDI void updateMApply(C&& c) {
  addM(c, X_, c.dm[0]);
  addM(c, Y_, c.dm[1]);
  addM(c, Z_, c.dm[2]);
}

// ------------------------------------------------------- ideal HLLE fluxes

// Hydro::hlle_flux for the face between cell L=(ix,iy,iz) and its neighbour R
// in direction dir. Returns 1 and the flux if vHLLE would add it, 0 if it
// returns early, or a negative StepError where vHLLE exits.
template <class FV, class Out>
EPOS4GPU_HDI int hlleFace(const FV& f, const Grid& g, const EoSTableView& eos,
                          const StepParams& sp, int ix, int iy, int iz, int dir, int mode,
                          const Out& flux) {
  int sx, sy, sz;
  dirStep(dir, sx, sy, sz);
  auto&& left = f(ix, iy, iz);
  auto&& right = f(ix + sx, iy + sy, iz + sz);
  auto&& leftPrev = f(ix - sx, iy - sy, iz - sz);
  auto&& rightNext = f(ix + 2 * sx, iy + 2 * sy, iz + 2 * sz);
  const double tau = sp.tau, dt = sp.dt;

  double el, er, pl, pr, nbl, nql, nsl, nbr, nqr, nsr, vxl, vxr, vyl, vyr, vzl, vzr, bl = 0.0,
         br = 0.0, csb, vb, El, Er, dx = 0.0;
  double Ftl = 0., Fxl = 0., Fyl = 0., Fzl = 0., Fbl = 0., Fql = 0., Fsl = 0., Ftr = 0., Fxr = 0.,
         Fyr = 0., Fzr = 0., Fbr = 0., Fqr = 0., Fsr = 0.;
  double U1l, U2l, U3l, U4l, Ubl, Uql, Usl, U1r, U2r, U3r, U4r, Ubr, Uqr, Usr;
  const double dta = mode == 0 ? dt / 2. : dt;
  double tauFactor;
  Prim pL, pR;
  if (mode == PREDICT) {
    // left->getPrimVarRight, right->getPrimVarLeft (from Q)
    primFace(eos, left.Q, right.Q, leftPrev.Q, tau, +1, pL);
    primFace(eos, right.Q, rightNext.Q, left.Q, tau, -1, pR);
    tauFactor = tau + 0.25 * dt;
  } else {
    // left->getPrimVarHRight, right->getPrimVarHLeft (from Qh)
    primFace(eos, left.Qh, right.Qh, leftPrev.Qh, tau, +1, pL);
    primFace(eos, right.Qh, rightNext.Qh, left.Qh, tau, -1, pR);
    tauFactor = tau + 0.5 * dt;
  }
  el = pL.e; pl = pL.p; nbl = pL.nb; nql = pL.nq; nsl = pL.ns; vxl = pL.vx; vyl = pL.vy; vzl = pL.vz;
  er = pR.e; pr = pR.p; nbr = pR.nb; nqr = pR.nq; nsr = pR.ns; vxr = pR.vx; vyr = pR.vy; vzr = pR.vz;
  El = (el + pl) / (1 - vxl * vxl - vyl * vyl - vzl * vzl);
  Er = (er + pr) / (1 - vxr * vxr - vyr * vyr - vzr * vzr);

  if (el < 0.) { el = 0.; pl = 0.; }
  if (er < 0.) { er = 0.; pr = 0.; }

  if (el > 1e10) return -kErrEnergyTooLarge;

  // vacuum treatment
  if (el == 0. && er == 0.) return 0;
  if (pr < 0.) {
    // upstream recomputes both sides from Q (also in the corrector); El, Er are kept
    primFace(eos, left.Q, right.Q, leftPrev.Q, tau, +1, pL);
    primFace(eos, right.Q, rightNext.Q, left.Q, tau, -1, pR);
    el = pL.e; pl = pL.p; nbl = pL.nb; nql = pL.nq; nsl = pL.ns; vxl = pL.vx; vyl = pL.vy; vzl = pL.vz;
    er = pR.e; pr = pR.p; nbr = pR.nb; nqr = pR.nq; nsr = pR.ns; vxr = pR.vx; vyr = pR.vy; vzr = pR.vz;
  }

  if (left.m[dir - 1] < 1. && right.m[dir - 1] < 1.) return 0;

  double gammal = 1. / sqrt(1 - vxl * vxl - vyl * vyl - vzl * vzl);
  double gammar = 1. / sqrt(1 - vxr * vxr - vyr * vyr - vzr * vzr);
  U1l = gammal * gammal * (el + pl) * vxl;
  U2l = gammal * gammal * (el + pl) * vyl;
  U3l = gammal * gammal * (el + pl) * vzl;
  U4l = gammal * gammal * (el + pl) - pl;
  Ubl = gammal * nbl;
  Uql = gammal * nql;
  Usl = gammal * nsl;

  U1r = gammar * gammar * (er + pr) * vxr;
  U2r = gammar * gammar * (er + pr) * vyr;
  U3r = gammar * gammar * (er + pr) * vzr;
  U4r = gammar * gammar * (er + pr) - pr;
  Ubr = gammar * nbr;
  Uqr = gammar * nqr;
  Usr = gammar * nsr;

  // pow(x,2) upstream; GCC folds it to x*x, written out here
  const double sEl = sqrt(El), sEr = sqrt(Er);
  const double sSum2 = (sEl + sEr) * (sEl + sEr);
  if (dir == X_) {
    Ftl = U4l * vxl + pl * vxl;
    Fxl = U1l * vxl + pl;
    Fyl = U2l * vxl;
    Fzl = U3l * vxl;
    Fbl = Ubl * vxl;
    Fql = Uql * vxl;
    Fsl = Usl * vxl;

    Ftr = U4r * vxr + pr * vxr;
    Fxr = U1r * vxr + pr;
    Fyr = U2r * vxr;
    Fzr = U3r * vxr;
    Fbr = Ubr * vxr;
    Fqr = Uqr * vxr;
    Fsr = Usr * vxr;

    const double dv = vxl - vxr;
    csb = sqrt(eosCs2() + 0.5 * sqrt(El * Er) / sSum2 * (dv * dv));
    vb = (sEl * vxl + sEr * vxr) / (sEl + sEr);
    bl = vmin(0., vmin((vb - csb) / (1 - vb * csb), (vxl - eosCs()) / (1 - vxl * eosCs())));
    br = vmax(0., vmax((vb + csb) / (1 + vb * csb), (vxr + eosCs()) / (1 + vxr * eosCs())));

    dx = g.dx;

    if (el == 0.) bl = -1.;
    if (er == 0.) br = 1.;
  }
  if (dir == Y_) {
    Ftl = U4l * vyl + pl * vyl;
    Fxl = U1l * vyl;
    Fyl = U2l * vyl + pl;
    Fzl = U3l * vyl;
    Fbl = Ubl * vyl;
    Fql = Uql * vyl;
    Fsl = Usl * vyl;

    Ftr = U4r * vyr + pr * vyr;
    Fxr = U1r * vyr;
    Fyr = U2r * vyr + pr;
    Fzr = U3r * vyr;
    Fbr = Ubr * vyr;
    Fqr = Uqr * vyr;
    Fsr = Usr * vyr;

    const double dv = vyl - vyr;
    csb = sqrt(eosCs2() + 0.5 * sqrt(El * Er) / sSum2 * (dv * dv));
    vb = (sEl * vyl + sEr * vyr) / (sEl + sEr);
    bl = vmin(0., vmin((vb - csb) / (1 - vb * csb), (vyl - eosCs()) / (1 - vyl * eosCs())));
    br = vmax(0., vmax((vb + csb) / (1 + vb * csb), (vyr + eosCs()) / (1 + vyr * eosCs())));

    dx = g.dy;

    if (el == 0.) bl = -1.;
    if (er == 0.) br = 1.;
  }
  if (dir == Z_) {
    double tau1 = tauFactor;
    Ftl = U4l * vzl / tau1 + pl * vzl / tau1;
    Fxl = U1l * vzl / tau1;
    Fyl = U2l * vzl / tau1;
    Fzl = U3l * vzl / tau1 + pl / tau1;
    Fbl = Ubl * vzl / tau1;
    Fql = Uql * vzl / tau1;
    Fsl = Usl * vzl / tau1;

    Ftr = U4r * vzr / tau1 + pr * vzr / tau1;
    Fxr = U1r * vzr / tau1;
    Fyr = U2r * vzr / tau1;
    Fzr = U3r * vzr / tau1 + pr / tau1;
    Fbr = Ubr * vzr / tau1;
    Fqr = Uqr * vzr / tau1;
    Fsr = Usr * vzr / tau1;

    // the 1/tau factors account for the eta coordinate
    const double dv = vzl - vzr;
    csb = sqrt(eosCs2() + 0.5 * sqrt(El * Er) / sSum2 * (dv * dv));
    vb = (sEl * vzl + sEr * vzr) / (sEl + sEr);
    bl = 1. / tau * vmin(0., vmin((vb - csb) / (1 - vb * csb), (vzl - eosCs()) / (1 - vzl * eosCs())));
    br = 1. / tau * vmax(0., vmax((vb + csb) / (1 + vb * csb), (vzr + eosCs()) / (1 + vzr * eosCs())));

    dx = g.dz;

    if (el == 0.) bl = -1. / tau;
    if (er == 0.) br = 1. / tau;
  }

  if (bl == 0. && br == 0.) return 0;

  flux[T_] = tauFactor * dta / dx * (-bl * br * (U4l - U4r) + br * Ftl - bl * Ftr) / (-bl + br);
  flux[X_] = tauFactor * dta / dx * (-bl * br * (U1l - U1r) + br * Fxl - bl * Fxr) / (-bl + br);
  flux[Y_] = tauFactor * dta / dx * (-bl * br * (U2l - U2r) + br * Fyl - bl * Fyr) / (-bl + br);
  flux[Z_] = tauFactor * dta / dx * (-bl * br * (U3l - U3r) + br * Fzl - bl * Fzr) / (-bl + br);
  flux[NB_] = tauFactor * dta / dx * (-bl * br * (Ubl - Ubr) + br * Fbl - bl * Fbr) / (-bl + br);
  flux[NQ_] = tauFactor * dta / dx * (-bl * br * (Uql - Uqr) + br * Fql - bl * Fqr) / (-bl + br);
  flux[NS_] = tauFactor * dta / dx * (-bl * br * (Usl - Usr) + br * Fsl - bl * Fsr) / (-bl + br);

  if (!(flux[NB_] >= 0. || flux[NB_] < 0.)) return -kErrFluxNaN;
  return 1;
}

// ------------------------------------------------------------ source terms

// Hydro::source: geometric source of Bjorken (tau, eta) coordinates
template <class A>
EPOS4GPU_HDI void source(const EoSTableView& eos, double tau1, const A& Q, double* S) {
  double _Q[7];
  Prim r;
  for (int i = 0; i < 7; i++) _Q[i] = Q[i] / tau1;  // no tau factor in _Q
  transformPV(eos, _Q, r);  // may rescale _Q's momentum, as upstream
  const double p = r.p, vz = r.vz;
  S[T_] = -_Q[T_] * vz * vz - p * (1. + vz * vz);
  S[X_] = 0.;
  S[Y_] = 0.;
  S[Z_] = -_Q[Z_];
  S[NB_] = 0.;
  S[NQ_] = 0.;
  S[NS_] = 0.;
}

// Hydro::source_step: adds the source of one cell to its flux accumulator
template <class C>
EPOS4GPU_HDI void sourceStep(const EoSTableView& eos, const StepParams& sp, const C& c,
                             int mode, double* acc) {
  const double _dt = mode == PREDICT ? sp.dt / 2. : sp.dt;
  double tau1;
  double k[7];
  if (mode == PREDICT) { tau1 = sp.tau; source(eos, tau1, c.Q, k); }
  else { tau1 = sp.tau + 0.5 * sp.dt; source(eos, tau1, c.Qh, k); }
  for (int i = 0; i < 7; i++) k[i] *= _dt;
  addFlux(acc, k[T_], k[X_], k[Y_], k[Z_], k[NB_], k[NQ_], k[NS_]);
}

// --------------------------------------------------------- flux gathering

// Storage of the face fluxes: face (cell idx, dir) is the face between cell idx
// and its +dir neighbour. valid[] holds hlleFace's return value. Component-major
// ([dir][component][cell]), so that a wave writes and reads contiguous blocks.
struct FaceBuffer {
  double* flux;       // [3][7][ncells]
  signed char* valid; // [3][ncells]
  long ncells;
  EPOS4GPU_HDI Strided F(int dir, long idx) const { return Strided{flux + (dir - 1) * 7 * ncells + idx, ncells}; }
  EPOS4GPU_HDI signed char& V(int dir, long idx) const { return valid[(dir - 1) * ncells + idx]; }
};

// Gather the ideal fluxes of the six faces of cell (ix,iy,iz) in vHLLE's order.
// Within each direction the face on the lower side is visited first by the
// CPU loop (it belongs to the lower cell index), so: +F(lower), -F(upper).
EPOS4GPU_HDI void gatherIdeal(const FaceBuffer& fb, const Grid& g, int ix, int iy, int iz,
                              double* acc) {
  const int n[3] = {g.nx, g.ny, g.nz};
  const int i3[3] = {ix, iy, iz};
  for (int dir = 1; dir <= 3; dir++) {
    int sx, sy, sz;
    dirStep(dir, sx, sy, sz);
    const int i = i3[dir - 1];
    if (i > 0) {
      const long lo = (ix - sx) + (long)g.nx * (iy - sy) + (long)g.nx * g.ny * (iz - sz);
      if (fb.V(dir, lo) == 1) {
        const Strided F = fb.F(dir, lo);
        addFlux(acc, F[T_], F[X_], F[Y_], F[Z_], F[NB_], F[NQ_], F[NS_]);
      }
    }
    if (i < n[dir - 1] - 1) {
      const long me = ix + (long)g.nx * iy + (long)g.nx * g.ny * iz;
      if (fb.V(dir, me) == 1) {
        const Strided F = fb.F(dir, me);
        addFlux(acc, -F[T_], -F[X_], -F[Y_], -F[Z_], -F[NB_], -F[NQ_], -F[NS_]);
      }
    }
  }
}

// Same for the viscous fluxes, which vHLLE adds as (F[0..3], 0, 0, 0).
EPOS4GPU_HDI void gatherViscous(const FaceBuffer& fb, const Grid& g, int ix, int iy, int iz,
                                double* acc) {
  const int n[3] = {g.nx, g.ny, g.nz};
  const int i3[3] = {ix, iy, iz};
  for (int dir = 1; dir <= 3; dir++) {
    int sx, sy, sz;
    dirStep(dir, sx, sy, sz);
    const int i = i3[dir - 1];
    if (i > 0) {
      const long lo = (ix - sx) + (long)g.nx * (iy - sy) + (long)g.nx * g.ny * (iz - sz);
      if (fb.V(dir, lo) == 1) {
        const Strided F = fb.F(dir, lo);
        addFlux(acc, F[T_], F[X_], F[Y_], F[Z_], 0., 0., 0.);
      }
    }
    if (i < n[dir - 1] - 1) {
      const long me = ix + (long)g.nx * iy + (long)g.nx * g.ny * iz;
      if (fb.V(dir, me) == 1) {
        const Strided F = fb.F(dir, me);
        addFlux(acc, -F[T_], -F[X_], -F[Y_], -F[Z_], 0., 0., 0.);
      }
    }
  }
}

// Predictor cell update (performStep loops 1 and 3): Qprev, gather, source,
// Qh = Q + flux, clear.
template <class FV>
EPOS4GPU_HDI void predictorCell(const FV& f, const Grid& g, const EoSTableView& eos,
                                const StepParams& sp, const FaceBuffer& fb, int ix, int iy, int iz) {
  auto&& c = f(ix, iy, iz);
  for (int i = 0; i < 7; i++) c.Qprev[i] = c.Q[i];  // saveQprev
  double acc[7] = {0., 0., 0., 0., 0., 0., 0.};    // clearFlux
  gatherIdeal(fb, g, ix, iy, iz, acc);
  sourceStep(eos, sp, c, PREDICT, acc);
  for (int i = 0; i < 7; i++) c.Qh[i] = c.Q[i] + acc[i];  // updateQtoQhByFlux
  for (int i = 0; i < 7; i++) c.flux[i] = 0.;             // clearFlux
}

// Corrector cell update: gather, source, Q += flux, Qfull += flux, clear.
template <class FV>
EPOS4GPU_HDI void correctorCell(const FV& f, const Grid& g, const EoSTableView& eos,
                                const StepParams& sp, const FaceBuffer& fb, int ix, int iy, int iz) {
  auto&& c = f(ix, iy, iz);
  double acc[7] = {0., 0., 0., 0., 0., 0., 0.};
  gatherIdeal(fb, g, ix, iy, iz, acc);
  sourceStep(eos, sp, c, CORRECT, acc);
  for (int i = 0; i < 7; i++) c.Q[i] += acc[i];      // updateByFlux
  for (int i = 0; i < 7; i++) c.Qfull[i] += acc[i];
  for (int i = 0; i < 7; i++) c.flux[i] = 0.;        // clearFlux
}

// --------------------------------------------------- ghost cells (fld.cpp)

// Fluid::correctImagCells / correctImagCellsFull copy the cells at index 2 and
// n-3 into the two ghost layers, sweeping z, then y, then x. Following the
// sweeps through, every ghost cell ends up with the values of the interior cell
// obtained by clamping each index to [2, n-3], filtered once by setQ/setQfull
// (zero the vector if its time component is negative). The interior is never
// written, so each ghost cell can be filled independently.
EPOS4GPU_HDI bool isGhost(const Grid& g, int ix, int iy, int iz) {
  return ix < 2 || ix > g.nx - 3 || iy < 2 || iy > g.ny - 3 || iz < 2 || iz > g.nz - 3;
}

EPOS4GPU_HDI long ghostSource(const Grid& g, int ix, int iy, int iz) {
  ix = ix < 2 ? 2 : (ix > g.nx - 3 ? g.nx - 3 : ix);
  iy = iy < 2 ? 2 : (iy > g.ny - 3 ? g.ny - 3 : iy);
  iz = iz < 2 ? 2 : (iz > g.nz - 3 ? g.nz - 3 : iz);
  return ix + (long)g.nx * iy + (long)g.nx * g.ny * iz;
}

// Cell::setQ / setQh / setQfull filter
template <class D, class S>
EPOS4GPU_HDI void setFiltered(D&& dst, const S& src) {
  for (int i = 0; i < 7; i++) dst[i] = src[i];
  if (dst[T_] < 0.) { for (int i = 0; i < 7; i++) dst[i] = 0.; }
}

template <class FV>
EPOS4GPU_HDI void ghostIdeal(const FV& f, const Grid& g, int ix, int iy, int iz) {
  if (!isGhost(g, ix, iy, iz)) return;
  auto&& s = f.cell(ghostSource(g, ix, iy, iz));
  setFiltered(f(ix, iy, iz).Q, s.Q);
}

template <class FV>
EPOS4GPU_HDI void ghostFull(const FV& f, const Grid& g, int ix, int iy, int iz) {
  if (!isGhost(g, ix, iy, iz)) return;
  auto&& s = f.cell(ghostSource(g, ix, iy, iz));
  auto&& c = f(ix, iy, iz);
  setFiltered(c.Q, s.Q);
  setFiltered(c.Qfull, s.Qfull);
  for (int i = 0; i < 10; i++) c.pi[i] = s.pi[i];
  c.Pi = s.Pi;
}

// ------------------------------------------------------------ viscous part

// Primitive variables that the viscous loops need many times per cell. Upstream
// recomputes them at every use (a transformPV each): the half-step state of a
// cell 10 times (isRelax, NSquant, the advection, both sides of three viscous
// faces, visc_source_step), the half-step state at tau 6 times (by each
// neighbour's NSquant). Q, Qh and Qprev do not change between the ideal step
// and the end of the viscous loops, so each is inverted once per cell here and
// read back: the same function of the same inputs, hence the same bits.
enum PrimKind { kPrimQhHalf = 0, kPrimQhTau = 1, kPrimQprev = 2, kPrimQ = 3, kNumPrimKinds = 4 };

// makestephlle_ (ctrl.cpp) after a grid reduction: Q, pi and Pi of cell
// (ix, iy, iz) of the large grid gl, interpolated bilinearly in x, y from the
// evolved small grid gs, as upstream does it (same weights, same order, same
// clamped neighbours as Fluid::getCell, and Cell::setQ's reset of Q when
// Q[T_] < 0). out receives Q 7, pi 10, Pi.
template <class FV>
EPOS4GPU_HDI void interpolateLargeCell(const FV& fs, const Grid& gs, const Grid& gl, int ix, int iy, int iz,
                                       double out[18]) {
  const double xl = gl.minx + ix * gl.dx, yl = gl.miny + iy * gl.dy;  // Fluid::getX, getY
  const double xs0 = gs.minx + 0 * gs.dx, ys0 = gs.miny + 0 * gs.dy;
  const int ixS = (int)((xl - xs0) / gs.dx);
  const int iyS = (int)((yl - ys0) / gs.dy);
  const double xm = xl - ixS * gs.dx - xs0;
  const double ym = yl - iyS * gs.dy - ys0;
  const double wx[2] = {1.0 - xm / gs.dx, xm / gs.dx};
  const double wy[2] = {1.0 - ym / gs.dy, ym / gs.dy};
  double Qint[7] = {0., 0., 0., 0., 0., 0., 0.};
  double piInt[10] = {0., 0., 0., 0., 0., 0., 0., 0., 0., 0.};
  double PiInt = 0.;
  for (int iwx = 0; iwx < 2; iwx++)
    for (int iwy = 0; iwy < 2; iwy++) {
      int jx = ixS + iwx, jy = iyS + iwy, jz = iz;  // Fluid::getCell clamps
      jx = jx > 0 ? jx : 0; jx = jx < gs.nx ? jx : gs.nx - 1;
      jy = jy > 0 ? jy : 0; jy = jy < gs.ny ? jy : gs.ny - 1;
      jz = jz > 0 ? jz : 0; jz = jz < gs.nz ? jz : gs.nz - 1;
      auto&& cs = fs(jx, jy, jz);
      for (int i = 0; i < 7; i++) Qint[i] += wx[iwx] * wy[iwy] * cs.Q[i];
      for (int k = 0; k < 10; k++) piInt[k] += wx[iwx] * wy[iwy] * cs.pi[k];
      PiInt += wx[iwx] * wy[iwy] * cs.Pi;
    }
  if (Qint[T_] < 0.)
    for (int i = 0; i < 7; i++) Qint[i] = 0.;  // Cell::setQ
  for (int i = 0; i < 7; i++) out[i] = Qint[i];
  for (int k = 0; k < 10; k++) out[7 + k] = piInt[k];
  out[17] = PiInt;
}

// EPOS's energy check (function eechk in src/KW/h.f) for one cell: the two
// components of T^{mu nu} it needs, tmunu(4,3) and tmunu(4,4) (tau-eta and
// tau-tau), in the single precision of the Fortran code. v holds what the
// Fortran reads through getvalueshlle and getvisc10hlle: Q 7, pi 10, Pi of the
// cell (pi in index44 order). Every operation follows gfortran's evaluation of
// eechk, conversion by conversion: eps, b1..b3 and gamma, u, press, tmunu are
// default REAL; e, p, nb..., vx..., pishear, pibulk are DOUBLE PRECISION;
// PiEos returns REAL; itsy(4,3) = 7 and itsy(4,4) = 1 (1-based) select pi10[6]
// and pi10[0]. Requires FMA contraction off (as the whole build) and correctly
// rounded single-precision division and square root.
template <class V>
EPOS4GPU_HDI void energyCheckTerms(const EoSTableView& eos, const V& v, double tau, float& t43, float& t44) {
  Prim r;
  primCenter(eos, v, tau, r);  // getvalueshlle: Cell::getPrimVar at the hydro's tau
  const float eps = (float)r.e;  // eps=e
  const float b1 = (float)r.nb, b2 = (float)r.nq, b3 = (float)r.ns;
  // p=PiEos(4,eps,b1,b2,b3): eoshlle on the widened REALs, result rounded to REAL
  const double p = (double)(float)eosP(eos, (double)eps, (double)b1, (double)b2, (double)b3);
  // gamma=1; ggi=1-vx**2-vy**2-vz**2; if(ggi.gt.0.)gamma=1./sqrt(ggi)
  const float ggi = (float)(1.0 - r.vx * r.vx - r.vy * r.vy - r.vz * r.vz);
  float gamma = 1.f;
  if (ggi > 0.f) gamma = 1.f / sqrtf(ggi);
  const float u3 = (float)((double)gamma * r.vz);  // u(3)=gamma*vz
  const float u4 = gamma;                          // u(4)=gamma
  const float press = (float)(p + v[17]);          // press=p+pibulk
  // tmunu(i,j) = (eps+press)*u(i)*u(j) + pishear(itsy(i,j)); tmunu(4,4) -= press
  t43 = (float)((double)((eps + press) * u4 * u3) + v[7 + 6]);
  const float t44a = (float)((double)((eps + press) * u4 * u4) + v[7 + 0]);
  t44 = t44a - press;
}

// What EPOS's TransferHlle (src/KW/h.f) reads of one cell, from its Q 7, pi 10,
// Pi (v, as for energyCheckTerms), into o[0..20]: getvalueshlle's primitive
// variables (Cell::getPrimVar at the hydro's tau: e p nb nq ns vx vy vz),
// getvisc10hlle's pi 10 and Pi, and the temperature and pressure of the EoS
// at the single-precision e, nb, nq, ns that PiEos (src/KW/freeze.f) passes to
// eoshlle (EoS3f::eos), unrounded. o[21], the cell's viscous-correction flag,
// is not a function of v and is set by the caller.
constexpr int kTransferValues = 22;
template <class V>
EPOS4GPU_HDI void transferValues(const EoSTableView& eos, const V& v, double tau, double* o) {
  Prim r;
  primCenter(eos, v, tau, r);
  o[0] = r.e; o[1] = r.p; o[2] = r.nb; o[3] = r.nq;
  o[4] = r.ns; o[5] = r.vx; o[6] = r.vy; o[7] = r.vz;
  for (int k = 0; k < 10; k++) o[8 + k] = v[7 + k];
  o[18] = v[17];
  // eps=e; b1=nb; b2=nq; b3=ns (REAL), widened again by PiEos
  double T, mub, muq, mus, p;
  eosLookup(eos, (double)(float)r.e, (double)(float)r.nb, (double)(float)r.nq, (double)(float)r.ns, T, mub, muq,
            mus, p);
  o[19] = T;
  o[20] = p;
}

struct PrimCache {
  double* d;  // [kind][field][cell], 8 fields in Prim order
  long n;
  EPOS4GPU_HDI void put(int kind, long i, const Prim& r) const {
    double* b = d + (long)kind * 8 * n + i;
    b[0] = r.e; b[n] = r.p; b[2 * n] = r.nb; b[3 * n] = r.nq;
    b[4 * n] = r.ns; b[5 * n] = r.vx; b[6 * n] = r.vy; b[7 * n] = r.vz;
  }
  EPOS4GPU_HDI Prim get(int kind, long i) const {
    const double* b = d + (long)kind * 8 * n + i;
    Prim r;
    r.e = b[0]; r.p = b[n]; r.nb = b[2 * n]; r.nq = b[3 * n];
    r.ns = b[4 * n]; r.vx = b[5 * n]; r.vy = b[6 * n]; r.vz = b[7 * n];
    return r;
  }
};

// Fill the cache for one cell; tau is the advanced time (after tau += dt).
// The time arguments are those of the upstream calls: tau - dt/2 (written
// "tau - dt / 2." and "tau - 0.5 * dt" upstream; halving is exact, so both
// give the same double), tau, tau - dt.
template <class FV>
EPOS4GPU_HDI void primCacheCell(const FV& f, const EoSTableView& eos, double tau, double dt, long idx,
                                const PrimCache& pc) {
  auto&& c = f.cell(idx);
  Prim r;
  primCenter(eos, c.Qh, tau - dt / 2., r); pc.put(kPrimQhHalf, idx, r);
  primCenter(eos, c.Qh, tau, r);           pc.put(kPrimQhTau, idx, r);
  primCenter(eos, c.Qprev, tau - dt, r);   pc.put(kPrimQprev, idx, r);
  primCenter(eos, c.Q, tau, r);            pc.put(kPrimQ, idx, r);
}

// TransportCoeff::getEta / getTau (EoS3f has the base-class cs2(e) = 1/3)
EPOS4GPU_HDI void getEta(const StepParams& sp, double e, double T, double& _etaS, double& _zetaS) {
  (void)e;
  _etaS = sp.etaS;
  _zetaS = sp.zetaS * (1. / 3. - eosCs2()) / (exp((0.16 - T) / 0.001) + 1.);
}

EPOS4GPU_HDI void getTau(const StepParams& sp, double T, double& _taupi, double& _tauPi) {
  const double C_PI = 3.14159265358979312;
  if (T > 0.) _taupi = vmax(3. / 5.068 * sp.etaS / T, 0.3); else _taupi = 0.1;
  if (T > 0.) _tauPi = vmax(3. / 5.068 * (1. / 4. / C_PI) / T, 0.05); else _tauPi = 0.1;
}

// Hydro::setQfull for one cell (tau is already advanced by dt here)
template <class C>
EPOS4GPU_HDI void setQfullCell(const Prim& rQ, double tau, double dt, C&& c) {
  const double gmunu[4][4] = {{1, 0, 0, 0}, {0, -1, 0, 0}, {0, 0, -1, 0}, {0, 0, 0, -1}};
  double uuu[4], Q[7];
  Prim r;
  for (int i = 0; i < 7; i++) Q[i] = c.Q[i];
  r = rQ;  // primCenter(eos, c.Q, tau, r)
  uuu[0] = 1.0 / sqrt(1.0 - r.vx * r.vx - r.vy * r.vy - r.vz * r.vz);
  uuu[1] = r.vx * uuu[0];
  uuu[2] = r.vy * uuu[0];
  uuu[3] = r.vz * uuu[0];
  for (int i = 0; i < 4; i++)
    Q[i] += -c.Pi * (gmunu[0][i] - uuu[0] * uuu[i]) * (tau - dt) + c.pi[index44(0, i)] * (tau - dt);
  setFiltered(c.Qfull, Q);
}

// Hydro::NSquant: Navier-Stokes values of pi and Pi, and the velocity
// gradients dmu, at cell (ix,iy,iz). tau is the advanced time. Returns false
// where upstream exits on inf/nan.
template <class FV>
EPOS4GPU_HDI bool nsQuant(const FV& f, const Grid& g, const EoSTableView& eos,
                          const StepParams& sp, double tau, int ix, int iy, int iz,
                          const PrimCache& pc, double pi[4][4], double& Pi, double dmu[4][4], double& du) {
  const double dt = sp.dt;
  bool highGamma = false;
  double e0, e1, vx1, vy1, vz1, vx0, vy0, vz0, vxH, vyH, vzH;
  double nb, nq, ns, p;
  double ut0, ux0, uy0, uz0, ut1, ux1, uy1, uz1;
  double uuu[4];
  const double gmunu[4][4] = {{1, 0, 0, 0}, {0, -1, 0, 0}, {0, 0, -1, 0}, {0, 0, 0, -1}};
  const double dx = g.dx, dy = g.dy, dz = g.dz;
  // next to vacuum in x, y, z or the xy diagonals: no viscous terms
  if (getLM(f(ix + 1, iy, iz)) <= 0.9 || getLM(f(ix, iy + 1, iz)) <= 0.9 ||
      getLM(f(ix, iy, iz + 1)) <= 0.9 || getLM(f(ix - 1, iy, iz)) <= 0.9 ||
      getLM(f(ix, iy - 1, iz)) <= 0.9 || getLM(f(ix, iy, iz - 1)) <= 0.9 ||
      getLM(f(ix + 1, iy + 1, iz)) <= 0.9 || getLM(f(ix + 1, iy - 1, iz)) <= 0.9 ||
      getLM(f(ix - 1, iy + 1, iz)) <= 0.9 || getLM(f(ix - 1, iy - 1, iz)) <= 0.9) {
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) { pi[i][j] = 0.; dmu[i][j] = 0.; }
    Pi = du = 0.;
    return true;
  }
  Prim r;
  // d_tau u^mu from Qprev (start of step), Q (end of step), Qh (half step)
  const long idx = f.at(ix, iy, iz);
  r = pc.get(kPrimQprev, idx); e0 = r.e; vx0 = r.vx; vy0 = r.vy; vz0 = r.vz;
  r = pc.get(kPrimQ, idx); e1 = r.e; vx1 = r.vx; vy1 = r.vy; vz1 = r.vz;
  r = pc.get(kPrimQhHalf, idx);
  e1 = r.e; p = r.p; nb = r.nb; nq = r.nq; ns = r.ns; vxH = r.vx; vyH = r.vy; vzH = r.vz;
  // transport coefficients
  double T, mub, muq, mus;
  double etaS, zetaS;
  double s = eosS(eos, e1, nb, nq, ns);
  eosLookup(eos, e1, nb, nq, ns, T, mub, muq, mus, p);
  getEta(sp, e1, T, etaS, zetaS);
  if (e1 < 0.00004) s = 0.;
  ut0 = 1.0 / sqrt(1.0 - vx0 * vx0 - vy0 * vy0 - vz0 * vz0);
  ux0 = ut0 * vx0; uy0 = ut0 * vy0; uz0 = ut0 * vz0;
  ut1 = 1.0 / sqrt(1.0 - vx1 * vx1 - vy1 * vy1 - vz1 * vz1);
  ux1 = ut1 * vx1; uy1 = ut1 * vy1; uz1 = ut1 * vz1;
  uuu[0] = 1.0 / sqrt(1.0 - vxH * vxH - vyH * vyH - vzH * vzH);
  uuu[1] = uuu[0] * vxH; uuu[2] = uuu[0] * vyH; uuu[3] = uuu[0] * vzH;
  if (ut0 > 10. || ut1 > 10.) highGamma = true;
  dmu[0][0] = (ut1 - ut0) / dt;
  dmu[0][1] = (ux1 - ux0) / dt;
  dmu[0][2] = (uy1 - uy0) / dt;
  dmu[0][3] = (uz1 - uz0) / dt;
  if (e1 <= 0. || e0 <= 0.) { dmu[0][0] = dmu[0][1] = dmu[0][2] = dmu[0][3] = 0.; }
  // spatial derivatives: centred differences of the half-step velocities.
  // Upstream evaluates the neighbours at "tau" (not tau-dt/2) here; kept.
  for (int dir = 1; dir <= 3; dir++) {
    int sx, sy, sz;
    dirStep(dir, sx, sy, sz);
    r = pc.get(kPrimQhTau, f.at(ix + sx, iy + sy, iz + sz)); e1 = r.e; vx1 = r.vx; vy1 = r.vy; vz1 = r.vz;
    r = pc.get(kPrimQhTau, f.at(ix - sx, iy - sy, iz - sz)); e0 = r.e; vx0 = r.vx; vy0 = r.vy; vz0 = r.vz;
    if (e1 > 0. && e0 > 0.) {
      ut0 = 1.0 / sqrt(1.0 - vx0 * vx0 - vy0 * vy0 - vz0 * vz0);
      ux0 = ut0 * vx0; uy0 = ut0 * vy0; uz0 = ut0 * vz0;
      ut1 = 1.0 / sqrt(1.0 - vx1 * vx1 - vy1 * vy1 - vz1 * vz1);
      ux1 = ut1 * vx1; uy1 = ut1 * vy1; uz1 = ut1 * vz1;
      if (ut0 > 10. || ut1 > 10.) highGamma = true;
      if (dir == X_) {
        dmu[1][0] = 0.5 * (ut1 - ut0) / dx;
        dmu[1][1] = 0.5 * (ux1 - ux0) / dx;
        dmu[1][2] = 0.5 * (uy1 - uy0) / dx;
        dmu[1][3] = 0.5 * (uz1 - uz0) / dx;
      } else if (dir == Y_) {
        dmu[2][0] = 0.5 * (ut1 - ut0) / dy;
        dmu[2][1] = 0.5 * (ux1 - ux0) / dy;
        dmu[2][2] = 0.5 * (uy1 - uy0) / dy;
        dmu[2][3] = 0.5 * (uz1 - uz0) / dy;
      } else {
        dmu[3][0] = 0.5 * (ut1 - ut0) / dz / (tau + 0.5 * dt);
        dmu[3][1] = 0.5 * (ux1 - ux0) / dz / (tau + 0.5 * dt);
        dmu[3][2] = 0.5 * (uy1 - uy0) / dz / (tau + 0.5 * dt);
        dmu[3][3] = 0.5 * (uz1 - uz0) / dz / (tau + 0.5 * dt);
      }
    } else {  // matter-vacuum
      dmu[dir][0] = dmu[dir][1] = dmu[dir][2] = dmu[dir][3] = 0.;
    }
  }

  if (highGamma) {
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) { pi[i][j] = 0.; dmu[i][j] = 0.; }
    Pi = du = 0.;
    return true;
  }

  // Christoffel-symbol terms
  dmu[3][0] += uuu[3] / (tau - 0.5 * dt);
  dmu[3][3] += uuu[0] / (tau - 0.5 * dt);
  // Z[mu][nu][lambda][rho] projector. Upstream fills a 4^4 array (2 KB per
  // thread: on a GPU it lives in scratch memory) and then contracts it with
  // dmu. Each element is computed here when it is used, by the same sequence
  // of operations (start from 0.0, then the same conditional += / -= in the
  // same order), so the values and the order of the 16 additions per pi[i][j]
  // are unchanged.
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) {
      pi[i][j] = 0.0;
      for (int k = 0; k < 4; k++)
        for (int l = 0; l < 4; l++) {
          double Z = 0.0;
          if (j == l) Z += 0.5 * (gmunu[i][k] - uuu[i] * uuu[k]);
          if (i == l) Z += 0.5 * (gmunu[j][k] - uuu[j] * uuu[k]);
          if (k == l) Z -= (gmunu[i][j] - uuu[i] * uuu[j]) / 3.0;
          pi[i][j] += Z * dmu[k][l] * 2.0 * etaS * s / 5.068;
        }
    }
  Pi = -zetaS * s * (dmu[0][0] + dmu[1][1] + dmu[2][2] + dmu[3][3]) / 5.068;
  du = dmu[0][0] + dmu[1][1] + dmu[2][2] + dmu[3][3];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      if (!(fabs(pi[i][j]) <= 1.7976931348623157e308)) return false;  // inf or nan
  return true;
}

// Hydro::ISformal, loop 1: relaxation and source terms of the Israel-Stewart
// equations, giving pi0/Pi0 (full step) and piH0/PiH0 (half step) before advection.
template <class FV>
EPOS4GPU_HDI bool isRelaxCell(const FV& f, const Grid& g, const EoSTableView& eos,
                              const StepParams& sp, double tau, const PrimCache& pc, int ix, int iy, int iz) {
  const double dt = sp.dt;
  const double gmumu[4] = {1., -1., -1., -1.};
  auto&& c = f(ix, iy, iz);
  const Prim r = pc.get(kPrimQhHalf, f.at(ix, iy, iz));  // primCenter(eos, c.Qh, tau - dt / 2., r)
  const double e = r.e, nb = r.nb, nq = r.nq, ns = r.ns, vx = r.vx, vy = r.vy, vz = r.vz;
  if (e <= 0.) {  // empty cell
    for (int i = 0; i < 4; i++)
      for (int j = 0; j <= i; j++) { c.piH0[index44(i, j)] = 0.0; c.pi0[index44(i, j)] = 0.0; }
    c.PiH0 = 0.0;
    c.Pi0 = 0.0;
    return true;
  }
  double piNS[4][4], PiNS, dmu[4][4], du;
  double T, mub, muq, mus, p;
  double gamma = 1.0 / sqrt(1.0 - vx * vx - vy * vy - vz * vz);
  const bool ok = nsQuant(f, g, eos, sp, tau, ix, iy, iz, pc, piNS, PiNS, dmu, du);
  eosLookup(eos, e, nb, nq, ns, T, mub, muq, mus, p);
  double taupi, tauPi;
  getTau(sp, T, taupi, tauPi);
#define pi_(i, j) c.pi[index44(i, j)]
#define piH0_(i, j) c.piH0[index44(i, j)]
#define pi0_(i, j) c.pi0[index44(i, j)]
  // relaxation term, half step (first-order finite difference, FORMAL_SOLUTION off)
  for (int i = 0; i < 4; i++)
    for (int j = 0; j <= i; j++)
      piH0_(i, j) = pi_(i, j) - (pi_(i, j) - piNS[i][j]) * dt / 2.0 / gamma / taupi;
  c.PiH0 = c.Pi - (c.Pi - PiNS) * dt / 2.0 / gamma / tauPi;
  // sources from Christoffel symbols from \dot pi_munu
  double tau1 = tau - dt * 0.75;
  piH0_(0, 0) += -2. * vz * pi_(0, 3) / tau1 * dt / 2.;
  piH0_(3, 3) += -(2. * vz / tau1 * pi_(0, 3)) * dt / 2.;
  piH0_(3, 0) += -(vz / tau1 * pi_(0, 0) + vz / tau1 * pi_(3, 3)) * dt / 2.;
  piH0_(1, 0) += -vz / tau1 * pi_(1, 3) * dt / 2.;
  piH0_(2, 0) += -vz / tau1 * pi_(2, 3) * dt / 2.;
  piH0_(3, 1) += -(vz / tau1 * pi_(0, 1)) * dt / 2.;
  piH0_(3, 2) += -(vz / tau1 * pi_(0, 2)) * dt / 2.;
  // source from the full IS equations
  double u[4];
  u[0] = gamma; u[1] = u[0] * vx;
  u[2] = u[0] * vy; u[3] = u[0] * vz;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j <= i; j++) {
      piH0_(i, j) += -4. / 3. * pi_(i, j) * du / gamma * dt / 2.;
      for (int k = 0; k < 4; k++)  // terms for better transversality to u^mu
        for (int l = 0; l < 4; l++)
          piH0_(i, j) += -pi_(i, k) * u[j] * u[l] * dmu[l][k] * gmumu[k] / gamma * dt / 2. -
                         pi_(j, k) * u[i] * u[l] * dmu[l][k] * gmumu[k] / gamma * dt / 2.;
    }
  c.PiH0 += -4. / 3. * c.Pi * du / gamma * dt / 2.;
  // relaxation term, full step (uses the half-step values)
  for (int i = 0; i < 4; i++)
    for (int j = 0; j <= i; j++)
      pi0_(i, j) = pi_(i, j) - (piH0_(i, j) - piNS[i][j]) * dt / gamma / taupi;
  c.Pi0 = c.Pi - (c.PiH0 - PiNS) * dt / gamma / tauPi;
  tau1 = tau - dt * 0.5;
  pi0_(0, 0) += -2. * vz / tau1 * piH0_(0, 3) * dt;
  pi0_(3, 3) += -(2. * vz / tau1 * piH0_(0, 3)) * dt;
  pi0_(3, 0) += -(vz / tau1 * piH0_(0, 0) + vz / tau1 * piH0_(3, 3)) * dt;
  pi0_(1, 0) += -vz / tau1 * piH0_(1, 3) * dt;
  pi0_(2, 0) += -vz / tau1 * piH0_(2, 3) * dt;
  pi0_(3, 1) += -(vz / tau1 * piH0_(0, 1)) * dt;
  pi0_(3, 2) += -(vz / tau1 * piH0_(0, 2)) * dt;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j <= i; j++) {
      pi0_(i, j) += -4. / 3. * piH0_(i, j) * du / gamma * dt;
      for (int k = 0; k < 4; k++)
        for (int l = 0; l < 4; l++)
          pi0_(i, j) += -piH0_(i, k) * u[j] * u[l] * dmu[l][k] * gmumu[k] / gamma * dt -
                        piH0_(j, k) * u[i] * u[l] * dmu[l][k] * gmumu[k] / gamma * dt;
    }
  c.Pi0 += -4. / 3. * c.PiH0 * du / gamma * dt;
#undef pi_
#undef piH0_
#undef pi0_
  return ok;
}

// Hydro::ISformal, advection loop: upwind interpolation of pi0/piH0 from the
// neighbours, then the limiter that rescales viscous corrections that exceed
// the ideal energy-momentum tensor.
template <class FV>
EPOS4GPU_HDI void isAdvectCell(const FV& f, const Grid& g, const EoSTableView& eos,
                               const StepParams& sp, double tau, const PrimCache& pc, int ix, int iy, int iz) {
  (void)eos;  // the primitive variables come from the cache
  const double dt = sp.dt;
  auto&& c = f(ix, iy, iz);
  const Prim r = pc.get(kPrimQhHalf, f.at(ix, iy, iz));  // primCenter(eos, c.Qh, tau - 0.5 * dt, r)
  const double e = r.e, p = r.p, vx = r.vx, vy = r.vy, vz = r.vz;
  if (e <= 0.) return;
  double pi[4][4], piH[4][4], Pi, PiH;
  double xm = -vx * dt / g.dx;
  double ym = -vy * dt / g.dy;
  double zm = -vz * dt / g.dz / (tau - 0.5 * dt);
  double xmH = -vx * dt / g.dx / 2.0;
  double ymH = -vy * dt / g.dy / 2.0;
  double zmH = -vz * dt / g.dz / (tau - 0.5 * dt) / 2.0;
  double wx[2] = {(1. - fabs(xm)), fabs(xm)};
  double wy[2] = {(1. - fabs(ym)), fabs(ym)};
  double wz[2] = {(1. - fabs(zm)), fabs(zm)};
  double wxH[2] = {(1. - fabs(xmH)), fabs(xmH)};
  double wyH[2] = {(1. - fabs(ymH)), fabs(ymH)};
  double wzH[2] = {(1. - fabs(zmH)), fabs(zmH)};
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) { pi[i][j] = piH[i][j] = 0.0; }
  Pi = PiH = 0.0;
  for (int jx = 0; jx < 2; jx++)
    for (int jy = 0; jy < 2; jy++)
      for (int jz = 0; jz < 2; jz++) {
        // int + int*double, truncated back to int by Fluid::getCell
        auto&& c1 = f((int)(ix + jx * sign(xm)), (int)(iy + jy * sign(ym)), (int)(iz + jz * sign(zm)));
        for (int i = 0; i < 4; i++)
          for (int j = 0; j < 4; j++) {
            pi[i][j] += wx[jx] * wy[jy] * wz[jz] * c1.pi0[index44(i, j)];
            piH[i][j] += wxH[jx] * wyH[jy] * wzH[jz] * c1.piH0[index44(i, j)];
          }
        Pi += wx[jx] * wy[jy] * wz[jz] * c1.Pi0;
        PiH += wxH[jx] * wyH[jy] * wzH[jz] * c1.PiH0;
      }
  // viscous corrections limiter
  double maxT0 = vmax((e + p) / (1. - vx * vx - vy * vy - vz * vz) - p,
                      (e + p) * (vx * vx + vy * vy + vz * vz) / (1. - vx * vx - vy * vy - vz * vz) + p);
  double maxpi = 0.;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      if (fabs(pi[i][j]) > maxpi) maxpi = fabs(pi[i][j]);
  bool rescaled = false;
  if (maxpi > 0.) {
    if (maxT0 / maxpi < 1.0) {
      // (upstream also accumulates the cut energy dEcut here, for a disabled printout)
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
          pi[i][j] = 0.1 * pi[i][j] * maxT0 / maxpi;
          piH[i][j] = 0.1 * piH[i][j] * maxT0 / maxpi;
        }
      rescaled = true;
    }
  }
  if (fabs(Pi) > p) {
    if (Pi != 0.) Pi = 0.1 * Pi / fabs(Pi) * p;
    if (PiH != 0.) PiH = 0.1 * PiH / fabs(PiH) * p;
    rescaled = true;
  }
  if (rescaled) c.viscCorrCut = maxT0 / maxpi;
  else c.viscCorrCut = 1.;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j <= i; j++) {
      c.pi[index44(i, j)] = pi[i][j];
      c.piH[index44(i, j)] = piH[i][j];
    }
  c.Pi = Pi;
  c.PiH = PiH;
}

// Hydro::visc_flux for the face between (ix,iy,iz) and its +dir neighbour.
// Returns 1 with the four flux components, or 0 if upstream returns early.
template <class FV, class Out>
EPOS4GPU_HDI int viscFace(const FV& f, const Grid& g, const EoSTableView& eos,
                          const StepParams& sp, double tau, const PrimCache& pc, int ix, int iy, int iz,
                          int dir, const Out& flux) {
  (void)eos;  // the primitive variables come from the cache
  const double dt = sp.dt;
  int sx, sy, sz;
  dirStep(dir, sx, sy, sz);
  auto&& left = f(ix, iy, iz);
  auto&& right = f(ix + sx, iy + sy, iz + sz);
  int ind2 = 0;
  double dxa = 0.0;
  if (left.m[dir - 1] < 1. && right.m[dir - 1] < 1.) return 0;
  if (dir == X_) dxa = g.dx;
  else if (dir == Y_) dxa = g.dy;
  else if (dir == Z_) dxa = g.dz * (tau - 0.5 * dt);
  const Prim rl = pc.get(kPrimQhHalf, f.at(ix, iy, iz));            // primCenter(eos, left.Qh, tau - dt / 2., rl)
  const Prim rr = pc.get(kPrimQhHalf, f.at(ix + sx, iy + sy, iz + sz));  // same for right
  double vxl = rl.vx, vyl = rl.vy, vzl = rl.vz;
  const double vxr = rr.vx, vyr = rr.vy, vzr = rr.vz;
  vxl = 0.5 * (vxl + vxr); vyl = 0.5 * (vyl + vyr); vzl = 0.5 * (vzl + vzr);
  double v = sqrt(vxl * vxl + vyl * vyl + vzl * vzl);
  if (v > 1.) { vxl = 0.99 * vxl / v; vyl = 0.99 * vyl / v; vzl = 0.99 * vzl / v; }
  double gamma = 1. / sqrt(1. - v * v);
  double uuu[4] = {gamma, gamma * vxl, gamma * vyl, gamma * vzl};
  const double gmumu[4] = {1., -1., -1., -1.};
  if (dir == X_) ind2 = 1;
  else if (dir == Y_) ind2 = 2;
  else if (dir == Z_) ind2 = 3;
  for (int ind1 = 0; ind1 < 4; ind1++) {
    flux[ind1] = 0.5 * (left.piH[index44(ind1, ind2)] + right.piH[index44(ind1, ind2)]);
    if (ind1 == ind2) flux[ind1] += -0.5 * (left.PiH + right.PiH) * gmumu[ind1];
    flux[ind1] += 0.5 * (left.PiH + right.PiH) * uuu[ind1] * uuu[ind2];
  }
  for (int i = 0; i < 4; i++) flux[i] = flux[i] * dt / dxa * (tau - 0.5 * dt);
  return 1;
}

// Last per-cell loop of performStep: viscous fluxes, visc_source_step,
// updateQfullByFlux and correctQideal. The accumulator is not cleared afterwards.
template <class FV>
EPOS4GPU_HDI bool viscousCell(const FV& f, const Grid& g, const EoSTableView& eos,
                              const StepParams& sp, double tau, const PrimCache& pc, const FaceBuffer& fb,
                              int ix, int iy, int iz) {
  const double dt = sp.dt;
  auto&& c = f(ix, iy, iz);
  double acc[7];
  for (int i = 0; i < 7; i++) acc[i] = c.flux[i];  // cleared by the corrector
  gatherViscous(fb, g, ix, iy, iz, acc);
  // visc_source_step
  {
    const Prim r = pc.get(kPrimQhHalf, f.at(ix, iy, iz));  // primCenter(eos, c.Qh, tau - dt / 2., r)
    if (r.e > 0.) {
      double uuu[4], k[7];
      uuu[0] = 1. / sqrt(1. - r.vx * r.vx - r.vy * r.vy - r.vz * r.vz);
      uuu[1] = uuu[0] * r.vx;
      uuu[2] = uuu[0] * r.vy;
      uuu[3] = uuu[0] * r.vz;
      k[T_] = -(c.piH[index44(3, 3)] - c.PiH * (-1.0 - uuu[3] * uuu[3]));
      k[X_] = 0.;
      k[Y_] = 0.;
      k[Z_] = -(c.piH[index44(0, 3)] + c.PiH * uuu[0] * uuu[3]);
      for (int i = 0; i < 4; i++) k[i] *= dt;
      addFlux(acc, k[T_], k[X_], k[Y_], k[Z_], 0., 0., 0.);
    }
  }
  for (int i = 0; i < 7; i++) c.flux[i] = acc[i];
  for (int i = 0; i < 7; i++) c.Qfull[i] += acc[i];  // updateQfullByFlux
  // correctQideal
  Prim r;
  const bool ok = primFull(eos, c, tau, r);
  const double gamma2 = 1. / (1 - r.vx * r.vx - r.vy * r.vy - r.vz * r.vz);
  c.Q[T_] = tau * (r.e + r.p * (r.vx * r.vx + r.vy * r.vy + r.vz * r.vz)) * gamma2;
  c.Q[X_] = tau * (r.e + r.p) * r.vx * gamma2;
  c.Q[Y_] = tau * (r.e + r.p) * r.vy * gamma2;
  c.Q[Z_] = tau * (r.e + r.p) * r.vz * gamma2;
  c.Q[NB_] = tau * r.nb * sqrt(gamma2);
  c.Q[NQ_] = tau * r.nq * sqrt(gamma2);
  c.Q[NS_] = tau * r.ns * sqrt(gamma2);
  return ok;
}

}  // namespace epos4gpu
