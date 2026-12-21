// Fluid state of the vHLLE hydro step, as plain data that host and device code
// can both use.
//
// CellState holds exactly the 86 doubles of a vHLLE Cell (srcext/YK/cll.h),
// in the exchange order of the plugin interface, with no pointers: the neighbour links of
// a Cell are replaced by index arithmetic on the grid (FluidView::at).
// The layout is an array of structs (one CellState per cell), the direct
// translation of vHLLE's Cell array.
#pragma once
#include <cstddef>
#include "common/hd.h"

namespace epos4gpu {

// Component indices of the conserved vectors Q, Qh, Qprev, Qfull, flux (inc.h)
enum { T_ = 0, X_ = 1, Y_ = 2, Z_ = 3, NB_ = 4, NQ_ = 5, NS_ = 6 };
enum { PREDICT = 0, CORRECT = 1 };

struct CellState {
  double Q[7];      // tau * T^{0mu} (ideal), at the current time step
  double Qh[7];     // the same at the half step (predictor result)
  double Qprev[7];  // Q at the start of the step
  double Qfull[7];  // full T^{0mu} including viscous terms
  double flux[7];   // flux accumulator
  double pi[10], piH[10], pi0[10], piH0[10];  // shear tensor (10 symmetric components)
  double Pi, PiH, Pi0, PiH0;                  // bulk pressure
  double m[3];      // fill fraction per direction (vacuum front tracking)
  double dm[3];     // increment of m in this step
  double viscCorrCut;
};
static_assert(sizeof(CellState) == 86 * sizeof(double), "CellState must be 86 packed doubles");
static_assert(offsetof(CellState, Qfull) == 21 * sizeof(double) && offsetof(CellState, Pi) == 75 * sizeof(double) &&
                  offsetof(CellState, m) == 79 * sizeof(double) && offsetof(CellState, viscCorrCut) == 85 * sizeof(double),
              "CellState member order must match SoAOffset");
constexpr int kDoublesPerCell = 86;

// Fluid geometry (vHLLE Fluid). Cell (ix,iy,iz) is at ix + nx*iy + nx*ny*iz.
struct Grid {
  int nx, ny, nz;
  double minx, maxx, miny, maxy, minz, maxz;
  double dx, dy, dz;
  EPOS4GPU_HDI long ncells() const { return (long)nx * ny * nz; }
};

// Parameters of one call of Hydro::performStep.
struct StepParams {
  double tau;    // Hydro::tau at the start of the step
  double dt;     // Hydro::dt
  double etaS;   // TransportCoeff::etaS
  double zetaS;  // TransportCoeff::zetaS
  int viscous;   // TransportCoeff::isViscous()
};

// Error bits raised where vHLLE prints and exits (or calls handler()).
enum StepError : int {
  kErrEnergyTooLarge = 1,   // hlle_flux: e > 1e10
  kErrFluxNaN = 2,          // hlle_flux: f_nb undefined
  kErrShearNaN = 4,         // NSquant: inf/nan in pi
  kErrBulkPVNaN = 8,        // transformPVBulk: nb = #ind
};

// Non-owning view of the cell array with vHLLE's neighbour rule.
struct FluidView {
  CellState* cells;
  int nx, ny, nz;
  // Fluid::getCell: indices are clamped to the grid, so a boundary cell is
  // its own neighbour. The Cell::next/prev links are built the same way.
  EPOS4GPU_HDI long at(int ix, int iy, int iz) const {
    ix = ix > 0 ? ix : 0; ix = ix < nx ? ix : nx - 1;
    iy = iy > 0 ? iy : 0; iy = iy < ny ? iy : ny - 1;
    iz = iz > 0 ? iz : 0; iz = iz < nz ? iz : nz - 1;
    return ix + (long)nx * iy + (long)nx * ny * iz;
  }
  EPOS4GPU_HDI CellState& operator()(int ix, int iy, int iz) const { return cells[at(ix, iy, iz)]; }
  EPOS4GPU_HDI CellState& cell(long idx) const { return cells[idx]; }
};

// ------------------------------------------------- structure-of-arrays layout
//
// The same 86 components, each in its own array over all cells (component c of
// cell i at base[c*n + i]): the exchange order. When consecutive
// threads handle consecutive cells, a wave reading one component of its cells
// reads one contiguous block (8 cache lines of 64 B for 64 doubles) instead of
// 64 lines 688 bytes apart. The step functions are templates on the view, so
// the arithmetic is the same code for both layouts.

// A component vector of one cell (Q, pi, m, ...): element i at p[i*s].
struct Strided {
  double* p;
  long s;
  EPOS4GPU_HDI double& operator[](int i) const { return p[(long)i * s]; }
};

// One cell of a SoA fluid, with the member names of CellState.
struct CellRefSoA {
  Strided Q, Qh, Qprev, Qfull, flux, pi, piH, pi0, piH0;
  double &Pi, &PiH, &Pi0, &PiH0;
  Strided m, dm;
  double& viscCorrCut;
};

// Component offsets in CellState, the exchange order
enum SoAOffset : int {
  kOffQ = 0, kOffQh = 7, kOffQprev = 14, kOffQfull = 21, kOffFlux = 28, kOffPi = 35, kOffPiH = 45,
  kOffPi0 = 55, kOffPiH0 = 65, kOffBulkPi = 75, kOffBulkPiH = 76, kOffBulkPi0 = 77, kOffBulkPiH0 = 78,
  kOffM = 79, kOffDm = 82, kOffViscCorrCut = 85
};

struct FluidViewSoA {
  double* base;  // kDoublesPerCell * n doubles
  int nx, ny, nz;
  long n;
  EPOS4GPU_HDI long at(int ix, int iy, int iz) const {
    ix = ix > 0 ? ix : 0; ix = ix < nx ? ix : nx - 1;
    iy = iy > 0 ? iy : 0; iy = iy < ny ? iy : ny - 1;
    iz = iz > 0 ? iz : 0; iz = iz < nz ? iz : nz - 1;
    return ix + (long)nx * iy + (long)nx * ny * iz;
  }
  EPOS4GPU_HDI Strided vec(int off, long idx) const { return Strided{base + off * n + idx, n}; }
  EPOS4GPU_HDI double& scal(int off, long idx) const { return base[off * n + idx]; }
  EPOS4GPU_HDI CellRefSoA cell(long i) const {
    return CellRefSoA{vec(kOffQ, i),     vec(kOffQh, i),       vec(kOffQprev, i),     vec(kOffQfull, i),
                      vec(kOffFlux, i),  vec(kOffPi, i),       vec(kOffPiH, i),       vec(kOffPi0, i),
                      vec(kOffPiH0, i),  scal(kOffBulkPi, i),  scal(kOffBulkPiH, i),  scal(kOffBulkPi0, i),
                      scal(kOffBulkPiH0, i), vec(kOffM, i),    vec(kOffDm, i),        scal(kOffViscCorrCut, i)};
  }
  EPOS4GPU_HDI CellRefSoA operator()(int ix, int iy, int iz) const { return cell(at(ix, iy, iz)); }
};

// AoS <-> SoA (host side, for upload and download)
inline void toSoA(const CellState* cells, long n, double* base) {
  for (long i = 0; i < n; i++) {
    const double* v = reinterpret_cast<const double*>(&cells[i]);
    for (int c = 0; c < kDoublesPerCell; c++) base[c * n + i] = v[c];
  }
}
inline void fromSoA(const double* base, long n, CellState* cells) {
  for (long i = 0; i < n; i++) {
    double* v = reinterpret_cast<double*>(&cells[i]);
    for (int c = 0; c < kDoublesPerCell; c++) v[c] = base[c * n + i];
  }
}

}  // namespace epos4gpu
