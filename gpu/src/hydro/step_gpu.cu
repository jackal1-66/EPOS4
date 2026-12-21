// GPU kernels of the ported hydro step: one kernel per loop of
// Hydro::performStep, one thread per cell (or per face).
//
// The kernels are thin wrappers around the functions in step.h, which the host
// backend runs too; all physics lives there. What this file adds is the
// mapping of threads to cells and the order of kernel launches: a launch
// boundary stands for "the previous CPU loop has finished for all cells".
//
// Layout of the fluid on the device (EPOS4GPU_SOA, CMake EPOS4GPU_GPU_LAYOUT):
//  * SOA (default): each of the 86 components in its own array
//    over the cells, so that the threads of a wave, which handle consecutive
//    cells, read and write contiguous memory (state.h, FluidViewSoA);
//  * AOS: an array of CellState (688 bytes each), vHLLE's own layout; a wave reading one component touches 64 cache lines.
// The host keeps the AoS vector as exchange format; upload/download transpose.
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>
#include "gpu/runtime.h"
#include "hydro/step.h"
#include "hydro/step_gpu.h"

// Threads per block, fixed at compile time so that every kernel can declare it
// with __launch_bounds__. Without the declaration the compiler must assume
// blocks of up to 1024 threads, i.e. 4 waves on each SIMD of a CU at once,
// and caps every thread at 256/4 = 64 vector registers: the larger kernels
// then spill to scratch (global) memory.
#ifndef EPOS4GPU_BLOCK
#define EPOS4GPU_BLOCK 128
#endif
// Minimum resident waves per SIMD requested for the kernels (AMD only): the
// compiler then limits registers to about 256/N per thread, trading possible
// spills for occupancy. 0 = no request (registers as the compiler likes).
// Measured on an MI50 with pp events: 3 is best; with no request the
// HLLE kernel takes 176 registers and runs one wave per SIMD, too few to hide
// the latency of its EoS lookups.
#ifndef EPOS4GPU_MIN_WAVES
#define EPOS4GPU_MIN_WAVES 0
#endif
#if defined(__HIPCC__) && EPOS4GPU_MIN_WAVES > 0
#define EPOS4GPU_KERNEL __global__ void __launch_bounds__(EPOS4GPU_BLOCK) __attribute__((amdgpu_waves_per_eu(EPOS4GPU_MIN_WAVES)))
#else
#define EPOS4GPU_KERNEL __global__ void __launch_bounds__(EPOS4GPU_BLOCK)
#endif
// Kernels measured to run faster without the request (fewer registers make
// them spill more than the extra waves recover): kIsAdvect.
#define EPOS4GPU_KERNEL_NO_WAVES __global__ void __launch_bounds__(EPOS4GPU_BLOCK)

namespace epos4gpu {

#if EPOS4GPU_SOA
using DevFluid = FluidViewSoA;
#else
using DevFluid = FluidView;
#endif

namespace {

// Cell coordinates of linear thread index i (x fastest, as vHLLE's cell index).
__device__ inline bool cellOf(const Grid& g, long i, int& ix, int& iy, int& iz) {
  if (i >= g.ncells()) return false;
  ix = (int)(i % g.nx);
  iy = (int)((i / g.nx) % g.ny);
  iz = (int)(i / ((long)g.nx * g.ny));
  return true;
}

__device__ inline long threadIndex() { return (long)blockIdx.x * blockDim.x + threadIdx.x; }

EPOS4GPU_KERNEL kUpdateMDelta(DevFluid f, Grid g, double tau, double dt) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz)) updateMDelta(f, g, ix, iy, iz, tau, dt);
}

EPOS4GPU_KERNEL kUpdateMApply(DevFluid f, Grid g) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz)) updateMApply(f(ix, iy, iz));
}

// Ideal HLLE fluxes of all faces; blockIdx.y selects the direction.
EPOS4GPU_KERNEL kHlleFaces(DevFluid f, Grid g, EoSTableView eos, StepParams sp, int mode,
                           FaceBuffer fb, int* err) {
  int ix, iy, iz;
  const long idx = threadIndex();
  if (!cellOf(g, idx, ix, iy, iz)) return;
  const int dir = blockIdx.y + 1;
  const int i = dir == X_ ? ix : (dir == Y_ ? iy : iz);
  const int n = dir == X_ ? g.nx : (dir == Y_ ? g.ny : g.nz);
  if (i >= n - 1) return;  // no face beyond the last cell
  const int r = hlleFace(f, g, eos, sp, ix, iy, iz, dir, mode, fb.F(dir, idx));
  if (r < 0) atomicOr(err, -r);
  fb.V(dir, idx) = r > 0 ? 1 : 0;
}

EPOS4GPU_KERNEL kPredictor(DevFluid f, Grid g, EoSTableView eos, StepParams sp, FaceBuffer fb) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz)) predictorCell(f, g, eos, sp, fb, ix, iy, iz);
}

EPOS4GPU_KERNEL kCorrector(DevFluid f, Grid g, EoSTableView eos, StepParams sp, FaceBuffer fb) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz)) correctorCell(f, g, eos, sp, fb, ix, iy, iz);
}

EPOS4GPU_KERNEL kGhostIdeal(DevFluid f, Grid g) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz)) ghostIdeal(f, g, ix, iy, iz);
}

// Primitive cache of the viscous part, fused with setQfull (which needs only its
// own cell's prim(Q) and writes only Qfull, which the cache does not read).
EPOS4GPU_KERNEL kPrimCacheSetQfull(DevFluid f, Grid g, EoSTableView eos, double tau, double dt, PrimCache pc) {
  const long idx = threadIndex();
  if (idx >= g.ncells()) return;
  primCacheCell(f, eos, tau, dt, idx, pc);
  setQfullCell(pc.get(kPrimQ, idx), tau, dt, f.cell(idx));
}

EPOS4GPU_KERNEL kIsRelax(DevFluid f, Grid g, EoSTableView eos, StepParams sp, double tau, PrimCache pc, int* err) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz))
    if (!isRelaxCell(f, g, eos, sp, tau, pc, ix, iy, iz)) atomicOr(err, (int)kErrShearNaN);
}

EPOS4GPU_KERNEL_NO_WAVES kIsAdvect(DevFluid f, Grid g, EoSTableView eos, StepParams sp, double tau, PrimCache pc) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz)) isAdvectCell(f, g, eos, sp, tau, pc, ix, iy, iz);
}

EPOS4GPU_KERNEL kViscFaces(DevFluid f, Grid g, EoSTableView eos, StepParams sp, double tau, PrimCache pc,
                           FaceBuffer fb) {
  int ix, iy, iz;
  const long idx = threadIndex();
  if (!cellOf(g, idx, ix, iy, iz)) return;
  const int dir = blockIdx.y + 1;
  const int i = dir == X_ ? ix : (dir == Y_ ? iy : iz);
  const int n = dir == X_ ? g.nx : (dir == Y_ ? g.ny : g.nz);
  if (i >= n - 1) return;
  fb.V(dir, idx) = (signed char)viscFace(f, g, eos, sp, tau, pc, ix, iy, iz, dir, fb.F(dir, idx));
}

EPOS4GPU_KERNEL kViscousCell(DevFluid f, Grid g, EoSTableView eos, StepParams sp, double tau, PrimCache pc,
                             FaceBuffer fb, int* err) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz))
    if (!viscousCell(f, g, eos, sp, tau, pc, fb, ix, iy, iz)) atomicOr(err, (int)kErrBulkPVNaN);
}

EPOS4GPU_KERNEL kGhostFull(DevFluid f, Grid g) {
  int ix, iy, iz;
  if (cellOf(g, threadIndex(), ix, iy, iz)) ghostFull(f, g, ix, iy, iz);
}

EPOS4GPU_KERNEL kInterpolateLarge(DevFluid fs, Grid gs, Grid gl, double* out) {
  int ix, iy, iz;
  const long i = threadIndex();
  if (!cellOf(gl, i, ix, iy, iz)) return;
  double v[18];
  interpolateLargeCell(fs, gs, gl, ix, iy, iz, v);
  const long n = gl.ncells();
  for (int k = 0; k < 18; k++) out[k * n + i] = v[k];
}

// energyCheckTerms of every cell of gl: the fluid's own cells when gl is its
// grid (same), else the cells interpolated from it as kInterpolateLarge does
EPOS4GPU_KERNEL kEnergyCheck(DevFluid fs, Grid gs, Grid gl, int same, double tau, EoSTableView eos, float* out) {
  int ix, iy, iz;
  const long i = threadIndex();
  if (!cellOf(gl, i, ix, iy, iz)) return;
  double v[18];
  if (same) {
    auto&& c = fs(ix, iy, iz);
    for (int k = 0; k < 7; k++) v[k] = c.Q[k];
    for (int k = 0; k < 10; k++) v[7 + k] = c.pi[k];
    v[17] = c.Pi;
  } else {
    interpolateLargeCell(fs, gs, gl, ix, iy, iz, v);
  }
  float t43, t44;
  energyCheckTerms(eos, v, tau, t43, t44);
  out[i] = t43;
  out[gl.ncells() + i] = t44;
}

// transferValues of the m cells of gl listed in cells (linear indices), out
// field-major (kTransferValues * m); the fluid's own cells when gl is its grid
// (same), else interpolated as kInterpolateLarge does. The viscous-correction
// flag (o[21]) is the cell's when same, else 0: the interpolation does not set it.
EPOS4GPU_KERNEL kTransferGather(DevFluid fs, Grid gs, Grid gl, int same, double tau, EoSTableView eos,
                                const long* cells, long m, double* out) {
  const long j = threadIndex();
  int ix, iy, iz;
  if (j >= m || !cellOf(gl, cells[j], ix, iy, iz)) return;
  double v[18], o[kTransferValues];
  if (same) {
    auto&& c = fs(ix, iy, iz);
    for (int k = 0; k < 7; k++) v[k] = c.Q[k];
    for (int k = 0; k < 10; k++) v[7 + k] = c.pi[k];
    v[17] = c.Pi;
    o[21] = c.viscCorrCut;
  } else {
    interpolateLargeCell(fs, gs, gl, ix, iy, iz, v);
    o[21] = 0.;
  }
  transferValues(eos, v, tau, o);
  for (int k = 0; k < kTransferValues; k++) out[k * m + j] = o[k];
}

// Cell::getPrimVar of n cells, Q and out field-major
EPOS4GPU_KERNEL kPrimitives(const double* Q, long n, double tau, EoSTableView eos, double* out) {
  const long i = threadIndex();
  if (i >= n) return;
  Prim r;
  primCenter(eos, Strided{const_cast<double*>(Q) + i, n}, tau, r);
  const double v[8] = {r.e, r.p, r.nb, r.nq, r.ns, r.vx, r.vy, r.vz};
  for (int k = 0; k < 8; k++) out[k * n + i] = v[k];
}

template <class T>
T* deviceCopy(const std::vector<T>& v) {
  T* d = nullptr;
  GPU_CHECK(gpuMalloc(&d, v.size() * sizeof(T)));
  const gpuError_t e = gpuMemcpy(d, v.data(), v.size() * sizeof(T), gpuMemcpyHostToDevice);
  if (e != gpuSuccess) (void)gpuFree(d);
  GPU_CHECK(e);
  return d;
}

}  // namespace

// ------------------------------------------------------------------ GpuEoS

namespace {
struct EoSBuffers {
  double *egrid = nullptr, *ngrid = nullptr, *T = nullptr, *pre = nullptr, *mub = nullptr, *muq = nullptr,
         *mus = nullptr;
};
}  // namespace

GpuEoS::GpuEoS(const EoSTable& eos, int device) : device_(device) {
  GPU_CHECK(gpuSetDevice(device));
  view_ = EoSTableView{};
  view_.ne = eos.ne;
  view_.nn = eos.nn;
  try {  // a failed copy (out of device memory) frees the ones made before it
    view_.egrid = deviceCopy(eos.egrid);
    view_.ngrid = deviceCopy(eos.ngrid);
    view_.T = deviceCopy(eos.T);
    view_.pre = deviceCopy(eos.pre);
    view_.mub = deviceCopy(eos.mub);
    view_.muq = deviceCopy(eos.muq);
    view_.mus = deviceCopy(eos.mus);
  } catch (...) {
    for (const double* ptr : {view_.egrid, view_.ngrid, view_.T, view_.pre, view_.mub, view_.muq, view_.mus})
      if (ptr) (void)gpuFree(const_cast<double*>(ptr));
    throw;
  }
  bytes_ = eos.bytes();
}

GpuEoS::~GpuEoS() {
  (void)gpuSetDevice(device_);
  for (const double* ptr : {view_.egrid, view_.ngrid, view_.T, view_.pre, view_.mub, view_.muq, view_.mus})
    if (ptr) (void)gpuFree(const_cast<double*>(ptr));  // no error handling in a destructor
}

// -------------------------------------------------------------- GpuStepper

struct GpuStepper::Impl {
  Grid g;
  int block;
  int device;
  gpuStream_t stream = nullptr;
  double* cells = nullptr;  // kDoublesPerCell * n doubles, layout as DevFluid
  double* faceFlux = nullptr;
  signed char* faceValid = nullptr;
  double* prim = nullptr;  // PrimCache storage
  int* err = nullptr;
  std::shared_ptr<const GpuEoS> eosDev;
  EoSTableView eos{};
  size_t bytes = 0;

  void release() {  // no error handling: also used by the destructor
    (void)gpuSetDevice(device);
    for (void* ptr : {(void*)cells, (void*)faceFlux, (void*)faceValid, (void*)prim, (void*)err})
      if (ptr) (void)gpuFree(ptr);
    if (stream) (void)gpuStreamDestroy(stream);
  }

#if EPOS4GPU_SOA
  DevFluid fluid() const { return DevFluid{cells, g.nx, g.ny, g.nz, g.ncells()}; }
#else
  DevFluid fluid() const { return DevFluid{reinterpret_cast<CellState*>(cells), g.nx, g.ny, g.nz}; }
#endif
  FaceBuffer faces() const { return FaceBuffer{faceFlux, faceValid, g.ncells()}; }
  PrimCache prims() const { return PrimCache{prim, g.ncells()}; }
  dim3 cellGrid() const { return dim3((unsigned)((g.ncells() + block - 1) / block)); }
  dim3 faceGrid() const { return dim3((unsigned)((g.ncells() + block - 1) / block), 3); }
};

GpuStepper::GpuStepper(const Grid& g, const EoSTable& eos, int device, int blockSize)
    : GpuStepper(g, std::make_shared<const GpuEoS>(eos, device), blockSize) {}

GpuStepper::GpuStepper(const Grid& g, std::shared_ptr<const GpuEoS> eos, int blockSize) : p_(new Impl) {
  p_->g = g;
  if (blockSize > EPOS4GPU_BLOCK) {
    delete p_;
    throw std::runtime_error("block size larger than the compiled launch bound EPOS4GPU_BLOCK");
  }
  p_->block = blockSize;
  p_->device = eos->device();
  p_->eosDev = std::move(eos);
  p_->eos = p_->eosDev->view();
  const long n = g.ncells();
  try {  // a failed allocation (out of device memory) frees the ones made before it
    GPU_CHECK(gpuSetDevice(p_->device));
    GPU_CHECK(gpuStreamCreateWithFlags(&p_->stream, gpuStreamNonBlocking));
    GPU_CHECK(gpuMalloc(&p_->cells, n * sizeof(CellState)));
    GPU_CHECK(gpuMalloc(&p_->faceFlux, 3 * n * 7 * sizeof(double)));
    GPU_CHECK(gpuMalloc(&p_->faceValid, 3 * n));
    GPU_CHECK(gpuMemset(p_->faceValid, 0, 3 * n));
    GPU_CHECK(gpuMalloc(&p_->prim, (size_t)kNumPrimKinds * 8 * n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&p_->err, sizeof(int)));
    GPU_CHECK(gpuDeviceSynchronize());  // the memset above ran on the null stream
  } catch (...) {
    p_->release();
    delete p_;
    throw;
  }
  p_->bytes = n * sizeof(CellState) + 3 * n * 7 * sizeof(double) + 3 * n +
              (size_t)kNumPrimKinds * 8 * n * sizeof(double) + p_->eosDev->bytes();
}

GpuStepper::~GpuStepper() {
  p_->release();
  delete p_;
}

void GpuStepper::upload(const std::vector<CellState>& cells) {
  const long n = p_->g.ncells();
  GPU_CHECK(gpuSetDevice(p_->device));
#if EPOS4GPU_SOA
  std::vector<double> soa((size_t)kDoublesPerCell * n);
  toSoA(cells.data(), n, soa.data());
  GPU_CHECK(gpuMemcpyAsync(p_->cells, soa.data(), soa.size() * sizeof(double), gpuMemcpyHostToDevice, p_->stream));
#else
  GPU_CHECK(gpuMemcpyAsync(p_->cells, cells.data(), n * sizeof(CellState), gpuMemcpyHostToDevice, p_->stream));
#endif
  GPU_CHECK(gpuStreamSynchronize(p_->stream));
}

void GpuStepper::download(std::vector<CellState>& cells) {
  const long n = p_->g.ncells();
  cells.resize(n);
  GPU_CHECK(gpuSetDevice(p_->device));
#if EPOS4GPU_SOA
  std::vector<double> soa((size_t)kDoublesPerCell * n);
  GPU_CHECK(gpuMemcpyAsync(soa.data(), p_->cells, soa.size() * sizeof(double), gpuMemcpyDeviceToHost, p_->stream));
  GPU_CHECK(gpuStreamSynchronize(p_->stream));
  fromSoA(soa.data(), n, cells.data());
#else
  GPU_CHECK(gpuMemcpyAsync(cells.data(), p_->cells, n * sizeof(CellState), gpuMemcpyDeviceToHost, p_->stream));
  GPU_CHECK(gpuStreamSynchronize(p_->stream));
#endif
}

void GpuStepper::uploadFields(const double* src) {
  const long n = p_->g.ncells();
  GPU_CHECK(gpuSetDevice(p_->device));
#if EPOS4GPU_SOA
  GPU_CHECK(gpuMemcpyAsync(p_->cells, src, (size_t)kDoublesPerCell * n * sizeof(double), gpuMemcpyHostToDevice,
                           p_->stream));
  GPU_CHECK(gpuStreamSynchronize(p_->stream));
#else
  std::vector<CellState> cells(n);
  fromSoA(src, n, cells.data());
  upload(cells);
#endif
}

void GpuStepper::downloadFields(int first, int count, double* dst) {
  const long n = p_->g.ncells();
  if (first < 0 || count < 0 || first + count > kDoublesPerCell)
    throw std::out_of_range("downloadFields: component range");
  GPU_CHECK(gpuSetDevice(p_->device));
#if EPOS4GPU_SOA
  GPU_CHECK(gpuMemcpyAsync(dst, p_->cells + (size_t)first * n, (size_t)count * n * sizeof(double),
                           gpuMemcpyDeviceToHost, p_->stream));
  GPU_CHECK(gpuStreamSynchronize(p_->stream));
#else
  std::vector<CellState> cells;
  download(cells);
  std::vector<double> soa((size_t)kDoublesPerCell * n);
  toSoA(cells.data(), n, soa.data());
  std::copy(soa.begin() + (size_t)first * n, soa.begin() + (size_t)(first + count) * n, dst);
#endif
}

const Grid& GpuStepper::grid() const { return p_->g; }

void GpuStepper::interpolateTo(const Grid& gl, double* out) {
  Impl& p = *p_;
  GPU_CHECK(gpuSetDevice(p.device));
  const long n = gl.ncells();
  double* d = nullptr;
  GPU_CHECK(gpuMalloc(&d, 18 * n * sizeof(double)));
  try {
    kInterpolateLarge<<<dim3((unsigned)((n + p.block - 1) / p.block)), dim3(p.block), 0, p.stream>>>(p.fluid(), p.g, gl,
                                                                                                      d);
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuMemcpyAsync(out, d, 18 * n * sizeof(double), gpuMemcpyDeviceToHost, p.stream));
    GPU_CHECK(gpuStreamSynchronize(p.stream));
  } catch (...) {
    (void)gpuFree(d);
    throw;
  }
  GPU_CHECK(gpuFree(d));
}

namespace {
bool sameGrid(const Grid& a, const Grid& b) {
  return a.nx == b.nx && a.ny == b.ny && a.nz == b.nz && a.minx == b.minx && a.maxx == b.maxx && a.miny == b.miny &&
         a.maxy == b.maxy && a.minz == b.minz && a.maxz == b.maxz && a.dx == b.dx && a.dy == b.dy && a.dz == b.dz;
}
}  // namespace

void GpuStepper::energyCheckTo(const Grid& gl, double tau, float* out) {
  Impl& p = *p_;
  const Grid& g = p.g;
  const bool same = sameGrid(gl, g);
  GPU_CHECK(gpuSetDevice(p.device));
  const long n = gl.ncells();
  float* d = nullptr;
  GPU_CHECK(gpuMalloc(&d, 2 * n * sizeof(float)));
  try {
    kEnergyCheck<<<dim3((unsigned)((n + p.block - 1) / p.block)), dim3(p.block), 0, p.stream>>>(
        p.fluid(), g, gl, same ? 1 : 0, tau, p.eos, d);
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuMemcpyAsync(out, d, 2 * n * sizeof(float), gpuMemcpyDeviceToHost, p.stream));
    GPU_CHECK(gpuStreamSynchronize(p.stream));
  } catch (...) {
    (void)gpuFree(d);
    throw;
  }
  GPU_CHECK(gpuFree(d));
}

void GpuStepper::transferGather(const Grid& gl, const long* cells, long m, double tau, double* out) {
  Impl& p = *p_;
  const long n = gl.ncells();
  for (long j = 0; j < m; j++)
    if (cells[j] < 0 || cells[j] >= n) throw std::out_of_range("transfer_gather: cell index outside the grid");
  if (m == 0) return;
  GPU_CHECK(gpuSetDevice(p.device));
  long* dc = nullptr;
  double* d = nullptr;
  GPU_CHECK(gpuMalloc(&dc, m * sizeof(long)));
  try {
    GPU_CHECK(gpuMalloc(&d, kTransferValues * m * sizeof(double)));
    GPU_CHECK(gpuMemcpyAsync(dc, cells, m * sizeof(long), gpuMemcpyHostToDevice, p.stream));
    kTransferGather<<<dim3((unsigned)((m + p.block - 1) / p.block)), dim3(p.block), 0, p.stream>>>(
        p.fluid(), p.g, gl, sameGrid(gl, p.g) ? 1 : 0, tau, p.eos, dc, m, d);
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuMemcpyAsync(out, d, kTransferValues * m * sizeof(double), gpuMemcpyDeviceToHost, p.stream));
    GPU_CHECK(gpuStreamSynchronize(p.stream));
  } catch (...) {
    if (d) (void)gpuFree(d);
    (void)gpuFree(dc);
    throw;
  }
  GPU_CHECK(gpuFree(d));
  GPU_CHECK(gpuFree(dc));
}

// ------------------------------------------------------------ GpuPrimitives

struct GpuPrimitives::Impl {
  std::shared_ptr<const GpuEoS> eos;
  gpuStream_t stream = nullptr;
  double *q = nullptr, *out = nullptr;
  long cap = 0;
};

GpuPrimitives::GpuPrimitives(std::shared_ptr<const GpuEoS> eos) : p_(new Impl) {
  p_->eos = std::move(eos);
  try {
    GPU_CHECK(gpuSetDevice(p_->eos->device()));
    GPU_CHECK(gpuStreamCreateWithFlags(&p_->stream, gpuStreamNonBlocking));
  } catch (...) {
    delete p_;
    throw;
  }
}

GpuPrimitives::~GpuPrimitives() {
  (void)gpuSetDevice(p_->eos->device());
  if (p_->q) (void)gpuFree(p_->q);
  if (p_->out) (void)gpuFree(p_->out);
  if (p_->stream) (void)gpuStreamDestroy(p_->stream);
  delete p_;
}

void GpuPrimitives::compute(const double* Q, long n, double tau, double* out) {
  Impl& p = *p_;
  GPU_CHECK(gpuSetDevice(p.eos->device()));
  if (n > p.cap) {
    // freed and reset before reallocating: after a failed allocation the
    // object stays valid (capacity 0) and the destructor frees what exists
    if (p.q) (void)gpuFree(p.q);
    if (p.out) (void)gpuFree(p.out);
    p.q = p.out = nullptr;
    p.cap = 0;
    GPU_CHECK(gpuMalloc(&p.q, 7 * n * sizeof(double)));
    GPU_CHECK(gpuMalloc(&p.out, 8 * n * sizeof(double)));
    p.cap = n;
  }
  GPU_CHECK(gpuMemcpyAsync(p.q, Q, 7 * n * sizeof(double), gpuMemcpyHostToDevice, p.stream));
  const int blk = 128;
  kPrimitives<<<dim3((unsigned)((n + blk - 1) / blk)), dim3(blk), 0, p.stream>>>(p.q, n, tau, p.eos->view(), p.out);
  GPU_CHECK(gpuGetLastError());
  GPU_CHECK(gpuMemcpyAsync(out, p.out, 8 * n * sizeof(double), gpuMemcpyDeviceToHost, p.stream));
  GPU_CHECK(gpuStreamSynchronize(p.stream));
}

size_t GpuStepper::deviceBytes() const { return p_->bytes; }

std::string GpuStepper::deviceName() const {
  gpuDeviceProp prop;
  GPU_CHECK(gpuGetDeviceProperties(&prop, p_->device));
#if defined(__HIPCC__)
  return std::string(prop.name) + " (" + prop.gcnArchName + ")";
#else
  return std::string(prop.name);
#endif
}

int GpuStepper::step(StepParams& sp) {
  Impl& p = *p_;
  const Grid& g = p.g;
  const DevFluid f = p.fluid();
  const FaceBuffer fb = p.faces();
  const dim3 cg = p.cellGrid(), fg = p.faceGrid(), blk(p.block);
  GPU_CHECK(gpuSetDevice(p.device));
  gpuStream_t st = p.stream;
  GPU_CHECK(gpuMemsetAsync(p.err, 0, sizeof(int), st));

  kUpdateMDelta<<<cg, blk, 0, st>>>(f, g, sp.tau, sp.dt);
  kUpdateMApply<<<cg, blk, 0, st>>>(f, g);
  kHlleFaces<<<fg, blk, 0, st>>>(f, g, p.eos, sp, PREDICT, fb, p.err);
  kPredictor<<<cg, blk, 0, st>>>(f, g, p.eos, sp, fb);
  kHlleFaces<<<fg, blk, 0, st>>>(f, g, p.eos, sp, CORRECT, fb, p.err);
  kCorrector<<<cg, blk, 0, st>>>(f, g, p.eos, sp, fb);
  const double tau = sp.tau + sp.dt;  // Hydro: tau += dt
  kGhostIdeal<<<cg, blk, 0, st>>>(f, g);
  if (sp.viscous) {
    const PrimCache pc = p.prims();
    kPrimCacheSetQfull<<<cg, blk, 0, st>>>(f, g, p.eos, tau, sp.dt, pc);
    kIsRelax<<<cg, blk, 0, st>>>(f, g, p.eos, sp, tau, pc, p.err);
    kIsAdvect<<<cg, blk, 0, st>>>(f, g, p.eos, sp, tau, pc);
    kViscFaces<<<fg, blk, 0, st>>>(f, g, p.eos, sp, tau, pc, fb);
    kViscousCell<<<cg, blk, 0, st>>>(f, g, p.eos, sp, tau, pc, fb, p.err);
  }
  kGhostFull<<<cg, blk, 0, st>>>(f, g);
  GPU_CHECK(gpuGetLastError());
  int err = 0;
  GPU_CHECK(gpuMemcpyAsync(&err, p.err, sizeof(int), gpuMemcpyDeviceToHost, st));
  GPU_CHECK(gpuStreamSynchronize(st));
  sp.tau = tau;
  return err;
}

bool gpuAvailable() {
  int n = 0;
#if defined(__HIPCC__)
  if (hipGetDeviceCount(&n) != hipSuccess) return false;
#else
  if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
#endif
  return n > 0;
}

}  // namespace epos4gpu
