// GPU backend of the ported hydro step (HIP or CUDA, see gpu/runtime.h).
//
// The interface is plain C++ so that host-only code (tools, tests) can use it
// without GPU headers. The fluid stays resident on the device between steps:
// upload once, call step() any number of times, download when needed.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "hydro/eos_table.h"
#include "hydro/state.h"

namespace epos4gpu {

// Device copy of the EoS tables. One per process and device is enough: the
// steppers of all grids (and of several events in flight) share it.
class GpuEoS {
 public:
  GpuEoS(const EoSTable& eos, int device = 0);
  ~GpuEoS();
  GpuEoS(const GpuEoS&) = delete;
  GpuEoS& operator=(const GpuEoS&) = delete;
  EoSTableView view() const { return view_; }
  size_t bytes() const { return bytes_; }
  int device() const { return device_; }

 private:
  EoSTableView view_{};
  size_t bytes_ = 0;
  int device_ = 0;
};

// The hydro step on one fluid grid. Each stepper has its own stream, so
// steppers driven from different host threads (or processes) run concurrently
// on the same device.
class GpuStepper {
 public:
  // Allocates device memory for a fluid of grid g and copies the EoS tables.
  GpuStepper(const Grid& g, const EoSTable& eos, int device = 0, int blockSize = 128);  // blockSize <= EPOS4GPU_BLOCK
  // Same, with EoS tables already on the device.
  GpuStepper(const Grid& g, std::shared_ptr<const GpuEoS> eos, int blockSize = 128);
  ~GpuStepper();
  GpuStepper(const GpuStepper&) = delete;
  GpuStepper& operator=(const GpuStepper&) = delete;

  void upload(const std::vector<CellState>& cells);
  void download(std::vector<CellState>& cells);
  // Field-major exchange (the plugin interface): component c of cell
  // i at [c * ncells + i]. uploadFields takes all kDoublesPerCell components;
  // downloadFields copies components [first, first + count) into dst
  // (count * ncells doubles). With the SoA device layout each is one copy.
  void uploadFields(const double* src);
  void downloadFields(int first, int count, double* dst);
  // makestephlle_'s copy from this (small, evolved) grid to the large grid gl
  // after a grid reduction: Q 7, pi 10, Pi of every cell of gl, field-major
  // (18 * gl.ncells() doubles), see interpolateLargeCell in step.h.
  void interpolateTo(const Grid& gl, double* out);
  // EPOS's energy check (eechk) on grid gl, from the fluid on the device:
  // tmunu(4,3) of every cell of gl, then tmunu(4,4) (2 * ncells floats, cells
  // in vHLLE order; energyCheckTerms in step.h). gl is either the grid of this
  // stepper (the fluid itself) or the large grid of a reduction (interpolated
  // as interpolateTo does). tau: the hydro's time, as getvalueshlle uses it.
  void energyCheckTo(const Grid& gl, double tau, float* out);
  // What EPOS's TransferHlle reads of the m cells of gl listed in cells
  // (linear indices, vHLLE order), field-major (kTransferValues * m doubles,
  // transferValues in step.h): from the fluid itself when gl is this
  // stepper's grid, else interpolated as interpolateTo does (and the
  // viscous-correction flag, which the interpolation does not set, is 0).
  void transferGather(const Grid& gl, const long* cells, long m, double tau, double* out);
  // One Hydro::performStep; advances sp.tau. Synchronises and returns the
  // StepError mask raised by the kernels.
  int step(StepParams& sp);
  const Grid& grid() const;
  // Device memory in use, bytes (fluid + face buffers + EoS tables).
  size_t deviceBytes() const;
  std::string deviceName() const;

 private:
  struct Impl;
  Impl* p_;
};

// Cell::getPrimVar for many cells at once: the primitive variables
// (e, p, nb, nq, ns, vx, vy, vz; field-major, 8 * n doubles) of conserved
// vectors Q (field-major, 7 * n doubles) at time tau, by the same transformPV
// the step uses. EPOS4 asks for them for every cell at each output time.
class GpuPrimitives {
 public:
  explicit GpuPrimitives(std::shared_ptr<const GpuEoS> eos);
  ~GpuPrimitives();
  GpuPrimitives(const GpuPrimitives&) = delete;
  GpuPrimitives& operator=(const GpuPrimitives&) = delete;
  void compute(const double* Q, long n, double tau, double* out);

 private:
  struct Impl;
  Impl* p_;
};

// True if a GPU backend was compiled in and a device is visible.
bool gpuAvailable();

}  // namespace epos4gpu
