// libepos4gpu_hydro.so: the C interface of include/epos4gpu/hydro_plugin.h
// over GpuStepper. Exceptions do not cross the C boundary: every entry point
// catches them and reports through last_error().
#include "epos4gpu/hydro_plugin.h"

#ifdef __linux__
#include <sched.h>
#endif
#include <memory>
#include <stdexcept>
#include <string>
#include "hydro/eos_table.h"
#include "hydro/state.h"
#include "hydro/step.h"
#include "hydro/step_gpu.h"

using namespace epos4gpu;

static_assert(EPOS4GPU_HYDRO_DOUBLES_PER_CELL == kDoublesPerCell, "plugin ABI and CellState disagree");
static_assert(EPOS4GPU_HYDRO_TRANSFER_VALUES == kTransferValues, "plugin ABI and transferValues disagree");
static_assert((int)EPOS4GPU_F_Q == (int)kOffQ && (int)EPOS4GPU_F_PI == (int)kOffPi &&
                  (int)EPOS4GPU_F_BULK == (int)kOffBulkPi && (int)EPOS4GPU_F_M == (int)kOffM &&
                  (int)EPOS4GPU_F_VISCCORRCUT == (int)kOffViscCorrCut,
              "plugin ABI and SoA offsets disagree");

struct epos4gpu_hydro {
  EoSTable table;
  std::shared_ptr<const GpuEoS> eos;
  std::unique_ptr<GpuStepper> stepper;
  std::unique_ptr<GpuPrimitives> prims;
  int device = 0;
  std::string name;
};

namespace {

thread_local std::string lastError;

// The HIP runtime may reset the calling thread's CPU affinity to all CPUs
// while it initialises (seen with ROCm 7.14, in about half of the runs). A job
// pinned by its batch system must stay pinned: every entry point restores the
// caller's affinity mask on the way out.
class KeepAffinity {
 public:
#ifdef __linux__
  KeepAffinity() { ok_ = sched_getaffinity(0, sizeof(mask_), &mask_) == 0; }
  ~KeepAffinity() {
    cpu_set_t now;
    if (ok_ && sched_getaffinity(0, sizeof(now), &now) == 0 && !CPU_EQUAL(&now, &mask_))
      sched_setaffinity(0, sizeof(mask_), &mask_);
  }

 private:
  cpu_set_t mask_;
  bool ok_ = false;
#endif
};

template <class F>
int guarded(F&& f) {
  KeepAffinity keep;
  try {
    f();
    return 0;
  } catch (const std::exception& e) {
    lastError = e.what();
  } catch (...) {
    lastError = "unknown exception";
  }
  return -1;
}

GpuStepper& stepperOf(epos4gpu_hydro* h) {
  if (!h || !h->stepper) throw std::logic_error("epos4gpu_hydro: set_grid has not been called");
  return *h->stepper;
}

const char* lastErrorC() { return lastError.c_str(); }

epos4gpu_hydro* create(const char* eosPath, int device) {
  auto h = std::make_unique<epos4gpu_hydro>();
  const int rc = guarded([&] {
    std::string err;
    if (!h->table.loadBinary(eosPath ? eosPath : "", &err)) throw std::runtime_error(err);
    if (!gpuAvailable()) throw std::runtime_error("no GPU device visible");
    h->device = device;
    h->eos = std::make_shared<const GpuEoS>(h->table, device);
  });
  return rc == 0 ? h.release() : nullptr;
}

void destroy(epos4gpu_hydro* h) { delete h; }

const char* deviceName(epos4gpu_hydro* h) {
  if (!h) return "";
  if (h->name.empty()) {
    if (guarded([&] { h->name = h->stepper ? h->stepper->deviceName() : std::string("(no grid yet)"); }) != 0)
      return "";
  }
  return h->name.c_str();
}

int eosInfo(epos4gpu_hydro* h, epos4gpu_hydro_eos_info* info) {
  return guarded([&] {
    if (!h || !info) throw std::invalid_argument("eos_info: null argument");
    const EoSTable& t = h->table;
    *info = epos4gpu_hydro_eos_info{t.ne, t.nn, t.B, t.volex0, t.delta0, t.aaa, t.bbb};
  });
}

int setGrid(epos4gpu_hydro* h, const epos4gpu_hydro_grid* gp) {
  return guarded([&] {
    if (!h || !gp) throw std::invalid_argument("set_grid: null argument");
    const Grid g{gp->nx, gp->ny, gp->nz, gp->minx, gp->maxx, gp->miny, gp->maxy,
                 gp->minz, gp->maxz, gp->dx, gp->dy, gp->dz};
    if (g.nx < 1 || g.ny < 1 || g.nz < 1) throw std::invalid_argument("set_grid: empty grid");
    if (h->stepper) {
      const Grid& o = h->stepper->grid();
      if (o.nx == g.nx && o.ny == g.ny && o.nz == g.nz) {
        // same allocation; the geometry may differ
        if (o.minx != g.minx || o.maxx != g.maxx || o.miny != g.miny || o.maxy != g.maxy || o.minz != g.minz ||
            o.maxz != g.maxz || o.dx != g.dx || o.dy != g.dy || o.dz != g.dz)
          h->stepper.reset();
        else
          return;
      } else {
        h->stepper.reset();
      }
    }
    h->stepper = std::make_unique<GpuStepper>(g, h->eos);
    h->name.clear();
  });
}

int upload(epos4gpu_hydro* h, const double* fields) {
  return guarded([&] { stepperOf(h).uploadFields(fields); });
}

int download(epos4gpu_hydro* h, int first, int count, double* fields) {
  return guarded([&] { stepperOf(h).downloadFields(first, count, fields); });
}

int step(epos4gpu_hydro* h, double tau, double dt, double etaS, double zetaS, int viscous) {
  int mask = 0;
  const int rc = guarded([&] {
    StepParams sp{tau, dt, etaS, zetaS, viscous};
    mask = stepperOf(h).step(sp);
  });
  return rc == 0 ? mask : -1;
}

double deviceBytes(epos4gpu_hydro* h) {
  return h ? (double)(h->stepper ? h->stepper->deviceBytes() : h->table.bytes()) : 0.;
}

int primitives(epos4gpu_hydro* h, const double* Q, long n, double tau, double* out) {
  return guarded([&] {
    if (!h || !Q || !out || n < 0) throw std::invalid_argument("primitives: bad argument");
    if (n == 0) return;
    if (!h->prims) h->prims = std::make_unique<GpuPrimitives>(h->eos);
    h->prims->compute(Q, n, tau, out);
  });
}

// the grid `large` of interpolate, energy_check and transfer_gather
Grid largeGrid(const epos4gpu_hydro_grid* gp) {
  if (gp->nx < 1 || gp->ny < 1 || gp->nz < 1) throw std::invalid_argument("large grid: empty grid");
  return Grid{gp->nx, gp->ny, gp->nz, gp->minx, gp->maxx, gp->miny, gp->maxy, gp->minz, gp->maxz, gp->dx, gp->dy, gp->dz};
}

int interpolate(epos4gpu_hydro* h, const epos4gpu_hydro_grid* gp, double* out) {
  return guarded([&] {
    if (!gp || !out) throw std::invalid_argument("interpolate: null argument");
    const Grid gl = largeGrid(gp);
    stepperOf(h).interpolateTo(gl, out);
  });
}

int energyCheck(epos4gpu_hydro* h, const epos4gpu_hydro_grid* gp, double tau, float* out) {
  return guarded([&] {
    if (!gp || !out) throw std::invalid_argument("energy_check: null argument");
    const Grid gl = largeGrid(gp);
    stepperOf(h).energyCheckTo(gl, tau, out);
  });
}

int transferGather(epos4gpu_hydro* h, const epos4gpu_hydro_grid* gp, const long* cells, long n, double tau,
                   double* out) {
  return guarded([&] {
    if (!gp || n < 0 || (n > 0 && (!cells || !out))) throw std::invalid_argument("transfer_gather: bad argument");
    const Grid gl = largeGrid(gp);
    stepperOf(h).transferGather(gl, cells, n, tau, out);
  });
}

const epos4gpu_hydro_api kApi = {EPOS4GPU_HYDRO_PLUGIN_ABI,
                                 EPOS4GPU_HYDRO_DOUBLES_PER_CELL,
                                 lastErrorC,
                                 create,
                                 destroy,
                                 deviceName,
                                 eosInfo,
                                 setGrid,
                                 upload,
                                 download,
                                 step,
                                 deviceBytes,
                                 primitives,
                                 interpolate,
                                 energyCheck,
                                 transferGather};

}  // namespace

extern "C" __attribute__((visibility("default"))) const epos4gpu_hydro_api* epos4gpu_hydro_plugin(void) {
  return &kApi;
}
