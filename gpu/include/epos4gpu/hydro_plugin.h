/*
 * C interface of the GPU hydro plugin (libepos4gpu_hydro.so).
 *
 * EPOS4 does not link against the plugin: when the GPU backend is requested it
 * dlopen()s the library and calls epos4gpu_hydro_plugin() for this table of
 * functions. A CPU-only EPOS4 build therefore has no GPU dependency, and the
 * same EPOS4 binary runs with or without a GPU. EPOS4 compiles against this
 * header (srcext/YK/gpuhydro.cpp). EPOS4GPU_HYDRO_PLUGIN_ABI is compared at
 * load time and must match.
 *
 * Cell data are exchanged field-major: component c of cell i at
 * [c * ncells + i], with
 * the 86 components Q 7, Qh 7, Qprev 7, Qfull 7, flux 7, pi 10, piH 10,
 * pi0 10, piH0 10, Pi, PiH, Pi0, PiH0, m 3, dm 3, viscCorrCut, and cells in
 * vHLLE order ix + nx*iy + nx*ny*iz.
 *
 * Functions returning int return 0 on success and -1 on failure, with a
 * message from last_error(). One context serves one thread at a time; several
 * contexts (each with its own GPU stream) may be used from different threads.
 */
#ifndef EPOS4GPU_HYDRO_PLUGIN_H
#define EPOS4GPU_HYDRO_PLUGIN_H

#ifdef __cplusplus
extern "C" {
#endif

#define EPOS4GPU_HYDRO_PLUGIN_ABI 3
#define EPOS4GPU_HYDRO_DOUBLES_PER_CELL 86
#define EPOS4GPU_HYDRO_TRANSFER_VALUES 22
#define EPOS4GPU_HYDRO_ENTRY "epos4gpu_hydro_plugin"

/* First component of each field in the field-major layout. */
enum {
  EPOS4GPU_F_Q = 0, EPOS4GPU_F_QH = 7, EPOS4GPU_F_QPREV = 14, EPOS4GPU_F_QFULL = 21, EPOS4GPU_F_FLUX = 28,
  EPOS4GPU_F_PI = 35, EPOS4GPU_F_PIH = 45, EPOS4GPU_F_PI0 = 55, EPOS4GPU_F_PIH0 = 65,
  EPOS4GPU_F_BULK = 75, EPOS4GPU_F_BULKH = 76, EPOS4GPU_F_BULK0 = 77, EPOS4GPU_F_BULKH0 = 78,
  EPOS4GPU_F_M = 79, EPOS4GPU_F_DM = 82, EPOS4GPU_F_VISCCORRCUT = 85
};

typedef struct epos4gpu_hydro_grid {
  int nx, ny, nz;
  double minx, maxx, miny, maxy, minz, maxz;
  double dx, dy, dz;
} epos4gpu_hydro_grid;

/* Parameters of the loaded EoS3f table, to check against EPOS4's own. */
typedef struct epos4gpu_hydro_eos_info {
  int ne, nn;
  double B, volex0, delta0, aaa, bbb;
} epos4gpu_hydro_eos_info;

typedef struct epos4gpu_hydro epos4gpu_hydro; /* opaque context */

typedef struct epos4gpu_hydro_api {
  int abi;
  int doubles_per_cell;
  const char* (*last_error)(void);
  /* Loads the binary EoS3f table (eos4f.eosb) onto GPU `device`. NULL on failure. */
  epos4gpu_hydro* (*create)(const char* eos_path, int device);
  void (*destroy)(epos4gpu_hydro* h);
  const char* (*device_name)(epos4gpu_hydro* h);
  int (*eos_info)(epos4gpu_hydro* h, epos4gpu_hydro_eos_info* info);
  /* (Re)allocates the fluid for grid g; device memory is reused when the grid is unchanged. */
  int (*set_grid)(epos4gpu_hydro* h, const epos4gpu_hydro_grid* g);
  /* Copies all components of all cells to the device. */
  int (*upload)(epos4gpu_hydro* h, const double* fields);
  /* Copies components [first, first + count) of all cells from the device. */
  int (*download)(epos4gpu_hydro* h, int first, int count, double* fields);
  /* One Hydro::performStep at tau with step dt. Returns -1 on failure, else the
     mask of conditions where vHLLE would stop the program (0: none):
     1 e > 1e10 in hlle_flux, 2 NaN baryon flux, 4 NaN shear tensor,
     8 NaN baryon density in transformPVBulk. */
  int (*step)(epos4gpu_hydro* h, double tau, double dt, double etaS, double zetaS, int viscous);
  /* Device memory used by this context, bytes. */
  double (*device_bytes)(epos4gpu_hydro* h);
  /* Cell::getPrimVar for n cells (independent of the grid set with set_grid):
     from conserved vectors Q (field-major, 7 * n doubles) at time tau, the
     primitive variables e, p, nb, nq, ns, vx, vy, vz (field-major, 8 * n). */
  int (*primitives)(epos4gpu_hydro* h, const double* Q, long n, double tau, double* out);
  /* The copy makestephlle_ makes after a grid reduction, from the fluid on the
     device (the small grid) to grid `large`: Q 7, pi 10, Pi of every cell of
     `large`, field-major (18 * ncells doubles). */
  int (*interpolate)(epos4gpu_hydro* h, const epos4gpu_hydro_grid* large, double* out);
  /* EPOS's energy check (eechk in src/KW/h.f) on grid `large`, from the fluid
     on the device: tmunu(4,3) and tmunu(4,4) of every cell, in single
     precision, bit-identical to the Fortran (2 * ncells floats: all tmunu(4,3),
     then all tmunu(4,4)). `large` is the grid set with set_grid, or the large
     grid of a reduction as for interpolate(). tau: the hydro's time. */
  int (*energy_check)(epos4gpu_hydro* h, const epos4gpu_hydro_grid* large, double tau, float* out);
  /* What EPOS's TransferHlle (src/KW/h.f) reads of the n cells of grid `large`
     listed in `cells` (linear indices, x fastest), from the fluid on the
     device, EPOS4GPU_HYDRO_TRANSFER_VALUES (22) per cell, field-major: the primitive
     variables of getvalueshlle (e p nb nq ns vx vy vz), pi 10 and Pi of
     getvisc10hlle, the temperature and pressure of the EoS at the
     single-precision e, nb, nq, ns that PiEos looks them up at (unrounded),
     and the viscous-correction flag of the cell (0 when `large` is not the
     grid set with set_grid: the interpolation does not set it). `large` and
     tau as for energy_check. */
  int (*transfer_gather)(epos4gpu_hydro* h, const epos4gpu_hydro_grid* large, const long* cells, long n,
                         double tau, double* out);
} epos4gpu_hydro_api;

typedef const epos4gpu_hydro_api* (*epos4gpu_hydro_plugin_fn)(void);
const epos4gpu_hydro_api* epos4gpu_hydro_plugin(void);

#ifdef __cplusplus
}
#endif
#endif
