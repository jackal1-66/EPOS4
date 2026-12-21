//
//  This file is part of EPOS4
//  Copyright (C) 2022 research institutions and authors (See CREDITS file)
//  This file is distributed under the terms of the GNU General Public License version 3 or later
//  (See COPYING file for the text of the licence)
//

#include "gpuhydro.h"
#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "inc.h"
#include "cll.h"
#include "fld.h"
#include "hdo.h"
#include "trancoeff.h"
#include "epos4gpu/hydro_plugin.h"  // gpu/include

using namespace std ;

struct GpuHydro
{
  static Fluid *fluid(Hydro *h) { return h->f ; }
  static Cell *cells(Fluid *f) { return f->cell ; }
  static void grid(Fluid *f, epos4gpu_hydro_grid &g)
  {
    g.nx = f->nx ; g.ny = f->ny ; g.nz = f->nz ;
    g.minx = f->minx ; g.maxx = f->maxx ; g.miny = f->miny ; g.maxy = f->maxy ;
    g.minz = f->minz ; g.maxz = f->maxz ; g.dx = f->dx ; g.dy = f->dy ; g.dz = f->dz ;
  }
  static void step(Hydro *h, const epos4gpu_hydro_api *api, epos4gpu_hydro *ctx) ;
  // byte offsets, inside a Cell, of its doubles in the plugin's exchange order
  static void cellOffsets(size_t *off)
  {
    Cell c ;
    const char *base = (const char*)&c ;
    int n = 0 ;
    auto add = [&](const double *v, int k){ for(int i = 0 ; i < k ; i++) off[n++] = (const char*)(v+i) - base ; } ;
    add(c.Q, 7) ; add(c.Qh, 7) ; add(c.Qprev, 7) ; add(c.Qfull, 7) ; add(c.flux, 7) ;
    add(c.pi, 10) ; add(c.piH, 10) ; add(c.pi0, 10) ; add(c.piH0, 10) ;
    add(&c.Pi, 1) ; add(&c.PiH, 1) ; add(&c.Pi0, 1) ; add(&c.PiH0, 1) ;
    add(c.m, 3) ; add(c.dm, 3) ; add(&c.viscCorrCut, 1) ;
  }
} ;

namespace {

const epos4gpu_hydro_api *api = 0 ;
epos4gpu_hydro *ctx = 0 ;
int state = -1 ;            // -1 not decided, 0 CPU, 1 GPU
string eosFile ;
double eosPar[5] = {0., 0., 0., 0., 0.} ;
bool eosSet = false ;
const int kDoublesPerCell = EPOS4GPU_HYDRO_DOUBLES_PER_CELL ;

Fluid *devFluid = 0 ;       // fluid whose state lives on the GPU
int hostLevel = GPU_SYNC_FULL ;  // how much of devFluid's host copy is current
vector<double> buf ;        // field-major transfer buffer
size_t off[kDoublesPerCell] ;  // byte offsets of the 86 doubles in a Cell

// primitive variables of a fluid on the host, computed on the GPU (field-major, e p nb nq ns vx vy vz)
vector<double> prim, qbuf ;
Fluid *primFluid = 0 ;
double primTau = 0. ;
bool primValid = false ;

// eechk terms of the large grid, computed on the GPU (all tmunu(4,3), then all tmunu(4,4))
vector<float> eterm ;
Fluid *etermFluid = 0 ;
// TransferHlle's values of its cells, gathered on the GPU (field-major)
vector<double> tval ;
vector<long> tcell ;

// per-event accounting
int nSteps = 0, nUploads = 0, nDownloads = 0, nPrim = 0, nInterp = 0, nEnergy = 0, nGather = 0 ;
double tStep = 0., tUp = 0., tDown = 0., tPrim = 0., tInterp = 0., tEnergy = 0., tGather = 0. ;

double now()
{
  return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count() ;
}

[[noreturn]] void fail(const string &what)
{
  cout << "gpuhydro: " << what << endl ;
  cerr << "gpuhydro: " << what << endl ;
  exit(1) ;
}

void load()
{
  const char *lib = getenv("EPOS4GPU_HYDRO_PLUGIN") ;
  if(!lib || !*lib) lib = "libepos4gpu_hydro.so" ;
  void *so = dlopen(lib, RTLD_NOW | RTLD_LOCAL) ;
  if(!so) fail(string("cannot load the GPU hydro plugin: ") + dlerror()) ;
  epos4gpu_hydro_plugin_fn entry = (epos4gpu_hydro_plugin_fn)dlsym(so, EPOS4GPU_HYDRO_ENTRY) ;
  if(!entry) fail(string(lib) + " has no " + EPOS4GPU_HYDRO_ENTRY) ;
  api = entry() ;
  if(api->abi != EPOS4GPU_HYDRO_PLUGIN_ABI || api->doubles_per_cell != kDoublesPerCell)
    fail(string(lib) + ": interface version " + to_string(api->abi) + ", expected " + to_string(EPOS4GPU_HYDRO_PLUGIN_ABI)) ;
  if(!eosSet) fail("the GPU backend supports the EoS3f equation of state only") ;
  const char *dev = getenv("EPOS4GPU_DEVICE") ;
  ctx = api->create(eosFile.c_str(), (dev && *dev) ? atoi(dev) : 0) ;
  if(!ctx) fail(string("cannot start the GPU backend: ") + api->last_error()) ;
  epos4gpu_hydro_eos_info info ;
  if(api->eos_info(ctx, &info) != 0) fail(api->last_error()) ;
  // the same file EoS3f loaded; checked as EoS3f checks it
  const double par[5] = {info.B, info.volex0, info.delta0, info.aaa, info.bbb} ;
  for(int i = 0 ; i < 5 ; i++)
    if(info.B > 0 && fabs(par[i] - eosPar[i]) > 1e-5)
      fail("EoS table " + eosFile + " does not match the EoS3f parameters of this run") ;
  GpuHydro::cellOffsets(off) ;
  cout << "gpuhydro: GPU hydro backend from " << lib << ", EoS " << eosFile << endl ;
}

// Cells <-> field-major buffer, in blocks of cells so that a block stays in
// cache while its 86 components are gathered or scattered.
const long kBlock = 256 ;

void pack(Fluid *f, long n)
{
  buf.resize((size_t)kDoublesPerCell * n) ;
  const char *base = (const char*)GpuHydro::cells(f) ;
  for(long i0 = 0 ; i0 < n ; i0 += kBlock){
    const long i1 = min(n, i0 + kBlock) ;
    for(int c = 0 ; c < kDoublesPerCell ; c++){
      double *dst = buf.data() + (size_t)c * n ;
      for(long i = i0 ; i < i1 ; i++)
        memcpy(dst + i, base + (size_t)i * sizeof(Cell) + off[c], sizeof(double)) ;
    }
  }
}

void unpack(Fluid *f, long n, int first, int count, const double *src)
{
  char *base = (char*)GpuHydro::cells(f) ;
  for(long i0 = 0 ; i0 < n ; i0 += kBlock){
    const long i1 = min(n, i0 + kBlock) ;
    for(int c = first ; c < first + count ; c++){
      const double *s = src + (size_t)(c - first) * n ;
      for(long i = i0 ; i < i1 ; i++)
        memcpy(base + (size_t)i * sizeof(Cell) + off[c], s + i, sizeof(double)) ;
    }
  }
}

long ncells(Fluid *f)
{
  epos4gpu_hydro_grid g ;
  GpuHydro::grid(f, g) ;
  return (long)g.nx * g.ny * g.nz ;
}

} // namespace

bool gpuHydroActive()
{
  if(state < 0){
    const char *b = getenv("EPOS4_HYDRO_BACKEND") ;
    if(!b || !*b || !strcmp(b, "cpu")) state = 0 ;
    else if(!strcmp(b, "gpu")) { load() ; state = 1 ; }
    else fail(string("EPOS4_HYDRO_BACKEND=") + b + ": use cpu or gpu") ;
  }
  return state == 1 ;
}

void gpuHydroSetEoS(const char *filename, double B, double volex0, double delta0, double aaa, double bbb)
{
  eosFile = filename ;
  eosPar[0] = B ; eosPar[1] = volex0 ; eosPar[2] = delta0 ; eosPar[3] = aaa ; eosPar[4] = bbb ;
  eosSet = true ;
}

void GpuHydro::step(Hydro *h, const epos4gpu_hydro_api *api, epos4gpu_hydro *ctx)
{
  Fluid *f = h->f ;
  if(f != devFluid){
    const double t0 = now() ;
    epos4gpu_hydro_grid g ;
    grid(f, g) ;
    if(api->set_grid(ctx, &g) != 0) fail(api->last_error()) ;
    const long n = ncells(f) ;
    pack(f, n) ;
    if(api->upload(ctx, buf.data()) != 0) fail(api->last_error()) ;
    devFluid = f ;
    nUploads++ ;
    tUp += now() - t0 ;
  }
  const double t0 = now() ;
  // as in Hydro::performStep
  h->tau_z = h->dt/2./log(1+h->dt/2./h->tau) ;
  const int rc = api->step(ctx, h->tau, h->dt, h->trcoeff->etaS, h->trcoeff->zetaS, h->trcoeff->isViscous() ? 1 : 0) ;
  if(rc < 0) fail(api->last_error()) ;
  if(rc > 0){
    // vHLLE stops the program in these cases (hlle_flux, NSquant, transformPVBulk)
    cout << "gpuhydro: the hydro step stopped at tau = " << h->tau << ":" ;
    if(rc & 1) cout << " energy density above 1e10 in hlle_flux;" ;
    if(rc & 2) cout << " undefined baryon flux in hlle_flux;" ;
    if(rc & 4) cout << " inf/nan in the shear tensor (NSquant);" ;
    if(rc & 8) cout << " undefined baryon density in transformPVBulk;" ;
    cout << endl ;
    exit(1) ;
  }
  h->tau += h->dt ;
  hostLevel = 0 ;
  primValid = false ;
  nSteps++ ;
  tStep += now() - t0 ;
}

void gpuHydroStep(Hydro *h)
{
  GpuHydro::step(h, api, ctx) ;
}

bool gpuHydroSync(int level)
{
  if(!devFluid || hostLevel >= level) return false ;
  const double t0 = now() ;
  const long n = ncells(devFluid) ;
  buf.resize((size_t)kDoublesPerCell * n) ;
  if(level >= GPU_SYNC_FULL){
    if(api->download(ctx, 0, kDoublesPerCell, buf.data()) != 0) fail(api->last_error()) ;
    unpack(devFluid, n, 0, kDoublesPerCell, buf.data()) ;
  } else {
    // the fields the Fortran side and the small-to-large grid copy read
    const int ranges[4][2] = {{EPOS4GPU_F_Q, 7}, {EPOS4GPU_F_PI, 10}, {EPOS4GPU_F_BULK, 1}, {EPOS4GPU_F_VISCCORRCUT, 1}} ;
    for(int r = 0 ; r < 4 ; r++){
      if(api->download(ctx, ranges[r][0], ranges[r][1], buf.data()) != 0) fail(api->last_error()) ;
      unpack(devFluid, n, ranges[r][0], ranges[r][1], buf.data()) ;
    }
  }
  hostLevel = level ;
  nDownloads++ ;
  tDown += now() - t0 ;
  return true ;
}

void gpuHydroForget()
{
  devFluid = 0 ;
  hostLevel = GPU_SYNC_FULL ;
  primValid = false ;
}

void gpuHydroInterpolate(Fluid *large)
{
  const double t0 = now() ;
  epos4gpu_hydro_grid g ;
  GpuHydro::grid(large, g) ;
  const long n = ncells(large) ;
  buf.resize(18 * n) ;
  if(api->interpolate(ctx, &g, buf.data()) != 0) fail(api->last_error()) ;
  char *base = (char*)GpuHydro::cells(large) ;
  for(long i0 = 0 ; i0 < n ; i0 += kBlock){
    const long i1 = min(n, i0 + kBlock) ;
    for(long i = i0 ; i < i1 ; i++)  // Cell::saveQprev
      for(int k = 0 ; k < 7 ; k++)
        memcpy(base + (size_t)i * sizeof(Cell) + off[EPOS4GPU_F_QPREV + k], base + (size_t)i * sizeof(Cell) + off[EPOS4GPU_F_Q + k], sizeof(double)) ;
    for(int k = 0 ; k < 18 ; k++){
      const size_t o = k < 7 ? off[EPOS4GPU_F_Q + k] : (k < 17 ? off[EPOS4GPU_F_PI + k - 7] : off[EPOS4GPU_F_BULK]) ;
      for(long i = i0 ; i < i1 ; i++)
        memcpy(base + (size_t)i * sizeof(Cell) + o, &buf[k * n + i], sizeof(double)) ;
    }
  }
  primValid = false ;
  nInterp++ ;
  tInterp += now() - t0 ;
}

void gpuHydroHostChanged()
{
  primValid = false ;
}

bool gpuHydroPrimVar(Fluid *f, Cell *c, double tau, double &e, double &p, double &nb, double &nq, double &ns,
                     double &vx, double &vy, double &vz)
{
  const long n = ncells(f) ;
  if(!primValid || primFluid != f || primTau != tau){
    const double t0 = now() ;
    // Q of every cell, field-major
    qbuf.resize(7 * n) ;
    const char *base = (const char*)GpuHydro::cells(f) ;
    for(long i0 = 0 ; i0 < n ; i0 += kBlock){
      const long i1 = min(n, i0 + kBlock) ;
      for(int k = 0 ; k < 7 ; k++)
        for(long i = i0 ; i < i1 ; i++)
          memcpy(&qbuf[k * n + i], base + (size_t)i * sizeof(Cell) + off[EPOS4GPU_F_Q + k], sizeof(double)) ;
    }
    prim.resize(8 * n) ;
    if(api->primitives(ctx, qbuf.data(), n, tau, prim.data()) != 0) fail(api->last_error()) ;
    primFluid = f ; primTau = tau ; primValid = true ;
    nPrim++ ;
    tPrim += now() - t0 ;
  }
  const long i = c - GpuHydro::cells(f) ;
  e = prim[i] ; p = prim[n + i] ; nb = prim[2 * n + i] ; nq = prim[3 * n + i] ; ns = prim[4 * n + i] ;
  vx = prim[5 * n + i] ; vy = prim[6 * n + i] ; vz = prim[7 * n + i] ;
  return nb < 0. || nb >= 0. ;
}

bool gpuHydroEnergyCheck(Hydro *h, Fluid *large)
{
  // the device holds the current fluid from the first step after an upload
  // until gpuHydroForget (grid reduction, end of the event)
  if(state != 1 || !devFluid || devFluid != GpuHydro::fluid(h)) return false ;
  const double t0 = now() ;
  epos4gpu_hydro_grid g ;
  GpuHydro::grid(large, g) ;
  eterm.resize(2 * ncells(large)) ;
  if(api->energy_check(ctx, &g, h->getTau(), eterm.data()) != 0) fail(api->last_error()) ;
  etermFluid = large ;
  nEnergy++ ;
  tEnergy += now() - t0 ;
  return true ;
}

void gpuHydroEnergyTerms(Fluid *large, Cell *c, float &t43, float &t44)
{
  if(large != etermFluid) fail("energy check terms requested for another grid") ;
  const long n = ncells(large), i = c - GpuHydro::cells(large) ;
  t43 = eterm[i] ;
  t44 = eterm[n + i] ;
}

bool gpuHydroTransferGather(Hydro *h, Fluid *large, const std::vector<Cell*> &cells)
{
  if(state != 1 || !devFluid || devFluid != GpuHydro::fluid(h)) return false ;
  const double t0 = now() ;
  epos4gpu_hydro_grid g ;
  GpuHydro::grid(large, g) ;
  const long m = cells.size() ;
  Cell *base = GpuHydro::cells(large) ;
  tcell.resize(m) ;
  for(long j = 0 ; j < m ; j++) tcell[j] = cells[j] - base ;
  tval.resize((size_t)EPOS4GPU_HYDRO_TRANSFER_VALUES * m) ;
  if(api->transfer_gather(ctx, &g, tcell.data(), m, h->getTau(), tval.data()) != 0) fail(api->last_error()) ;
  nGather++ ;
  tGather += now() - t0 ;
  for(long j = 0 ; j < m ; j++)
    if(!(tval[2 * m + j] < 0. || tval[2 * m + j] >= 0.)) { tval.clear() ; return false ; }
  // the viscous-correction flag: the device's when the large grid is the
  // evolved fluid; after a reduction the large grid's host copy (the copy to
  // the large grid does not set it)
  if(large != devFluid)
    for(long j = 0 ; j < m ; j++) tval[21 * m + j] = cells[j]->getViscCorrCutFlag() ;
  return true ;
}

void gpuHydroTransferValues(long j, double *v)
{
  const long m = tcell.size() ;
  if(j < 0 || j >= m || tval.size() != (size_t)EPOS4GPU_HYDRO_TRANSFER_VALUES * m)
    fail("TransferHlle values requested outside the last gather") ;
  for(int k = 0 ; k < EPOS4GPU_HYDRO_TRANSFER_VALUES ; k++) v[k] = tval[k * m + j] ;
}

void gpuHydroEventSummary()
{
  if(state != 1) return ;
  printf("gpuhydro: event: %d steps %.3f s, %d uploads %.3f s, %d downloads %.3f s, %d primitive sets %.3f s,"
         " %d grid copies %.3f s, %d energy checks %.3f s, %d transfer gathers %.3f s"
         " (transfers incl. host packing)\n",
         nSteps, tStep, nUploads, tUp, nDownloads, tDown, nPrim, tPrim, nInterp, tInterp, nEnergy, tEnergy,
         nGather, tGather) ;
  fflush(stdout) ;
  nSteps = nUploads = nDownloads = nPrim = nInterp = nEnergy = nGather = 0 ;
  tStep = tUp = tDown = tPrim = tInterp = tEnergy = tGather = 0. ;
}
