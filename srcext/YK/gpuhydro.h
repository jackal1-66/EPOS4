//
//  This file is part of EPOS4
//  Copyright (C) 2022 research institutions and authors (See CREDITS file)
//  This file is distributed under the terms of the GNU General Public License version 3 or later
//  (See COPYING file for the text of the licence)
//

// Optional GPU backend for Hydro::performStep.
//
// The CPU path is the default and is unchanged. With EPOS4_HYDRO_BACKEND=gpu
// the step runs in libepos4gpu_hydro.so (built from gpu/ with -DEPOS4_GPU=HIP
// or CUDA), which is loaded with dlopen() at the first hydro step: EPOS4 does
// not link against it and needs no GPU software to build or to run on the CPU.
//
// Environment:
//   EPOS4_HYDRO_BACKEND    cpu (default) or gpu
//   EPOS4GPU_HYDRO_PLUGIN  path of libepos4gpu_hydro.so (default: found by
//                          the dynamic loader, e.g. via LD_LIBRARY_PATH)
//   EPOS4GPU_DEVICE        GPU index (default 0)
// If the GPU backend is requested and cannot be used, the job stops with a
// message: it never falls back silently.
//
// The fluid stays on the GPU between steps. The host copy (the Cell array of
// the fluid being evolved) is brought up to date only when it is read; ctrl.cpp
// calls gpuHydroSync() at those points: the getters used by the Fortran code,
// grid reduction, envar.

#pragma once

#include <vector>

class Hydro ;
class Fluid ;
class Cell ;

// host copy wanted: the fields read by the Fortran code (Q, pi, Pi,
// viscCorrCut), or every field of the Cell
enum GpuHydroSync { GPU_SYNC_READ = 1, GPU_SYNC_FULL = 2 } ;

// true if EPOS4_HYDRO_BACKEND=gpu; loads the plugin at the first call and
// exits if that fails
bool gpuHydroActive() ;
// the EoS3f table file and parameters EPOS4 uses (initeoshlle3f_)
void gpuHydroSetEoS(const char *filename, double B, double volex0, double delta0, double aaa, double bbb) ;
// one Hydro::performStep of h on the GPU (uploads h's fluid first if needed)
void gpuHydroStep(Hydro *h) ;
// makes the host copy of the evolved fluid current up to `level`;
// returns true if data was copied
bool gpuHydroSync(int level) ;
// Cell::getPrimVar(eos, tau, ...) of cell c of fluid f. The GPU computes the
// primitive variables of all cells of f at once, at the first call after the
// fluid changed, with the same transformPV as the step. Returns false where
// nb is undefined (getPrimVar then prints a diagnostic): the caller calls
// getPrimVar itself.
bool gpuHydroPrimVar(Fluid *f, Cell *c, double tau, double &e, double &p, double &nb, double &nq, double &ns,
                     double &vx, double &vy, double &vz) ;
// makestephlle_'s copy from the evolved small grid (on the GPU) to the large
// grid `large` on the host after a grid reduction: Qprev = Q, then Q, pi, Pi
// interpolated (on the GPU, as copySmallToLarge in ctrl.cpp does it)
void gpuHydroInterpolate(Fluid *large) ;
// the conserved variables of a fluid on the host changed (small-to-large copy)
void gpuHydroHostChanged() ;
// the evolved fluid was replaced or deleted (new grid, end of event): the next
// step uploads the fluid again
void gpuHydroForget() ;
// EPOS's energy check (eechk in src/KW/h.f) on the GPU: computes tmunu(4,3)
// and tmunu(4,4) of every cell of the large grid from the fluid on the device.
// False (nothing computed) if the device does not hold the current fluid.
bool gpuHydroEnergyCheck(Hydro *h, Fluid *large) ;
// the terms of cell c of the large grid, from the last gpuHydroEnergyCheck
void gpuHydroEnergyTerms(Fluid *large, Cell *c, float &t43, float &t44) ;
// TransferHlle (src/KW/h.f) on the GPU: gathers what it reads of the given
// cells of the large grid (getvalueshlle, getvisc10hlle, the EoS of PiEos 4
// and 5) from the fluid on the device. False (nothing gathered) if the device
// does not hold the current fluid, or if a cell has an undefined baryon
// density (getvalueshlle computes those on the CPU).
bool gpuHydroTransferGather(Hydro *h, Fluid *large, const std::vector<Cell*> &cells) ;
// the EPOS4GPU_HYDRO_TRANSFER_VALUES values of the j-th cell of the last gather
void gpuHydroTransferValues(long j, double *v) ;
// end of a hydro event: prints the time spent in the GPU backend
void gpuHydroEventSummary() ;

// Access to private members of the hydro classes (declared friend there).
struct GpuHydro ;
