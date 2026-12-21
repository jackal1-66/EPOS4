// Function-space qualifiers shared by the host and the device builds.
//
// Code marked EPOS4GPU_HD is compiled twice: by the host compiler for the
// CPU backend and the unit tests, and by hipcc/nvcc for the GPU kernels. Both
// builds must use -ffp-contract=off so that a*b+c is never fused into an FMA:
// the vHLLE code being ported runs on x86-64 without FMA, and bit-exact
// agreement depends on every multiply and add being rounded separately.
#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)
#define EPOS4GPU_HD __host__ __device__
#define EPOS4GPU_DEVICE_COMPILER 1
#else
#define EPOS4GPU_HD
#define EPOS4GPU_DEVICE_COMPILER 0
#endif

#define EPOS4GPU_HDI EPOS4GPU_HD inline
