## GPU hydro plugin: libepos4gpu_hydro.so, which EPOS4 loads at run time with
## EPOS4_HYDRO_BACKEND=gpu (srcext/YK/gpuhydro.cpp). Built from the top-level
## CMakeLists.txt with -DEPOS4_GPU=HIP or CUDA, as a project of its own so that
## its compiler flags stay its own.
##
## Results are bit-identical to the CPU hydro only without FMA contraction and
## fast-math, in host and device code.
cmake_minimum_required(VERSION 3.24)
project(epos4gpu LANGUAGES CXX)

set(EPOS4GPU_GPU "HIP" CACHE STRING "GPU backend: HIP or CUDA")
set_property(CACHE EPOS4GPU_GPU PROPERTY STRINGS HIP CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# kernel launch bound (threads per block) and, on AMD, minimum waves per SIMD
set(_defs EPOS4GPU_BLOCK=128 EPOS4GPU_SOA=1 EPOS4GPU_MIN_WAVES=3)

add_library(epos4gpu_eos STATIC src/hydro/eos_table.cpp)
target_include_directories(epos4gpu_eos PUBLIC src)
target_compile_options(epos4gpu_eos PRIVATE -ffp-contract=off -fno-fast-math -Wall -Wextra)

if(EPOS4GPU_GPU STREQUAL "HIP")
  if(NOT CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906)
  endif()
  enable_language(HIP)
  set_source_files_properties(src/hydro/step_gpu.cu PROPERTIES LANGUAGE HIP)
  add_library(epos4gpu_gpu STATIC src/hydro/step_gpu.cu)
  target_compile_options(epos4gpu_gpu PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off -fno-fast-math>)
  set_target_properties(epos4gpu_gpu PROPERTIES HIP_STANDARD 17)
  # the HIP runtime of the toolchain in use; its directory goes into the
  # plugin's runpath, so that it need not be on LD_LIBRARY_PATH
  get_filename_component(_hipbin ${CMAKE_HIP_COMPILER} REALPATH)
  get_filename_component(_hipbin ${_hipbin} DIRECTORY)
  find_library(EPOS4GPU_AMDHIP amdhip64 HINTS ${_hipbin}/../lib ${_hipbin}/../../lib ${_hipbin}/../../../lib REQUIRED)
  get_filename_component(_hiplib ${EPOS4GPU_AMDHIP} DIRECTORY)
  list(APPEND CMAKE_BUILD_RPATH ${_hiplib})
  list(APPEND CMAKE_INSTALL_RPATH ${_hiplib})
elseif(EPOS4GPU_GPU STREQUAL "CUDA")
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70)
  endif()
  enable_language(CUDA)
  add_library(epos4gpu_gpu STATIC src/hydro/step_gpu.cu)
  # --fmad=false is nvcc's spelling of "no FMA contraction"
  target_compile_options(epos4gpu_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  set_target_properties(epos4gpu_gpu PROPERTIES CUDA_STANDARD 17)
else()
  message(FATAL_ERROR "EPOS4GPU_GPU must be HIP or CUDA")
endif()
target_compile_definitions(epos4gpu_gpu PRIVATE ${_defs})
target_link_libraries(epos4gpu_gpu PUBLIC epos4gpu_eos)

add_library(epos4gpu_hydro SHARED src/plugin/hydro_plugin.cpp)
target_include_directories(epos4gpu_hydro PUBLIC include)
target_link_libraries(epos4gpu_hydro PRIVATE epos4gpu_gpu)
# export only the entry point; keep the HIP/CUDA runtime a private dependency
set_target_properties(epos4gpu_hydro PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
                      LINKER_LANGUAGE ${EPOS4GPU_GPU})
target_link_options(epos4gpu_hydro PRIVATE -Wl,--exclude-libs,ALL -Wl,--no-undefined)
install(TARGETS epos4gpu_hydro LIBRARY DESTINATION lib)
