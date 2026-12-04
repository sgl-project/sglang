// SPDX-License-Identifier: Apache-2.0
// CUDA-compatible spellings for the YuE2 decode kernels.
//
// The same .cu sources are built by nvcc (CUDA, e.g. GB10/sm120a) and hipcc
// (ROCm/gfx1151).  This header only supplies the names hipcc lacks; the kernel
// bodies stay in CUDA form.  AMD int8 instructions live in `amdgpu::`, the
// NVIDIA counterparts in `nvgpu::`, and `gpu::` aliases the active one.
//
// Adapted from flash-float-jit-kernels/jit_kernel/csrc/topk_indexer/strix_halo/
// hip_compat.cuh (Apache-2.0).
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#ifndef USE_ROCM
#define USE_ROCM 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

using cudaStream_t = hipStream_t;
using cudaError_t = hipError_t;

constexpr auto cudaSuccess = hipSuccess;

constexpr auto cudaFuncAttributeMaxDynamicSharedMemorySize =
    hipFuncAttributeMaxDynamicSharedMemorySize;
constexpr auto cudaDevAttrMultiProcessorCount =
    hipDeviceAttribute_t::hipDeviceAttributeMultiprocessorCount;

#define cudaGetErrorString(...) hipGetErrorString(__VA_ARGS__)
#define cudaGetLastError(...) hipGetLastError(__VA_ARGS__)
#define cudaDeviceSynchronize(...) hipDeviceSynchronize(__VA_ARGS__)
#define cudaGetDevice(...) hipGetDevice(__VA_ARGS__)
#define cudaSetDevice(...) hipSetDevice(__VA_ARGS__)
#define cudaDeviceGetAttribute(...) hipDeviceGetAttribute(__VA_ARGS__)

// CUDA accepts the kernel symbol directly; HIP wants const void*.
template <typename Func>
inline hipError_t cudaFuncSetAttribute(Func* func, hipFuncAttribute attr, int value) {
  return ::hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

// torch's hipify pass rewrites cudaFuncSetAttribute -> hipFuncSetAttribute
// before compilation; keep an exact-match overload for kernel symbols.
template <typename Func>
inline hipError_t hipFuncSetAttribute(Func* func, hipFuncAttribute attr, int value) {
  return ::hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

// CUDA bf16 spelling used by the kernels.
using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

// CUDA warp shuffle spelling; HIP exposes the unsuffixed intrinsic.
#ifndef __shfl_down_sync
#define __shfl_down_sync(mask, value, delta, width) __shfl_down(value, delta, width)
#endif

#else

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#endif  // __HIP_PLATFORM_AMD__

namespace amdgpu {

#if defined(__HIP_PLATFORM_AMD__)

// AMD mixed-sign dot product: four int8 pairs per instruction.
__device__ __forceinline__ int32_t dp4a(char4 a, char4 b, int32_t c) {
  return amd_mixed_dot(a, b, c, false);
}

#endif  // __HIP_PLATFORM_AMD__

}  // namespace amdgpu

namespace nvgpu {

#if !defined(__HIP_PLATFORM_AMD__)

// NVIDIA int8 dot product: four int8 pairs per instruction.
__device__ __forceinline__ int32_t dp4a(char4 a, char4 b, int32_t c) {
  return __dp4a(*reinterpret_cast<const int*>(&a),
                *reinterpret_cast<const int*>(&b), c);
}

#endif  // !__HIP_PLATFORM_AMD__

}  // namespace nvgpu

#if defined(__HIP_PLATFORM_AMD__)
namespace gpu = amdgpu;
#else
namespace gpu = nvgpu;
#endif
