// SPDX-License-Identifier: Apache-2.0
// Host-mapped POSIX shared-memory small-message all-reduce fallback for
// single-node non-P2P / non-XGMI multi-GPU topologies (ROCm HIP & NVIDIA CUDA).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/string.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

#ifdef USE_ROCM
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define SGL_SHM_STREAM_T hipStream_t
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define SGL_SHM_STREAM_T cudaStream_t
#endif

namespace sglang {
namespace host_shm_all_reduce {

constexpr int kMaxRanks = 8;
constexpr int kNumSlots = 4;
constexpr int kSmallMaxBytes = 16384;   // <= 16 KB: grid=1 (min latency)
constexpr int kLargeMaxBytes = 262144;  // <= 256 KB: grid=8 (PCIe throughput)
constexpr int kLargeGrid = 8;
constexpr int kThreadsPerBlock = 256;

struct alignas(64) CacheAlignedFlag {
  uint32_t val;
  char pad[60];
};

struct alignas(64) ShmControlHeader {
  CacheAlignedFlag small_flags[kNumSlots][kMaxRanks];
  CacheAlignedFlag large_flags[kNumSlots][kLargeGrid][kMaxRanks];
};

// Cross-platform 128-bit vector type (ext_vector_type on HIP, uint4 on NVCC).
#ifdef USE_ROCM
typedef unsigned int vec4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ vec4_t make_vec4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return vec4_t{a, b, c, d};
}
__device__ __forceinline__ uint32_t vec4_get(vec4_t v, int i) {
  return v[i];
}
__device__ __forceinline__ vec4_t sys_load_vec4(const vec4_t* ptr) {
  return __builtin_nontemporal_load(ptr);
}
__device__ __forceinline__ void sys_store_vec4(vec4_t v, vec4_t* ptr) {
  __builtin_nontemporal_store(v, ptr);
}
__device__ __forceinline__ uint16_t sys_load_u16(const uint16_t* ptr) {
  return __builtin_nontemporal_load(ptr);
}
__device__ __forceinline__ void sys_store_u16(uint16_t v, uint16_t* ptr) {
  __builtin_nontemporal_store(v, ptr);
}
__device__ __forceinline__ uint32_t sys_load_u32(const uint32_t* ptr) {
  return __builtin_nontemporal_load(ptr);
}
__device__ __forceinline__ void sys_store_u32(uint32_t v, uint32_t* ptr) {
  __builtin_nontemporal_store(v, ptr);
}
__device__ __forceinline__ void sys_atomic_store_release(uint32_t* ptr, uint32_t val) {
  __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t sys_atomic_load_acquire(uint32_t* ptr) {
  return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
#else
using vec4_t = uint4;

__device__ __forceinline__ vec4_t make_vec4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return make_uint4(a, b, c, d);
}
__device__ __forceinline__ uint32_t vec4_get(vec4_t v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}
__device__ __forceinline__ vec4_t sys_load_vec4(const vec4_t* ptr) {
  uint4 out;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
}
__device__ __forceinline__ void sys_store_vec4(vec4_t v, vec4_t* ptr) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint16_t sys_load_u16(const uint16_t* ptr) {
  return *reinterpret_cast<const volatile uint16_t*>(ptr);
}
__device__ __forceinline__ void sys_store_u16(uint16_t v, uint16_t* ptr) {
  *reinterpret_cast<volatile uint16_t*>(ptr) = v;
}
__device__ __forceinline__ uint32_t sys_load_u32(const uint32_t* ptr) {
  return *reinterpret_cast<const volatile uint32_t*>(ptr);
}
__device__ __forceinline__ void sys_store_u32(uint32_t v, uint32_t* ptr) {
  *reinterpret_cast<volatile uint32_t*>(ptr) = v;
}
__device__ __forceinline__ void sys_atomic_store_release(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}
__device__ __forceinline__ uint32_t sys_atomic_load_acquire(uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
#else
  uint32_t val = *reinterpret_cast<const volatile uint32_t*>(ptr);
  __threadfence_system();
  return val;
#endif
}
#endif

// DTYPE_TAG: 0 = FP32, 1 = BF16, 2 = FP16
template <int DTYPE_TAG>
__device__ __forceinline__ void unpack_vec4_to_f32(vec4_t v, float out[8]) {
  if constexpr (DTYPE_TAG == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = __uint_as_float(vec4_get(v, i));
    }
  } else if constexpr (DTYPE_TAG == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t u = vec4_get(v, i);
      out[2 * i + 0] = __uint_as_float(u << 16);
      out[2 * i + 1] = __uint_as_float(u & 0xFFFF0000u);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t u = vec4_get(v, i);
      float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
      out[2 * i + 0] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
}

template <int DTYPE_TAG>
__device__ __forceinline__ vec4_t pack_f32_to_vec4(const float in[8]) {
  uint32_t lanes[4];
  if constexpr (DTYPE_TAG == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lanes[i] = __float_as_uint(in[i]);
    }
  } else if constexpr (DTYPE_TAG == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t u0 = __float_as_uint(in[2 * i + 0]);
      uint32_t u1 = __float_as_uint(in[2 * i + 1]);
      uint16_t h0 = static_cast<uint16_t>((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16);
      uint16_t h1 = static_cast<uint16_t>((u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
      lanes[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __half h0 = __float2half(in[2 * i + 0]);
      __half h1 = __float2half(in[2 * i + 1]);
      uint16_t u0 = *reinterpret_cast<const uint16_t*>(&h0);
      uint16_t u1 = *reinterpret_cast<const uint16_t*>(&h1);
      lanes[i] = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
    }
  }
  return make_vec4(lanes[0], lanes[1], lanes[2], lanes[3]);
}

template <int DTYPE_TAG>
__device__ __forceinline__ float load_elem_f32(const void* base, int idx, bool is_sys) {
  if constexpr (DTYPE_TAG == 0) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(base) + idx;
    return __uint_as_float(is_sys ? sys_load_u32(p) : *p);
  } else if constexpr (DTYPE_TAG == 1) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + idx;
    uint16_t u = is_sys ? sys_load_u16(p) : *p;
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
  } else {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + idx;
    uint16_t u = is_sys ? sys_load_u16(p) : *p;
    return __half2float(*reinterpret_cast<const __half*>(&u));
  }
}

template <int DTYPE_TAG>
__device__ __forceinline__ void store_elem_f32(void* base, int idx, float val) {
  if constexpr (DTYPE_TAG == 0) {
    reinterpret_cast<float*>(base)[idx] = val;
  } else if constexpr (DTYPE_TAG == 1) {
    uint32_t u = __float_as_uint(val);
    reinterpret_cast<uint16_t*>(base)[idx] =
        static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  } else {
    __half h = __float2half(val);
    reinterpret_cast<uint16_t*>(base)[idx] = *reinterpret_cast<const uint16_t*>(&h);
  }
}

// 4-slot ring buffer + canonical rank-order FP32 accumulation (bitwise identical
// across ranks) + GPU-side self-incrementing step counters (CUDA/HIP Graph safe).
template <int DTYPE_TAG, int WORLD_SIZE, bool IS_LARGE>
__global__ void host_shm_allreduce_kernel(
    const void* __restrict__ in_ptr,
    void* __restrict__ out_ptr,
    ShmControlHeader* __restrict__ ctrl,
    char* __restrict__ bank_data_base,
    uint32_t* __restrict__ dev_steps,
    int n_elems,
    int bank_stride_bytes,
    int my_rank) {
  constexpr int ELEMS_PER_VEC = (DTYPE_TAG == 0) ? 4 : 8;
  const int bid = IS_LARGE ? blockIdx.x : 0;
  const int nblks = IS_LARGE ? kLargeGrid : 1;
  const int tid = threadIdx.x;

  __shared__ uint32_t s_step;
  if (tid == 0) {
    uint32_t nxt = dev_steps[bid] + 1u;
    dev_steps[bid] = nxt;
    s_step = nxt;
  }
  __syncthreads();

  const uint32_t step = s_step;
  const int slot = static_cast<int>(step & (kNumSlots - 1));

  const size_t slot_stride = static_cast<size_t>(WORLD_SIZE) * bank_stride_bytes;
  char* slot_base = bank_data_base + static_cast<size_t>(slot) * slot_stride;
  char* my_slot = slot_base + static_cast<size_t>(my_rank) * bank_stride_bytes;

  const int n_vec = n_elems / ELEMS_PER_VEC;
  const int tail_start = n_vec * ELEMS_PER_VEC;
  const int vec_per_blk = (n_vec + nblks - 1) / nblks;
  const int v_start = bid * vec_per_blk;
  const int v_end = (v_start + vec_per_blk < n_vec) ? (v_start + vec_per_blk) : n_vec;

  const auto* in_vec = reinterpret_cast<const vec4_t*>(in_ptr);
  auto* out_vec = reinterpret_cast<vec4_t*>(out_ptr);
  auto* my_vec = reinterpret_cast<vec4_t*>(my_slot);

  for (int i = v_start + tid; i < v_end; i += kThreadsPerBlock) {
    sys_store_vec4(in_vec[i], my_vec + i);
  }
  if (bid == 0 && tail_start + tid < n_elems) {
    int idx = tail_start + tid;
    if constexpr (DTYPE_TAG == 0) {
      sys_store_u32(reinterpret_cast<const uint32_t*>(in_ptr)[idx],
                    reinterpret_cast<uint32_t*>(my_slot) + idx);
    } else {
      sys_store_u16(reinterpret_cast<const uint16_t*>(in_ptr)[idx],
                    reinterpret_cast<uint16_t*>(my_slot) + idx);
    }
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
    CacheAlignedFlag* flag_row =
        IS_LARGE ? ctrl->large_flags[slot][bid] : ctrl->small_flags[slot];
    sys_atomic_store_release(&flag_row[my_rank].val, step);
#pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
      if (r == my_rank) continue;
      uint64_t spins = 0;
      while (sys_atomic_load_acquire(&flag_row[r].val) < step) {
        if (++spins > 20000000ULL) break;
      }
    }
  }
  __syncthreads();

  for (int i = v_start + tid; i < v_end; i += kThreadsPerBlock) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
      vec4_t rv = (r == my_rank)
                      ? in_vec[i]
                      : sys_load_vec4(
                            reinterpret_cast<const vec4_t*>(
                                slot_base + static_cast<size_t>(r) * bank_stride_bytes) +
                            i);
      float tmp[8];
      unpack_vec4_to_f32<DTYPE_TAG>(rv, tmp);
#pragma unroll
      for (int j = 0; j < ELEMS_PER_VEC; ++j) acc[j] += tmp[j];
    }
    out_vec[i] = pack_f32_to_vec4<DTYPE_TAG>(acc);
  }

  if (bid == 0 && tail_start + tid < n_elems) {
    int idx = tail_start + tid;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
      if (r == my_rank) {
        acc += load_elem_f32<DTYPE_TAG>(in_ptr, idx, false);
      } else {
        acc += load_elem_f32<DTYPE_TAG>(
            slot_base + static_cast<size_t>(r) * bank_stride_bytes, idx, true);
      }
    }
    store_elem_f32<DTYPE_TAG>(out_ptr, idx, acc);
  }
}

struct HostShmARState {
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  uint32_t* dev_steps_small = nullptr;
  uint32_t* dev_steps_large = nullptr;
  size_t total_bytes = 0;
  size_t small_offset = 0;
  size_t large_offset = 0;
  int world_size = 0;
  int rank = 0;
  int device_index = 0;
};

static inline size_t compute_shm_total_bytes(int world_size, size_t& small_off, size_t& large_off) {
  small_off = ((sizeof(ShmControlHeader) + 63) / 64) * 64;
  size_t small_sz = static_cast<size_t>(kNumSlots) * world_size * kSmallMaxBytes;
  large_off = ((small_off + small_sz + 63) / 64) * 64;
  size_t large_sz = static_cast<size_t>(kNumSlots) * world_size * kLargeMaxBytes;
  return ((large_off + large_sz + 4095) / 4096) * 4096;
}

template <int DTYPE_TAG, int WORLD_SIZE>
static inline void dispatch_bank(
    HostShmARState* st,
    const void* in_p,
    void* out_p,
    int n_elems,
    size_t nbytes,
    SGL_SHM_STREAM_T stream) {
  auto* ctrl = reinterpret_cast<ShmControlHeader*>(st->dev_ptr);
  if (nbytes <= kSmallMaxBytes) {
    char* data_base = reinterpret_cast<char*>(st->dev_ptr) + st->small_offset;
    host_shm_allreduce_kernel<DTYPE_TAG, WORLD_SIZE, false>
        <<<1, kThreadsPerBlock, 0, stream>>>(
            in_p, out_p, ctrl, data_base, st->dev_steps_small, n_elems, kSmallMaxBytes, st->rank);
  } else {
    char* data_base = reinterpret_cast<char*>(st->dev_ptr) + st->large_offset;
    host_shm_allreduce_kernel<DTYPE_TAG, WORLD_SIZE, true>
        <<<kLargeGrid, kThreadsPerBlock, 0, stream>>>(
            in_p, out_p, ctrl, data_base, st->dev_steps_large, n_elems, kLargeMaxBytes, st->rank);
  }
}

struct HostShmAllReduce {
  static int64_t init(tvm::ffi::String shm_name_ffi, int64_t rank, int64_t world_size, bool create) {
    using namespace host;
    RuntimeCheck(world_size == 2 || world_size == 4 || world_size == 8,
                 "host_shm_all_reduce supports world_size in {2, 4, 8}");
    RuntimeCheck(0 <= rank && rank < world_size, "invalid rank");

    std::string shm_name(shm_name_ffi);
    size_t small_off = 0, large_off = 0;
    size_t total_bytes = compute_shm_total_bytes(static_cast<int>(world_size), small_off, large_off);

    int flags = O_RDWR | (create ? O_CREAT : 0);
    int fd = shm_open(shm_name.c_str(), flags, 0666);
    RuntimeCheck(fd >= 0, "shm_open failed");
    if (create) {
      if (ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
        close(fd);
        shm_unlink(shm_name.c_str());
        RuntimeCheck(false, "ftruncate failed");
      }
    }
    void* ptr = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    RuntimeCheck(ptr != MAP_FAILED, "mmap failed");

    if (create) {
      std::memset(ptr, 0, total_bytes);
    } else {
      volatile char* p = reinterpret_cast<volatile char*>(ptr);
      char sink = 0;
      for (size_t off = 0; off < total_bytes; off += 4096) sink ^= p[off];
      (void)sink;
    }

    void* dev_ptr = nullptr;
    int cur_dev = 0;
    uint32_t *ds_s = nullptr, *ds_l = nullptr;
#ifdef USE_ROCM
    hipError_t err = hipHostRegister(ptr, total_bytes, hipHostRegisterMapped | hipHostRegisterPortable);
    if (err != hipSuccess) err = hipHostRegister(ptr, total_bytes, hipHostRegisterMapped);
    if (err != hipSuccess) { munmap(ptr, total_bytes); RuntimeCheck(false, "hipHostRegister failed"); }
    err = hipHostGetDevicePointer(&dev_ptr, ptr, 0);
    if (err != hipSuccess) { hipHostUnregister(ptr); munmap(ptr, total_bytes); RuntimeCheck(false, "hipHostGetDevicePointer failed"); }
    hipGetDevice(&cur_dev);
    err = hipMalloc(&ds_s, sizeof(uint32_t));
    if (err == hipSuccess) err = hipMalloc(&ds_l, kLargeGrid * sizeof(uint32_t));
    if (err != hipSuccess) {
      if (ds_s) hipFree(ds_s);
      if (ds_l) hipFree(ds_l);
      hipHostUnregister(ptr); munmap(ptr, total_bytes);
      RuntimeCheck(false, "hipMalloc dev_steps failed");
    }
    hipMemset(ds_s, 0, sizeof(uint32_t));
    hipMemset(ds_l, 0, kLargeGrid * sizeof(uint32_t));
#else
    cudaError_t err = cudaHostRegister(ptr, total_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (err != cudaSuccess) err = cudaHostRegister(ptr, total_bytes, cudaHostRegisterMapped);
    if (err != cudaSuccess) { munmap(ptr, total_bytes); RuntimeCheck(false, "cudaHostRegister failed"); }
    err = cudaHostGetDevicePointer(&dev_ptr, ptr, 0);
    if (err != cudaSuccess) { cudaHostUnregister(ptr); munmap(ptr, total_bytes); RuntimeCheck(false, "cudaHostGetDevicePointer failed"); }
    cudaGetDevice(&cur_dev);
    err = cudaMalloc(&ds_s, sizeof(uint32_t));
    if (err == cudaSuccess) err = cudaMalloc(&ds_l, kLargeGrid * sizeof(uint32_t));
    if (err != cudaSuccess) {
      if (ds_s) cudaFree(ds_s);
      if (ds_l) cudaFree(ds_l);
      cudaHostUnregister(ptr); munmap(ptr, total_bytes);
      RuntimeCheck(false, "cudaMalloc dev_steps failed");
    }
    cudaMemset(ds_s, 0, sizeof(uint32_t));
    cudaMemset(ds_l, 0, kLargeGrid * sizeof(uint32_t));
#endif

    auto* st = new HostShmARState();
    st->host_ptr = ptr;
    st->dev_ptr = dev_ptr;
    st->dev_steps_small = ds_s;
    st->dev_steps_large = ds_l;
    st->total_bytes = total_bytes;
    st->small_offset = small_off;
    st->large_offset = large_off;
    st->world_size = static_cast<int>(world_size);
    st->rank = static_cast<int>(rank);
    st->device_index = cur_dev;
    return reinterpret_cast<int64_t>(st);
  }

  static void unlink(tvm::ffi::String shm_name_ffi) {
    std::string shm_name(shm_name_ffi);
    shm_unlink(shm_name.c_str());
  }

  static void destroy(int64_t handle) {
    auto* st = reinterpret_cast<HostShmARState*>(handle);
    if (!st) return;
#ifdef USE_ROCM
    int prev = 0;
    hipGetDevice(&prev);
    hipSetDevice(st->device_index);
    if (st->dev_steps_small) hipFree(st->dev_steps_small);
    if (st->dev_steps_large) hipFree(st->dev_steps_large);
    if (st->host_ptr) { hipHostUnregister(st->host_ptr); munmap(st->host_ptr, st->total_bytes); }
    hipSetDevice(prev);
#else
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(st->device_index);
    if (st->dev_steps_small) cudaFree(st->dev_steps_small);
    if (st->dev_steps_large) cudaFree(st->dev_steps_large);
    if (st->host_ptr) { cudaHostUnregister(st->host_ptr); munmap(st->host_ptr, st->total_bytes); }
    cudaSetDevice(prev);
#endif
    delete st;
  }

  static void all_reduce(int64_t handle, const tvm::ffi::TensorView inp, const tvm::ffi::TensorView out) {
    using namespace host;
    auto* st = reinterpret_cast<HostShmARState*>(handle);
    RuntimeCheck(st != nullptr, "null host_shm_all_reduce handle");

    auto N = SymbolicSize{"num_elements"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N}).with_device(device).verify(inp).verify(out);

    const DLDataType dt = inp.dtype();
    const DLDataType dt_out = out.dtype();
    RuntimeCheck(dt.code == dt_out.code && dt.bits == dt_out.bits && dt.lanes == dt_out.lanes,
                 "inp and out must have the same dtype");

    int dtag = -1;
    size_t elem_bytes = 0;
    if (dt.code == kDLFloat && dt.bits == 32) {
      dtag = 0; elem_bytes = 4;
    } else if (dt.code == kDLBfloat && dt.bits == 16) {
      dtag = 1; elem_bytes = 2;
    } else if (dt.code == kDLFloat && dt.bits == 16) {
      dtag = 2; elem_bytes = 2;
    } else {
      RuntimeCheck(false, "host_shm_all_reduce supports float32, bfloat16, and float16 only");
    }

    const int64_t n = N.unwrap();
    const size_t nbytes = static_cast<size_t>(n) * elem_bytes;
    RuntimeCheck(nbytes <= kLargeMaxBytes, "tensor exceeds host_shm_all_reduce max size (256 KB)");
    if (nbytes == 0) return;

    const auto stream = static_cast<SGL_SHM_STREAM_T>(LaunchKernel::resolve_device(device.unwrap()));
    const void* in_p = inp.data_ptr();
    void* out_p = out.data_ptr();
    const int n_elems = static_cast<int>(n);

#define SGL_HOST_SHM_DISP(DT, WS)                                     \
  if (dtag == DT && st->world_size == WS) {                           \
    dispatch_bank<DT, WS>(st, in_p, out_p, n_elems, nbytes, stream);  \
    return;                                                           \
  }
    SGL_HOST_SHM_DISP(0, 2)
    SGL_HOST_SHM_DISP(1, 2)
    SGL_HOST_SHM_DISP(2, 2)
    SGL_HOST_SHM_DISP(0, 4)
    SGL_HOST_SHM_DISP(1, 4)
    SGL_HOST_SHM_DISP(2, 4)
    SGL_HOST_SHM_DISP(0, 8)
    SGL_HOST_SHM_DISP(1, 8)
    SGL_HOST_SHM_DISP(2, 8)
#undef SGL_HOST_SHM_DISP
    RuntimeCheck(false, "unsupported world_size");
  }

  static int64_t max_size() {
    return static_cast<int64_t>(kLargeMaxBytes);
  }
};

}  // namespace host_shm_all_reduce
}  // namespace sglang
