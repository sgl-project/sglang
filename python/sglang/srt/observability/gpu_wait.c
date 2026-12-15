// LD_PRELOAD library: per host thread, the time blocked in CUDA calls that can wait for the
// device. sglang_gpu_wait_ns() returns the calling thread's total.
//
// A synchronize counts in full. A D2H or D2D copy, cudaMemset, cudaFree or cudaFreeHost counts
// only when it lasts >= MIN_WAIT_NS: an asynchronous one returns well under it. An H2D copy never
// counts: a long one is mostly host staging of pageable memory, and a stream wait before the
// staging cannot be told apart from it. Nested calls count once.
//
// Driver calls are seen only from callers that bind libcuda through the dynamic linker, not from
// those that dlsym it on their own handle (libcudart, ctypes).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

typedef int cudaError_t;
typedef void *cudaEvent_t;
typedef void *cudaStream_t;
typedef int CUresult;
typedef void *CUstream;
typedef void *CUevent;
typedef unsigned long long CUdeviceptr;

#define MIN_WAIT_NS 20000
#define CUDA_MEMCPY_HOST_TO_DEVICE 1
#define COUNT_ALWAYS 1
#define COUNT_IF_LONG (waited >= MIN_WAIT_NS)
#define COUNT_IF_LONG_UNLESS_H2D (k != CUDA_MEMCPY_HOST_TO_DEVICE && COUNT_IF_LONG)

static __thread uint64_t t_wait_ns = 0;
static __thread int t_depth = 0;

uint64_t sglang_gpu_wait_ns(void) { return t_wait_ns; }

static inline uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// COUNTS is evaluated after the call and may use `waited` and the parameters (`k`, the copy
// kind). A missing real function returns 999 (cudaErrorUnknown, CUDA_ERROR_UNKNOWN). The cached
// pointer is atomic because threads may make their first call at once.
#define WRAP(COUNTS, RET, NAME, PARAMS, ARGS)                       \
  RET NAME PARAMS {                                                 \
    static RET(*cached) PARAMS = 0;                                 \
    RET(*real) PARAMS = __atomic_load_n(&cached, __ATOMIC_ACQUIRE); \
    if (!real) {                                                    \
      real = (RET(*) PARAMS)dlsym(RTLD_NEXT, #NAME);                \
      if (!real) return (RET)999;                                   \
      __atomic_store_n(&cached, real, __ATOMIC_RELEASE);            \
    }                                                               \
    uint64_t t0 = now_ns();                                         \
    t_depth++;                                                      \
    RET r = real ARGS;                                              \
    t_depth--;                                                      \
    uint64_t waited = now_ns() - t0;                                \
    if (t_depth == 0 && (COUNTS)) t_wait_ns += waited;              \
    return r;                                                       \
  }

WRAP(COUNT_ALWAYS, cudaError_t, cudaEventSynchronize, (cudaEvent_t e), (e))
WRAP(COUNT_ALWAYS, cudaError_t, cudaStreamSynchronize, (cudaStream_t s), (s))
WRAP(COUNT_ALWAYS, cudaError_t, cudaDeviceSynchronize, (void), ())
WRAP(COUNT_IF_LONG_UNLESS_H2D, cudaError_t, cudaMemcpy, (void *d, const void *s, size_t n, int k),
     (d, s, n, k))
WRAP(COUNT_IF_LONG_UNLESS_H2D, cudaError_t, cudaMemcpyAsync,
     (void *d, const void *s, size_t n, int k, cudaStream_t st), (d, s, n, k, st))
WRAP(COUNT_IF_LONG_UNLESS_H2D, cudaError_t, cudaMemcpy2D,
     (void *d, size_t dp, const void *s, size_t sp, size_t w, size_t h, int k), (d, dp, s, sp, w, h, k))
WRAP(COUNT_IF_LONG_UNLESS_H2D, cudaError_t, cudaMemcpy2DAsync,
     (void *d, size_t dp, const void *s, size_t sp, size_t w, size_t h, int k, cudaStream_t st),
     (d, dp, s, sp, w, h, k, st))
WRAP(COUNT_IF_LONG, cudaError_t, cudaMemset, (void *d, int v, size_t n), (d, v, n))
WRAP(COUNT_IF_LONG, cudaError_t, cudaFree, (void *p), (p))
WRAP(COUNT_IF_LONG, cudaError_t, cudaFreeHost, (void *p), (p))

WRAP(COUNT_ALWAYS, CUresult, cuCtxSynchronize, (void), ())
WRAP(COUNT_ALWAYS, CUresult, cuStreamSynchronize, (CUstream s), (s))
WRAP(COUNT_ALWAYS, CUresult, cuEventSynchronize, (CUevent e), (e))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoH, (void *d, CUdeviceptr s, size_t n), (d, s, n))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoH_v2, (void *d, CUdeviceptr s, size_t n), (d, s, n))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoD, (CUdeviceptr d, CUdeviceptr s, size_t n), (d, s, n))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoD_v2, (CUdeviceptr d, CUdeviceptr s, size_t n), (d, s, n))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoHAsync, (void *d, CUdeviceptr s, size_t n, CUstream st), (d, s, n, st))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoHAsync_v2, (void *d, CUdeviceptr s, size_t n, CUstream st),
     (d, s, n, st))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoDAsync, (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st),
     (d, s, n, st))
WRAP(COUNT_IF_LONG, CUresult, cuMemcpyDtoDAsync_v2, (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st),
     (d, s, n, st))
