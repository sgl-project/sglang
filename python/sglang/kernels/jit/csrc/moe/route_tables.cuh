#pragma once  // Route tables for routed experts at decode sizes: routes of one expert ranked in ascending route order.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
namespace sglang {
using tvm::ffi::TensorView;
using TV = TensorView;
// Build the expert-sorted route metadata.
__global__ void decode_route_tables(
    const int* input,
    const int* map,
    int* local,
    int* sorted,
    int* experts,
    int* total,
    int* workspace,
    int nroutes,
    int nglobal,
    int nlocal,
    int bm,
    int nw,
    const bf16_t* x,
    const bf16_t* w,
    bf16_t* y,
    int m,
    int h,
    float eps) {
  if (blockIdx.x < m) {
    int t = threadIdx.x;
    __shared__ float sums[4];
    struct alignas(8) V4 {
      bf16_t v[4];
    };
    const V4* xr = reinterpret_cast<const V4*>(x + blockIdx.x * h);
    const V4* wr = reinterpret_cast<const V4*>(w);
    V4* yr = reinterpret_cast<V4*>(y + blockIdx.x * h);
    float sum = 0;
    if (t < 128) {
      for (int j = t; j < h / 4; j += 128) {
        V4 v = xr[j];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float z = __bfloat162float(v.v[i]);
          sum = fmaf(z, z, sum);
        }
      }
#pragma unroll
      for (int d = 16; d > 0; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
      if ((t & 31) == 0) sums[t / 32] = sum;
    }
    __syncthreads();
    if (t < 32) {
      float z = t < 4 ? sums[t] : 0;
#pragma unroll
      for (int d = 2; d > 0; d /= 2)
        z += __shfl_down_sync(0xffffffff, z, d);
      if (t == 0) sums[0] = rsqrtf(z / float(h) + eps);
    }
    __syncthreads();
    if (t < 128)
      for (int j = t; j < h / 4; j += 128) {
        V4 v = xr[j], weight = wr[j], out;
#pragma unroll
        for (int i = 0; i < 4; i++)
          out.v[i] = __float2bfloat16_rn((__bfloat162float(v.v[i]) * sums[0]) * __bfloat162float(weight.v[i]));
        yr[j] = out;
      }
    return;
  }
  __shared__ int count[64];
  __shared__ int start[64];
  __shared__ int used;

  __shared__ unsigned short ahead[64 * 32];
  int t = threadIdx.x;
  if (t < 64) count[t] = 0;
  for (int j = t; j < 64 * 32; j += 256)
    ahead[j] = 0;
  for (int j = t; j < nw; j += 256)
    workspace[j] = 0;
  __syncthreads();
  int route_local[8];
#pragma unroll
  for (int it = 0; it < 8; it++) {
    int r = t + 256 * it, e = -1;
    if (r < nroutes) {
      int g = input[r];
      if (g >= 0 && g < nglobal) e = map[g];
      local[r] = e;
    }
    route_local[it] = e;
    unsigned peers = __match_any_sync(0xffffffff, e);
    int leader = __ffs(peers) - 1;
    if (e >= 0 && (t % 32) == leader) {
      atomicAdd(count + e, __popc(peers));
      ahead[(it * 8 + t / 32) * 32 + e] = __popc(peers);
    }
  }
  __syncthreads();
  if (t < 32) {
    const int segments = min(64, (nroutes + 31) / 32);
    unsigned short before = 0;
    for (int s = 0; s < segments; s++) {
      const unsigned short n = ahead[s * 32 + t];
      ahead[s * 32 + t] = before;
      before += n;
    }
  }

  if (t < 32) {
    int n = t < nlocal ? count[t] : 0, p = (n + bm - 1) / bm * bm, end = p;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
      int v = __shfl_up_sync(0xffffffff, end, delta);
      if (t >= delta) end += v;
    }
    start[t] = end - p;
    for (int j = (end - p) / bm; j < end / bm; j++) {
      experts[j] = t;
      total[2 + j] = min(n - (j - (end - p) / bm) * bm, bm);
    }
    int maximum = __reduce_max_sync(0xffffffff, min(n, bm)),
        dense = __reduce_add_sync(0xffffffff, n / bm + int(n % bm > 16));
    int tiles = __reduce_add_sync(0xffffffff, p / bm),
        dense_call = (bm > 16 && dense * 2 >= tiles && tiles > 0) ? 65536 : 0;
    if (t == 31) {
      used = end;
      total[0] = end;
      total[1] = maximum | dense_call;
    }
  }
  __syncthreads();
  for (int j = t; j < used; j += 256)
    sorted[j] = nroutes;
  __syncthreads();
#pragma unroll
  for (int it = 0; it < 8; it++) {
    int e = route_local[it];
    unsigned peers = __match_any_sync(0xffffffff, e), below = (1u << (t % 32)) - 1;
    if (e >= 0) sorted[start[e] + ahead[(it * 8 + t / 32) * 32 + e] + __popc(peers & below)] = t + 256 * it;
  }
}
void prepare_route_tables(
    TV input,
    TV map,
    TV local,
    TV sorted,
    TV experts,
    TV total,
    TV workspace,
    int nlocal,
    int bm,
    TV x,
    TV w,
    TV y,
    int m,
    float eps) {
  const cudaStream_t stream = host::LaunchKernel::resolve_device(input.device());
  decode_route_tables<<<m + 1, 256, 0, stream>>>(
      (const int*)input.data_ptr(),
      (const int*)map.data_ptr(),
      (int*)local.data_ptr(),
      (int*)sorted.data_ptr(),
      (int*)experts.data_ptr(),
      (int*)total.data_ptr(),
      (int*)workspace.data_ptr(),
      input.numel(),
      map.numel(),
      nlocal,
      bm,
      workspace.numel(),
      (const bf16_t*)x.data_ptr(),
      (const bf16_t*)w.data_ptr(),
      (bf16_t*)y.data_ptr(),
      m,
      x.size(1),
      eps);
}
}  // namespace sglang
