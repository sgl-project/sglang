// H130 KPOOL: _kpool_write_tail_and_maybe_compress_par_kernel (Triton, SGLANG_OPT_DSA_KPOOL_WRITE_PER_POOL) as one CUDA launch
// with programmatic dependent launch, bit for bit the Triton kernel's outputs.
// Grid (bs, 1 + MAX_CLOSED_POOLS), 128 threads (one per head dim). Program 0 writes the N new rows into the tail ring;
// program 1 + p compresses closed pool p (online softmax over POOL_SIZE slots, Hadamard-128, ue8m0/fp32-scale FP8).
// Numerics follow the Triton PTX: tl.exp = ex2.approx.f32(x * log2e); fp32 divisions are div.full.f32 (Triton's
// default fp32 fdiv lowering); the softmax recurrences are contracted to fma.rn as Triton does (enable_fp_fusion);
// log2 is the precise libdevice log2f; casts are cvt.rn. Which contraction the second recurrence uses is a build
// option (H130_ACC_FMA) checked bitwise against Triton at server start (h130_front.py).
// PDL: the launch carries programmaticStreamSerialization; static ape is loaded before griddepcontrol.wait.
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

#ifndef H130_ACC_FMA
#define H130_ACC_FMA 0  // 0: fma(acc, rescale, k*prob)   1: fma(k, prob, acc*rescale)
#endif
#ifndef H130_EX2_FTZ
#define H130_EX2_FTZ 0
#endif

namespace h130kp {
constexpr int D = 128;

__device__ __forceinline__ float ex2a(float x) {
  float y;
#if H130_EX2_FTZ
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
#else
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
#endif
  return y;
}
__device__ __forceinline__ float texp(float x) {
  float p;
  asm("mul.rn.f32 %0, %1, 0f3FB8AA3B;" : "=f"(p) : "f"(x));
  return ex2a(p);
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float y;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c));
  return y;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float y;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float add_rn(float a, float b) {
  float y;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float sub_rn(float a, float b) {
  float y;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <typename T> __device__ __forceinline__ float ld_f(const T* p);
template <> __device__ __forceinline__ float ld_f<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }
template <> __device__ __forceinline__ float ld_f<__half>(const __half* p) { return __half2float(*p); }
template <> __device__ __forceinline__ float ld_f<float>(const float* p) { return *p; }
template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template <> __device__ __forceinline__ __half from_f<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ float from_f<float>(float x) { return x; }

struct Params {
  const __nv_bfloat16* key; long long key_s0;
  const void* score; long long score_s0;
  __nv_bfloat16* tail_k; void* tail_score; long long tail_s0, tail_s1;
  const float* ape; long long ape_s0;
  const void* req; const void* write_start; const void* tail_start; const void* write_loc; long long wl_s0;
  const void* out_cache_loc; const void* eff_n;
  uint8_t* buf_fp8; float* buf_fp32;
  int N, POOL, TAIL, PAGE, BUF_NUMEL, S_OFF_BYTES, round_scale, has_eff;
  int idx64;  // 1: the index tensors are int64, else int32
  int loc64;  // out_cache_loc int64
  int wl64;   // write_loc int64
  int eff64;  // effective_n int64
};

__device__ __forceinline__ long long ldi(const void* p, long long i, int is64) {
  return is64 ? reinterpret_cast<const long long*>(p)[i] : (long long)reinterpret_cast<const int*>(p)[i];
}

constexpr int MAXN = 16;
// Everything but `key` (the k LayerNorm output, i.e. the PDL predecessor's output) was written by kernels that completed
// before the predecessor passed its own griddepcontrol.wait (the plan and out_cache_loc at the cycle prelude, the gate
// score by the KG GEMM / gate GEMM, the old tail slots by earlier cycles), so it is loaded before griddepcontrol.wait.
template <typename S, typename TS, int POOL>
__global__ void __launch_bounds__(128) kpool_kernel(const Params p) {
  const int b = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
  __shared__ float red[4];
  __shared__ float xch[2][D];
  const S* score = reinterpret_cast<const S*>(p.score);
  TS* tail_score = reinterpret_cast<TS*>(p.tail_score);
  const int N = p.N;
  const int cache_loc_0 = (int)ldi(p.out_cache_loc, (long long)b * N, p.loc64);
  const int req = (int)ldi(p.req, b, p.idx64);
  const int ws = (int)ldi(p.write_start, b, p.idx64);
  if (j == 0) {
    float sv[MAXN];
#pragma unroll
    for (int i = 0; i < MAXN; ++i)
      if (i < N) sv[i] = ld_f<S>(score + (long long)(b * N + i) * p.score_s0 + t);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    if (cache_loc_0 == 0) return;
    __nv_bfloat16 kv[MAXN];
#pragma unroll
    for (int i = 0; i < MAXN; ++i)
      if (i < N) kv[i] = p.key[(long long)(b * N + i) * p.key_s0 + t];
#pragma unroll
    for (int i = 0; i < MAXN; ++i) {
      if (i < N) {
        const unsigned phys = (unsigned)(ws + i) % (unsigned)p.TAIL;
        const long long dst = (long long)req * p.tail_s0 + (long long)phys * p.tail_s1 + t;
        p.tail_k[dst] = kv[i];
        tail_score[dst] = from_f<TS>(sv[i]);
      }
    }
    return;
  }
  const int pp = j - 1;
  const int gate_n = p.has_eff ? (int)ldi(p.eff_n, b, p.eff64) : N;
  const int tstart = (int)ldi(p.tail_start, b, p.idx64);
  const long long loc = ldi(p.write_loc, (long long)b * p.wl_s0 + pp, p.wl64);
  float ape[POOL];
#pragma unroll
  for (int s = 0; s < POOL; ++s) ape[s] = __ldg(p.ape + s * p.ape_s0 + t);
  const int n_pool = (ws + gate_n) / POOL - ws / POOL;
  const bool live = cache_loc_0 != 0 && pp < n_pool;
  const int base = tstart + pp * POOL;
  float sc[POOL], kf[POOL];
  bool isn[POOL];
  int rowi[POOL];
#pragma unroll
  for (int s = 0; s < POOL; ++s) {
    const int logical = base + s;
    const int i_new = logical - ws;
    isn[s] = i_new >= 0;
    rowi[s] = b * N + (i_new > 0 ? i_new : 0);
    sc[s] = 0.f;
    kf[s] = 0.f;
    if (live) {
      if (isn[s]) {
        const TS c = from_f<TS>(ld_f<S>(score + (long long)rowi[s] * p.score_s0 + t));
        sc[s] = ld_f<TS>(&c);
      } else {
        const unsigned phys = (unsigned)logical % (unsigned)p.TAIL;
        const long long off = (long long)req * p.tail_s0 + (long long)phys * p.tail_s1 + t;
        sc[s] = ld_f<TS>(tail_score + off);
        kf[s] = __bfloat162float(p.tail_k[off]);
      }
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (!live) return;
#pragma unroll
  for (int s = 0; s < POOL; ++s)
    if (isn[s]) kf[s] = __bfloat162float(p.key[(long long)rowi[s] * p.key_s0 + t]);  // .to(bf16).to(f32): identity
  float m = -INFINITY, acc = 0.f, den = 0.f;
#pragma unroll
  for (int s = 0; s < POOL; ++s) {
    const float score_v = add_rn(sc[s], ape[s]);
    const float new_m = fmaxf(m, score_v);
    const float rescale = texp(sub_rn(m, new_m));
    const float prob = texp(sub_rn(score_v, new_m));
    den = fma_rn(den, rescale, prob);
#if H130_ACC_FMA
    acc = fma_rn(kf[s], prob, mul_rn(acc, rescale));
#else
    acc = fma_rn(acc, rescale, mul_rn(kf[s], prob));
#endif
    m = new_m;
  }
  // _hadamard_quantize_fp8
  float x = bf16r(div_full(acc, den));
  const int lane = t & 31, w = t >> 5;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float y = __shfl_xor_sync(0xffffffffu, x, o);
    x = (lane & o) ? sub_rn(y, x) : add_rn(x, y);
  }
  // strides 32 and 64 across warps through smem
  xch[0][t] = x;
  __syncthreads();
  {
    const float y = xch[0][t ^ 32];
    x = (t & 32) ? sub_rn(y, x) : add_rn(x, y);
  }
  xch[1][t] = x;
  __syncthreads();
  {
    const float y = xch[1][t ^ 64];
    x = (t & 64) ? sub_rn(y, x) : add_rn(x, y);
  }
  x = bf16r(mul_rn(x, 0.08838834764831845f));
  float a = fabsf(x);
#pragma unroll
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  if (lane == 0) red[w] = a;
  __syncthreads();
  float amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  amax = fmaxf(amax, 1e-4f);
  const float inv448 = 1.0f / 448.0f;
  const float scale = p.round_scale ? ex2a(ceilf(log2f(mul_rn(amax, inv448)))) : mul_rn(amax, inv448);
  const float q = fminf(fmaxf(div_full(x, scale), -448.f), 448.f);
  const long long page = loc / p.PAGE, slot = loc % p.PAGE;
  p.buf_fp8[page * p.BUF_NUMEL + slot * D + t] = (uint8_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
  if (t == 0) p.buf_fp32[page * p.BUF_NUMEL / 4 + p.S_OFF_BYTES / 4 + slot] = scale;
}
}  // namespace h130kp

using namespace h130kp;

template <typename S, typename TS>
static void launch_t(const Params& p, int bs, int grid_y, int pool, cudaStream_t st, bool pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(bs, grid_y);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  switch (pool) {
    case 1: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kpool_kernel<S, TS, 1>, p)); break;
    case 2: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kpool_kernel<S, TS, 2>, p)); break;
    case 4: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kpool_kernel<S, TS, 4>, p)); break;
    case 8: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kpool_kernel<S, TS, 8>, p)); break;
    case 16: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kpool_kernel<S, TS, 16>, p)); break;
    default: TORCH_CHECK(false, "h130 kpool: unsupported POOL_SIZE ", pool);
  }
}

void kpool(torch::Tensor key, torch::Tensor score, torch::Tensor tail_k, torch::Tensor tail_score, torch::Tensor ape,
           torch::Tensor req, torch::Tensor write_start, torch::Tensor tail_start, torch::Tensor write_loc,
           torch::Tensor out_cache_loc, c10::optional<torch::Tensor> eff_n, torch::Tensor buf_fp8, torch::Tensor buf_fp32,
           int64_t N, int64_t pool, int64_t page, int64_t buf_numel, int64_t s_off_bytes, bool round_scale,
           int64_t max_closed, bool pdl) {
  TORCH_CHECK(key.scalar_type() == at::kBFloat16 && key.stride(1) == 1 && key.size(1) == D);
  TORCH_CHECK(score.stride(1) == 1 && tail_k.scalar_type() == at::kBFloat16 && tail_k.stride(2) == 1);
  TORCH_CHECK(tail_score.strides() == tail_k.strides() && ape.scalar_type() == at::kFloat && ape.stride(1) == 1);
  Params p;
  p.key = (const __nv_bfloat16*)key.data_ptr(); p.key_s0 = key.stride(0);
  p.score = score.data_ptr(); p.score_s0 = score.stride(0);
  p.tail_k = (__nv_bfloat16*)tail_k.data_ptr(); p.tail_score = tail_score.data_ptr();
  p.tail_s0 = tail_k.stride(0); p.tail_s1 = tail_k.stride(1);
  p.ape = (const float*)ape.data_ptr(); p.ape_s0 = ape.stride(0);
  p.req = req.data_ptr(); p.write_start = write_start.data_ptr(); p.tail_start = tail_start.data_ptr();
  p.write_loc = write_loc.data_ptr(); p.wl_s0 = write_loc.stride(0);
  p.out_cache_loc = out_cache_loc.data_ptr(); p.eff_n = eff_n.has_value() ? eff_n->data_ptr() : nullptr;
  p.buf_fp8 = (uint8_t*)buf_fp8.data_ptr(); p.buf_fp32 = (float*)buf_fp32.data_ptr();
  TORCH_CHECK(N >= 1 && N <= h130kp::MAXN, "h130 kpool: N > MAXN");
  p.N = (int)N; p.POOL = (int)pool; p.TAIL = (int)tail_k.size(1); p.PAGE = (int)page; p.BUF_NUMEL = (int)buf_numel;
  p.S_OFF_BYTES = (int)s_off_bytes; p.round_scale = round_scale ? 1 : 0; p.has_eff = eff_n.has_value() ? 1 : 0;
  auto is64 = [](const torch::Tensor& x) {
    TORCH_CHECK(x.scalar_type() == at::kLong || x.scalar_type() == at::kInt, "h130 kpool: index dtype");
    return x.scalar_type() == at::kLong ? 1 : 0;
  };
  p.idx64 = is64(req);
  TORCH_CHECK(is64(write_start) == p.idx64 && is64(tail_start) == p.idx64, "h130 kpool: mixed index dtypes");
  p.loc64 = is64(out_cache_loc); p.wl64 = is64(write_loc); p.eff64 = eff_n.has_value() ? is64(*eff_n) : 0;
  const int bs = (int)(key.size(0) / N);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const auto sd = score.scalar_type(), td = tail_score.scalar_type();
#define H130_CASE(SD, ST, TD, TT) \
  if (sd == SD && td == TD) { launch_t<ST, TT>(p, bs, 1 + (int)max_closed, (int)pool, st, pdl); return; }
  H130_CASE(at::kBFloat16, __nv_bfloat16, at::kBFloat16, __nv_bfloat16)
  H130_CASE(at::kBFloat16, __nv_bfloat16, at::kFloat, float)
  H130_CASE(at::kFloat, float, at::kFloat, float)
  H130_CASE(at::kFloat, float, at::kBFloat16, __nv_bfloat16)
  H130_CASE(at::kHalf, __half, at::kHalf, __half)
  H130_CASE(at::kHalf, __half, at::kFloat, float)
  H130_CASE(at::kBFloat16, __nv_bfloat16, at::kHalf, __half)
  H130_CASE(at::kFloat, float, at::kHalf, __half)
#undef H130_CASE
  TORCH_CHECK(false, "h130 kpool: unsupported score dtypes");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("kpool", &kpool); }
