# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash TP16 decode projection with TP8 H98 arithmetic.

Sixteen ranks own 256 outputs apiece. The startup table is the ordered sum
of four 1024-feature embedding partials. Four independent 1024-feature
hidden partials per output use an all-gather in the CA-v2 push plane.
"""

from __future__ import annotations

import ctypes
import os

import torch

from sgl_nvidia_mega.common import jit

# Only the H98 CUDA preamble is reused. Legacy TP16 has no safe shared-memory layout.
TABLE_SOURCE = r"""
static_assert(W == 16 && KS == 1024, "requires TP16 projected H98");
constexpr int splits = 5, shard = 9680, features = HID / W;

// Same FP32 FMA, XOR and four-warp sum order as norm_rows(TP4_M1=0).
__device__ __forceinline__ void normalize4096(
    const u16* x, const u16* weight, float eps, u16* out) {
  __shared__ float sums[4];
  const int t = threadIdx.x;
  if (t < 128) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint4 a = ((const uint4*)x)[t + 128*i];
      const u32 v[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a0 = bf2f(v[j]), a1 = bf2f(v[j] >> 16);
        ss = fmaf(a0, a0, ss);
        ss = fmaf(a1, a1, ss);
      }
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, i);
    if (!(t & 31)) sums[t >> 5] = ss;
  }
  uint4 xv[2], wv[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    xv[i] = ((const uint4*)x)[t + i*NT];
    wv[i] = ((const uint4*)weight)[t + i*NT];
  }
  __syncthreads();
  const float rstd = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])*(1.f / 4096.f) + eps);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 a = xv[i], b = wv[i];
    const u32 q[4] = {a.x,a.y,a.z,a.w}, w[4] = {b.x,b.y,b.z,b.w};
    u32 z[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      z[j] = f2bf(bf2f(q[j]) * rstd * bf2f(w[j])) |
             (f2bf(bf2f(q[j] >> 16) * rstd * bf2f(w[j] >> 16)) << 16);
    }
    ((uint4*)out)[t + i*NT] = make_uint4(z[0],z[1],z[2],z[3]);
  }
}

extern "C" __global__ void embed_norm(const u16* emb, const u16* weight, float eps, u16* norm) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int off = blockIdx.x * HID;
  normalize4096(emb + off, weight, eps, norm + off);
}

__device__ __forceinline__ float dot8(uint4 a, uint4 b, float acc) {
  const u32 x[4] = {a.x,a.y,a.z,a.w}, y[4] = {b.x,b.y,b.z,b.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    acc = fmaf(bf2f(x[k]), bf2f(y[k]), acc);
    acc = fmaf(bf2f(x[k] >> 16), bf2f(y[k] >> 16), acc);
  }
  return acc;
}

// Every lane owns the same 4 x 8 consecutive elements per partial as in H98.
// The old zero-sentinel exchange encoded +0 as -0 before addition.
template<int R>
__device__ __forceinline__ void project2(const u16* w, const u16* x, float (&acc)[R][2]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int v = lane + j*32 + half*(KS/8);
      const uint4 a = ((const uint4*)w)[v];
#pragma unroll
      for (int r = 0; r < R; ++r)
        acc[r][half] = dot8(a, ((const uint4*)x)[v + r*HID/8], acc[r][half]);
    }
  }
#pragma unroll
  for (int shift = 16; shift; shift >>= 1)
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        acc[r][i] += __shfl_xor_sync(0xffffffffu, acc[r][i], shift);
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int i = 0; i < 2; ++i)
      acc[r][i] = __uint_as_float(nz(__float_as_uint(acc[r][i])));
}

// Build four token rows per warp. Each row has 4096 FP32 projected features.
extern "C" __global__ void embed_project(const u16* full, const u16* norm, float* table) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int n = blockIdx.x * 8 + threadIdx.x / 32, r0 = blockIdx.y * 4;
  float lo[4][2] = {}, hi[4][2] = {};
  project2<4>(full + n*2*HID, norm + r0*HID, lo);
  project2<4>(full + n*2*HID + 2*KS, norm + r0*HID + 2*KS, hi);
  if (!(threadIdx.x & 31)) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
      table[(r0+r)*HID + n] = ((lo[r][0] + lo[r][1]) + hi[r][0]) + hi[r][1];
  }
}

// Sort BF16s with a 16-bit ordinal. Collapse signed zero and reserve the
// gap between 0xf14a and 0xf149 for NaN's exact H98 replacement (-1e30f).
__device__ __forceinline__ u32 ordinal(u32 b) {
  constexpr u32 sentinel = 65536u - 0xf14au;
  const u32 key = b & 32768u ? 65536u-b-(b >= 0xf14au) : 32768u+b;
  return (b & 32767u) > 0x7f80u ? sentinel : key;
}

__device__ __forceinline__ void offer(const Params& p, u64 base, int split) {
  __shared__ u32 best[8];
  const int t = threadIdx.x, i = split*BLK + t*8;
  u32 key = 0;
  if (i < shard) {
    const uint4 a = *(const uint4*)(p.logits + i);
    const u32 q[4] = {a.x,a.y,a.z,a.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const u32 b = (q[j/2] >> (16*(j&1))) & 65535u;
      const u32 candidate = (ordinal(b) << 16) | (65535u - (i+j));
      if (p.colbase + i + j < p.vocab) key = max(key, candidate);
    }
  }
  key = __reduce_max_sync(0xffffffffu, key);
  if (!(t&31)) best[t>>5] = key;
  __syncthreads();
  if (t < 32) {
    key = __reduce_max_sync(0xffffffffu, t < 8 ? best[t] : 0u);
    if (t < W) {
      const u64 addr = p.ws[t] + base + (u64)p.rank*p.slot_bytes + split*4;
      // Zero means "not written". Use 1 for an entirely padded split.
      asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(max(key,1u)) : "memory");
    }
  }
}

__device__ __forceinline__ void collect(const Params& p, u64 base, u32 tag) {
  __shared__ u32 best[W];
  const int t = threadIdx.x, rank = t/16, lane = t&15;
  const long long pos0 = (!t && p.pos) ? p.pos[0] : 0;
  u32 k = 0;
  if (lane < splits) {
    const u64 a = p.ws[p.rank] + base + (u64)rank*p.slot_bytes + 4*lane;
    int spin_ = 0;
    do {
      asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(k) : "l"(a) : "memory");
      SPIN_GUARD(0)
    } while (!k);
    asm volatile("st.global.u32 [%0], 0;" :: "l"(a) : "memory");
  }
  // Two independent sets of 16 lanes per warp, one per source rank.
#pragma unroll
  for (int d=8; d; d >>= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, d, 16));
  if (!lane) best[rank] = k;
  __syncthreads();
  if (t < 32) {
    const u32 key = t < W ? ((best[t] >> 16) << 4) | (15u-t) : 0u;
    const int winner = 15 - (__reduce_max_sync(0xffffffffu,key) & 15u);
    if (!t) {
      const u32 token = winner*shard + 65535u - (best[winner]&65535u);
      const u64 publish = ((u64)tag << 32) | token;
      asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p.ctl + 16), "l"(publish) : "memory");
      p.tidx[0] = token;
      p.tp[0] = 1.f;
      if (p.dtok) p.dtok[p.dtcol] = token;
      if (p.pos) p.pos[0] = pos0 + 1;
    }
  }
}

// 5 candidate CTAs + one reader + 128 hidden projection CTAs. H143
// sees the same early trigger as the original one-row H98 graph.
extern "C" __global__ void __launch_bounds__(NT) draft_hop_table16(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint4 sm[];
  const int t = threadIdx.x, lane = t&31, warp = t/32;
  const int c = (int)blockIdx.x - (splits+1);
  const uint4* wg = (const uint4*)p.wsl;
  if (c >= 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int v = t + NT*i;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
          "r"(smem_u32(sm+v)), "l"(wg + c*(HID/4) + v) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if H143_TRIG
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const u32 ehi = ((volatile u32*)p.epoch)[1], tag = ehi + 1u;
  const u64 base = (u64)(ehi&1u)*W*p.slot_bytes;
  if (c < 0) {
    if (p.logits) {
      if (c == -1) collect(p, base, tag);
      else offer(p, base, blockIdx.x);
    }
  } else {
    __shared__ float part[8];
    __shared__ float4 recv[32];
    __shared__ float projected[32];
    u16* x = (u16*)(sm+HID/4);
    normalize4096(p.prev, p.hnw, p.eps, x);
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    // One warp per hidden partial. Keep TP8's FMA order and exact XOR tree.
    float acc = 0.f;
#pragma unroll
    for (int j=0; j<4; ++j) {
      const int v = lane + j*32;
      acc = dot8(sm[warp*(KS/8)+v], ((const uint4*)x)[(warp&3)*(KS/8)+v], acc);
    }
#pragma unroll
    for (int d=16; d; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
    if (!lane) part[warp] = __uint_as_float(nz(__float_as_uint(acc)));
    __syncthreads();
    // One warp pushes four independent FP32 partials to all sixteen peers.
    // The next warp fetches the cached embedding concurrently.
    if (warp == 0) {
      const int peer = lane>>1, feature = lane&1;
      const u64 off = base + AR_OFF + (c*2+feature)*16;
      const u64 dst = p.ws[peer] + off + (u64)p.rank*p.slot_bytes;
      const float* a4 = part + 4*feature;
      st4_sys(dst, __float_as_uint(a4[0]), __float_as_uint(a4[1]),
                   __float_as_uint(a4[2]), __float_as_uint(a4[3]));
      const u64 src = p.ws[p.rank] + off + (u64)peer*p.slot_bytes;
      u32 a,b,d,e;
      int spin_ = 0;
      do {
        ld4_sys(src, a, b, d, e);
        SPIN_GUARD(1)
      } while (!a || !b || !d || !e);
      st4_zero(src);
      recv[lane] = make_float4(__uint_as_float(a), __uint_as_float(b),
                               __uint_as_float(d), __uint_as_float(e));
    } else if (warp == 1) {
      u32 tok;
      if (p.logits) {
        u64 v; int spin_ = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p.ctl+16) : "memory");
          SPIN_GUARD(2)
        } while ((u32)(v >> 32) != tag);
        tok = (u32)v;
      } else {
        tok = (u32)p.ids[0];
      }
      const int n = (lane>>1)*features + c*2 + (lane&1);
      projected[lane] = ((const float*)p.emb)[(u64)tok*HID + n];
    }
    __syncthreads();
    if (!warp) {
      const int n = (lane>>1)*features + c*2 + (lane&1);
      const float4 z = recv[lane];
      p.out[n] = (u16)f2bf((((projected[lane] + z.x) + z.y) + z.z) + z.w);
    }
  }
  // The last of the 134 CTA commits advances the shared CA-v2 epoch.
  if (!t) {
    const u64 inc = blockIdx.x ? 1ull : (1ull<<32) - (gridDim.x-1);
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p.epoch), "l"(inc) : "memory");
  }
}
"""


class HopState16:
    def __init__(self, source, full, emb, enorm, eps, vocab, rank, early, plane):
        assert plane.world == 16 and plane.rank == rank and len(plane.ptrs) == 16
        assert plane.slot_bytes % 16 == 0 and plane.slot_bytes >= 65536 + 256 * 16
        assert all(ptr and ptr % 16 == 0 for ptr in plane.ptrs)
        self.world, self.rank, self.ks, self.plane = 16, rank, 1024, plane
        self.ctl = torch.zeros(64, dtype=torch.int32, device=full.device)
        source, marker, _ = source.partition("// eh_norm_sm103_bf16_kernel<4>")
        if not marker:
            raise RuntimeError("Missing H98 CUDA preamble boundary")
        assert torch.cuda.get_device_capability() == (10, 3)
        assert torch.cuda.get_device_properties(full.device).multi_processor_count >= 134
        assert vocab == 154880
        assert full.shape == (4096, 8192) and 0 <= rank < 16
        assert emb.shape[0] >= vocab and emb.shape[1] == 4096
        assert enorm.shape == (4096,)
        assert all(
            t.device == full.device and t.is_contiguous() and t.dtype == torch.bfloat16
            and t.data_ptr() % 16 == 0 for t in (full, emb, enorm)
        )
        self.vocab = vocab
        self.kernels = []
        for trig in range(1 + int(early)):
            code = jit.compile_source(
                source + TABLE_SOURCE, f"h98_table16_{trig}", "sm_103a",
                ("-std=c++17", "-DTP4_M1=0", "-DW=16", "-DKS=1024",
                 f"-DH143_TRIG={trig}",
                 f"-DSPINMAX={int(os.getenv('SGLANG_OPT_NEXTN_DRAFT_HOP_SPINMAX', '0'))}"),
            )
            self.kernels.append(jit.load(code, "draft_hop_table16", (256, 1, 1), 3 * 8192))
        norm = jit.load(code, "embed_norm", (256, 1, 1), 0)
        project = jit.load(code, "embed_project", (256, 1, 1), 0)
        self.wslice = full[rank*256:(rank+1)*256, 4096:].contiguous()
        self.table = torch.empty((vocab, 4096), device=full.device, dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        # Bound temporary storage and stay below the y grid limit.
        tmp = torch.empty((8192, 4096), device=full.device, dtype=torch.bfloat16)
        for i in range(0, vocab, 8192):
            rows = min(vocab-i, 8192)
            jit.launch(norm, (rows, 1, 1), [jit.pointer(emb[i:]), jit.pointer(enorm),
                                          ctypes.c_float(eps), jit.pointer(tmp)], stream)
            jit.launch(project, (512, rows // 4, 1),
                       [jit.pointer(full), jit.pointer(tmp), jit.pointer(self.table[i:])], stream)

    def launch(self, params, trig):
        params.emb = self.table.data_ptr()
        jit.launch(self.kernels[trig], (134, 1, 1), [params], torch.cuda.current_stream().cuda_stream)
