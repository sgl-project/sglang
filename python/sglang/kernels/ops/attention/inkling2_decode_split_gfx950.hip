// Inkling2 split-KV decode attention, the partials kernel, for gfx950: the math of _split_decode_kernel in
// inkling2_decode_split_hip.py (one query per request, relative bias by distance, base-2 online softmax, FP32 partial
// outputs and base-2 LSEs per split) with a deeper load pipeline. _split_combine_kernel merges the partials unchanged.
//
// Program (split s, KV head h, request b), as the Triton grid (S, kv_heads, B): the 32-key blocks s, s + S, ... of its
// request. Its NW waves take different blocks (wave w: the program's blocks w, w + NW, ...), each with its own online
// softmax, merged through LDS at the end. Each wave streams its blocks through a private LDS slot (K and V of 32
// keys, 16 KB) and a ring of key indices (16 blocks), all filled by global_load_lds DMA.
//
// Waits: the wave owns every vmcnt wait (inline asm, vmcnt(0) before each block it reads), and reads the slot and the
// index ring only through inline asm that waits for itself (lgkmcnt(0)). No wave reads another wave's slot or ring, so
// the key loop has no barrier.
//
// LDS layout of a slot: K rows (32 x 256 B) then V rows, each 256 B row of key r holding its 16-byte chunk c at
// position c ^ (r % 16) (conflict-free reads below). Index ring: block i's 32 low index words at (i % 16) * 128.
//
// Matrix work per block, v_mfma_f32_16x16x32_bf16 (rows / cols / k of A x B):
// - S^T (keys x heads) = K (keys x d) . Q^T, per 16-key tile t and 32-d chunk kk: lane L holds S^T rows (keys)
//   4 (L / 16) + r, column (head) L % 16;
// - O (heads x d) += P (heads x keys) . V, per 16-d chunk nn. The k index 8 (L / 16) + i of P and V is key
//   4 (L / 16) + i for i < 4 and 16 + 4 (L / 16) + i - 4 for i >= 4, so P's A operand is S^T's registers as they are,
//   and V's B operand is two ds_read_b64_tr_b16 per chunk.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
#define GLOBAL __attribute__((address_space(1)))
#define LOCAL __attribute__((address_space(3)))

// Field order, types and size are those of _Args in inkling2_decode_split_gfx950.py.
struct Args {
  const unsigned short* q;      // bf16 (tokens, heads, 128), d contiguous
  const char* k_base;           // K of slot 0, KV head 0 (bytes)
  long long kv_delta;           // V address - K address of the same slot and head (bytes)
  long long stride_t;           // bytes between key slots (K and V)
  long long stride_kh;          // bytes between KV heads (K and V)
  const unsigned short* bias;   // bf16 (tokens, heads, extent), distance contiguous
  float* o_part;                // (S * tokens, heads, 128)
  float* lse_part;              // (heads, S * tokens), row stride stride_lh
  const int* kv_indptr;
  const long long* kv_indices;  // slots < 2^31: the DMA reads the low word
  long long stride_qt, stride_qh, stride_bt, stride_bh;  // elements
  float scale_log2;
  int num_tokens, num_splits, kv_heads, heads, group, extent, stride_lh;
};
static_assert(sizeof(Args) == 144, "kernarg ABI drift: keep in sync with _Args in inkling2_decode_split_gfx950.py");

#define BN 32
#define D 128
#define SLOT_BYTES 18432  // K 8 KB, V 8 KB, bias 2 KB (16 heads x 32 distances x 4 B)
#define BIAS_OFF 16384
#define IDX_RING_BLOCKS 16
#define IDX_BYTES (IDX_RING_BLOCKS * BN * 4)
#define LOG2E 1.4426950408889634f

template <bool B>
struct Bool {
  static constexpr bool value = B;
};

__device__ __forceinline__ unsigned lds_addr(const void* p) { return (unsigned)(uintptr_t)(const LOCAL char*)p; }

template <int N>
__device__ __forceinline__ void wait_vm() {
  asm volatile("s_waitcnt vmcnt(%0)" ::"n"(N) : "memory");
}

__device__ __forceinline__ void dma16(const void* g, LOCAL void* l) {
  __builtin_amdgcn_global_load_lds((GLOBAL void*)g, l, 16, 0, 0);
}
__device__ __forceinline__ void dma4(const void* g, LOCAL void* l) {
  __builtin_amdgcn_global_load_lds((GLOBAL void*)g, l, 4, 0, 0);
}

// K operands of one block: kop[t * 4 + kk] = ds_read_b128 at ka[kk] + t * 4096.
__device__ __forceinline__ void read_k(const unsigned* ka, u32x4* r) {
  asm volatile(
      "ds_read_b128 %0, %8\n"
      "ds_read_b128 %1, %9\n"
      "ds_read_b128 %2, %10\n"
      "ds_read_b128 %3, %11\n"
      "ds_read_b128 %4, %8 offset:4096\n"
      "ds_read_b128 %5, %9 offset:4096\n"
      "ds_read_b128 %6, %10 offset:4096\n"
      "ds_read_b128 %7, %11 offset:4096\n"
      "s_waitcnt lgkmcnt(0)\n"
      "s_nop 1"
      : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]), "=&v"(r[4]), "=&v"(r[5]), "=&v"(r[6]), "=&v"(r[7])
      : "v"(ka[0]), "v"(ka[1]), "v"(ka[2]), "v"(ka[3])
      : "memory");
}

// V operands of four 16-d chunks: vop[2 n + h] = ds_read_b64_tr_b16 at va[n] + h * 4096 (h: keys 16 h + ...).
__device__ __forceinline__ void read_v4(const unsigned* va, u32x2* r) {
  asm volatile(
      "ds_read_b64_tr_b16 %0, %8\n"
      "ds_read_b64_tr_b16 %1, %8 offset:4096\n"
      "ds_read_b64_tr_b16 %2, %9\n"
      "ds_read_b64_tr_b16 %3, %9 offset:4096\n"
      "ds_read_b64_tr_b16 %4, %10\n"
      "ds_read_b64_tr_b16 %5, %10 offset:4096\n"
      "ds_read_b64_tr_b16 %6, %11\n"
      "ds_read_b64_tr_b16 %7, %11 offset:4096\n"
      "s_waitcnt lgkmcnt(0)\n"
      "s_nop 1"
      : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]), "=&v"(r[4]), "=&v"(r[5]), "=&v"(r[6]), "=&v"(r[7])
      : "v"(va[0]), "v"(va[1]), "v"(va[2]), "v"(va[3])
      : "memory");
}

// The 8 index words of keys G, G + 4, ..., G + 28 of the ring block at a (a = block + G * 4).
__device__ __forceinline__ void read_idx8(unsigned a, unsigned* s) {
  u32x2 r0, r1, r2, r3;
  asm volatile(
      "ds_read2_b32 %0, %4 offset1:4\n"
      "ds_read2_b32 %1, %4 offset0:8 offset1:12\n"
      "ds_read2_b32 %2, %4 offset0:16 offset1:20\n"
      "ds_read2_b32 %3, %4 offset0:24 offset1:28\n"
      "s_waitcnt lgkmcnt(0)"
      : "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
      : "v"(a)
      : "memory");
  s[0] = r0.x; s[1] = r0.y; s[2] = r1.x; s[3] = r1.y; s[4] = r2.x; s[5] = r2.y; s[6] = r3.x; s[7] = r3.y;
}

// The bias words of this lane's 8 keys from a slot's bias area (a: head l16, entry 12 - 4 G): r[1] entries
// 12 - 4 G .. 15 - 4 G, r[0] entries 28 - 4 G .. 31 - 4 G.
__device__ __forceinline__ void read_bias(unsigned a, u32x4* r) {
  asm volatile("ds_read_b128 %0, %2 offset:64\nds_read_b128 %1, %2\ns_waitcnt lgkmcnt(0)"
               : "=&v"(r[0]), "=&v"(r[1])
               : "v"(a)
               : "memory");
}

__device__ __forceinline__ float shfl_xor(float v, int m) {
  return __int_as_float(__builtin_amdgcn_ds_bpermute(((threadIdx.x & 63) ^ m) << 2, __float_as_int(v)));
}
__device__ __forceinline__ float shfl(float v, int src) {
  return __int_as_float(__builtin_amdgcn_ds_bpermute(src << 2, __float_as_int(v)));
}

__device__ __forceinline__ unsigned pack_bf16(float a, float b) {
  __bf16 x = (__bf16)a, y = (__bf16)b;
  return (unsigned)__builtin_bit_cast(unsigned short, x) | ((unsigned)__builtin_bit_cast(unsigned short, y) << 16);
}

__device__ __forceinline__ f32x4 mfma(u32x4 a, u32x4 b, f32x4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c, 0, 0,
                                                 0);
}

template <int NW>
__device__ __forceinline__ void run(const Args& a, char* lds) {
  const int S = a.num_splits;
  int pid = blockIdx.x;
  const int split = pid % S;
  pid /= S;
  const int kvh = pid % a.kv_heads;
  const int b = pid / a.kv_heads;
  const int lane = threadIdx.x & 63;
  const int w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int G = lane >> 4, l16 = lane & 15;
  const int group = a.group;
  const int kv_start = a.kv_indptr[b];
  const int kv_len = a.kv_indptr[b + 1] - kv_start;
  const int nblk = (kv_len + BN - 1) / BN;
  const int nm = nblk > split ? (nblk - split + S - 1) / S : 0;
  const int ni = nm > w ? (nm - w + NW - 1) / NW : 0;
  const int head0 = kvh * group;
  // A split without key blocks (short requests: most of the splits) writes the empty partial, O = 0 and LSE = -inf
  // as _split_decode_kernel does, and skips the Q load and the merge (the same branch for the whole program).
  if (nm == 0) {
    const int part = split * a.num_tokens + b;
    for (int e = threadIdx.x; e < group * D; e += NW * 64) {
      const int h = e / D, d = e % D;
      a.o_part[((long long)part * a.heads + head0 + h) * D + d] = 0.f;
      if (d == 0) a.lse_part[(long long)(head0 + h) * a.stride_lh + part] = -INFINITY;
    }
    return;
  }

  // Q^T operand: lane L holds q[head0 + L % 16][kk * 32 + 8 (L / 16) .. + 8] (zeros past the group).
  u32x4 qop[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) qop[kk] = u32x4{0, 0, 0, 0};
  if (l16 < group) {
    const unsigned short* qp = a.q + (long long)b * a.stride_qt + (long long)(head0 + l16) * a.stride_qh + G * 8;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) qop[kk] = *reinterpret_cast<const u32x4*>(qp + kk * 32);
  }
  // Complete the Q loads here, outside the key loop: the compiler's wait for them would otherwise sit in the loop,
  // where the DMAs issued after them would make it drain the ring.
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) asm volatile("" : "+v"(qop[kk]));

  float m = -INFINITY;  // running max of head l16 (base 2), the same in the 4 lanes of the head
  float lsum = 0.f;     // this lane's share of head l16's sum
  f32x4 acc[8];         // O rows (heads) 4 G + r, column 16 nn + l16
#pragma unroll
  for (int nn = 0; nn < 8; ++nn) acc[nn] = f32x4{0.f, 0.f, 0.f, 0.f};

  char* ring = lds + w * (SLOT_BYTES + IDX_BYTES);
  char* iring = ring + SLOT_BYTES;
  if (ni > 0) {
    const long long* ip = a.kv_indices + kv_start;
    const char* kbase = a.k_base + (long long)kvh * a.stride_kh;
    const int ilast = ni - 1;
    const int lastkey = kv_len - 1;
    const unsigned ring_a = lds_addr(ring);
    const unsigned iring_a = lds_addr(iring);
    // read addresses within the slot: K chunk 4 kk + G of row l16 (+ 16 rows per tile); V (tr) row 4 G + k of each
    // 16-row half, bytes 32 nn + 8 (lane % 4)
    unsigned ka[4], va[8];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) ka[kk] = ring_a + l16 * 256 + (((4 * kk + G) ^ l16) << 4);
    {
      const int ta = lane & 3, tk = (lane >> 2) & 3, row = 4 * G + tk;
#pragma unroll
      for (int nn = 0; nn < 8; ++nn)
        va[nn] = ring_a + 8192 + row * 256 + (((2 * nn + (ta >> 1)) ^ row) << 4) + (ta & 1) * 8;
    }
    // idx group g: the 32 low index words of blocks 4 g .. 4 g + 3 (clamped to the last), two dword DMAs
    auto issue_idx = [&](int g) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int blk = 4 * g + 2 * h + (lane >> 5);
        blk = blk < ilast ? blk : ilast;
        int key = (split + S * (w + NW * blk)) * BN + (lane & 31);
        key = key < lastkey ? key : lastkey;
        dma4(ip + key, (LOCAL void*)(iring + ((4 * g + 2 * h) % IDX_RING_BLOCKS) * (BN * 4)));
      }
    };
    // K and V rows of block i into the slot: DMA j moves rows 4 j .. 4 j + 3, lane L chunk (L % 16) ^ row % 16
    // of row 4 j + L / 16 to position L % 16. A near block (a key within the bias extent) first gets its bias:
    // ceil(group / 2) dword DMAs, DMA h2 the 32 distances from the block's last key on of heads 2 h2, 2 h2 + 1
    // (clamped into the row), each as the aligned word that holds it: an LDS DMA writes 4 bytes per lane, so a
    // 16-bit DMA would put lane L's value at byte 4 L, not 2 L. The bias DMAs precede the block's K/V DMAs, so the
    // wait for those covers them.
    auto issue_kv = [&](int i) {
      const int key0 = (split + S * (w + NW * i)) * BN;
      if (key0 + BN - 1 > lastkey - a.extent) {
        const int dlo = lastkey - key0 - (BN - 1);
        for (int h2 = 0; 2 * h2 < group; ++h2) {
          int hh = 2 * h2 + (lane >> 5);
          hh = hh < group ? hh : group - 1;
          int dist = dlo + (lane & 31);
          dist = dist < 0 ? 0 : (dist < a.extent ? dist : a.extent - 1);
          dma4(a.bias + (long long)b * a.stride_bt + (long long)(head0 + hh) * a.stride_bh + (dist & ~1),
               (LOCAL void*)(ring + BIAS_OFF + h2 * 256));
        }
      }
      unsigned s[8];
      read_idx8(iring_a + (i % IDX_RING_BLOCKS) * (BN * 4) + G * 4, s);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int row = 4 * j + G;
        const char* kp = kbase + (long long)s[j] * a.stride_t + ((l16 ^ (row & 15)) << 4);
        dma16(kp, (LOCAL void*)(ring + j * 1024));
        dma16(kp + a.kv_delta, (LOCAL void*)(ring + 8192 + j * 1024));
      }
    };
    issue_idx(0);
    issue_idx(1);
    issue_idx(2);
    wait_vm<0>();
    issue_kv(0);
    // One key block. The near-block version (a key within the bias extent) is a separate copy, so that its bias loads
    // are consumed after the step's DMAs: the compiler's wait for them then counts those DMAs, where a merge of the
    // two paths before the DMAs made it wait vmcnt(0) and drain the ring.
    auto step = [&](int i, auto near_tag, auto issue_tag) {
      constexpr bool near = decltype(near_tag)::value;
      constexpr bool issue = decltype(issue_tag)::value;
      u32x4 kop[8];
      u32x2 vop[16];
      read_k(ka, kop);
      read_v4(va, vop);
      read_v4(va + 4, vop + 8);
      const int key0 = (split + S * (w + NW * i)) * BN;
      // relative bias of this lane's 8 keys key0 + 16 t + 4 G + r (word u = 31 - 16 t - 4 G - r of head l16 in the
      // slot's bias area; its low half holds an even distance, its high half an odd one)
      u32x4 bv[2];
      if constexpr (near) read_bias(ring_a + BIAS_OFF + l16 * 128 + (12 - 4 * G) * 4, bv);
      if constexpr (issue) {
        if ((i & 3) == 0) issue_idx(i / 4 + 3);
        issue_kv(i + 1);
      }

      // S^T tiles
      f32x4 st[2];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        f32x4 c = f32x4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) c = mfma(kop[t * 4 + kk], qop[kk], c);
        st[t] = c;
      }
      float s[8];
      float bm = -INFINITY;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int key = key0 + 16 * (e >> 2) + 4 * G + (e & 3);
        float v = st[e >> 2][e & 3] * a.scale_log2;
        if constexpr (near) {
          // word 3 - r of the t-th 16-byte read is entry u = 31 - 16 t - 4 G - r
          const int dist = lastkey - key;
          const u32x4 bw = bv[e >> 2];
          const unsigned wd = (e & 3) == 0 ? bw.w : (e & 3) == 1 ? bw.z : (e & 3) == 2 ? bw.y : bw.x;
          const unsigned short raw = (dist & 1) ? (unsigned short)(wd >> 16) : (unsigned short)(wd & 0xffff);
          const float bf = (l16 < group && dist >= 0 && dist < a.extent) ? (float)__builtin_bit_cast(__bf16, raw) : 0.f;
          v = v + bf * LOG2E;
        }
        v = key <= lastkey ? v : -INFINITY;
        s[e] = v;
        bm = fmaxf(bm, v);
      }
      bm = fmaxf(bm, shfl_xor(bm, 16));
      bm = fmaxf(bm, shfl_xor(bm, 32));
      const float m_new = fmaxf(m, bm);
      const float m_ref = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = exp2f(m - m_ref);
      float p[8];
      float ps = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        p[e] = exp2f(s[e] - m_ref);
        ps += p[e];
      }
      lsum = lsum * alpha + ps;
      m = m_new;
      u32x4 pop;
      pop.x = pack_bf16(p[0], p[1]);
      pop.y = pack_bf16(p[2], p[3]);
      pop.z = pack_bf16(p[4], p[5]);
      pop.w = pack_bf16(p[6], p[7]);
      float ar[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) ar[r] = shfl(alpha, 4 * G + r);
#pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        f32x4 c = acc[nn];
#pragma unroll
        for (int r = 0; r < 4; ++r) c[r] *= ar[r];
        u32x4 vb;
        vb.x = vop[2 * nn].x;
        vb.y = vop[2 * nn].y;
        vb.z = vop[2 * nn + 1].x;
        vb.w = vop[2 * nn + 1].y;
        acc[nn] = mfma(pop, vb, c);
      }
    };
    auto is_near = [&](int i) { return (split + S * (w + NW * i)) * BN + BN - 1 > lastkey - a.extent; };
    // main loop: every step issues block i + 1 (the DMA issue is unconditional here, so the compiler sees one load
    // order); then the last block, which issues nothing and waits for everything
    const int iend = ilast + 1;
    int i = 0;
    for (; i + 1 < iend; ++i) {
      wait_vm<0>();
      if (is_near(i))
        step(i, Bool<true>{}, Bool<true>{});
      else
        step(i, Bool<false>{}, Bool<true>{});
    }
    for (; i < iend; ++i) {
      wait_vm<0>();
      if (is_near(i))
        step(i, Bool<true>{}, Bool<false>{});
      else
        step(i, Bool<false>{}, Bool<false>{});
    }
    wait_vm<0>();
  }
  lsum += shfl_xor(lsum, 16);
  lsum += shfl_xor(lsum, 32);

  // merge the NW waves: each writes (m, l) of its 16 heads and its O rows into its own ring area
  float* mw = reinterpret_cast<float*>(ring);  // [16] m, [16] l, then O [16][128]
  if (G == 0) {
    mw[l16] = m;
    mw[16 + l16] = lsum;
  }
#pragma unroll
  for (int nn = 0; nn < 8; ++nn)
#pragma unroll
    for (int r = 0; r < 4; ++r) mw[32 + (4 * G + r) * D + 16 * nn + l16] = acc[nn][r];
  __syncthreads();
  const int part = split * a.num_tokens + b;
  for (int e = threadIdx.x; e < group * D; e += NW * 64) {
    const int h = e / D, d = e % D;
    float M = -INFINITY;
#pragma unroll
    for (int v = 0; v < NW; ++v) M = fmaxf(M, reinterpret_cast<const float*>(lds + v * (SLOT_BYTES + IDX_BYTES))[h]);
    const float Mref = M == -INFINITY ? 0.f : M;
    float L = 0.f, O = 0.f;
#pragma unroll
    for (int v = 0; v < NW; ++v) {
      const float* mv = reinterpret_cast<const float*>(lds + v * (SLOT_BYTES + IDX_BYTES));
      const float wgt = exp2f(mv[h] - Mref);
      L += mv[16 + h] * wgt;
      O += mv[32 + h * D + d] * wgt;
    }
    a.o_part[((long long)part * a.heads + head0 + h) * D + d] = O / (L > 0.f ? L : 1.f);
    if (d == 0) a.lse_part[(long long)(head0 + h) * a.stride_lh + part] = L > 0.f ? Mref + log2f(L) : -INFINITY;
  }
}

template <int NW>
__device__ __forceinline__ void entry(const Args& a) {
  __shared__ __attribute__((aligned(16))) char lds[NW * (SLOT_BYTES + IDX_BYTES)];
  run<NW>(a, lds);
}

// One entry point per wave count. A program holds NW * 20,480 B of LDS (a slot and an index ring per wave), which
// sets how many programs fit a gfx950 CU's 163,840 B: KERNELS in inkling2_decode_split_gfx950.py.
extern "C" __global__ __launch_bounds__(512) void inkling2_split_partials_w8(Args a) { entry<8>(a); }
extern "C" __global__ __launch_bounds__(256) void inkling2_split_partials_w4(Args a) { entry<4>(a); }
extern "C" __global__ __launch_bounds__(128) void inkling2_split_partials_w2(Args a) { entry<2>(a); }
