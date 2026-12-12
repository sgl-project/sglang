// gfx950 weight-streaming BF16 GEMM for small-M decode / verify projections:
//   Y[M, N] = X[M, K] @ W[N, K]^T, BF16 in / out, FP32 accumulate, one BF16 rounding.
//
// One workgroup per 16 * NT output columns (one per CU at N = 8192, NT = 2) with 4 + NPX + NPW waves:
//  * NPX producer waves stream the activation and NPW producer waves the weight rows, K chunk by K chunk (128
//    wide: rows of 256 B), into an NB-deep LDS ring with LDS DMA (global_load_lds_dwordx4, 1 KB = 4 rows x 256 B
//    per instruction, the weight with nt). 16 B slots are XOR-swizzled by (row & 15) so the MFMA-layout reads
//    below are bank-conflict free. Activation rows >= M are never fetched.
//  * 4 consumer waves: wave w takes n-tiles [NT / NG * (w % NG), +NT / NG) and the NG k-steps [NG * (w / NG), +NG)
//    of every chunk, reads its MFMA fragments with ds_read_b128 and accumulates with v_mfma_f32_16x16x32_bf16.
//  * one s_barrier per chunk; the K order of each column block is rotated by (block * ROT) chunks so concurrent
//    workgroups stream different K offsets; the 4 / NG partial sums of a column are added in LDS in fixed wave
//    order and rounded to BF16 once (round to nearest even). The summation order is fixed: results are
//    bitwise reproducible run to run.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

#define SG_SYNC()                          \
  do {                                     \
    asm volatile("" ::: "memory");         \
    __builtin_amdgcn_s_barrier();          \
    asm volatile("" ::: "memory");         \
  } while (0)

// s_waitcnt vmcnt(n) only (n is a compile-time constant after unrolling; the switch folds away)
__device__ __forceinline__ void sg_vm_wait(int n) {
  switch (n) {
#define SG_VW(N) \
  case N: __builtin_amdgcn_s_waitcnt(((N) & 15) | (((N) >> 4) << 14) | (7 << 4) | (15 << 8)); break;
    SG_VW(0) SG_VW(1) SG_VW(2) SG_VW(3) SG_VW(4) SG_VW(5) SG_VW(6) SG_VW(7) SG_VW(8) SG_VW(9) SG_VW(10)
    SG_VW(11) SG_VW(12) SG_VW(13) SG_VW(14) SG_VW(15) SG_VW(16) SG_VW(17) SG_VW(18) SG_VW(19) SG_VW(20)
    SG_VW(21) SG_VW(22) SG_VW(23) SG_VW(24) SG_VW(25) SG_VW(26) SG_VW(27) SG_VW(28) SG_VW(29) SG_VW(30)
#undef SG_VW
    default: __builtin_amdgcn_s_waitcnt(0); break;
  }
}

// lgkmcnt(0) only: this wave's LDS reads of a slot completed before the barrier that lets it be refilled
#define SG_LGKM0() __builtin_amdgcn_s_waitcnt(0xC07F)

__device__ __forceinline__ uint32_t sg_pack_bf16x2(float a, float b) {
  __bf16 ha = (__bf16)a, hb = (__bf16)b;
  return (uint32_t)__builtin_bit_cast(uint16_t, ha) | ((uint32_t)__builtin_bit_cast(uint16_t, hb) << 16);
}

template <int MT, int NT, int K, int NB, int NPX, int NPW, int NG, int ROT>
__device__ __forceinline__ void stream_gemm_bf16_body(const __bf16* __restrict__ X, const __bf16* __restrict__ W,
                                                      __bf16* __restrict__ Y, int M, int N) {
  constexpr int NCW = 4;               // consumer waves
  constexpr int KC = 32 * NCW;         // K per chunk
  constexpr int ROWB = KC * 2;         // bytes per row per chunk
  constexpr int CHUNKS = K / KC;
  constexpr int MP = 16 * MT;          // rows per workgroup (padded)
  constexpr int BN = 16 * NT;          // columns per workgroup
  constexpr int XB = MP * ROWB;        // X chunk bytes
  constexpr int SB = XB + BN * ROWB;   // ring stage: X chunk + W chunk
  constexpr int LDW = BN + 4;          // floats per row of the reduction scratch
  constexpr int REDB = (NCW / NG) * MP * LDW * 4;
  constexpr int LDSB = NB * SB > REDB ? NB * SB : REDB;
  static_assert(LDSB <= 160 * 1024, "LDS budget");
  static_assert(K % KC == 0 && (CHUNKS & (CHUNKS - 1)) == 0, "power-of-two chunk count");
  static_assert(NT % NG == 0 && NCW % NG == 0, "consumer split");
  static_assert(NB >= 2, "ring depth");
  __shared__ __attribute__((aligned(16))) char lds[LDSB];

  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const int b = blockIdx.x;
  const int n0 = b * BN;
  const int rot = (b * ROT) & (CHUNKS - 1);
  const int mrows = M < MP ? M : MP;

  if (wave >= NCW) {
    // producers: [NCW, NCW + NPX) stream X rows [0, mrows), [NCW + NPX, NCW + NPX + NPW) stream W rows n0 + [0, BN)
    const bool isx = wave < NCW + NPX;
    const int pw = isx ? wave - NCW : wave - NCW - NPX;
    const int np = isx ? NPX : NPW;
    const int rows = isx ? mrows : BN;
    const int ni = (isx ? MP : BN) / 4;  // 1 KB DMA instructions per chunk
    constexpr int PERX = (MP / 4 + NPX - 1) / NPX;
    constexpr int PERW = (BN / 4 + NPW - 1) / NPW;
    constexpr int PER = PERX > PERW ? PERX : PERW;
    const char* base = isx ? (const char*)X : (const char*)(W + (size_t)n0 * K);
    const int soff = isx ? 0 : XB;
    int mine = 0;
    uint32_t goff[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int i = pw + j * np;
      const int row = 4 * i + (lane >> 4);
      const int slot = (lane & 15) ^ (row & 15);
      const int grow = row < rows ? row : rows - 1;
      goff[j] = (uint32_t)(grow * K * 2 + slot * 16);
      mine += (i < ni && 4 * i < rows) ? 1 : 0;
    }
    auto issue = [&](int chunk) {
      char* dst = lds + (chunk % NB) * SB + soff;
      const char* src = base + ((chunk + rot) & (CHUNKS - 1)) * ROWB;
#pragma unroll
      for (int j = 0; j < PER; ++j) {
        const int i = pw + j * np;
        if (i < ni && 4 * i < rows) {
          if (isx)
            __builtin_amdgcn_global_load_lds((__attribute__((address_space(1))) void*)(src + goff[j]),
                                             (__attribute__((address_space(3))) void*)(dst + i * 1024), 16, 0, 0);
          else  // nt: the weight is streamed once
            __builtin_amdgcn_global_load_lds((__attribute__((address_space(1))) void*)(src + goff[j]),
                                             (__attribute__((address_space(3))) void*)(dst + i * 1024), 16, 0, 2);
        }
      }
    };
#pragma unroll
    for (int c = 0; c < NB - 1; ++c)
      if (c < CHUNKS) issue(c);
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int after = (CHUNKS - 1 - c) < (NB - 2) ? (CHUNKS - 1 - c) : (NB - 2);
      sg_vm_wait(after * mine);  // this wave's DMAs of chunk c landed in LDS
      SG_SYNC();
      if (c + NB - 1 < CHUNKS) issue(c + NB - 1);  // refills the slot every wave finished reading
    }
    SG_SYNC();
    SG_SYNC();
  } else {
    constexpr int NTW = NT / NG;
    const int ng = wave % NG, kg = wave / NG;
    const int r = lane & 15, g = lane >> 4;
    int foff[NG];
#pragma unroll
    for (int j = 0; j < NG; ++j) foff[j] = r * ROWB + 16 * ((4 * (NG * kg + j) + g) ^ r);
    f32x4 acc[MT][NTW];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int t = 0; t < NTW; ++t) acc[mt][t] = f32x4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      SG_LGKM0();
      SG_SYNC();
      const char* st = lds + (c % NB) * SB;
#pragma unroll
      for (int j = 0; j < NG; ++j) {
        u32x4 wf[NTW], xf[MT];
#pragma unroll
        for (int t = 0; t < NTW; ++t) wf[t] = *(const u32x4*)(st + XB + foff[j] + (ng * NTW + t) * 16 * ROWB);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) xf[mt] = *(const u32x4*)(st + foff[j] + mt * 16 * ROWB);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int t = 0; t < NTW; ++t)
            acc[mt][t] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, xf[mt]),
                                                                  __builtin_bit_cast(bf16x8, wf[t]), acc[mt][t], 0,
                                                                  0, 0);
      }
    }
    SG_LGKM0();
    SG_SYNC();  // every wave finished reading the ring: reuse it for the partial sums
    // C layout of v_mfma_f32_16x16x32: lane holds rows 4 g + i, column r of each 16 x 16 tile
    float* red = (float*)lds + kg * MP * LDW;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int t = 0; t < NTW; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[(mt * 16 + 4 * g + i) * LDW + (ng * NTW + t) * 16 + r] = acc[mt][t][i];
    SG_SYNC();
  }
  const float* red = (const float*)lds;
  constexpr int CH = BN / 8;
  for (int c = threadIdx.x; c < mrows * CH; c += blockDim.x) {
    const int m = c / CH, cc = (c % CH) * 8;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = red[m * LDW + cc + j];
#pragma unroll
    for (int s = 1; s < NCW / NG; ++s)
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] += red[(s * MP + m) * LDW + cc + j];
    u32x4 o;
    o[0] = sg_pack_bf16x2(v[0], v[1]);
    o[1] = sg_pack_bf16x2(v[2], v[3]);
    o[2] = sg_pack_bf16x2(v[4], v[5]);
    o[3] = sg_pack_bf16x2(v[6], v[7]);
    *(u32x4*)(Y + (size_t)m * N + n0 + cc) = o;
  }
}

// Instances are selected at build time: -DSG_INSTANCES="SG_BF16(MT, NT, K, NB, NPX, NPW, NG, ROT) ...".
#define SG_BF16(MT, NT, K, NB, NPX, NPW, NG, ROT)                                                               \
  extern "C" __global__ __launch_bounds__(64 * (4 + NPX + NPW), 1) void                                         \
      muse_stream_gemm_bf16_m##MT##_n##NT##_k##K##_b##NB##_x##NPX##_w##NPW##_g##NG##_r##ROT(                     \
          const __bf16* X, const __bf16* W, __bf16* Y, int M, int N) {                                          \
    stream_gemm_bf16_body<MT, NT, K, NB, NPX, NPW, NG, ROT>(X, W, Y, M, N);                                      \
  }
#ifdef SG_INSTANCES
SG_INSTANCES
#endif
