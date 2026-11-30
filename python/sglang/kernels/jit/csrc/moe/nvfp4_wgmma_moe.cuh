// Grouped NVFP4 GEMM for routed experts (SM90). Weights and scales are decoded as in the Marlin kernel (gemm/marlin,
// Apache-2.0); the WGMMA register fragments follow NVIDIA's PTX ISA and CUTLASS's mma_sm90_gmma.hpp (BSD-3-Clause).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/tma_utils.cuh>
#include <sgl_kernel/utils.cuh>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_gmma_ext.hpp>
#include <sgl_kernel/scalar_type.hpp>

#include "../gemm/marlin/dequant.h"
#include "../gemm/marlin/marlin.cuh"
#include <cstdint>
#include <cuda.h>
#include <utility>

namespace sglang {
#define SGL_WGMMA_MAP_BODY(HEIGHT)                                                                            \
  {                                                                                                           \
    auto result =                                                                                             \
        encode_wgmma_weight_map(map, data, type, size_n, qweight.size(0) * (size_k / 16), elem_size, HEIGHT); \
    RuntimeCheck(result == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(result));                     \
  }
#define SGL_WGMMA_WEIGHT_MAPS()                                                   \
  encode_map(&weight_map, qweight.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, 8); \
  encode_map(&scale_map, b_scales.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1);

#define SGL_WGMMA_STATE(WEIGHT_BYTES, SCALE_BYTES, PREFIX_WORDS, BARRIERS)                                       \
  extern __shared__ u8 shared_raw[];                                                                             \
  const u32 shared_base = SGL_SMEM(shared_raw);                                                                  \
  u8 *sh_a = shared_raw + ((1024u - (shared_base & 1023u)) & 1023u), *sh_w = sh_a + kChunkBuffers * kStageBytes, \
     *sh_s = sh_w + (WEIGHT_BYTES);                                                                              \
  int* sh_ids = ((int*)(sh_s + (SCALE_BYTES)));                                                                  \
  float* sh_sum = ((float*)(sh_ids + kTileRows));                                                                \
  int *sh_first = ((int*)(sh_sum + (kCutCells ? kSumBytes / 4 : 0))), *sh_prefix = sh_first + 32;                \
  u64* barriers = ((u64*)(sh_prefix + PREFIX_WORDS));                                                            \
  const int tid = threadIdx.x;                                                                                   \
  if (tid < (BARRIERS)) barrier_init(barriers + tid);                                                            \
  __syncthreads();                                                                                               \
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                                   \
  const int lane = tid % 32, block16 = ((tid / 32) % 4) ^ (lane / 8), group = tid / 128, stock_col = group / 2;  \
  float* my_sum = sh_sum + tid;                                                                                  \
  const int n_tiles = prob_n / kTileCols, num_blocks = pad_counts[0] / kBlockRows, k_tiles = prob_k / 64,        \
            num_routes = prob_m * top_k;                                                                         \
  unsigned phases = 0;                                                                                           \
  const int num_local = num_blocks;

#define SGL_WGMMA_INPUTS(X)                                                       \
  X(const bf16_t* __restrict__, A, tensor_ptr<const bf16_t>(a))                   \
  X(const int* __restrict__, B, tensor_ptr<const int>(qweight))                   \
  X(const u8* __restrict__, S, tensor_ptr<const u8>(b_scales))                    \
  X(const u16* __restrict__, S2, tensor_ptr<const u16>(global_scale))             \
  X(bf16_t* __restrict__, C, tensor_ptr<bf16_t>(c))                               \
  X(const int* __restrict__, sorted_ids, tensor_ptr<const int>(sorted_token_ids)) \
  X(const int* __restrict__, expert_ids, tensor_ptr<const int>(expert_ids))       \
  X(const int* __restrict__, pad_counts, tensor_ptr<const int>(pad_counts))       \
  X(int, top_k, int(top_k))                                                       \
  X(int, prob_m, int(size_m))                                                     \
  X(int, runtime_n, int(size_n))                                                  \
  X(int, runtime_k, int(size_k))                                                  \
  X(int, stock_grid, int(sms * stock_blocks_per_sm)) X(int, num_experts, int(qweight.size(0)))
#define SGL_WGMMA_PARAM(TYPE, NAME, VALUE) TYPE NAME,
#define SGL_WGMMA_VALUE(TYPE, NAME, VALUE) VALUE,

#define SGL_WGMMA_GRID()                                                                \
  __syncthreads();                                                                      \
  const int num_slots = sh_prefix[31] * n_tiles;                                        \
  const i64 cell_units = k_tiles, block_units = i64(prob_n / kStockCols) * k_tiles;     \
  i64 stripe = 0;                                                                       \
  if (stock_grid > 0) stripe = (block_units * num_local + stock_grid - 1) / stock_grid; \
  auto last_cut = [&](i64 g, int hi) -> int {                                           \
    if (stripe <= 0) return 0;                                                          \
    const i64 m = (g + hi - 1) / stripe * stripe;                                       \
    return m > g ? int(m - g) : 0;                                                      \
  };
#define SGL_WGMMA_CUT_SUM()                                                                      \
  int k_hi = k_tiles;                                                                            \
  bool have_total = false;                                                                       \
  while (true) {                                                                                 \
    const int k_lo = last_cut(cut_start, k_hi);                                                  \
    run.template operator()<64>(k_lo, k_hi, 0);                                                  \
    if (have_total) {                                                                            \
      _Pragma("unroll") for (int i = 0; i < kBlockRows / 2; i++) acc[i] += my_sum[i * kThreads]; \
    }                                                                                            \
    if (k_lo == 0) break;                                                                        \
    _Pragma("unroll") for (int i = 0; i < kBlockRows / 2; i++) my_sum[i * kThreads] = acc[i];    \
    k_hi = k_lo;                                                                                 \
    have_total = true;                                                                           \
  }                                                                                              \
  load_global_scale();                                                                           \
  if (stock_col == 0) store(0, n_rows, 0);

#define SGL_WGMMA_CUT_CELL()                                            \
  const i64 boundary = (work + 1) * stripe;                             \
  if (boundary >= block_units * num_local) continue;                    \
  const i64 cell = boundary / cell_units;                               \
  cut_start = cell * cell_units;                                        \
  if (boundary == cut_start || boundary - stripe > cut_start) continue; \
  block = int(cell / (prob_n / kStockCols));                            \
  col_tile = int(cell % (prob_n / kStockCols));
#define SGL_WGMMA_CELL_ROWS()                                                                                  \
  const int row_block = block, expert = expert_ids[row_block];                                                 \
  const int blocks_here = kCutCells ? 1                                                                        \
                                    : (row_block + 2 < num_blocks && expert_ids[row_block + 2] == expert   ? 3 \
                                       : row_block + 1 < num_blocks && expert_ids[row_block + 1] == expert ? 2 \
                                                                                                           : 1);
#define SGL_WGMMA_OUTPUTS(FUSED, WIDE)                                                                           \
  bf16_t global_scale;                                                                                           \
  auto load_global_scale = [&]() {                                                                               \
    const u16 bits = ((const volatile u16*)(S2))[expert];                                                        \
    global_scale = *((const bf16_t*)(&bits));                                                                    \
  };                                                                                                             \
  auto store = [&](int first_row, int rows, int acc_row) {                                                       \
    store_wgmma<FUSED, Partition, WIDE, prob_n>(                                                                 \
        C, sh_a, sh_ids, acc, global_scale, n_tile, group, block16, lane, num_routes, first_row, rows, acc_row); \
  };
#define SGL_WGMMA_GATHER()                                                                        \
  input_map = wgmma_input_map(packed_input, size_k, dev::kTileRows, "input tensor map failed: "); \
  if (!input_is_packed)                                                                           \
    dev::gather_input<<<sms * 3, 256, 0, stream>>>(                                               \
        tensor_ptr<const bf16_t>(a),                                                              \
        tensor_ptr<bf16_t>(packed_input),                                                         \
        tensor_ptr<const int>(sorted_token_ids),                                                  \
        tensor_ptr<const int>(expert_ids),                                                        \
        tensor_ptr<const int>(pad_counts),                                                        \
        top_k,                                                                                    \
        size_m * top_k,                                                                           \
        size_k);
#define SGL_WGMMA_HOST_INIT()                                                                                          \
  DLDevice dl_device = wgmma_gemm_device(                                                                              \
      a, c, qweight, b_scales, global_scale, sorted_token_ids, expert_ids, pad_counts, top_k, size_m, size_n, size_k); \
  if (size_m == 0) return;                                                                                             \
  cudaStream_t stream = LaunchKernel::resolve_device(dl_device);                                                       \
  int sms = 0;                                                                                                         \
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));

#define SGL_WGMMA_FMA(ACC, FRAG, DESC) wgmma<Rows>(ACC, FRAG[s], DESC + 2 * s);
#define SGL_WGMMA_FMA_FIRST(ACC, FRAG, DESC)       \
  if (First && s == 0) {                           \
    wgmma_first<Rows>(ACC, FRAG[s], DESC + 2 * s); \
  } else {                                         \
    wgmma<Rows>(ACC, FRAG[s], DESC + 2 * s);       \
  }
#define SGL_WGMMA_ISSUE(OP, ACC, FRAG, DESC)                             \
  SGL_WG_ARRIVE();                                                       \
  _Pragma("unroll") for (int s = 0; s < 4; s++) {                        \
    if constexpr (kCutCells) {                                           \
      if (2 * pass + s / 2 < k_lo || 2 * pass + s / 2 >= k_hi) continue; \
    }                                                                    \
    OP(ACC, FRAG, DESC)                                                  \
  }                                                                      \
  SGL_WG_COMMIT();

#define SGL_WGMMA_KERNEL()                                                                                    \
  __global__ void __launch_bounds__(kThreads, (!kCutCells && TileRows == 64) ? 2 : 1) nvfp4_wgmma_moe_kernel( \
      SGL_WGMMA_INPUTS(SGL_WGMMA_PARAM) const __grid_constant__ CUtensorMap weight_map,                       \
      const __grid_constant__ CUtensorMap scale_map,                                                          \
      const __grid_constant__ CUtensorMap input_map,                                                          \
      bool fuse_dense)
#define SGL_WGMMA_HOST_PARAMS()                                                                              \
  TV a, TV c, TV packed_input, TV qweight, TV b_scales, TV global_scale, TV sorted_token_ids, TV expert_ids, \
      TV pad_counts, i64 top_k, i64 size_m, i64 size_n, i64 size_k, i64 stock_blocks_per_sm,

#define SGL_WGMMA_STEP(OP)                                                                         \
  const u32 addr = SGL_SMEM(sh_a + (kBuffers == 4 ? (pass & 3) : ring_slot(pass)) * kStageBytes);  \
  const u64 desc_even = ((1ull << 62) | (64ull << 32) | (addr >> 4)) + desc_rows,                  \
            desc_odd = desc_even + kTileRows * 8;                                                  \
  SGL_WGMMA_ISSUE(OP, acc, frag_even, desc_even)                                                   \
  SGL_WG_WAIT(1);                                                                                  \
  retire_wgmma<Partition, TileRows>(pass, group);                                                  \
  if (pass + kBuffers - 1 < pass1) fetch_w(pass + kBuffers - 1);                                   \
  decode_pass(pass, 1, frag_odd);                                                                  \
  SGL_WGMMA_ISSUE(OP, acc_odd, frag_odd, desc_odd)                                                 \
  SGL_WG_WAIT(1);                                                                                  \
  _Pragma("unroll") for (int s = 0; s < 4; s++) for (int i = 0; i < 4; i++) keep(frag_even[s][i]); \
  if (pass + 1 < pass1) decode_pass(pass + 1, 0, frag_even);

#define SGL_WGMMA_PRESERVE(PRESERVE)                      \
  if constexpr (Fused) {                                  \
    if (PRESERVE) return;                                 \
  } else if (fuse_dense && !PRESERVE)                     \
    return;                                               \
  if constexpr (kCutCells) {                              \
    if (!PRESERVE) return;                                \
  }                                                       \
  if constexpr (Partition) {                              \
    if (PRESERVE) return;                                 \
  }                                                       \
  if constexpr (!kCutCells && !kAdaptive && !Partition) { \
    if (!PRESERVE) return;                                \
  }
#define SGL_WGMMA_CELL_CUT()                                                                            \
  auto cell_is_cut = [&](int h, int c) -> bool {                                                        \
    return keep_cuts && last_cut((block + h) * block_units + (col_tile + c) * cell_units, k_tiles) > 0; \
  };
#define SGL_WGMMA_SCATTER(ROWS)                                                                      \
  __syncthreads();                                                                                   \
  for (int v = tid; v < ROWS * 16; v += kThreads) {                                                  \
    int r = v / 16, c = v % 16 * 8, id = sh_ids[r];                                                  \
    if (id < num_routes) ((int4*)(C + i64(id) * prob_n + n_tile + c))[0] = ((const int4*)(sh_a))[v]; \
  }

#define SGL_WGMMA_DEQUANT(INDEX, STRIDE)                                              \
  const u32 sq = *((const u32*)(sh_s + INDEX * kScaleBytes + sw)), q = sq << s_shift, \
            sb = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);                 \
  const u32 s0 = __byte_perm(sb, sb, 0x1010), s1 = __byte_perm(sb, sb, 0x3232);       \
  _Pragma("unroll") for (int s = 0; s < 4; s++) {                                     \
    decode_weights(                                                                   \
        *((const int*)(w + (2 * s + parity) * STRIDE)),                               \
        __shfl_sync(0xffffffff, s0, (lane & ~3) + s),                                 \
        __shfl_sync(0xffffffff, s1, (lane & ~3) + s),                                 \
        a[s]);                                                                        \
  }

namespace device::wgmma_prefill {
const int kTileRows = 192, kBlockRows = 64, kTileCols = 128, kStockCols = 128, kThreads = 256, kChunkK = 128;
const int kWeightBytes = 8 * (kTileCols / 2) * 16, kScaleBytes = 8 * kTileCols,
          kSumBytes = kThreads * (kBlockRows / 2) * 4;

template <int Rows>
struct WgmmaOp;
#define SGL_WGMMA_OP(N)                                                                                           \
  template <>                                                                                                     \
  struct WgmmaOp<N> {                                                                                             \
    using type =                                                                                                  \
        cute::SM90::GMMA::MMA_64x##N##x16_F32BF16BF16_RS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>; \
  };
SGL_WGMMA_OP(16)
SGL_WGMMA_OP(32)
SGL_WGMMA_OP(48)
SGL_WGMMA_OP(64)
SGL_WGMMA_OP(128)
SGL_WGMMA_OP(192)
#undef SGL_WGMMA_OP

template <int Rows, bool First, size_t... I>
SGL_DEVICE void wgmma_impl(float* d, const u32* a, u64 desc_b, std::index_sequence<I...>) {
  if constexpr (First) {
    CUTE_UNROLL
    for (int i = 0; i < Rows / 2; ++i)
      asm volatile("" : "=f"(d[i]));
  }
  WgmmaOp<Rows>::type::fma(
      a[0],
      a[1],
      a[2],
      a[3],
      desc_b,
      d[I]...,
      First ? cute::SM90::GMMA::ScaleOut::Zero : cute::SM90::GMMA::ScaleOut::One);
}
template <int Rows>
SGL_DEVICE void wgmma(float* d, const u32* a, u64 desc_b) {
  wgmma_impl<Rows, false>(d, a, desc_b, std::make_index_sequence<Rows / 2>{});
}
template <int Rows>
SGL_DEVICE void wgmma_first(float* d, const u32* a, u64 desc_b) {
  wgmma_impl<Rows, true>(d, a, desc_b, std::make_index_sequence<Rows / 2>{});
}

SGL_DEVICE float silu_mul(float gate, float up) {
  float out;
  asm("{\n\t.reg .f32 t;\n\tmul.ftz.f32 t,%1,0fBFB8AA3B;\n\tex2.approx.ftz.f32 t,t;\n\tadd.ftz.f32 "
      "t,t,0f3F800000;\n\tdiv.approx.ftz.f32 t,%1,t;\n\t"
      "mul.ftz.f32 %0,t,%2;\n\t}"
      : "=f"(out)
      : "f"(gate), "f"(up));
  return out;
}

SGL_DEVICE u32 ring_slot(u32 value) {
  u32 high;
  asm("mul.hi.u32 %0,%1,%2;" : "=r"(high) : "r"(value), "r"(0xAAAAAAABu));
  return value - (high >> 1) * 3;
}

template <bool Partition, int TileRows>
SGL_DEVICE void retire_wgmma(int pass, int group) {
  if constexpr (Partition && TileRows == 192) {
    const int retire = 1 + ring_slot(pass);
    if (group == 0)
      asm volatile("bar.sync %0,256;" ::"r"(retire) : "memory");
    else
      asm volatile("bar.arrive %0,256;" ::"r"(retire) : "memory");
  } else
    __syncthreads();
}
SGL_DEVICE void barrier_init(u64* ptr) {
  u32 addr = SGL_SMEM(ptr);
  SGL_MBAR_INIT(addr);
}
SGL_DEVICE void barrier_wait(u64* ptr, int phase) {
  u32 addr = SGL_SMEM(ptr);
  asm volatile("{.reg .pred p;WAIT: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1;@!p bra WAIT;}" ::"r"(addr),
               "r"(phase)
               : "memory");
}
SGL_DEVICE void tma_weights(void* dst, const CUtensorMap* map, int x, int y, u64* barrier) {
  u32 addr = SGL_SMEM(dst), bar = SGL_SMEM(barrier);
  asm volatile(SGL_TMA_LOAD(2) "[%0],[%1,{%2,%3}],[%4];" ::"r"(addr), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

SGL_DEVICE void tma_input(void* dst, const CUtensorMap* map, int pass, int row, u64* barrier) {
  const u32 addr = SGL_SMEM(dst), bar = SGL_SMEM(barrier);
  asm volatile(SGL_TMA_LOAD(3) "[%0],[%1,{%3,%2,0}],[%4];" ::"r"(addr), "l"(map), "r"(row), "r"(16 * pass), "r"(bar)
               : "memory");
}

SGL_DEVICE void tma_paired(void* dst, const CUtensorMap* map, int col, int k, int expert, u64* barrier) {
  u32 addr = SGL_SMEM(dst), bar = SGL_SMEM(barrier);
  asm volatile(SGL_TMA_LOAD(5, "tile.") "[%0],[%1,{%2,%3,%4,%5,%6}],[%7];" ::"r"(addr),
               "l"(map),
               "r"(0),
               "r"(col),
               "r"(0),
               "r"(k),
               "r"(expert),
               "r"(bar)
               : "memory");
}

SGL_DEVICE void keep(u32& reg) {
  asm volatile("" : "+r"(reg)::"memory");
}

SGL_DEVICE void keep(float& reg) {
  asm volatile("" : "+f"(reg)::"memory");
}

SGL_DEVICE void decode_weights(int w_quant, u32 s0_bits, u32 s1_bits, u32* a) {
  using marlin::dequant;
  bf16x2_t frag_b0[2], frag_b1[2];

  dequant<bf16x2_t, host::kFE2M1f.id(), true>(w_quant << 8, frag_b0);
  dequant<bf16x2_t, host::kFE2M1f.id(), true>(w_quant, frag_b1);

  const bf16x2_t s0 = *((const bf16x2_t*)(&s0_bits)), s1 = *((const bf16x2_t*)(&s1_bits));
  frag_b0[0] = __hmul2(frag_b0[0], s0);
  frag_b0[1] = __hmul2(frag_b0[1], s0);
  frag_b1[0] = __hmul2(frag_b1[0], s1);
  frag_b1[1] = __hmul2(frag_b1[1], s1);

  a[0] = *((const u32*)(&frag_b0[0]));
  a[1] = *((const u32*)(&frag_b1[0]));
  a[2] = *((const u32*)(&frag_b0[1]));
  a[3] = *((const u32*)(&frag_b1[1]));
}

template <bool Fused, bool Partition, bool WideK, int prob_n>
SGL_DEVICE void store_wgmma(
    bf16_t* C,
    u8* sh_a,
    const int* sh_ids,
    const float* acc,
    bf16_t global_scale,
    int n_tile,
    int group,
    int block16,
    int lane,
    int num_routes,
    int first_row,
    int rows,
    int acc_row) {
  const int col = n_tile + 64 * group + 16 * block16 + lane / 4;

  CUTE_UNROLL
  for (int i = 0; i < kBlockRows / 8; i++) {
    if (8 * i >= rows) break;
    CUTE_UNROLL
    for (int p = 0; p < 2; p++) {
      const int id = Fused ? 0 : sh_ids[first_row + 8 * i + 2 * (lane % 4) + p];
      if (Fused || Partition || id < num_routes) {
        bf16_t* out;
        int next_column = 8;
        if constexpr (Fused) {
          int row = first_row + 8 * i + 2 * (lane % 4) + p;
          out = ((bf16_t*)(sh_a)) + row * 128 + ((col - n_tile) ^ ((row & 7) * 8));
          next_column = (row & 1) ? -8 : 8;
        } else if constexpr (Partition)
          out = ((bf16_t*)(sh_a)) + (first_row + 8 * i + 2 * (lane % 4) + p) * 128 + col - n_tile;
        else
          out = C + i64(id) * prob_n + col;
        if constexpr (WideK) {
          out[0] = __hmul(__float2bfloat16(acc[acc_row / 2 + 4 * i + p]), global_scale);
          out[next_column] = __hmul(__float2bfloat16(acc[acc_row / 2 + 4 * i + 2 + p]), global_scale);
        } else {
          const bf16x2_t rounded =
              __floats2bfloat162_rn(acc[acc_row / 2 + 4 * i + p], acc[acc_row / 2 + 4 * i + 2 + p]);
          const bf16x2_t scaled = __hmul2(rounded, __bfloat162bfloat162(global_scale));
          out[0] = __low2bfloat16(scaled);
          out[next_column] = __high2bfloat16(scaled);
        }
      }
    }
  }
}

// Compute the routed expert tile for this block.
template <
    bool kCutCells,
    int prob_n,
    int prob_k,
    bool kAdaptive,
    int TileRows = 192,
    bool Partition = 0,
    bool Fused = 0>
SGL_WGMMA_KERNEL() {
#ifdef SGL_MOE_PEER_OUTPUT
  C = *reinterpret_cast<bf16_t* const*>(pad_counts + 98);
#endif
  const int kBuffers = (!kCutCells && TileRows == 64) ? 4 : 3, kChunkBuffers = kBuffers;
  const bool WideWeights = !kCutCells && Partition && TileRows == 192;
  const int kStoredWeightBytes = WideWeights ? 4 * kWeightBytes : kBuffers * kWeightBytes;
  const int kStoredScaleBytes = WideWeights ? 4 * kScaleBytes : kBuffers * kScaleBytes;
  const bool keep_early = i64(pad_counts[0] / 64) * (prob_n / 128) < 2ll * stock_grid;
  SGL_WGMMA_PRESERVE(keep_early)
  const int kTileRows = TileRows, kStageBytes = kTileRows * 256;
  SGL_WGMMA_STATE(kStoredWeightBytes, kStoredScaleBytes, 96, kBuffers + (WideWeights ? 2 : 0))

  if (tid < 32) {
    int first = pad_counts[1 + tid], end = first + pad_counts[33 + tid];
    int count = tid < num_experts ? (end - first + TileRows / 64 - 1) / (TileRows / 64) : 0, tails2 = 0, tails1 = 0;
    if constexpr (Partition) {
      int blocks = tid < num_experts ? end - first : 0;
      count = blocks / 3;
      tails2 = blocks % 3 == 2;
      tails1 = blocks % 3 == 1;
    }
    sh_first[tid] = first;
    CUTE_UNROLL
    for (int offset = 1; offset < 32; offset *= 2) {
      int prev = __shfl_up_sync(0xffffffff, count, offset), prev2 = __shfl_up_sync(0xffffffff, tails2, offset),
          prev1 = __shfl_up_sync(0xffffffff, tails1, offset);
      if (tid >= offset) {
        count += prev;
        tails2 += prev2;
        tails1 += prev1;
      }
    }
    sh_prefix[tid] = count;
    sh_prefix[32 + tid] = tails2;
    sh_prefix[64 + tid] = tails1;
  }
  SGL_WGMMA_GRID()

  const bool keep_cuts = (TileRows == 64 && kAdaptive) ? (stripe < 2 * cell_units)
                                                       : (i64(num_local) * (prob_n / kStockCols) < 2ll * stock_grid);
  if constexpr (kCutCells && TileRows == 64 && kAdaptive) {
    if (!keep_cuts) return;
  }
  SGL_WGMMA_PRESERVE(keep_cuts)
  int num_work = kCutCells ? stock_grid - 1 : num_slots;

  int work3 = 0, work2 = 0, skip2 = 0, skip1 = 0;
  if constexpr (Partition) {
    const int slots = TileRows == 64 ? gridDim.x / 2 : gridDim.x, all3 = sh_prefix[31] * n_tiles,
              all2 = sh_prefix[63] * n_tiles, all1 = sh_prefix[95] * n_tiles;
    const int idle3 = (all3 + slots - 1) / slots * slots - all3, two_in_three = min(idle3, all2),
              one_in_three = min(idle3 - two_in_three, all1);
    const int left2 = all2 - two_in_three, idle2 = (left2 + slots - 1) / slots * slots - left2,
              one_in_two = min(idle2, all1 - one_in_three);
    int work1;
    if constexpr (TileRows == 192) {
      work3 = all3;
      work2 = two_in_three;
      work1 = one_in_three;
    } else if constexpr (TileRows == 128) {
      work2 = left2;
      skip2 = two_in_three;
      work1 = one_in_two;
      skip1 = one_in_three;
    } else {
      work1 = all1 - one_in_three - one_in_two;
      skip1 = one_in_three + one_in_two;
    }
    num_work = work3 + work2 + work1;
  }
  for (int work = blockIdx.x; work < num_work; work += gridDim.x) {
    int block, col_tile;
    i64 cut_start = 0;
    if (kCutCells) {
      SGL_WGMMA_CUT_CELL()
    } else {
      int item = work;
      const int* prefix = sh_prefix;
      if constexpr (Partition) {
        if (work >= work3 + work2) {
          item = work - work3 - work2 + skip1;
          prefix = sh_prefix + 64;
        } else if (work >= work3) {
          item = work - work3 + skip2;
          prefix = sh_prefix + 32;
        }
      }
      const int tile = item / n_tiles, lane_end = ((const volatile int*)(prefix))[lane];
      const int lo = __popc(__ballot_sync(0xffffffff, lane_end <= tile)),
                prev = lo ? __shfl_sync(0xffffffff, lane_end, lo - 1) : 0;
      block = sh_first[lo] + (Partition ? 3 : TileRows / 64) * (tile - prev);
      if constexpr (Partition) {
        if (prefix != sh_prefix) block = sh_first[lo] + 3 * (sh_prefix[lo] - (lo ? sh_prefix[lo - 1] : 0));
      }
      col_tile = item % n_tiles;
    }
    SGL_WGMMA_CELL_ROWS()

    const int n_tile = col_tile * (Fused ? kTileCols / 2 : kTileCols);

    __syncthreads();
    if constexpr (!Fused) {
      if (tid < kTileRows) {
        const int id = tid < blocks_here * kBlockRows ? sorted_ids[row_block * kBlockRows + tid] : num_routes;
        sh_ids[tid] = id;
      }
      __syncthreads();
    }

    const int n_rows = kCutCells ? 64 : (kAdaptive ? min(blocks_here, TileRows / 64) * 64 : TileRows);

    const int live_rows = Partition ? min(blocks_here * 64, n_rows) : n_rows;
    auto fetch_w = [&](int pass) {
      if (tid == 0) {
        const int slot = (kBuffers == 4 ? (pass & 3) : ring_slot(pass));
        u64* bar = barriers + slot;
        const u32 addr = SGL_SMEM(bar);
        SGL_MBAR_EXPECT(addr, WideWeights ? kStageBytes : kWeightBytes + kScaleBytes + kStageBytes);
        const int y = expert * (prob_k / 16) + 8 * pass;
        tma_input(sh_a + slot * kStageBytes, &input_map, pass, block * kBlockRows, bar);
        if constexpr (WideWeights) {
          if ((pass & 1) == 0) {
            const int ws = (pass >> 1) & 1;
            u64* wb = barriers + kBuffers + ws;
            const u32 wa = SGL_SMEM(wb);
            SGL_MBAR_EXPECT(wa, 2 * (kWeightBytes + kScaleBytes));
            if constexpr (Fused) {
              tma_paired(sh_w + ws * 2 * kWeightBytes, &weight_map, col_tile, 8 * pass, expert, wb);
              tma_paired(sh_s + ws * 2 * kScaleBytes, &scale_map, col_tile, 8 * pass, expert, wb);
            } else {
              tma_weights(sh_w + ws * 2 * kWeightBytes, &weight_map, n_tile, y, wb);
              tma_weights(sh_s + ws * 2 * kScaleBytes, &scale_map, n_tile, y, wb);
            }
          }
        } else if constexpr (Fused) {
          tma_paired(sh_w + slot * kWeightBytes, &weight_map, col_tile, 8 * pass, expert, bar);
          tma_paired(sh_s + slot * kScaleBytes, &scale_map, col_tile, 8 * pass, expert, bar);
        } else {
          tma_weights(sh_w + slot * kWeightBytes, &weight_map, n_tile, y, bar);
          tma_weights(sh_s + slot * kScaleBytes, &scale_map, n_tile, y, bar);
        }
      }
    };
    int phase0 = 0;
    auto wait_w = [&](int pass) {
      barrier_wait(
          barriers + (kBuffers == 4 ? (pass & 3) : ring_slot(pass)),
          (((pass - phase0) / kBuffers) & 1) ^ ((phases >> (kBuffers == 4 ? (pass & 3) : ring_slot(pass))) & 1));
    };

    const int w_rd = ((32 * group + lane) * 4 + block16) * 4, s_rd = 64 * group + 8 * (lane / 4) + 4 * (block16 / 2),
              s_shift = (block16 % 2) ? 0 : 8;
    auto decode_pass = [&](int pass, int parity, u32(*a)[4]) {
      if (parity == 0) {
        wait_w(pass);
        if constexpr (WideWeights) {
          if ((pass & 1) == 0) barrier_wait(barriers + kBuffers + ((pass >> 1) & 1), (pass >> 2) & 1);
        }
      }
      const int w_slot = WideWeights ? (pass & 3) : (kBuffers == 4 ? (pass & 3) : ring_slot(pass));
      const u8* w = sh_w + w_slot * kWeightBytes + w_rd;
      const int off = s_rd + (2 * (lane % 4) + parity) * (kScaleBytes / 8),
                sw = off ^ ((off & (Fused ? 0x180 : 0x380)) >> 3);
      SGL_WGMMA_DEQUANT(w_slot, (kWeightBytes / 8))
    };

    float acc[kTileRows / 2], acc_odd[kTileRows / 2];
    u32 frag_even[4][4], frag_odd[4][4];

    SGL_WGMMA_OUTPUTS(Fused, false)

    auto run = [&]<int Rows>(int k_lo, int k_hi, u32 desc_rows) __attribute__((always_inline)) {
      const int pass0 = k_lo / 2, pass1 = (k_hi + 1) / 2;
      phase0 = pass0;
      CUTE_UNROLL
      for (int i = 0; i < kTileRows / 2; i++) {
        if constexpr (kCutCells) {
          acc[i] = 0.0f;
          acc_odd[i] = 0.0f;
        }
      }
      __syncthreads();
      fetch_w(pass0);
      if (pass0 + 1 < pass1) fetch_w(pass0 + 1);
      if constexpr (kBuffers == 4) {
        if (pass0 + 2 < pass1) fetch_w(pass0 + 2);
      }

      decode_pass(pass0, 0, frag_even);
      if constexpr (!kCutCells) {
        auto step = [&]<bool First>(int pass) __attribute__((always_inline)) { SGL_WGMMA_STEP(SGL_WGMMA_FMA_FIRST) };
        step.template operator()<true>(pass0);
#pragma unroll(TileRows == 64 ? 4 : 8)
        for (int pass = pass0 + 1; pass < pass1; pass++)
          step.template operator()<false>(pass);
      } else {
#pragma unroll(TileRows <= 128 ? 4 : 8)
        for (int pass = pass0; pass < pass1; pass++) {
          SGL_WGMMA_STEP(SGL_WGMMA_FMA)
        }
      }
      SGL_WG_WAIT(0);
      CUTE_UNROLL
      for (int slot = 0; slot < kBuffers; slot++) {
        const int visits = (pass1 + kBuffers - 1 - slot) / kBuffers - (pass0 + kBuffers - 1 - slot) / kBuffers;
        phases ^= (visits & 1) << slot;
      }

      CUTE_UNROLL
      for (int i = 0; i < kTileRows / 2; i++)
        if (i < Rows / 2) acc[i] += acc_odd[i];
    };

    if (!kCutCells) {
      int mma_rows = n_rows;
      if constexpr (Fused && TileRows == 64) {
        const int valid = pad_counts[65 + expert] - (row_block - sh_first[expert]) * 64;
        mma_rows = valid <= 16 ? 16 : valid <= 32 ? 32 : valid <= 48 ? 48 : 64;
        if (mma_rows == 16)
          run.template operator()<16>(0, k_tiles, 0);
        else if (mma_rows == 32)
          run.template operator()<32>(0, k_tiles, 0);
        else if (mma_rows == 48)
          run.template operator()<48>(0, k_tiles, 0);
        else
          run.template operator()<64>(0, k_tiles, 0);
      } else {
        if (n_rows == 64)
          run.template operator()<64>(0, k_tiles, 0);
        else if (n_rows == 128)
          run.template operator()<128>(0, k_tiles, 0);
        else
          run.template operator()<192>(0, k_tiles, 0);
      }

      load_global_scale();
      SGL_WGMMA_CELL_CUT()
      if (!cell_is_cut(0, stock_col)) store(0, mma_rows < kBlockRows ? mma_rows : kBlockRows, 0);
      if (live_rows > kBlockRows && !cell_is_cut(1, stock_col))
        store(kBlockRows, min(kBlockRows, mma_rows - kBlockRows), kBlockRows);
      if (live_rows > 2 * kBlockRows && !cell_is_cut(2, stock_col)) store(2 * kBlockRows, kBlockRows, 2 * kBlockRows);
      if constexpr (Partition && !Fused) {
        SGL_WGMMA_SCATTER(live_rows)
      }
      if constexpr (Fused) {
        __syncthreads();
        const int real_count = ((const volatile int*)(pad_counts))[65 + expert],
                  valid_rows = real_count - (row_block - sh_first[expert]) * 64;
        for (int v = tid; v < live_rows * 8; v += kThreads) {
          const int r = v / 8, c = v % 8 * 8;
          int4 gate = {0, 0, 0, 0};
          if (r < valid_rows) {
            gate = ((const int4*)(sh_a))[r * 16 + ((c / 8) ^ (r & 7))];
            int4 up = ((const int4*)(sh_a))[r * 16 + ((c / 8) ^ (r & 7)) + 8];
            bf16_t* g = ((bf16_t*)(&gate));
            const bf16_t* u = ((const bf16_t*)(&up));
            CUTE_UNROLL
            for (int j = 0; j < 8; j++) {
              g[j] = __float2bfloat16(silu_mul(__bfloat162float(g[j]), __bfloat162float(u[j])));
            }
          }
          const int feature = n_tile + c,
                    packed = ((feature / 16) % 2) * (prob_n / 4) + (feature / 32) * 16 + feature % 16;
          ((int4*)(C + i64(block * 64 + r) * (prob_n / 2) + packed))[0] = gate;
        }
      }
    } else {
      SGL_WGMMA_CUT_SUM()
    }
  }
}

// Gather the routed rows into the packed input layout.
__global__ void gather_input(
    const bf16_t* input,
    bf16_t* packed,
    const int* ids,
    const int* experts,
    const int* padded,
    int topk,
    int routes,
    int K) {
  int rows = padded[0];
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    int id = ids[row];
    for (int vec = threadIdx.x; vec < K / 8; vec += blockDim.x) {
      int dst = (vec / 4) * 2 + vec % 2 + ((vec / 2) % 2) * (K / 16);
      int4 value = {0, 0, 0, 0};
      if (id < routes) value = ((const int4*)(input))[i64(id / topk) * (K / 8) + vec];
      ((int4*)(packed))[i64(row) * (K / 8) + dst] = value;
    }
  }
}
}  // namespace device::wgmma_prefill

inline CUresult encode_wgmma_weight_map(
    CUtensorMap* map, void* data, CUtensorMapDataType type, i64 size_n, i64 cells, u64 elem_size, u32 height) {
  u64 dims[2] = {u64(size_n), u64(cells)}, strides[1] = {u64(size_n) * elem_size};
  u32 box[2] = {device::wgmma_prefill::kTileCols, height};
  return host::encode_tma(map, 2, data, dims, strides, box, elem_size == 1 ? 128 : 0, true, type);
}

inline CUtensorMap wgmma_input_map(TV input, i64 size_k, u32 rows, const char* message) {
  u64 dims[3] = {u64(size_k / 8), u64(input.numel() / size_k), 2}, strides[2] = {u64(size_k * 2), u64(size_k)};
  u32 box[3] = {16, rows, 2};
  CUtensorMap map;
  auto result =
      host::encode_tma(&map, 3, input.data_ptr(), dims, strides, box, 128, true, CU_TENSOR_MAP_DATA_TYPE_UINT64);
  host::RuntimeCheck(result == CUDA_SUCCESS, message, int(result));
  return map;
}

inline DLDevice wgmma_gemm_device(
    TV a,
    TV c,
    TV qweight,
    TV b_scales,
    TV global_scale,
    TV sorted_token_ids,
    TV expert_ids,
    TV pad_counts,
    i64 top_k,
    i64 size_m,
    i64 size_n,
    i64 size_k) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  SGL_CHECK_TENSOR(bf16_t, a, device, size_m, size_k);
  SGL_CHECK_TENSOR(bf16_t, c, device, size_m * top_k, size_n);
  SGL_CHECK_TENSOR(int, sorted_token_ids, device, -1);
  SGL_CHECK_TENSOR(int, expert_ids, device, -1);
  device.verify(qweight.device());
  device.verify(b_scales.device());
  device.verify(global_scale.device());
  device.verify(pad_counts.device());
  RuntimeCheck(qweight.is_contiguous() && b_scales.is_contiguous(), "weights and scales must be contiguous");
  RuntimeCheck(
      size_k % device::wgmma_prefill::kChunkK == 0,
      "size_k = ",
      size_k,
      " is not a multiple of ",
      device::wgmma_prefill::kChunkK);
  RuntimeCheck(
      size_n % device::wgmma_prefill::kTileCols == 0,
      "size_n = ",
      size_n,
      " is not a multiple of ",
      device::wgmma_prefill::kTileCols);
  RuntimeCheck(qweight.dim() == 3 && qweight.size(1) * 16 == size_k && qweight.size(2) == 2 * size_n, "weight shape");
  RuntimeCheck(b_scales.dim() == 3 && b_scales.size(1) * 16 == size_k && b_scales.size(2) == size_n, "scale shape");
  RuntimeCheck(
      sorted_token_ids.size(0) <= expert_ids.size(0) * device::wgmma_prefill::kBlockRows,
      "expert_ids is shorter than the row blocks");
  return device.unwrap();
}

template <int ProbN, int ProbK, bool Adaptive, bool Fusion = 0>
inline void nvfp4_wgmma_moe_gemm(SGL_WGMMA_HOST_PARAMS() i64 input_is_packed, i64 tile_choice) {
  using namespace host;
  namespace dev = device::wgmma_prefill;

  SGL_WGMMA_HOST_INIT()

  CUtensorMap weight_map, scale_map, weight_wide, scale_wide, input_map;
  auto encode_map = [&](CUtensorMap * map, void* data, CUtensorMapDataType type, u64 elem_size, u32 height = 8)
      SGL_WGMMA_MAP_BODY(height);
  SGL_WGMMA_WEIGHT_MAPS()

  encode_map(&weight_wide, qweight.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, 8, 16);
  encode_map(&scale_wide, b_scales.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, 16);

  SGL_WGMMA_GATHER()

  CUtensorMap fused_weight, fused_scale, fused_weight_wide, fused_scale_wide;
  if constexpr (Fusion) {
    const u64 dims[5] = {64, u64(size_n / 128), 2, u64(size_k / 16), u64(qweight.size(0))};
    const u64 ws[4] = {512, u64(size_n * 4), u64(size_n * 8), u64(size_n * 8 * size_k / 16)};
    const u64 ss[4] = {64, u64(size_n / 2), u64(size_n), u64(size_n * size_k / 16)};
    auto encode = [&](CUtensorMap* map, void* data, CUtensorMapDataType type, const u64* strides, u32 height = 8) {
      u32 wide_box[5] = {64, 1, 2, height, 1};
      auto result = host::encode_tma(
          map, 5, data, dims, strides, wide_box, type == CU_TENSOR_MAP_DATA_TYPE_UINT8 ? 64 : 0, true, type);
      RuntimeCheck(result == CUDA_SUCCESS, "paired tensor map failed");
    };
    encode(&fused_weight, qweight.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, ws);
    encode(&fused_scale, b_scales.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, ss);
    encode(&fused_weight_wide, qweight.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, ws, 16);
    encode(&fused_scale_wide, b_scales.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, ss, 16);
  }
  auto launch = [&](auto kernel, int tile_rows = 192, bool fused = 0, bool cut = 0, bool wide_weights = 0) {
    const int tile_shared =
        ((!cut && tile_rows == 64) ? 4 : 3) * (tile_rows * 256 + dev::kWeightBytes + dev::kScaleBytes) + tile_rows * 4 +
        (cut ? dev::kSumBytes : 0) + 1568 + (wide_weights ? dev::kWeightBytes + dev::kScaleBytes + 16 : 0);
    CUtensorMap tile_input_map = input_map;
    if (tile_rows != 192) tile_input_map = wgmma_input_map(packed_input, size_k, tile_rows, "tail tensor map failed: ");
    SGL_MAX_SMEM(kernel, tile_shared);
    kernel<<<sms*(tile_rows == 64 ? 2 : 1), dev::kThreads, tile_shared, stream>>>(
        SGL_WGMMA_INPUTS(SGL_WGMMA_VALUE) fused ? (wide_weights ? fused_weight_wide : fused_weight)
                                                : (wide_weights ? weight_wide : weight_map),
        fused ? (wide_weights ? fused_scale_wide : fused_scale) : (wide_weights ? scale_wide : scale_map),
        tile_input_map,
        Fusion);
  };
  if constexpr (Fusion) {
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, false, 192, true, true>, 192, true, false, true);
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, false, 128, true, true>, 128, true);
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, false, 64, true, true>, 64, true);
  }
  if constexpr (!Adaptive && !Fusion) {
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, false, 192, true>, 192, false, false, true);
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, false, 128, true>, 128);
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, false, 64, true>, 64);
  }
  if (tile_choice == -2) return;
  launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, Adaptive>);
  launch(dev::nvfp4_wgmma_moe_kernel<true, ProbN, ProbK, Adaptive>, 192, false, true);
}

namespace device::wgmma_prefill {
// Build the expert-sorted route metadata.
__global__ void route_histogram(
    const int* ids, const int* expert_map, int* mapped_ids, int* hist, int routes, int experts, bool mapping) {
  __shared__ int counts[32];
  if (threadIdx.x < 32) counts[threadIdx.x] = 0;
  __syncthreads();
  CUTE_UNROLL
  for (int i = 0; i < 4; i++) {
    int r = blockIdx.x * 1024 + threadIdx.x + i * 256;
    if (r < routes) {
      int e = ids[r];
      if (mapping) e = e < 0 ? -1 : expert_map[e];
      mapped_ids[r] = e;
      if (e >= 0 && e < experts) atomicAdd(counts + e, 1);
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) hist[blockIdx.x * 32 + threadIdx.x] = counts[threadIdx.x];
}
// Build the expert-sorted route metadata.
__global__ void
route_prefix(const int* hist, int* cursors, int* sorted, int* exids, int* padded, int routes, int chunks, int experts) {
  __shared__ int starts[33];
  __shared__ int sums[256];
  const int tid = threadIdx.x;
  int subtotal = 0;
  for (int c = tid / 32; c < chunks; c += 8)
    subtotal += hist[c * 32 + tid % 32];
  sums[tid] = subtotal;
  __syncthreads();
  if (tid < 32) {
    int n = 0;
    CUTE_UNROLL
    for (int w = 0; w < 8; w++)
      n += sums[w * 32 + tid];
    int total = (n + 63) / 64 * 64, prefix = total;
    CUTE_UNROLL
    for (int d = 1; d < 32; d *= 2) {
      int prev = __shfl_up_sync(0xffffffff, prefix, d);
      if (tid >= d) prefix += prev;
    }
    int start = prefix - total;
    starts[tid] = start;
    cursors[tid] = start;
    padded[1 + tid] = start / 64;
    padded[33 + tid] = total / 64;
    padded[65 + tid] = n;
    if (tid == 31) {
      starts[32] = prefix;
      padded[0] = prefix;
    }
    for (int i = n; i < total; i++)
      sorted[start + i] = routes;
  }
  __syncthreads();
  for (int b = tid; b < starts[32] / 64; b += blockDim.x) {
    int lo = 0, hi = experts;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (starts[mid + 1] <= b * 64)
        lo = mid + 1;
      else
        hi = mid;
    }
    exids[b] = lo;
  }
}
// Build the expert-sorted route metadata.
__global__ void route_scatter(const int* ids, int* cursors, int* sorted, int routes, int experts) {
  const int lane = threadIdx.x % 32;
  const unsigned less = (1u << lane) - 1;
  CUTE_UNROLL
  for (int i = 0; i < 4; i++) {
    int r = blockIdx.x * 1024 + threadIdx.x + i * 256, e = r < routes ? ids[r] : -1;
    unsigned active = __ballot_sync(0xffffffff, e >= 0 && e < experts);
    if (e >= 0 && e < experts) {
      unsigned peers = __match_any_sync(active, e);
      int lead = __ffs(peers) - 1, base = 0;
      if (lane == lead) base = atomicAdd(cursors + e, __popc(peers));
      base = __shfl_sync(peers, base, lead);
      sorted[base + __popc(peers & less)] = r;
    }
  }
}
// Apply activation to the selected routed expert rows.
__global__ void activate_routes(
    const bf16_t* __restrict__ x,
    bf16_t* __restrict__ y,
    const int* sorted,
    const int* exids,
    const int* padded,
    int routes,
    int hidden,
    bool fused,
    int grid) {
  if (fused && i64(padded[0] / 64) * (2 * hidden / 128) >= 2ll * grid) return;
  for (int slot = blockIdx.x; slot < padded[0]; slot += gridDim.x) {
    int r = sorted[slot];
    for (int col = threadIdx.x * 8; col < hidden; col += blockDim.x * 8) {
      int4 gate = {0, 0, 0, 0}, up = {0, 0, 0, 0};
      if (r < routes) {
        gate = *((const int4*)(x + (i64)r * hidden * 2 + col));
        up = *((const int4*)(x + (i64)r * hidden * 2 + hidden + col));
      }
      int4 out;
      const bf16_t *g = ((const bf16_t*)(&gate)), *u = ((const bf16_t*)(&up));
      bf16_t* o = ((bf16_t*)(&out));
      CUTE_UNROLL
      for (int j = 0; j < 8; j++) {
        o[j] = __float2bfloat16(silu_mul(__bfloat162float(g[j]), __bfloat162float(u[j])));
      }
      const int vec = col / 8, packed_vec = (vec / 4) * 2 + vec % 2 + ((vec / 2) % 2) * (hidden / 16);
      ((int4*)(y))[(i64)slot * (hidden / 8) + packed_vec] = out;
    }
  }
}
}  // namespace device::wgmma_prefill
inline void nvfp4_wgmma_moe_route(
    TV ids,
    TV expert_map,
    TV mapped_ids,
    TV hist,
    TV cursors,
    TV sorted,
    TV exids,
    TV padded,
    i64 experts,
    bool mapping) {
  auto stream = host::LaunchKernel::resolve_device(ids.device());
  int routes = ids.numel(), chunks = (routes + 1023) / 1024;
  device::wgmma_prefill::route_histogram<<<chunks, 256, 0, stream>>>(
      tensor_ptr<const int>(ids),
      tensor_ptr<const int>(expert_map),
      tensor_ptr<int>(mapped_ids),
      tensor_ptr<int>(hist),
      routes,
      experts,
      mapping);
  device::wgmma_prefill::route_prefix<<<1, 256, 0, stream>>>(
      tensor_ptr<const int>(hist),
      tensor_ptr<int>(cursors),
      tensor_ptr<int>(sorted),
      tensor_ptr<int>(exids),
      tensor_ptr<int>(padded),
      routes,
      chunks,
      experts);
  device::wgmma_prefill::route_scatter<<<chunks, 256, 0, stream>>>(
      tensor_ptr<const int>(mapped_ids), tensor_ptr<int>(cursors), tensor_ptr<int>(sorted), routes, experts);
}
inline void nvfp4_wgmma_moe_activate(TV x, TV y, TV sorted, TV exids, TV padded, bool fused) {
  auto stream = host::LaunchKernel::resolve_device(x.device());
  int sms = 0;
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.device().device_id));
  device::wgmma_prefill::activate_routes<<<sms * 4, 256, 0, stream>>>(
      tensor_ptr<const bf16_t>(x),
      tensor_ptr<bf16_t>(y),
      tensor_ptr<const int>(sorted),
      tensor_ptr<const int>(exids),
      tensor_ptr<const int>(padded),
      x.size(0),
      y.size(1),
      fused,
      sms * 2);
}

namespace device::wgmma_prefill {
// Copy expert outputs through the fallback layout.
__global__ void copy_fallback(const int4* input, int4* output, const int* padded, int hidden, int grid) {
  if (i64(padded[0] / 64) * (2 * hidden / 128) >= 2ll * grid) return;
  const i64 count = i64(padded[0]) * (hidden / 8);
  for (i64 i = i64(blockIdx.x) * 256 + threadIdx.x; i < count; i += gridDim.x * 256)
    output[i] = input[i];
}
}  // namespace device::wgmma_prefill
inline void nvfp4_wgmma_moe_copy_fallback(TV input, TV output, TV padded) {
  int sms = 0;
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, input.device().device_id));
  auto stream = host::LaunchKernel::resolve_device(input.device());
  device::wgmma_prefill::copy_fallback<<<sms * 4, 256, 0, stream>>>(
      tensor_ptr<const int4>(input), tensor_ptr<int4>(output), tensor_ptr<const int>(padded), input.size(1), sms * 2);
}

namespace device::wgmma_prefill {
// Gather the routed rows into the packed input layout.
template <int H>
__global__ void __launch_bounds__(128, 1) norm_gather(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ y,
    const int* sorted,
    const int* padded,
    int routes,
    int topk,
    float eps,
    bool has_weight) {
  __shared__ float partial[4];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  for (int row = blockIdx.x; row < padded[0]; row += gridDim.x) {
    const int route = sorted[row];
    if (route < routes) {
      const bf16_t* source = x + i64(route / topk) * H;
      u64 saved[H / 512];
      float sum = 0.0f;
      CUTE_UNROLL
      for (int j = 0; j < H / 512; j++) {
        const int col = tid * 4 + j * 512;
        saved[j] = *((const u64*)(source + col));
        const bf16_t* v = ((const bf16_t*)(&saved[j]));
        CUTE_UNROLL
        for (int k = 0; k < 4; k++) {
          const float a = __bfloat162float(v[k]);
          sum = __fmaf_rn(a, a, sum);
        }
      }
      CUTE_UNROLL
      for (int offset = 16; offset; offset /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
      if (lane == 0) partial[warp] = sum;
      __syncthreads();
      if (tid == 0) {
        const float a = __fadd_rn(partial[0], partial[2]), b = __fadd_rn(partial[1], partial[3]);
        partial[0] = rsqrtf(__fadd_rn(__fdiv_rn(__fadd_rn(a, b), float(H)), eps));
      }
      __syncthreads();
      const float rstd = partial[0];
      CUTE_UNROLL
      for (int j = 0; j < H / 512; j++) {
        const int col = tid * 4 + j * 512;
        u64 result;
        const bf16_t* v = ((const bf16_t*)(&saved[j]));
        const u64 gamma_bits = has_weight ? *((const u64*)(w + col)) : 0;
        const bf16_t* gamma = ((const bf16_t*)(&gamma_bits));
        bf16_t* out = ((bf16_t*)(&result));
        CUTE_UNROLL
        for (int k = 0; k < 4; k++) {
          float z = __fmul_rn(rstd, __bfloat162float(v[k]));
          if (has_weight) z = __fmul_rn(__bfloat162float(gamma[k]), z);
          out[k] = __float2bfloat16_rn(z);
        }
        const int pc = col / 32 * 16 + col % 16 + (col / 16 % 2) * (H / 2);
        *((u64*)(y + i64(row) * H + pc)) = result;
      }
    } else {
      for (int col = tid * 4; col < H; col += 512) {
        const int pc = col / 32 * 16 + col % 16 + (col / 16 % 2) * (H / 2);
        *((u64*)(y + i64(row) * H + pc)) = 0;
      }
    }
    __syncthreads();
  }
}
}  // namespace device::wgmma_prefill
template <int H>
inline void
nvfp4_wgmma_moe_norm_gather(TV x, TV w, TV y, TV sorted, TV padded, i64 routes, i64 topk, double eps, bool has_weight) {
  int sms = 0;
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.device().device_id));
  auto stream = host::LaunchKernel::resolve_device(x.device());
  device::wgmma_prefill::norm_gather<H><<<sms * 16, 128, 0, stream>>>(
      tensor_ptr<const bf16_t>(x),
      tensor_ptr<const bf16_t>(w),
      tensor_ptr<bf16_t>(y),
      tensor_ptr<const int>(sorted),
      tensor_ptr<const int>(padded),
      routes,
      topk,
      eps,
      has_weight);
}

namespace device::wgmma_prefill_compact {
using namespace device::wgmma_prefill;

// Compute the routed expert tile for this block.
template <
    bool kCutCells,
    int prob_n,
    int prob_k,
    int TileRows = 192,
    bool Partition = 0,
    int PairMode = 0,
    bool WideK = 0>
SGL_WGMMA_KERNEL() {
  const int kBuffers = WideK ? 2 : (!kCutCells && TileRows == 64) ? 4 : 3, kChunkBuffers = kBuffers;
  const i64 early_cells = i64(pad_counts[0] / 64) * (prob_n / 128);
  const bool keep_early = PairMode ? (early_cells * (prob_k / 64) + stock_grid - 1) / stock_grid < 2ll * (prob_k / 64)
                                   : early_cells < 2ll * stock_grid;
  if constexpr (PairMode == 2) {
    if (!keep_early) return;
  }
  if (fuse_dense && !keep_early) return;
  if constexpr (kCutCells) {
    if (!keep_early) return;
  }
  if constexpr (Partition) {
    if (keep_early) return;
  }
  const int kTileRows = TileRows, kStageBytes = kTileRows * (WideK ? 512 : 256), kWeightBytes = WideK ? 16384 : 8192,
            kScaleBytes = WideK ? 2048 : 1024;
  auto slot_of = [](int pass) {
    if constexpr (WideK)
      return (pass / 2) & 1;
    else
      return kBuffers == 4 ? (pass & 3) : ring_slot(pass);
  };
  SGL_WGMMA_STATE(kBuffers * kWeightBytes, kBuffers * kScaleBytes, 32, kBuffers)

  if (tid < 32) {
    int first = pad_counts[1 + tid], end = first + pad_counts[33 + tid];
    int count = tid < num_experts ? (end - first + TileRows / 64 - 1) / (TileRows / 64) : 0;
    if constexpr (Partition) {
      count = tid >= num_experts ? 0
              : TileRows == 192  ? (end - first) / 3
                                 : ((end - first) % 3 == TileRows / 64 ? 1 : 0);
    }
    if constexpr (PairMode == 1)
      count = tid >= num_experts ? 0 : TileRows == 128 ? (end - first) / 2 : (end - first) % 2;
    sh_first[tid] = first;
    CUTE_UNROLL
    for (int offset = 1; offset < 32; offset *= 2) {
      int prev = __shfl_up_sync(0xffffffff, count, offset);
      if (tid >= offset) count += prev;
    }
    sh_prefix[tid] = count;
  }
  SGL_WGMMA_GRID()

  const bool keep_cuts = (TileRows == 64 || PairMode == 1)
                             ? (stripe < 2 * cell_units)
                             : (i64(num_local) * (prob_n / kStockCols) < 2ll * stock_grid);
  if constexpr (kCutCells && TileRows == 64) {
    if (!keep_cuts) return;
  }
  if (fuse_dense && !keep_cuts) return;
  if constexpr (kCutCells) {
    if (!keep_cuts) return;
  }
  if constexpr (Partition) {
    if (keep_cuts) return;
  }
  if constexpr (PairMode == 2) {
    if (!keep_cuts) return;
  }
  const int num_work = kCutCells ? stock_grid - 1 : num_slots;
  for (int work = blockIdx.x; work < num_work; work += gridDim.x) {
    int block, col_tile;
    i64 cut_start = 0;
    if (kCutCells) {
      SGL_WGMMA_CUT_CELL()
    } else {
      const int tile = work / n_tiles;
      if constexpr (TileRows <= 128) {
        const int lane_end = sh_prefix[lane], lane_first = sh_first[lane];
        int lo = __popc(__ballot_sync(0xffffffff, lane_end <= tile)),
            prev = lo ? __shfl_sync(0xffffffff, lane_end, lo - 1) : 0;
        int first = __shfl_sync(0xffffffff, lane_first, lo);
        block = first + (PairMode == 1 ? 2 : Partition ? 3 : TileRows / 64) * (tile - prev);
        if constexpr (Partition && TileRows != 192 && PairMode != 1) {
          int end = first + pad_counts[33 + lo];
          block = first + (end - first) / 3 * 3;
        }
        if constexpr (PairMode == 1 && TileRows == 64) block = first + pad_counts[33 + lo] / 2 * 2;
      } else {
        int lo = 0, hi = num_experts;
        while (lo < hi) {
          int mid = (lo + hi) / 2;
          if (sh_prefix[mid] <= tile)
            lo = mid + 1;
          else
            hi = mid;
        }
        int prev = lo ? sh_prefix[lo - 1] : 0;
        block = sh_first[lo] + (PairMode == 1 ? 2 : Partition ? 3 : TileRows / 64) * (tile - prev);
        if constexpr (Partition && TileRows != 192 && PairMode != 1) {
          int end = sh_first[lo] + pad_counts[33 + lo];
          block = sh_first[lo] + (end - sh_first[lo]) / 3 * 3;
        }
      }
      col_tile = work % n_tiles;
    }
    SGL_WGMMA_CELL_ROWS()

    const int n_tile = col_tile * kTileCols;

    __syncthreads();
    if (tid < kTileRows) {
      const int id = tid < blocks_here * kBlockRows ? sorted_ids[row_block * kBlockRows + tid] : num_routes;
      sh_ids[tid] = id;
    }
    __syncthreads();

    const int n_rows = PairMode == 1 ? TileRows : kCutCells ? 64 : min(blocks_here, TileRows / 64) * 64;

    auto fetch_w = [&](int pass) {
      if (tid == 0) {
        const int slot = slot_of(pass);
        u64* bar = barriers + slot;
        const u32 addr = SGL_SMEM(bar);
        SGL_MBAR_EXPECT(addr, kWeightBytes + kScaleBytes + kStageBytes);
        const int y = expert * (prob_k / 16) + 8 * pass;
        if constexpr (WideK) {
          const u32 dst = SGL_SMEM(sh_a + slot * kStageBytes);
          asm volatile(SGL_TMA_LOAD(4, "tile.") "[%0],[%1,{0,%2,%3,0}],[%4];" ::"r"(dst),
                       "l"(&input_map),
                       "r"(block * kBlockRows),
                       "r"(pass),
                       "r"(addr)
                       : "memory");
        } else
          tma_input(sh_a + slot * kStageBytes, &input_map, pass, block * kBlockRows, bar);
        tma_weights(sh_w + slot * kWeightBytes, &weight_map, n_tile, y, bar);
        tma_weights(sh_s + slot * kScaleBytes, &scale_map, n_tile, y, bar);
      }
    };
    int phase0 = 0;
    auto wait_w = [&](int pass) {
      barrier_wait(
          barriers + slot_of(pass),
          (((pass - phase0) / (WideK ? 4 : kBuffers)) & 1) ^ (WideK ? 0 : ((phases >> slot_of(pass)) & 1)));
    };

    const int w_rd = ((32 * group + lane) * 4 + block16) * 4, s_rd = 64 * group + 8 * (lane / 4) + 4 * (block16 / 2),
              s_shift = (block16 % 2) ? 0 : 8;
    auto decode_pass = [&](int pass, int parity, u32(*a)[4]) {
      if (parity == 0) wait_w(pass);
      const u8* w = sh_w + slot_of(pass) * kWeightBytes + w_rd + (WideK ? (pass & 1) * 8192 : 0);
      const int off = s_rd + (2 * (lane % 4) + parity) * 128 + (WideK ? (pass & 1) * 1024 : 0),
                sw = off ^ ((off & 0x380) >> 3);
      SGL_WGMMA_DEQUANT(slot_of(pass), 1024)
    };

    const bool kSingleFrag = !kCutCells && TileRows == 64;
    float acc[kTileRows / 2], acc_odd[kTileRows / 2];
    u32 frag_even[4][4], frag_odd[kSingleFrag ? 1 : 4][4];
    u32(*frag_second)[4] = kSingleFrag ? frag_even : frag_odd;

    SGL_WGMMA_OUTPUTS(false, WideK)

    auto run = [&]<int Rows>(int k_lo, int k_hi, u32 desc_rows) __attribute__((always_inline)) {
      const int pass0 = k_lo / 2, pass1 = (k_hi + 1) / 2;
      phase0 = pass0;
      CUTE_UNROLL
      for (int i = 0; i < kTileRows / 2; i++) {
        acc[i] = 0.0f;
        acc_odd[i] = 0.0f;
      }
      __syncthreads();
      if constexpr (WideK) {
        if (tid < kBuffers) {
          asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(SGL_SMEM(barriers + tid)) : "memory");
          barrier_init(barriers + tid);
        }
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
      fetch_w(pass0);
      if constexpr (WideK) {
        if (pass0 + 2 < pass1) fetch_w(pass0 + 2);
      } else if (pass0 + 1 < pass1)
        fetch_w(pass0 + 1);
      if constexpr (kBuffers == 4) {
        if (pass0 + 2 < pass1) fetch_w(pass0 + 2);
      }

      decode_pass(pass0, 0, frag_even);
#pragma unroll(TileRows <= 128 ? 4 : 8)
      for (int pass = pass0; pass < pass1; pass++) {
        const u32 addr = SGL_SMEM(sh_a + slot_of(pass) * kStageBytes + (WideK ? (pass & 1) * kTileRows * 128 : 0));
        const u64 desc_even = ((1ull << 62) | (64ull << 32) | (addr >> 4)) + desc_rows,
                  desc_odd = desc_even + kTileRows * (WideK ? 16 : 8);
        SGL_WGMMA_ISSUE(SGL_WGMMA_FMA, acc, frag_even, desc_even)
        if constexpr (kSingleFrag)
          SGL_WG_WAIT(0);
        else
          SGL_WG_WAIT(1);
        retire_wgmma<Partition, TileRows>(pass, group);
        if constexpr (WideK) {
          if (pass > 0 && (pass & 1) == 0 && pass + 2 < pass1) fetch_w(pass + 2);
        } else if (pass + kBuffers - 1 < pass1)
          fetch_w(pass + kBuffers - 1);
        decode_pass(pass, 1, frag_second);
        SGL_WGMMA_ISSUE(SGL_WGMMA_FMA, acc_odd, frag_second, desc_odd)
        if constexpr (kSingleFrag)
          SGL_WG_WAIT(0);
        else
          SGL_WG_WAIT(1);
        CUTE_UNROLL
        for (int s = 0; s < 4; s++)
          for (int i = 0; i < 4; i++)
            keep(frag_even[s][i]);
        if (pass + 1 < pass1) decode_pass(pass + 1, 0, frag_even);
      }
      SGL_WG_WAIT(0);
      CUTE_UNROLL
      for (int slot = 0; slot < (WideK ? 0 : kBuffers); slot++) {
        const int visits = ((WideK ? pass1 / 2 : pass1) + kBuffers - 1 - slot) / kBuffers -
                           ((WideK ? pass0 / 2 : pass0) + kBuffers - 1 - slot) / kBuffers;
        phases ^= (visits & 1) << slot;
      }

      CUTE_UNROLL
      for (int i = 0; i < kTileRows / 2; i++)
        if (i < Rows / 2) acc[i] += acc_odd[i];
    };

    if (!kCutCells) {
      int live_rows = 64;
      if constexpr (kSingleFrag) {
        live_rows = sh_ids[16] >= num_routes ? 16 : sh_ids[32] >= num_routes ? 32 : sh_ids[48] >= num_routes ? 48 : 64;
      }
      if (n_rows == 64 && live_rows == 16)
        run.template operator()<16>(0, k_tiles, 0);
      else if (n_rows == 64 && live_rows == 32)
        run.template operator()<32>(0, k_tiles, 0);
      else if (n_rows == 64 && live_rows == 48)
        run.template operator()<48>(0, k_tiles, 0);
      else if (n_rows == 64)
        run.template operator()<64>(0, k_tiles, 0);
      else if (n_rows == 128)
        run.template operator()<128>(0, k_tiles, 0);
      else
        run.template operator()<192>(0, k_tiles, 0);

      if constexpr (PairMode == 1) __syncthreads();
      load_global_scale();
      SGL_WGMMA_CELL_CUT()
      if (!cell_is_cut(0, stock_col)) store(0, n_rows < kBlockRows ? n_rows : kBlockRows, 0);
      if (n_rows > kBlockRows && !cell_is_cut(1, stock_col)) store(kBlockRows, kBlockRows, kBlockRows);
      if (n_rows > 2 * kBlockRows && !cell_is_cut(2, stock_col)) store(2 * kBlockRows, kBlockRows, 2 * kBlockRows);
      if constexpr (Partition) {
        SGL_WGMMA_SCATTER(n_rows)
      }
    } else {
      SGL_WGMMA_CUT_SUM()
    }
  }
}
}  // namespace device::wgmma_prefill_compact

template <int ProbN, int ProbK>
inline void nvfp4_wgmma_moe_compact_gemm(SGL_WGMMA_HOST_PARAMS() i64 input_is_packed, i64 small_tiles) {
  using namespace host;
  namespace dev = device::wgmma_prefill_compact;

  SGL_WGMMA_HOST_INIT()

  CUtensorMap weight_map, scale_map, input_map;
  auto encode_map = [&](CUtensorMap * map, void* data, CUtensorMapDataType type, u64 elem_size) SGL_WGMMA_MAP_BODY(8);
  SGL_WGMMA_WEIGHT_MAPS()

  SGL_WGMMA_GATHER()

  auto launch = [&](auto kernel, int tile_rows = 192, bool cut = 0, bool wide = 0) {
    const int tile_shared =
        wide ? 102400 + tile_rows * 4 + 1312
             : ((!cut && tile_rows == 64) ? 4 : 3) * (tile_rows * 256 + dev::kWeightBytes + dev::kScaleBytes) +
                   tile_rows * 4 + (cut ? dev::kSumBytes : 0) + 1312;
    CUtensorMap tile_input_map = input_map, tile_weight_map = weight_map, tile_scale_map = scale_map;
    if (tile_rows != 192) tile_input_map = wgmma_input_map(packed_input, size_k, tile_rows, "tail tensor map failed: ");
    if (wide) {
      u64 dims[4] = {16, u64(packed_input.numel() / size_k), u64(size_k / 128), 2},
          strides[3] = {u64(size_k * 2), 128, u64(size_k)};
      u32 box[4] = {16, 64, 2, 2};
      RuntimeCheck(
          host::encode_tma(
              &tile_input_map,
              4,
              packed_input.data_ptr(),
              dims,
              strides,
              box,
              128,
              true,
              CU_TENSOR_MAP_DATA_TYPE_UINT64) == CUDA_SUCCESS,
          "wide input map");
      auto enc = [&](CUtensorMap* map, void* ptr, CUtensorMapDataType type, int bytes) {
        RuntimeCheck(
            encode_wgmma_weight_map(map, ptr, type, size_n, qweight.size(0) * size_k / 16, bytes, 16) == CUDA_SUCCESS,
            "wide weight map");
      };
      enc(&tile_weight_map, qweight.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, 8);
      enc(&tile_scale_map, b_scales.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1);
    }
    SGL_MAX_SMEM(kernel, tile_shared);
    kernel<<<sms*(tile_rows == 64 ? 2 : 1), dev::kThreads, tile_shared, stream>>>(
        SGL_WGMMA_INPUTS(SGL_WGMMA_VALUE) wide ? tile_weight_map : weight_map,
        wide ? tile_scale_map : scale_map,
        tile_input_map,
        false);
  };
  if (small_tiles > 1) {
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, 128, true, 1>, 128);
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, 64, true, 1>, 64);
    launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, 64, false, 2>, 64);
    launch(dev::nvfp4_wgmma_moe_kernel<true, ProbN, ProbK, 64>, 64, true);
    return;
  }
  if (small_tiles) {
    if constexpr (ProbK % 256 == 0) {
      if (small_tiles < 0)
        launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, 64, false, 0, true>, 64, false, true);
      else
        launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, 64>, 64);
    } else
      launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK, 64>, 64);
    launch(dev::nvfp4_wgmma_moe_kernel<true, ProbN, ProbK, 64>, 64, true);
    return;
  }
  launch(dev::nvfp4_wgmma_moe_kernel<false, ProbN, ProbK>);
  launch(dev::nvfp4_wgmma_moe_kernel<true, ProbN, ProbK>, 192, true);
}
}  // namespace sglang

#undef SGL_WGMMA_STATE
#undef SGL_WGMMA_MAP_BODY
#undef SGL_WGMMA_INPUTS
#undef SGL_WGMMA_PARAM
#undef SGL_WGMMA_VALUE
#undef SGL_WGMMA_WEIGHT_MAPS
#undef SGL_WGMMA_GRID
#undef SGL_WGMMA_CUT_SUM

#undef SGL_WGMMA_CUT_CELL
#undef SGL_WGMMA_CELL_ROWS
#undef SGL_WGMMA_OUTPUTS
#undef SGL_WGMMA_GATHER
#undef SGL_WGMMA_HOST_INIT

#undef SGL_WGMMA_FMA
#undef SGL_WGMMA_FMA_FIRST
#undef SGL_WGMMA_ISSUE

#undef SGL_WGMMA_KERNEL
#undef SGL_WGMMA_HOST_PARAMS

#undef SGL_WGMMA_STEP

#undef SGL_WGMMA_PRESERVE
#undef SGL_WGMMA_CELL_CUT
#undef SGL_WGMMA_SCATTER

#undef SGL_WGMMA_DEQUANT
