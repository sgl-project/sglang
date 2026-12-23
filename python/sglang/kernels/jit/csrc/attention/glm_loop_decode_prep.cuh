// GLM LoopLM decode prep for the split-K sparse decode (16 / 8 query heads per rank): one launch that applies the
// layer's MRoPE to the query's RoPE part and to the key's, writes the rotated query RoPE part in bf16 for the
// decode to read, and stores the latent KV row [k_nope | rotated k_rope] as e4m3 into the fp8 KV pool. It replaces
// the Triton MRoPE (which writes the query in place and returns the key) and the pool's cast + scatter.
//
// Rotation: adjacent pairs (2 j, 2 j + 1), lane j of a warp holds pair j of a 64-dim RoPE part; axis_bits bits
// 2 j .. 2 j + 1 name the axis (t, h, w) whose position rotates pair j. Bit for bit the Triton MRoPE: cos and sin
// summed over the three axes in bf16 with zeros off the pair's axis, then xe cos - xo sin and xo cos + xe sin, each
// one bf16 fma over the other product rounded (the rule of set_mla_kv_concat_q.cuh's fp8 prep).
// Casts: bf16 -> e4m3 round to nearest even, saturating to +-448, as the pool's cast on write.
//
// Warps: [0, batch) one token's KV row each; [batch, batch + batch * heads) one (token, head) query RoPE part each.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace glm_loop_prep {

inline constexpr int kNope = 512;
inline constexpr int kRope = 64;
inline constexpr int kRow = kNope + kRope;  // e4m3 bytes of one KV row

struct Params {
  const bf16_t* __restrict__ k_nope;  // [B, 512]
  const bf16_t* __restrict__ k_rope;  // [B, 64], unrotated
  uint8_t* __restrict__ kv_buffer;    // [slots, >= 576] e4m3
  const void* __restrict__ loc;       // [B]
  int64_t stride_nope;
  int64_t stride_rope;
  int64_t stride_buffer;  // bytes
  uint32_t batch;
  int64_t skip_loc;                   // rows at this loc are not written (-1: none)
  const bf16_t* __restrict__ q_rope;  // [B, H, 64], unrotated
  bf16_t* __restrict__ q_out;         // [B, H, 64] bf16, rotated
  uint32_t heads;
  int64_t qr_stride_0, qr_stride_1;
  int64_t qo_stride_0, qo_stride_1;
  const bf16_t* __restrict__ cos_sin;  // [positions, 64]: cos of pair j at j, sin at 32 + j
  const void* __restrict__ positions;  // [3, B] int32 or int64
  int64_t positions_stride;
  uint64_t axis_bits;
};

template <typename TPos>
SGL_DEVICE bf16x2_t rotate_pair(const Params& p, const bf16_t* rope_row, uint32_t token, uint32_t lane) {
  const bf16x2_t x = reinterpret_cast<const bf16x2_t*>(rope_row)[lane];
  const uint32_t axis = static_cast<uint32_t>(p.axis_bits >> (2 * lane)) & 3u;
  const int64_t pos = static_cast<int64_t>(static_cast<const TPos*>(p.positions)[axis * p.positions_stride + token]);
  const bf16_t* cache = p.cos_sin + pos * kRope;
  const bf16_t c = cache[lane], s = cache[kRope / 2 + lane], zero = __float2bfloat16(0.f);
  const bf16_t cs = __hadd(__hadd(axis == 0 ? c : zero, axis == 1 ? c : zero), axis == 2 ? c : zero);
  const bf16_t sn = __hadd(__hadd(axis == 0 ? s : zero, axis == 1 ? s : zero), axis == 2 ? s : zero);
  return __halves2bfloat162(__hfma(cs, x.x, __hneg(__hmul_rn(sn, x.y))), __hfma(sn, x.x, __hmul_rn(cs, x.y)));
}

SGL_DEVICE uint16_t to_fp8x2(bf16x2_t v) {
  return __nv_cvt_float2_to_fp8x2(__bfloat1622float2(v), __NV_SATFINITE, __NV_E4M3);
}

}  // namespace glm_loop_prep

template <typename TLoc, typename TPos, bool kUsePDL>
__global__ void glm_loop_decode_prep_kernel(const __grid_constant__ glm_loop_prep::Params p) {
  using namespace glm_loop_prep;
  const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const uint32_t lane = threadIdx.x % 32;
  device::PDLWaitPrimary<kUsePDL>();
  if (warp < p.batch) {
    const int64_t loc = static_cast<int64_t>(static_cast<const TLoc*>(p.loc)[warp]);
    if (loc != p.skip_loc) {
      const uint16_t rope = to_fp8x2(rotate_pair<TPos>(p, p.k_rope + warp * p.stride_rope, warp, lane));
      // 512 nope values: 16 per lane, two 16-byte loads -> one 16-byte store
      const int4* src = reinterpret_cast<const int4*>(p.k_nope + warp * p.stride_nope) + lane * 2;
      uint32_t w[4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int4 v = src[h];
        const bf16x2_t* b = reinterpret_cast<const bf16x2_t*>(&v);
        w[2 * h] = static_cast<uint32_t>(to_fp8x2(b[0])) | (static_cast<uint32_t>(to_fp8x2(b[1])) << 16);
        w[2 * h + 1] = static_cast<uint32_t>(to_fp8x2(b[2])) | (static_cast<uint32_t>(to_fp8x2(b[3])) << 16);
      }
      uint8_t* row = p.kv_buffer + loc * p.stride_buffer;
      reinterpret_cast<int4*>(row)[lane] = make_int4(w[0], w[1], w[2], w[3]);
      reinterpret_cast<uint16_t*>(row + kNope)[lane] = rope;
    }
  } else if (warp < p.batch + p.batch * p.heads) {
    const uint32_t item = warp - p.batch;
    const uint32_t token = item / p.heads, head = item % p.heads;
    const bf16x2_t r = rotate_pair<TPos>(p, p.q_rope + token * p.qr_stride_0 + head * p.qr_stride_1, token, lane);
    reinterpret_cast<bf16x2_t*>(p.q_out + token * p.qo_stride_0 + head * p.qo_stride_1)[lane] = r;
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct GlmLoopDecodePrep {
  static void
  run(tvm::ffi::TensorView kv_buffer,
      tvm::ffi::TensorView loc,
      tvm::ffi::TensorView k_nope,
      tvm::ffi::TensorView k_rope,
      tvm::ffi::TensorView q_rope,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView cos_sin,
      tvm::ffi::TensorView positions,
      int64_t axis_bits,
      int64_t skip_loc) {
    using namespace host;
    using namespace glm_loop_prep;
    auto B = SymbolicSize{"batch"};
    auto H = SymbolicSize{"heads"};
    auto S_nope = SymbolicSize{"nope_stride"};
    auto S_rope = SymbolicSize{"rope_stride"};
    auto S_buf = SymbolicSize{"buffer_stride"};
    auto D_buf = SymbolicSize{"buffer_dim"};
    auto S0_qr = SymbolicSize{"q_rope_stride_0"};
    auto S1_qr = SymbolicSize{"q_rope_stride_1"};
    auto S0_qo = SymbolicSize{"q_out_stride_0"};
    auto S1_qo = SymbolicSize{"q_out_stride_1"};
    auto loc_dtype = SymbolicDType{};
    auto pos_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B, kNope}).with_strides({S_nope, 1}).with_dtype<bf16_t>().with_device(device).verify(k_nope);
    TensorMatcher({B, kRope}).with_strides({S_rope, 1}).with_dtype<bf16_t>().with_device(device).verify(k_rope);
    TensorMatcher({-1, D_buf})
        .with_strides({S_buf, 1})
        .with_dtype<fp8_e4m3_t, uint8_t>()
        .with_device(device)
        .verify(kv_buffer);
    TensorMatcher({B}).with_strides({1}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device).verify(loc);
    TensorMatcher({B, H, kRope})
        .with_strides({S0_qr, S1_qr, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(q_rope);
    TensorMatcher({B, H, kRope}).with_strides({S0_qo, S1_qo, 1}).with_dtype<bf16_t>().with_device(device).verify(q_out);
    TensorMatcher({-1, kRope}).with_dtype<bf16_t>().with_device(device).verify(cos_sin);
    TensorMatcher({3, B}).with_strides({-1, 1}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device).verify(
        positions);
    CHECK_HOST(D_buf.unwrap() >= kRow) << "kv_buffer rows hold fewer than 576 bytes";
    const auto aligned = [](const void* ptr, int64_t a) { return reinterpret_cast<uintptr_t>(ptr) % a == 0; };
    CHECK_HOST(aligned(kv_buffer.data_ptr(), 16) && S_buf.unwrap() % 16 == 0)
        << "kv_buffer rows must be 16-byte aligned";
    CHECK_HOST(aligned(k_nope.data_ptr(), 16) && (S_nope.unwrap() * 2) % 16 == 0)
        << "k_nope rows must be 16-byte aligned";
    // Each lane moves one bf16 pair (4 bytes) of a RoPE row, so every row must start 4-byte aligned.
    const auto even = [](const SymbolicSize& stride) { return stride.unwrap() % 2 == 0; };
    CHECK_HOST(aligned(k_rope.data_ptr(), 4) && even(S_rope)) << "k_rope base/row-stride must be 4-byte aligned";
    CHECK_HOST(aligned(q_rope.data_ptr(), 4) && even(S0_qr) && even(S1_qr))
        << "q_rope base/strides must be 4-byte aligned";
    CHECK_HOST(aligned(q_out.data_ptr(), 4) && even(S0_qo) && even(S1_qo))
        << "q_out base/strides must be 4-byte aligned";
    const uint32_t batch = static_cast<uint32_t>(B.unwrap()), heads = static_cast<uint32_t>(H.unwrap());
    if (batch == 0) return;
    const Params p{
        .k_nope = static_cast<const bf16_t*>(k_nope.data_ptr()),
        .k_rope = static_cast<const bf16_t*>(k_rope.data_ptr()),
        .kv_buffer = static_cast<uint8_t*>(kv_buffer.data_ptr()),
        .loc = loc.data_ptr(),
        .stride_nope = S_nope.unwrap(),
        .stride_rope = S_rope.unwrap(),
        .stride_buffer = S_buf.unwrap(),
        .batch = batch,
        .skip_loc = skip_loc,
        .q_rope = static_cast<const bf16_t*>(q_rope.data_ptr()),
        .q_out = static_cast<bf16_t*>(q_out.data_ptr()),
        .heads = heads,
        .qr_stride_0 = S0_qr.unwrap(),
        .qr_stride_1 = S1_qr.unwrap(),
        .qo_stride_0 = S0_qo.unwrap(),
        .qo_stride_1 = S1_qo.unwrap(),
        .cos_sin = static_cast<const bf16_t*>(cos_sin.data_ptr()),
        .positions = positions.data_ptr(),
        .positions_stride = positions.stride(0),
        .axis_bits = static_cast<uint64_t>(axis_bits),
    };
    constexpr uint32_t kWarps = 4;
    const uint32_t warps = batch + batch * heads;
    const auto kernel = [&] {
      const bool loc32 = loc_dtype.is_type<int32_t>(), pos32 = pos_dtype.is_type<int32_t>();
      if (loc32) {
        return pos32 ? glm_loop_decode_prep_kernel<int32_t, int32_t, kUsePDL>
                     : glm_loop_decode_prep_kernel<int32_t, int64_t, kUsePDL>;
      }
      return pos32 ? glm_loop_decode_prep_kernel<int64_t, int32_t, kUsePDL>
                   : glm_loop_decode_prep_kernel<int64_t, int64_t, kUsePDL>;
    }();
    LaunchKernel(div_ceil(warps, kWarps), kWarps * 32, device.unwrap()).enable_pdl(kUsePDL)(kernel, p);
  }
};

}  // namespace sglang
