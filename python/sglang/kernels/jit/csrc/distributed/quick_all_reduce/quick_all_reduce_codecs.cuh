// JIT copy of the codecs of sgl-kernel's kernels/aot/csrc/allreduce/quick_all_reduce.cuh (FP, INT4, INT6, INT8 at
// any world size, the AOT wire layout and arithmetic), cut to fp16 data, on this directory's base header. For JIT
// kernels other than the TP4 all-reduce: quick_all_reduce.cuh keeps its own lower-latency TP4 codecs, with another
// wire layout. In namespace quickreduce::aot, so both can be included together.
#pragma once

#include <hip/hip_runtime.h>

#include "quick_all_reduce_base.h"

namespace quickreduce {
namespace aot {

// Range guard for the bf16 -> fp16 cast: fp16 saturates at 65504. Divide by S = 2^kCastScaleLog2 on load and
// multiply it back on store; the shift is exact, so sum(x_i / S) * S == sum(x_i). Only CodecFP needs it: it carries
// no block scale, so S is its only range guard. The quantized codecs normalize each 32 values by their own block
// scale, and MODE.FP16_OVFL (armed in CodecBase) keeps an over-ceiling element from becoming an inf; there S only
// costs the low end (see the AOT quick_all_reduce_base.h), so it stays 1.
static constexpr int kQRFp16CastScaleLog2Fp = 4;     // S = 16, CodecFP
static constexpr int kQRFp16CastScaleLog2Quant = 0;  // S = 1, CodecQ4 / CodecQ6 / CodecQ8

// Atoms (16B) per thread in a block's tile: 256 threads x 8 atoms x 16B = 32 KB, split between the ranks.
static constexpr int kAtoms = 8;
static constexpr int kTileSize = kBlockSize * kAtoms * sizeof(int32x4_t);

struct CodecBase {
  const int thread;
  const int rank;
  const int group_leader;
  __quickreduce_device_inline__ CodecBase(int thread, int rank)
      : thread(thread), rank(rank), group_leader((threadIdx.x / kThreadGroupSize) * kThreadGroupSize) {
    set_fp16_ovfl(true);
  }
};

// Full precision: the fp16 atoms as they are.
template <int world_size>
struct CodecFP : public CodecBase {
  static constexpr int kWorldSize = world_size;
  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kCastScaleLog2 = kQRFp16CastScaleLog2Fp;

  static constexpr int kRankTransmittedTileSize = kBlockSize * kRankAtoms * sizeof(int32x4_t);
  static_assert(kRankTransmittedTileSize % 16 == 0, "kRankTransmittedTileSize must be 16B aligned.");
  static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

  __quickreduce_device_inline__ CodecFP(int thread, int rank) : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer, const int32x4_t* __restrict__ data) {
    for (int i = 0; i < kRankAtoms; i++) {
      __builtin_nontemporal_store(data[i], send_buffer + thread);
      send_buffer += kAtomStride;
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer, int32x4_t* __restrict__ data) {
    for (int i = 0; i < kRankAtoms; i++) {
      data[i] = __builtin_nontemporal_load(*recv_buffer + thread);
      *recv_buffer += kAtomStride;
    }
  }
};

// Int4 symmetric quantization, block-scaled over 4 * kThreadGroupSize fp16 values: each thread encodes an fp16x8_t
// (16B) into an int4x8_t (4B), plus an fp16 scale shared among 32 values.
template <int world_size>
struct CodecQ4 : public CodecBase {
  static constexpr int kWorldSize = world_size;
  static constexpr int kCastScaleLog2 = kQRFp16CastScaleLog2Quant;

  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTileStride = 1152;
  static constexpr int kRankTileScaleOffset = 1024;
  static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
  static_assert(kRankTransmittedTileSize % 16 == 0, "kRankTransmittedTileSize must be 16B aligned.");
  static constexpr int kRankBufferTileStride = kRankTileStride / sizeof(int32x4_t);
  static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

  static constexpr int kScaleFactor = 0xB000B000;   // {-1/8.0h, -1/8.0h}, f16x2_t
  static constexpr int kScaleEpsilon = 0x00010001;  // {1e-7, 1e-7}, f16x2_t
  static constexpr int kRangeMin = 0xC800C800;      // {-8, -8}, f16x2_t
  static constexpr int kRangeMax = 0x47004700;      // {+7, +7}, f16x2_t
  static constexpr int kRangeBias = 0x00080008;     // {+8, +8}, int16x2_t

  __quickreduce_device_inline__ CodecQ4(int thread, int rank) : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer, const int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      int32x4_t const atom = data[k];

      // Absolute maximum over the thread group for each block: the upper and lower f16x2_t halves.
      int wblockmax = group_abs_max<half>(atom);

      int decoding_scale;
      int encoding_scale;
      decoding_scale = packed_mul<half>(wblockmax, kScaleFactor);
      encoding_scale = packed_add<half>(decoding_scale, kScaleEpsilon);
      encoding_scale = packed_rcp<half>(encoding_scale);

      int32x4_t w;
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<half>(atom[i], encoding_scale);
        w[i] = packed_max<half>(w[i], kRangeMin);
        w[i] = packed_min<half>(w[i], kRangeMax);
      }

      // Convert from f16x2_t to uint16x2_t
      int32x4_t q;
      {
        int16_t* qi = reinterpret_cast<int16_t*>(&q);
        half* wh = reinterpret_cast<half*>(&w);
        for (int i = 0; i < 8; i++)
          qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

        for (int i = 0; i < 4; i++) {
          q[i] = packed_add<int16_t>(q[i], kRangeBias);
        }
      }

      // Pack 8 x q4 into int32_t
      int qw = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12);

      // Only the group leader stores the scale.
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      int32_t* qw_ptr = reinterpret_cast<int32_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

      __builtin_nontemporal_store(qw, qw_ptr);
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(decoding_scale, qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer, int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      int32_t* qw_ptr = reinterpret_cast<int32_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

      int32_t qw = __builtin_nontemporal_load(qw_ptr);
      int qs = __builtin_nontemporal_load(qs_ptr);

      *recv_buffer += kRankBufferTileStride;

      // Unpack q4 into f16x8_t
      int32x4_t w;
      {
        static constexpr uint kMask000F = 0x000F000F;
        static constexpr uint kHalf2_1024 = 0x64006400;  // {1024.0, 1024.0}, fp16x2_t
        static uint constexpr kHalf2_1032 = 0xE408E408;  // {-1032.0, -1032.0}, fp16x2_t

        for (int i = 0; i < 4; i++) {
          int32_t q4 = ((qw >> (i * 4)) & kMask000F) | kHalf2_1024;
          w[i] = packed_add<half>(q4, kHalf2_1032);
        }
      }

      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<half>(w[i], qs);
      }

      data[k] = w;
    }
  }
};

// Int6 symmetric quantization, block-scaled over 4 * kThreadGroupSize fp16 values: each thread encodes an fp16x8_t
// (16B) into an int6x8_t (4B + 2B), plus an fp16 scale shared among 32 values.
template <int world_size>
struct CodecQ6 : public CodecBase {
  static constexpr int kWorldSize = world_size;
  static constexpr int kCastScaleLog2 = kQRFp16CastScaleLog2Quant;

  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTileStride = 1664;
  static constexpr int kRankTileQ2Offset = 1024;
  static constexpr int kRankTileScaleOffset = 1536;
  static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
  static_assert(kRankTransmittedTileSize % 16 == 0, "kRankTransmittedTileSize must be 16B aligned.");
  static constexpr int kRankBufferTileStride = kRankTileStride / sizeof(int32x4_t);
  static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

  static constexpr int kScaleFactor = 0xA800A800;   // {-1/32.0h, -1/32.0h}, fp16x2_t
  static constexpr int kScaleEpsilon = 0x00010001;  // {1e-7, 1e-7}, fp16x2_t
  static constexpr int kRangeMin = 0xD000D000;      // {-32, -32}, fp16x2_t
  static constexpr int kRangeMax = 0x4FC04FC0;      // {+31, +31}, fp16x2_t
  static constexpr int kRangeBias = 0x00200020;     // {+32, +32}, int16x2_t

  __quickreduce_device_inline__ CodecQ6(int thread, int rank) : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer, const int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      int32x4_t const atom = data[k];

      // Absolute maximum over the thread group for each block: the upper and lower f16x2_t halves.
      int wblockmax = group_abs_max<half>(atom);

      int decoding_scale;
      int encoding_scale;
      decoding_scale = packed_mul<half>(wblockmax, kScaleFactor);
      encoding_scale = packed_add<half>(decoding_scale, kScaleEpsilon);
      encoding_scale = packed_rcp<half>(encoding_scale);

      int32x4_t w;
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<half>(atom[i], encoding_scale);
        w[i] = packed_max<half>(w[i], kRangeMin);
        w[i] = packed_min<half>(w[i], kRangeMax);
      }

      // Convert from f16x2_t to uint16x2_t
      int32x4_t q;
      {
        int16_t* qi = reinterpret_cast<int16_t*>(&q);
        half* wh = reinterpret_cast<half*>(&w);
        for (int i = 0; i < 8; i++)
          qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

        for (int i = 0; i < 4; i++) {
          q[i] = packed_add<int16_t>(q[i], kRangeBias);
        }
      }

      // Pack 8 x q6 into int32_t + int16_t
      uint32_t q4w;
      uint16_t q2w = 0;
      q4w = (q[0] & 0x000F000F) | ((q[1] & 0x000F000F) << 4) | ((q[2] & 0x000F000F) << 8) | ((q[3] & 0x000F000F) << 12);
      {
        int16_t* tw = reinterpret_cast<int16_t*>(&q);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          q2w |= (tw[i] >> 4) << (i * 2);
        }
      }
      // Only the group leader stores the scale.
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      uint32_t* q4w_ptr = reinterpret_cast<uint32_t*>(atom_ptr) + thread;
      uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr + kRankTileQ2Offset) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

      __builtin_nontemporal_store(q4w, q4w_ptr);
      __builtin_nontemporal_store(q2w, q2w_ptr);
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(decoding_scale, qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer, int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      uint32_t* q4w_ptr = reinterpret_cast<uint32_t*>(atom_ptr) + thread;
      uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr + kRankTileQ2Offset) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

      uint32_t q4w = __builtin_nontemporal_load(q4w_ptr);
      uint16_t q2w = __builtin_nontemporal_load(q2w_ptr);
      int qs = __builtin_nontemporal_load(qs_ptr);

      *recv_buffer += kRankBufferTileStride;

      // Unpack q6 into fp16x8_t
      int32x4_t w;
      {
        static uint constexpr kMask000F = 0x000F000F;
        static uint constexpr kHalf2_1024 = 0x64006400;  // {1024.0, 1024.0}, fp16x2_t
        static uint constexpr kHalf2_1056 = 0xE420E420;  // {-1056.0, -1056.0}, fp16x2_t

#pragma unroll
        for (int i = 0; i < 4; i++) {
          int32_t q4 = q4w & kMask000F;
          int32_t q2 = (q2w & 0x3) | ((q2w & 0xC) << 14);
          q4w >>= 4;
          q2w >>= 4;
          int32_t q6 = q4 | (q2 << 4) | kHalf2_1024;
          asm volatile("v_pk_add_f16 %0, %1, %2" : "=v"(w[i]) : "v"(q6), "v"(kHalf2_1056));
        }
      }

      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<half>(w[i], qs);
      }

      data[k] = w;
    }
  }
};

// Int8 symmetric quantization, block-scaled over 4 * kThreadGroupSize fp16 values: each thread encodes an fp16x8_t
// (16B) into an int8x8_t (8B), plus an fp16 scale shared among 32 values.
template <int world_size>
struct CodecQ8 : public CodecBase {
  static constexpr int kWorldSize = world_size;
  static constexpr int kCastScaleLog2 = kQRFp16CastScaleLog2Quant;

  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTileStride = 2176;
  static constexpr int kRankTileScaleOffset = 2048;
  static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
  static_assert(kRankTransmittedTileSize % 16 == 0, "kRankTransmittedTileSize must be 16B aligned.");
  static constexpr int kRankBufferTileStride = kRankTileStride / sizeof(int32x4_t);
  static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

  static constexpr int kScaleFactor = 0xA000A000;   // {-1/128.0h, -1/128.0h}, f16x2_t
  static constexpr int kScaleEpsilon = 0x00010001;  // {1e-7, 1e-7}, f16x2_t
  static constexpr int kRangeMin = 0xD800D800;      // {-128, -128}, f16x2_t
  static constexpr int kRangeMax = 0x57F057F0;      // {+127, +127}, f16x2_t
  static constexpr int kRangeBias = 0x00800080;     // {+128, +128}, int16x2_t

  __quickreduce_device_inline__ CodecQ8(int thread, int rank) : CodecBase(thread, rank) {}

  __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer, int32x4_t const* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      int32x4_t const atom = data[k];

      // Absolute maximum over the thread group for each block: the upper and lower f16x2_t halves.
      int wblockmax = group_abs_max<half>(atom);

      int decoding_scale;
      int encoding_scale;
      decoding_scale = packed_mul<half>(wblockmax, kScaleFactor);
      encoding_scale = packed_add<half>(decoding_scale, kScaleEpsilon);
      encoding_scale = packed_rcp<half>(encoding_scale);

      int32x4_t w;
      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<half>(atom[i], encoding_scale);
        w[i] = packed_max<half>(w[i], kRangeMin);
        w[i] = packed_min<half>(w[i], kRangeMax);
      }

      // Convert from f16x2_t to uint16x2_t
      int32x4_t q;
      {
        int16_t* qi = reinterpret_cast<int16_t*>(&q);
        half* wh = reinterpret_cast<half*>(&w);
        for (int i = 0; i < 8; i++)
          qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

        for (int i = 0; i < 4; i++) {
          q[i] = packed_add<int16_t>(q[i], kRangeBias);
        }
      }

      // Pack 8 x q8 into int32x2_t
      int32x2_t qw;
      qw[0] = q[0] | (q[1] << 8);
      qw[1] = q[2] | (q[3] << 8);

      // Only the group leader stores the scale.
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
      int32x2_t* qw_ptr = reinterpret_cast<int32x2_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

      __builtin_nontemporal_store(qw, qw_ptr);
      if (threadIdx.x == group_leader) {
        __builtin_nontemporal_store(decoding_scale, qs_ptr);
      }
    }
  }

  __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer, int32x4_t* __restrict__ data) {
    for (int k = 0; k < kRankAtoms; k++) {
      uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
      int32x2_t* qw_ptr = reinterpret_cast<int32x2_t*>(atom_ptr) + thread;
      int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

      int32x2_t qw = __builtin_nontemporal_load(qw_ptr);
      int qs = __builtin_nontemporal_load(qs_ptr);

      *recv_buffer += kRankBufferTileStride;

      // Unpack q8 into fp16x8_t
      int32x4_t w;
      {
        static uint constexpr kMask00FF = 0x00FF00FF;
        static uint constexpr kHalf2_1024 = 0x64006400;  // {1024.0, 1024.0}, fp16x2_t
        static uint constexpr kHalf2_1152 = 0xE480E480;  // {-1152.0, -1152.0}, fp16x2_t

#pragma unroll
        for (int i = 0; i < 4; i++) {
          int32_t q8 = ((qw[i / 2] >> ((i % 2) * 8)) & kMask00FF) | kHalf2_1024;
          w[i] = packed_add<half>(q8, kHalf2_1152);
        }
      }

      for (int i = 0; i < 4; i++) {
        w[i] = packed_mul<half>(w[i], qs);
      }

      data[k] = w;
    }
  }
};

// Keep the scale on the f32 side of the narrowing conversion. With nothing in between, LLVM reassociates
// (bf16_as_f32 * scale) -> fp16 into fp16(bf16_as_f32) * scale, which clips values above 65504 before the range
// guard is applied. The empty asm forces the scaled values into registers the optimizer cannot see through;
// naming v_cvt_pk_f16_f32 instead would fail to assemble for gfx942, where it does not exist.
__quickreduce_device_inline__ half2 scaled_bfloat162_to_half2(nv_bfloat162 value, float scale) {
  float2 scaled = __bfloat1622float2(value);
  scaled.x *= scale;
  scaled.y *= scale;

  asm volatile("" : "+v"(scaled.x), "+v"(scaled.y));
  return __float22half2_rn(scaled);
}

}  // namespace aot
}  // namespace quickreduce
