/*
 * Copyright 2026 SGLang Team.
 *
 * Adapted from https://github.com/gauravjain14/muse-okc-submissions
 * (muse_moe_w4a16, commit 30a2bcfcee0f0f4b1a10043191a359c725c2f5e1, Apache-2.0)
 * and modified in SGLang; its upstream NOTICE and the changes made here are in
 * THIRD_PARTY_NOTICES in this directory.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * TVM-FFI host entry point for SM90 MXFP4 W4A16 2-CTA cluster prefill MoE.
 */
#ifndef SGLANG_SM90_MXFP4_W4A16_PREFILL_ENTRY_CUH_
#define SGLANG_SM90_MXFP4_W4A16_PREFILL_ENTRY_CUH_

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>

#include <tvm/ffi/container/tensor.h>

#include "prefill.cuh"
#include <cstring>

namespace sglang {
namespace sm90_mxfp4_w4a16_moe {

template <int kH, int kI>
struct Sm90Mxfp4PrefillMoE {
  using Shape = pf::Shape<kH, kI>;
  static constexpr int kWidths[pf::NW] = {32, 64, 96, 128, 160, 192, 224, 256, 240};
  static constexpr int kMapTx2 = 0;
  static constexpr int kMapTh2 = 2;
  static constexpr int kMapTxh = 4;
  static constexpr int kMapThh = kMapTxh + pf::NW;
  static constexpr int kNumMaps = kMapThh + pf::NW;

  static void encode_bf16_map(CUtensorMap* m, void* ptr, int64_t rows, int64_t cols, int box_rows) {
    auto encode = sglang::host::tma::encode_tiled_fn();
    CUresult res;
    if (box_rows < 0) {
      cuuint64_t dims[3] = {64, static_cast<cuuint64_t>(rows), static_cast<cuuint64_t>(cols / 64)};
      cuuint64_t strides[2] = {static_cast<cuuint64_t>(cols * 2), 128};
      cuuint32_t box[3] = {64, static_cast<cuuint32_t>(-box_rows), 2};
      cuuint32_t es[3] = {1, 1, 1};
      res = encode(
          m,
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          3,
          ptr,
          dims,
          strides,
          box,
          es,
          CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    } else {
      cuuint64_t dims[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
      cuuint64_t strides[1] = {static_cast<cuuint64_t>(cols * 2)};
      cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)};
      cuuint32_t es[2] = {1, 1};
      res = encode(
          m,
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          2,
          ptr,
          dims,
          strides,
          box,
          es,
          CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    }
    CHECK_HOST(res == CUDA_SUCCESS) << "cuTensorMapEncodeTiled (activations) failed: " << static_cast<int>(res);
  }

  static void encode_weight_map(CUtensorMap* m, const void* ptr, int64_t nblocks, int kblocks, int groups) {
    auto encode = sglang::host::tma::encode_tiled_fn();
    cuuint64_t dims[4] = {128, 4, 16, static_cast<cuuint64_t>(nblocks)};
    cuuint64_t strides[3] = {512, 2048, static_cast<cuuint64_t>(kWeightBlockBytes)};
    cuuint32_t box[4] = {128, static_cast<cuuint32_t>(kblocks), static_cast<cuuint32_t>(groups), 1};
    cuuint32_t es[4] = {1, 1, 1, 1};
    CUresult res = encode(
        m,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        4,
        const_cast<void*>(ptr),
        dims,
        strides,
        box,
        es,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    CHECK_HOST(res == CUDA_SUCCESS) << "cuTensorMapEncodeTiled (weights) failed: " << static_cast<int>(res);
  }

  static int64_t counter_words() {
    return pf::kCounterWords;
  }
  static int64_t map_bytes() {
    return kNumMaps * static_cast<int64_t>(sizeof(pf::Tmap));
  }
  static int64_t plan_bytes() {
    return static_cast<int64_t>(sizeof(pf::Plan));
  }
  static int64_t max_chunk_tokens() {
    return pf::kMaxChunkTokens;
  }
  static int64_t ucnt_stride() {
    return pf::kUcntStride;
  }
  static int64_t slots(int64_t chunk_tokens, int64_t topk) {
    return topk * chunk_tokens + pf::kSlotPad;
  }

  static void init(tvm::ffi::TensorView xt, tvm::ffi::TensorView h, tvm::ffi::TensorView maps) {
    const int64_t rows = xt.size(0);
    CHECK_HOST(xt.size(1) == kH && h.size(1) == kI && h.size(0) == rows)
        << "sm90_mxfp4_w4a16 prefill workspace shape mismatch";
    CHECK_HOST(maps.numel() >= map_bytes()) << "sm90_mxfp4_w4a16 prefill map buffer too small";
    CUtensorMap host[kNumMaps];
    std::memset(host, 0, sizeof(host));
    encode_bf16_map(&host[kMapTx2 + 0], xt.data_ptr(), rows, kH, -32);
    encode_bf16_map(&host[kMapTx2 + 1], xt.data_ptr(), rows, kH, -64);
    encode_bf16_map(&host[kMapTh2 + 0], h.data_ptr(), rows, kI, -32);
    encode_bf16_map(&host[kMapTh2 + 1], h.data_ptr(), rows, kI, -64);
    for (int i = 0; i < pf::NW; ++i) {
      encode_bf16_map(&host[kMapTxh + i], xt.data_ptr(), rows, kH, kWidths[i] / 2);
      encode_bf16_map(&host[kMapThh + i], h.data_ptr(), rows, kI, kWidths[i] / 2);
    }
    static_assert(sizeof(CUtensorMap) == sizeof(pf::Tmap), "tensor map size");
    CHECK_CUDA(cudaMemcpy(maps.data_ptr(), host, sizeof(host), cudaMemcpyHostToDevice));
  }

  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView gs13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView recv,
      tvm::ffi::TensorView xt,
      tvm::ffi::TensorView h,
      tvm::ffi::TensorView maps,
      tvm::ffi::TensorView rev,
      tvm::ffi::TensorView ucnt,
      tvm::ffi::TensorView ctr,
      tvm::ffi::TensorView plan_buf,
      int64_t num_experts,
      int64_t chunk_tokens) {
    const int64_t M = x.size(0);
    if (M == 0) return;
    const int topk = static_cast<int>(topk_ids.size(1));
    const DLDevice dev = x.device();
    const int grid = static_cast<int>(sglang::host::runtime::get_sm_count(dev.device_id)) & ~1;
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));

    pf::Params p;
    std::memset(&p, 0, sizeof(p));
    const int64_t nb13 = w13.numel() / kWeightBlockBytes;
    const int64_t nb2 = w2.numel() / kWeightBlockBytes;
    const int kb_rg[3][2] = {{1, 8}, {1, 16}, {2, 16}};
    for (int v = 0; v < 3; ++v) {
      encode_weight_map(reinterpret_cast<CUtensorMap*>(&p.wm[2 * v]), w13.data_ptr(), nb13, kb_rg[v][0], kb_rg[v][1]);
      encode_weight_map(reinterpret_cast<CUtensorMap*>(&p.wm[2 * v + 1]), w2.data_ptr(), nb2, kb_rg[v][0], kb_rg[v][1]);
    }
    const auto* mp = static_cast<const pf::Tmap*>(maps.data_ptr());
    p.tx2 = mp + kMapTx2;
    p.th2 = mp + kMapTh2;
    p.txh = mp + kMapTxh;
    p.thh = mp + kMapThh;
    p.ids = static_cast<const int*>(topk_ids.data_ptr());
    p.w13 = static_cast<const u8*>(w13.data_ptr());
    p.w2 = static_cast<const u8*>(w2.data_ptr());
    p.gs13 = static_cast<const float*>(gs13.data_ptr());
    p.gs2 = static_cast<const float*>(gs2.data_ptr());
    p.xt = static_cast<u16*>(xt.data_ptr());
    p.h = static_cast<u16*>(h.data_ptr());
    p.ctr = static_cast<int*>(ctr.data_ptr());
    p.rev = static_cast<int*>(rev.data_ptr());
    p.ucnt = static_cast<int*>(ucnt.data_ptr());
    p.plan = static_cast<pf::Plan*>(plan_buf.data_ptr());
    p.M = static_cast<int>(M);
    p.cap = static_cast<int>(xt.size(0));
    p.ne = static_cast<int>(num_experts);
    p.topk = topk;
    p.x = static_cast<const u16*>(x.data_ptr());
    p.recv = static_cast<u16*>(recv.data_ptr());
    p.cl = (M <= chunk_tokens) ? 1 : 0;
    p.lag = (M <= chunk_tokens) ? pf::MAXLAG : 6;

    constexpr auto kernel = pf::moe_prefill_kernel<Shape>;
    sglang::host::runtime::set_max_dynamic_smem_per_device<kernel>(dev, pf::kSmemBytes);

    cudaLaunchConfig_t config{};
    cudaLaunchAttribute attrs[2];
    config.gridDim = dim3(grid);
    config.blockDim = dim3(384);
    config.dynamicSmemBytes = pf::kSmemBytes;
    config.stream = stream;
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 2;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 2;

    const int64_t launches = (M + chunk_tokens - 1) / chunk_tokens;
    for (int64_t i = 0; i < launches; ++i) {
      p.first = (i == 0) ? 1 : 0;
      CHECK_CUDA(cudaLaunchKernelEx(&config, kernel, p));
    }

    constexpr int kCtasPerRow = (kH / 8 + 255) / 256;
    const int fin_grid = static_cast<int>(M * kCtasPerRow);
    if (topk == 12) {
      pf::moe_finalize_fast_kernel<kH, 12><<<fin_grid, 256, 0, stream>>>(
          static_cast<const u16*>(recv.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<u16*>(out.data_ptr()),
          static_cast<int>(M),
          static_cast<int>(num_experts),
          topk);
    } else if (topk == 10) {
      pf::moe_finalize_fast_kernel<kH, 10><<<fin_grid, 256, 0, stream>>>(
          static_cast<const u16*>(recv.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<u16*>(out.data_ptr()),
          static_cast<int>(M),
          static_cast<int>(num_experts),
          topk);
    } else if (topk == 8) {
      pf::moe_finalize_fast_kernel<kH, 8><<<fin_grid, 256, 0, stream>>>(
          static_cast<const u16*>(recv.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<u16*>(out.data_ptr()),
          static_cast<int>(M),
          static_cast<int>(num_experts),
          topk);
    } else {
      pf::moe_finalize_fast_kernel<kH, 0><<<fin_grid, 256, 0, stream>>>(
          static_cast<const u16*>(recv.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<u16*>(out.data_ptr()),
          static_cast<int>(M),
          static_cast<int>(num_experts),
          topk);
    }
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sm90_mxfp4_w4a16_moe
}  // namespace sglang

#endif  // SGLANG_SM90_MXFP4_W4A16_PREFILL_ENTRY_CUH_
