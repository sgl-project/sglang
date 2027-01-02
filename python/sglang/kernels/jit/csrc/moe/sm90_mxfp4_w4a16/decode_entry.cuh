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
 * TVM-FFI host entry point for SM90 MXFP4 W4A16 persistent decode MoE.
 */
#ifndef SGLANG_SM90_MXFP4_W4A16_DECODE_ENTRY_CUH_
#define SGLANG_SM90_MXFP4_W4A16_DECODE_ENTRY_CUH_

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "decode.cuh"

namespace sglang {
namespace sm90_mxfp4_w4a16_moe {

template <int kH, int kI>
struct Sm90Mxfp4DecodeMoE {
  static constexpr bool kPN = false;
  static constexpr int kMaxSmem = 232448;
  static constexpr int kNkc1 = kH / 256;
  static constexpr int kNkc2 = kI / 256;

  template <int RW, int NT, int NS, int MW>
  static constexpr int ring_depth() {
    constexpr int KW = 8 / RW;
    constexpr int st1h = (kNkc2 + KW - 1) / KW;
    int a = NS;
    int b = kNkc1 / KW;
    int c = st1h;
    int m = a < b ? a : b;
    return m < c ? m : c;
  }

  static constexpr bool kUseHalfBlocks = kNkc1 % 2 == 0 && kNkc2 % 2 == 0 && kNkc1 / 2 - 1 >= 2 && kNkc2 / 2 >= 2;

  template <int RW, int NT, int NS, int MW>
  struct Cfg {
    static constexpr int kNs = ring_depth<RW, NT, NS, MW>();
    using Layout = dec::DecodeLayout<RW, NT, kNs, MW>;
    using Split = dec::DecodeSplit<kH, kI, RW, kNs>;
    static constexpr int T = 8 * NT;
    static constexpr int KW = 8 / RW;
    static constexpr int XP = 2 * 256 * KW + 16;

    static void buffers(int M, int64_t* sizes) {
      const int64_t pmax = static_cast<int64_t>(kTopKSlots) * M;
      const int64_t tiles = kMaxLocalExperts + (pmax + T - 1) / T;
      auto al = [](int64_t b) { return (b + 255) / 256 * 256; };
      sizes[0] = al(tiles * Split::ST1H * T * XP);
      sizes[1] = (RW == 4) ? 256 : al(tiles * Split::ST1X * T * XP);
      sizes[2] = al(MW < 32 && Split::KSX > 1 ? 4LL * pmax * kH * 4 : 16);
      sizes[3] = al(pmax * kH * 2);
      sizes[4] = 256LL * 64 * 1040;
    }

    static void launch(const dec::Params& p, int smem_cfg, DLDevice dev, int sm_count, cudaStream_t stream) {
      static_assert(Layout::kSmemBytes <= kMaxSmem, "decode config exceeds SM90 smem");
      constexpr auto fn = dec::moe_decode_kernel<kH, kI, kPN, RW, NT, kNs, MW>;
      const int smem = smem_cfg > Layout::kSmemBytes ? smem_cfg : Layout::kSmemBytes;
      sglang::host::runtime::set_max_dynamic_smem_per_device<fn>(dev, smem);
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(sm_count);
      cfg.blockDim = dim3(384);
      cfg.dynamicSmemBytes = smem;
      cfg.stream = stream;
      cudaLaunchAttribute attrs[1];
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attrs;
      cfg.numAttrs = 1;
      CHECK_CUDA(cudaLaunchKernelEx(&cfg, fn, p));
    }
  };

  using SmallestCfg = std::conditional_t<kUseHalfBlocks, Cfg<4, 4, 4, 1>, Cfg<8, 4, 3, 1>>;

  template <class F>
  static void dispatch_decode(int M, F&& fn) {
    if constexpr (kMaxLocalExperts <= 128) {
      if (M <= 16) {
        fn.template operator()<SmallestCfg>(232448);
      } else if (M <= 32) {
        fn.template operator()<Cfg<8, 4, 4, 1>>(232448);
      } else if (M <= 64) {
        fn.template operator()<Cfg<8, 4, 4, 2>>(232448);
      } else if (M <= 128) {
        fn.template operator()<Cfg<8, 4, 3, 4>>(232448);
      } else if (M <= 256) {
        fn.template operator()<Cfg<8, 8, 3, 8>>(232448);
      } else if (M <= 512) {
        fn.template operator()<Cfg<8, 8, 2, 16>>(228352);
      } else {
        fn.template operator()<Cfg<8, 8, 2, 32>>(228352);
      }
    } else {
      if (M <= 16) {
        fn.template operator()<SmallestCfg>(232448);
      } else if (M <= 32) {
        fn.template operator()<Cfg<8, 4, 3, 1>>(232448);
      } else if (M <= 64) {
        fn.template operator()<Cfg<8, 4, 3, 2>>(232448);
      } else if (M <= 128) {
        fn.template operator()<Cfg<8, 4, 3, 4>>(232448);
      } else if (M <= 256) {
        fn.template operator()<Cfg<8, 4, 3, 8>>(232448);
      } else {
        fn.template operator()<Cfg<8, 8, 2, 16>>(228352);
      }
    }
  }

  static int64_t workspace_bytes(int64_t max_m) {
    int64_t best = 0;
    for (int m : {16, 32, 64, 128, 256, 512, 1024}) {
      if (m > max_m) continue;
      dispatch_decode(m, [&]<class C>(int /*smem_cfg*/) {
        int64_t sz[5];
        C::buffers(m, sz);
        int64_t tot = sz[0] + sz[1] + sz[2] + sz[3] + sz[4];
        if (tot > best) best = tot;
      });
    }
    return best;
  }

  static int64_t counter_words() {
    return dec::kCounterWords;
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
      tvm::ffi::TensorView ws,
      tvm::ffi::TensorView ctr,
      int64_t num_experts) {
    const int M = static_cast<int>(x.size(0));
    if (M == 0) return;
    const int topk = static_cast<int>(topk_ids.size(1));
    const DLDevice dev = x.device();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    const int sm_count = static_cast<int>(sglang::host::runtime::get_sm_count(dev.device_id));
    dispatch_decode(M, [&]<class C>(int smem_cfg) {
      int64_t sz[5];
      C::buffers(M, sz);
      CHECK_HOST(ws.numel() >= sz[0] + sz[1] + sz[2] + sz[3] + sz[4]) << "sm90_mxfp4_w4a16 decode workspace too small";
      auto* base = static_cast<u8*>(ws.data_ptr());
      dec::Params p{};
      p.M = M;
      p.x = static_cast<const u16*>(x.data_ptr());
      p.ids = static_cast<const int*>(topk_ids.data_ptr());
      p.topk_w = static_cast<const float*>(topk_weights.data_ptr());
      p.w13 = static_cast<const u32*>(w13.data_ptr());
      p.gs13 = static_cast<const float*>(gs13.data_ptr());
      p.gs13_up = static_cast<const float*>(gs13.data_ptr());
      p.w2 = static_cast<const u32*>(w2.data_ptr());
      p.gs2 = static_cast<const float*>(gs2.data_ptr());
      p.nw1 = nullptr;
      p.inter = reinterpret_cast<u16*>(base);
      p.xs = reinterpret_cast<u16*>(base + sz[0]);
      p.ypart = reinterpret_cast<float*>(base + sz[0] + sz[1]);
      p.yh = reinterpret_cast<u16*>(base + sz[0] + sz[1] + sz[2]);
      p.scr = reinterpret_cast<float*>(base + sz[0] + sz[1] + sz[2] + sz[3]);
      p.out = static_cast<u16*>(out.data_ptr());
      p.ctr = static_cast<int*>(ctr.data_ptr());
      p.pmax = kTopKSlots * M;
      p.eps = 1e-6f;
      p.topk = topk;
      p.num_experts = static_cast<int>(num_experts);
      C::launch(p, smem_cfg, dev, sm_count, stream);
    });
  }
};

}  // namespace sm90_mxfp4_w4a16_moe
}  // namespace sglang

#endif  // SGLANG_SM90_MXFP4_W4A16_DECODE_ENTRY_CUH_
