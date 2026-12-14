/*
 * Copyright (c) 2026 by FlashInfer team.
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
 */
//
// Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from FlashInfer v0.7.7 (https://github.com/flashinfer-ai/flashinfer, commit
// 7ac8e6a88583dbb9ca027ba25e1787a8305cfd08), csrc/top_p_renorm_specialized.cu. Changed
// by NVIDIA as described below. The FlashInfer NOTICE is reproduced in
// THIRD_PARTY_NOTICES in this directory.
//
// SGLANG_OPT_SPEC_VERIFY_FAST_PROBS: FlashInfer's one-launch thread-block-cluster top-p
// renorm (flashinfer/top_p_renorm_specialized.cuh, FlashInfer #9598, shipped from 0.7.6 on)
// launched from SGLang, so compute capability 10.7 (VR) is served without patching
// FlashInfer. Stock FlashInfer builds and dispatches the kernel only for 10.3 and only for
// is_deterministic=False; the kernel itself is plain sm_90+ cluster / DSMEM code and its
// 64-bit fixed-point sums do not depend on a summation order, so deterministic callers can
// take it too.
//
// The launch is the header's (topp::dispatch over kLaunchConfigs) with a VR launch plan
// (measured with FlashInfer 0.7.7): on 10.7, rows
// of more than 20 long (> 200000) rows run as 16-CTA clusters of 256 threads (config 5),
// 10-31% under configs 7/8 at 40..240 x 262144. Every configuration writes the same output.

#include <climits>
#include <flashinfer/top_p_renorm_specialized.cuh>

#include "tvm_ffi_utils.h"

namespace topp = flashinfer::sampling::top_p_renorm_specialized;

namespace {

inline int plan_launch_sm107(int B, int V) {
  if ((V + 15) / 16 >= 4096 && V > 200000 && B > 20) return 5;
  return topp::plan_launch(B, V);
}

}  // namespace

// probs: [B, V] float32, top_p: [B] float32, renorm_probs: [B, V] float32 (uninitialised is
// fine: every element is written). Launches on the caller's current stream; no host sync.
void top_p_renorm_cluster(TensorView probs, TensorView top_p, TensorView renorm_probs) {
  CHECK_INPUT_AND_TYPE(probs, dl_float32);
  CHECK_INPUT_AND_TYPE(top_p, dl_float32);
  CHECK_INPUT_AND_TYPE(renorm_probs, dl_float32);
  CHECK_DIM(2, probs);
  CHECK_DIM(1, top_p);
  CHECK_DIM(2, renorm_probs);
  CHECK_DEVICE(top_p, probs);
  CHECK_DEVICE(renorm_probs, probs);
  const int64_t batch_size = probs.size(0);
  const int64_t vocab_size = probs.size(1);
  TVM_FFI_ICHECK_EQ(top_p.size(0), batch_size) << "top_p must hold one value per row";
  TVM_FFI_ICHECK_EQ(renorm_probs.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(renorm_probs.size(1), vocab_size);
  // One cluster of up to 16 CTAs per row on grid.x; element offsets within a row are int.
  TVM_FFI_ICHECK_LE(batch_size, INT_MAX / 16) << "batch_size too large for the cluster kernel";
  TVM_FFI_ICHECK_LE(vocab_size, INT_MAX / 2) << "vocab_size too large for the cluster kernel";
  if (batch_size <= 0 || vocab_size <= 0) return;

  ffi::CUDADeviceGuard device_guard(probs.device().device_id);
  const cudaStream_t stream = get_stream(probs.device());
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, probs.device().device_id);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, probs.device().device_id);
  const int B = static_cast<int>(batch_size);
  const int V = static_cast<int>(vocab_size);
  const int config = (major == 10 && minor == 7) ? plan_launch_sm107(B, V) : topp::plan_launch(B, V);
  const float* in = static_cast<const float*>(probs.data_ptr());
  const float* p = static_cast<const float*>(top_p.data_ptr());
  float* out = static_cast<float*>(renorm_probs.data_ptr());
  // The float4 path needs 16-byte aligned rows: V % 4 == 0 and 16-byte aligned bases.
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & uintptr_t(15)) == 0;
  cudaError_t status = ((V & 3) == 0 && aligned)
                           ? topp::dispatch<true>(config, in, p, out, B, V, stream)
                           : topp::dispatch<false>(config, in, p, out, B, V, stream);
  if (status != cudaSuccess) {
    // A rejected launch configuration is not sticky; clear it so the caller's fallback path and
    // later kernels do not observe it.
    (void)cudaGetLastError();
  }
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "top_p_renorm_cluster failed with error code " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(top_p_renorm_cluster, top_p_renorm_cluster);
