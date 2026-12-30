# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Adapted from:
# https://github.com/vllm-project/vllm/blob/fb6af8bc086328ca6659e72d11ffd4309ce4de22/vllm/model_executor/models/deepseek_v2.py
"""Inference-only DeepseekV2 model."""

from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext
from functools import cached_property, partial
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.activation.silu_and_mul_clamp import (
    silu_and_mul_clamp,
    silu_and_mul_contig_post_quant,
)
from sglang.kernels.ops.activation.silu_mul_mxfp8_cuda import (
    can_use_silu_mul_mxfp8_cuda,
    silu_mul_mxfp8_cuda,
)
from sglang.kernels.ops.gemm.tiny_gemm import tiny_router_gemm_max_tokens
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
)
from sglang.srt.batch_overlap.single_batch_overlap import SboFlags, compute_overlap_args
from sglang.srt.batch_overlap.two_batch_overlap import (
    MaybeTboDeepEPDispatcher,
    model_forward_stages,
)
from sglang.srt.configs.glm_loop import is_glm_loop_config
from sglang.srt.configs.model_config import (
    compute_mla_mscale_scaling,
    dsa_kv_source_layers,
    dsa_layer_skips_topk,
    get_dsa_index_head_dim,
    get_dsa_index_kpool,
    get_dsa_index_n_heads,
    get_dsa_index_topk,
    is_deepseek_dsa,
    is_glm_moe_dsa,
    is_mistral_large_4,
    mla_attention_dcp_size,
)
from sglang.srt.distributed import divide
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import dsa_indexer_cls
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.dsa_token_shard import dsa_token_shard_enabled
from sglang.srt.layers.attention.dsa.utils import (
    maybe_prefetch_next_full_attention_kv,
)
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateAccumulator,
    AuxHiddenStatePacker,
)
from sglang.srt.layers.cp.cp_decode_attn_tp import (
    can_defer_cp_decode_attn_tp,
    configure_cp_decode_attn_tp,
    get_cp_decode_attn_tp_ctx,
)
from sglang.srt.layers.cp.utils import cp_gather_full_sequence_states
from sglang.srt.layers.dcp.planner import (
    prepare_decode_context_parallel_metadata,
)
from sglang.srt.layers.flashinfer_comm_fusion import uses_cutedsl_ar_fusion
from sglang.srt.layers.layer_boundary import (
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
    is_dense_ffn_fully_dp,
)
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.residual import access as residual_access
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearParallelGroup,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    post_experts_all_reduce,
    route_quant_handoff,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.hash_topk import HashTopK
from sglang.srt.layers.moe.kt_ep_wrapper import KTEPWrapperMethod
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInput,
    DispatchOutput,
)
from sglang.srt.layers.moe.topk import (
    BypassedTopKOutput,
    StandardTopKOutput,
    TopK,
    TopKOutput,
    TopKOutputFormat,
    biased_topk_aot_gate_numerics,
    build_precomputed_topk_output,
    can_postprocess_precomputed_topk,
    fused_shared_expert_weight,
    is_expert_remapping_enabled,
    is_routed_scaling_factor_fused_in_topk,
)
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    RoutingMethodType,
    adds_replicated_output_to_partial,
    filter_moe_weight_param_global_expert,
    get_num_fused_shared_experts,
    has_per_rank_fused_shared_slots,
    is_deepep_class_backend,
    is_sbo_enabled,
    is_tbo_enabled,
    should_add_replicated_moe_output,
    sum_post_experts_output,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
    emit_transposed_bpreshuffle_scale,
    materialize_bpreshuffle_fp8_scale,
    view_aiter_fused_rms_transposed_fp8_scale,
)
from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
    Mxfp4FlashinferTrtllmMoEMethod,
    Mxfp8RoutedInputPreQuant,
    maybe_fuse_routed_scale_and_shared_add,
    routed_hidden_size,
)
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    accepts_mxfp8_swizzled_input,
    batch_invariant_or_deterministic,
)
from sglang.srt.layers.quantization.unquant import prefer_bf16_splitk_over_fused_a
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.deepseek_common.attention_backend_handler import (
    AttentionBackendRegistry,
    resolve_rocm_forward_method,
)
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    AttnForwardMethod,
    DeepseekMHAForwardMixin,
    DeepseekMHARocmForwardMixin,
    DeepseekMLACpuForwardMixin,
    DeepseekMLAForwardMixin,
    DeepseekMLAFusedRopeRocmForwardMixin,
    DeepseekMLARocmForwardMixin,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.models.deepseek_common.utils import (
    _get_llama_4_scaling,
    _is_block_scale_fp8,
    _is_cpu,
    _is_cpu_amx_available,
    _is_cuda,
    _is_gfx95_supported,
    _is_hip,
    _is_musa,
    _is_npu,
    _is_xpu,
    is_wint4afp8_or_wint4a16_config,
)
from sglang.srt.models.utils import configure_dflash_capture, is_non_idle_and_non_empty
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import (
    LoRABatchLayout,
    attention_backends,
    get_device,
    get_exec,
    get_forward,
    get_lora,
    get_model,
    get_parallel,
    get_platform,
    get_spec,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import (
    BumpAllocator,
    LazyValue,
    is_sail,
    is_sm90_supported,
    print_info_once,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import (
    use_aiter,
    use_aiter_bpreshuffle_gfx95,
    use_aiter_gfx95,
)
from sglang.srt.utils.custom_op import register_custom_op

_use_aiter = use_aiter()
_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
_use_aiter_gfx95 = use_aiter_gfx95()
if _use_aiter:
    from sglang.srt.layers.rocm_linear_utils import aiter_dsv3_router_gemm

if _use_aiter_gfx95:
    from sglang.srt.layers.rocm_linear_utils import (
        get_dsv3_gemm_output_zero_allocator_size,
    )

if _use_aiter:
    pass

if _is_hip:
    from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_act as _hip_act
    from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as _hip_moe
else:
    _hip_act = None
    _hip_moe = None

if _is_cuda:
    from sglang.kernels.ops.gemm.tiny_gemm import (
        can_use_tiny_gemm_sigmoid_bias_packed,
        tiny_gemm_bf16,
        tiny_gemm_sigmoid_bias_packed,
    )
elif _is_npu:
    from sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu import (
        forward_dsa_core_npu,
        forward_dsa_prepare_npu,
        forward_mha_core_npu,
        forward_mha_prepare_npu,
        forward_mla_core_npu,
        forward_mla_prepare_npu,
        init_modelslim_mla_kv,
        prepare_dcp_extend_metadata_npu,
    )
else:
    pass

from sglang.kernels.ops.gemm.fused_a_gemm import (
    fused_a_gemm_weight_eligible,
    linear_with_fused_a_gemm,
)

logger = logging.getLogger(__name__)

# One-time SGLANG_OPT_MOE_QUANT_ONCE engagement log (see _moe_quant_once_enabled).
_moe_quant_once_logged = False
_is_sail = is_sail()

_enable_pcg_dsv2_dual_stream = (
    _is_cuda and envs.SGLANG_ENABLE_PCG_DSV2_DUAL_STREAM.get()
)


def _silu_and_mul_fp8_quant(
    gate_up: torch.Tensor, *, swiglu_limit: Optional[float] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """silu(gate) * up as per-token-group-128 FP8 (q, scale) in DeepGEMM's scale layout."""
    num_tokens, width = gate_up.shape
    use_ue8m0 = deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
    q = gate_up.new_empty((num_tokens, width // 2), dtype=torch.float8_e4m3fn)
    scale = create_per_token_group_quant_fp8_output_scale(
        x_shape=(num_tokens, width // 2),
        device=gate_up.device,
        group_size=128,
        column_major_scales=use_ue8m0,
        scale_tma_aligned=use_ue8m0,
        scale_ue8m0=use_ue8m0,
    )
    silu_and_mul_contig_post_quant(
        input=gate_up,
        output=q,
        output_scale=scale,
        quant_group_size=128,
        scale_ue8m0=use_ue8m0,
        transposed=use_ue8m0,
        swiglu_limit=swiglu_limit,
    )
    return q, scale


class DeepseekV2MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
        swiglu_limit: Optional[float] = None,
        allow_fused_down: Optional[bool] = None,
        enable_silu_fp8_down_fusion: bool = False,
        *,
        parallel_group: LinearParallelGroup = "tp",
    ) -> None:
        super().__init__()
        self.is_replicated = parallel_group == "replicated"
        self.swiglu_limit = swiglu_limit
        # The fused down path calls deepgemm directly and runs no all-reduce.
        self.allow_fused_down = (
            not reduce_results if allow_fused_down is None else allow_fused_down
        )

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
            parallel_group=parallel_group,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
            parallel_group=parallel_group,
        )
        if not hasattr(self.gate_up_proj, "weight") and hasattr(
            self.gate_up_proj, "weight_packed"
        ):
            self.gate_up_proj.weight = self.gate_up_proj.weight_packed
        if not hasattr(self.down_proj, "weight") and hasattr(
            self.down_proj, "weight_packed"
        ):
            self.down_proj.weight = self.down_proj.weight_packed
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()
        self.use_fused_clamp_act_mul = _is_hip
        self._fused_clamp_fp8_checked = False
        self._fused_clamp_use_fp8 = False
        self._enable_silu_fp8_down_fusion = enable_silu_fp8_down_fusion

    @cached_property
    def _can_fuse_silu_fp8_down(self) -> bool:
        if (
            not self._enable_silu_fp8_down_fusion
            or not _is_cuda
            or self.swiglu_limit is not None
            or get_lora().enable_lora
            or get_lora().lora_paths
            or get_exec().deterministic.enable_deterministic_inference
        ):
            return False
        qm = self.down_proj.quant_method
        if not isinstance(qm, Fp8LinearMethod):
            return False
        block_linear = qm.w8a8_block_fp8_linear
        if isinstance(block_linear, partial):
            block_linear = block_linear.func
        if (
            not qm.block_quant
            or qm.use_mxfp8
            or qm.use_marlin
            or qm.block_fp8_as_mxfp8
            or qm.weight_block_size != [128, 128]
            or not self.down_proj.input_is_parallel
            or (
                not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
                and isinstance(qm.quant_config, Fp8Config)
                and qm.quant_config.scale_fmt == "ue8m0"
            )
            or block_linear is not deepgemm_w8a8_block_fp8_linear_with_fallback
        ):
            return False
        weight = self.down_proj.weight
        if (
            weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or not weight.is_cuda
            or not weight.is_contiguous()
            or weight.data_ptr() % 16 != 0
            or self.down_proj.bias is not None
        ):
            return False
        n, k = weight.shape
        # n % 64: DeepGEMM's N alignment (as in _compute_moe_quant_once_enabled);
        # SiluAndMulContigPostQuantKernel launches k / 8 threads/block (warp-aligned, <= 1024).
        if n % 64 != 0 or k % 256 != 0 or k > 8192:
            return False
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0 and k % 512 != 0:
            return False
        return True

    def forward(
        self,
        x,
        forward_batch=None,
        gemm_output_zero_allocator: BumpAllocator = None,
        gateup_pre_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        if self.is_replicated and x.shape[0] == 0:
            return x

        if (
            getattr(self, "_enable_nvfp4_gemm_swiglu_fusion", False)
            and self.swiglu_limit is None
            and not isinstance(x, tuple)
        ):
            from sglang.kernels.ops.gemm.nvfp4_gemm_swiglu_nvfp4_quant import (
                nvfp4_gemm_swiglu_nvfp4_quant,
            )
            from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

            x_fp4, x_scale = fp4_quantize(
                x, self.gate_up_proj.input_scale_inv, enable_pdl=True
            )
            out_fp4, out_scale = nvfp4_gemm_swiglu_nvfp4_quant(
                x_fp4,
                x_scale,
                self.gate_up_proj.weight_swiglu_interleaved,
                self.gate_up_proj.weight_scale_swiglu_interleaved,
                self.gate_up_proj.alpha,
                self.down_proj.input_scale_inv,
                enable_pdl=True,
            )
            out, _ = self.down_proj((out_fp4, out_scale))
            return out

        if gateup_pre_quant is not None:
            # SGLANG_OPT_MOE_QUANT_ONCE: reuse the caller's per-token-group-128
            # fp8 (q, scale) of x for the gate_up GEMM instead of re-quantizing
            # inside the fp8 linear method. q rows may be padded to a multiple
            # of 4; the caller slices the MLP output back.
            gate_up, _ = self.gate_up_proj(gateup_pre_quant)
        else:
            if (
                gemm_output_zero_allocator is not None
                and x.shape[0] <= 256
                and getattr(self.gate_up_proj, "weight", None) is not None
                and self.gate_up_proj.weight.dtype == torch.uint8
            ):
                y = gemm_output_zero_allocator.allocate(
                    x.shape[0] * self.gate_up_proj.output_size_per_partition
                ).view(x.shape[0], self.gate_up_proj.output_size_per_partition)
                x = (x, None, y)

            gate_up, _ = self.gate_up_proj(x)

        if _is_sail and self.allow_fused_down:
            # Imported here so that no other platform loads the SAIL package.
            from sglang.srt.hardware_backend.sail.quantization.fp8_fused_down import (
                can_fuse_fp8_down_proj,
                fused_fp8_down_proj,
            )

            if can_fuse_fp8_down_proj(self.down_proj, gate_up):
                return fused_fp8_down_proj(self.down_proj, gate_up, self.swiglu_limit)
        # Fast path: fused silu+clamp+fp8_quant+deepgemm when conditions met.
        # Only valid when down_proj does NOT need an all-reduce and its weights
        # are fp8 (uint8 storage with weight_scale_inv).
        if (
            self.swiglu_limit is not None
            and self.allow_fused_down
            and getattr(self.down_proj, "weight", None) is not None
            and self.down_proj.weight.dtype == torch.uint8
            and hasattr(self.down_proj, "weight_scale_inv")
        ):
            down_input_fp8, down_input_scale = _silu_and_mul_fp8_quant(
                gate_up, swiglu_limit=float(self.swiglu_limit)
            )
            down_output = gate_up.new_empty(
                (gate_up.shape[0], self.down_proj.output_size), dtype=torch.bfloat16
            )
            deep_gemm_wrapper.gemm_nt_f8f8bf16(
                (down_input_fp8, down_input_scale),
                (self.down_proj.weight, self.down_proj.weight_scale_inv),
                down_output,
            )
            return down_output

        if (
            self._enable_silu_fp8_down_fusion
            and self._can_fuse_silu_fp8_down
            and not torch.compiler.is_compiling()
            and not get_forward().sp_active
            and gate_up.ndim == 2
            and gate_up.shape[0] > 0
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
        ):
            x, _ = self.down_proj(_silu_and_mul_fp8_quant(gate_up))
            return x

        if self.use_fused_clamp_act_mul and not self._fused_clamp_fp8_checked:
            _hip_act.resolve_fused_clamp_route(self, gate_up.shape[-1] // 2)

        # an MXFP8 down_proj takes fp8 + ue8m0 straight from the Triton epilogue instead of
        # aiter's bf16 output plus a separate quant launch.
        if (
            self.use_fused_clamp_act_mul
            and self.swiglu_limit is not None
            and self._hip_act_fp8_grid
        ):
            x = _hip_act.silu_and_mul_clamp(self, gate_up)
        elif self.use_fused_clamp_act_mul and self.swiglu_limit is not None:
            from aiter.ops.triton.fusions.fused_clamp_act_mul import (
                fused_clamp_act_mul,
            )

            if self._fused_clamp_use_fp8:
                from aiter import dtypes

                _emit_bpre = emit_transposed_bpreshuffle_scale(
                    gate_up.shape[0], on_bpreshuffle_gfx95=_use_aiter_bpreshuffle_gfx95
                )
                x_fp8, x_scale = fused_clamp_act_mul(
                    gate_up,
                    swiglu_limit=self.swiglu_limit,
                    activation="silu",
                    dtype_quant=dtypes.fp8,
                    transpose_scale=_emit_bpre,
                )
                if _emit_bpre:
                    x_scale = view_aiter_fused_rms_transposed_fp8_scale(x_scale)
                elif _use_aiter_bpreshuffle_gfx95:
                    x_scale = materialize_bpreshuffle_fp8_scale(x_scale)
                x = (x_fp8, x_scale)
            else:
                x = fused_clamp_act_mul(
                    gate_up,
                    swiglu_limit=self.swiglu_limit,
                    activation="silu",
                )

        # Fallback: fused silu+clamp kernel (still faster than unfused)
        elif self.swiglu_limit is not None:
            if _is_hip:
                x = _hip_act.silu_and_mul_clamp(self, gate_up)
            elif _is_npu:
                x = torch.ops.npu.npu_clipped_swiglu(
                    gate_up,
                    alpha=1,
                    limit=self.swiglu_limit,
                    bias=0,
                    interleaved=False,
                )
            else:
                M, N = gate_up.shape
                x = gate_up.new_empty((M, N // 2))
                silu_and_mul_clamp(gate_up, x, float(self.swiglu_limit))
        else:
            if (
                _is_cuda
                and not get_forward().sp_active
                and self.down_proj.input_is_parallel
                and gate_up.shape[0] > 0
                and accepts_mxfp8_swizzled_input(self.down_proj)
                and can_use_silu_mul_mxfp8_cuda(gate_up)
            ):
                x = Mxfp8SwizzledInput(*silu_mul_mxfp8_cuda(gate_up))
            else:
                x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


def routes_with_fp32_correction_bias(config) -> bool:
    """GLM-5.3-Flash's 288 fp32 biases per layer sit in a ~0.4-wide band where bf16
    keeps 8-11 of them, which reorders top-k, so it routes with the fp32 bias."""
    return config.model_type == "glm5_next_text"


class MoEGate(nn.Module):
    def __init__(
        self,
        config,
        quant_config,
        prefix: str = "",
        is_hash_moe: bool = False,
        is_deepseek_v4: bool = False,
        vl_correction_bias: bool = False,
    ):
        super().__init__()
        self.is_deepseek_v4 = is_deepseek_v4
        self.weight = nn.Parameter(
            torch.empty(
                (config.n_routed_experts, config.hidden_size),
                dtype=(
                    torch.float32
                    if getattr(config, "router_fp32", False)
                    else torch.get_default_dtype()
                ),
            )
        )
        if config.topk_method == "noaux_tc" and not is_hash_moe:
            correction_bias_dtype = torch.float32
            # GLM-5.2's bias sits at an offset where its spread is only a few bf16 ULPs
            # wide, so bf16 collapses it and reorders top-k routing. HF stores it fp32.
            if (
                quant_config is not None
                and not is_glm_moe_dsa(config)
                and not routes_with_fp32_correction_bias(config)
            ):
                if _use_aiter and quant_config.get_name() in (
                    "fp8",
                    "compressed_tensors",
                    "quark",
                ):
                    correction_bias_dtype = torch.bfloat16
            correction_bias = torch.empty(
                (config.n_routed_experts), dtype=correction_bias_dtype
            )
            if quant_config is not None and quant_config.get_name() == "expert_pack":
                correction_bias.zero_()
            self.e_score_correction_bias = nn.Parameter(correction_bias)
        else:
            self.e_score_correction_bias = None
        self.e_score_correction_bias_vl = None
        if vl_correction_bias:
            self.e_score_correction_bias_vl = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
        if _is_cpu and _is_cpu_amx_available:
            self.quant_method = PackWeightMethod(weight_names=["weight"])
        self.tiny_router_gemm_max_tokens = tiny_router_gemm_max_tokens(
            num_experts=config.n_routed_experts,
            hidden_size=config.hidden_size,
            weight_dtype=self.weight.dtype,
        )
        # Rows up to which the ROCm split-K router serves the gate (-1: never)
        self.rocm_router_max_tokens = (
            _hip_moe.router_max_tokens(self, config, is_hash_moe) if _is_hip else -1
        )
        # A model whose reference deployment computes fp32 router logits with
        # one cuBLAS GEMM at every batch size sets this: the small-batch kernel
        # sums in another order, which can swap a near-tied expert.
        self.cublas_fp32_logits = _is_cuda and getattr(
            config, "router_logits_cublas_fp32", False
        )

    def forward(
        self,
        hidden_states,
        gemm_output_zero_allocator: BumpAllocator = None,
        forward_batch: ForwardBatch = None,
    ):
        if self.weight.dtype == torch.float32:
            return F.linear(hidden_states.float(), self.weight)

        if use_intel_amx_backend(self):
            return torch.ops.sgl_kernel.weight_packed_linear(
                hidden_states,
                self.weight,
                None,  # bias
                True,  # is_vnni
            )

        if self.cublas_fp32_logits:
            return torch.mm(hidden_states, self.weight.t(), out_dtype=torch.float32)

        if get_exec().deterministic.enable_deterministic_inference:
            if _is_cuda or _is_hip:
                return torch.mm(hidden_states, self.weight.t(), out_dtype=torch.float32)
            return F.linear(hidden_states.float(), self.weight.float(), None)

        if hidden_states.shape[0] <= self.tiny_router_gemm_max_tokens:
            logits = tiny_gemm_bf16(
                hidden_states,
                self.weight,
                out_dtype=torch.float32,
            )
        elif _use_aiter:
            logits = aiter_dsv3_router_gemm(hidden_states, self.weight)
        elif not _is_cuda:
            logits = F.linear(hidden_states, self.weight, None)
        else:
            # cuBLAS bf16 x bf16 -> fp32 GEMM (torch.mm's out_dtype kwarg is CUDA-only)
            from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

            logits = linear_bf16_fp32(hidden_states, self.weight)

        return logits


class MoEOutput(NamedTuple):
    """A MoE block's pieces, before anything merges or reduces them. ``routed`` is
    a deferred finalize handle or the raw routed rows."""

    routed: Any
    shared: Optional[torch.Tensor]
    experts: nn.Module
    routed_scaling_factor: float
    shared_is_replicated: bool

    def get_merged(self) -> torch.Tensor:
        """Merge the pieces, leaving the reduction to the caller."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
            finalize_flashinfer_trtllm_deferred_output,
        )

        # NOTE: normal TP-sharded shared expert out
        shared = None if self.shared_is_replicated else self.shared
        if isinstance(self.routed, FlashInferTrtllmDeferredFinalizeOutput):
            return finalize_flashinfer_trtllm_deferred_output(self.routed, shared)
        return maybe_fuse_routed_scale_and_shared_add(
            self.experts,
            self.routed,
            shared,
            self.routed_scaling_factor,
        )


class MergedMoEOutput(MoEOutput):
    """Merged routed rows with a replicated shared output still separate."""

    def get_merged(self) -> torch.Tensor:
        return self.routed


def _scale_routed_and_add_shared(
    routed: torch.Tensor,
    shared: Optional[torch.Tensor],
    *,
    routed_scaling_factor: float,
    fused_in_topk: bool,
) -> torch.Tensor:
    """Apply any outstanding routed scale before adding the shared output."""
    if shared is not None:
        if fused_in_topk:
            return shared.add_(routed)
        return shared.add_(routed, alpha=routed_scaling_factor)
    if not fused_in_topk:
        routed *= routed_scaling_factor
    return routed


class CpMxfp8MoEInput(NamedTuple):
    routed: torch.Tensor
    scale: torch.Tensor
    topk: StandardTopKOutput
    local_shared: torch.Tensor


class GatheredMxfp8MoEInput(NamedTuple):
    routed: torch.Tensor
    routed_scale: torch.Tensor
    shared: torch.Tensor
    shared_scale: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor


# Picked, not measured: only eager (non-graph) ML4 forwards reach it; larger
# batches keep the shared expert on the main stream.
_DEFERRED_SHARED_OVERLAP_MAX_TOKENS = 512


class DeepseekV2MoE(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        routed_quant_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
        is_deepseek_v4: bool = False,
        vl_correction_bias: bool = False,
        reduce_results: bool = True,
        serves_fused_mxfp4: bool = True,
    ):
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        # False when a stage boundary completes this output's sum.
        self.reduce_results = reduce_results
        self.tp_size = get_parallel().tp_size
        self.moe_ep_size = get_parallel().moe_ep_size
        self.moe_runner_backend = get_moe_runner_backend()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_shared_experts = config.n_shared_experts
        self._deferred_finalize_max_tokens = (
            envs.SGLANG_MOE_DEFERRED_FINALIZE_MAX_TOKENS.get()
        )
        self._deferred_finalize_max_tokens_explicit = (
            envs.SGLANG_MOE_DEFERRED_FINALIZE_MAX_TOKENS.is_set()
        )

        n_shared_experts = (
            0 if config.n_shared_experts is None else int(config.n_shared_experts)
        )
        # num_fused_shared_experts drives weight remapping in deepseek_weight_loader:
        # mlp.shared_experts → mlp.experts.256 when > 0.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        assert self.num_fused_shared_experts in (0, n_shared_experts), (
            f"The model fuses {self.num_fused_shared_experts} shared experts, but "
            f"this MoE block has {n_shared_experts}."
        )

        # DeepEP and MegaMOE shared expert fusion: shared expert is fused into
        # the same MoE kernel as a local expert at each EP rank. Expert layout
        # is expanded from 256 routed to 256+EP_size (e.g. 272 for EP=16).
        _uses_per_rank_shared_slots = has_per_rank_fused_shared_slots(
            self.num_fused_shared_experts
        )

        if _uses_per_rank_shared_slots:
            # 256 routed + EP_size shared slots = 272 experts total (for EP=16)
            num_experts_for_moe = config.n_routed_experts + self.moe_ep_size
            top_k_for_moe = config.num_experts_per_tok + 1  # 8 routed + 1 shared
            # Interleaving for DeepEP/MegaMOE dispatch is handled by TopK internally.
        else:
            num_experts_for_moe = (
                config.n_routed_experts + self.num_fused_shared_experts
            )
            top_k_for_moe = config.num_experts_per_tok + self.num_fused_shared_experts

        self.config = config
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        self.routed_quant_stream = routed_quant_stream
        self.is_nextn = is_nextn
        self.is_deepseek_v4 = is_deepseek_v4
        self.is_mistral_large_4 = is_mistral_large_4(config)
        # ML4's shared-expert overlap and fused silu+FP8 down are validated on SM100 only.
        self._ml4_sm100_fast_paths = self.is_mistral_large_4 and get_platform().is_sm100
        n_hash_layers = getattr(config, "num_hash_layers", 0)
        self.is_hash = layer_id < n_hash_layers and not (is_deepseek_v4 and is_nextn)

        if self.tp_size > config.n_routed_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.n_routed_experts}."
            )

        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. "
                "Only silu is supported for now."
            )

        self.gate = MoEGate(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("gate", prefix),
            is_hash_moe=self.is_hash,
            is_deepseek_v4=is_deepseek_v4,
            vl_correction_bias=vl_correction_bias,
        )

        # scaling factor for fused shared experts on AMD-platform.
        # DeepEP/MegaMOE doesn't need this: shared expert is only computed on home rank
        # (not all-reduced), so no 1/ep_size correction is needed.
        fused_shared_experts_scaling_factor = None
        if (
            self.moe_ep_size > 1
            and self.num_fused_shared_experts > 0
            and not _uses_per_rank_shared_slots
        ):
            # if enable_ep_moe tp_szie == ep_size, every gpu get shared experts gemm output
            # so we scale with 1 / self.moe_ep_size in ep mode which will make it equalation as in tp mode
            # with fused_shared_experts
            fused_shared_experts_scaling_factor = 1.0 / float(self.moe_ep_size)

        uses_expert_location = not (is_nextn and is_deepseek_v4)
        num_redundant_experts = (
            get_exec().moe.ep_num_redundant_experts if uses_expert_location else 0
        )
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=num_experts_for_moe + num_redundant_experts,
            num_fused_shared_experts=self.num_fused_shared_experts,
            top_k=top_k_for_moe,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=self.layer_id,
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            routing_method_type=getattr(
                config, "routing_method_type", RoutingMethodType.DeepSeekV3
            ),
            swiglu_limit=getattr(config, "swiglu_limit", None),
            serves_fused_mxfp4=serves_fused_mxfp4,
            prefix=add_prefix("experts", prefix),
            uses_expert_location=uses_expert_location,
            # Not Qwen3.5-specific: any block-FP8 FusedMoE layer may defer finalize.
            enable_qwen35_fp8_deferred_finalize=(
                envs.SGLANG_ENABLE_MOE_DEFERRED_FINALIZE.get()
                and self.is_mistral_large_4
            ),
        )

        if self.is_hash and not (is_nextn and is_deepseek_v4):
            self.topk = HashTopK(
                topk=config.num_experts_per_tok,
                num_experts=config.n_routed_experts,
                vocab_size=config.vocab_size,
                scoring_func=config.scoring_func,
                routed_scaling_factor=self.routed_scaling_factor,
                apply_routed_scaling_factor_on_output=self.experts.should_fuse_routed_scaling_factor_in_topk,
                layer_id=self.layer_id,
            )
            # Hash routing folds the factor only when its flag asks for it.
            self.routed_scaling_factor_fused_in_topk = (
                self.topk.apply_routed_scaling_factor_on_output
            )
        else:
            # Default: grouped noaux_tc top-k. Covers V3/V3.2/GLM-5/Glm4MoeLite.
            # One group, no correction bias (Mistral Large 4) is plain top-k.
            use_grouped_topk = not (
                self.is_mistral_large_4
                and config.n_group == 1
                and config.topk_group == 1
                and self.gate.e_score_correction_bias is None
                and self.num_fused_shared_experts == 0
            )
            topk_kwargs = dict(
                top_k=config.num_experts_per_tok,
                layer_id=self.layer_id,
                renormalize=config.norm_topk_prob,
                use_grouped_topk=use_grouped_topk,
                num_expert_group=config.n_group if use_grouped_topk else None,
                topk_group=config.topk_group if use_grouped_topk else None,
                scoring_func=config.scoring_func,
                correction_bias=self.gate.e_score_correction_bias,
                quant_config=quant_config,
                routed_scaling_factor=self.routed_scaling_factor,
                apply_routed_scaling_factor_on_output=self.experts.should_fuse_routed_scaling_factor_in_topk,
                fused_shared_experts_scaling_factor=fused_shared_experts_scaling_factor,
                aot_gate_numerics=getattr(config, "router_aot_gate_numerics", False),
                # Some Fp4 MoE backends require the output format to be bypassed but the MTP layers are unquantized
                # and requires the output format to be standard (except trtllm). We use quant_config to determine the output format.
                output_format=(
                    TopKOutputFormat.STANDARD
                    if (quant_config is None)
                    and (not get_moe_runner_backend().is_flashinfer_trtllm())
                    else None
                ),
                is_fp4_experts=getattr(quant_config, "is_fp4_experts", False),
            )
            # DSV4 override: ungrouped sqrtsoftplus.
            if is_deepseek_v4:
                topk_kwargs.update(
                    use_grouped_topk=False,
                    scoring_func=config.scoring_func,
                    sqrtsoftplus_log1p=(
                        getattr(config, "model_type", None) == "deepseek_v41"
                    ),
                    fused_gate_packed_ids=(
                        getattr(config, "model_type", None) == "deepseek_v41"
                    ),
                    # aiter's topk_gating folds the factor regardless; the flag makes
                    # the other routes (e.g. the vision routing fallback) fold too.
                    apply_routed_scaling_factor_on_output=(
                        True
                        if _use_aiter
                        else self.experts.should_fuse_routed_scaling_factor_in_topk
                    ),
                )
            self.topk = TopK(**topk_kwargs)
            self.topk.bind_runner_backend(
                self.experts.runner_backend,
                routing_method_type=self.experts.routing_method_type,
            )
            self.routed_scaling_factor_fused_in_topk = (
                is_routed_scaling_factor_fused_in_topk(self.topk.topk_config)
            )
            if (
                _use_aiter
                and self.num_fused_shared_experts > 0
                and not _uses_per_rank_shared_slots
                and not self.routed_scaling_factor_fused_in_topk
            ):
                # Compensate for both post-MoE scaling and EP replication.
                self.topk.topk_config.fused_shared_experts_scaling_factor = (
                    fused_shared_expert_weight(
                        routed_scaling_factor=self.routed_scaling_factor,
                        fused_in_topk=self.routed_scaling_factor_fused_in_topk,
                    )
                    * (
                        fused_shared_experts_scaling_factor
                        if fused_shared_experts_scaling_factor is not None
                        else 1.0
                    )
                )

        self.shared_experts_is_int8 = False
        self.shared_experts_is_fp8 = False
        self.shared_experts_weight_block_size = None
        self.shared_experts: Optional[DeepseekV2MLP] = None
        self._shared_expert_tp1 = False
        self.cp_local_shared = False
        self.mega_shared_l1_weights = None
        # SMs a separate shared expert keeps beside a decode MegaMoE (0: none).
        self.mega_moe_decode_reserved_sms = 0
        self.mega_shared_l2_weights = None
        # Shared experts: skip when fused into MoE kernel
        # (self.num_fused_shared_experts > 0) or when DeepEP/MegaMOE fusion is enabled.
        if (
            config.n_shared_experts is not None
            and config.n_shared_experts > 0
            and self.num_fused_shared_experts == 0
            and not _uses_per_rank_shared_slots
        ):
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts
            # Only the full-width CP stage can run the K128 shared MLP on
            # its own rows and gather just the routed MXFP8 operand.
            self.cp_local_shared = (
                is_glm_loop_config(config)
                and not is_nextn
                and get_parallel().enable_prefill_cp
                and get_parallel().attn_cp_size == self.tp_size > 1
                and self.experts.runner_backend == MoeRunnerBackend.FLASHINFER_TRTLLM
                and isinstance(self.experts.quant_method, Fp8MoEMethod)
                and self.experts.quant_method.block_fp8_as_mxfp8
                and self.experts.supports_routed_deferred_finalize
                and not self.topk.enable_waterfill
                and not batch_invariant_or_deterministic()
                and get_exec().moe.ep_dispatch_algorithm != "fake"
                and can_postprocess_precomputed_topk(self.topk.topk_config)
            )
            _shared_expert_use_tp1 = (
                self.cp_local_shared
                or get_moe_a2a_backend().is_deepep()
                or get_moe_a2a_backend().is_pplx()
                or get_moe_a2a_backend().is_mooncake()
                or get_moe_a2a_backend().is_nixl()
                or get_moe_a2a_backend().is_mori()
                or get_moe_a2a_backend().is_ascend_fuseep()
                or get_moe_a2a_backend().is_flashinfer()
                or get_moe_a2a_backend().is_megamoe()
                or get_moe_a2a_backend().is_flashinfer_megamoe()
                or get_moe_a2a_backend().is_deepep_v2()
                or get_moe_a2a_backend().is_ascend_ops()
                or get_moe_a2a_backend().is_mscclpp()
                or should_use_flashinfer_cutlass_moe_fp4_allgather()
                or envs.SGLANG_SHARED_EXPERT_TP1.get()
            )
            self.shared_experts = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                swiglu_limit=getattr(config, "swiglu_limit", None),
                enable_silu_fp8_down_fusion=self._ml4_sm100_fast_paths,
                prefix=add_prefix("shared_experts", prefix),
                parallel_group="replicated" if _shared_expert_use_tp1 else "tp",
            )
            if _is_cpu:
                # shared_expert_cpu needs 2D W8A16 weights
                self.shared_experts.gate_up_proj.cpu_w8a16_only = True
                self.shared_experts.down_proj.cpu_w8a16_only = True
            # Flags must be set before weight load so
            # process_weights_after_loading sees them and builds the
            # [Up, Gate]-interleaved weight + scale.
            from sglang.srt.layers.quantization.fp4_utils import (
                get_fp4_gemm_runner_backend,
            )
            from sglang.srt.layers.quantization.modelopt_quant import (
                ModelOptFp4LinearMethod,
            )

            fc1_n = self.shared_experts.gate_up_proj.output_size_per_partition
            if (
                get_platform().is_sm100
                # The fused kernel bypasses the LoRA wrappers.
                and not (get_lora().enable_lora or get_lora().lora_paths)
                and isinstance(
                    self.shared_experts.gate_up_proj.quant_method,
                    ModelOptFp4LinearMethod,
                )
                and self.shared_experts.gate_up_proj.quant_method.quant_mode == "w4a4"
                and get_fp4_gemm_runner_backend().supports_swiglu_fusion()
                and isinstance(
                    self.shared_experts.down_proj.quant_method,
                    ModelOptFp4LinearMethod,
                )
                and fc1_n % 128 == 0
                and self.shared_experts.swiglu_limit is None
                and not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
            ):
                self.shared_experts.gate_up_proj._interleave_for_swiglu_fusion = True
                self.shared_experts._enable_nvfp4_gemm_swiglu_fusion = True
                self.shared_experts.down_proj._accepts_prequantized_fp4 = True
            self._shared_expert_tp1 = _shared_expert_use_tp1
            is_packed_weight = (
                hasattr(self.shared_experts.gate_up_proj.quant_method, "quant_config")
                and self.shared_experts.gate_up_proj.quant_method.quant_config.get_name()
                in {
                    "awq",
                    "awq_marlin",
                    "moe_wna16",
                }
            )
            shared_gate_up_weight = getattr(
                self.shared_experts.gate_up_proj, "weight", None
            )
            if shared_gate_up_weight is None:
                shared_gate_up_weight = getattr(
                    self.shared_experts.gate_up_proj, "qweight", None
                )
            if shared_gate_up_weight is None:
                raise ValueError(
                    "shared expert gate/up projection has no weight storage"
                )
            self.shared_experts_is_int8 = (
                not is_packed_weight and shared_gate_up_weight.dtype == torch.int8
            )
            self.shared_experts_is_fp8 = (
                not is_packed_weight
                and shared_gate_up_weight.dtype == torch.float8_e4m3fn
            )
            if self.shared_experts_is_fp8 and not _is_npu:
                if (
                    _use_aiter
                    and config.quantization_config.get("quant_method")
                    == "compressed-tensors"
                ):
                    # For compressed-tensors ptpc model, don't need to check the weight_block_size
                    pass
                else:
                    assert (
                        self.shared_experts.gate_up_proj.quant_method.quant_config.weight_block_size
                        == self.shared_experts.down_proj.quant_method.quant_config.weight_block_size
                    )
                    self.shared_experts_weight_block_size = self.shared_experts.gate_up_proj.quant_method.quant_config.weight_block_size

        self.top_k = config.num_experts_per_tok

        if (
            get_moe_a2a_backend().is_deepep()
            or get_moe_a2a_backend().is_mooncake()
            or get_moe_a2a_backend().is_nixl()
            or get_moe_a2a_backend().is_mori()
            or get_moe_a2a_backend().is_ascend_fuseep()
            or get_moe_a2a_backend().is_deepep_v2()
            or get_moe_a2a_backend().is_ascend_ops()
        ):
            # TODO: we will support tp < ep in the future
            self.ep_size = get_parallel().moe_ep_size
            self.num_experts = (
                config.n_routed_experts + get_exec().moe.ep_num_redundant_experts
            )
            self.renormalize = config.norm_topk_prob
            self.topk_group = config.topk_group
            self.num_expert_group = config.n_group
            self.correction_bias = (
                self.gate.e_score_correction_bias.data
                if self.gate.e_score_correction_bias is not None
                else None
            )

        self._enable_a2a_moe = (
            get_moe_a2a_backend().is_deepep()
            or get_moe_a2a_backend().is_mooncake()
            or get_moe_a2a_backend().is_nixl()
            or get_moe_a2a_backend().is_mori()
            or get_moe_a2a_backend().is_ascend_fuseep()
            or get_moe_a2a_backend().is_flashinfer()
            or get_moe_a2a_backend().is_deepep_v2()
            or get_moe_a2a_backend().is_ascend_ops()
        )
        self._fuse_shared_experts_inside_sbo = SboFlags.fuse_shared_experts_inside_sbo()
        # SGLANG_OPT_MOE_QUANT_ONCE eligibility, resolved lazily on first
        # forward (weights and runner are final by then). None = undecided.
        self._moe_quant_once: Optional[bool] = None

        # Only the routed TRT-LLM FP8 path returns this permuted-row ABI.
        self._supports_rounded_mxfp8_finalize = (
            _is_cuda
            and get_platform().is_sm100
            and self.shared_experts is not None
            and not self._shared_expert_tp1
            and not self._fuse_shared_experts_inside_sbo
            and not self.num_fused_shared_experts
            and not self._enable_a2a_moe
            and not get_lora().enable_lora
            and isinstance(self.experts, FusedMoE)
            and self.experts.supports_routed_deferred_finalize
            and self.experts.runner_backend.value == "flashinfer_trtllm"
            and getattr(self.experts.quant_method, "use_mxfp8", False)
            and not self.experts.reduce_results
            and self.experts.hidden_size == 6144
            and self.experts.top_k == 8
            and self.experts.num_local_experts == 32
            and self.experts.num_experts == 256
            and self.experts.intermediate_size_per_partition == 2048
        )
        self._rounded_prefill_finalize = (
            self._supports_rounded_mxfp8_finalize
            and envs.SGLANG_OPT_MXFP8_PREFILL_FINALIZE.get()
        )
        if self._rounded_prefill_finalize:
            print_info_once(
                "Rounded MXFP8 prefill finalize enabled for large eager batches."
            )
        elif getattr(getattr(self.experts, "quant_method", None), "use_mxfp8", False):
            print_info_once(
                "Using native MXFP8 finalize (optimization disabled or unsupported layout)."
            )

        if get_moe_runner_backend().is_gluon():
            if getattr(config, "model_type", None) != "glm_moe_dsa":
                raise RuntimeError(
                    "--moe-runner-backend gluon supports only GLM-5.2/5.3 "
                    "Quark MXFP4 checkpoints"
                )
            from sglang.srt.layers.moe.glm_mxfp4_gluon import (
                GlmMxfp4GluonMoeBackend,
            )
            from sglang.srt.layers.moe.gluon_backend import bind_gluon_moe_backend

            bind_gluon_moe_backend(self, GlmMxfp4GluonMoeBackend())

    def get_moe_weights(self):
        # EPLB only rebalances physical routed experts. Fused shared expert
        # slots live after each rank's routed slots and must stay stable.
        num_local_experts_for_eplb = (
            self.experts.num_local_experts - self.num_fused_shared_experts
        )

        return [
            x.data[:num_local_experts_for_eplb]
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]

    def mega_moe_buffer(self):
        from sglang.srt.layers.moe.mega_moe import _mega_moe_buffer

        return _mega_moe_buffer(self)

    def _can_dual_stream_graph(self, hidden_states: torch.Tensor) -> bool:
        return (
            _enable_pcg_dsv2_dual_stream
            and (is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph())
            and self.moe_runner_backend.is_flashinfer_trtllm()
            and self.alt_stream is not None
            and self.num_fused_shared_experts == 0
            and hidden_states.shape[0] > 0
            and self.shared_experts is not None
            and getattr(self.experts, "use_flashinfer_trtllm_moe", False)
            and not self._enable_a2a_moe
            and not self._fuse_shared_experts_inside_sbo
            and not self.is_hash
            and self.topk.topk_config.output_format == TopKOutputFormat.BYPASSED
            and not is_expert_remapping_enabled()
            and get_exec().moe.ep_dispatch_algorithm not in ("fake", "lp")
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        gemm_output_zero_allocator: BumpAllocator = None,
        input_ids: Optional[torch.Tensor] = None,
        input_ids_global: Optional[torch.Tensor] = None,
        skip_shared_experts: bool = False,
        return_moe_output: bool = False,
        leave_output_sum: bool = False,
        dp_finalize_target=None,
        cp_finalize_target=None,
    ) -> Union[torch.Tensor, MoEOutput]:
        """``return_moe_output`` asks for the pieces unmerged, as `MoEOutput`; only
        the TP paths honor it. Distinct from `get_forward().defer_moe_finalize`,
        the V2/V3 layer-boundary handoff. ``leave_output_sum`` returns those
        pieces with the selected finalize kernel, for
        a boundary that owns reduction and the replicated shared add."""
        from sglang.srt.layers.moe.gluon_backend import (
            forward_gluon_moe,
            should_use_gluon_moe,
        )
        from sglang.srt.layers.moe.mega_moe import forward_mega_moe, should_use_mega_moe

        routed = self.__dict__.pop("_routed_prequant", None)
        if routed is not None:
            return self._forward_routed_prequant(
                routed, return_moe_output, leave_output_sum
            )

        num_token_non_padded = (
            forward_batch.moe_num_token_non_padded()
            if forward_batch is not None
            else None
        )
        if should_use_gluon_moe(self):
            output = forward_gluon_moe(
                self,
                hidden_states,
                gemm_output_zero_allocator=gemm_output_zero_allocator,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                skip_shared_experts=skip_shared_experts,
                num_token_non_padded=num_token_non_padded,
            )
            return self._finalize_normal_output(output, None)

        if should_use_mega_moe(self, hidden_states):
            return forward_mega_moe(
                self,
                hidden_states,
                forward_batch,
                input_ids_global=input_ids_global,
            )

        use_vision_topk = (
            self.gate.e_score_correction_bias_vl is not None and not self.is_hash
        )
        if use_vision_topk and _is_hip:
            use_vision_topk = _hip_moe.batch_has_images(forward_batch)
        if not self._enable_a2a_moe:
            if not skip_shared_experts and self._can_dual_stream_graph(hidden_states):
                fwd = get_forward()
                if leave_output_sum:
                    routed, shared = dsv4_flashinfer_moe_dual_stream_outputs(
                        hidden_states,
                        self.layer_id,
                        fwd.mlp_reduce_scatter,
                        self._shared_expert_tp1,
                    )
                    return MergedMoEOutput(
                        routed,
                        shared if self._shared_expert_tp1 else None,
                        self.experts,
                        1.0,
                        self._shared_expert_tp1,
                    )
                return dsv2_flashinfer_moe_dual_stream_graph(
                    hidden_states,
                    self.layer_id,
                    fwd.mlp_reduce_scatter,
                )
            elif (
                not skip_shared_experts
                and self.alt_stream is not None
                and self.num_fused_shared_experts == 0
                and hidden_states.shape[0] > 0
                and get_is_capture_mode()
                and not is_in_breakable_cuda_graph()
            ):
                return self.forward_normal_dual_stream(
                    hidden_states,
                    gemm_output_zero_allocator,
                    input_ids,
                    input_ids_global=input_ids_global,
                    use_vision_topk=use_vision_topk,
                    return_moe_output=return_moe_output,
                    leave_output_sum=leave_output_sum,
                    dp_finalize_target=dp_finalize_target,
                    cp_finalize_target=cp_finalize_target,
                )
            else:
                return self.forward_normal(
                    hidden_states,
                    gemm_output_zero_allocator,
                    input_ids,
                    input_ids_global=input_ids_global,
                    skip_shared_experts=skip_shared_experts,
                    use_vision_topk=use_vision_topk,
                    return_moe_output=return_moe_output,
                    leave_output_sum=leave_output_sum,
                    cp_finalize_target=cp_finalize_target,
                )
        else:
            return self.forward_deepep(
                hidden_states, forward_batch, input_ids_global=input_ids_global
            )

    @cached_property
    def _supports_fused_fp8_block_decode_router(self) -> bool:
        """Whether decode routing can fuse into fp8_block_decode_moe's route_amax launch."""
        from sglang.kernels.ops.moe import fp8_block_decode_moe

        topk_config = getattr(self.topk, "topk_config", None)
        qm = self.experts.quant_method
        return bool(
            _is_cuda
            and not getattr(self, "is_hash", False)
            and not self._shared_expert_tp1
            and self.num_fused_shared_experts == 0
            and self.experts.supports_routed_deferred_finalize
            and not getattr(self.topk, "enable_waterfill", False)
            and get_moe_runner_backend().is_flashinfer_trtllm_fp8_block_decode()
            and get_moe_a2a_backend().is_none()
            and fp8_block_decode_moe.is_supported_arch()
            and topk_config is not None
            and getattr(topk_config, "aot_gate_numerics", False)
            and getattr(topk_config, "scoring_func", None) == "sigmoid"
            and getattr(topk_config, "num_expert_group", None) in (None, 1)
            and topk_config.shared_experts.num_fused_shared_experts == 0
            and getattr(topk_config, "correction_bias", None) is not None
            and getattr(topk_config, "correction_bias").ndim == 1
            and getattr(qm, "block_quant", False)
            and self.experts.moe_ep_rank == 0
            and self.experts.num_local_experts == self.experts.num_experts
            and fp8_block_decode_moe.is_fused_router_supported_shape(
                self.experts.num_local_experts,
                topk_config.top_k,
                self.experts.hidden_size,
                self.experts.intermediate_size_per_partition,
            )
        )

    @cached_property
    def _fused_fp8_block_router_max_tokens(self) -> int:
        from sglang.kernels.ops.moe import fp8_block_decode_moe

        return fp8_block_decode_moe.FUSED_ROUTER_MAX_TOKENS

    @cached_property
    def _supports_fused_shared_mxfp8_decode(self) -> bool:
        """Whether the single block-FP8 UE8M0 shared expert can fuse directly into
        ``fp8_block_decode_moe``'s MXFP8 persistent kernel, removing the ``alt_stream``
        fork/join and separate shared-expert GEMV/DeepGEMM launches."""
        from sglang.kernels.ops.moe import fp8_block_decode_moe
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

        shared = self.shared_experts
        if not (
            _is_cuda
            and not self._shared_expert_tp1
            and self.num_fused_shared_experts == 0
            and shared is not None
            and isinstance(shared, DeepseekV2MLP)
            and shared.swiglu_limit is None
            and shared.gate_up_proj.bias is None
            and shared.down_proj.bias is None
            and self.shared_experts_is_fp8
            and isinstance(shared.gate_up_proj.quant_method, Fp8LinearMethod)
            and isinstance(shared.down_proj.quant_method, Fp8LinearMethod)
            and shared.gate_up_proj.weight.dtype == torch.float8_e4m3fn
            and shared.down_proj.weight.dtype == torch.float8_e4m3fn
            and self.experts.supports_routed_deferred_finalize
            and get_moe_runner_backend().is_flashinfer_trtllm_fp8_block_decode()
            and get_moe_a2a_backend().is_none()
            and fp8_block_decode_moe.is_supported_arch()
            and getattr(self.experts.w13_weight, "mxfp8_trtllm_layout", False)
            and self.experts.moe_ep_rank == 0
            and self.experts.num_local_experts == self.experts.num_experts
        ):
            return False
        gu_qm = shared.gate_up_proj.quant_method
        dn_qm = shared.down_proj.quant_method
        gu_scale = shared.gate_up_proj.weight_scale_inv
        dn_scale = shared.down_proj.weight_scale_inv
        is_block128_ue8m0 = (
            self.shared_experts_weight_block_size == [128, 128]
            and gu_scale.dtype == torch.int32
            and dn_scale.dtype == torch.int32
        )
        # TRT-LLM dense MXFP8 shuffles weights in-place, so only plain row-major layouts qualify.
        is_native_mxfp8 = (
            getattr(gu_qm, "use_mxfp8", False)
            and getattr(dn_qm, "use_mxfp8", False)
            and gu_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
            and dn_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
            and not getattr(
                getattr(gu_qm, "mxfp8_dense_backend", None),
                "is_flashinfer_trtllm",
                lambda: False,
            )()
            and not getattr(
                getattr(dn_qm, "mxfp8_dense_backend", None),
                "is_flashinfer_trtllm",
                lambda: False,
            )()
        )
        if not (is_block128_ue8m0 or is_native_mxfp8):
            return False
        runner_cfg = self.experts.moe_runner_config
        topk_config = getattr(self.topk, "topk_config", None)
        if topk_config is None:
            return False
        hidden = int(self.experts.hidden_size)
        inter = int(self.experts.intermediate_size_per_partition)
        if is_native_mxfp8 and not (
            tuple(gu_scale.shape) == (2 * inter, hidden // 32)
            and tuple(dn_scale.shape) == (hidden, inter // 32)
        ):
            return False
        return bool(
            runner_cfg.activation == "silu"
            and runner_cfg.is_gated
            and runner_cfg.gemm1_alpha is None
            and runner_cfg.gemm1_beta is None
            and runner_cfg.gemm1_clamp_limit is None
            and runner_cfg.swiglu_limit is None
            and tuple(shared.gate_up_proj.weight.shape) == (2 * inter, hidden)
            and tuple(shared.down_proj.weight.shape) == (hidden, inter)
            and fp8_block_decode_moe.is_fused_shared_supported_shape(
                self.experts.num_local_experts, topk_config.top_k, hidden, inter
            )
        )

    @cached_property
    def _fused_shared_mxfp8_max_tokens(self) -> int:
        from sglang.kernels.ops.moe import fp8_block_decode_moe

        return fp8_block_decode_moe.MAX_TOKENS

    @cached_property
    def _supports_packed_gate_route_shared_mxfp8(self) -> bool:
        """Whether gate GEMM can emit packed (radix_key << 32 | act_bits) directly
        into ``fp8_block_decode_moe_packed_router_shared``."""
        from sglang.kernels.ops.moe import fp8_block_decode_moe

        if not (
            self._supports_fused_fp8_block_decode_router
            and self._supports_fused_shared_mxfp8_decode
            and not _is_hip
            and self.gate.weight.dtype == torch.bfloat16
            and not getattr(self.gate, "cublas_fp32_logits", False)
            and not use_intel_amx_backend(self.gate)
        ):
            return False
        topk_config = getattr(self.topk, "topk_config", None)
        if topk_config is None:
            return False
        num_experts = int(self.experts.num_local_experts)
        hidden = int(self.experts.hidden_size)
        inter = int(self.experts.intermediate_size_per_partition)
        return bool(
            can_use_tiny_gemm_sigmoid_bias_packed(
                num_experts, hidden, self.gate.weight.dtype
            )
            and fp8_block_decode_moe.is_packed_router_supported_shape(
                num_experts, topk_config.top_k, hidden, inter
            )
        )

    @cached_property
    def _packed_gate_route_max_tokens(self) -> int:
        from sglang.kernels.ops.moe import fp8_block_decode_moe

        return fp8_block_decode_moe.PACKED_ROUTER_MAX_TOKENS

    def _register_fused_shared_mxfp8_update_guard(self) -> None:
        if not self._supports_fused_shared_mxfp8_decode:
            return
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            mark_fused_shared_mxfp8_weight_cache_error,
        )

        mark_fused_shared_mxfp8_weight_cache_error(self)
        mark_fused_shared_mxfp8_weight_cache_error(self.shared_experts)

    def _get_fused_shared_mxfp8_weights(
        self,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            get_or_pack_shared_expert_mxfp8,
        )

        shared = self.shared_experts
        assert shared is not None
        return get_or_pack_shared_expert_mxfp8(
            shared.gate_up_proj.weight,
            shared.gate_up_proj.weight_scale_inv,
            shared.down_proj.weight,
            shared.down_proj.weight_scale_inv,
            allow_pack=not torch.cuda.is_current_stream_capturing(),
            owners=(self, shared),
        )

    @cached_property
    def _stages_route_quant_nvfp4(self) -> bool:
        """The AOT-numerics router can hand its fused linear NVFP4 quant to the
        NVFP4 TRT-LLM runner (sigmoid_topk_nvfp4_quant)."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            trtllm_nvfp4_hidden_alignment,
        )
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4FusedMoEMethod,
        )

        qm = self.experts.quant_method
        topk_config = getattr(self.topk, "topk_config", None)
        rb = get_moe_runner_backend()
        use_per_token = bool(
            getattr(
                getattr(qm, "quant_config", None),
                "use_per_token_activation",
                False,
            )
        )
        is_gated = bool(
            getattr(getattr(self.experts, "moe_runner_config", None), "is_gated", True)
        )
        hidden_size = getattr(self.experts, "hidden_size", None)
        hidden_aligned = getattr(
            self.experts, "trtllm_padded_hidden_size", None
        ) is None and (
            hidden_size is None
            or hidden_size
            % trtllm_nvfp4_hidden_alignment(
                use_per_token_activation=use_per_token, is_gated=is_gated
            )
            == 0
        )
        return bool(
            _is_cuda
            and getattr(topk_config, "aot_gate_numerics", False)
            and (rb.is_flashinfer_trtllm() or rb.is_flashinfer_trtllm_routed())
            and get_moe_a2a_backend().is_none()
            and isinstance(qm, ModelOptNvFp4FusedMoEMethod)
            and not use_per_token
            and hidden_aligned
            and getattr(self.experts, "w13_input_scale_quant", None) is not None
        )

    @cached_property
    def _stages_route_quant(self) -> bool:
        """The AOT-numerics router can hand its fused fp8 group-128 quant to the
        FP8 TRT-LLM runner (sigmoid_topk_fp8_quant)."""
        qm = self.experts.quant_method
        topk_config = getattr(self.topk, "topk_config", None)
        block = getattr(getattr(qm, "quant_config", None), "weight_block_size", None)
        return bool(
            getattr(topk_config, "aot_gate_numerics", False)
            and get_moe_runner_backend().is_flashinfer_trtllm()
            and get_moe_a2a_backend().is_none()
            and getattr(qm, "block_quant", False)
            and not getattr(qm, "use_mxfp8", True)
            and block is not None
            and block[-1] == 128
        )

    def _forward_routed_prequant(
        self, routed, return_moe_output: bool, leave_output_sum: bool
    ) -> Union[torch.Tensor, MoEOutput]:
        """Routed experts on rows routed and MXFP8-quantized before the DP gather
        (SGLANG_HIP_DP_ROUTED_MXFP8_GATHER); the shared expert ran on the local rows."""
        from sglang.srt.layers.moe.token_dispatcher.standard import GatheredMxfp8Scale

        final_hidden_states = self.experts(
            routed.hidden_q,
            routed.topk_output,
            pre_quant_input=GatheredMxfp8Scale(routed.scale),
        )
        if not (_use_aiter and self.routed_scaling_factor_fused_in_topk):
            final_hidden_states *= self.routed_scaling_factor
        if return_moe_output or leave_output_sum:
            return MoEOutput(
                routed=final_hidden_states,
                shared=None,
                experts=self.experts,
                routed_scaling_factor=self.routed_scaling_factor,
                shared_is_replicated=self._shared_expert_tp1,
            )
        return self._finalize_normal_output(final_hidden_states, None)

    def forward_gathered_prequant(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Shared and routed experts on rows routed and FP8-quantized before a
        gather. ``hidden_states`` gives only the rows' shape and dtype; its
        values are never read. ``pre_quant_input`` holds row-major scales."""
        q, scale = pre_quant_input
        # The shared expert's FP8 linears take column-major scales.
        shared_scale = (
            scale.t().contiguous().t() if self.shared_experts is not None else scale
        )
        shared_output = self._forward_shared_experts(
            hidden_states, pre_quant_input=(q, shared_scale)
        )
        final_hidden_states = self.experts(
            hidden_states, topk_output, pre_quant_input=pre_quant_input
        )
        final_hidden_states = maybe_fuse_routed_scale_and_shared_add(
            self.experts,
            final_hidden_states,
            None if self._shared_expert_tp1 else shared_output,
            self.routed_scaling_factor,
        )
        return self._finalize_normal_output(final_hidden_states, shared_output)

    def forward_normal_dual_stream(
        self,
        hidden_states: torch.Tensor,
        gemm_output_zero_allocator: BumpAllocator = None,
        input_ids: Optional[torch.Tensor] = None,
        input_ids_global: Optional[torch.Tensor] = None,
        use_vision_topk: bool = False,
        return_moe_output: bool = False,
        leave_output_sum: bool = False,
        dp_finalize_target=None,
        cp_finalize_target=None,
    ) -> Union[torch.Tensor, MoEOutput]:
        # Note(kpham-sgl): issue order satisfies 3 constraints:
        # - no stream explosion: main (routed) issued before alt block -> capture reuses 1 alt stream;
        # - PDL overlap: routed is the last main-stream kernel (fuses w/ residual add);
        # - dispose_tensor: disabled during capture (CaptureFlags.disable_dispose_tensor) so the routed
        #   deep_gemm does not free hidden_states, which the shared expert reads on the alt stream.
        use_flashinfer_trtllm_bypass = get_forward().flashinfer_trtllm_bypass
        current_stream = torch.cuda.current_stream()
        # Quantize-once (SGLANG_OPT_MOE_QUANT_ONCE) must happen on the main
        # stream BEFORE the alt-stream fork so both consumers see it.
        pre_quant_input = (
            None
            if use_flashinfer_trtllm_bypass
            else self._maybe_quant_moe_input_once(hidden_states)
        )
        staged = False
        has_shared_output = (
            hidden_states.shape[0] > 0 and self.num_fused_shared_experts == 0
        )
        shared_mxfp8 = None
        if (
            not use_flashinfer_trtllm_bypass
            and pre_quant_input is None
            and has_shared_output
            and self._supports_fused_shared_mxfp8_decode
            and hidden_states.dtype == torch.bfloat16
            and 0 < hidden_states.shape[0] <= self._fused_shared_mxfp8_max_tokens
            and (
                self._deferred_finalize_max_tokens <= 0
                or hidden_states.shape[0] <= self._deferred_finalize_max_tokens
            )
            and not is_in_breakable_cuda_graph()
            and not is_in_tc_piecewise_cuda_graph()
        ):
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

            if not is_batch_invariant_mode_enabled():
                shared_mxfp8 = self._get_fused_shared_mxfp8_weights()
        alt_stream_waited = shared_mxfp8 is None
        if alt_stream_waited:
            self.alt_stream.wait_stream(current_stream)
        should_quant_routed_input_mxfp8 = (
            not use_flashinfer_trtllm_bypass
            and pre_quant_input is None
            and self._should_quant_routed_input_mxfp8(hidden_states)
        )
        if should_quant_routed_input_mxfp8:
            self.routed_quant_stream.wait_stream(current_stream)
        should_quant_routed_input_nvfp4 = (
            not use_flashinfer_trtllm_bypass
            and pre_quant_input is None
            and self._should_quant_routed_input_nvfp4(hidden_states)
        )
        if should_quant_routed_input_nvfp4:
            self.routed_quant_stream.wait_stream(current_stream)

        # Fast path: fuse AOT sigmoid + correction_bias + radix key directly into
        # the BF16 MMA gate GEMM, handing packed int64 (key << 32 | act_bits) to
        # route_packed_shared_amax_kernel (1+M CTAs, CTA 0 zeroes counters pre-PDL).
        fuse_fp8_block_router = False
        packed_gate_ka = None
        if (
            not _is_hip
            and not use_flashinfer_trtllm_bypass
            and not use_vision_topk
            and pre_quant_input is None
            and shared_mxfp8 is not None
            and self._supports_packed_gate_route_shared_mxfp8
            and 0 < hidden_states.shape[0] <= self._packed_gate_route_max_tokens
            and (
                self._deferred_finalize_max_tokens <= 0
                or hidden_states.shape[0] <= self._deferred_finalize_max_tokens
            )
            and not get_exec().deterministic.enable_deterministic_inference
            and not is_expert_remapping_enabled()
            and not (
                self.topk.topk_config.allow_routed_experts_capture
                and get_global_expert_distribution_recorder().recording
            )
        ):
            num_token_non_padded, expert_location_dispatch_info = (
                self.topk.routing_inputs()
            )
            requires_remapping = expert_location_dispatch_info is not None and (
                expert_location_dispatch_info.ep_dispatch_algorithm in ("fake", "lp")
            )
            if num_token_non_padded is None and not requires_remapping:
                packed_gate_ka = tiny_gemm_sigmoid_bias_packed(
                    hidden_states,
                    self.gate.weight,
                    self.topk.topk_config.correction_bias,
                )
                fuse_fp8_block_router = True
                topk_output = BypassedTopKOutput(
                    hidden_states=hidden_states,
                    raw_router_logits=packed_gate_ka,
                    topk_config=self.topk.topk_config,
                )

        try:
            if packed_gate_ka is None:
                # router_logits: (num_tokens, n_experts)
                if _is_hip:
                    router_logits, router_logits_partials = _hip_moe.forward_gate(
                        self,
                        hidden_states,
                        gemm_output_zero_allocator,
                        fused_gate=not use_flashinfer_trtllm_bypass
                        and not use_vision_topk,
                    )
                else:
                    router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
                    router_logits_partials = None
                if use_flashinfer_trtllm_bypass:
                    topk_output = self.topk.forward_cuda(hidden_states, router_logits)
                else:
                    topk_kwargs = (
                        {"input_ids": input_ids_global}
                        if getattr(self, "is_hash", False)
                        else {}
                    )
                    if router_logits_partials is not None:
                        topk_kwargs["router_logits_partials"] = router_logits_partials
                    if use_vision_topk:
                        topk_output = vision_topk(
                            self,
                            router_logits,
                            input_ids_global,
                        )
                    elif (
                        pre_quant_input is None
                        and router_logits_partials is None
                        and has_shared_output
                        and self._supports_fused_fp8_block_decode_router
                        and hidden_states.dtype == torch.bfloat16
                        and 0
                        < hidden_states.shape[0]
                        <= self._fused_fp8_block_router_max_tokens
                        and (
                            self._deferred_finalize_max_tokens <= 0
                            or hidden_states.shape[0]
                            <= self._deferred_finalize_max_tokens
                        )
                        and router_logits.dtype in (torch.float32, torch.bfloat16)
                        and router_logits.stride(-1) == 1
                        and not is_expert_remapping_enabled()
                        and not (
                            self.topk.topk_config.allow_routed_experts_capture
                            and get_global_expert_distribution_recorder().recording
                        )
                    ):
                        num_token_non_padded, expert_location_dispatch_info = (
                            self.topk.routing_inputs()
                        )
                        requires_remapping = (
                            expert_location_dispatch_info is not None
                            and (
                                expert_location_dispatch_info.ep_dispatch_algorithm
                                in ("fake", "lp")
                            )
                        )
                        if num_token_non_padded is None and not requires_remapping:
                            fuse_fp8_block_router = True
                            topk_output = BypassedTopKOutput(
                                hidden_states=hidden_states,
                                raw_router_logits=router_logits,
                                topk_config=self.topk.topk_config,
                            )
                        else:
                            topk_output = self.topk(
                                hidden_states,
                                router_logits,
                                **topk_kwargs,
                            )
                    else:
                        staged = pre_quant_input is None and (
                            self._stages_route_quant or self._stages_route_quant_nvfp4
                        )
                        if staged:
                            route_quant_handoff.stage(
                                hidden_states,
                                nvfp4_global_scale=(
                                    self.experts.w13_input_scale_quant
                                    if self._stages_route_quant_nvfp4
                                    else None
                                ),
                            )
                        topk_output = self.topk(
                            hidden_states,
                            router_logits,
                            **topk_kwargs,
                        )
            # Issued after the router so the main chain stays on the main stream at replay.
            routed_pre_quant_input = pre_quant_input
            if should_quant_routed_input_mxfp8:
                with torch.cuda.stream(self.routed_quant_stream):
                    x_q, x_sf = self.experts.quant_method.quantize_routed_input(
                        hidden_states, routed_hidden_size(self.experts)
                    )
                    ready = self.routed_quant_stream.record_event()
                routed_pre_quant_input = Mxfp8RoutedInputPreQuant(x_q, x_sf, ready)
            elif should_quant_routed_input_nvfp4:
                from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                    Nvfp4RoutedInputPreQuant,
                    quantize_hidden_states_fp4,
                )

                with torch.cuda.stream(self.routed_quant_stream):
                    x_q, x_sf = quantize_hidden_states_fp4(
                        hidden_states,
                        self.experts.w13_input_scale_quant,
                        enable_pdl=False,
                    )
                    ready = self.routed_quant_stream.record_event()
                routed_pre_quant_input = Nvfp4RoutedInputPreQuant(x_q, x_sf, ready)
            deferred_finalize = fuse_fp8_block_router or (
                has_shared_output
                and not self._shared_expert_tp1
                and (
                    self.experts.supports_deferred_finalize
                    if topk_output.format == TopKOutputFormat.BYPASSED
                    else self.experts.supports_routed_deferred_finalize
                )
                and (
                    self._effective_deferred_finalize_max_tokens() <= 0
                    or hidden_states.shape[0]
                    <= self._effective_deferred_finalize_max_tokens()
                )
            )
            # NOTE: if `return_moe_output`, always try to defer finalize
            deferred_finalize = deferred_finalize or (
                return_moe_output
                and isinstance(
                    self.experts.quant_method, Mxfp4FlashinferTrtllmMoEMethod
                )
            )
            use_dp_finalize = (
                dp_finalize_target is not None
                and not deferred_finalize
                and topk_output.format == TopKOutputFormat.STANDARD
                and topk_output.topk_weights.dtype == torch.float32
            )
            if deferred_finalize or use_dp_finalize:
                final_hidden_states = self.experts.forward_deferred_finalize(
                    hidden_states,
                    topk_output,
                    pre_quant_input=routed_pre_quant_input,
                    shared_mxfp8=shared_mxfp8,
                )
            elif use_flashinfer_trtllm_bypass:
                final_hidden_states = self.experts.forward_impl(
                    hidden_states, topk_output
                )
            elif routed_pre_quant_input is not None:
                final_hidden_states = self.experts(
                    hidden_states, topk_output, pre_quant_input=routed_pre_quant_input
                )
            else:
                final_hidden_states = self.experts(hidden_states, topk_output)
        finally:
            if staged:
                route_quant_handoff.clear()
        if (
            not _is_cuda
            and not _is_musa
            and not (_use_aiter and self.routed_scaling_factor_fused_in_topk)
            or isinstance(self.experts.quant_method, KTEPWrapperMethod)
        ):
            final_hidden_states *= self.routed_scaling_factor

        fused_shared_output = (
            getattr(final_hidden_states, "shared_output", None)
            if deferred_finalize
            else None
        )
        if fused_shared_output is not None:
            shared_output = fused_shared_output
        else:
            if not alt_stream_waited:
                self.alt_stream.wait_stream(current_stream)
            # Shared expert on alt stream, issued AFTER the main (routed) branch. See note above.
            # Only the quant-once fp8 pair is shared with it; the routed MXFP8 pre-quant is not.
            with torch.cuda.stream(self.alt_stream):
                shared_output = self._forward_shared_experts(
                    hidden_states,
                    gemm_output_zero_allocator,
                    pre_quant_input=pre_quant_input,
                )

            # The routed-input pre-quant was already joined inside the routed MoE apply.
            current_stream.wait_stream(self.alt_stream)

        if use_dp_finalize:
            return dp_finalize_target.finalize(final_hidden_states, shared_output)

        if deferred_finalize and get_forward().defer_moe_finalize:
            # deferred_finalize excludes _shared_expert_tp1, so the shared add folds in.
            assert shared_output is not None
            from sglang.srt.layers.layer_boundary.fusions.moe_finalize import (
                MoeDeferredFinalize,
            )

            return MoeDeferredFinalize.from_flashinfer(
                final_hidden_states,
                gated_shared_output=shared_output,
                m=hidden_states.shape[0],
                reduce=sum_post_experts_output,
            )

        if return_moe_output or leave_output_sum:
            return MoEOutput(
                routed=final_hidden_states,
                shared=shared_output,
                experts=self.experts,
                routed_scaling_factor=self.routed_scaling_factor,
                shared_is_replicated=self._shared_expert_tp1,
            )

        if deferred_finalize:
            if (
                cp_finalize_target is not None
                and not self.reduce_results
                and not self._shared_expert_tp1
            ):
                return cp_finalize_target.finalize(final_hidden_states, shared_output)
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                finalize_flashinfer_trtllm_deferred_output,
            )

            final_hidden_states = finalize_flashinfer_trtllm_deferred_output(
                final_hidden_states,
                shared_output,
            )
        else:
            final_hidden_states = maybe_fuse_routed_scale_and_shared_add(
                self.experts,
                final_hidden_states,
                None if self._shared_expert_tp1 else shared_output,
                self.routed_scaling_factor,
            )
        if self.reduce_results:
            final_hidden_states = post_experts_all_reduce(final_hidden_states)
        # TP1 shared experts are replicated: add them after this block's
        # all-reduce, or on TP rank 0 only when the stage boundary sums.
        if self._shared_expert_tp1 and self._adds_replicated_output():
            final_hidden_states += shared_output
        return final_hidden_states

    def gate_and_topk(
        self,
        hidden_states: torch.Tensor,
        gemm_output_zero_allocator: BumpAllocator,
        input_ids_global: Optional[torch.Tensor],
        use_vision_topk: bool,
    ):
        # router_logits: (num_tokens, n_experts)
        if _is_hip:
            router_logits, router_logits_partials = _hip_moe.forward_gate(
                self,
                hidden_states,
                gemm_output_zero_allocator,
                fused_gate=not use_vision_topk,
            )
        else:
            router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
            router_logits_partials = None
        topk_kwargs = (
            {"input_ids": input_ids_global} if getattr(self, "is_hash", False) else {}
        )
        if router_logits_partials is not None:
            topk_kwargs["router_logits_partials"] = router_logits_partials
        if use_vision_topk:
            return vision_topk(self, router_logits, input_ids_global)
        return self.topk(hidden_states, router_logits, **topk_kwargs)

    def _effective_deferred_finalize_max_tokens(
        self, *, cp_block_mxfp8: bool = False
    ) -> int:
        if (
            not self._deferred_finalize_max_tokens_explicit
            and self.experts.runner_backend is not None
            and (
                cp_block_mxfp8
                or self.experts.runner_backend.is_flashinfer_trtllm_mxfp8_decode()
            )
        ):
            return 32768
        return self._deferred_finalize_max_tokens

    def _finalize_normal_output(
        self,
        final_hidden_states: torch.Tensor,
        shared_output: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.reduce_results:
            final_hidden_states = post_experts_all_reduce(final_hidden_states)
        if (
            shared_output is not None
            and self._shared_expert_tp1
            and self._adds_replicated_output()
        ):
            final_hidden_states += shared_output
        return final_hidden_states

    @cached_property
    def supports_mxfp8_dp_finalize(self) -> bool:
        if not (
            self._supports_rounded_mxfp8_finalize
            and envs.SGLANG_OPT_MXFP8_DECODE_FINALIZE_RS.get()
            and envs.SGLANG_OPT_DP_COLLECTIVES.get()
            and not self.reduce_results
            and self.alt_stream is not None
            and 0 < self._deferred_finalize_max_tokens < 384
            and get_parallel().attn_dp_size
            == get_parallel().tp_size
            == self.moe_ep_size
            == 8
            and get_parallel().attn_tp_size == get_parallel().attn_cp_size == 1
            and torch.cuda.get_device_capability() == (10, 0)
        ):
            return False
        import flashinfer

        return flashinfer.__version__ == "0.7.4"

    @cached_property
    def supports_mxfp8_dp_gather(self) -> bool:
        if (
            not self._rounded_prefill_finalize
            or not envs.SGLANG_OPT_MXFP8_DP_GATHER.get()
        ):
            return False

        import flashinfer

        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher

        # The wire format matches this version's saturation and exceptional values.
        return (
            flashinfer.__version__ == "0.7.4"
            and not self.is_nextn
            and not self.is_hash
            and not self.experts._dwdp_bound
            and not self.experts.moe_runner_config.inplace
            and self.gate.e_score_correction_bias_vl is None
            and self.topk.topk_config.aot_gate_numerics
            and self.topk.topk_config.output_format == TopKOutputFormat.STANDARD
            and not self.topk.enable_waterfill
            and not is_expert_remapping_enabled()
            and get_exec().moe.ep_dispatch_algorithm not in ("fake", "lp")
            and get_exec().moe.expert_distribution_recorder_mode is None
            and not get_exec().features.enable_return_routed_experts
            and isinstance(self.experts.dispatcher, StandardDispatcher)
            and self.experts.dispatcher.skip_local_expert_mapping
            and getattr(
                self.shared_experts.gate_up_proj.quant_method, "use_mxfp8", False
            )
            and self.shared_experts.gate_up_proj.quant_method.mxfp8_dense_backend.is_deep_gemm()
            and get_parallel().attn_cp_size == 1
            and get_parallel().attn_dp_size == 8
            and get_parallel().moe_ep_size == 8
        )

    def gather_prefill_operand(self, local, forward_batch, cp_shard_counts):
        from sglang.srt.layers.dp_attention import (
            get_global_dp_buffer_len,
            is_dp_gatherv_active,
        )
        from sglang.srt.layers.layer_boundary.ops import dp_gather

        sizes = forward_batch.global_num_tokens_cpu
        if (
            cp_shard_counts is None
            and local.dtype == torch.bfloat16
            and is_dp_gatherv_active()
            and forward_batch.dp_padding_mode is not None
            and not forward_batch.dp_padding_mode.is_max_len()
            and sizes is not None
            and len(sizes) == 8
            and all(n == 8192 for n in sizes)
            and get_global_dp_buffer_len() == 65536
            and not get_is_capture_mode()
            and not is_in_tc_piecewise_cuda_graph()
            and not is_in_breakable_cuda_graph()
        ):
            # Match the full BF16 gather's treatment of short or padded local
            # slots. Rank-local sizes must never select a different collective.
            if local.shape[0] < 8192:
                padded = local.new_zeros((8192, local.shape[1]))
                padded[: local.shape[0]].copy_(local)
                local = padded
            else:
                local = local[:8192]
            topk = self.gate_and_topk(local, None, None, False)
            from sglang.kernels.ops.moe.mxfp8_dp_gather import gather_mxfp8_inputs

            print_info_once(
                "Gathering quantized MXFP8 routed and shared inputs on saturated prefill rows."
            )
            return GatheredMxfp8MoEInput(
                *gather_mxfp8_inputs(local, topk, get_parallel().tp_group, sizes)
            )
        return dp_gather(local, forward_batch, cp_shard_counts)

    def forward_gathered_mxfp8(self, operand: GatheredMxfp8MoEInput):
        from sglang.kernels.ops.moe.moe_finalize_prefill import rounded_finalize_add

        # Materialized routed kernels consume only the ids and weights.
        topk = StandardTopKOutput(operand.topk_weights, operand.topk_ids, None)
        routed = self.experts.forward_deferred_finalize(
            operand.routed, topk, input_scale=operand.routed_scale
        )
        shared = self._forward_shared_experts(
            operand.shared, pre_quant_input=(operand.shared, operand.shared_scale)
        )
        return self._finalize_normal_output(
            rounded_finalize_add(
                routed.gemm2_out,
                routed.expanded_idx_to_permuted_idx,
                routed.expert_weights,
                shared,
            ),
            None,
        )

    def _gather_cp_routed_mxfp8(self, local: torch.Tensor) -> CpMxfp8MoEInput:
        from sglang.kernels.ops.gemm.mxfp8_cp_meta import pack_cp_mxfp8_meta
        from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        shared = self._forward_shared_experts(local)
        cfg = self.topk.topk_config
        # GLM Loop's ordinary selector, before placement, capture or accounting.
        weights, ids = biased_topk_aot_gate_numerics(
            gating_output=self.gate(local),
            correction_bias=cfg.correction_bias,
            topk=cfg.top_k,
            renormalize=cfg.renormalize,
            num_expert_group=cfg.num_expert_group,
            num_fused_shared_experts=0,
            routed_scaling_factor=cfg.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=cfg.apply_routed_scaling_factor_on_output,
        )
        q, scales = flashinfer_mxfp8_quantize(local, False)
        scales = scales.view(torch.uint8).view(local.shape[0], -1)
        meta = pack_cp_mxfp8_meta(scales, weights, ids)
        full_q = attn_cp_interleave_gather(q.view(torch.uint8)).view(q.dtype)
        # The shared expert consumed BF16 locally. Only linear scales travel
        # with the logical routes, in the same rank order as the CP scatter.
        sf, tw, ti = attn_cp_interleave_gather(meta).split(
            (
                scales.shape[1],
                cfg.top_k * weights.element_size(),
                cfg.top_k * ids.element_size(),
            ),
            dim=1,
        )
        bound, dispatch = self.topk.routing_inputs()
        topk = build_precomputed_topk_output(
            tw.view(weights.dtype).contiguous(),
            ti.view(ids.dtype).contiguous(),
            cfg,
            self.layer_id,
            num_token_non_padded=bound,
            expert_location_dispatch_info=dispatch,
        )
        return CpMxfp8MoEInput(full_q, sf.contiguous(), topk, shared)

    def cp_pre_gather_mxfp8(
        self,
        local_hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[Union[torch.Tensor, CpMxfp8MoEInput]]:
        capturing = get_is_capture_mode() or torch.cuda.is_current_stream_capturing()
        forward_mode = getattr(forward_batch, "forward_mode", None)
        allow_breakable_capture = (
            is_in_breakable_cuda_graph()
            and forward_mode is not None
            and forward_mode.is_context_parallel_extend()
        )
        if not (
            _is_cuda
            and local_hidden_states.dtype == torch.bfloat16
            and local_hidden_states.is_contiguous()
            and local_hidden_states.ndim == 2
            and local_hidden_states.shape[0] >= 128
            and local_hidden_states.shape[0] % 128 == 0
            and local_hidden_states.shape[1] % 128 == 0
            and (not capturing or allow_breakable_capture)
            and not self.experts.moe_runner_config.inplace
            and self.experts.runner_backend is not None
            and self.shared_experts is not None
            and self.num_fused_shared_experts == 0
            and not self._fuse_shared_experts_inside_sbo
            and not self._enable_a2a_moe
            and self.gate.e_score_correction_bias_vl is None
            and not getattr(self, "is_hash", False)
            and not any(
                m is not None for m in (getattr(forward_batch, "mm_inputs", None) or ())
            )
            and not get_forward().defer_moe_finalize
            and not isinstance(self.experts.quant_method, KTEPWrapperMethod)
            and bool(getattr(self.experts.quant_method, "use_mxfp8", False))
            and self.experts.supports_routed_deferred_finalize
            and (
                self.cp_local_shared
                or (
                    self.experts.runner_backend.is_flashinfer_trtllm_mxfp8_decode()
                    and not self._shared_expert_tp1
                    and accepts_mxfp8_swizzled_input(self.shared_experts.gate_up_proj)
                )
            )
        ):
            return None
        cp_size = get_parallel().attn_cp_size
        if cp_size <= 1:
            return None
        total_tokens = local_hidden_states.shape[0] * cp_size
        from sglang.kernels.ops.moe import fp8_block_decode_moe

        # Total tokens within fp8_block_decode_moe.MAX_TOKENS route to the native
        # BF16 block-decode kernel before prequantized MXFP8 operands are consumed.
        if total_tokens <= fp8_block_decode_moe.MAX_TOKENS:
            return None
        max_tok = self._effective_deferred_finalize_max_tokens(
            cp_block_mxfp8=self.cp_local_shared
        )
        if max_tok > 0 and total_tokens > max_tok:
            return None
        if self.cp_local_shared:
            if torch.compiler.is_compiling() or forward_batch.can_run_tbo:
                return None
            return self._gather_cp_routed_mxfp8(local_hidden_states)
        from sglang.kernels.ops.gemm.mxfp8_cp_meta import (
            can_use_mxfp8_cp_meta,
            pack_cp_mxfp8_meta,
            unpack_cp_mxfp8_meta_swizzle,
        )
        from sglang.kernels.ops.gemm.mxfp8_quant_dual import (
            can_use_mxfp8_quant_dual,
            mxfp8_quant_dual,
        )
        from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
        from sglang.srt.layers.moe.topk import (
            StandardTopKOutput,
            StandardTopKOutputPacked,
        )

        if not can_use_mxfp8_quant_dual(local_hidden_states):
            return None
        local_topk = self.gate_and_topk(local_hidden_states, None, None, False)
        if local_topk.format != TopKOutputFormat.STANDARD:
            return None
        local_q, local_sf_lin, local_sf_swz = mxfp8_quant_dual(local_hidden_states)
        full_q = attn_cp_interleave_gather(local_q.view(torch.uint8)).view(
            torch.float8_e4m3fn
        )
        local_pk = (
            local_topk.packed_topk_ids
            if isinstance(local_topk, StandardTopKOutputPacked)
            else None
        )
        if can_use_mxfp8_cp_meta(
            local_sf_lin,
            local_topk.topk_weights,
            local_topk.topk_ids,
            local_pk,
            total_rows=total_tokens,
        ):
            packed_meta = pack_cp_mxfp8_meta(
                local_sf_lin, local_topk.topk_weights, local_topk.topk_ids, local_pk
            )
            full_packed_meta = attn_cp_interleave_gather(packed_meta)
            full_sf_lin, full_sf_swz, full_tw, full_ti, full_packed = (
                unpack_cp_mxfp8_meta_swizzle(
                    full_packed_meta,
                    local_sf_lin.shape[1],
                    local_topk.topk_ids.shape[1],
                    local_topk.topk_weights.dtype,
                    local_topk.topk_ids.dtype,
                    local_pk.dtype if local_pk is not None else None,
                )
            )
        else:
            full_sf_lin = attn_cp_interleave_gather(local_sf_lin)
            full_sf_swz = attn_cp_interleave_gather(
                local_sf_swz.view(local_hidden_states.shape[0] // 128, -1)
            ).reshape(-1)
            full_tw = attn_cp_interleave_gather(local_topk.topk_weights)
            full_ti = attn_cp_interleave_gather(local_topk.topk_ids)
            full_packed = (
                attn_cp_interleave_gather(local_pk) if local_pk is not None else None
            )
        if full_packed is not None:
            full_topk = StandardTopKOutputPacked(
                topk_weights=full_tw,
                topk_ids=full_ti,
                router_logits=None,
                packed_topk_ids=full_packed,
            )
        else:
            full_topk = StandardTopKOutput(
                topk_weights=full_tw,
                topk_ids=full_ti,
                router_logits=None,
            )
        # Zero-stride placeholder preserves [M_full, K] bf16 shape/dtype metadata
        # while routed MoE and shared expert consume the pre-gathered MXFP8 tensors.
        placeholder = torch.empty(
            (1, 1), dtype=torch.bfloat16, device=full_q.device
        ).expand(full_q.shape[0], full_q.shape[1])
        placeholder._mxfp8_cp_pre = (
            (full_q, full_sf_lin),
            Mxfp8SwizzledInput(full_q, full_sf_swz),
            full_topk,
        )
        return placeholder

    def forward_normal(
        self,
        hidden_states: torch.Tensor,
        gemm_output_zero_allocator: BumpAllocator = None,
        input_ids: Optional[torch.Tensor] = None,
        input_ids_global: Optional[torch.Tensor] = None,
        skip_shared_experts: bool = False,
        use_vision_topk: bool = False,
        return_moe_output: bool = False,
        leave_output_sum: bool = False,
        cp_finalize_target=None,
    ) -> Union[torch.Tensor, MoEOutput]:
        if self.shared_experts is not None and use_intel_amx_backend(
            self.shared_experts.gate_up_proj
        ):
            return self.forward_cpu(hidden_states)
        defer_shared = not self.experts.moe_runner_config.inplace
        # PoC (SGLANG_DP_SHARED_EXPERT_LOCAL): shared expert is computed on the LOCAL
        # hidden in the decoder layer (before the dp gather) and added after the
        # reduce_scatterv. When set, never compute/add it here (on the global buffer).
        shared_output = None
        dual_mxfp8_shared_pre_quant = None
        cp_pre = getattr(hidden_states, "_mxfp8_cp_pre", None)
        if cp_pre is not None:
            delattr(hidden_states, "_mxfp8_cp_pre")
            pre_quant_input, dual_mxfp8_shared_pre_quant, topk_output = cp_pre
        elif hidden_states.shape[0] > 0:
            # Quantize-once (SGLANG_OPT_MOE_QUANT_ONCE): only worthwhile when
            # the shared expert also runs here on the same tensor.
            pre_quant_input = (
                None
                if skip_shared_experts
                else self._maybe_quant_moe_input_once(hidden_states)
            )
            if (
                not defer_shared
                and not self._fuse_shared_experts_inside_sbo
                and not skip_shared_experts
            ):
                shared_output = self._forward_shared_experts(
                    hidden_states,
                    gemm_output_zero_allocator,
                    pre_quant_input=pre_quant_input,
                )
            topk_output = (
                _hip_moe.smallm_router_topk_output(self, hidden_states)
                if _use_aiter_gfx95 and not use_vision_topk
                else None
            )
            if topk_output is None:
                topk_output = self.gate_and_topk(
                    hidden_states,
                    gemm_output_zero_allocator,
                    input_ids_global,
                    use_vision_topk,
                )
        else:
            pre_quant_input = None
            shared_output = None
            topk_output = self.topk.empty_topk_output(
                hidden_states.device,
            )

        if self._fuse_shared_experts_inside_sbo and not skip_shared_experts:
            shared_output = None

            def _pre_combine_hook(
                dispatcher: BaseDispatcher, combine_input: CombineInput
            ):
                nonlocal shared_output
                self.alt_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.alt_stream):
                    shared_output = self._forward_shared_experts(
                        hidden_states, gemm_output_zero_allocator
                    )

                pre_combine_hook_handle.remove()

            def _post_combine_hook(
                dispatcher: BaseDispatcher, hidden_states: torch.Tensor
            ):
                nonlocal shared_output
                torch.cuda.current_stream().wait_stream(self.alt_stream)
                post_combine_hook_handle.remove()

            pre_combine_hook_handle = self.experts.dispatcher.register_pre_combine_hook(
                _pre_combine_hook
            )
            post_combine_hook_handle = (
                self.experts.dispatcher.register_post_combine_hook(_post_combine_hook)
            )

        rounded_finalize = (
            self._rounded_prefill_finalize
            and 8192 <= hidden_states.shape[0] <= 65536
            and hidden_states.dtype == torch.bfloat16
            and not self.experts._dwdp_bound
            and not skip_shared_experts
            and not (return_moe_output or leave_output_sum)
            and not torch.compiler.is_compiling()
            and not get_is_capture_mode()
            and not is_in_tc_piecewise_cuda_graph()
            and not is_in_breakable_cuda_graph()
            and (
                topk_output.format == TopKOutputFormat.STANDARD
                or topk_output.format == TopKOutputFormat.BYPASSED
                and (
                    topk_output.num_token_non_padded is not None
                    or topk_output.expert_location_dispatch_info is not None
                )
            )
        )
        # Converted block-FP8 experts use the same routed MXFP8 ABI. Only extend
        # deferral when the CP exit can also consume the reduce-scatter.
        cp_block_mxfp8 = (
            cp_finalize_target is not None
            and self.experts.runner_backend == MoeRunnerBackend.FLASHINFER_TRTLLM
            and isinstance(self.experts.quant_method, Fp8MoEMethod)
            and self.experts.quant_method.block_fp8_as_mxfp8
        )
        deferred_finalize_max_tokens = self._effective_deferred_finalize_max_tokens(
            cp_block_mxfp8=cp_block_mxfp8
        )
        deferred_finalize = (
            _is_cuda
            and hidden_states.shape[0] > 0
            and self.experts.runner_backend is not None
            and (
                cp_block_mxfp8
                or self.experts.runner_backend.is_flashinfer_trtllm_mxfp8_decode()
            )
            and not skip_shared_experts
            and not self._fuse_shared_experts_inside_sbo
            and not self._shared_expert_tp1
            and self.num_fused_shared_experts == 0
            and not return_moe_output
            and not leave_output_sum
            and not get_forward().defer_moe_finalize
            and not isinstance(self.experts.quant_method, KTEPWrapperMethod)
            and (
                self.experts.supports_deferred_finalize
                if topk_output.format == TopKOutputFormat.BYPASSED
                else self.experts.supports_routed_deferred_finalize
            )
            and (
                deferred_finalize_max_tokens <= 0
                or hidden_states.shape[0] <= deferred_finalize_max_tokens
            )
        )

        if (
            deferred_finalize
            and defer_shared
            and pre_quant_input is None
            and self.shared_experts is not None
            and hidden_states.shape[0] >= 512
            and not get_is_capture_mode()
            and not torch.cuda.is_current_stream_capturing()
            and bool(getattr(self.experts.quant_method, "use_mxfp8", False))
            and accepts_mxfp8_swizzled_input(self.shared_experts.gate_up_proj)
        ):
            from sglang.kernels.ops.gemm.mxfp8_quant_dual import (
                can_use_mxfp8_quant_dual,
                mxfp8_quant_dual,
            )

            if can_use_mxfp8_quant_dual(hidden_states):
                q_fp8, sf_linear, sf_swizzled = mxfp8_quant_dual(hidden_states)
                pre_quant_input = (q_fp8, sf_linear)
                dual_mxfp8_shared_pre_quant = Mxfp8SwizzledInput(q_fp8, sf_swizzled)

        overlap_deferred_shared = (
            defer_shared
            and not skip_shared_experts
            and self._can_overlap_deferred_shared(hidden_states)
        )
        if overlap_deferred_shared:
            capturing = torch.cuda.is_current_stream_capturing()
            self._fork_alt_stream(hidden_states, pre_quant_input, capturing=capturing)

        if rounded_finalize or deferred_finalize:
            final_hidden_states = self.experts.forward_deferred_finalize(
                hidden_states,
                topk_output,
                pre_quant_input=pre_quant_input,
            )
        elif pre_quant_input is not None:
            final_hidden_states = self.experts(
                hidden_states,
                topk_output,
                pre_quant_input=pre_quant_input,
            )
        else:
            final_hidden_states = self.experts(
                hidden_states,
                topk_output,
            )
        if (
            not _is_cuda
            and not _is_musa
            and not _is_xpu
            and not (_use_aiter and self.routed_scaling_factor_fused_in_topk)
            or isinstance(self.experts.quant_method, KTEPWrapperMethod)
        ):
            final_hidden_states *= self.routed_scaling_factor

        if overlap_deferred_shared:
            shared_output = self._forward_shared_experts_on_alt_stream(
                hidden_states,
                gemm_output_zero_allocator,
                pre_quant_input,
                capturing=capturing,
            )
        elif (
            defer_shared
            and hidden_states.shape[0] > 0
            and not self._fuse_shared_experts_inside_sbo
            and not skip_shared_experts
        ):
            shared_output = self._forward_shared_experts(
                hidden_states,
                gemm_output_zero_allocator,
                pre_quant_input=(
                    dual_mxfp8_shared_pre_quant
                    if dual_mxfp8_shared_pre_quant is not None
                    else pre_quant_input
                ),
            )

        if rounded_finalize:
            from sglang.kernels.ops.moe.moe_finalize_prefill import rounded_finalize_add

            print_info_once(
                "Running rounded MXFP8 prefill finalize with sharded shared output."
            )
            final_hidden_states = rounded_finalize_add(
                final_hidden_states.gemm2_out,
                final_hidden_states.expanded_idx_to_permuted_idx,
                final_hidden_states.expert_weights,
                shared_output,
            )
            return self._finalize_normal_output(final_hidden_states, None)

        if return_moe_output or leave_output_sum:
            return MoEOutput(
                routed=final_hidden_states,
                shared=shared_output,
                experts=self.experts,
                routed_scaling_factor=self.routed_scaling_factor,
                shared_is_replicated=self._shared_expert_tp1,
            )

        if deferred_finalize:
            if (
                cp_finalize_target is not None
                and not self.reduce_results
                and not self._shared_expert_tp1
            ):
                return cp_finalize_target.finalize(
                    final_hidden_states, shared_output, round_routed=cp_block_mxfp8
                )
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                finalize_flashinfer_trtllm_deferred_output,
            )

            final_hidden_states = finalize_flashinfer_trtllm_deferred_output(
                final_hidden_states,
                shared_output,
            )
        else:
            final_hidden_states = maybe_fuse_routed_scale_and_shared_add(
                self.experts,
                final_hidden_states,
                None if self._shared_expert_tp1 else shared_output,
                self.routed_scaling_factor,
            )
        return self._finalize_normal_output(final_hidden_states, shared_output)

    def _can_overlap_deferred_shared(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._ml4_sm100_fast_paths
            and self.alt_stream is not None
            and self.num_fused_shared_experts == 0
            and not self._fuse_shared_experts_inside_sbo
            and 0 < hidden_states.shape[0] <= _DEFERRED_SHARED_OVERLAP_MAX_TOKENS
            and not is_in_breakable_cuda_graph()
            and not is_in_tc_piecewise_cuda_graph()
            and not torch.compiler.is_compiling()
        )

    def _fork_alt_stream(
        self,
        hidden_states: torch.Tensor,
        pre_quant_input: Optional[tuple[torch.Tensor, ...]],
        *,
        capturing: bool,
    ) -> None:
        self.alt_stream.wait_stream(torch.cuda.current_stream())
        if not capturing:
            hidden_states.record_stream(self.alt_stream)
            if pre_quant_input is not None:
                for t in pre_quant_input:
                    t.record_stream(self.alt_stream)

    def _forward_shared_experts_on_alt_stream(
        self,
        hidden_states: torch.Tensor,
        gemm_output_zero_allocator: BumpAllocator,
        pre_quant_input: Optional[tuple[torch.Tensor, ...]],
        *,
        capturing: bool,
    ) -> Optional[torch.Tensor]:
        current_stream = torch.cuda.current_stream()
        with torch.cuda.stream(self.alt_stream):
            shared_output = self._forward_shared_experts(
                hidden_states,
                gemm_output_zero_allocator,
                pre_quant_input=pre_quant_input,
            )
        if shared_output is not None and not capturing:
            shared_output.record_stream(current_stream)
        current_stream.wait_stream(self.alt_stream)
        return shared_output

    def _adds_replicated_output(self) -> bool:
        """Whether this rank adds the replicated TP1 shared-expert output."""
        if self.reduce_results:
            return should_add_replicated_moe_output()
        return adds_replicated_output_to_partial()

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # router_logits: (num_tokens, n_experts)
        router_logits = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        fused_experts_out = self.experts(
            hidden_states=hidden_states, topk_output=topk_output
        )

        assert use_intel_amx_backend(
            self.shared_experts.gate_up_proj
        ) == use_intel_amx_backend(self.shared_experts.down_proj)
        # [Note] inplace should be False in fused_experts.
        # If inplace is True in fused_experts (self.experts), hidden_states will be changed after fused_experts
        # While hidden_states is still needed in shared_expert.
        final_hidden_states = torch.ops.sgl_kernel.shared_expert_cpu(
            hidden_states,
            self.shared_experts.gate_up_proj.weight,
            self.shared_experts.down_proj.weight,
            fused_experts_out,
            self.routed_scaling_factor,
            True,  # inplace
            self.shared_experts_is_int8,  # use_int8_w8a8
            self.shared_experts_is_fp8,  # use_fp8_w8a16
            (
                self.shared_experts.gate_up_proj.weight_scale
                if self.shared_experts_is_int8
                else (
                    self.shared_experts.gate_up_proj.weight_scale_inv
                    if self.shared_experts_is_fp8
                    else None
                )
            ),  # w1_scale
            (
                self.shared_experts.down_proj.weight_scale
                if self.shared_experts_is_int8
                else (
                    self.shared_experts.down_proj.weight_scale_inv
                    if self.shared_experts_is_fp8
                    else None
                )
            ),  # w2_scale
            (
                self.shared_experts_weight_block_size
                if self.shared_experts_is_fp8
                else None
            ),  # block_size
            True,  # is_vnni
            self.shared_experts.swiglu_limit,  # limit
        )
        if self.reduce_results:
            final_hidden_states = post_experts_all_reduce(final_hidden_states)
        return final_hidden_states

    def forward_deepep(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shared_output = None
        sbo_enabled_flag = self._fuse_shared_experts_inside_sbo and not self.is_nextn
        sbo_overlap_dispatch_flag = (
            sbo_enabled_flag and SboFlags.enable_dispatch_shared_one_stream_overlap()
        )
        sbo_overlap_combine_flag = (
            sbo_enabled_flag and SboFlags.enable_combine_shared_two_stream_overlap()
        )

        if hidden_states.shape[0] > 0:
            # router_logits: (num_tokens, n_experts)
            router_logits = self.gate(hidden_states, forward_batch=forward_batch)
            if not sbo_enabled_flag and self.num_fused_shared_experts == 0:
                if self.alt_stream is not None:
                    self.alt_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(self.alt_stream):
                        shared_output = self._forward_shared_experts(hidden_states)
                        shared_output.record_stream(self.alt_stream)
                        shared_event = self.alt_stream.record_event()
                    if is_in_breakable_cuda_graph():
                        # The MoE call below is an eager break, so record
                        # and wait must share one capture; joining here means
                        # the shared experts overlap nothing. The alt stream
                        # is kept for record_stream: without that marking the
                        # allocator recycles shared_output across the break.
                        torch.cuda.current_stream().wait_event(shared_event)
                else:
                    shared_output = self._forward_shared_experts(hidden_states)
            topk_kwargs = (
                {"input_ids": input_ids_global}
                if getattr(self, "is_hash", False)
                else {}
            )
            topk_output = self.topk(
                hidden_states,
                router_logits,
                **topk_kwargs,
            )
        else:
            topk_output = self.topk.empty_topk_output(
                hidden_states.device,
            )

        if sbo_overlap_dispatch_flag:
            shared_output = None

            def _deepep_dispatch_hook(dispatcher: BaseDispatcher):
                nonlocal shared_output
                shared_output = self._forward_shared_experts(hidden_states)
                for handle in deepep_dispatch_hook_handle:
                    handle.remove()

            def _post_dispatch_hook(
                dispatcher: BaseDispatcher, dispatch_output: DispatchOutput
            ):
                combine_overlap_args, down_gemm_overlap_args, meta_overlap_args = (
                    compute_overlap_args(
                        dispatch_output, self.alt_stream, self.moe_runner_backend
                    )
                )
                dispatcher.set_overlap_args(
                    combine_overlap_args=combine_overlap_args,
                    meta_overlap_args=meta_overlap_args,
                )
                self.experts.set_overlap_args(
                    down_gemm_overlap_args=down_gemm_overlap_args,
                    meta_overlap_args=meta_overlap_args,
                )
                post_dispatch_hook_handle.remove()

            def _post_combine_hook(
                dispatcher: BaseDispatcher, hidden_states: torch.Tensor
            ):
                dispatcher.clear_overlap_args()
                self.experts.clear_overlap_args()
                post_combine_hook_handle.remove()

            assert isinstance(self.experts.dispatcher, MaybeTboDeepEPDispatcher)
            deepep_dispatch_hook_handle = (
                self.experts.dispatcher.register_deepep_dispatch_hook(
                    _deepep_dispatch_hook
                )
            )
            post_dispatch_hook_handle = (
                self.experts.dispatcher.register_post_dispatch_hook(_post_dispatch_hook)
            )
            post_combine_hook_handle = (
                self.experts.dispatcher.register_post_combine_hook(_post_combine_hook)
            )

        elif sbo_overlap_combine_flag:
            shared_output = None

            def _post_dispatch_hook(
                dispatcher: BaseDispatcher, dispatch_output: DispatchOutput
            ):
                combine_overlap_args, down_gemm_overlap_args, meta_overlap_args = (
                    compute_overlap_args(
                        dispatch_output, self.alt_stream, self.moe_runner_backend
                    )
                )
                dispatcher.set_overlap_args(
                    combine_overlap_args=combine_overlap_args,
                    meta_overlap_args=meta_overlap_args,
                )
                self.experts.set_overlap_args(
                    down_gemm_overlap_args=down_gemm_overlap_args,
                    meta_overlap_args=meta_overlap_args,
                )

                post_dispatch_hook_handle.remove()

            def _pre_combine_hook(
                dispatcher: BaseDispatcher, combine_input: CombineInput
            ):
                nonlocal shared_output

                if (
                    e := dispatcher.meta_overlap_args.get("record_event_after_down")
                ) is not None:
                    e.record()

                # TODO reduce sm for non-deepgemm
                with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                    dispatcher.meta_overlap_args["compute_num_sms"]
                ):
                    shared_output = self._forward_shared_experts(hidden_states)

                pre_combine_hook_handle.remove()

            def _post_combine_hook(
                dispatcher: BaseDispatcher, hidden_states: torch.Tensor
            ):
                dispatcher.clear_overlap_args()
                self.experts.clear_overlap_args()
                post_combine_hook_handle.remove()

            post_dispatch_hook_handle = (
                self.experts.dispatcher.register_post_dispatch_hook(_post_dispatch_hook)
            )
            pre_combine_hook_handle = self.experts.dispatcher.register_pre_combine_hook(
                _pre_combine_hook
            )
            post_combine_hook_handle = (
                self.experts.dispatcher.register_post_combine_hook(_post_combine_hook)
            )
        elif envs.SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO.get():
            # On GB200: Shared experts overlapped on alt_stream, down gemm overlapped with DeepEP Combine

            def _post_dispatch_hook(
                dispatcher: BaseDispatcher, dispatch_output: DispatchOutput
            ):
                combine_overlap_args, down_gemm_overlap_args, meta_overlap_args = (
                    compute_overlap_args(
                        dispatch_output, self.alt_stream, self.moe_runner_backend
                    )
                )
                dispatcher.set_overlap_args(
                    combine_overlap_args=combine_overlap_args,
                    meta_overlap_args=meta_overlap_args,
                )
                self.experts.set_overlap_args(
                    down_gemm_overlap_args=down_gemm_overlap_args,
                    meta_overlap_args=meta_overlap_args,
                )

                post_dispatch_hook_handle.remove()

            def _pre_combine_hook(
                dispatcher: BaseDispatcher, combine_input: CombineInput
            ):
                if (
                    e := dispatcher.meta_overlap_args.get("record_event_after_down")
                ) is not None:
                    e.record()
                pre_combine_hook_handle.remove()

            def _post_combine_hook(
                dispatcher: BaseDispatcher, hidden_states: torch.Tensor
            ):
                dispatcher.clear_overlap_args()
                self.experts.clear_overlap_args()
                post_combine_hook_handle.remove()

            post_dispatch_hook_handle = (
                self.experts.dispatcher.register_post_dispatch_hook(_post_dispatch_hook)
            )
            pre_combine_hook_handle = self.experts.dispatcher.register_pre_combine_hook(
                _pre_combine_hook
            )
            post_combine_hook_handle = (
                self.experts.dispatcher.register_post_combine_hook(_post_combine_hook)
            )

        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )

        if (
            hidden_states.shape[0] > 0
            and not sbo_enabled_flag
            and self.num_fused_shared_experts == 0
            and self.alt_stream is not None
            and not is_in_breakable_cuda_graph()
        ):
            torch.cuda.current_stream().wait_event(shared_event)

        return _scale_routed_and_add_shared(
            final_hidden_states,
            shared_output,
            routed_scaling_factor=self.routed_scaling_factor,
            fused_in_topk=self.routed_scaling_factor_fused_in_topk,
        )

    def _forward_shared_experts(
        self,
        hidden_states,
        gemm_output_zero_allocator: BumpAllocator = None,
        pre_quant_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        if (hidden_states.shape[0] > 0) and (self.num_fused_shared_experts == 0):
            if pre_quant_input is None and _is_hip:
                # the gfx950 FFN norm launch's fp8 + ue8m0 of these rows
                pre_quant_input = getattr(hidden_states, "_hip_mxfp8_operand", None)
            if pre_quant_input is not None:
                # SGLANG_OPT_MOE_QUANT_ONCE: (q, s) rows may be padded to a
                # multiple of 4; the padded rows flow through the MLP (all ops
                # are row-local) and are sliced off here.
                out = self.shared_experts(
                    hidden_states, gateup_pre_quant=pre_quant_input
                )
                return out[: hidden_states.shape[0]]
            return self.shared_experts(
                hidden_states, gemm_output_zero_allocator=gemm_output_zero_allocator
            )
        else:
            return None

    def _moe_quant_once_enabled(self) -> bool:
        """SGLANG_OPT_MOE_QUANT_ONCE: quantize the (dp-gathered) MoE input to
        per-token-group-128 fp8 once per layer and feed both the fused shared
        expert's fp8 GEMM (cutlass or deepgemm w8a8 linear) and the routed
        experts' triton fused runner, instead of quantizing the same
        [T, hidden] tensor twice with different scale layouts."""
        if self._moe_quant_once is None:
            self._moe_quant_once, reason = self._compute_moe_quant_once_enabled()
            global _moe_quant_once_logged
            if envs.SGLANG_OPT_MOE_QUANT_ONCE.get() and not _moe_quant_once_logged:
                _moe_quant_once_logged = True
                logger.info(
                    "SGLANG_OPT_MOE_QUANT_ONCE: %s (layer %s)",
                    "ENGAGED" if self._moe_quant_once else f"INELIGIBLE: {reason}",
                    self.layer_id,
                )
        return self._moe_quant_once

    def _compute_moe_quant_once_enabled(self) -> Tuple[bool, str]:
        """Returns (eligible, reason); reason names the first failing check."""
        if not envs.SGLANG_OPT_MOE_QUANT_ONCE.get():
            return False, "env off"
        eligible, reason = self.compute_routed_moe_prequant_eligible()
        if not eligible:
            return eligible, reason
        eligible, reason = self.compute_shared_moe_prequant_eligible()
        if not eligible:
            return eligible, reason
        runner = self.experts.quant_method.runner
        if not runner.runner_backend.is_triton():
            return False, "quantize-once requires the triton MoE runner"
        if runner.fused_func is None:
            return False, "triton fused func unavailable"
        return True, "ok"

    def compute_shared_moe_prequant_eligible(self) -> Tuple[bool, str]:
        """Whether the separate shared expert can consume group-128 FP8."""
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.layers.quantization.fp8_utils import (
            cutlass_w8a8_block_fp8_linear_with_fallback,
            deepgemm_w8a8_block_fp8_linear_with_fallback,
        )

        # Shared-expert side: fp8 block-128 weights served by a w8a8 linear
        # backend taught to accept a pre-quantized (q, scale) tuple: cutlass
        # or deepgemm (fp32 scales only, i.e. not UE8M0/Blackwell).
        if self.num_fused_shared_experts != 0 or self.shared_experts is None:
            return False, "no separate shared experts"
        if not self.shared_experts_is_fp8:
            return False, "shared experts not fp8"
        if self.shared_experts_weight_block_size != [128, 128]:
            return False, "shared weight block size != [128, 128]"
        gate_up = self.shared_experts.gate_up_proj
        if not isinstance(gate_up.quant_method, Fp8LinearMethod):
            return False, "shared gate_up quant method not Fp8LinearMethod"
        linear_fn = gate_up.quant_method.w8a8_block_fp8_linear
        if linear_fn is cutlass_w8a8_block_fp8_linear_with_fallback:
            if gate_up.weight.shape[0] % 128 != 0 or gate_up.weight.shape[1] % 128 != 0:
                return False, "gate_up weight shape unsupported by cutlass"
        elif linear_fn is deepgemm_w8a8_block_fp8_linear_with_fallback:
            from sglang.srt.layers import deep_gemm_wrapper

            if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
                return False, "DeepGEMM UE8M0 scales (Blackwell) unsupported"
            if gate_up.weight.shape[0] % 64 != 0 or gate_up.weight.shape[1] % 128 != 0:
                return False, "gate_up weight shape unsupported by deepgemm"
        else:
            backend_name = getattr(linear_fn, "__name__", type(linear_fn).__name__)
            return False, f"w8a8 linear backend {backend_name} unsupported"
        return True, "ok"

    def compute_routed_moe_prequant_eligible(self) -> Tuple[bool, str]:
        """Whether the routed experts can consume group-128 FP8."""
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher

        if not _is_cuda:
            return False, "not CUDA"
        if self._enable_a2a_moe or self._fuse_shared_experts_inside_sbo:
            return False, "a2a MoE or SBO shared-expert fusion"
        experts = self.experts
        if not isinstance(experts, FusedMoE):
            return False, "experts not FusedMoE"
        quant_method = experts.quant_method
        if not isinstance(quant_method, Fp8MoEMethod):
            return False, "experts quant method not Fp8MoEMethod"
        if not quant_method.block_quant or quant_method.use_mxfp8:
            return False, "experts not block-quant fp8"
        if quant_method.quant_config.weight_block_size != [128, 128]:
            return False, "experts weight block size != [128, 128]"
        # Fp8MoEMethod only sets .runner for runner backends it drives itself.
        runner = getattr(quant_method, "runner", None)
        if runner is None:
            return False, "quantization method has no prequantized MoE runner"
        if runner.lora_enabled:
            return False, "MoE LoRA enabled"
        if not isinstance(experts.dispatcher, StandardDispatcher):
            return False, "dispatcher not StandardDispatcher"
        if experts.moe_runner_config.apply_router_weight_on_input:
            return False, "apply_router_weight_on_input"
        if experts.w13_input_scale is not None:
            return False, "static w13 input scale"
        return True, "ok"

    def _maybe_quant_moe_input_once(
        self, hidden_states: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Quantize hidden_states once (per-token-group-128 fp8, rows padded to
        a multiple of 4, column-major scales) for both the shared-expert GEMM
        and the routed dispatch, or return None when ineligible."""
        if hidden_states.shape[0] == 0 or hidden_states.dtype != torch.bfloat16:
            return None
        if not self._moe_quant_once_enabled():
            return None
        if is_in_tc_piecewise_cuda_graph():
            # The piecewise MoE op quantizes internally; a pre-quant here
            # would be dead work.
            return None
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8_row_padded,
        )

        q, s = sglang_per_token_group_quant_fp8_row_padded(hidden_states, 128)
        return q, s

    @cached_property
    def _routed_mxfp8_prequant_static_enabled(self) -> bool:
        return self._compute_routed_mxfp8_prequant_enabled()[0]

    @cached_property
    def mega_gate_supported(self) -> bool:
        from sglang.srt.layers.moe.mega_gate import mega_gate_supported

        return mega_gate_supported(self)

    def _compute_routed_mxfp8_prequant_enabled(self) -> Tuple[bool, str]:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher

        if not _is_cuda:
            return False, "not CUDA"
        if self.routed_quant_stream is None:
            return False, "no routed_quant_stream"
        if self._enable_a2a_moe or self._fuse_shared_experts_inside_sbo:
            return False, "a2a MoE or SBO shared-expert fusion"
        if not self.moe_runner_backend.is_flashinfer_mxfp4():
            return False, "MoE runner backend not flashinfer_mxfp4"
        experts = self.experts
        if not isinstance(experts, FusedMoE):
            return False, "experts not FusedMoE"
        quant_method = experts.quant_method
        if not isinstance(quant_method, Mxfp4FlashinferTrtllmMoEMethod):
            return False, "experts quant method not Mxfp4FlashinferTrtllmMoEMethod"
        if quant_method.flashinfer_mxfp4_moe_precision != "default":
            return False, "flashinfer_mxfp4_moe_precision not default (no MXFP8 quant)"
        # The pre-quant must describe exactly the tensor apply() receives: the
        # standard dispatcher passes hidden_states through, the fp4 all-gather does not.
        if not isinstance(experts.dispatcher, StandardDispatcher):
            return False, "dispatcher not StandardDispatcher"
        if should_use_flashinfer_cutlass_moe_fp4_allgather():
            return False, "flashinfer cutlass fp4 all-gather dispatch"
        return True, "ok"

    def _should_quant_routed_input_mxfp8(self, hidden_states: torch.Tensor) -> bool:
        return (
            # Capture-only: graph-pool tensors need no record_stream.
            torch.cuda.is_current_stream_capturing()
            # The piecewise TC graph's MoE op drops pre_quant_input.
            and not is_in_tc_piecewise_cuda_graph()
            and hidden_states.shape[0] > 0
            and hidden_states.dtype == torch.bfloat16
            and self._routed_mxfp8_prequant_static_enabled
        )

    @cached_property
    def _routed_nvfp4_prequant_static_enabled(self) -> bool:
        return self._compute_routed_nvfp4_prequant_enabled()[0]

    def _compute_routed_nvfp4_prequant_enabled(self) -> Tuple[bool, str]:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4FusedMoEMethod,
        )

        if not _is_cuda:
            return False, "not CUDA"
        if not self.is_mistral_large_4:
            return False, "not Mistral Large 4"
        if self.routed_quant_stream is None:
            return False, "no routed_quant_stream"
        if self._enable_a2a_moe or self._fuse_shared_experts_inside_sbo:
            return False, "a2a MoE or SBO shared-expert fusion"
        if not self.moe_runner_backend.is_flashinfer_trtllm():
            return False, "MoE runner backend not flashinfer_trtllm"
        experts = self.experts
        if not isinstance(experts, FusedMoE):
            return False, "experts not FusedMoE"
        quant_method = experts.quant_method
        if not isinstance(quant_method, ModelOptNvFp4FusedMoEMethod):
            return False, "experts quant method not ModelOptNvFp4FusedMoEMethod"
        if not quant_method._moe_runner_backend.is_flashinfer_trtllm():
            return False, "NVFP4 quant method not on flashinfer_trtllm"
        if quant_method.quant_config.use_per_token_activation:
            return False, "per-token activation scales"
        if getattr(experts, "trtllm_padded_hidden_size", None) is not None:
            return False, "padded hidden size"
        if experts._mega_moe_nvfp4:
            return False, "mega MoE NVFP4"
        if getattr(experts, "w13_input_scale_quant", None) is None:
            return False, "no w13_input_scale_quant"
        # The pre-quant must describe exactly the tensor apply() receives: the
        # standard dispatcher passes hidden_states through, the fp4 all-gather does not.
        if not isinstance(experts.dispatcher, StandardDispatcher):
            return False, "dispatcher not StandardDispatcher"
        if should_use_flashinfer_cutlass_moe_fp4_allgather():
            return False, "flashinfer cutlass fp4 all-gather dispatch"
        return True, "ok"

    def _should_quant_routed_input_nvfp4(self, hidden_states: torch.Tensor) -> bool:
        return (
            # Capture-only: graph-pool tensors need no record_stream.
            torch.cuda.is_current_stream_capturing()
            # The piecewise TC graph's MoE op drops pre_quant_input.
            and not is_in_tc_piecewise_cuda_graph()
            and hidden_states.shape[0] > 0
            and hidden_states.dtype == torch.bfloat16
            and self._routed_nvfp4_prequant_static_enabled
        )

    def op_gate(self, state):
        if state.hidden_states_mlp_input.shape[0] > 0:
            # router_logits: (num_tokens, n_experts)
            state.router_logits = self.gate(state.hidden_states_mlp_input)
        else:
            state.router_logits = None

    def op_shared_experts(self, state):
        hidden_states_mlp_input = state.pop("hidden_states_mlp_input")
        if (self.num_fused_shared_experts == 0) and is_non_idle_and_non_empty(
            state.forward_batch.forward_mode, hidden_states_mlp_input
        ):
            state.shared_output = self.shared_experts(hidden_states_mlp_input)
        else:
            state.shared_output = None

    def op_select_experts(self, state):
        router_logits = state.pop("router_logits")
        hidden_states = state.hidden_states_mlp_input

        # Hash MoE layers (e.g. DeepSeek-V4) route on input_ids; forward_deepep
        # passes them as a topk kwarg. The per-ubatch forward_batch.input_ids is
        # already sliced+padded to match hidden_states rows (and equals the
        # global ids under EP dp-attention). No-op for non-hash models.
        topk_kwargs = {}
        if getattr(self, "is_hash", False):
            topk_kwargs["input_ids"] = state.forward_batch.input_ids

        if router_logits is not None:
            with get_global_expert_distribution_recorder().with_current_layer(
                self.layer_id
            ):
                state.topk_output = self.topk(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    **topk_kwargs,
                )
        else:
            state.topk_output = self.topk.empty_topk_output(
                hidden_states.device,
            )

    def op_dispatch_a(self, state):
        if self.ep_size > 1:
            self.experts.dispatcher.dispatch_a(
                hidden_states=state.hidden_states_mlp_input,
                topk_output=state.pop("topk_output"),
                tbo_subbatch_index=state.get("tbo_subbatch_index"),
            )

    def op_dispatch_b(self, state):
        if self.ep_size > 1:
            with get_global_expert_distribution_recorder().with_current_layer(
                self.layer_id
            ):
                state.dispatch_output = self.experts.dispatcher.dispatch_b(
                    tbo_subbatch_index=state.get("tbo_subbatch_index"),
                )

    def op_experts(self, state):
        state.combine_input = self.experts.run_moe_core(
            dispatch_output=state.dispatch_output,
        )

    def op_combine_a(self, state):
        if self.ep_size > 1:
            self.experts.dispatcher.combine_a(
                combine_input=state.pop("combine_input"),
                tbo_subbatch_index=state.get("tbo_subbatch_index"),
            )
            state.pop("dispatch_output")

    def op_combine_b(self, state):
        if self.ep_size > 1:
            state.hidden_states_after_combine = self.experts.dispatcher.combine_b(
                tbo_subbatch_index=state.get("tbo_subbatch_index"),
            )

    def op_output(self, state):
        final_hidden_states = state.pop("hidden_states_after_combine")

        if self.moe_a2a_backend.is_mori():
            num_tokens = state.pop("num_tokens")
            final_hidden_states = final_hidden_states[:num_tokens]

        state.hidden_states_mlp_output = _scale_routed_and_add_shared(
            final_hidden_states,
            state.pop("shared_output"),
            routed_scaling_factor=self.routed_scaling_factor,
            fused_in_topk=self.routed_scaling_factor_fused_in_topk,
        )


# The methods that run attention over materialized K/V heads rather than the
# absorbed latent, so they produce no DSA Top-K.
_MHA_FORWARD_METHODS = frozenset(
    {
        AttnForwardMethod.MHA,
        AttnForwardMethod.MHA_CHUNKED_KV,
        AttnForwardMethod.MHA_ONE_SHOT,
        AttnForwardMethod.MHA_NPU,
        AttnForwardMethod.MHA_ROCM,
        AttnForwardMethod.MHA_ONE_SHOT_ROCM,
        AttnForwardMethod.MHA_CHUNKED_KV_ROCM,
    }
)


class DeepseekV2AttentionMLA(
    nn.Module,
    DeepseekMHAForwardMixin,
    DeepseekMHARocmForwardMixin,
    DeepseekMLAForwardMixin,
    DeepseekMLARocmForwardMixin,
    DeepseekMLAFusedRopeRocmForwardMixin,
    DeepseekMLACpuForwardMixin,
):
    # ModelRunner gathers full-head Q weights for --dcp-replicate-q-proj.
    supports_dcp_replicated_q_proj = True

    def __init__(
        self,
        config: PretrainedConfig,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        layer_id: int = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        skip_rope: bool = False,
        is_nextn: bool = False,
        attn_type: AttentionType = AttentionType.DECODER,
        sliding_window_size: int = -1,
        enable_flashindexer: bool = False,
        is_nope_layer: bool = False,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.quant_config = quant_config
        self.is_nextn = is_nextn
        attn_tp_size = get_parallel().attn_tp_size
        self.use_dsa = is_deepseek_dsa(config)
        self.defer_cp_decode_attn_tp = (
            self.use_dsa
            and q_lora_rank is not None
            and not reduce_results
            and can_defer_cp_decode_attn_tp()
        )
        self.dcp_size = mla_attention_dcp_size(
            config, dcp_size=get_parallel().attn_dcp_size, is_nextn=is_nextn
        )
        self.num_heads = num_heads
        assert num_heads % attn_tp_size == 0
        self.num_local_heads = num_heads // attn_tp_size
        self.scaling = self.qk_head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.kv_cache_dtype = get_model().kv_cache_dtype

        # NOTE modification to rope_scaling must be done early enough, b/c e.g. Indexer needs it
        # GLM multimodal checkpoints carry an MRoPE section in the same field;
        # that layout is selected by the rope factory, not by DeepSeek YaRN.
        is_mrope = bool(rope_scaling and "mrope_section" in rope_scaling)
        if rope_scaling and not is_mrope:
            rope_scaling["rope_type"] = "deepseek_yarn"

        # For tensor parallel attention
        if self.q_lora_rank is not None:
            self.fused_qkv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("fused_qkv_a_proj_with_mqa", prefix),
            )
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = ColumnParallelLinear(
                q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=self._get_q_b_proj_quant_config(quant_config),
                prefix=add_prefix("q_b_proj", prefix),
                parallel_group="attn_tp",
            )
            if _is_cpu:
                # qkv_proj_with_rope needs 2D W8A16 weights
                self.fused_qkv_a_proj_with_mqa.cpu_w8a16_only = True
                self.q_b_proj.cpu_w8a16_only = True
        else:
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("q_proj", prefix),
                parallel_group="attn_tp",
            )
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("kv_a_proj_with_mqa", prefix),
            )

        self.skip_topk = None
        self.next_skip_topk = None
        self.indexer = None
        # GLM LoopLM: a cycle-0 loop slot must run MLA and hand its Top-K to
        # the paired later-cycle slot (see models/glm_loop).
        self.loop_force_mla = False
        self.loop_return_topk = False
        # GLM LoopLM: the dsa_loop.PaddedQueryBuffer this slot assembles its
        # MLA query in when the sparse kernel reads a head-padded one.
        self.loop_query_buffer = None
        if self.use_dsa:
            # Refer: https://arxiv.org/abs/2603.12201 for more details.
            # skip_topk: when True, this layer will skip computation and reuse previous layer's topk indices.
            # next_skip_topk: when True, the next layer will skip computation and reuse this layer's topk indices.
            if is_nextn:
                self.skip_topk = True
                self.next_skip_topk = True
            else:
                self.skip_topk = dsa_layer_skips_topk(config, layer_id)
                self.next_skip_topk = dsa_layer_skips_topk(config, layer_id + 1)

            if not self.skip_topk or is_nextn:
                is_neox_style = not getattr(config, "indexer_rope_interleave", False)
                indexer_cls = (
                    IndexerKPool
                    if get_dsa_index_kpool(config) > 1
                    else dsa_indexer_cls()
                )
                indexer_kwargs = dict(
                    hidden_size=hidden_size,
                    index_n_heads=get_dsa_index_n_heads(config),
                    index_head_dim=get_dsa_index_head_dim(config),
                    rope_head_dim=qk_rope_head_dim,
                    index_topk=get_dsa_index_topk(config),
                    # Without q-LoRA the indexer query projects the hidden states.
                    q_lora_rank=q_lora_rank if q_lora_rank is not None else hidden_size,
                    max_position_embeddings=max_position_embeddings,
                    rope_theta=rope_theta,
                    scale_fmt="ue8m0",
                    block_size=128,
                    rope_scaling=rope_scaling,
                    is_neox_style=is_neox_style,
                    prefix=add_prefix("indexer", prefix),
                    quant_config=quant_config,
                    layer_id=layer_id,
                    alt_stream=alt_stream,
                    config=config,
                )
                if indexer_cls is IndexerKPool:
                    indexer_kwargs["skip_rope"] = skip_rope
                # Only when set: IndexerKPool takes no gate and so raises instead of dropping it.
                if enable_flashindexer:
                    indexer_kwargs["enable_flashindexer"] = True
                self.indexer = indexer_cls(**indexer_kwargs)

        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("kv_b_proj", prefix),
            parallel_group="attn_tp",
        )
        if (
            _is_cuda
            and isinstance(self.kv_b_proj.quant_method, Fp8LinearMethod)
            and self.kv_b_proj.quant_method.use_mxfp8
        ):
            self.kv_b_proj.keep_plain_weight_layout = True
        # O projection.
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("o_proj", prefix),
            parallel_group="attn_tp",
        )
        if self.q_lora_rank is not None:
            configure_cp_decode_attn_tp(
                self.o_proj, defer_all_reduce=self.defer_cp_decode_attn_tp
            )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)

        if not skip_rope and qk_rope_head_dim > 0:
            is_neox_style = not getattr(config, "rope_interleave", True)
            self.rotary_emb = get_rope_wrapper(
                qk_rope_head_dim,
                rotary_dim=qk_rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,
                rope_scaling=rope_scaling,
                is_neox_style=is_neox_style,
                device=get_device().device,
            )

            if (
                rope_scaling
                and not is_mrope
                and rope_scaling.get("apply_yarn_scaling", True)
            ):
                self.scaling = compute_mla_mscale_scaling(rope_scaling, self.scaling)
        else:
            self.rotary_emb = None
        self.use_deepseek_yarn_rope = rope_scaling is not None and not is_mrope

        self.attn_mqa = RadixAttention(
            self.num_local_heads,
            self.kv_lora_rank + self.qk_rope_head_dim,
            self.scaling,
            num_kv_heads=1,
            layer_id=layer_id,
            v_head_dim=self.kv_lora_rank,
            sliding_window_size=sliding_window_size,
            quant_config=quant_config,
            attn_type=attn_type,
            prefix=add_prefix("attn_mqa", prefix),
            is_nope_layer=is_nope_layer,
        )
        # use num_local_heads * dcp_world_size because q_nope, q_rope is all gathered from dcp ranks
        if self.dcp_size > 1:
            self.attn_mqa_for_dcp_decode = RadixAttention(
                self.num_local_heads * self.dcp_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                self.scaling,
                num_kv_heads=1,
                layer_id=layer_id,
                v_head_dim=self.kv_lora_rank,
                sliding_window_size=sliding_window_size,
                quant_config=quant_config,
                attn_type=attn_type,
                prefix=add_prefix("attn_mqa", prefix),
            )

        # DSA token-shard: every head for this rank's slice of the tokens; the
        # weights stay head-sharded. ``use_dsa``, not ``indexer is not None``: a
        # skip-topk layer owns no Indexer but still attends, so it needs this.
        self.attn_mqa_for_dsa_token_shard = None
        if self.use_dsa and dsa_token_shard_enabled():
            self.attn_mqa_for_dsa_token_shard = RadixAttention(
                self.num_heads,
                self.kv_lora_rank + self.qk_rope_head_dim,
                self.scaling,
                num_kv_heads=1,
                layer_id=layer_id,
                v_head_dim=self.kv_lora_rank,
                quant_config=quant_config,
                prefix=add_prefix("attn_mqa", prefix),
            )

        self.attn_mha = RadixAttention(
            self.num_local_heads,
            self.qk_nope_head_dim + self.qk_rope_head_dim,
            self.scaling,
            num_kv_heads=self.num_local_heads,
            layer_id=layer_id,
            v_head_dim=self.v_head_dim,
            sliding_window_size=sliding_window_size,
            quant_config=quant_config,
            attn_type=attn_type,
            prefix=add_prefix("attn_mha", prefix),
        )
        if _is_npu:
            init_modelslim_mla_kv(self, prefix)

        self.alt_stream = alt_stream
        self.attn_mha.kv_b_proj = None

        self.w_kc = None
        self.w_vc = None
        self.w_scale = 1.0

        # Full-head Q/absorb weights for --dcp-replicate-q-proj, gathered once
        # pre-CUDA-graph-capture by the model runner; None unless replicate is on.
        self.w_kc_qrep = None
        self.q_b_proj_qrep_weight = None
        self.q_b_proj_qrep = None
        # Full-head bf16 w_vc for project-before-merge: the V up-projection runs
        # on every group head before the DCP a2a, so the wire carries v_head_dim.
        self.w_vc_qrep = None

        self.w_scale_k = None
        self.w_scale_v = None
        self.use_deep_gemm_bmm = False

        self.current_attention_backend = (
            None  # Attention backend used by current forward batch
        )

        self.has_fused_proj = hasattr(self, "fused_qkv_a_proj_with_mqa")
        self.is_packed_weight = (
            self.has_fused_proj
            and hasattr(self.fused_qkv_a_proj_with_mqa.quant_method, "quant_config")
            and self.fused_qkv_a_proj_with_mqa.quant_method.quant_config.get_name()
            in {"awq", "awq_marlin", "moe_wna16"}
        )
        self._use_min_latency_fused_a_gemm: bool | None = None
        self.fused_a_gemm_backend = "auto"

        self.has_q_b_proj = hasattr(self, "q_b_proj")
        q_b_proj_verified_shapes = {(2048, 2048), (4096, 2048)}
        q_b_weight = (
            getattr(self.q_b_proj, "weight", None) if self.has_q_b_proj else None
        )
        self._q_b_proj_verified_shape = q_b_weight is not None and (
            tuple(q_b_weight.shape) in q_b_proj_verified_shapes
        )
        self._use_min_latency_q_b_gemm: bool | None = None

        self.init_mha_forward()
        self.init_mla_forward()
        self.init_mla_fused_rope_rocm_forward()
        self.init_mla_fused_rope_cpu_forward()

    @contextmanager
    def maybe_use_decode_attn_tp(self, forward_batch: ForwardBatch):
        if self.q_lora_rank is None:
            yield
            return
        tensor_attrs = [
            (self, "w_kc", 0),
            (self, "w_vc", 0),
            (self, "w_scale_k", 0),
            (self, "w_scale_v", 0),
        ]
        ctx = get_cp_decode_attn_tp_ctx()
        with ctx.maybe_use_decode_attn_tp(
            forward_batch,
            [self.q_b_proj, self.o_proj],
            tensor_attrs=tensor_attrs,
            radix_attn=self.attn_mqa,
            defer_all_reduce=self.defer_cp_decode_attn_tp,
        ):
            if ctx.use_decode_attn_tp:
                orig_num_local_heads = self.num_local_heads
                self.num_local_heads = self.num_heads // ctx.decode_tp_size
                try:
                    yield
                finally:
                    self.num_local_heads = orig_num_local_heads
            else:
                yield

    def dispatch_attn_forward_method(
        self, forward_batch: ForwardBatch
    ) -> AttnForwardMethod:
        # Determine attention backend name for current forward batch: prefer the
        # name stamped per-runner on the backend object, else resolve from server args.
        backend = get_attn_backend()
        default_prefill_str, default_decode_str = attention_backends()
        prefill_backend_str = (
            backend.prefill_attention_backend_str or default_prefill_str
        )
        decode_backend_str = backend.decode_attention_backend_str or default_decode_str
        if forward_batch.forward_mode.is_decode_or_idle():
            attention_backend = decode_backend_str
        elif (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            # Use the specified backend for speculative operations (both verify and draft extend)
            if get_spec().speculative_attention_mode == "decode":
                attention_backend = decode_backend_str
            else:  # default to prefill
                attention_backend = prefill_backend_str
        else:
            attention_backend = prefill_backend_str
        self.current_attention_backend = attention_backend

        handler = AttentionBackendRegistry.get_handler(attention_backend)
        forward_method = resolve_rocm_forward_method(handler(self, forward_batch))
        if self.loop_force_mla and forward_method in _MHA_FORWARD_METHODS:
            # A GLM LoopLM loop slot cannot take the backend's batch-level MHA
            # one-shot: cycle 0 has to run the DSA indexer, and a later cycle
            # has to read its two cache banks. Only this layer is overridden.
            return AttnForwardMethod.MLA
        return forward_method

    def op_prepare(self, state):
        state.attn_intermediate_state = self.forward_prepare(
            positions=state.positions,
            hidden_states=state.pop("hidden_states_after_comm_pre_attn"),
            forward_batch=state.forward_batch,
            zero_allocator=state.zero_allocator,
        )

    def op_core(self, state):
        result = self.forward_core(state.pop("attn_intermediate_state"))
        # forward_core may return (hidden_states, topk_indices) for DSA models
        # with index cache enabled. In the TBO path, topk_indices is not
        # propagated between layers, so we discard it here.
        if isinstance(result, tuple):
            state.hidden_states_after_attn = result[0]
        else:
            state.hidden_states_after_attn = result

    def rebuild_cp_kv_cache(self, latent_cache, forward_batch, k_nope, k_pe):
        # CP V2: gather the rank-local latent KV into full sequence order
        # (the Ascend sparse attention reads the full KV pool).
        latent_cache[..., : self.kv_lora_rank] = k_nope.squeeze(1)
        latent_cache[..., self.kv_lora_rank :] = k_pe.squeeze(1)
        latent_cache_output = cp_gather_full_sequence_states(
            latent_cache.contiguous(),
            forward_batch,
            torch.npu.current_stream(),
        )
        k_nope = latent_cache_output[..., : self.kv_lora_rank].unsqueeze(1)
        k_pe = latent_cache_output[..., self.kv_lora_rank :].unsqueeze(1)
        return k_nope, k_pe

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        input_on_attn_tp_slices: bool = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ):
        s = self.forward_prepare(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            zero_allocator=zero_allocator,
            input_on_attn_tp_slices=input_on_attn_tp_slices,
            llama_4_scaling=llama_4_scaling,
            prev_topk_indices=prev_topk_indices,
        )
        return self.forward_core(s)

    def forward_prepare(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        input_on_attn_tp_slices: bool = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ):
        if self.attn_mha.kv_b_proj is None and hasattr(self, "kv_b_proj"):
            self.attn_mha.kv_b_proj = self.kv_b_proj

        # when hidden_states is a tuple of tensors, the tuple will include quantized weight and scale tensor
        if isinstance(hidden_states, tuple):
            if (
                not get_attn_tp_context().input_scattered
                and hidden_states[0].shape[0] == 0
            ):
                assert not self.o_proj.reduce_results, (
                    "short-circuiting allreduce will lead to hangs"
                )
                return hidden_states[0]
        else:
            if (
                not get_attn_tp_context().input_scattered
                and hidden_states.shape[0] == 0
            ):
                assert not self.o_proj.reduce_results, (
                    "short-circuiting allreduce will lead to hangs"
                )
                return hidden_states, None, forward_batch, None

        attn_forward_method = self.dispatch_attn_forward_method(forward_batch)
        if attn_forward_method == AttnForwardMethod.MHA:
            inner_state = self.forward_normal_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MHA_CHUNKED_KV:
            inner_state = self.forward_normal_chunked_kv_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MHA_ONE_SHOT:
            inner_state = self.forward_normal_one_shot_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MLA:
            inner_state = self.forward_absorb_prepare(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                llama_4_scaling,
                prev_topk_indices,
            )
        elif attn_forward_method == AttnForwardMethod.MHA_ROCM:
            inner_state = self.forward_normal_rocm_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MHA_ONE_SHOT_ROCM:
            inner_state = self.forward_normal_one_shot_rocm_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MHA_CHUNKED_KV_ROCM:
            inner_state = self.forward_normal_chunked_kv_rocm_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MLA_ROCM:
            inner_state = self.forward_absorb_rocm_prepare(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                llama_4_scaling,
                prev_topk_indices,
            )
        elif attn_forward_method == AttnForwardMethod.MLA_FUSED_ROPE_ROCM:
            inner_state = self.forward_absorb_fused_mla_rope_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MLA_FUSED_ROPE_CPU:
            inner_state = self.forward_absorb_fused_mla_rope_cpu_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif attn_forward_method == AttnForwardMethod.MHA_NPU:
            inner_state = forward_mha_prepare_npu(
                self,
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                input_on_attn_tp_slices,
            )
        elif attn_forward_method == AttnForwardMethod.MLA_NPU:
            inner_state = forward_mla_prepare_npu(
                self,
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                input_on_attn_tp_slices,
            )
        elif attn_forward_method == AttnForwardMethod.DSA_NPU:
            inner_state = forward_dsa_prepare_npu(
                self,
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                input_on_attn_tp_slices,
                prev_topk_indices,
            )
        else:
            raise NotImplementedError
        return None, attn_forward_method, forward_batch, inner_state

    def forward_core(self, intermediate_state):
        hidden_states, attn_forward_method, forward_batch, inner_state = (
            intermediate_state
        )
        if inner_state is None:
            return hidden_states

        if attn_forward_method == AttnForwardMethod.MHA:
            return self.forward_normal_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MHA_CHUNKED_KV:
            return self.forward_normal_chunked_kv_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MHA_ONE_SHOT:
            return self.forward_normal_one_shot_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MLA:
            return self.forward_absorb_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MHA_ROCM:
            return self.forward_normal_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MHA_ONE_SHOT_ROCM:
            return self.forward_normal_one_shot_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MHA_CHUNKED_KV_ROCM:
            return self.forward_normal_chunked_kv_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MLA_ROCM:
            return self.forward_absorb_rocm_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MLA_FUSED_ROPE_ROCM:
            return self.forward_absorb_fused_mla_rope_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MLA_FUSED_ROPE_CPU:
            return self.forward_absorb_fused_mla_rope_cpu_core(*inner_state)
        elif attn_forward_method == AttnForwardMethod.MHA_NPU:
            return forward_mha_core_npu(self, *inner_state)
        elif attn_forward_method == AttnForwardMethod.MLA_NPU:
            return forward_mla_core_npu(self, *inner_state)
        elif attn_forward_method == AttnForwardMethod.DSA_NPU:
            return forward_dsa_core_npu(self, *inner_state)
        else:
            raise NotImplementedError

    def prepare_qkv_latent(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ):
        assert self.q_lora_rank is not None
        if hasattr(self, "q_a_proj"):
            return torch.cat(
                (
                    self.q_a_proj(hidden_states)[0],
                    self.kv_a_proj_with_mqa(hidden_states)[0],
                ),
                dim=-1,
            )
        if self._use_min_latency_fused_a_gemm is None:
            self._use_min_latency_fused_a_gemm = (
                self.has_fused_proj
                and not get_exec().deterministic.enable_deterministic_inference
                and not self.is_packed_weight
                and fused_a_gemm_weight_eligible(
                    self.fused_qkv_a_proj_with_mqa, backend=self.fused_a_gemm_backend
                )
            )
        if self._use_min_latency_fused_a_gemm and not prefer_bf16_splitk_over_fused_a(
            x=hidden_states, weight=self.fused_qkv_a_proj_with_mqa.weight
        ):
            return linear_with_fused_a_gemm(
                self.fused_qkv_a_proj_with_mqa,
                hidden_states,
                backend=self.fused_a_gemm_backend,
            )
        return self.fused_qkv_a_proj_with_mqa(hidden_states)[0]

    def q_b_proj_replicated_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.q_b_proj_qrep is not None:
            q = self.q_b_proj_qrep.quant_method.apply(self.q_b_proj_qrep, x)
        else:
            q = torch.nn.functional.linear(x, self.q_b_proj_qrep_weight)
        return q.view(-1, self.num_local_heads * self.dcp_size, self.qk_head_dim)

    def q_b_proj_forward(self, q_lora: torch.Tensor) -> torch.Tensor:
        if self._use_min_latency_q_b_gemm is None:
            self._use_min_latency_q_b_gemm = (
                self._q_b_proj_verified_shape
                and fused_a_gemm_weight_eligible(
                    self.q_b_proj, backend=self.fused_a_gemm_backend
                )
            )
        if self._use_min_latency_q_b_gemm and not prefer_bf16_splitk_over_fused_a(
            x=q_lora, weight=self.q_b_proj.weight
        ):
            q = linear_with_fused_a_gemm(
                self.q_b_proj, q_lora, backend=self.fused_a_gemm_backend
            )
        else:
            q = self.q_b_proj(q_lora)[0]
        return q.view(-1, self.num_local_heads, self.qk_head_dim)

    @staticmethod
    def _get_q_b_proj_quant_config(quant_config):
        if envs.SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN.get():
            # refer to real DeepSeek V3 quant config
            return Fp8Config(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=[128, 128],
            )
        else:
            return quant_config


def _use_mnnvl_cutedsl_fusion() -> bool:
    return _is_cuda and uses_cutedsl_ar_fusion()


class DeepseekV2DecoderLayer(nn.Module):
    attention_cls = DeepseekV2AttentionMLA
    enable_silu_fp8_down_fusion = False

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        moe_quant_config_override: Optional[QuantizationConfig] = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        skip_rope: bool = False,
        build_stages: bool = True,
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.hidden_size = config.hidden_size
        self.config = config
        if hasattr(config, "rope_parameters"):
            rope_theta = config.rope_parameters["rope_theta"]
            assert rope_theta is not None, f"rope_theta not found in config: {config}"
            rope_type = config.rope_parameters.get("rope_type")
            # A default-typed MRoPE still carries the multimodal section/axis
            # layout the rope factory selects on.
            rope_scaling = (
                config.rope_parameters
                if rope_type != "default" or "mrope_section" in config.rope_parameters
                else None
            )
        else:
            rope_theta = config.rope_theta
            rope_scaling = config.rope_scaling
        max_position_embeddings = config.max_position_embeddings
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        self.layer_id = layer_id
        self.is_nextn = is_nextn
        if is_nextn and getattr(config, "mla_nope", False):
            # The NextN draft must match the NoPE target layers, or its Q/K
            # and the KV it verifies against live in different spaces.
            skip_rope = True
        self.self_attn = self.attention_cls(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=(
                config.q_lora_rank if hasattr(config, "q_lora_rank") else None
            ),
            kv_lora_rank=config.kv_lora_rank,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            layer_id=layer_id,
            reduce_results=False,
            prefix=add_prefix("self_attn", prefix),
            alt_stream=alt_stream,
            skip_rope=skip_rope,
            is_nextn=is_nextn,
        )
        if not hasattr(config, "q_lora_rank") and envs.SGLANG_USE_AG_AFTER_QLORA.get():
            raise ValueError(
                "SGLANG_USE_AG_AFTER_QLORA only supports the model with q_lora_rank"
            )

        self.is_layer_sparse = self._is_layer_sparse(
            config, layer_id, is_nextn=is_nextn
        )

        if self.is_layer_sparse:
            self.mlp = DeepseekV2MoE(
                config=config,
                quant_config=moe_quant_config_override or quant_config,
                prefix=add_prefix("mlp", prefix),
                layer_id=self.layer_id,
                alt_stream=alt_stream,
                is_nextn=is_nextn,
                reduce_results=False,
            )
        else:
            mlp_parallel_group = "replicated" if is_dense_ffn_fully_dp() else "tp"
            self.mlp = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group=mlp_parallel_group,
                swiglu_limit=getattr(config, "swiglu_limit", None),
                reduce_results=False,
                allow_fused_down=False,
                enable_silu_fp8_down_fusion=self.enable_silu_fp8_down_fusion,
            )
        # Start the next layer's layer-split KV broadcast after the MoE when the
        # MoE kernel cannot overlap another collective; otherwise before it.
        self.prefetch_kv_after_mlp = (
            self.is_layer_sparse and get_moe_a2a_backend().runs_persistent_kernel()
        )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self._gfx95_quant_format = self._detect_gfx95_quant_format()

        # A subclass that brings its own norms builds the stages after them.
        if build_stages:
            self.attn_boundary, self.ffn_boundary = self._build_stages(
                input_layernorm=self.input_layernorm,
                post_attention_layernorm=self.post_attention_layernorm,
                qkv_latent_func=self.self_attn.prepare_qkv_latent,
            )

    @classmethod
    def stage_facts(
        cls,
        config: PretrainedConfig,
        layer_id: int,
        *,
        is_nextn: bool = False,
        attn_output=None,
        output=None,
    ):
        """The stages a layer of this class declares, from the config alone:
        the model's shared declaration function, which the layer declares
        with too (see make_layers). ``attn_output`` and ``output``: the
        attention's and the FFN's output transforms, if any."""
        return (
            declare_attn(
                output_transform=attn_output,
                ordinary_tp_group=(
                    SumGroup.TP
                    if is_deepseek_dsa(config)
                    and getattr(config, "q_lora_rank", None) is not None
                    and can_defer_cp_decode_attn_tp()
                    else None
                ),
            ),
            declare_ffn(
                sparse=cls._is_layer_sparse(config, layer_id, is_nextn=is_nextn),
                next_layer_sparse=cls._is_layer_sparse(
                    config, layer_id + 1, is_nextn=False
                ),
                output_transform=output,
            ),
        )

    def _build_stages(
        self,
        *,
        input_layernorm: nn.Module,
        post_attention_layernorm: nn.Module,
        qkv_latent_func: Optional[Callable],
        fusions=None,
        **modules,
    ):
        """The stage boundaries for this layer's norms; they choose their
        steps from them at construction. ``modules``: what this class's
        stage_facts binds the stages' output transforms to, if anything."""
        if (
            fusions is None
            and not get_parallel().enable_prefill_cp
            and not self.is_nextn
            and _use_mnnvl_cutedsl_fusion()
        ):
            # Dense layers too: selecting cutedsl turns the legacy fusion off.
            from sglang.srt.layers.layer_boundary.fusions.cutedsl import CuteDSLFusion

            fusions = CuteDSLFusion()
        attn, ffn = self.stage_facts(
            self.config, self.layer_id, is_nextn=self.is_nextn, **modules
        )
        defer_decode_sum = getattr(self.self_attn, "defer_cp_decode_attn_tp", False)
        if (attn.ordinary_tp_group is not None) != defer_decode_sum:
            raise ValueError(
                "CP decode attention TP deferral disagrees with the stage declaration"
            )
        if defer_decode_sum:
            configure_cp_decode_attn_tp(self.self_attn.o_proj, defer_all_reduce=True)
        attn_boundary, ffn_boundary = append_stages(
            (
                attn,
                input_layernorm,
                {"qkv_latent_func": qkv_latent_func, "fusions": fusions},
            ),
            (ffn, post_attention_layernorm, {"fusions": fusions}),
        )
        return attn_boundary, ffn_boundary

    def _detect_gfx95_quant_format(self) -> str:
        if not _is_gfx95_supported:
            return ""
        proj = getattr(self.self_attn, "fused_qkv_a_proj_with_mqa", None)
        weight = getattr(proj, "weight", None)
        if weight is None:
            return ""
        if weight.dtype == torch.uint8:
            return "mxfp4"
        if weight.dtype == getattr(torch, "float8_e4m3fn", None):
            # Use _is_block_scale_fp8 to distinguish block-scale fp8 (K/128 scale
            # cols, compatible with fused_rms_fp8_group_quant) from per-channel fp8
            # ([N, 1] scale, must use the plain bf16 path).
            # weight_scale may not be reshaped yet at __init__ time — return
            # "fp8_pending" so _resolve_gfx95_quant_format re-checks on first forward.
            weight_scale = getattr(proj, "weight_scale", None)
            if weight_scale is None:
                return "fp8_pending"
            return "fp8" if _is_block_scale_fp8(proj) else ""
        return ""

    def _resolve_gfx95_quant_format(self) -> str:
        """Re-evaluate after weights are loaded if still pending."""
        fmt = getattr(self, "_gfx95_quant_format", "")
        if fmt == "fp8_pending":
            fmt = self._detect_gfx95_quant_format()
            if fmt == "fp8_pending":
                # weight_scale still unavailable — default to bf16 (safe fallback).
                fmt = ""
            self._gfx95_quant_format = fmt
        return fmt

    @staticmethod
    def _is_layer_sparse(
        config: PretrainedConfig, layer_id: int, is_nextn: bool
    ) -> bool:
        return is_nextn or (
            config.n_routed_experts is not None
            and layer_id >= config.first_k_dense_replace
            and layer_id % config.moe_layer_freq == 0
        )

    def _oproj_push_scope(self, forward_batch: ForwardBatch):
        fusion = self.ffn_boundary.fusions
        if fusion is None:
            return nullcontext()
        from sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion import (
            CustomAllReduceFusion,
        )

        o_proj = getattr(self.self_attn, "o_proj", None)
        if (
            not isinstance(fusion, CustomAllReduceFusion)
            or o_proj is None
            or not fusion.ffn_input_takes_push(
                self.ffn_boundary.plan, forward_batch, o_proj
            )
        ):
            return nullcontext()
        return fusion.oproj_push_scope(self.self_attn, o_proj)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        gemm_output_zero_allocator: BumpAllocator = None,
        llama_4_scaling: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        captured_last_layer_outputs: Optional[AuxHiddenStateAccumulator] = None,
        next_full_attention_layer_id: Optional[int] = None,
    ) -> torch.Tensor:
        hidden_states_orig = residual_access.buffer(hidden_states)
        hidden_states = self.attn_boundary.prepare(
            hidden_states,
            forward_batch,
            capture_gathered=captured_last_layer_outputs,
            quant_format=self._resolve_gfx95_quant_format(),
        )

        with self._oproj_push_scope(forward_batch):
            with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
                if getattr(self.self_attn, "defer_cp_decode_attn_tp", False):
                    assert get_cp_decode_attn_tp_ctx().use_decode_attn_tp == (
                        self.attn_boundary.plan.variant_for(forward_batch)
                        is BatchVariant.ORDINARY
                    ), "CP decode weight dispatch disagrees with the boundary sum"
                hidden_states = self.self_attn(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    zero_allocator=zero_allocator,
                    llama_4_scaling=llama_4_scaling,
                    input_on_attn_tp_slices=(
                        self.attn_boundary.input_on_attn_tp_slices
                    ),
                    prev_topk_indices=prev_topk_indices,
                )
            if isinstance(hidden_states, tuple):
                hidden_states, topk_indices = hidden_states
            else:
                topk_indices = None
            get_attn_tp_context().clear_attn_inputs()

            if not self.prefetch_kv_after_mlp:
                maybe_prefetch_next_full_attention_kv(
                    forward_batch, next_full_attention_layer_id
                )

            hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
            hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)

        if isinstance(self.mlp, DeepseekV2MLP):
            gemm_output_zero_allocator = None

        if (
            isinstance(self.mlp, DeepseekV2MoE)
            and not self.mlp.experts.moe_runner_config.inplace
            and not torch.compiler.is_compiling()
            # A deferred MoE finalize handoff from the previous layer is no buffer.
            and isinstance(hidden_states_orig, torch.Tensor)
        ):
            from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

            _mlp_ctx = moe_output_buffer_ctx(hidden_states_orig)
        else:
            _mlp_ctx = nullcontext()

        with self.ffn_boundary.exit(forward_batch) as ffn_exit, _mlp_ctx:
            hidden_states = self.mlp(
                hidden_states,
                forward_batch,
                gemm_output_zero_allocator,
            )
        hidden_states = ffn_exit.finish(hidden_states)

        if self.prefetch_kv_after_mlp:
            maybe_prefetch_next_full_attention_kv(
                forward_batch, next_full_attention_layer_id
            )

        return (hidden_states, topk_indices)

    def forward_kv_only(
        self,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        """Write this layer's KV cache for the batch's tokens; no attention or MLP."""
        hidden_states = self.attn_boundary.prepare(
            hidden_states,
            forward_batch,
            quant_format=self._resolve_gfx95_quant_format(),
        )
        try:
            self.self_attn.forward_kv_only(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        finally:
            get_attn_tp_context().clear_attn_inputs()

    def op_comm_prepare_attn(
        self,
        state,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        tbo_subbatch_index: Optional[int] = None,
    ):
        state.hidden_states_after_comm_pre_attn = self.attn_boundary.prepare(
            hidden_states, forward_batch
        )
        if self.moe_a2a_backend.is_mori():
            state.num_tokens = hidden_states.shape[0]
        state.update(
            dict(
                forward_batch=forward_batch,
                positions=positions,
                zero_allocator=zero_allocator,
                tbo_subbatch_index=tbo_subbatch_index,
            )
        )

    def op_comm_prepare_mlp(self, state):
        hidden_states = self.attn_boundary.finish(
            state.pop("hidden_states_after_attn"), state.forward_batch
        )
        state.hidden_states_mlp_input = self.ffn_boundary.prepare(
            hidden_states, state.forward_batch
        )

    def op_comm_postprocess_layer(self, state):
        hidden_states = self.ffn_boundary.complete_now(
            state.pop("hidden_states_mlp_output"), state.forward_batch
        )

        output = dict(
            positions=state.positions,
            hidden_states=hidden_states,
            forward_batch=state.forward_batch,
            zero_allocator=state.zero_allocator,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )

        state.clear(
            expect_keys={
                "positions",
                "forward_batch",
                "zero_allocator",
                "tbo_subbatch_index",
            }
        )
        return output


def pp_stage_needs_embedding(pp_group, speculative_algorithm) -> bool:
    """The first stage embeds inputs; the last supplies the EAGLE draft embedding."""
    return pp_group.is_first_rank or (
        pp_group.is_last_rank and speculative_algorithm is not None
    )


class DeepseekV2Model(nn.Module):
    fall_back_to_pt_during_load = False
    decoder_layer_cls = DeepseekV2DecoderLayer

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.use_dsa = is_deepseek_dsa(config)
        self.padding_id = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.first_k_dense_replace = config.first_k_dense_replace
        self.pp_group = get_parallel().pp_group

        if pp_stage_needs_embedding(self.pp_group, get_spec().speculative_algorithm):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                **get_embedding_tp_kwargs(),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.alt_stream = (
            torch.cuda.Stream()
            if (
                _is_cuda
                or _is_musa
                or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
            )
            else None
        )

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: self.decoder_layer_cls(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=self.alt_stream,
                skip_rope=config.qk_rope_head_dim == 0,
            ),
            prefix=add_prefix("layers", prefix),
            offloader_kwargs=dict(
                submodule_accessor=lambda layer: (
                    layer.mlp.experts
                    if isinstance(layer.mlp, DeepseekV2MoE)
                    else layer.mlp
                ),
                whitelist_param_names_creator=lambda module: (
                    [
                        "w13_weight",
                        "w2_weight",
                        # only for nvfp4
                        *(
                            [
                                "w13_blockscale_swizzled",
                                "w2_blockscale_swizzled",
                            ]
                            if isinstance(
                                getattr(module, "w13_blockscale_swizzled", None),
                                torch.nn.Parameter,
                            )
                            else []
                        ),
                    ]
                    if isinstance(module, FusedMoE)
                    else []
                ),
            ),
            stage_facts=lambda idx: self.decoder_layer_cls.stage_facts(config, idx),
            kv_source_layers=dsa_kv_source_layers(config) if self.use_dsa else None,
        )

        local_layer_ids = list(range(self.start_layer, self.end_layer))
        self.next_full_attention_layer_id = dict(
            zip(local_layer_ids, local_layer_ids[1:])
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        self.gemm_output_zero_allocator_size = 0
        if (
            _use_aiter_gfx95
            and config.n_routed_experts == 256
            and getattr(self.embed_tokens, "embedding_dim", None) == 7168
        ):
            num_moe_layers = sum(
                [
                    1
                    for i in range(len(self.layers))
                    if isinstance(getattr(self.layers[i], "mlp", None), DeepseekV2MoE)
                ]
            )

            allocate_size = 0
            for i in range(len(self.layers)):
                if isinstance(getattr(self.layers[i], "mlp", None), DeepseekV2MoE):
                    # tp_size = get_parallel().tp_size
                    # Keep the original deepep-class scope here and only add DeepEP v2,
                    # so unrelated backends' allocator sizing is unchanged.
                    is_a2a_moe = (
                        is_deepep_class_backend()
                        or get_moe_a2a_backend().is_deepep_v2()
                    )
                    tp_size = 1 if is_a2a_moe else get_parallel().tp_size
                    intermediate_size = (
                        config.moe_intermediate_size * config.n_shared_experts
                    )
                    share_expert_output_size_per_partition = divide(
                        intermediate_size * 2, tp_size
                    )
                    allocate_size = share_expert_output_size_per_partition
                    break

            self.gemm_output_zero_allocator_size = (
                get_dsv3_gemm_output_zero_allocator_size(
                    config.n_routed_experts,
                    num_moe_layers,
                    allocate_size,
                    getattr(self.embed_tokens, "embedding_dim", 0),
                )
            )
        self.layers_to_capture = []
        self.enable_a2a_moe = (
            get_moe_a2a_backend().is_deepep()
            or get_moe_a2a_backend().is_ascend_ops()
            or get_moe_a2a_backend().is_mooncake()
            or get_moe_a2a_backend().is_deepep_v2()
        )

        # llama_4_scaling: for supporting Mistral-Large-3 model
        self.llama_4_scaling_config = getattr(config, "llama_4_scaling", None)

        from sglang.srt.layers.layer_boundary.fusions.cutedsl import (
            install_cutedsl_fusion,
        )

        install_cutedsl_fusion(
            # PP pads self.layers with PPMissingLayer, which has no stage boundaries.
            # A pipeline exit completes any handoff before sending its tensors.
            self.layers[self.start_layer : self.end_layer],
            hidden_size=config.hidden_size,
            top_k=config.num_experts_per_tok,
            rms_epsilon=config.rms_norm_eps,
            # Only the dual-stream path hands off, which needs an unfused shared
            # expert; with V3/R1's default shared-experts fusion only AR + norm fuse.
            # A TP1 shared expert is added after the all-reduce and cannot move it.
            can_defer_finalize=lambda layer: (
                isinstance(layer.mlp, DeepseekV2MoE)
                and layer.mlp.experts.supports_deferred_finalize
                and layer.mlp.num_fused_shared_experts == 0
                and not layer.mlp._shared_expert_tp1
            ),
            label="DeepSeek-V3/GLM",
        )

    def get_input_embeddings(self) -> torch.Tensor:
        return self.embed_tokens

    def _dsa_forward_uses_topk(self, forward_batch: ForwardBatch) -> bool:
        if not self.use_dsa:
            return False
        backend = get_attn_backend().resolve(forward_batch.forward_mode)
        return not getattr(backend, "use_mha", False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        total_num_layers = self.end_layer - self.start_layer
        dsa_forward_uses_topk = self._dsa_forward_uses_topk(forward_batch)
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
            initial_topk_indices = None
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )
            initial_topk_indices = pp_proxy_tensors.tensors.get("topk_indices")
        index_topk_share = IndexTopKShareState(forward_batch, initial_topk_indices)
        if not self.pp_group.is_first_rank:
            assert not (
                not forward_batch.forward_mode.is_idle()
                and positions.shape[0] != 0
                and self.use_dsa
                and dsa_forward_uses_topk
                and dsa_layer_skips_topk(self.config, self.start_layer)
                and index_topk_share.topk_indices is None
            ), (
                f"PP stage starting at layer {self.start_layer} requires DSA "
                "topk_indices from the previous stage."
            )
        device = positions.device
        zero_allocator = BumpAllocator(
            buffer_size=total_num_layers * 2 * (2 if forward_batch.can_run_tbo else 1),
            dtype=torch.float32,
            device=device,
        )

        has_gemm_output_zero_allocator = hasattr(
            self, "gemm_output_zero_allocator_size"
        )

        gemm_output_zero_allocator = (
            BumpAllocator(
                buffer_size=self.gemm_output_zero_allocator_size,
                dtype=torch.float32,
                device=device,
            )
            if has_gemm_output_zero_allocator
            and self.gemm_output_zero_allocator_size > 0
            else None
        )

        # llama_4_scaling: for supporting Mistral-Large-3 model
        # Compute llama 4 scaling once per forward pass if enabled
        llama_4_scaling: Optional[torch.Tensor] = None
        if self.llama_4_scaling_config is not None:
            llama_4_scaling = _get_llama_4_scaling(
                original_max_position_embeddings=self.llama_4_scaling_config[
                    "original_max_position_embeddings"
                ],
                scaling_beta=self.llama_4_scaling_config["beta"],
                positions=positions,
            )

        normal_start_layer = self.start_layer
        normal_end_layer = self.end_layer
        if forward_batch.can_run_tbo:
            if (
                self.first_k_dense_replace > normal_start_layer
                and self.first_k_dense_replace < normal_end_layer
            ):
                normal_end_layer = self.first_k_dense_replace
            elif self.first_k_dense_replace < normal_start_layer:
                normal_end_layer = normal_start_layer = 0
        # Append-compatible, so the shared capture path below is unchanged.
        aux_hidden_states = AuxHiddenStatePacker(len(self.layers_to_capture))
        for i in range(normal_start_layer, normal_end_layer):
            # NOTE: torch dynamo does not support graph break in context manager
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                layer = self.layers[i]
                (hidden_states, topk_indices) = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    zero_allocator,
                    gemm_output_zero_allocator,
                    llama_4_scaling,
                    prev_topk_indices=index_topk_share.topk_indices,
                    captured_last_layer_outputs=aux_hidden_states
                    if i in self.layers_to_capture
                    else None,
                    next_full_attention_layer_id=self.next_full_attention_layer_id.get(
                        i
                    ),
                )
                index_topk_share.update(topk_indices)

        if normal_end_layer != self.end_layer:
            hidden_states = model_forward_stages(
                layers=self.layers[normal_end_layer : self.end_layer],
                enable_tbo=True,
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
                zero_allocator=zero_allocator,
            )

        if not self.pp_group.is_last_rank:
            proxy_tensors = residual_batch.to_pp(hidden_states, forward_batch)
            if (
                self.use_dsa
                and dsa_forward_uses_topk
                and self.end_layer < self.config.num_hidden_layers
                and dsa_layer_skips_topk(self.config, self.end_layer)
            ):
                topk_indices = index_topk_share.topk_indices
                if (
                    not forward_batch.forward_mode.is_idle()
                    and proxy_tensors["hidden_states"].shape[0] != 0
                ):
                    assert topk_indices is not None, (
                        f"PP stage ending at layer {self.end_layer} must forward "
                        "DSA topk_indices because the next stage starts on a "
                        "skip-topk layer."
                    )
                if topk_indices is None:
                    topk_indices = proxy_tensors["hidden_states"].new_empty(
                        (0, get_dsa_index_topk(self.config)), dtype=torch.int32
                    )
                proxy_tensors.tensors["topk_indices"] = topk_indices
            return proxy_tensors
        else:
            hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
            capture_final = self.end_layer in self.layers_to_capture
            if not forward_batch.forward_mode.is_idle():
                hidden_states = residual_batch.final_norm(
                    hidden_states,
                    forward_batch,
                    self.norm,
                    capture=aux_hidden_states.capture if capture_final else None,
                )
            elif capture_final:
                aux_hidden_states.append(
                    residual_batch.snapshot(hidden_states, forward_batch)
                )

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states.finalize()


class DeepseekV2ForCausalLM(nn.Module, DeepseekV2WeightLoaderMixin):
    # for quark model load
    packed_modules_mapping = {}
    model_cls = DeepseekV2Model

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        # for quark model load
        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        self.fuse_qkv_a_proj = (
            hasattr(config, "q_lora_rank") and config.q_lora_rank is not None
        )
        if self.fuse_qkv_a_proj:
            self.packed_modules_mapping["fused_qkv_a_proj_with_mqa"] = [
                "q_a_proj",
                "kv_a_proj_with_mqa",
            ]

        # Quant configs like Quark may rely on the model to provide fused-module
        # mappings so exclusion checks can unfuse derived names back to the
        # checkpoint's source layer names.
        if quant_config is not None:
            quant_config.update_packed_modules_mapping(self.packed_modules_mapping)

        self.pp_group = get_parallel().pp_group
        self.config = config
        self.quant_config = quant_config
        # The weight loader reads this after the build.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        self.use_dsa = is_deepseek_dsa(config)
        self.model = self.model_cls(
            config, quant_config, prefix=add_prefix("model", prefix)
        )

        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                )
        else:
            # ranks other than the last rank will have a placeholder layer
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config)

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
                for layer_id in range(self.model.start_layer, self.model.end_layer)
                if isinstance(self.model.layers[layer_id].mlp, DeepseekV2MoE)
            }
        )
        self.capture_aux_hidden_states = False

        q_lora_rank = config.q_lora_rank if hasattr(config, "q_lora_rank") else None
        get_attn_tp_context().init_context(q_lora_rank, is_deepseek_dsa(config))

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    # The architecture this class fuses shared experts for; a subclass whose
    # checkpoint reports a different name (the NextN drafts, GLM's DSA variant)
    # overrides it.
    fused_shared_experts_architecture = "DeepseekV3ForCausalLM"

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        """Why this checkpoint cannot fuse its shared expert, or None.

        Evaluated once per model role, before the model is built (see
        ``resolve_shared_experts_config``), under the MoE choices that role's
        layers are built with, so it takes the config and quantization it is
        asked about rather than reading an instance.
        """
        # Need to disable if quant precision mismatch, even if
        # --enforce-shared-experts-fusion is specified
        if quant_config is not None and not quant_config.can_fuse_shared_expert():
            return (
                "Quantization keeps shared experts at a higher precision than the "
                "routed experts, so they cannot be fused into the quantized "
                "routed-expert path."
            )
        if get_exec().moe.enforce_shared_experts_fusion:
            return None
        if (
            quant_config is not None
            and quant_config.get_name() == "modelopt_fp4"
            and is_sm90_supported()
            and get_moe_runner_backend().is_marlin()
        ):
            return (
                "Hopper modelopt_fp4 with moe_runner_backend=marlin: "
                "fusion off by default until the shared-expert fused load path "
                "is validated."
            )
        if is_sbo_enabled() or is_tbo_enabled():
            return "SBO/TBO enabled: incompatible with fusing shared expert into MoE kernel."
        if is_deepep_class_backend():
            return "DeepEP: fusion off by default (use --enforce-shared-experts-fusion to enable)."
        if (
            hf_config.architectures[0] != cls.fused_shared_experts_architecture
            # Allow-list of n_routed_experts values that have been validated
            # for shared-experts fusion under this code path. Currently:
            #   256 -> DeepSeek-V3 / R1
            #   384 -> Kimi-K2.5, only when the checkpoint is Quark MXFP4
            #          (amd/Kimi-K2.5-MXFP4); the standard
            #          moonshotai/Kimi-K2.5 (compressed-tensors) checkpoint
            #          stores the shared expert loose and is NOT pre-fused,
            #          so the fused path silently mis-loads it.
            or hf_config.n_routed_experts not in (256, 384)
            or hf_config.n_shared_experts != 1
            or (
                hf_config.n_routed_experts == 384
                and (quant_config is None or quant_config.get_name() != "quark")
            )
        ):
            return "Config does not support fused shared expert(s)."
        if (
            (not _is_cuda or torch.cuda.get_device_capability("cuda") < (8, 0))
            and (not _is_hip or torch.cuda.get_device_capability("cuda") < (9, 4))
            and (not _is_musa or torch.musa.get_device_capability("musa") < (3, 1))
        ):
            return (
                "Only Deepseek V3/R1 on NV-platform with capability >= 80 "
                "or AMD-platform with capability >= gfx942(MI30x) can use shared experts fusion optimization."
                "or MT-platform with capability >= 31 can use shared experts fusion optimization."
            )
        if get_parallel().moe_ep_size > 1 and (
            not _is_hip or torch.cuda.get_device_capability("cuda") < (9, 4)
        ):
            return (
                "Only Deepseek V3/R1 on AMD-platform with capability >= gfx942(MI30x) "
                "can use shared experts fusion optimization under expert parallelism."
            )
        if is_wint4afp8_or_wint4a16_config(quant_config):
            return "Deepseek V3/R1 W4AFP8/W4A16 model uses different quant method for routed experts and shared experts."
        return None

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        """Return the model's fusable shared-expert count."""
        # Generic Gluon EP kernels keep the shared expert native. GLM's
        # target class overrides this hook for its fused rank-local slot.
        if get_moe_runner_backend().is_gluon() and get_parallel().moe_ep_size > 1:
            return 0
        return hf_config.n_shared_experts or 0

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            hidden_states = self.model(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        if self.pp_group.is_last_rank:
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
            )
        else:
            return hidden_states

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn=False):
        self.do_load_weights(weights, is_nextn)

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.n_routed_experts,
            num_groups=config.n_group,
        )

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        if layer_ids is None:
            self.capture_aux_hidden_states = True
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
        else:
            self.capture_aux_hidden_states = True
            # TODO (Qiaolin-Yu): check if other draft models need similar layer id
            # adjustment
            if layer_ids and layer_ids[0] == 1:
                self.model.layers_to_capture = [val + 1 for val in layer_ids]
            else:
                self.model.layers_to_capture = list(layer_ids)

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if not self.pp_group.is_last_rank:
            return

        configure_dflash_capture(self, layer_ids)

    def prepare_context_parallel_metadata_for_dcp(
        self,
        seq_lens: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        seq_lens_sum: int,
        kv_buffer_shape: torch.Size,
        kv_cache_dtype,
        kv_cache_device,
        create_chunked_prefix_cache_kv_indices_fn,
    ):
        if _is_npu:
            return prepare_dcp_extend_metadata_npu(
                self,
                seq_lens=seq_lens,
                extend_prefix_lens=extend_prefix_lens,
                extend_prefix_lens_cpu=extend_prefix_lens_cpu,
                extend_seq_lens=extend_seq_lens,
                req_pool_indices=req_pool_indices,
                req_to_token=req_to_token,
                seq_lens_sum=seq_lens_sum,
                kv_buffer_shape=kv_buffer_shape,
                kv_cache_dtype=kv_cache_dtype,
                kv_cache_device=kv_cache_device,
                create_chunked_prefix_cache_kv_indices_fn=create_chunked_prefix_cache_kv_indices_fn,
            )
        if is_deepseek_dsa(self.config):
            return None
        return prepare_decode_context_parallel_metadata(
            seq_lens=seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_seq_lens=extend_seq_lens,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            seq_lens_sum=seq_lens_sum,
            kv_buffer_shape=kv_buffer_shape,
            kv_cache_dtype=kv_cache_dtype,
            kv_cache_device=kv_cache_device,
            create_chunked_prefix_cache_kv_indices_fn=create_chunked_prefix_cache_kv_indices_fn,
        )


class DeepseekV3ForCausalLM(DeepseekV2ForCausalLM):
    pass


class DeepseekV32ForCausalLM(DeepseekV2ForCausalLM):
    pass


@register_custom_op(out_shape="hidden_states")
def dsv2_flashinfer_moe_dual_stream_graph(
    hidden_states: torch.Tensor,
    layer_id: int,
    mlp_reduce_scatter: bool,
) -> torch.Tensor:
    forward_context = get_tc_piecewise_forward_context()
    assert forward_context is not None
    assert forward_context.moe_fusions is not None

    moe_fusion = forward_context.moe_fusions[layer_id]
    assert moe_fusion is not None
    # Custom-op execution happens outside the caller's Python scope under
    # torch.compile. Carry graph-varying control state as scalar operands and
    # republish it for the nested MoE/linear consumers.
    with get_forward().scoped(
        mlp_reduce_scatter=mlp_reduce_scatter,
        flashinfer_trtllm_bypass=True,
        lora_batch_layout=LoRABatchLayout.TP_GLOBAL,
        # The op's Tensor schema cannot carry a MoeDeferredFinalize.
        defer_moe_finalize=False,
    ):
        return moe_fusion.forward_normal_dual_stream(hidden_states)


def _fake_dsv4_dual_stream_outputs(
    hidden_states, layer_id, mlp_reduce_scatter, shared_replicated
):
    return torch.empty_like(hidden_states), (
        torch.empty_like(hidden_states)
        if shared_replicated
        else hidden_states.new_empty((0,))
    )


@register_custom_op(fake_impl=_fake_dsv4_dual_stream_outputs)
def dsv4_flashinfer_moe_dual_stream_outputs(
    hidden_states: torch.Tensor,
    layer_id: int,
    mlp_reduce_scatter: bool,
    shared_replicated: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _run_dsv4_dual_stream_outputs(
        hidden_states, layer_id, mlp_reduce_scatter, shared_replicated
    )


def _run_dsv4_dual_stream_outputs(
    hidden_states: torch.Tensor,
    layer_id: int,
    mlp_reduce_scatter: bool,
    shared_replicated: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    forward_context = get_tc_piecewise_forward_context()
    assert forward_context is not None and forward_context.moe_fusions is not None
    moe = forward_context.moe_fusions[layer_id]
    assert moe is not None
    with get_forward().scoped(
        mlp_reduce_scatter=mlp_reduce_scatter,
        flashinfer_trtllm_bypass=True,
        lora_batch_layout=LoRABatchLayout.TP_GLOBAL,
        defer_moe_finalize=False,
    ):
        pieces = moe.forward_normal_dual_stream(hidden_states, leave_output_sum=True)
        assert pieces.shared_is_replicated == shared_replicated
        merged = pieces.get_merged()
        return merged, pieces.shared if shared_replicated else merged.new_empty((0,))


EntryClass = [DeepseekV2ForCausalLM, DeepseekV3ForCausalLM, DeepseekV32ForCausalLM]
