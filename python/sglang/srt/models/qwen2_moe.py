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

# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen2_moe.py
"""Inference-only Qwen2MoE model compatible with HuggingFace weights."""

import logging
from contextlib import nullcontext
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.elementwise.elementwise import (
    fused_gate_sigmoid_mul,
    fused_gate_sigmoid_mul_add,
)
from sglang.kernels.ops.gemm.tiny_gemm import tiny_router_gemm_max_tokens
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.batch_overlap.two_batch_overlap import model_forward_stages
from sglang.srt.distributed import (
    get_pp_indices,
)
from sglang.srt.environ import QwenMoeFinalizeGateMode, envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateAccumulator,
    AuxHiddenStateList,
)
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
)
from sglang.srt.layers.flashinfer_comm_fusion import uses_cutedsl_ar_fusion
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearParallelGroup,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    reduce_moe_output,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopK,
    TopKOutputChecker,
    TopKOutputFormat,
    capture_routed_experts_if_allowed,
    is_expert_remapping_enabled,
)
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    current_shared_experts,
    filter_moe_weight_param_global_expert,
    sum_post_experts_output,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
    can_run_silu_fp4_quant_fusion,
    silu_and_mul_fp4_quant,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_lora,
    get_mm,
    get_parallel,
    get_platform,
    get_stream,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import use_aiter

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()

# Only enable the measured Qwen3.8 shape; other shapes have not been validated.
_FUSED_FINALIZE_GATE_HIDDEN_DIM = 2560
_FUSED_FINALIZE_GATE_TOP_K = 10
_is_cpu = is_cpu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_hip = is_hip()
_is_npu = is_npu()
_use_aiter = use_aiter()


def get_num_shared_experts(config: PretrainedConfig) -> int:
    n_shared_experts = getattr(config, "n_shared_experts", None)
    if n_shared_experts is not None:
        return n_shared_experts
    if (
        hasattr(config, "shared_expert_intermediate_size")
        and config.shared_expert_intermediate_size > 0
    ):
        return 1
    return 0


def can_fuse_shared_expert(
    config: PretrainedConfig,
    quant_config: Optional[QuantizationConfig],
) -> bool:
    """Whether the shared expert may be fused as an extra MoE expert.

    Caller must still gate on the model/backend support flag.
    """
    if (
        get_exec().moe.disable_shared_experts_fusion is True
        or getattr(config, "shared_expert_intermediate_size", 0) <= 0
        or config.shared_expert_intermediate_size != config.moe_intermediate_size
        or get_moe_a2a_backend().is_deepep()
        or get_moe_a2a_backend().is_deepep_v2()
        or get_moe_a2a_backend().is_mori()
    ):
        return False

    if quant_config is not None:
        # Other backends than quark do not exclude the shared expert here, so they
        # intentionally fall through and remain fusable
        can_fuse_fn = getattr(quant_config, "can_fuse_shared_expert", None)
        if can_fuse_fn is not None:
            if not can_fuse_fn():
                return False

    return True


# Fusion hooks for the entry classes whose layers build Qwen2MoeSparseMoeBlock;
# the block only reads the layout they resolve.


def _qwen_fuses_on_this_platform(fuses_on_cuda: bool) -> bool:
    return _use_aiter or (_is_cuda and fuses_on_cuda)


def qwen_shared_experts_fusion_disable_reason(
    config: PretrainedConfig,
    quant_config: Optional[QuantizationConfig],
    *,
    fuses_on_cuda: bool,
) -> Optional[str]:
    """Why a Qwen checkpoint cannot fuse on this platform, or None."""
    if not _qwen_fuses_on_this_platform(fuses_on_cuda):
        return None
    if can_fuse_shared_expert(config, quant_config):
        return None
    return "Qwen MoE: shared-expert fusion not supported for this checkpoint."


def num_fusable_qwen_shared_experts(
    config: PretrainedConfig, *, fuses_on_cuda: bool
) -> int:
    """The number of shared experts a Qwen MoE block fuses."""
    if not _qwen_fuses_on_this_platform(fuses_on_cuda):
        return 0
    num_shared_experts = get_num_shared_experts(config)
    if (
        num_shared_experts > 0
        and uses_per_rank_fused_shared_slots()
        and get_parallel().moe_ep_size > 1
    ):
        logger.warning_once(
            "Disabling Qwen shared-expert fusion: it uses a single global "
            "shared slot with a per-token gate, which is incompatible with "
            "per-rank EP shared-slot backends (e.g. DeepEP/MoRI) at "
            "moe_ep_size=%d. Using the separate shared-expert MLP instead.",
            get_parallel().moe_ep_size,
        )
        return 0
    return num_shared_experts


class Qwen2MoeMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
        *,
        parallel_group: LinearParallelGroup = "tp",
        allow_mixed_precision: bool = False,
    ) -> None:
        super().__init__()
        gate_up_prefix = add_prefix("gate_up_proj", prefix)
        gate_prefix = add_prefix("gate_proj", prefix)
        up_prefix = add_prefix("up_proj", prefix)
        split_gate_up = (
            allow_mixed_precision
            and quant_config is not None
            and quant_config.get_name() == "modelslim"
            and quant_config.should_split_merged_linear(
                gate_up_prefix, [gate_prefix, up_prefix]
            )
        )
        if split_gate_up:
            self.gate_up_proj = None
            self.gate_proj = ColumnParallelLinear(
                hidden_size,
                intermediate_size,
                bias=False,
                quant_config=quant_config,
                prefix=gate_prefix,
                parallel_group=parallel_group,
            )
            self.up_proj = ColumnParallelLinear(
                hidden_size,
                intermediate_size,
                bias=False,
                quant_config=quant_config,
                prefix=up_prefix,
                parallel_group=parallel_group,
            )
        else:
            self.gate_up_proj = MergedColumnParallelLinear(
                hidden_size,
                [intermediate_size] * 2,
                bias=False,
                quant_config=quant_config,
                prefix=gate_up_prefix,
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
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()
        # Set externally (see qwen3_5.py) when both projections are NVFP4 and
        # the FlashInfer fused SiLU+mul+FP4-quant kernel is available. The
        # fused path replaces act_fn + the down_proj input quantization with a
        # single kernel and hands down_proj a prequantized (fp4, scale) tuple.
        self._enable_silu_fp4_quant_fusion = False
        self._masked_m_cache: dict = {}
        # Lazily derived after weight load (input_scale_inv does not exist yet
        # at construction time); the fused kernel requires a 1-D global scale.
        self._down_input_scale_inv_1d = None

    def forward(
        self,
        x,
    ):
        if self.gate_up_proj is None:
            gate, _ = self.gate_proj(x)
            up, _ = self.up_proj(x)
            gate_up = torch.cat((gate, up), dim=-1)
        else:
            gate_up, _ = self.gate_up_proj(x)
        if can_run_silu_fp4_quant_fusion(self, gate_up):
            x, _ = self.down_proj(silu_and_mul_fp4_quant(self, gate_up))
            return x
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


def _smallm_router_topk_output(block, hidden_states):
    """gfx950 one-launch router output with the fused shared expert, or None (unfused path)."""
    from sglang.kernels.ops.moe.smallm_router_gfx950 import (
        smallm_router,
        smallm_router_supported,
    )

    gw, sw = block.gate.weight, block.shared_expert_gate.weight
    ok = getattr(block, "_smallm_router_ok", None)
    if ok is None:
        cfg, backend = block.topk.topk_config, block.moe_runner_backend
        ok = block._smallm_router_ok = (
            block.num_fused_shared_experts == 1
            and get_parallel().moe_ep_size == 1
            and (backend.is_auto() or backend.is_aiter())
            and cfg.top_k == 10
            and cfg.renormalize
            and type(gw.data) is torch.Tensor
            and gw.dtype == sw.dtype == torch.bfloat16
            and gw.shape == (512, 4096)
            and sw.shape == (1, 4096)
            and gw.is_contiguous()
            and sw.is_contiguous()
            and not envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
            and not envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
            and not is_expert_remapping_enabled()
        )
    if (
        not ok
        or not smallm_router_supported(hidden_states)
        or is_in_tc_piecewise_cuda_graph()
    ):
        return None
    out = smallm_router(hidden_states, gw, sw, block._shared_expert_scale())
    if out is None:
        return None
    routed = out[1][:, :10]
    capture_routed_experts_if_allowed(block.topk.topk_config, block.layer_id, routed)
    get_global_expert_distribution_recorder().on_select_experts(topk_ids=routed)
    return StandardTopKOutput(out[0], out[1], None)


def _supports_qwen4_fp8_deferred_finalize(config) -> bool:
    return (
        config.model_type in ("qwen4_exp_text", "qwen4_moe_text")
        and config.hidden_size == 2048
        and config.num_experts == 256
        and config.num_experts_per_tok == 8
    )


def _requires_reference_router(config, quant_config) -> bool:
    # On Qwen4 NVFP4, tiny GEMM changes routing enough to shift multimodal
    # decode logits even with the SIMT schedule fixed across batch sizes.
    return (
        config.model_type in ("qwen4_exp_text", "qwen4_moe_text")
        and config.hidden_size == 2048
        and config.num_experts == 256
        and quant_config is not None
        and quant_config.get_name() == "modelopt_mixed"
        and not get_mm().disable_multimodal
    )


class Qwen2MoeSparseMoeBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        prefix: str = "",
        is_nextn: bool = False,
        reduce_results: bool = True,
    ):
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.moe_runner_backend = get_moe_runner_backend()
        # False when a stage boundary completes this output's sum.
        self.reduce_results = reduce_results
        self.tp_size = get_parallel().tp_size
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )
        self.num_experts = config.num_experts
        self.num_shared_experts = get_num_shared_experts(config)
        # Decided once for the model (``num_fusable_qwen_shared_experts``).
        shared_experts = current_shared_experts()
        self.num_fused_shared_experts = shared_experts.num_fused_shared_experts
        if self.num_fused_shared_experts > 0 and not shared_experts.appended_by_layer:
            raise ValueError(
                "Qwen2MoeSparseMoeBlock appends its fused shared expert after "
                "routing; the model class must declare "
                "shared_experts_appended_by_layer."
            )
        self.enable_shared_expert_fusion = self.num_fused_shared_experts > 0

        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=config.norm_topk_prob,
            layer_id=layer_id,
        )

        # Disable inplace MoE when fused gate will need hidden_states after experts
        _needs_hidden_after_experts = (
            config.shared_expert_intermediate_size > 0
            and not self.enable_shared_expert_fusion
        )
        self.experts = get_moe_impl_class(quant_config)(
            layer_id=self.layer_id,
            top_k=(
                config.num_experts_per_tok
                if not self.enable_shared_expert_fusion
                else config.num_experts_per_tok + self.num_fused_shared_experts
            ),
            num_experts=(
                config.num_experts + get_exec().moe.ep_num_redundant_experts
                if not self.enable_shared_expert_fusion
                else config.num_experts
                + get_exec().moe.ep_num_redundant_experts
                + self.num_fused_shared_experts
            ),
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            routing_method_type=RoutingMethodType.RenormalizeNaive,
            num_fused_shared_experts=self.num_fused_shared_experts,
            inplace=not _needs_hidden_after_experts,
            enable_qwen35_fp8_deferred_finalize=(
                (config.model_type == "qwen3_5_moe_text" and uses_cutedsl_ar_fusion())
                or (
                    _is_cuda
                    and not _is_hip
                    and not self.enable_shared_expert_fusion
                    and _supports_qwen4_fp8_deferred_finalize(config)
                )
            ),
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.gate.is_moe_router = True
        # When enable_shared_expert_fusion, the shared expert runs inside the MoE kernel
        # (via _append_shared_to_topk_output); a separate shared_expert MLP would
        # double-count. If fusion is off (num_fused_shared_experts == 0), keep shared_expert.
        if (
            config.shared_expert_intermediate_size > 0
            and not self.enable_shared_expert_fusion
        ):
            self.shared_expert = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=add_prefix("shared_expert", prefix),
                **(
                    dict(parallel_group="replicated")
                    if (
                        get_moe_a2a_backend().is_deepep()
                        or get_moe_a2a_backend().is_ascend_ops()
                        or get_moe_a2a_backend().is_mori()
                        or get_moe_a2a_backend().is_deepep_v2()
                        or get_moe_a2a_backend().is_flashinfer()
                        or get_moe_a2a_backend().is_flashinfer_megamoe()
                        or get_moe_a2a_backend().is_megamoe()
                        or get_moe_a2a_backend().is_ascend_fuseep()
                    )
                    else {}
                ),
            )
        else:
            self.shared_expert = None
        if _is_cpu and _is_cpu_amx_available:
            self.shared_expert_gate = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=add_prefix("shared_expert_gate", prefix),
            )
        else:
            self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

        if (
            get_moe_a2a_backend().is_deepep()
            or get_moe_a2a_backend().is_deepep_v2()
            or get_moe_a2a_backend().is_mori()
            or get_moe_a2a_backend().is_ascend_fuseep()
        ):
            self.num_experts = (
                config.num_experts + get_exec().moe.ep_num_redundant_experts
            )
            self.top_k = config.num_experts_per_tok
        self.is_nextn = is_nextn
        self._gated_gate_up_weight = None
        self._gated_inter_dim = 0
        self._tiny_router_max_tokens = 0
        self._tiny_router_align = 32
        if (
            _is_cuda
            and not _is_hip
            and torch.cuda.is_available()
            and not _requires_reference_router(config, quant_config)
        ):
            self._tiny_router_max_tokens = tiny_router_gemm_max_tokens(
                num_experts=config.num_experts,
                hidden_size=config.hidden_size,
                weight_dtype=self.gate.weight.dtype,
            )
            if self._tiny_router_max_tokens > 0:
                self._tiny_router_align = current_arch().cuda.max_vec_bytes
        self._use_mega_moe = get_moe_a2a_backend().is_megamoe()
        self._mega_top_k = config.num_experts_per_tok + self.num_fused_shared_experts
        self._mega_intermediate_size = config.moe_intermediate_size
        self._mega_hidden_size = config.hidden_size
        self._router_quant_overlap_spec = None
        self._finalize_gate_mode = envs.SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE.get()
        if not _is_cuda or self._finalize_gate_mode not in (
            QwenMoeFinalizeGateMode.TRITON,
            QwenMoeFinalizeGateMode.CUDA,
        ):
            self._finalize_gate_mode = QwenMoeFinalizeGateMode.OFF
        if (
            _is_cuda
            and config.hidden_size == _FUSED_FINALIZE_GATE_HIDDEN_DIM
            and config.num_experts_per_tok == _FUSED_FINALIZE_GATE_TOP_K
            and get_flags().capture.enable_torch_compile
            and envs.SGLANG_ENABLE_QWEN_MOE_FINALIZE_GATE_FUSION.get()
            and self.moe_a2a_backend.is_none()
            and self.supports_deferred_finalize
        ):
            logger.info_once(
                "Qwen3.8 uses inline finalize for one-token torch.compile captures "
                "because native TopK returns standard routing instead of bypassed routing."
            )

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]

    def _get_shared_expert_weights(
        self, hidden_states: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, float]]:
        """Return the shared_expert_gate weights and the 1/ep_size scale.

        On the AMD AITER path the sigmoid activation and the scale are applied
        (in fp32) inside the fused append kernel, so this returns the raw gate
        logits to avoid a standalone activation kernel + cast. On the CUDA path
        the legacy eager ``sigmoid(logits) * scale`` is returned unchanged.
        """
        if not self.enable_shared_expert_fusion or self.shared_expert_gate is None:
            return None
        shared_out = self.shared_expert_gate(hidden_states)
        shared_logits = shared_out[0] if isinstance(shared_out, tuple) else shared_out
        # Allreduce-EP path: the fused shared expert occupies a single global
        # slot loaded onto every EP rank (see FusedMoE.__init__: num_shared_slots
        # == num_fused_shared_experts for a non-DeepEP-class backend). Every
        # rank therefore computes the same full shared output, and the
        # post-experts all_reduce sums it ep_size times. Pre-scale the per-token
        # routing weight by 1/ep_size to cancel this, mirroring DeepSeek-V2's
        # fused_shared_experts_scaling_factor pattern.
        scale = 1.0
        moe_ep_size = get_parallel().moe_ep_size
        if moe_ep_size > 1 and not self.moe_a2a_backend.is_deepep_class():
            scale = 1.0 / float(moe_ep_size)
        # Only AITER fuses sigmoid + cast in-kernel; on CUDA keep the legacy
        # eager activation so the NVIDIA path behavior is unchanged.
        if not _use_aiter:
            return F.sigmoid(shared_logits) * scale, 1.0
        return shared_logits, scale

    def _shared_expert_scale(self) -> float:
        """1/ep_size pre-scale for the fused shared-expert routing weight.

        Mirrors the scaling applied in _get_shared_expert_weights; see that
        method for the allreduce-EP rationale.
        """
        moe_ep_size = get_parallel().moe_ep_size
        if moe_ep_size > 1 and not self.moe_a2a_backend.is_deepep_class():
            return 1.0 / float(moe_ep_size)
        return 1.0

    def _append_shared_to_topk_output(
        self,
        topk_output: StandardTopKOutput,
        hidden_states: torch.Tensor,
    ) -> StandardTopKOutput:
        """Append shared expert ids and weights to topk output before fused MoE."""
        if not self.enable_shared_expert_fusion or self.shared_expert_gate is None:
            return topk_output

        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            fused_append_shared_experts_with_weights,
        )

        if _use_aiter:
            # HIP/aiter: fuse the shared_expert_gate GEMV + sigmoid + scale into
            # the append kernel, eliminating the standalone gate GEMM launch.
            # This subsumes the sigmoid-only fusion: there is no separate gate
            # GEMM and no _get_shared_expert_weights call on this path.
            fused_topk_ids, fused_topk_weights = (
                fused_append_shared_experts_with_weights(
                    topk_output.topk_ids,
                    topk_output.topk_weights,
                    None,
                    self.num_fused_shared_experts,
                    N=self.num_experts,
                    fuse_gate=True,
                    hidden_states=hidden_states,
                    gate_weight=self.shared_expert_gate.weight,
                    scale=self._shared_expert_scale(),
                )
            )
        else:
            # CUDA: _get_shared_expert_weights returns pre-activated weights
            # (sigmoid + scale already folded in) → legacy append, no fusion.
            shared = self._get_shared_expert_weights(hidden_states)
            if shared is None:
                return topk_output
            shared_weights, _ = shared
            fused_topk_ids, fused_topk_weights = (
                fused_append_shared_experts_with_weights(
                    topk_output.topk_ids,
                    topk_output.topk_weights,
                    shared_weights,
                    self.num_fused_shared_experts,
                    N=self.num_experts,
                )
            )
        return StandardTopKOutput(
            topk_weights=fused_topk_weights,
            topk_ids=fused_topk_ids,
            router_logits=topk_output.router_logits,
        )

    def _forward_shared_experts(
        self, hidden_states: torch.Tensor, apply_gate: bool = True
    ):
        shared_output = None
        if self.shared_expert is not None:
            shared_output = self.shared_expert(hidden_states)
            if self.shared_expert_gate is not None and apply_gate:
                if use_intel_amx_backend(self.shared_expert_gate):
                    shared_output = torch.ops.sgl_kernel.fused_linear_sigmoid_mul(
                        hidden_states,
                        self.shared_expert_gate.weight,
                        self.shared_expert_gate.bias,
                        True,
                        shared_output,
                    )
                elif _is_hip:
                    from sglang.kernels.ops.elementwise.elementwise import (
                        sigmoid_gate_mul_broadcast,
                    )

                    gate = self.shared_expert_gate(hidden_states)
                    shared_output = sigmoid_gate_mul_broadcast(shared_output, gate)
                elif _is_npu:
                    from sgl_kernel_npu.operators.activation import (
                        fused_sigmoid_mul_broadcast,
                    )

                    gate = self.shared_expert_gate(hidden_states)
                    shared_output = fused_sigmoid_mul_broadcast(shared_output, gate)
                else:
                    shared_output = (
                        F.sigmoid(self.shared_expert_gate(hidden_states))
                        * shared_output
                    )

        return shared_output

    def _forward_deepep(self, hidden_states: torch.Tensor, forward_batch: ForwardBatch):
        trace_e2e = envs.SGLANG_TRACE_QWEN_MOE_DEEPEP_E2E.get()

        def trace_sync(stage: str):
            if not trace_e2e:
                return
            print(
                "SGLANG_TRACE_QWEN_MOE_DEEPEP_E2E "
                f"stage={stage}_sync_enter tokens={hidden_states.shape[0]}",
                flush=True,
            )
            torch.cuda.synchronize()
            print(
                "SGLANG_TRACE_QWEN_MOE_DEEPEP_E2E "
                f"stage={stage}_sync_returned tokens={hidden_states.shape[0]}",
                flush=True,
            )

        enable_dual_stream = (
            is_npu()
            and envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            and forward_batch.forward_mode.is_cuda_graph()
        )
        enable_cuda_shared_overlap = (
            _is_cuda
            and envs.SGLANG_ENABLE_QWEN_DEEPEP_SHARED_OVERLAP.get()
            # Breakable CUDA graph joins side streams before the eager DeepEP
            # break, so this path cannot overlap the two expert computations.
            and not is_in_breakable_cuda_graph()
            and self.alt_stream is not None
            and self.shared_expert is not None
            and hidden_states.shape[0] > 0
        )
        shared_output = None
        if hidden_states.shape[0] > 0:
            # router_logits: (num_tokens, n_experts)
            router_logits, _ = self.gate(hidden_states)
            if enable_dual_stream:
                from sglang.srt.hardware_backend.npu.cmo import (
                    shared_expert_on_independent_stream,
                    wait_share_stream,
                )

                shared_output = shared_expert_on_independent_stream(
                    hidden_states.clone(), self._forward_shared_experts
                )
            elif enable_cuda_shared_overlap:
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                with torch.cuda.stream(self.alt_stream):
                    shared_output = self._forward_shared_experts(hidden_states)
                    shared_output.record_stream(self.alt_stream)
                    shared_event = self.alt_stream.record_event()
            else:
                shared_output = self._forward_shared_experts(hidden_states)
            trace_sync("shared_expert")
            topk_output = self.topk(
                hidden_states,
                router_logits,
            )
        else:
            topk_output = self.topk.empty_topk_output(hidden_states.device)
        trace_sync("pre_experts")
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        trace_sync("post_experts")
        if enable_dual_stream:
            wait_share_stream()
        elif enable_cuda_shared_overlap:
            torch.cuda.current_stream().wait_event(shared_event)

        if shared_output is not None:
            trace_sync("pre_shared_add")
            final_hidden_states.add_(shared_output)
            trace_sync("post_shared_add")

        return final_hidden_states

    def _forward_mega_moe(
        self, hidden_states: torch.Tensor, forward_batch: Optional[ForwardBatch]
    ) -> torch.Tensor:
        # Same contract as _forward_deepep: combined rows, no TP all-reduce.
        from sglang.srt.layers.moe.mega_moe import (
            is_mega_moe_experts_ready,
            run_mega_routed_experts,
        )

        if not is_mega_moe_experts_ready(self.experts):
            raise RuntimeError(
                "moe_a2a_backend=megamoe needs MegaMoE expert weights on this "
                "model: on SM100 load a checkpoint with MXFP4 or NVFP4 routed "
                "experts; on SM90 load a block-FP8 checkpoint with a DeepGEMM "
                "that ships fp8_mega_moe."
            )

        num_tokens = hidden_states.shape[0]
        shared_output = None
        topk_ids = None
        topk_weights = None
        if num_tokens > 0:
            router_logits, _ = self.gate(hidden_states)
            shared_output = self._forward_shared_experts(hidden_states)
            topk_output = self.topk(
                hidden_states,
                router_logits,
            )
            if self.enable_shared_expert_fusion:
                topk_output = self._append_shared_to_topk_output(
                    topk_output, hidden_states
                )
            assert TopKOutputChecker.format_is_standard(topk_output), (
                "MegaMoE pre-dispatch consumes raw topk ids/weights; "
                "pick a MoE runner backend that emits standard TopK output"
            )
            topk_ids = topk_output.topk_ids
            topk_weights = topk_output.topk_weights

        final_hidden_states = run_mega_routed_experts(
            self.experts,
            hidden_states,
            topk_ids,
            topk_weights,
            hidden_size=self._mega_hidden_size,
            intermediate_size=self._mega_intermediate_size,
            top_k=self._mega_top_k,
            num_tokens=num_tokens,
        )
        if shared_output is not None:
            final_hidden_states.add_(shared_output)
        return final_hidden_states

    @property
    def supports_deferred_finalize(self) -> bool:
        return bool(
            self.experts.supports_deferred_finalize and self.shared_expert is not None
        )

    def _resolve_router_quant_overlap_spec(self):
        if (
            not _is_cuda
            or _is_hip
            or self.alt_stream is None
            or self._use_mega_moe
            or not self.moe_a2a_backend.is_none()
            or not get_platform().is_blackwell
            or get_exec().moe.enable_paged_experts
            or get_lora().enable_lora
            or get_lora().lora_paths
        ):
            return False

        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4FusedMoEMethod,
        )

        experts = self.experts
        if (
            type(experts) is not FusedMoE
            or experts._use_ascend_fuseep
            or experts._mega_moe_nvfp4
            or not isinstance(experts.dispatcher, StandardDispatcher)
            or experts.dispatcher.fp4_allgather
        ):
            return False

        quant_method = experts.quant_method
        if isinstance(quant_method, Fp8MoEMethod):
            backend = quant_method.get_moe_runner_backend(experts)
            weight_block_size = quant_method.weight_block_size
            if (
                backend is not None
                and (
                    backend.is_flashinfer_trtllm()
                    or backend.is_flashinfer_trtllm_routed()
                )
                and quant_method.block_quant
                and not quant_method.use_mxfp8
                and not quant_method.is_fp4_expert
                and weight_block_size is not None
                and len(weight_block_size) == 2
                and experts.hidden_size % weight_block_size[1] == 0
            ):
                return ("fp8_group", int(weight_block_size[1]))
            return False

        if isinstance(quant_method, ModelOptNvFp4FusedMoEMethod):
            backend = quant_method.get_moe_runner_backend(experts)
            if (
                backend is not None
                and (
                    backend.is_flashinfer_trtllm()
                    or backend.is_flashinfer_trtllm_routed()
                )
                and experts.trtllm_padded_hidden_size is None
            ):
                if quant_method.quant_config.use_per_token_activation:
                    return ("nvfp4_per_token", None)
                if experts.w13_input_scale_quant is not None:
                    return ("nvfp4_static", None)
        return False

    def _can_overlap_router_quant(self, hidden_states: torch.Tensor) -> bool:
        if (
            not envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.get()
            or is_in_tc_piecewise_cuda_graph()
            or hidden_states.dtype not in (torch.bfloat16, torch.float16)
            or hidden_states.ndim != 2
            or hidden_states.shape[0] <= 0
        ):
            return False
        if self._router_quant_overlap_spec is None:
            self._router_quant_overlap_spec = self._resolve_router_quant_overlap_spec()
        return bool(self._router_quant_overlap_spec)

    def _pre_quant_routed_input(self, hidden_states: torch.Tensor):
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        kind, param = self._router_quant_overlap_spec
        if kind == "fp8_group":
            return flashinfer_trtllm.quantize_fp8_group_input(hidden_states, param)
        if kind == "nvfp4_per_token":
            return flashinfer_trtllm.quantize_nvfp4_per_token_input(hidden_states)
        return flashinfer_trtllm.quantize_nvfp4_static_input(
            hidden_states, self.experts.w13_input_scale_quant
        )

    def _forward_router_experts(
        self,
        hidden_states: torch.Tensor,
        *,
        defer_finalize: bool = False,
        pre_quant: Optional[Tuple] = None,
    ):
        if _use_aiter and self.enable_shared_expert_fusion and not defer_finalize:
            topk_output = _smallm_router_topk_output(self, hidden_states)
            if topk_output is not None:
                return self.experts(hidden_states, topk_output)
        # router_logits: (num_tokens, n_experts)
        if (
            self._tiny_router_max_tokens > 0
            # data_ptr() alignment checks do not trace under torch.compile.
            and not torch.compiler.is_compiling()
            and 1 <= hidden_states.shape[0] <= self._tiny_router_max_tokens
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.is_contiguous()
            and hidden_states.data_ptr() % self._tiny_router_align == 0
            and self.gate.weight.dtype == torch.bfloat16
            and self.gate.weight.is_contiguous()
            and self.gate.weight.data_ptr() % self._tiny_router_align == 0
            and not is_batch_invariant_mode_enabled()
            and not get_exec().deterministic.enable_deterministic_inference
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            # tiny_gemm triggers PDL dependents before its store epilogue; without an
            # intervening on-stream quant kernel, trtllm_moe can read stale logits.
            router_logits = tiny_gemm_bf16(
                hidden_states,
                self.gate.weight,
                out_dtype=torch.bfloat16,
                enable_pdl=pre_quant is None,
            )
        else:
            router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        if defer_finalize:
            if not self.supports_deferred_finalize:
                raise RuntimeError(
                    "Qwen deferred finalize requires a compatible FlashInfer "
                    "TRTLLM MoE producer and a separate shared expert"
                )
            if not TopKOutputChecker.format_is_bypassed(topk_output):
                raise RuntimeError(
                    "Qwen deferred finalize requires logits-based bypassed TopK"
                )
            return self.experts.forward_deferred_finalize(
                hidden_states, topk_output, pre_quant_input=pre_quant
            )
        if self.enable_shared_expert_fusion and TopKOutputChecker.format_is_standard(
            topk_output
        ):
            topk_output = self._append_shared_to_topk_output(topk_output, hidden_states)
        if pre_quant is not None:
            return self.experts(hidden_states, topk_output, pre_quant_input=pre_quant)
        return self.experts(hidden_states, topk_output)

    def _gate_shared_output_out_of_place(
        self,
        hidden_states: torch.Tensor,
        shared_output: torch.Tensor,
    ) -> torch.Tensor:
        if self.shared_expert_gate is None:
            return shared_output
        return fused_gate_sigmoid_mul(
            hidden_states,
            self.shared_expert_gate.weight.squeeze(0),
            shared_output,
        )

    def _gated_shared_expert_ready(self) -> bool:
        if self._gated_gate_up_weight is not None:
            return True
        if (
            self.shared_expert is None
            or self.shared_expert_gate is None
            or torch.cuda.is_current_stream_capturing()
            or get_exec().features.enable_memory_saver
            or get_lora().enable_lora
            or get_lora().lora_paths
        ):
            return False
        gate_up = self.shared_expert.gate_up_proj.weight
        gate = self.shared_expert_gate.weight
        if (
            gate_up.dtype != torch.bfloat16
            or gate.dtype != torch.bfloat16
            or gate_up.dim() != 2
            or not gate_up.is_contiguous()
            or gate.shape != (1, gate_up.shape[1])
        ):
            return False
        rows = gate_up.shape[0]
        weight = gate_up.new_zeros(rows + 16, gate_up.shape[1])
        weight[:rows].copy_(gate_up)
        weight[rows].copy_(gate.view(-1))
        # Rebind parameter storage to views of the packed buffer so weight reloads stay live.
        gate_up.data = weight[:rows]
        gate.data = weight[rows : rows + 1]
        self._gated_gate_up_weight = weight
        self._gated_inter_dim = rows // 2
        return True

    def _forward_gated_shared_expert(self, hidden_states: torch.Tensor):
        from sglang.kernels.ops.moe.moe_shared_gate_act import (
            silu_and_mul_sigmoid_gate,
        )

        gate_up = F.linear(hidden_states, self._gated_gate_up_weight)
        shared_output, _ = self.shared_expert.down_proj(
            silu_and_mul_sigmoid_gate(gate_up, self._gated_inter_dim)
        )
        return shared_output

    def _can_fuse_finalize_gate(
        self,
        hidden_states: torch.Tensor,
        *,
        use_fused_gate: bool,
        defer_finalize: bool,
    ) -> bool:
        num_tokens, hidden_dim = hidden_states.shape
        return (
            use_fused_gate
            and _is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_dim == 2048
            and self.num_experts == 256
            and self.topk.topk_config.top_k == 8
            and not defer_finalize
            and num_tokens > 0
            and self.moe_a2a_backend.is_none()
            and not get_flags().capture.enable_torch_compile
            and not torch.compiler.is_compiling()
            and self.supports_deferred_finalize
            and self.topk.topk_config.output_format == TopKOutputFormat.BYPASSED
        )

    def _apply_fused_finalize_gate(
        self,
        hidden_states: torch.Tensor,
        deferred,
        shared_output: torch.Tensor,
        num_tokens: int,
        *,
        use_cuda_finalize: bool,
    ) -> torch.Tensor:
        gemm2_out = deferred.gemm2_out.view(-1, deferred.gemm2_out.shape[-1])
        perm = deferred.expanded_idx_to_permuted_idx.view(-1)[
            : num_tokens * deferred.top_k
        ]
        weights = deferred.expert_weights.view(-1, deferred.top_k)[:num_tokens]
        if use_cuda_finalize:
            from sglang.kernels.ops.moe.moe_finalize_fuse_shared import (
                moe_finalize_fuse_shared,
            )
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                trtllm_moe_enable_pdl,
            )

            return moe_finalize_fuse_shared(
                gemm2_out,
                perm,
                weights,
                shared_output,
                deferred.top_k,
                enable_pdl=trtllm_moe_enable_pdl(num_tokens),
            )
        from sglang.kernels.ops.moe.moe_finalize_gate_add import moe_finalize_gate_add

        return moe_finalize_gate_add(
            gemm2_out,
            perm,
            weights,
            hidden_states,
            self.shared_expert_gate.weight.view(-1),
            shared_output,
            deferred.top_k,
        )

    def forward_normal_dual_stream(
        self,
        hidden_states: torch.Tensor,
        use_fused_gate: bool = False,
        defer_finalize: bool = False,
        fused_finalize_gate: bool = False,
        gate_shared_output: bool = False,
        fold_shared_gate: bool = False,
    ) -> torch.Tensor:
        current_stream = torch.cuda.current_stream()

        if defer_finalize or fused_finalize_gate:
            # Keep routed FC2 on the current stream as finalize's PDL dependency;
            # the shared branch reads the same input and writes a separate output.
            self.alt_stream.wait_stream(current_stream)
            pre_quant = None
            if self._can_overlap_router_quant(hidden_states):
                with torch.cuda.stream(self.alt_stream):
                    pre_quant = self._pre_quant_routed_input(hidden_states)
                    ready = self.alt_stream.record_event()
                pre_quant = pre_quant._replace(ready=ready)
            router_output = self._forward_router_experts(
                hidden_states, defer_finalize=True, pre_quant=pre_quant
            )
            with torch.cuda.stream(self.alt_stream):
                if fold_shared_gate:
                    shared_output = self._forward_gated_shared_expert(hidden_states)
                else:
                    shared_output = self._forward_shared_experts(
                        hidden_states, apply_gate=False
                    )
                if (
                    (defer_finalize or gate_shared_output)
                    and not fold_shared_gate
                    and shared_output is not None
                ):
                    shared_output = self._gate_shared_output_out_of_place(
                        hidden_states, shared_output
                    )
            current_stream.wait_stream(self.alt_stream)
            return router_output, shared_output

        self.alt_stream.wait_stream(current_stream)
        pre_quant = None
        if self._can_overlap_router_quant(hidden_states):
            pre_quant = self._pre_quant_routed_input(hidden_states)
            pre_quant = pre_quant._replace(ready=current_stream.record_event())
        if self.shared_expert is not None:
            shared_input = (
                hidden_states.clone()
                if getattr(
                    getattr(self.experts, "moe_runner_config", None), "inplace", True
                )
                else hidden_states
            )
            shared_output = self._forward_shared_experts(
                shared_input, apply_gate=not use_fused_gate
            )
        else:
            shared_output = None

        # ===== TO BE REFACTORED ====
        # Shared-add overlap (SGLANG_OPT_LORA_SHARED_ADD_OVERLAP): hand the add to the LoRA
        # MoE dispatch so it overlaps the down-LoRA shrink on the alt stream.
        staged = False
        if shared_output is not None and _SGLANG_EXPERIMENTAL_LORA_OPTI:
            from sglang.srt.lora.trtllm_lora_temp.shared_add_overlap import (
                shared_add_overlap_enabled,
                stage_shared_expert_add,
                unstage_shared_expert_add,
            )

            if shared_add_overlap_enabled():
                stage_shared_expert_add(shared_output, current_stream)
                staged = True
        # ===== END TO BE REFACTORED ====

        with torch.cuda.stream(self.alt_stream):
            router_output = self._forward_router_experts(
                hidden_states, pre_quant=pre_quant
            )

        current_stream.wait_stream(self.alt_stream)

        if staged and unstage_shared_expert_add() is None:
            # The dispatch consumed the staging (add already enqueued); skip the caller's add.
            shared_output = None

        return router_output, shared_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        defer_finalize: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        if defer_finalize and num_tokens == 0:
            raise RuntimeError("Qwen deferred finalize does not support M=0")

        if self._use_mega_moe:
            return self._forward_mega_moe(hidden_states, forward_batch)

        if (
            self.moe_a2a_backend.is_deepep()
            or self.moe_a2a_backend.is_ascend_ops()
            or self.moe_a2a_backend.is_deepep_v2()
            or self.moe_a2a_backend.is_mori()
            or self.moe_a2a_backend.is_ascend_fuseep()
        ):
            return self._forward_deepep(hidden_states, forward_batch)

        use_fused_gate = (
            self.shared_expert_gate is not None
            and not use_intel_amx_backend(self.shared_expert_gate)
            and not is_npu()
        )
        qwen38_finalize_gate = (
            hidden_dim == _FUSED_FINALIZE_GATE_HIDDEN_DIM
            and use_fused_gate
            and _is_cuda
            and envs.SGLANG_ENABLE_QWEN_MOE_FINALIZE_GATE_FUSION.get()
            and hidden_states.dtype == torch.bfloat16
            and self.supports_deferred_finalize
            and self.topk.topk_config.top_k == _FUSED_FINALIZE_GATE_TOP_K
            and not defer_finalize
            and num_tokens > 0
            and self.moe_a2a_backend.is_none()
            # TopK selects the capture path before DP gathers the MoE rows.
            and not self.topk.uses_native_compile_routing
            and self.topk.topk_config.output_format == TopKOutputFormat.BYPASSED
        )
        qwen4_finalize_gate = (
            self._finalize_gate_mode != QwenMoeFinalizeGateMode.OFF
        ) and self._can_fuse_finalize_gate(
            hidden_states,
            use_fused_gate=use_fused_gate,
            defer_finalize=defer_finalize,
        )
        fused_finalize_gate = qwen38_finalize_gate or qwen4_finalize_gate
        finalize_gated_shared = (
            qwen4_finalize_gate
            and self._finalize_gate_mode == QwenMoeFinalizeGateMode.CUDA
        )
        fold_shared_gate = finalize_gated_shared and self._gated_shared_expert_ready()
        gate_shared_output = defer_finalize or (
            finalize_gated_shared and not fold_shared_gate
        )

        if hidden_states.shape[0] == 0:
            # M=0 guard for idle DP ranks: skip shared_experts and gate
            # (which crash on empty tensors in FP4 GEMM), but still call
            # self.experts() to participate in alltoall collective.
            shared_output = None
            topk_output = self.topk.empty_topk_output(hidden_states.device)
            final_hidden_states = self.experts(hidden_states, topk_output)
        elif (
            self.alt_stream is not None
            and get_is_capture_mode()
            and not torch.compiler.is_compiling()
            # Paged experts run as an eager break, which must end the segment on the
            # capture stream.
            and not (
                get_exec().moe.enable_paged_experts and is_in_breakable_cuda_graph()
            )
        ):
            final_hidden_states, shared_output = self.forward_normal_dual_stream(
                hidden_states,
                use_fused_gate=use_fused_gate,
                defer_finalize=defer_finalize,
                fused_finalize_gate=fused_finalize_gate,
                gate_shared_output=gate_shared_output,
                fold_shared_gate=fold_shared_gate,
            )
        elif fold_shared_gate:
            shared_output = self._forward_gated_shared_expert(hidden_states)
            final_hidden_states = self._forward_router_experts(
                hidden_states, defer_finalize=True
            )
        else:
            shared_output = self._forward_shared_experts(
                hidden_states,
                apply_gate=not use_fused_gate
                and not defer_finalize
                and not fused_finalize_gate,
            )
            if gate_shared_output and shared_output is not None:
                shared_output = self._gate_shared_output_out_of_place(
                    hidden_states, shared_output
                )
            final_hidden_states = self._forward_router_experts(
                hidden_states, defer_finalize=defer_finalize or fused_finalize_gate
            )

        if qwen38_finalize_gate:
            deferred = final_hidden_states
            if deferred.expert_weights.dtype == torch.bfloat16:
                from sglang.kernels.ops.moe.moe_finalize_gate_add import (
                    moe_finalize_gate_add,
                )

                final_hidden_states = moe_finalize_gate_add(
                    deferred.gemm2_out.view(-1, deferred.gemm2_out.shape[-1]),
                    deferred.expanded_idx_to_permuted_idx,
                    deferred.expert_weights,
                    hidden_states,
                    self.shared_expert_gate.weight.squeeze(),
                    shared_output,
                    deferred.top_k,
                )
                shared_output = None
            else:
                from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                    finalize_flashinfer_trtllm_deferred_output,
                )

                final_hidden_states = finalize_flashinfer_trtllm_deferred_output(
                    deferred, shared_output=None
                )
        elif fused_finalize_gate:
            final_hidden_states = self._apply_fused_finalize_gate(
                hidden_states,
                final_hidden_states,
                shared_output,
                num_tokens,
                use_cuda_finalize=finalize_gated_shared,
            )
            shared_output = None

        if defer_finalize:
            if shared_output is None:
                raise RuntimeError("Qwen deferred finalize requires shared output")
            from sglang.srt.layers.layer_boundary.fusions.moe_finalize import (
                MoeDeferredFinalize,
            )

            return MoeDeferredFinalize.from_flashinfer(
                final_hidden_states,
                gated_shared_output=shared_output,
                m=num_tokens,
                reduce=sum_post_experts_output,
            )

        if shared_output is not None:
            if use_fused_gate:
                fused_gate_sigmoid_mul_add(
                    hidden_states,
                    self.shared_expert_gate.weight.squeeze(),
                    shared_output,
                    final_hidden_states,
                )
            else:
                final_hidden_states += shared_output
        if self.reduce_results:
            final_hidden_states = reduce_moe_output(final_hidden_states)

        return final_hidden_states.view(num_tokens, hidden_dim)


class Qwen2MoeAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        qkv_bias: int = True,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        attn_tp_size = get_parallel().attn_tp_size

        self.total_num_heads = num_heads
        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen2MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        start_layer: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.start_layer = start_layer
        rope_theta, rope_scaling = get_rope_config(config)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        qkv_bias = getattr(config, "qkv_bias", True)
        self.self_attn = Qwen2MoeAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            qkv_bias=qkv_bias,
            prefix=add_prefix("self_attn", prefix),
        )

        self.layer_id = layer_id

        attn, ffn = self.stage_facts(config, layer_id)
        self.is_layer_sparse = ffn.sparse

        if self.is_layer_sparse:
            self.mlp = Qwen2MoeSparseMoeBlock(
                layer_id=layer_id,
                config=config,
                quant_config=quant_config,
                alt_stream=alt_stream,
                prefix=add_prefix("mlp", prefix),
                reduce_results=False,
            )
        else:
            self.mlp = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                reduce_results=False,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )

    @staticmethod
    def stage_facts(config: PretrainedConfig, layer_id: int):
        """The stages a Qwen2-MoE layer declares, from the config alone: the
        model's shared declaration function, which the layer declares with
        too (see make_layers)."""
        # Qwen2MoE all layers are sparse and have no nextn now
        is_layer_sparse = True
        is_next_layer_sparse = True
        return (
            declare_attn(),
            declare_ffn(
                sparse=is_layer_sparse,
                next_layer_sparse=is_next_layer_sparse,
            ),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        captured_last_layer_outputs: Optional[AuxHiddenStateAccumulator] = None,
        **kwargs,
    ) -> torch.Tensor:

        hidden_states = self.attn_boundary.prepare(
            hidden_states,
            forward_batch,
            capture_gathered=captured_last_layer_outputs,
            **kwargs,
        )

        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)

        hidden_states = self.mlp(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.finish(hidden_states, forward_batch)

        return hidden_states


class Qwen2MoeModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen2MoeDecoderLayer,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.pp_group = get_parallel().pp_group

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                use_attn_tp_group=is_dp_attention_enabled(),
                quant_config=quant_config,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Use the provided decoder layer type or default to Qwen2MoeDecoderLayer
        decoder_layer_type = decoder_layer_type or Qwen2MoeDecoderLayer
        pp_start_layer, _ = get_pp_indices(
            config.num_hidden_layers,
            self.pp_group.rank_in_group,
            self.pp_group.world_size,
        )
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: decoder_layer_type(
                layer_id=idx,
                start_layer=pp_start_layer,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=alt_stream,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=lambda idx: decoder_layer_type.stage_facts(config, idx),
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        # For EAGLE3 support
        self.layers_to_capture = []

    def set_eagle3_layers_to_capture(self, layers_to_capture: List[int]):
        self.layers_to_capture = layers_to_capture
        for layer_id in self.layers_to_capture:
            setattr(self.layers[layer_id], "_is_layer_to_capture", True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        aux_hidden_states = AuxHiddenStateList()
        if forward_batch.can_run_tbo:
            hidden_states = model_forward_stages(
                layers=self.layers,
                enable_tbo=True,
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
            )
        else:
            for i in range(self.start_layer, self.end_layer):
                ctx = (
                    nullcontext()
                    if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                    else get_global_expert_distribution_recorder().with_current_layer(i)
                )
                with ctx:
                    layer = self.layers[i]
                    hidden_states = layer(
                        positions,
                        hidden_states,
                        forward_batch,
                        captured_last_layer_outputs=aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None,
                    )

        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        else:
            hidden_states = residual_batch.final_norm(
                hidden_states, forward_batch, self.norm, skip_empty=True
            )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


class Qwen2MoeForCausalLM(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.config = config
        self.quant_config = quant_config
        alt_stream = get_stream("alt") if _is_cuda else None
        self.model = Qwen2MoeModel(
            config,
            quant_config,
            prefix=add_prefix("model", prefix),
            alt_stream=alt_stream,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        # For EAGLE3 support
        self.capture_aux_hidden_states = False

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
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

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if name not in params_dict:
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        self.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            self.model.set_eagle3_layers_to_capture(
                [
                    2,
                    num_layers // 2,
                    num_layers - 3,
                ]
            )  # Specific layers for EAGLE3 support
        else:
            self.model.set_eagle3_layers_to_capture([val + 1 for val in layer_ids])

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        current_platform.empty_cache()
        current_platform.synchronize()


EntryClass = Qwen2MoeForCausalLM
