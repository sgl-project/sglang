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
from sglang.kernels.ops.extend_fastpath import MOE_ENABLED as _Q38C_EXTEND_PATH


import functools
import logging
import os
from contextlib import nullcontext
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.elementwise.elementwise import (
    fused_gate_sigmoid_mul,
    fused_gate_sigmoid_mul_add,
    fused_moe_finalize_gate_sigmoid_mul_add,
)
from sglang.srt.batch_overlap.two_batch_overlap import model_forward_stages
from sglang.srt.distributed import (
    get_pp_indices,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateAccumulator,
    AuxHiddenStateList,
)
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
    is_sm103_tep,
    is_sm107_tep,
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
    LinearParallelGroup,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import get_moe_a2a_backend, reduce_moe_output
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.moe_runner import q38_fused_routing
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKOutputChecker
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    filter_moe_weight_param_global_expert,
    is_deepep_class_backend,
    sum_post_experts_output,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization import sm107_shared_expert_act
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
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
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_stream,
)
from sglang.srt.utils import (
    add_prefix,
    cpu_has_amx_support,
    get_bool_env_var,
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    make_pp_layers,
    use_intel_amx_backend,
)
from sglang.srt.utils.hf_transformers_utils import get_rope_config

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_cpu = is_cpu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_hip = is_hip()
_is_npu = is_npu()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
# Low-batch glue of NVFP4 TRT-LLM experts with a gated shared expert, in
# captured graphs: quantize the routed input beside the router GEMV, and fuse
# the TRT-LLM finalize with the gated shared-expert add. Both are bit-identical
# to the separate kernels; these are kill switches.
_NVFP4_PREQUANT_OVERLAP = get_bool_env_var(
    "SGLANG_QWEN_MOE_NVFP4_PREQUANT_OVERLAP", "true"
)
_FUSED_FINALIZE_GATE = get_bool_env_var("SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE", "true")
# Keep the default cap unless explicitly raised for a high-throughput point.
_FUSED_FINALIZE_GATE_MAX_TOKENS = envs.SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS.get()
if _FUSED_FINALIZE_GATE_MAX_TOKENS < 1:
    raise ValueError(
        "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS must be a positive "
        f"integer, got {_FUSED_FINALIZE_GATE_MAX_TOKENS}"
    )
# Extend-size counterpart: at prefill sizes run the NVFP4 TRT-LLM experts with
# do_finalize=False and finalize together with the gated shared-expert add in
# one gather-reduce kernel (TRT-LLM's finalizeKernelVecLoad keeps only two
# 16 B gathers in flight per thread at top-k 10). Graphs and eager both; the
# token floor keeps decode / verify CUDA graphs on their existing path.
_EXTEND_FUSED_FINALIZE_GATE_DISABLE = get_bool_env_var(
    "SGLANG_X_MOE_EXTEND_FUSED_FINALIZE_DISABLE", "false"
)
_EXTEND_FUSED_FINALIZE_GATE_MIN_TOKENS = int(
    os.environ.get("SGLANG_X_MOE_EXTEND_FUSED_FINALIZE_MIN_TOKENS", "1024")
)
# Register cap (maxnreg) for the extend-size launch; 0 = compiler default.
_EXTEND_FUSED_FINALIZE_GATE_MAXNREG = int(
    os.environ.get("SGLANG_X_MOE_EXTEND_FUSED_FINALIZE_MAXNREG", "64")
)


# SGLANG_QWEN_MOE_SHARED_NO_CLONE (default off): the dual-stream shared expert reads
# hidden_states itself instead of a defensive clone. The clone guards an in-place routed
# runner (fused_moe's inplace=True writes the routed output over hidden_states on the side
# stream while the shared expert reads it). FlashInfer TRT-LLM sets inplace=False; the side
# stream's router, quant and experts and the shared expert only read hidden_states, and the
# caller's next write comes after the join. Same input bytes, same kernels: bitwise.
_SHARED_NO_CLONE = get_bool_env_var("SGLANG_QWEN_MOE_SHARED_NO_CLONE", "false")
_SHARED_NO_CLONE_LOGGED = [False]


def _extend_fused_finalize_gate(num_tokens: int) -> bool:
    """Whether an extend-size MoE finalizes together with the gated shared add.

    Same kernel as the low-batch fused finalize: bit-identical to TRT-LLM's
    finalizeKernelVecLoad followed by fused_gate_sigmoid_mul_add (the routed
    sum is the same slot-order FP32 FMA chain rounded once to BF16, and the
    gate reduction uses the stock gate kernel's layout at >= 1024 rows)."""
    return (
        not _EXTEND_FUSED_FINALIZE_GATE_DISABLE
        and num_tokens >= _EXTEND_FUSED_FINALIZE_GATE_MIN_TOKENS
    )


def _q38_fused_routing_quantizes(
    num_tokens: int, use_fused_gate: bool, has_shared_expert: bool
) -> bool:
    """The fused finalize below runs deferred, where the fused decode routing
    (moe_runner/q38_fused_routing.py) quantizes the routed input itself."""
    return (
        use_fused_gate
        and has_shared_expert
        and _FUSED_FINALIZE_GATE
        and num_tokens <= _FUSED_FINALIZE_GATE_MAX_TOKENS
        and q38_fused_routing.wants(num_tokens)
    )


def _fused_finalize_max_registers(num_tokens: int) -> int:
    if not _extend_fused_finalize_gate(num_tokens):
        return 0
    _log_extend_finalize_once(num_tokens, "captured")
    return _EXTEND_FUSED_FINALIZE_GATE_MAXNREG


# Paths ("captured", "eager") whose extend-size fused finalize has logged its first use.
_EXTEND_FINALIZE_LOGGED: set = set()


def _log_extend_finalize_once(num_tokens: int, path: str) -> None:
    if path in _EXTEND_FINALIZE_LOGGED:
        return
    _EXTEND_FINALIZE_LOGGED.add(path)
    logger.info(
        "MoE extend fused finalize engaged (%s): tokens=%d min_tokens=%d maxnreg=%d",
        path, num_tokens, _EXTEND_FUSED_FINALIZE_GATE_MIN_TOKENS,
        _EXTEND_FUSED_FINALIZE_GATE_MAXNREG,
    )


@functools.lru_cache(maxsize=1)
def _log_fused_finalize_once() -> None:
    logger.debug(
        "Qwen MoE fused finalize + shared-expert gate above 64 tokens (max_tokens=%d)",
        _FUSED_FINALIZE_GATE_MAX_TOKENS,
    )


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


_SHARED_EXPERT_FIRST = os.environ.get("SGLANG_Q38_SHARED_EXPERT_FIRST", "0") == "1"
# MOEC2: shared-expert act_and_mul + down in one PDL kernel at 1-16 rows (q38_shared_down).
_Q38_SHARED_DOWN = os.environ.get("SGLANG_Q38_SHARED_DOWN_ACT", "0") == "1"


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
        exclude_layers = getattr(quant_config, "exclude_layers", None)
        if exclude_layers is None:
            exclude_layers = getattr(quant_config, "ignored_layers", [])

        # Other backends than quark do not exclude the shared expert here, so they
        # intentionally fall through and remain fusable
        can_fuse_fn = getattr(quant_config, "can_fuse_shared_expert", None)
        if can_fuse_fn is not None:
            if not can_fuse_fn():
                return False

    return True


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
    ) -> None:
        super().__init__()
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

    def _silu_fp4_quant_fused(self, gate_up: torch.Tensor) -> tuple:
        from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize

        if self._down_input_scale_inv_1d is None:
            self._down_input_scale_inv_1d = self.down_proj.input_scale_inv.reshape(1)
        num_tokens = gate_up.shape[0]
        masked_m = self._masked_m_cache.get(num_tokens)
        if masked_m is None:
            masked_m = torch.tensor(
                [num_tokens], dtype=torch.int32, device=gate_up.device
            )
            self._masked_m_cache[num_tokens] = masked_m
        y_fp4, y_sf = silu_and_mul_scaled_nvfp4_experts_quantize(
            gate_up.unsqueeze(0),
            masked_m,
            self._down_input_scale_inv_1d,
        )
        # [M, K/2, 1] -> [M, K/2]; scale: expert-grouped 6-D swizzle
        # (32, 4, m_blocks, 4, K/64, 1) -> the dense swizzled layout
        # fp4_gemm expects (verified bit-exact vs fp4_quantize up to FP4
        # rounding ties for M in 64..8192).
        y_fp4 = y_fp4.squeeze(-1).view(torch.uint8)
        m_padded = y_sf.shape[2] * y_sf.shape[0] * y_sf.shape[3]  # m_blocks*32*4
        y_sf = y_sf.view(torch.uint8).permute(2, 4, 0, 1, 3, 5).reshape(m_padded, -1)
        return y_fp4, y_sf

    def forward(
        self,
        x,
    ):
        if sm107_shared_expert_act.is_enabled():
            act = sm107_shared_expert_act.fused_act(self, x)
            if act is not None:
                x, _ = self.down_proj(act)
                return x
        if _Q38_SHARED_DOWN:
            from sglang.kernels.ops.moe.q38_shared_down import forward_mlp

            out = forward_mlp(self, x)
            if out is not None:
                return out
        gate_up, _ = self.gate_up_proj(x)
        if self._enable_silu_fp4_quant_fusion and not isinstance(gate_up, tuple):
            x, _ = self.down_proj(self._silu_fp4_quant_fused(gate_up))
            return x
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


def _decode_front_wants(hidden_states, gate_weight, experts) -> bool:
    # GB300 TEP decode: the router GEMM runs inside the one-launch MoE decode front.
    from sglang.srt.layers.moe.moe_runner import decode_front

    return decode_front.wants(hidden_states, gate_weight, experts)


class Qwen2MoeSparseMoeBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        prefix: str = "",
        is_nextn: bool = False,
        support_shared_expert_fusion: bool = False,
        enable_cuda_shared_expert_fusion: bool = False,
        reduce_results: bool = True,
    ):
        super().__init__()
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
        self.num_fused_shared_experts = 0

        self.enable_shared_expert_fusion = False  # default to False
        if support_shared_expert_fusion and (
            _use_aiter or (_is_cuda and enable_cuda_shared_expert_fusion)
        ):
            self.enable_shared_expert_fusion = (
                self.num_shared_experts > 0
                and can_fuse_shared_expert(config, quant_config)
            )
        if (
            self.enable_shared_expert_fusion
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
            self.enable_shared_expert_fusion = False

        if self.enable_shared_expert_fusion:
            self.num_fused_shared_experts = self.num_shared_experts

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
        experts_quant_config = quant_config
        # Rubin TEP: the Qwen4 MTP draft's FP8 block-scale experts return the unfinalized triple, so the
        # draft's decode MoE runs the fused finalize + shared gate + TP all-reduce (qwen4_decode_moe).
        self._q38_d6 = (
            is_nextn
            and config.model_type == "qwen4_exp_text"
            and is_sm107_tep()
        )
        if (
            is_nextn
            and quant_config is None
            and envs.SGLANG_PERFLP_DRAFT_MOE_NVFP4.get()
        ):
            # PERF-LP: only the BF16 draft's routed experts go NVFP4 (TRT-LLM's MTP_MOE_QUANT=nvfp4).
            from sglang.srt.layers.quantization.perflp_draft_nvfp4 import (
                PerfLpDraftNvFp4Config,
            )

            experts_quant_config = PerfLpDraftNvFp4Config()
        self.experts = get_moe_impl_class(experts_quant_config)(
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
            quant_config=experts_quant_config,
            prefix=add_prefix("experts", prefix),
            routing_method_type=RoutingMethodType.RenormalizeNaive,
            num_fused_shared_experts=self.num_fused_shared_experts,
            inplace=not _needs_hidden_after_experts,
            enable_qwen35_fp8_deferred_finalize=(
                config.model_type == "qwen3_5_moe_text" and uses_cutedsl_ar_fusion()
            )
            or self._q38_d6
            # SGLANG_Q38_DRAFT_FP8_DFIN (MOED4 F7): on DEP decode the draft's FP8 experts hand their
            # finalize to the fused DP reduce-scatter (qwen4_exp stages it when fin_rows_ok).
            or (
                is_nextn
                and config.model_type == "qwen4_exp_text"
                and os.environ.get("SGLANG_Q38_DRAFT_FP8_DFIN", "0") == "1"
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
        self._mrg = os.environ.get("SGLANG_Q38_MERGE_ROUTER_GATEUP", "0") == "1"
        self._mrg_built = False
        self._mrg_logits = None
        self._mrg_gu = None
        self._q38_router_hybrid = envs.SGLANG_Q38_ROUTER_NATIVE_REDUCE.get()
        if envs.SGLANG_Q38_ROUTER_HYBRID.get():
            raise ValueError("Use isolated native-reduce switch in this source")
        self._q38_router_hybrid_splits = {}
        if self._q38_router_hybrid and envs.SGLANG_Q38_ROUTER_FRONT.get():
            raise ValueError("Choose original Q38 router or isolated hybrid, not both")
        self._q38_router_front = (
            (envs.SGLANG_Q38_ROUTER_FRONT.get() or self._q38_router_hybrid)
            and config.model_type == "qwen4_exp_text"
            and not is_nextn
        )
        if self._q38_router_front:
            from sglang.srt.layers.moe.utils import get_moe_runner_backend
            from sglang.srt.layers.quantization.modelopt_quant import (
                ModelOptNvFp4FusedMoEMethod,
            )

            if not (
                _is_cuda
                and torch.cuda.get_device_capability() in ((10, 3), (10, 7))
                and self.tp_size == 1
                and get_parallel().moe_ep_size == 1
                and get_moe_a2a_backend().is_none()
                and get_moe_runner_backend().is_flashinfer_trtllm()
                and config.hidden_size == 2560
                and config.num_experts == 512
                and not self.enable_shared_expert_fusion
                and isinstance(self.experts.quant_method, ModelOptNvFp4FusedMoEMethod)
                and not self.experts.quant_method.quant_config.use_per_token_activation
            ):
                raise ValueError(
                    "Q38 router front requires native FN NVFP4, SM103/SM107, TP1/EP1, "
                    "TRTLLM and separate shared experts"
                )
            if self._q38_router_hybrid:
                from sglang.kernels.ops.moe.q38_router_native_policy import select_ksplit
                from sglang.srt.layers.quantization import unquant
                from sglang.kernels.ops.moe.q38_router_native_reduce import verify_installed_source

                verify_installed_source()

                self._q38_router_hybrid_splits = {
                    rows: split
                    for rows in (4, 8, 16)
                    if (split := select_ksplit(unquant, (rows, 512, 2560))) is not None
                }
            logger.info(
                "Q38 native-reduce target layer %s; enabled=%s, dispatch=%s",
                layer_id, self._q38_router_hybrid, self._q38_router_hybrid_splits,
            )
        self._use_mega_moe = get_moe_a2a_backend().is_megamoe()
        self._q38c_router_fused = (
            os.getenv("SGLANG_Q38C_ROUTER_FUSED", "0") == "1" and not is_nextn
        )
        if self._q38c_router_fused:
            from sglang.kernels.ops.moe.q38_router_fused import initialize

            if not _is_cuda or not get_moe_a2a_backend().is_none():
                raise ValueError("Q38C fused router requires CUDA and native MoE dispatch")
            initialize(self, config)
        self._mega_top_k = config.num_experts_per_tok + self.num_fused_shared_experts
        self._mega_intermediate_size = config.moe_intermediate_size
        self._mega_hidden_size = config.hidden_size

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
        # == num_fused_shared_experts when not is_deepep_class_backend()). Every
        # rank therefore computes the same full shared output, and the
        # post-experts all_reduce sums it ep_size times. Pre-scale the per-token
        # routing weight by 1/ep_size to cancel this, mirroring DeepSeek-V2's
        # fused_shared_experts_scaling_factor pattern.
        scale = 1.0
        moe_ep_size = get_parallel().moe_ep_size
        if moe_ep_size > 1 and not is_deepep_class_backend():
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
        if moe_ep_size > 1 and not is_deepep_class_backend():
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

    def _mrg_try(self, hidden_states: torch.Tensor) -> bool:
        if self.shared_expert is None:
            return False
        g, gu = self.gate.weight, self.shared_expert.gate_up_proj.weight
        if (
            self.tp_size != 1
            or hidden_states.dtype != torch.bfloat16
            or g.dtype != torch.bfloat16
            or gu.dtype != torch.bfloat16
            or tuple(g.shape) != (512, 2560)
            or tuple(gu.shape) != (1280, 2560)
        ):
            return False
        if not self._mrg_built:
            if torch.cuda.is_current_stream_capturing():
                return False
            w = torch.cat([g.data, gu.data])
            self.gate.weight.data = w[:512]
            self.shared_expert.gate_up_proj.weight.data = w[512:]
            self._mrg_w = w
            self._mrg_built = True
            logger.info("SGLANG_Q38_MERGE_ROUTER_GATEUP engaged layer=%s rows=%d", getattr(self, "layer_id", "?"), hidden_states.shape[0])
        return True

    def _forward_shared_experts(
        self, hidden_states: torch.Tensor, apply_gate: bool = True, fold_gate_x=None
    ):
        shared_output = None
        if fold_gate_x is not None:  # BF16_COMBINE=2: sigmoid(x . w_gate) folded into the SwiGLU (gated output)
            from sglang.srt.layers.moe.moe_runner.nvfp4_cute_prefill_trtllm import gated_silu_mul

            if self._mrg_gu is not None:
                gu, self._mrg_gu = self._mrg_gu.contiguous(), None
            else:
                gu, _ = self.shared_expert.gate_up_proj(hidden_states)
            shared_output, _ = self.shared_expert.down_proj(
                gated_silu_mul(gu, fold_gate_x.contiguous(), self.shared_expert_gate.weight.squeeze(0))
            )
            return shared_output
        if self.shared_expert is not None:
            if self._mrg_gu is not None:
                # Strided slice of the merged router+gate_up GEMM; act needs contiguous.
                gu, self._mrg_gu = self._mrg_gu.contiguous(), None
                shared_output, _ = self.shared_expert.down_proj(
                    self.shared_expert.act_fn(gu)
                )
            else:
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
                    from sgl_kernel_npu.activation.fused_sigmoid_mul import (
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

    def _uses_nvfp4_trtllm_glue(self) -> bool:
        """Fused glue on the FN TP1/EP1 unpadded per-tensor NVFP4 path."""
        eligible = self.__dict__.get("_nvfp4_trtllm_glue")
        if eligible is None:
            from sglang.srt.layers.quantization.modelopt_quant import (
                ModelOptNvFp4FusedMoEMethod,
            )

            experts = self.experts
            backend = getattr(experts, "runner_backend", None)
            eligible = bool(
                _is_cuda
                and self.tp_size == 1
                and self.gate.weight.shape == (512, 2560)
                and experts.top_k == 10
                and get_parallel().moe_ep_size == 1
                and not _SGLANG_EXPERIMENTAL_LORA_OPTI
                and get_moe_a2a_backend().is_none()
                and type(experts) is FusedMoE
                and isinstance(experts.quant_method, ModelOptNvFp4FusedMoEMethod)
                and backend is not None
                and backend.is_flashinfer_trtllm()
                and not experts.quant_method.quant_config.use_per_token_activation
                and getattr(experts, "trtllm_padded_hidden_size", None) is None
                and not getattr(experts, "_mega_moe_nvfp4", False)
                and getattr(experts, "w13_input_scale_quant", None) is not None
                and not self.enable_shared_expert_fusion
            )
            self._nvfp4_trtllm_glue = eligible
        return eligible

    def _forward_router_experts(
        self,
        hidden_states: torch.Tensor,
        *,
        defer_finalize: bool = False,
        precomputed_router=None,
        pre_quant_input=None,
        fused_finalize: bool = False,
    ):
        if _use_aiter and self.enable_shared_expert_fusion and not defer_finalize:
            from sglang.kernels.ops.moe.smallm_router_gfx950 import qwen_moe_topk_output

            if (topk_output := qwen_moe_topk_output(self, hidden_states)) is not None:
                return self.experts(hidden_states, topk_output)
        # Keep the BF16 input and the existing FN router's prequantized tuple.
        if precomputed_router is not None:
            router_logits, pre_quant_input = precomputed_router
        elif (
            self._q38_router_front
            and (
                hidden_states.shape[0] in self._q38_router_hybrid_splits
                if self._q38_router_hybrid
                else 1 <= hidden_states.shape[0] <= 16
            )
            and not torch.compiler.is_compiling()
            and not is_in_tc_piecewise_cuda_graph()
        ):
            from sglang.kernels.ops.moe.q38_router_front import (
                Nvfp4RouterInput,
            )

            from sglang.kernels.ops.moe.q38_router_native_reduce import router_gemm_quant

            if self.experts.trtllm_padded_hidden_size is not None:
                raise ValueError("Q38 router front requires unpadded H2560 expert weights")
            router_logits, packed, scales = router_gemm_quant(
                hidden_states,
                self.gate.weight,
                self.experts.w13_input_scale_quant.reshape(1),
                ksplit=self._q38_router_hybrid_splits.get(hidden_states.shape[0], 2),
            )
            pre_quant_input = Nvfp4RouterInput(packed, scales)
        elif self._mrg_logits is not None:
            router_logits, self._mrg_logits = self._mrg_logits, None
        elif defer_finalize and is_sm103_tep() and _decode_front_wants(
            hidden_states, self.gate.weight, self.experts
        ):
            from sglang.srt.layers.moe.moe_runner import decode_front

            router_logits = decode_front.defer_router(hidden_states, self.gate.weight)
        else:
            router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        if fused_finalize and TopKOutputChecker.format_is_bypassed(topk_output):
            return self.experts.forward_deferred_finalize(
                hidden_states, topk_output, pre_quant_input=pre_quant_input
            )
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
            if pre_quant_input is None:
                return self.experts.forward_deferred_finalize(hidden_states, topk_output)
            return self.experts.forward_deferred_finalize(
                hidden_states, topk_output, pre_quant_input=pre_quant_input
            )
        if self.enable_shared_expert_fusion and TopKOutputChecker.format_is_standard(
            topk_output
        ):
            topk_output = self._append_shared_to_topk_output(topk_output, hidden_states)
        if pre_quant_input is None:
            return self.experts(hidden_states, topk_output)
        return self.experts(hidden_states, topk_output, pre_quant_input=pre_quant_input)

    def _shared_expert_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The dual-stream shared expert's input: hidden_states itself under
        SGLANG_QWEN_MOE_SHARED_NO_CLONE when the routed runner never writes its
        input in place (moe_runner_config.inplace is False), else the stock clone."""
        if (
            _SHARED_NO_CLONE
            and isinstance(self.experts, FusedMoE)
            and not self.experts.moe_runner_config.inplace
        ):
            if not _SHARED_NO_CLONE_LOGGED[0]:
                _SHARED_NO_CLONE_LOGGED[0] = True
                logger.info(
                    "Qwen MoE shared expert reads hidden_states without a clone "
                    "(SGLANG_QWEN_MOE_SHARED_NO_CLONE; routed runner inplace=False, rows=%d)",
                    hidden_states.shape[0],
                )
            return hidden_states
        return hidden_states.clone()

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

    def _q38_bf16_combine_mode(self, hidden_states, fused_finalize, ordered_finalize_sink) -> str:
        """SGLANG_Q38_MOE_PREFILL_BF16_COMBINE (ROOFP M1, Q11) for this call: "", "1" or "2" (see the runner)."""
        if not (
            fused_finalize
            and ordered_finalize_sink is None
            and self.tp_size == 1
            and self.shared_expert is not None
            and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        ):
            return ""
        from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill_trtllm as ncpt

        mode = ncpt.bf16_combine_wanted(hidden_states.shape[0])
        if mode == "2" and (
            self.shared_expert._enable_silu_fp4_quant_fusion or not hasattr(self.shared_expert, "gate_up_proj")
        ):
            mode = "1"
        return mode

    def _q38_arm_bf16_combine(self, mode, hidden_states, shared_output, stream):
        """The gated shared output (mode 1: an init pass here; mode 2: already gated) becomes the routed GEMM2's
        BF16 reduce target, handed over with an event on the shared stream."""
        if not mode:
            return
        from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill_trtllm as ncpt

        out = shared_output
        if mode == "1":
            out = fused_gate_sigmoid_mul(hidden_states, self.shared_expert_gate.weight.squeeze(0), shared_output)
        ready = torch.cuda.Event()
        ready.record(stream)
        ncpt.arm_bf16_combine(out, ready)

    @staticmethod
    def _q38_bf16_combined() -> bool:
        from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill_trtllm as ncpt

        return ncpt.disarm_bf16_combine()

    # Import-time selection keeps the disabled entry and launch body stock.
    if _Q38C_EXTEND_PATH:
        def forward_normal_dual_stream(
            self,
            hidden_states: torch.Tensor,
            use_fused_gate: bool = False,
            defer_finalize: bool = False,
            precomputed_router=None,
            ordered_finalize_sink=None,
        ) -> torch.Tensor:
            current_stream = torch.cuda.current_stream()

            if defer_finalize:
                # Keep routed FC2 on the current stream as finalize's PDL dependency;
                # the shared branch reads the same input and writes a separate output.
                self.alt_stream.wait_stream(current_stream)
                if _SHARED_EXPERT_FIRST:
                    # Capture the shared branch first so the graph starts it beside the router (TRT order).
                    with torch.cuda.stream(self.alt_stream):
                        shared_output = self._forward_shared_experts(
                            hidden_states, apply_gate=False
                        )
                        if shared_output is not None:
                            shared_output = self._gate_shared_output_out_of_place(
                                hidden_states, shared_output
                            )
                router_output = self._forward_router_experts(
                    hidden_states,
                    defer_finalize=True,
                    precomputed_router=precomputed_router,
                )
                if not _SHARED_EXPERT_FIRST:
                    with torch.cuda.stream(self.alt_stream):
                        shared_output = self._forward_shared_experts(
                            hidden_states, apply_gate=False
                        )
                        if shared_output is not None:
                            shared_output = self._gate_shared_output_out_of_place(
                                hidden_states, shared_output
                            )
                current_stream.wait_stream(self.alt_stream)
                return router_output, shared_output

            self.alt_stream.wait_stream(current_stream)
            nvfp4_glue = self.tp_size == 1 and self._uses_nvfp4_trtllm_glue()
            pre_quant = None
            # FN can already produce router logits and FP4 bytes together. Keep it
            # authoritative rather than quantizing the same input a second time.
            fn_router_prequant = precomputed_router is not None or (
                self._q38_router_front
                and (
                    hidden_states.shape[0] in self._q38_router_hybrid_splits
                    if self._q38_router_hybrid
                    else 1 <= hidden_states.shape[0] <= 16
                )
                and not torch.compiler.is_compiling()
                and not is_in_tc_piecewise_cuda_graph()
            )
            if (
                nvfp4_glue
                and _NVFP4_PREQUANT_OVERLAP
                and not fn_router_prequant
                and not _q38_fused_routing_quantizes(
                    hidden_states.shape[0], use_fused_gate, self.shared_expert is not None
                )
            ):
                from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                    quantize_nvfp4_routed_input,
                )

                # On the shared-expert stream, beside the router GEMV rather than
                # after it on the routed stream.
                pre_quant = quantize_nvfp4_routed_input(
                    hidden_states, self.experts.w13_input_scale_quant
                )
            fused_finalize = (
                nvfp4_glue
                and use_fused_gate
                and self.shared_expert is not None
                and (
                    (
                        _FUSED_FINALIZE_GATE
                        and hidden_states.shape[0] <= _FUSED_FINALIZE_GATE_MAX_TOKENS
                    )
                    or _extend_fused_finalize_gate(hidden_states.shape[0])
                )
            )
            bf16_combine = self._q38_bf16_combine_mode(
                hidden_states, fused_finalize, ordered_finalize_sink
            )
            shared_output = (
                self._forward_shared_experts(
                    self._shared_expert_input(hidden_states),
                    apply_gate=not use_fused_gate,
                    fold_gate_x=hidden_states if bf16_combine == "2" else None,
                )
                if self.shared_expert is not None
                else None
            )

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
            self._q38_arm_bf16_combine(bf16_combine, hidden_states, shared_output, current_stream)

            with torch.cuda.stream(self.alt_stream):
                if ordered_finalize_sink is not None:
                    from sglang.kernels.ops.moe.q38_finalize_shared import capture_finalize

                    with capture_finalize(ordered_finalize_sink):
                        router_output = self._forward_router_experts(
                            hidden_states, precomputed_router=precomputed_router
                        )
                elif self.tp_size == 1:
                    router_output = self._forward_router_experts(
                        hidden_states,
                        precomputed_router=precomputed_router,
                        pre_quant_input=pre_quant,
                        fused_finalize=fused_finalize,
                    )
                else:
                    router_output = self._forward_router_experts(
                        hidden_states, precomputed_router=precomputed_router
                    )

            current_stream.wait_stream(self.alt_stream)
            if bf16_combine and self._q38_bf16_combined():
                return router_output, None

            if fused_finalize and not isinstance(router_output, torch.Tensor):
                for tensor in (
                    router_output.gemm2_out,
                    router_output.expert_weights,
                    router_output.expanded_idx_to_permuted_idx,
                ):
                    tensor.record_stream(current_stream)
                # BF16_COMBINE=2 not consumed (another runner ran): shared_output is already gated, so the finalize
                # takes a zero shared term and the gated output is added after.
                folded = bf16_combine == "2"
                final_hidden_states = fused_moe_finalize_gate_sigmoid_mul_add(
                    hidden_states,
                    self.shared_expert_gate.weight.squeeze(0),
                    torch.zeros_like(shared_output) if folded else shared_output,
                    router_output.gemm2_out,
                    router_output.expanded_idx_to_permuted_idx,
                    router_output.expert_weights,
                    max_registers=_fused_finalize_max_registers(hidden_states.shape[0]),
                )
                if folded:
                    final_hidden_states += shared_output
                return final_hidden_states, None

            if staged and unstage_shared_expert_add() is None:
                # The dispatch consumed the staging (add already enqueued); skip the caller's add.
                shared_output = None

            return router_output, shared_output
    else:
        def forward_normal_dual_stream(
            self,
            hidden_states: torch.Tensor,
            use_fused_gate: bool = False,
            defer_finalize: bool = False,
            precomputed_router=None,
            ordered_finalize_sink=None,
        ) -> torch.Tensor:
            current_stream = torch.cuda.current_stream()

            if defer_finalize:
                # Keep routed FC2 on the current stream as finalize's PDL dependency;
                # the shared branch reads the same input and writes a separate output.
                self.alt_stream.wait_stream(current_stream)
                if _SHARED_EXPERT_FIRST:
                    # Capture the shared branch first so the graph starts it beside the router (TRT order).
                    with torch.cuda.stream(self.alt_stream):
                        shared_output = self._forward_shared_experts(
                            hidden_states, apply_gate=False
                        )
                        if shared_output is not None:
                            shared_output = self._gate_shared_output_out_of_place(
                                hidden_states, shared_output
                            )
                router_output = self._forward_router_experts(
                    hidden_states,
                    defer_finalize=True,
                    precomputed_router=precomputed_router,
                )
                if not _SHARED_EXPERT_FIRST:
                    with torch.cuda.stream(self.alt_stream):
                        shared_output = self._forward_shared_experts(
                            hidden_states, apply_gate=False
                        )
                        if shared_output is not None:
                            shared_output = self._gate_shared_output_out_of_place(
                                hidden_states, shared_output
                            )
                current_stream.wait_stream(self.alt_stream)
                return router_output, shared_output

            self.alt_stream.wait_stream(current_stream)
            nvfp4_glue = self.tp_size == 1 and self._uses_nvfp4_trtllm_glue()
            pre_quant = None
            # FN can already produce router logits and FP4 bytes together. Keep it
            # authoritative rather than quantizing the same input a second time.
            fn_router_prequant = precomputed_router is not None or (
                self._q38_router_front
                and (
                    hidden_states.shape[0] in self._q38_router_hybrid_splits
                    if self._q38_router_hybrid
                    else 1 <= hidden_states.shape[0] <= 16
                )
                and not torch.compiler.is_compiling()
                and not is_in_tc_piecewise_cuda_graph()
            )
            if (
                nvfp4_glue
                and _NVFP4_PREQUANT_OVERLAP
                and not fn_router_prequant
                and not _q38_fused_routing_quantizes(
                    hidden_states.shape[0], use_fused_gate, self.shared_expert is not None
                )
            ):
                from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                    quantize_nvfp4_routed_input,
                )

                # On the shared-expert stream, beside the router GEMV rather than
                # after it on the routed stream.
                pre_quant = quantize_nvfp4_routed_input(
                    hidden_states, self.experts.w13_input_scale_quant
                )
            fused_finalize = (
                nvfp4_glue
                and _FUSED_FINALIZE_GATE
                and use_fused_gate
                and self.shared_expert is not None
                and hidden_states.shape[0] <= _FUSED_FINALIZE_GATE_MAX_TOKENS
            )
            bf16_combine = self._q38_bf16_combine_mode(
                hidden_states, fused_finalize, ordered_finalize_sink
            )
            shared_output = (
                self._forward_shared_experts(
                    self._shared_expert_input(hidden_states),
                    apply_gate=not use_fused_gate,
                    fold_gate_x=hidden_states if bf16_combine == "2" else None,
                )
                if self.shared_expert is not None
                else None
            )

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
            self._q38_arm_bf16_combine(bf16_combine, hidden_states, shared_output, current_stream)

            with torch.cuda.stream(self.alt_stream):
                if ordered_finalize_sink is not None:
                    from sglang.kernels.ops.moe.q38_finalize_shared import capture_finalize

                    with capture_finalize(ordered_finalize_sink):
                        router_output = self._forward_router_experts(
                            hidden_states, precomputed_router=precomputed_router
                        )
                elif self.tp_size == 1:
                    router_output = self._forward_router_experts(
                        hidden_states,
                        precomputed_router=precomputed_router,
                        pre_quant_input=pre_quant,
                        fused_finalize=fused_finalize,
                    )
                else:
                    router_output = self._forward_router_experts(
                        hidden_states, precomputed_router=precomputed_router
                    )

            current_stream.wait_stream(self.alt_stream)
            if bf16_combine and self._q38_bf16_combined():
                return router_output, None

            if fused_finalize and not isinstance(router_output, torch.Tensor):
                for tensor in (
                    router_output.gemm2_out,
                    router_output.expert_weights,
                    router_output.expanded_idx_to_permuted_idx,
                ):
                    tensor.record_stream(current_stream)
                # BF16_COMBINE=2 not consumed (another runner ran): shared_output is already gated, so the finalize
                # takes a zero shared term and the gated output is added after.
                folded = bf16_combine == "2"
                final_hidden_states = fused_moe_finalize_gate_sigmoid_mul_add(
                    hidden_states,
                    self.shared_expert_gate.weight.squeeze(0),
                    torch.zeros_like(shared_output) if folded else shared_output,
                    router_output.gemm2_out,
                    router_output.expanded_idx_to_permuted_idx,
                    router_output.expert_weights,
                )
                if folded:
                    final_hidden_states += shared_output
                return final_hidden_states, None

            if staged and unstage_shared_expert_add() is None:
                # The dispatch consumed the staging (add already enqueued); skip the caller's add.
                shared_output = None

            return router_output, shared_output

    # Import-time selection keeps the disabled entry and launch body stock.
    if _Q38C_EXTEND_PATH:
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
                get_moe_a2a_backend().is_deepep()
                or get_moe_a2a_backend().is_deepep_v2()
                or get_moe_a2a_backend().is_mori()
                or get_moe_a2a_backend().is_ascend_fuseep()
            ):
                return self._forward_deepep(hidden_states, forward_batch)

            use_fused_gate = (
                self.shared_expert_gate is not None
                and not use_intel_amx_backend(self.shared_expert_gate)
                and not is_npu()
            )

            ordered_finalize_sink = None
            if (os.environ.get("SGLANG_Q38C_FINALIZE_SHARED", "0") == "1"
                and not defer_finalize and use_fused_gate
                and self.shared_expert is not None
                and hidden_dim == 2560 and 1 <= num_tokens <= 7
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and not _SGLANG_EXPERIMENTAL_LORA_OPTI
                and not self.experts.reduce_results
                and not getattr(self, "_q38_push_shared", False)
                and not torch.compiler.is_compiling()
                and not is_in_tc_piecewise_cuda_graph()):
                ordered_finalize_sink = []

            precomputed_router = None
            if (
                self._q38c_router_fused
                and (num_tokens in (1, 4) or (self._q38c_router_wide and num_tokens in (8, 16)))
                and not torch.compiler.is_compiling()
                and not is_in_tc_piecewise_cuda_graph()
            ):
                from sglang.kernels.ops.moe.q38_router_fused import produce

                # Static router weights may load during the previous main-stream
                # kernel. Keep the real alt-stream event and all shared/gate joins.
                precomputed_router = produce(self, hidden_states)

            if self._mrg and 16 < num_tokens <= 512 and self._mrg_try(hidden_states):
                merged = F.linear(hidden_states, self._mrg_w)
                self._mrg_logits = merged[:, :512]
                self._mrg_gu = merged[:, 512:]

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
                    precomputed_router=precomputed_router,
                    ordered_finalize_sink=ordered_finalize_sink,
                )
            else:
                shared_output = self._forward_shared_experts(
                    hidden_states, apply_gate=not use_fused_gate and not defer_finalize
                )
                if defer_finalize and shared_output is not None:
                    shared_output = self._gate_shared_output_out_of_place(
                        hidden_states, shared_output
                    )
                extend_fused = (
                    ordered_finalize_sink is None
                    and not defer_finalize
                    and use_fused_gate
                    and shared_output is not None
                    and _extend_fused_finalize_gate(hidden_states.shape[0])
                    and not get_exec().moe.enable_paged_experts
                    and self._uses_nvfp4_trtllm_glue()
                )
                if ordered_finalize_sink is not None:
                    from sglang.kernels.ops.moe.q38_finalize_shared import capture_finalize

                    with capture_finalize(ordered_finalize_sink):
                        final_hidden_states = self._forward_router_experts(
                            hidden_states, precomputed_router=precomputed_router
                        )
                else:
                    final_hidden_states = self._forward_router_experts(
                        hidden_states,
                        defer_finalize=defer_finalize,
                        precomputed_router=precomputed_router,
                        fused_finalize=extend_fused,
                    )
                if extend_fused and not isinstance(final_hidden_states, torch.Tensor):
                    _log_extend_finalize_once(hidden_states.shape[0], "eager")
                    final_hidden_states = fused_moe_finalize_gate_sigmoid_mul_add(
                        hidden_states,
                        self.shared_expert_gate.weight.squeeze(0),
                        shared_output,
                        final_hidden_states.gemm2_out,
                        final_hidden_states.expanded_idx_to_permuted_idx,
                        final_hidden_states.expert_weights,
                        max_registers=_EXTEND_FUSED_FINALIZE_GATE_MAXNREG,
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

            if (getattr(self, "_q38_push_shared", False)
                and 1 < num_tokens <= 16 and shared_output is not None
                and use_fused_gate and not self.reduce_results):
                assert self._q38_shared_pending is None
                self._q38_shared_pending = (hidden_states, shared_output)
                return final_hidden_states.view(num_tokens, hidden_dim)

            if shared_output is not None:
                if ordered_finalize_sink:
                    from sglang.kernels.ops.moe.q38_finalize_shared import finalize_shared

                    assert len(ordered_finalize_sink) == 1
                    rows, weights, output = ordered_finalize_sink[0]
                    assert output.data_ptr() == final_hidden_states.data_ptr()
                    # These two buffers were allocated on the producer stream.
                    # Preserve their lifetime through the main-stream consumer.
                    rows.record_stream(torch.cuda.current_stream())
                    weights.record_stream(torch.cuda.current_stream())
                    finalize_shared(hidden_states, self.shared_expert_gate.weight.squeeze(),
                                    shared_output, rows, weights, final_hidden_states,
                                    cols=int(os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_COLS", "256")),
                                    use_pdl=os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_PDL", "1") == "1")
                    if num_tokens not in getattr(self, "_q38_finalize_shared_logged", set()):
                        logging.getLogger(__name__).info(
                            "Q38C_FINALIZE_SHARED_ACTIVE rows=%d cols=%s pdl=%s ordered=10 bf16_boundary=1 real_stream_join=1",
                            num_tokens, os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_COLS", "256"),
                            os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_PDL", "1"))
                        if not hasattr(self, "_q38_finalize_shared_logged"):
                            self._q38_finalize_shared_logged = set()
                        self._q38_finalize_shared_logged.add(num_tokens)
                elif use_fused_gate:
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

            # Debug removed - was causing issues during CUDA graph capture

            return final_hidden_states.view(num_tokens, hidden_dim)
    else:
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
                get_moe_a2a_backend().is_deepep()
                or get_moe_a2a_backend().is_deepep_v2()
                or get_moe_a2a_backend().is_mori()
                or get_moe_a2a_backend().is_ascend_fuseep()
            ):
                return self._forward_deepep(hidden_states, forward_batch)

            use_fused_gate = (
                self.shared_expert_gate is not None
                and not use_intel_amx_backend(self.shared_expert_gate)
                and not is_npu()
            )

            ordered_finalize_sink = None
            if (os.environ.get("SGLANG_Q38C_FINALIZE_SHARED", "0") == "1"
                and not defer_finalize and use_fused_gate
                and self.shared_expert is not None
                and hidden_dim == 2560 and 1 <= num_tokens <= 7
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and not _SGLANG_EXPERIMENTAL_LORA_OPTI
                and not self.experts.reduce_results
                and not getattr(self, "_q38_push_shared", False)
                and not torch.compiler.is_compiling()
                and not is_in_tc_piecewise_cuda_graph()):
                ordered_finalize_sink = []

            precomputed_router = None
            if (
                self._q38c_router_fused
                and (num_tokens in (1, 4) or (self._q38c_router_wide and num_tokens in (8, 16)))
                and not torch.compiler.is_compiling()
                and not is_in_tc_piecewise_cuda_graph()
            ):
                from sglang.kernels.ops.moe.q38_router_fused import produce

                # Static router weights may load during the previous main-stream
                # kernel. Keep the real alt-stream event and all shared/gate joins.
                precomputed_router = produce(self, hidden_states)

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
                    precomputed_router=precomputed_router,
                    ordered_finalize_sink=ordered_finalize_sink,
                )
            else:
                shared_output = self._forward_shared_experts(
                    hidden_states, apply_gate=not use_fused_gate and not defer_finalize
                )
                if defer_finalize and shared_output is not None:
                    shared_output = self._gate_shared_output_out_of_place(
                        hidden_states, shared_output
                    )
                if ordered_finalize_sink is not None:
                    from sglang.kernels.ops.moe.q38_finalize_shared import capture_finalize

                    with capture_finalize(ordered_finalize_sink):
                        final_hidden_states = self._forward_router_experts(
                            hidden_states, precomputed_router=precomputed_router
                        )
                else:
                    final_hidden_states = self._forward_router_experts(
                        hidden_states,
                        defer_finalize=defer_finalize,
                        precomputed_router=precomputed_router,
                    )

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

            if (getattr(self, "_q38_push_shared", False)
                and 1 < num_tokens <= 16 and shared_output is not None
                and use_fused_gate and not self.reduce_results):
                assert self._q38_shared_pending is None
                self._q38_shared_pending = (hidden_states, shared_output)
                return final_hidden_states.view(num_tokens, hidden_dim)

            if shared_output is not None:
                if ordered_finalize_sink:
                    from sglang.kernels.ops.moe.q38_finalize_shared import finalize_shared

                    assert len(ordered_finalize_sink) == 1
                    rows, weights, output = ordered_finalize_sink[0]
                    assert output.data_ptr() == final_hidden_states.data_ptr()
                    # These two buffers were allocated on the producer stream.
                    # Preserve their lifetime through the main-stream consumer.
                    rows.record_stream(torch.cuda.current_stream())
                    weights.record_stream(torch.cuda.current_stream())
                    finalize_shared(hidden_states, self.shared_expert_gate.weight.squeeze(),
                                    shared_output, rows, weights, final_hidden_states,
                                    cols=int(os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_COLS", "256")),
                                    use_pdl=os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_PDL", "1") == "1")
                    if num_tokens not in getattr(self, "_q38_finalize_shared_logged", set()):
                        logging.getLogger(__name__).info(
                            "Q38C_FINALIZE_SHARED_ACTIVE rows=%d cols=%s pdl=%s ordered=10 bf16_boundary=1 real_stream_join=1",
                            num_tokens, os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_COLS", "256"),
                            os.environ.get("SGLANG_Q38C_FINALIZE_SHARED_PDL", "1"))
                        if not hasattr(self, "_q38_finalize_shared_logged"):
                            self._q38_finalize_shared_logged = set()
                        self._q38_finalize_shared_logged.add(num_tokens)
                elif use_fused_gate:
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

            # Debug removed - was causing issues during CUDA graph capture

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
        dual_chunk_attention_config: Optional[dict[str, Any]] = None,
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
            dual_chunk_attention_config=dual_chunk_attention_config,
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
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        self.self_attn = Qwen2MoeAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            dual_chunk_attention_config=dual_chunk_attention_config,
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

    @torch.no_grad()
    def forward_split_prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        split_interval: Tuple[int, int],  # [start, end) 0-based
        input_embeds: torch.Tensor = None,
    ):
        start, end = split_interval
        # embed
        if start == 0:
            residual_batch.start(forward_batch)
            if input_embeds is None:
                forward_batch.hidden_states = self.model.embed_tokens(input_ids)
            else:
                forward_batch.hidden_states = input_embeds

        # decoder layer
        for i in range(start, end):
            with get_global_expert_distribution_recorder().with_current_layer(i):
                layer = self.model.layers[i]
                forward_batch.hidden_states = layer(
                    positions, forward_batch.hidden_states, forward_batch
                )

        if end == self.model.config.num_hidden_layers:
            # norm
            hidden_states = residual_batch.final_norm(
                forward_batch.hidden_states, forward_batch, self.model.norm
            )
            forward_batch.hidden_states = hidden_states
            # logits process
            result = self.logits_processor(
                input_ids, forward_batch.hidden_states, self.lm_head, forward_batch
            )
        else:
            result = None

        return result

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

                    if name in params_dict.keys():
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(f"Parameter {name} not found in params_dict")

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


EntryClass = Qwen2MoeForCausalLM
