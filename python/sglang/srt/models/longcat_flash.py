# Apache License, Version 2.0:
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
#
# MIT License:
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import concurrent.futures
import logging
import re
from contextlib import nullcontext
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.bf16_fp32 import (
    linear_bf16_fp32,
    mark_hpc_bf16xfp32_gemm_enabled,
)
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.configs.longcat_flash import LongcatFlashConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.dp_attention import (
    get_is_extend_in_batch,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.ops import move_rows
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    NORM_QUANT_READOUT,
    NORM_READOUT,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE, get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import (
    filter_moe_weight_param_global_expert,
    get_moe_a2a_backend,
)
from sglang.srt.layers.n_gram_embedding import NgramEmbedding
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8_utils import (
    block_quant_dequant,
    block_quant_to_tensor_quant,
    channel_quant_to_tensor_quant,
    normalize_e4m3fn_to_e4m3fnuz,
    requant_weight_ue8m0_inplace,
)
from sglang.srt.layers.quantization.int8_utils import (
    block_dequant as int8_block_dequant,
)
from sglang.srt.layers.utils.common import add_prefix, bind_or_assign
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.model_loader.utils import (
    maybe_executor_submit,
    should_async_load,
    should_deepgemm_weight_requant_ue8m0,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_stream,
)
from sglang.srt.utils import (
    BumpAllocator,
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    is_xpu,
)

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_npu = is_npu()
_is_xpu = is_xpu()
_is_fp8_fnuz = is_fp8_fnuz()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()

if _is_npu:
    from sgl_kernel_npu.operators.moe import (
        zero_experts_compute_identity as zero_experts_compute_triton,
    )
else:
    from sglang.kernels.ops.moe.ep_moe_kernels import zero_experts_compute_triton

if _is_cuda:
    from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize
elif _is_cpu and _is_cpu_amx_available:
    pass
elif _is_hip:
    from sglang.kernels.ops.quantization.awq_triton import (
        awq_dequantize_triton as awq_dequantize,
    )
else:
    pass

logger = logging.getLogger(__name__)

# Minimum m (num_tokens) from which the JIT bf16xfp32 router GEMM beats
# cublas, benchmarked per router shape (hidden_size, n_routed_experts) on H200.
_LONGCAT_FLASH_ROUTER_HPC_GEMM_MIN_M = {
    # LongCat-Flash-Chat-FP8: 6144 hidden size, 512 routed experts + 256 zero experts.
    (6144, 768): 64,
    # LongCat-Flash-Lite-FP8: 3072 hidden size, 256 routed experts + 128 zero experts.
    (3072, 384): 128,
}


class LongcatFlashMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = False,
        prefix: str = "",
        npu_prepack_weights: bool = False,
        npu_down_proj_nz: bool = False,
    ) -> None:
        super().__init__()
        parallel_group = (
            "replicated" if _is_npu and get_parallel().moe_dense_tp_size == 1 else None
        )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            parallel_group=parallel_group,
            prefix=add_prefix("down_proj", prefix),
        )
        if _is_npu and npu_prepack_weights:
            self.gate_up_proj.npu_mxfp8_weight_layout = "nz"
            self.down_proj.npu_mxfp8_weight_layout = "nz" if npu_down_proj_nz else "nd"
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x, *, fuse_swiglu_mxfp8: bool = False):
        gate_up, _ = self.gate_up_proj(x)
        if fuse_swiglu_mxfp8 and gate_up.shape[0] > 0:
            x = torch.ops.npu.npu_swiglu_mx_quant(
                gate_up, activate_left=True, dst_type=24
            )
        else:
            x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class LongcatFlashRouter(nn.Module):
    def __init__(
        self,
        config,
        zero_expert_num=0,
        rounter_params_dtype=torch.float32,
        prefix: str = "",
    ):
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.n_routed_experts = self.n_routed_experts + zero_expert_num
        self.rounter_params_dtype = rounter_params_dtype
        self.classifier = ReplicatedLinear(
            config.hidden_size,
            self.n_routed_experts,
            bias=config.router_bias,
            params_dtype=rounter_params_dtype,
            quant_config=None,
            prefix=add_prefix("classifier", prefix),
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros((self.n_routed_experts), dtype=rounter_params_dtype)
        )
        self.hpc_kernel_min_m = _LONGCAT_FLASH_ROUTER_HPC_GEMM_MIN_M.get(
            (config.hidden_size, self.n_routed_experts)
        )
        if (
            self.hpc_kernel_min_m is not None
            and self.rounter_params_dtype == torch.float32
            and self.classifier.bias is None
        ):
            mark_hpc_bf16xfp32_gemm_enabled()

    def forward(self, hidden_states):
        if (
            self.hpc_kernel_min_m is not None
            and self.rounter_params_dtype == torch.float32
            and self.classifier.bias is None
        ):
            return linear_bf16_fp32(
                hidden_states,
                self.classifier.weight,
                hpc_kernel_min_m=self.hpc_kernel_min_m,
            )
        logits, _ = self.classifier(hidden_states.to(self.rounter_params_dtype))
        return logits


class LongcatFlashMoE(nn.Module):
    def __init__(
        self,
        config: LongcatFlashConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.config = config
        self.layer_id = layer_id
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_experts = config.n_routed_experts
        self.top_k = config.moe_topk
        self.zero_expert_num = config.zero_expert_num
        self.zero_expert_type = config.zero_expert_type
        if (
            self.zero_expert_num > 0
            and get_exec().moe.ep_dispatch_algorithm is not None
        ):
            raise ValueError(
                "LongCat zero experts do not support expert placement remapping. "
                "Disable EPLB, redundant experts, custom expert placement, and "
                "--ep-dispatch-algorithm for this model."
            )

        if config.rounter_params_dtype == "float32":
            self.rounter_params_dtype = torch.float32
        else:
            self.rounter_params_dtype = torch.bfloat16

        self.tp_size = get_parallel().tp_size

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

        self.router = LongcatFlashRouter(
            config=self.config,
            zero_expert_num=self.zero_expert_num,
            rounter_params_dtype=self.rounter_params_dtype,
            prefix=add_prefix("router", prefix),
        )

        self.topk = TopK(
            top_k=self.top_k,
            renormalize=False,
            use_grouped_topk=False,
            correction_bias=self.router.e_score_correction_bias.data,
            layer_id=layer_id,
        )
        self.topk.forward = self.topk.forward_native

        self.experts = get_moe_impl_class(quant_config)(
            num_experts=self.num_experts,
            top_k=self.top_k,
            layer_id=self.layer_id,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
        )
        self.topk.bind_runner_backend(self.experts.runner_backend)
        self.use_mc2_copy_experts = (
            _is_npu
            and self.zero_expert_type == "identity"
            and self.zero_expert_num > 0
            and self.moe_a2a_backend.is_ascend_ops()
        )
        if self.use_mc2_copy_experts:
            self.experts.dispatcher.enable_mc2_copy_experts(self.zero_expert_num)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]]:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        zero_expert_result = None

        # router_logits: (num_tokens, n_experts)
        router_logits = self.router(hidden_states)
        topk_weights, topk_idx, _ = self.topk(
            hidden_states,
            router_logits,
        )
        if _is_npu:
            topk_weights = topk_weights * self.routed_scaling_factor
        # MC2 combine consumes the original identity IDs and weights. Prefill
        # and the other backends add their weighted identity on the source rank.
        if (
            self.zero_expert_type is not None
            and num_tokens > 0
            and (
                not self.use_mc2_copy_experts
                or get_is_extend_in_batch()
                or is_in_prefill_graph_scope()
            )
        ):
            zero_expert_kwargs = (
                {"identity_mask_value": -1 if self.moe_a2a_backend.is_deepep() else 0}
                if _is_npu
                else {}
            )
            zero_expert_result = zero_experts_compute_triton(
                expert_indices=topk_idx,
                expert_scales=topk_weights,
                num_experts=self.num_experts,
                zero_expert_type=self.zero_expert_type,
                hidden_states=hidden_states,
                **zero_expert_kwargs,
            )
        topk_output = StandardTopKOutput(topk_weights, topk_idx, _)

        final_hidden_states = self.experts(hidden_states, topk_output)

        if _is_npu:
            return final_hidden_states.view(num_tokens, hidden_dim), zero_expert_result

        final_hidden_states *= self.routed_scaling_factor
        if zero_expert_result is not None:
            final_hidden_states += zero_expert_result.to(final_hidden_states.device)

        return final_hidden_states.view(num_tokens, hidden_dim)

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]


class LongcatFlashDecoderLayer(nn.Module):
    def __init__(
        self,
        config: LongcatFlashConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        self.self_attn = nn.ModuleList(
            [
                DeepseekV2AttentionMLA(
                    config=config,
                    hidden_size=config.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=config.qk_nope_head_dim,
                    qk_rope_head_dim=config.qk_rope_head_dim,
                    v_head_dim=config.v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=config.kv_lora_rank,
                    rope_theta=(
                        config.rope_parameters["rope_theta"]
                        if "rope_theta" in getattr(config, "rope_parameters", {})
                        else config.rope_theta
                    ),
                    rope_scaling=getattr(config, "rope_scaling", None),
                    max_position_embeddings=config.max_position_embeddings,
                    quant_config=(
                        None
                        if "self_attn" in getattr(config, "disable_quant_module", [])
                        else quant_config
                    ),
                    layer_id=layer_id * 2 + i,
                    reduce_results=False,
                    prefix=add_prefix(f"self_attn.{i}", prefix),
                    alt_stream=self.alt_stream,
                )
                for i in range(2)
            ]
        )

        self.input_layernorm = nn.ModuleList(
            [RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for i in range(2)]
        )
        self.post_attention_layernorm = nn.ModuleList(
            [RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for i in range(2)]
        )

        self.mlps = nn.ModuleList(
            [
                LongcatFlashMLP(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    hidden_act=config.hidden_act,
                    quant_config=(
                        None
                        if "mlps" in getattr(config, "disable_quant_module", [])
                        else quant_config
                    ),
                    reduce_results=False,
                    prefix=add_prefix(f"mlps.{i}", prefix),
                    npu_prepack_weights=getattr(
                        config, "longcat_npu_prepack_weights", False
                    ),
                    npu_down_proj_nz=getattr(config, "longcat_npu_down_proj_nz", False),
                )
                for i in range(2)
            ]
        )

        self.mlp = LongcatFlashMoE(
            layer_id=self.layer_id,
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )

        self.moe_decode_stream = None
        if getattr(config, "parallel_moe_decode", False):
            if not _is_npu:
                raise ValueError("Parallel LongCat MoE decode requires an NPU")
            self.moe_decode_stream = get_stream("longcat_moe_decode")

        self.fuse_mla_mxfp8 = getattr(config, "longcat_npu_fuse_mla_mxfp8", False)
        if self.fuse_mla_mxfp8:
            if not _is_npu:
                raise ValueError("LongCat fused MLA requires an NPU")
            from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
                is_mla_preprocess_enabled,
            )

            if not (
                _is_npu
                and get_parallel().attn_tp_size == 1
                and is_mla_preprocess_enabled()
            ):
                raise ValueError(
                    "LongCat fused MLA quantization requires local NPU MLAProlog"
                )

        if getattr(config, "longcat_overlap_indexer", False):
            if not self.fuse_mla_mxfp8 or self.alt_stream is None:
                raise ValueError("Indexer overlap requires multi-stream MXFP8 MLAProlog")
            for attention in self.self_attn:
                attention._longcat_prolog_stream = get_stream("longcat_mla_prolog")

        self.fuse_ffn_mxfp8 = getattr(config, "longcat_npu_fuse_ffn_mxfp8", False)
        self.shard_swiglu_mxfp8 = getattr(config, "longcat_shard_swiglu_mxfp8", False)
        if self.fuse_ffn_mxfp8 or self.shard_swiglu_mxfp8:
            if not _is_npu:
                raise ValueError("LongCat fused FFN requires an NPU")
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                npu_w8a8_mxfp8_linear,
            )

            if self.fuse_ffn_mxfp8 and get_parallel().moe_dense_tp_size != 1:
                raise ValueError("LongCat fused norm requires local FFNs")
            if not all(
                getattr(linear.quant_method, "w8a8_block_fp8_linear", None)
                is npu_w8a8_mxfp8_linear
                for mlp in self.mlps
                for linear in (mlp.gate_up_proj, mlp.down_proj)
            ):
                raise ValueError("LongCat fused FFN requires MXFP8 projections")
            # Each down-projection shard consumes complete pairs of 32-value
            # quantization groups. No activation scales cross the TP boundary.
            if any(
                mlp.down_proj.input_size_per_partition % 64
                or mlp.gate_up_proj.output_size_per_partition
                != 2 * mlp.down_proj.input_size_per_partition
                for mlp in self.mlps
            ):
                raise ValueError(
                    "LongCat SwiGLU requires aligned gate/up and down shards"
                )
        second_ffn_read = NORM_QUANT_READOUT if self.fuse_ffn_mxfp8 else NORM_READOUT
        self.attn_boundary, self.moe_boundary = append_stages(
            (
                declare_attn(),
                self.input_layernorm[0],
                {"qkv_latent_func": self.self_attn[0].prepare_qkv_latent},
            ),
            (
                declare_ffn(sparse=True, next_layer_sparse=True),
                self.post_attention_layernorm[0],
            ),
        )
        self.first_ffn_boundary, self.second_attn_boundary, self.second_ffn_boundary = (
            append_stages(
                (
                    declare_ffn(),
                    self.post_attention_layernorm[0],
                ),
                (
                    declare_attn(),
                    self.input_layernorm[1],
                    {"qkv_latent_func": self.self_attn[1].prepare_qkv_latent},
                ),
                (
                    declare_ffn(read=second_ffn_read),
                    self.post_attention_layernorm[1],
                ),
                prepared_from=self.moe_boundary.declaration,
            )
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        prev_topk_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # first_attn
        hidden_states = self._prepare_attention(
            self.attn_boundary,
            self.self_attn[0],
            hidden_states,
            forward_batch,
            prev_topk_indices,
        )
        if isinstance(hidden_states, tuple) or hidden_states.shape[0] != 0:
            attn_out = self.self_attn[0](
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                prev_topk_indices=prev_topk_indices,
            )
            if isinstance(attn_out, tuple):
                hidden_states, prev_topk_indices = attn_out
            else:
                hidden_states = attn_out

        # moe
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.moe_boundary.prepare(hidden_states, forward_batch)
        moe_input = hidden_states.clone()
        stream = self.moe_decode_stream
        # All ranks must agree on collective order, including idle DP ranks.
        parallel = (
            stream is not None
            and not get_is_extend_in_batch()
            and not is_in_prefill_graph_scope()
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
        )
        if parallel:
            main = torch.npu.current_stream()
            stream.wait_stream(main)
            moe_input.record_stream(stream)
            with torch.npu.stream(stream):
                moe_output = self.mlp(moe_input)
        else:
            moe_hidden_states = self._finish_moe_branch(
                self.mlp(moe_input), forward_batch
            )

        hidden_states, prev_topk_indices = self.forward_mlp(
            hidden_states,
            positions,
            forward_batch,
            zero_allocator,
            prev_topk_indices,
        )

        if parallel:
            main.wait_stream(stream)
            for contribution in moe_output:
                if contribution is not None:
                    contribution.record_stream(main)
            moe_hidden_states = self._finish_moe_branch(moe_output, forward_batch)

        hidden_states = self.moe_boundary.merge_branch(
            moe_hidden_states,
            hidden_states,
            self.second_ffn_boundary,
            forward_batch,
        )
        return hidden_states, prev_topk_indices

    def _prepare_attention(
        self, boundary, attention, hidden_states, forward_batch, prev_topk_indices
    ):
        quant_format = ""
        if (
            self.fuse_mla_mxfp8
            and forward_batch.forward_mode.is_target_verify()
            and attention.skip_topk
            and prev_topk_indices is not None
            and boundary.reads_quantized(forward_batch)
        ):
            # This attention reuses sparse indices, so only MLAProlog reads the norm.
            quant_format = "npu_mxfp8"
        return boundary.prepare(hidden_states, forward_batch, quant_format=quant_format)

    def _finish_moe_branch(self, moe_hidden_states, forward_batch):
        if _is_npu:
            moe_hidden_states, zero_expert_result = moe_hidden_states
        moe_hidden_states = self.moe_boundary.branch_output(
            moe_hidden_states, forward_batch
        )
        if _is_npu and zero_expert_result is not None:
            # Add identity after the expert sum, on the same output token rows.
            rows, _, to = self.moe_boundary.plan.branch_rows(forward_batch)
            moe_hidden_states += move_rows(zero_expert_result, rows, to, forward_batch)
        return moe_hidden_states

    def forward_mlp(
        self,
        hidden_states,
        positions,
        forward_batch,
        zero_allocator,
        prev_topk_indices,
    ):
        fuse_swiglu = (self.fuse_ffn_mxfp8 or self.shard_swiglu_mxfp8) and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        # first_mlp, on the input the MoE's boundary read
        hidden_states = self.first_ffn_boundary.branch_input(
            self.moe_boundary, hidden_states, forward_batch
        )
        hidden_states = self.mlps[0](hidden_states, fuse_swiglu_mxfp8=fuse_swiglu)
        hidden_states = self.first_ffn_boundary.finish(hidden_states, forward_batch)

        # second_attn_boundary
        hidden_states = self._prepare_attention(
            self.second_attn_boundary,
            self.self_attn[1],
            hidden_states,
            forward_batch,
            prev_topk_indices,
        )
        if isinstance(hidden_states, tuple) or hidden_states.shape[0] != 0:
            attn_out = self.self_attn[1](
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                prev_topk_indices=prev_topk_indices,
            )
            if isinstance(attn_out, tuple):
                hidden_states, prev_topk_indices = attn_out
            else:
                hidden_states = attn_out

        # second_mlp
        hidden_states = self.second_attn_boundary.finish(hidden_states, forward_batch)
        quant_format = (
            "npu_mxfp8"
            if self.fuse_ffn_mxfp8
            and fuse_swiglu
            and self.second_ffn_boundary.reads_quantized(forward_batch)
            else ""
        )
        hidden_states = self.second_ffn_boundary.prepare(
            hidden_states, forward_batch, quant_format=quant_format
        )
        hidden_states = self.mlps[1](hidden_states, fuse_swiglu_mxfp8=fuse_swiglu)
        hidden_states = self.second_ffn_boundary.finish(hidden_states, forward_batch)

        return hidden_states, prev_topk_indices


class LongcatFlashModel(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: LongcatFlashConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size

        if config.use_ngram_embedding:
            self.use_ngram_embedding = True
            self.embed_tokens = NgramEmbedding(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                over_embedding_m=config.ngram_embedding_m,
                over_embedding_k=config.ngram_embedding_k,
                over_embedding_n=config.ngram_embedding_n,
                eos_token_id=config.eos_token_id,
            )
        else:
            self.use_ngram_embedding = False
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                use_attn_tp_group=is_dp_attention_enabled(),
            )

        self.alt_stream = (
            get_stream("alt")
            if not _is_npu or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            else None
        )
        with layer_stack():
            self.layers = nn.ModuleList(
                [
                    LongcatFlashDecoderLayer(
                        config,
                        layer_id,
                        quant_config=quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                        alt_stream=self.alt_stream,
                    )
                    for layer_id in range(config.num_hidden_layers)
                ]
            )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers_to_capture = []
        self.vendor_bf16_verify = False
        if _is_npu and getattr(config, "longcat_vendor_bf16_verify", False):
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            self.vendor_bf16_verify = (
                is_npu_arch35()
                and get_parallel().attn_tp_size == 1
                and get_parallel().attn_dcp_size == 1
            )

    def get_input_embeddings(self) -> torch.Tensor:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        total_num_layers = len(self.layers)
        device = input_embeds.device if input_embeds is not None else input_ids.device
        zero_allocator = BumpAllocator(
            buffer_size=total_num_layers * 2 * (2 if forward_batch.can_run_tbo else 1),
            dtype=torch.float32,
            device=device,
        )
        if input_embeds is None:
            if self.use_ngram_embedding:
                hidden_states = self.embed_tokens(input_ids, forward_batch)
            else:
                hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds

        residual_batch.start(forward_batch)

        aux_hidden_states = []
        topk_indices = None
        indexer_scope = nullcontext()
        if (
            self.vendor_bf16_verify
            and forward_batch.forward_mode.is_target_verify()
            and forward_batch.ragged_verify_layout is None
            and forward_batch.spec_info.draft_token_num == 4
        ):
            from sglang.srt.hardware_backend.npu.attention.longcat_indexer import (
                LongCatVerifyIndexer,
            )

            indexer_scope = get_forward().scoped(
                longcat_verify_indexer=LongCatVerifyIndexer()
            )
        with indexer_scope:
            for i in range(total_num_layers):
                if i in self.layers_to_capture:
                    aux_hidden_states.append(
                        residual_batch.snapshot(hidden_states, forward_batch)
                    )
                with get_global_expert_distribution_recorder().with_current_layer(i):
                    layer = self.layers[i]
                    hidden_states, topk_indices = layer(
                        positions,
                        hidden_states,
                        forward_batch,
                        zero_allocator,
                        topk_indices,
                    )

        hidden_states = residual_batch.final_norm(
            hidden_states, forward_batch, self.norm, skip_empty=True
        )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


class LongcatFlashForCausalLM(nn.Module):
    # for quark model load
    packed_modules_mapping = {}

    def __init__(
        self,
        config: LongcatFlashConfig,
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

        self.config = config
        self.quant_config = quant_config
        self.model = LongcatFlashModel(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.use_ngram_embedding = config.use_ngram_embedding
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def post_load_weights(self, weight_names=None):
        # Perform post-processing after loading weights
        if weight_names is None:
            layer_ids = range(self.config.num_hidden_layers)
        else:
            layer_ids = set()
            for name in weight_names:
                if "kv_b_proj" in name:
                    layer_id = int(name.split(".")[2])
                    if layer_id < self.config.num_hidden_layers:
                        layer_ids.add(layer_id)

        for layer_id in layer_ids:
            for i in range(2):
                self_attn = self.model.layers[layer_id].self_attn[i]
                if hasattr(self_attn.kv_b_proj, "qweight"):
                    # AWQ compatible
                    if _is_cuda or _is_hip:
                        w = awq_dequantize(
                            self_attn.kv_b_proj.qweight,
                            self_attn.kv_b_proj.scales,
                            self_attn.kv_b_proj.qzeros,
                        ).T
                    else:
                        w = awq_dequantize(
                            self_attn.kv_b_proj.qweight,
                            self_attn.kv_b_proj.scales,
                            self_attn.kv_b_proj.qzeros,
                            0,
                            0,
                            0,
                        ).T
                else:
                    w = self_attn.kv_b_proj.weight
                use_deep_gemm_bmm = False

                if w.dtype in (
                    torch.float8_e4m3fn,
                    torch.float8_e4m3fnuz,
                ):
                    if (
                        hasattr(self.quant_config, "weight_block_size")
                        and self.quant_config.weight_block_size is not None
                    ):
                        weight_block_size = self.quant_config.weight_block_size
                        assert hasattr(self_attn.kv_b_proj, "weight_scale_inv")
                        if _is_fp8_fnuz:
                            weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                                weight=w,
                                weight_scale=self_attn.kv_b_proj.weight_scale_inv,
                                input_scale=None,
                            )
                        else:
                            weight = w
                            weight_scale = self_attn.kv_b_proj.weight_scale_inv

                        if (
                            (_is_cuda or _is_xpu)
                            and weight_block_size[0] == 128
                            and weight_block_size[1] == 128
                        ):
                            if (
                                deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                                and current_arch().is_sm(9)
                                and envs.SGLANG_USE_DEEPGEMM_BMM.get()
                            ):
                                block_scale = weight_scale
                                use_deep_gemm_bmm = True
                            else:
                                w = block_quant_dequant(
                                    weight,
                                    weight_scale,
                                    weight_block_size,
                                    torch.bfloat16,
                                )
                        elif _is_npu:
                            # NPU MLA BMMs consume unscaled BF16 weights. Dequantize
                            # the derived weights without a tensor-FP8 round trip;
                            # kv_b_proj itself retains its block-FP8 parameters.
                            w = block_quant_dequant(
                                weight,
                                weight_scale,
                                weight_block_size,
                                torch.bfloat16,
                            )
                        else:
                            w, scale = block_quant_to_tensor_quant(
                                weight, weight_scale, weight_block_size
                            )
                            self_attn.w_scale = scale
                    else:
                        if _is_fp8_fnuz:
                            weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                                weight=w,
                                weight_scale=self_attn.kv_b_proj.weight_scale,
                                input_scale=None,
                            )
                        else:
                            weight = w
                            weight_scale = self_attn.kv_b_proj.weight_scale

                        w, scale = channel_quant_to_tensor_quant(weight, weight_scale)
                        self_attn.w_scale = scale

                if w.dtype == torch.int8:
                    if hasattr(self.quant_config, "weight_block_size"):
                        # block-wise int8 need it
                        weight_block_size = self.quant_config.weight_block_size
                        if weight_block_size is not None:
                            assert hasattr(self_attn.kv_b_proj, "weight_scale_inv")
                            weight = w
                            weight_scale = self_attn.kv_b_proj.weight_scale_inv
                            w = int8_block_dequant(
                                weight, weight_scale, weight_block_size
                            ).to(torch.bfloat16)
                    else:
                        # channel-wise int8 need it
                        w = w.to(torch.bfloat16) * self_attn.kv_b_proj.weight_scale.to(
                            torch.bfloat16
                        )

                w_kc, w_vc = w.unflatten(
                    0, (-1, self_attn.qk_nope_head_dim + self_attn.v_head_dim)
                ).split([self_attn.qk_nope_head_dim, self_attn.v_head_dim], dim=1)
                if not use_deep_gemm_bmm:
                    self_attn.w_kc = bind_or_assign(
                        self_attn.w_kc,
                        w_kc.transpose(1, 2).contiguous().transpose(1, 2),
                    )
                    if _is_npu and getattr(
                        self.config, "longcat_npu_prepack_weights", False
                    ):
                        # CANN can read this value projection directly without a per-step transpose.
                        w_vc = w_vc.transpose(1, 2).contiguous()
                    else:
                        w_vc = w_vc.contiguous().transpose(1, 2)
                    self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc)
                    if (
                        hasattr(self_attn.kv_b_proj, "weight_scale")
                        and self_attn.w_scale is None
                    ):
                        self_attn.w_scale = bind_or_assign(
                            self_attn.w_scale, self_attn.kv_b_proj.weight_scale
                        )
                        if _is_hip:
                            self_attn.w_scale *= 2.0
                else:
                    num_tiles_k = self_attn.qk_nope_head_dim // weight_block_size[1]
                    num_tiles_n = self_attn.v_head_dim // weight_block_size[0]
                    ws_kc, ws_vc = block_scale.unflatten(
                        0, (-1, (num_tiles_k + num_tiles_n))
                    ).split([num_tiles_k, num_tiles_n], dim=1)
                    self_attn.w_scale_k = bind_or_assign(
                        self_attn.w_scale_k, ws_kc.transpose(1, 2).contiguous()
                    )
                    self_attn.w_scale_v = bind_or_assign(
                        self_attn.w_scale_v, ws_vc.contiguous()
                    )
                    self_attn.w_kc = bind_or_assign(
                        self_attn.w_kc, w_kc.transpose(1, 2).contiguous()
                    )
                    self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc.contiguous())
                    self_attn.use_deep_gemm_bmm = True

                if self.config.mla_scale_q_lora:
                    self_attn.q_a_layernorm.weight.data *= (
                        self.config.hidden_size / self.config.q_lora_rank
                    ) ** 0.5
                if self.config.mla_scale_kv_lora:
                    self_attn.kv_a_layernorm.weight.data *= (
                        self.config.hidden_size / self.config.kv_lora_rank
                    ) ** 0.5

        # TODO(linguoyuan) EPMoE not support DEEPGEMM_BLACKWELL, DeepEP needs to be supported in the future
        deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0 = False

        if should_deepgemm_weight_requant_ue8m0(
            weight_block_size=getattr(self.quant_config, "weight_block_size", None)
        ):
            self._weight_requant_ue8m0()

    def _weight_requant_ue8m0(self):
        weight_block_size = self.quant_config.weight_block_size

        for layer_id in range(self.config.num_hidden_layers):
            layer = self.model.layers[layer_id]
            for i in range(2):
                self_attn = layer.self_attn[i]
                module_list = [
                    self_attn.kv_b_proj,
                    self_attn.o_proj,
                ]

                if self.config.q_lora_rank is not None:
                    module_list.append(self_attn.fused_qkv_a_proj_with_mqa)
                    module_list.append(self_attn.q_b_proj)
                else:
                    module_list.append(self_attn.kv_a_proj_with_mqa)
                    module_list.append(self_attn.q_proj)

                for module in module_list:
                    if hasattr(module, "weight_scale_inv"):
                        requant_weight_ue8m0_inplace(
                            module.weight, module.weight_scale_inv, weight_block_size
                        )

                mlp = layer.mlps[i]
                assert isinstance(mlp, LongcatFlashMLP)
                for module in [
                    mlp.gate_up_proj,
                    mlp.down_proj,
                ]:
                    if hasattr(module, "weight_scale_inv"):
                        requant_weight_ue8m0_inplace(
                            module.weight, module.weight_scale_inv, weight_block_size
                        )

        for layer_id in range(self.config.num_hidden_layers):
            experts = layer.mlp.experts
            if isinstance(experts, DeepEPMoE):
                for w in [
                    (experts.w13_weight, experts.w13_weight_scale_inv),
                    (experts.w2_weight, experts.w2_weight_scale_inv),
                ]:
                    requant_weight_ue8m0_inplace(w[0], w[1], weight_block_size)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
        )

        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        fuse_qkv_a_proj = hasattr(self.config, "q_lora_rank") and (
            self.config.q_lora_rank is not None
        )
        cached_a_proj = {} if fuse_qkv_a_proj else None
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            params_dict = dict(self.named_parameters())
            weight_names = []
            for name, loaded_weight in weights:
                if "mtp" in name:
                    continue
                use_async_loading = should_async_load(loaded_weight)
                if self.use_ngram_embedding:
                    # Original LongCat-2.0 checkpoints number OE branches from zero.
                    name = re.sub(
                        r"^model\.oe_embed_tokens(\d+)\.weight$",
                        r"model.ngram_embeddings.embedders.\1.weight",
                        name,
                    )
                    name = re.sub(
                        r"^model\.oe_embed_proj(\d+)\.weight$",
                        r"model.ngram_embeddings.post_projs.\1.weight",
                        name,
                    )
                    if ".embed_tokens." in name:
                        name = "model.embed_tokens.word_embeder.weight"
                    if ".ngram_embeddings" in name:
                        self.model.embed_tokens.load_weight(None, name, loaded_weight)
                        continue
                weight_names.append(name)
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
                    if ("mlp.experts." in name) and name not in params_dict:
                        continue
                    name = name.replace(weight_name, param_name)
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    maybe_executor_submit(
                        executor=executor,
                        futures=futures,
                        use_async=use_async_loading,
                        func=weight_loader,
                        func_args=(param, loaded_weight, shard_id),
                    )
                    break
                else:
                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in name:
                            continue
                        name = name.replace(weight_name, param_name)
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        maybe_executor_submit(
                            executor=executor,
                            futures=futures,
                            use_async=use_async_loading,
                            func=weight_loader,
                            func_args=(param, loaded_weight, name),
                            func_kwargs={
                                "shard_id": shard_id,
                                "expert_id": expert_id,
                            },
                        )
                        break
                    else:
                        # Skip loading extra bias for GPTQ models.
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        if fuse_qkv_a_proj and (
                            "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                        ):
                            cached_a_proj[name] = loaded_weight
                            q_a_proj_name = (
                                name
                                if "q_a_proj" in name
                                else name.replace("kv_a_proj_with_mqa", "q_a_proj")
                            )
                            kv_a_proj_name = (
                                name
                                if "kv_a_proj_with_mqa" in name
                                else name.replace("q_a_proj", "kv_a_proj_with_mqa")
                            )

                            # When both q_a_proj and kv_a_proj_with_mqa has been cached, load the fused weight to parameter
                            if (
                                q_a_proj_name in cached_a_proj
                                and kv_a_proj_name in cached_a_proj
                            ):
                                q_a_proj_weight = cached_a_proj[q_a_proj_name]
                                kv_a_proj_weight = cached_a_proj[kv_a_proj_name]
                                cat_dim = 0
                                if self.quant_config is not None and (
                                    self.quant_config.get_name() == "awq"
                                    or self.quant_config.get_name() == "awq_marlin"
                                    or self.quant_config.get_name() == "moe_wna16"
                                ):
                                    cat_dim = 1
                                fused_weight = torch.cat(
                                    [q_a_proj_weight, kv_a_proj_weight], dim=cat_dim
                                )
                                param_name = (
                                    name.replace(
                                        "q_a_proj", "fused_qkv_a_proj_with_mqa"
                                    )
                                    if "q_a_proj" in name
                                    else name.replace(
                                        "kv_a_proj_with_mqa",
                                        "fused_qkv_a_proj_with_mqa",
                                    )
                                )
                                param = params_dict[param_name]

                                weight_loader = getattr(
                                    param, "weight_loader", default_weight_loader
                                )
                                maybe_executor_submit(
                                    executor=executor,
                                    futures=futures,
                                    use_async=use_async_loading,
                                    func=weight_loader,
                                    func_args=(param, fused_weight),
                                )
                                cached_a_proj.pop(q_a_proj_name)
                                cached_a_proj.pop(kv_a_proj_name)
                        else:
                            if (
                                "k_scale" in name or "v_scale" in name
                            ) and name not in params_dict:
                                # modelopt attn kv scale is named differently
                                for scale in ["k_scale", "v_scale"]:
                                    if scale in name:
                                        name = name.replace(
                                            f"{scale[0]}_proj", "attn_mqa"
                                        )
                                        break
                            if name not in params_dict:
                                # modelopt ckpt contains not needed weights for MTP module:
                                # model.decoder.self_attn.attn_mqa.v_scale and
                                # model.decoder.self_attn.attn_mqa.k_scale
                                logger.warning(f"{name} not found in params_dict.")
                                continue
                            param = params_dict[name]
                            weight_loader = getattr(
                                param, "weight_loader", default_weight_loader
                            )
                            maybe_executor_submit(
                                executor=executor,
                                futures=futures,
                                use_async=use_async_loading,
                                func=weight_loader,
                                func_args=(param, loaded_weight),
                            )

            # Wait for all tasks to complete and raise any exceptions.
            for future in concurrent.futures.as_completed(futures):
                future.result()

        self.post_load_weights(weight_names=weight_names)

    def get_embed_and_head(self):
        embed_tokens = self.model.embed_tokens
        if isinstance(embed_tokens, NgramEmbedding):
            embed_tokens = embed_tokens.word_embeder
        return embed_tokens.weight, self.lm_head.weight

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
        )

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if layer_ids is None:
            self.capture_aux_hidden_states = True
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
        else:
            self.capture_aux_hidden_states = True
            self.model.layers_to_capture = [val + 1 for val in layer_ids]


EntryClass = [LongcatFlashForCausalLM]
