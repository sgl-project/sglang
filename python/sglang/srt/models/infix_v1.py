from functools import partial
from typing import Iterable, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.infix_v1 import InfixV1Config
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateAccumulator,
    AuxHiddenStatePacker,
)
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
)
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    is_dense_ffn_fully_dp,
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
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    filter_moe_weight_param_global_expert,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec, get_parallel, get_stream
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.models.utils import is_non_idle_and_non_empty
from sglang.srt.utils.device import is_cuda

_is_cuda = is_cuda()


def _get_non_expert_quant_config(quant_config):
    # Infix MXFP4 checkpoints quantize routed experts only. The vocab
    # matrices remain BF16, and Mxfp4Config does not implement embeddings.
    if quant_config is not None and quant_config.get_name() == "mxfp4":
        return None
    return quant_config


class InfixV1MLP(nn.Module):
    """SwiGLU MLP with optional activation clamp. Used for the dense decoder layer
    and the shared-expert branch of MoE layers."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        reduce_results: bool = True,
        swiglu_limit: Optional[float] = None,
        *,
        parallel_group: LinearParallelGroup = "tp",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.limit = swiglu_limit
        quant_config = _get_non_expert_quant_config(quant_config)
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
            parallel_group=parallel_group,
            prefix=add_prefix("down_proj", prefix),
            reduce_results=reduce_results,
        )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        if self.limit is not None:
            gate_up, _ = self.gate_up_proj(x)
            gate, up = gate_up.chunk(2, dim=-1)
            gate = gate.clamp(min=None, max=self.limit)
            gate = F.silu(gate)
            up = up.clamp(min=-self.limit, max=self.limit)
            output, _ = self.down_proj(gate * up)
        else:
            gate_up, _ = self.gate_up_proj(x)
            x = self.act_fn(gate_up)
            output, _ = self.down_proj(x)
        return output


class InfixV1MoEMLP(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = get_parallel().tp_size
        if get_moe_a2a_backend().is_megamoe() and get_parallel().moe_tp_size != 1:
            raise ValueError(
                "InfixV1 MegaMoE requires moe_tp_size=1: each EP rank must hold "
                "complete experts. Use an expert-only partition, e.g. "
                "--tp-size 8 --ep-size 8 without MoE tensor parallelism."
            )
        self.layer_id = layer_id

        self.need_fp32_gate = config.need_fp32_gate
        self.routed_scaling_factor = config.routed_scaling_factor
        self.use_moe_router_bias = config.use_moe_router_bias
        if self.use_moe_router_bias:
            self.router_bias = nn.Parameter(
                torch.zeros(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )

        if self.tp_size > config.n_routed_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.n_routed_experts}."
            )

        limits = getattr(config, "swiglu_limits", None)
        if limits and limits[layer_id]:
            self.limit = limits[layer_id]
        else:
            self.limit = None

        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=True,
            use_grouped_topk=False,
            scoring_func="sigmoid",
            correction_bias=self.router_bias,
            apply_routed_scaling_factor_on_output=False,
            layer_id=layer_id,
        )

        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts
            + get_exec().moe.ep_num_redundant_experts,
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            routing_method_type=RoutingMethodType.Renormalize,
            gemm1_clamp_limit=self.limit,
            gate_up_interleaved=False,
        )

        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            params_dtype=torch.float32 if self.need_fp32_gate else None,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )

        if get_moe_a2a_backend().is_deepep():
            # TODO: we will support tp < ep in the future
            self.ep_size = get_parallel().moe_ep_size
            self.n_routed_experts = (
                config.n_routed_experts + get_exec().moe.ep_num_redundant_experts
            )
            self.top_k = config.num_experts_per_tok

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        shared_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        if get_moe_a2a_backend().is_megamoe():
            out = self.forward_mega_moe(hidden_states, forward_batch)
            if shared_output is not None:
                out = out + shared_output
            return out
        if (
            not get_moe_a2a_backend().is_deepep()
            and not get_moe_a2a_backend().is_ascend_fuseep()
        ):
            return self.forward_normal(hidden_states, shared_output)
        else:
            return self.forward_deepep(hidden_states, forward_batch, shared_output)

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]

    def _compute_router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.need_fp32_gate:
            return torch.matmul(
                hidden_states.to(torch.float32),
                self.gate.weight.t().to(torch.float32),
            )
        router_logits, _ = self.gate(hidden_states)
        return router_logits

    def _apply_routed_scaling_factor(
        self, topk_output: StandardTopKOutput
    ) -> StandardTopKOutput:
        if hasattr(topk_output, "to_standard"):
            topk_output = topk_output.to_standard(layer_id=self.layer_id)
        if self.routed_scaling_factor == 1.0:
            return topk_output
        return StandardTopKOutput(
            topk_weights=topk_output.topk_weights * self.routed_scaling_factor,
            topk_ids=topk_output.topk_ids,
            router_logits=topk_output.router_logits,
        )

    def forward_normal(
        self,
        hidden_states: torch.Tensor,
        shared_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # router_logits: (num_tokens, n_experts)
        router_logits = self._compute_router_logits(hidden_states)
        topk_output = self._apply_routed_scaling_factor(
            self.topk(hidden_states, router_logits)
        )
        final_hidden_states = self.experts(hidden_states, topk_output)
        if shared_output is not None:
            final_hidden_states += shared_output

        return final_hidden_states.view(num_tokens, hidden_dim)

    def forward_mega_moe(
        self, hidden_states: torch.Tensor, forward_batch: Optional[ForwardBatch]
    ) -> torch.Tensor:
        # MegaMoE combines expert outputs back to each rank's own DP rows.
        # Preserve Infix sigmoid+bias routing, renormalization, and scale=2
        # through the existing TopK path; do not sum this result over TP.
        from sglang.srt.eplb.expert_location_dispatch import (
            ExpertLocationDispatchInfo,
        )
        from sglang.srt.layers.moe.mega_moe import (
            is_mega_moe_experts_ready,
            run_mega_routed_experts,
        )

        if not is_mega_moe_experts_ready(self.experts):
            raise RuntimeError("Infix MegaMoE requires prepared SM10x MXFP4 experts")
        num_tokens = hidden_states.shape[0]
        topk_ids = topk_weights = None
        if num_tokens:
            topk_output = self._apply_routed_scaling_factor(
                self.topk(
                    hidden_states,
                    self._compute_router_logits(hidden_states),
                    num_token_non_padded=(
                        forward_batch.moe_num_token_non_padded()
                        if forward_batch is not None
                        else None
                    ),
                    expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                        layer_id=self.layer_id
                    ),
                )
            )
            topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
        return run_mega_routed_experts(
            self.experts,
            hidden_states,
            topk_ids,
            topk_weights,
            hidden_size=self.experts.hidden_size,
            intermediate_size=self.experts.intermediate_size_per_partition,
            top_k=self.topk.topk_config.top_k,
            num_tokens=num_tokens,
            activation_clamp=self.limit,
            routed_scaling_factor=1.0,
        )

    def forward_deepep(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        shared_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden_states.shape[0] > 0:
            # router_logits: (num_tokens, n_experts)
            router_logits = self._compute_router_logits(hidden_states)
            topk_output = self._apply_routed_scaling_factor(
                self.topk(
                    hidden_states,
                    router_logits,
                    num_token_non_padded=forward_batch.moe_num_token_non_padded(),
                    expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                        layer_id=self.layer_id,
                    ),
                )
            )
        else:
            topk_output = self.topk.empty_topk_output(hidden_states.device)
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        # Routing weights already include routed_scaling_factor. Add the
        # replicated shared branch once, without scaling it or reducing over TP.
        if shared_output is not None:
            final_hidden_states = final_hidden_states + shared_output
        return final_hidden_states

    def op_gate(self, state):
        if is_non_idle_and_non_empty(
            state.forward_batch.forward_mode, state.hidden_states_mlp_input
        ):
            # router_logits: (num_tokens, n_experts)
            state.router_logits = self._compute_router_logits(
                state.hidden_states_mlp_input
            )
        else:
            state.router_logits = None

    def op_select_experts(self, state):
        router_logits = state.pop("router_logits")
        hidden_states = state.hidden_states_mlp_input
        if router_logits is not None:
            with get_global_expert_distribution_recorder().with_current_layer(
                self.layer_id
            ):
                state.topk_output = self._apply_routed_scaling_factor(
                    self.topk(
                        hidden_states=hidden_states,
                        router_logits=router_logits,
                        num_token_non_padded=state.forward_batch.moe_num_token_non_padded(),
                        expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                            layer_id=self.layer_id,
                        ),
                    )
                )
        else:
            state.topk_output = self.topk.empty_topk_output(hidden_states.device)

    def op_dispatch_a(self, state):
        if self.ep_size > 1:
            self.experts.dispatcher.dispatch_a(
                hidden_states=state.pop("hidden_states_mlp_input"),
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
        state.hidden_states_mlp_output = state.pop("hidden_states_after_combine")


class InfixV1Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        rope_theta: float = 50000.0,
        head_dim: Optional[int] = None,
        v_head_dim: Optional[int] = None,
        partial_rotary_factor: float = 1.0,
        use_head_wise_attn_gate: bool = False,
        max_position_embeddings: int = 8192,
        quant_config: Optional[QuantizationConfig] = None,
        rms_norm_eps: float = None,
        softmax_type: str = "vanilla",
        sliding_window_size: int = -1,  # -1 ⇒ full attention, otherwise SWA
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        rope_scaling: Optional[dict] = None,
    ) -> None:
        super().__init__()
        quant_config = _get_non_expert_quant_config(quant_config)
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        attn_tp_size = get_parallel().attn_tp_size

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
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        # K uses head_dim. V uses v_head_dim when set and head_dim by default.
        self.v_head_dim = v_head_dim if v_head_dim is not None else self.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.k_size = self.num_kv_heads * self.head_dim
        self.v_size = self.num_kv_heads * self.v_head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.tp_rank = get_parallel().tp_rank
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            v_head_size=self.v_head_dim,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.use_head_wise_attn_gate = use_head_wise_attn_gate
        if self.use_head_wise_attn_gate:
            self.g_proj = ColumnParallelLinear(
                hidden_size,
                self.total_num_heads,
                bias=False,
                parallel_group="attn_tp",
                prefix=add_prefix("g_proj", prefix),
            )

        self.partial_rotary_factor = partial_rotary_factor
        assert int(self.head_dim * partial_rotary_factor) % 2 == 0, (
            f"partial_rotary_factor={partial_rotary_factor} x head_dim={self.head_dim} "
            f"= effective rotary_dim={int(self.head_dim * partial_rotary_factor)} must be even"
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            partial_rotary_factor=partial_rotary_factor,
            is_neox_style=True,
        )
        # The CUDA FP32 kernel supports a strided rotary prefix even when the
        # full head is 192-wide. Avoid the BF16 fallback cache for SWA RoPE.
        if _is_cuda and getattr(self.rotary_emb, "rotary_dim", None) in (
            64,
            128,
            256,
            512,
        ):
            self.rotary_emb.use_fallback_kernel = False
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            v_head_dim=self.v_head_dim,  # asymmetric K/V on SWA layers
            sliding_window_size=sliding_window_size,  # if is -1 ,normal attention,else ,window attention
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )
        # Megatron --softmax-type learnable: per-(query)-head learnable sink
        # logit. Sharded along dim 0 across attention TP at load time.
        self.softmax_type = softmax_type
        if self.softmax_type == "learnable":
            self.softmax_offset = nn.Parameter(
                torch.empty(self.num_heads), requires_grad=False
            )
        else:
            self.softmax_offset = None
        self.alt_stream = alt_stream

    def forward_prepare_native(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        q_shape, k_shape = q.shape, k.shape
        q = self.q_norm(q.reshape(-1, self.head_dim)).reshape(q_shape)
        k = self.k_norm(k.reshape(-1, self.head_dim)).reshape(k_shape)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:

        q, k, v = self.forward_prepare_native(
            positions=positions,
            hidden_states=hidden_states,
        )
        attn_output = self.attn(q, k, v, forward_batch, sinks=self.softmax_offset)
        output, _ = self.o_proj(attn_output)
        return output


class InfixV1DecoderLayer(nn.Module):
    def __init__(
        self,
        config: InfixV1Config,
        layer_id: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        layer_types = config.layer_types
        # head_dim resolved below after is_sliding_layer.
        first_k = getattr(config, "first_k_dense_replace", 0)
        moe_layers_set = set(range(first_k, config.num_hidden_layers))
        self.is_moe_layer = layer_id in moe_layers_set
        self.is_previous_layer_sparse = (layer_id - 1) in moe_layers_set
        self.is_next_layer_sparse = (layer_id + 1) in moe_layers_set

        # SWA + per-layer Q / KV head counts. Both come from
        # swa_num_attention_heads / swa_num_key_value_heads on the config.
        # infix_v1 is designed with per-layer variance in mind, so no getattr
        # fallback is needed here — every infix_v1 config carries the four
        # attributes, and each defaults to the full-attn counterpart when the
        # checkpoint does not need to vary them.
        is_sliding_layer = layer_types[layer_id] == "sliding_attention"
        self.sliding_window = config.sliding_window - 1 if is_sliding_layer else -1
        self.num_attention_heads = (
            config.swa_num_attention_heads
            if is_sliding_layer
            else config.num_attention_heads
        )
        self.num_key_value_heads = (
            config.swa_num_key_value_heads
            if is_sliding_layer
            else config.num_key_value_heads
        )
        # Sliding-window attention can override head_dim and partial_rotary_factor.
        # Unset SWA fields inherit the full-attention settings.
        head_dim = (
            getattr(config, "swa_head_dim", None)
            if is_sliding_layer
            else config.head_dim
        )
        if head_dim is None:
            head_dim = config.head_dim
        base_partial = float(getattr(config, "partial_rotary_factor", 1.0))
        if is_sliding_layer:
            swa_partial = getattr(config, "swa_partial_rotary_factor", None)
            partial_rotary_factor = (
                float(swa_partial) if swa_partial is not None else base_partial
            )
        else:
            partial_rotary_factor = base_partial

        # Sliding-window attention reads swa_v_head_dim. Full attention reads
        # v_head_dim. The attention layer uses head_dim when the field is unset.
        if is_sliding_layer:
            v_head_dim = getattr(config, "swa_v_head_dim", None)
            rope_theta = (
                getattr(config, "swa_rotary_base", None)
                or getattr(config, "swa_rope_theta", None)
                or config.rope_theta
            )
            rope_scaling = None
        else:
            v_head_dim = getattr(config, "v_head_dim", None)
            rope_theta = config.rope_theta
            rope_scaling = getattr(config, "rope_scaling", None)

        self.self_attn = InfixV1Attention(
            hidden_size=self.hidden_size,
            num_heads=self.num_attention_heads,
            num_kv_heads=self.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=float(rope_theta),
            rope_scaling=rope_scaling,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            partial_rotary_factor=partial_rotary_factor,
            use_head_wise_attn_gate=getattr(config, "use_head_wise_attn_gate", False),
            max_position_embeddings=config.max_position_embeddings,
            sliding_window_size=self.sliding_window,
            quant_config=quant_config,
            rms_norm_eps=config.rms_norm_eps,
            softmax_type=getattr(config, "softmax_type", "vanilla"),
            prefix=add_prefix("self_attn", prefix),
            alt_stream=alt_stream,
        )
        shared_limits = getattr(config, "swiglu_limits_shared", None)
        if shared_limits and shared_limits[layer_id]:
            swiglu_limit_shared = shared_limits[layer_id]
        else:
            swiglu_limit_shared = None

        self.use_moe = False
        if self.is_moe_layer:
            self.moe = InfixV1MoEMLP(
                config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
            # DeepEP works on token-sharded inputs and therefore needs a complete
            # shared expert on every rank. The environment switch enables the
            # same layout for the standard dispatcher; megamoe also combines to
            # each rank's own rows, so its shared expert must be replicated.
            self._shared_expert_tp1 = (
                get_moe_a2a_backend().is_deepep()
                or get_moe_a2a_backend().is_megamoe()
                or envs.SGLANG_SHARED_EXPERT_TP1.get()
            )
            self.share_expert = InfixV1MLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("share_expert", prefix),
                reduce_results=False,
                swiglu_limit=swiglu_limit_shared,
                **(
                    dict(parallel_group="replicated")
                    if get_moe_a2a_backend().is_deepep()
                    or get_moe_a2a_backend().is_megamoe()
                    or get_moe_a2a_backend().is_mooncake()
                    or get_moe_a2a_backend().is_nixl()
                    or get_moe_a2a_backend().is_mori()
                    or get_moe_a2a_backend().is_ascend_fuseep()
                    or get_moe_a2a_backend().is_flashinfer()
                    or get_moe_a2a_backend().is_flashinfer_megamoe()
                    or should_use_flashinfer_cutlass_moe_fp4_allgather()
                    else {}
                ),
            )
            self.use_moe = True
        else:
            mlp_parallel_group: LinearParallelGroup = (
                "replicated" if is_dense_ffn_fully_dp() else "tp"
            )
            self.mlp = InfixV1MLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                reduce_results=False,
                swiglu_limit=swiglu_limit_shared,
                parallel_group=mlp_parallel_group,
            )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        attn, ffn = self.stage_facts(config, layer_id)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )

        self.layer_id = layer_id

    @classmethod
    def stage_facts(cls, config: InfixV1Config, layer_id: int):
        """The stages the layer at ``layer_id`` declares, in order: the model's
        shared declaration function, which the layer declares with too (see
        make_pp_layers)."""
        return (
            declare_attn(),
            declare_ffn(
                sparse=cls._is_moe_layer(config, layer_id),
                next_layer_sparse=cls._is_moe_layer(config, layer_id + 1),
            ),
        )

    @staticmethod
    def _is_moe_layer(config: InfixV1Config, layer_id: int) -> bool:
        if layer_id >= config.num_hidden_layers:
            return False
        return layer_id >= getattr(config, "first_k_dense_replace", 0)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        post_residual_addition: Optional[torch.Tensor] = None,
        captured_last_layer_outputs: Optional[AuxHiddenStateAccumulator] = None,
    ) -> torch.Tensor:
        hidden_states = self.attn_boundary.prepare(
            hidden_states,
            forward_batch,
            post_residual_addition=post_residual_addition,
            capture_gathered=captured_last_layer_outputs,
        )
        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        if self.use_moe:
            share_output = self.share_expert(hidden_states)
            hidden_states = self.moe(
                hidden_states, forward_batch, shared_output=share_output
            )
            return self.ffn_boundary.finish(hidden_states, forward_batch)

        hidden_states = self.mlp(hidden_states)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class InfixV1Model(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.layers_to_capture = ()
        self.pp_group = get_parallel().pp_group

        alt_stream = get_stream("alt") if _is_cuda else None

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=_get_non_expert_quant_config(quant_config),
                enable_tp=not is_dp_attention_enabled(),
                prefix=add_prefix("embed_tokens", prefix),
                params_dtype=(
                    torch.float32
                    if get_exec().deterministic.rl_on_policy_target is not None
                    else None
                ),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            # 1,
            lambda idx, prefix: InfixV1DecoderLayer(
                layer_id=idx,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=alt_stream,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=partial(InfixV1DecoderLayer.stage_facts, config),
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

    def get_input_embedding(self, input_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self.config, "scale_emb"):
            return self.get_input_embeddings()(input_ids) * self.config.scale_emb
        else:
            return self.get_input_embeddings()(input_ids)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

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

        aux_hidden_states = AuxHiddenStatePacker(len(self.layers_to_capture))
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            hidden_states = layer(
                positions,
                hidden_states,
                forward_batch,
                captured_last_layer_outputs=(
                    aux_hidden_states if i in self.layers_to_capture else None
                ),
            )
        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        else:
            hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
            if self.config.num_hidden_layers in self.layers_to_capture:
                aux_hidden_states.append(
                    residual_batch.snapshot(hidden_states, forward_batch)
                )
            hidden_states_before_norm = None
            if not self.pp_group.is_last_rank:
                return residual_batch.to_pp(hidden_states, forward_batch)
            else:
                if hidden_states.shape[0] > 0:
                    # if forward_batch.return_hidden_states_before_norm:
                    hidden_states_before_norm = residual_batch.snapshot(
                        hidden_states, forward_batch
                    )
                    hidden_states = residual_batch.final_norm(
                        hidden_states, forward_batch, self.norm
                    )
            if self.layers_to_capture:
                return (
                    hidden_states,
                    hidden_states_before_norm,
                    aux_hidden_states.finalize(),
                )
            return hidden_states, hidden_states_before_norm


class InfixV1ForCausalLM(nn.Module):
    # BitandBytes specific attributes
    default_bitsandbytes_target_modules = [
        ".gate_proj.",
        ".down_proj.",
        ".up_proj.",
        ".q_proj.",
        ".k_proj.",
        ".v_proj.",
        ".o_proj.",
    ]
    bitsandbytes_stacked_params_mapping = {
        # shard_name, weight_name, index
        "q_proj": ("qkv_proj", 0),
        "k_proj": ("qkv_proj", 1),
        "v_proj": ("qkv_proj", 2),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: InfixV1Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.config = config
        self.quant_config = quant_config
        self.model = InfixV1Model(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )

        self.tie_word_embeddings = False
        # Hook for the share_expert+routed_experts fusion path: when set to 1,
        # FusedMoE gets ``n_routed_experts + 1`` slots and the last slot is the
        # share expert (loaded outside the per-expert loop). Disabled by
        # default — share_expert runs as a separate ``InfixV1MLP``.
        self.num_fused_shared_experts = 0

        # handle the lm head on different pp ranks
        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and self.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=_get_non_expert_quant_config(quant_config),
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                    prefix=add_prefix("lm_head", prefix),
                )
        else:
            # ranks other than the last rank will have a placeholder layer
            self.lm_head = PPMissingLayer()

        # perform weight tying for PP
        if self.pp_group.world_size > 1 and self.tie_word_embeddings:
            if self.pp_group.is_first_rank:
                self.pp_group.send(
                    self.model.embed_tokens.weight, dst=self.pp_group.world_size - 1
                )
            elif self.pp_group.is_last_rank:
                emb_token_weight = self.pp_group.recv(
                    size=self.lm_head.weight.shape,
                    dtype=next(self.model.parameters()).dtype,
                    src=0,
                )
                self.lm_head.weight.copy_(emb_token_weight)

        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if self.pp_group.world_size != 1:
            raise ValueError("Infix DFlash hidden capture requires PP=1.")
        if not layer_ids or list(layer_ids) != sorted(set(layer_ids)):
            raise ValueError("Infix DFlash requires ordered, unique target layer IDs.")
        if min(layer_ids) < 0 or max(layer_ids) >= self.config.num_hidden_layers:
            raise ValueError("Infix DFlash target layer ID is out of range.")
        # A checkpoint selects the output of layer i before the next layer normalizes it.
        self.model.layers_to_capture = tuple(i + 1 for i in layer_ids)
        self.capture_aux_hidden_states = True

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.get_input_embeddings()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        **kwargs,
    ) -> torch.Tensor:
        model_out = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, hidden_states_before_norm, aux_hidden_states = model_out
        else:
            hidden_states, hidden_states_before_norm = model_out

        if self.pp_group.is_last_rank:
            return self.logits_processor(
                input_ids,
                hidden_states,
                self.lm_head,
                forward_batch,
                hidden_states_before_norm=(
                    None if aux_hidden_states is not None else hidden_states_before_norm
                ),
                aux_hidden_states=aux_hidden_states,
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
        """Map HF safetensors into the fused sglang parameter tree.

        Checkpoint tensor layout

        * Attention: separate ``q_proj`` / ``k_proj`` / ``v_proj`` weights —
          fused into ``qkv_proj`` via ``stacked_params_mapping``.
        * Dense / shared expert MLP: separate ``gate_proj`` / ``up_proj`` /
          ``down_proj`` — fused gate+up into ``gate_up_proj``.
        * MoE: one grouped ``[E, out, in]`` tensor per expert projection
          (``model.layers.*.moe.{gate,up,down}_proj.weight``) plus the router
          ``moe.gate.weight`` and per-expert correction bias
          ``moe.router_bias``. Per-expert weights are sliced from the grouped
          tensor and routed through ``expert_params_mapping`` into FusedMoE's
          ``experts.w13_weight`` / ``experts.w2_weight``.
        """
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

        if self.num_fused_shared_experts > 0:
            assert self.num_fused_shared_experts == 1

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )

        params_dict = dict(self.named_parameters())
        loaded_params = set()

        # Pre-compute attn-TP rank / size for the per-head softmax_offset shard.
        attn_tp_rank = get_parallel().attn_tp_rank
        attn_tp_size = get_parallel().attn_tp_size
        # Use each layer's query head count to shard softmax_offset.
        _cfg_layer_types = getattr(self.config, "layer_types", None) or []
        _cfg_swa_heads = getattr(self.config, "swa_num_attention_heads", None)

        def _heads_for_layer(layer_idx: int) -> int:
            if (
                _cfg_swa_heads is not None
                and 0 <= layer_idx < len(_cfg_layer_types)
                and _cfg_layer_types[layer_idx] == "sliding_attention"
            ):
                return _cfg_swa_heads
            return self.config.num_attention_heads

        def match_expert_and_shard_ids(name_path: str, weight_path: str) -> bool:
            name_parts = name_path.split(".")
            weight_parts = weight_path.split(".")
            # Be defensive: some unexpected weight names may not match the shape.
            if len(name_parts) <= 4 or len(weight_parts) <= 2:
                return False
            shard_id_matches = name_parts[4] == weight_parts[2]
            return shard_id_matches

        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "gate." not in name and "moe" in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if "moe" not in name or "router_bias" in name:
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    # ── per-Q-head softmax sink: shard dim 0 by attention TP ──
                    if name.endswith(".softmax_offset"):
                        # extract layer id from "model.layers.<N>.self_attn.softmax_offset"
                        _lidx = int(name.split(".")[2])
                        _layer_heads = _heads_for_layer(_lidx) // attn_tp_size
                        start = attn_tp_rank * _layer_heads
                        shard = loaded_weight[start : start + _layer_heads]
                        param.data.copy_(shard.to(param.dtype))
                        loaded_params.add(name)
                        continue
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                else:
                    if "gate." in name:
                        if name not in params_dict:
                            continue
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        weight_loader(param, loaded_weight)
                        loaded_params.add(name)
                        continue

                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if expert_id == self.config.n_routed_experts:
                            continue
                        if not match_expert_and_shard_ids(name, weight_name):
                            continue
                        part_name = weight_name.split(".")[-2]
                        fake_weight_name = name.replace(part_name, weight_name[:-1])
                        actual_param_name = name.replace(part_name + ".", param_name)
                        if actual_param_name not in params_dict:
                            continue
                        param = params_dict[actual_param_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight[expert_id],
                            name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                        loaded_params.add(actual_param_name)

        # RL weight sync can call load_weights once per chunk. Return the set of
        # parameters loaded in this call.
        return loaded_params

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
        )


EntryClass = InfixV1ForCausalLM
