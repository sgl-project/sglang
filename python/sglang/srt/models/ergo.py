# SPDX-License-Identifier: Apache-2.0
"""Ergo dense and mixture-of-experts models.

The residual stream stays in fp32 and is rounded to the compute dtype only at
projection inputs, matching the trainer. Parameter names follow the checkpoint.
"""

from __future__ import annotations

import copy
import logging
import re
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    ergo_moe_out_norm_residual_norm,
    ergo_norm_residual_norm,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    fused_qk_rmsnorm_from_qkv,
    fused_qk_rmsnorm_rope_kv_from_qkv,
    fused_rmsnorm,
)
from sglang.kernels.ops.moe.ep_moe_kernels import (
    expert_rmsnorm_masked_inplace,
    expert_rmsnorm_weighted_sum,
    expert_rmsnorm_weighted_sum_indexed,
)
from sglang.kernels.ops.moe.ergo import pack_shared_routed
from sglang.kernels.ops.moe.ergo_router_gemv import router_gemv, router_gemv_covered
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.aux_hidden_states import AuxHiddenStates, pack_aux_hidden_states
from sglang.srt.layers.communication.ergo_seq_parallel import (
    MultimemPlane,
    get_multimem_plane,
)
from sglang.srt.layers.dp_attention import (
    get_is_extend_in_batch,
    is_dp_attention_enabled,
    set_is_extend_in_batch,
)
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.ergo_persistent_experts import (
    ErgoPersistentExpertsWeights,
    ergo_persistent_experts_supported,
    forward_ergo_persistent_experts,
    init_ergo_persistent_experts_runtime,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    precompile_splitk_tactics,
    register_bf16_splitk_tactics,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


def _router_logits(
    hidden_states: torch.Tensor, gate_kernel: torch.Tensor
) -> torch.Tensor:
    if (
        hidden_states.is_cuda
        and not torch.version.hip
        and torch.cuda.get_device_capability(hidden_states.device)
        in ((10, 0), (10, 3), (10, 7))
        and hidden_states.ndim == gate_kernel.ndim == 2
        and hidden_states.shape[1] == gate_kernel.shape[1]
        and gate_kernel.device == hidden_states.device
        and gate_kernel.is_contiguous()
        and hidden_states.dtype == torch.bfloat16
        and gate_kernel.dtype == torch.bfloat16
        and router_gemv_covered(*hidden_states.shape, gate_kernel.shape[0])
        and hidden_states.data_ptr() % 32 == 0
        and gate_kernel.data_ptr() % 32 == 0
    ):
        return router_gemv(hidden_states.contiguous(), gate_kernel)
    return linear_bf16_fp32(hidden_states, gate_kernel)


_VR_SPLITK_CLUSTER = {
    **{
        (m, 1024, 8192): t
        for m, t in [(5, (64, 8, 8, 10)), (10, (64, 8, 4, 11))]
        + [(m, (64, 16, 4, 10)) for m in (15, 20, 25, 30)]
    },
    **{
        (m, 1280, 8192): t
        for m, t in [(4, (64, 8, 8, 10)), (5, (64, 8, 8, 10)), (8, (64, 8, 8, 10))]
        + [(m, (64, 16, 8, 12)) for m in (10, 12)]
        + [(m, (64, 16, 4, 10)) for m in (15, 16, 20, 24, 25, 28, 30, 32)]
    },
    **{
        (m, 4096, 8192): t
        for m, t in [(5, (128, 8, 4, 9)), (10, (128, 16, 4, 8))]
        + [(m, (64, 32, 2, 13)) for m in (15, 20, 25, 30)]
    },
}
_VR_SPLITK_WARP = {
    (5, 8192, 4096): (16, 8, 128, 8, 1),
    (10, 8192, 4096): (16, 16, 128, 6, 1),
}


def _register_vr_gemm_table() -> bool:
    if not (envs.SGLANG_OPT_ERGO_VR_GEMM_TABLE.get() and current_arch().is_sm(10, 7)):
        return False
    register_bf16_splitk_tactics(cluster=_VR_SPLITK_CLUSTER, warp=_VR_SPLITK_WARP)
    return True


_PREFILL_SEQ_PARALLEL = envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()
_PREFILL_REPLICATED_SHARED_EXPERT = (
    envs.SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT.get() and _PREFILL_SEQ_PARALLEL
)
_PREFILL_SEQ_PARALLEL_MIN_TOKENS = max(
    1, envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get()
)
_prefill_seq_parallel_logged = False


class _SeqShard:
    def __init__(
        self,
        num_tokens: int,
        group,
        *,
        hidden_size: int,
        multimem: Optional[MultimemPlane] = None,
    ) -> None:
        self.group = group
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // group.world_size)
        self.padded_tokens = self.rows * group.world_size
        self.first_row = group.rank_in_group * self.rows
        self.num_real_rows = min(max(num_tokens - self.first_row, 0), self.rows)
        self.hidden_size = hidden_size
        self.multimem = (
            multimem
            if multimem is not None and multimem.fits(self.padded_tokens, hidden_size)
            else None
        )

    def shard(self, full: torch.Tensor) -> torch.Tensor:
        return self.pad_rows(full[self.first_row : self.first_row + self.num_real_rows])

    def pad_rows(self, local: torch.Tensor) -> torch.Tensor:
        if local.shape[0] == self.rows:
            return local
        padded = local.new_zeros((self.rows, *local.shape[1:]))
        padded[: local.shape[0]] = local
        return padded

    def pad(self, full: torch.Tensor) -> torch.Tensor:
        if full.shape[0] == self.padded_tokens:
            return full
        padded = full.new_empty((self.padded_tokens, *full.shape[1:]))
        padded[: full.shape[0]] = full
        padded[full.shape[0] :].zero_()
        return padded

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        if (
            self.multimem is not None
            and local.dtype == torch.bfloat16
            and local.shape[-1] == self.hidden_size
        ):
            return self.multimem.all_gather(local)
        return layernorm_sp.all_gather_token_rows(local, group=self.group)

    def row_parallel(self, linear: RowParallelLinear, x: torch.Tensor) -> torch.Tensor:
        if not (
            self.multimem is not None
            and x.dtype == torch.bfloat16
            and linear.output_size == self.hidden_size
            and isinstance(linear.quant_method, UnquantizedLinearMethod)
        ):
            output, _ = linear(self.pad(x), skip_all_reduce=True)
            return self.reduce_scatter(output)
        partial = self.multimem.partial_rows(self.padded_tokens)
        linear(x, skip_all_reduce=True, output_tensor=partial[: x.shape[0]])
        partial[x.shape[0] :].zero_()
        return self.multimem.reduce_scatter(partial)

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        if partial.shape[0] not in (self.num_tokens, self.padded_tokens):
            raise ValueError(
                f"Expected {self.num_tokens} or {self.padded_tokens} partial rows, "
                f"got {partial.shape[0]}"
            )
        return layernorm_sp.reduce_scatter_token_rows(
            self.pad(partial), group=self.group
        )

    def gather_outputs(
        self, hidden_states: torch.Tensor, aux_hidden_states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        hidden_states = layernorm_sp.all_gather_token_rows(
            hidden_states, group=self.group
        )[: self.num_tokens]
        if not aux_hidden_states:
            return hidden_states, None
        packed = layernorm_sp.all_gather_token_rows(
            pack_aux_hidden_states(aux_hidden_states), group=self.group
        )
        return hidden_states, packed[: self.num_tokens]


def _prefill_seq_shard(
    forward_batch: ForwardBatch, num_tokens: int, hidden_size: int
) -> Optional[_SeqShard]:
    enabled = _PREFILL_SEQ_PARALLEL
    if (
        not enabled
        or torch.version.hip
        or not torch.cuda.is_available()
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or num_tokens < _PREFILL_SEQ_PARALLEL_MIN_TOKENS
        or get_parallel().attn_tp_size == 1
        or is_dp_attention_enabled()
        or torch.cuda.is_current_stream_capturing()
        or is_in_breakable_cuda_graph()
        or is_in_tc_piecewise_cuda_graph()
    ):
        return None
    seq_shard = _SeqShard(
        num_tokens,
        get_parallel().attn_tp_group,
        hidden_size=hidden_size,
        multimem=get_multimem_plane(hidden_size),
    )
    global _prefill_seq_parallel_logged
    if not _prefill_seq_parallel_logged:
        _prefill_seq_parallel_logged = True
        if seq_shard.group.rank_in_group == 0:
            logger.info(
                "Ergo prefill sequence parallelism on: %d tokens -> %d rows per "
                "rank (min %d tokens, multimem collectives %s)",
                num_tokens,
                seq_shard.rows,
                _PREFILL_SEQ_PARALLEL_MIN_TOKENS,
                seq_shard.multimem is not None,
            )
    return seq_shard


class ErgoModel(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = torch.get_default_dtype()
        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            # The trainer embeds in fp32.
            params_dtype=torch.float32,
            prefix=add_prefix("tok_embeddings", prefix),
            use_attn_tp_group=is_dp_attention_enabled(),
        )
        self.layers = nn.ModuleList(
            ErgoBlock(
                config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix(f"layers.{layer_id}", prefix),
            )
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        if _PREFILL_SEQ_PARALLEL and not (is_dp_attention_enabled()):
            get_multimem_plane(config.hidden_size)
        # Set by speculative decoding (DSpark/DFlash) to the layers whose
        # outputs the draft model conditions on.
        self.aux_capture_layer_ids: tuple[int, ...] = ()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        if input_embeds is None:
            input_embeds = self.tok_embeddings(input_ids)
        residual_stream = input_embeds.float()
        seq_shard = _prefill_seq_shard(
            forward_batch, residual_stream.shape[0], residual_stream.shape[1]
        )
        if seq_shard is not None:
            residual_stream = seq_shard.shard(residual_stream)
        # A blend into the residual stream also norms it for the next sublayer,
        # so a block takes its attention input and the norm of what follows it.
        hidden_states = (
            self.layers[0].attention_norm(residual_stream).to(self.compute_dtype)
        )
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        aux_hidden_states = []
        for layer_id, layer in enumerate(self.layers):
            residual_stream, hidden_states = layer(
                residual_stream,
                hidden_states,
                next_norm=next_norms[layer_id],
                positions=positions,
                forward_batch=forward_batch,
                seq_shard=seq_shard,
            )
            if layer_id in self.aux_capture_layer_ids:
                aux_hidden_states.append(residual_stream.to(self.compute_dtype))
        if seq_shard is not None:
            return seq_shard.gather_outputs(hidden_states, aux_hidden_states)
        return hidden_states, aux_hidden_states or None


class ErgoForCausalLM(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = ErgoModel(config, quant_config, prefix)
        self.output = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("output", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        self._weights_loaded = False
        self.vr_gemm_table = _register_vr_gemm_table()

    def precompile_kernels_after_loading(self) -> None:
        if self.vr_gemm_table and precompile_splitk_tactics(
            keys={**_VR_SPLITK_CLUSTER, **_VR_SPLITK_WARP}
        ):
            logger.info(
                "Ergo VR200 BF16 GEMM table on (SGLANG_OPT_ERGO_VR_GEMM_TABLE): "
                "%d split-K tactics precompiled",
                len(_VR_SPLITK_CLUSTER) + len(_VR_SPLITK_WARP),
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        hidden_states, aux_hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds
        )
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.output,
            forward_batch,
            aux_hidden_states=aux_hidden_states,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected_names = _checkpoint_weight_names(self)
        loaded_names = set()
        # An expert stack may come whole or as slabs named `<stack>[first:end]`.
        loaded_local_experts: dict[str, set[int]] = {}
        for checkpoint_name, weight in weights:
            name, first_expert_id = _split_expert_slab_name(checkpoint_name)
            # Checkpoint names address the transformer body from the root.
            if not name.startswith("output."):
                name = f"model.{name}"
            if name not in expected_names:
                raise ValueError(
                    f"Unexpected Ergo checkpoint weight: {checkpoint_name} "
                    f"(rank={get_parallel().tp_rank})"
                )
            module_name, _, leaf_name = name.rpartition(".")
            module = self.get_submodule(module_name)
            if isinstance(module, ErgoMoEFeedForward) and leaf_name in (
                _expert_stack_params(module)
            ):
                if module.persistent_experts is not None:
                    module.persistent_experts.load_slab(
                        leaf_name=leaf_name,
                        experts=weight,
                        first_expert_id=first_expert_id,
                    )
                loaded_local_experts.setdefault(name, set()).update(
                    _load_experts(
                        module,
                        leaf_name=leaf_name,
                        experts=weight,
                        first_expert_id=first_expert_id,
                    )
                )
            else:
                _load_checkpoint_weight(module, leaf_name=leaf_name, weight=weight)
                loaded_names.add(name)
        if not self._weights_loaded:
            for name, covered in loaded_local_experts.items():
                num_loaded = len(covered)
                num_local_experts = self.get_submodule(
                    name.rpartition(".")[0]
                ).experts.num_local_experts
                if num_loaded != num_local_experts:
                    raise ValueError(
                        f"Ergo checkpoint has {num_loaded} of this rank's "
                        f"{num_local_experts} experts for {name} "
                        f"(ep_rank={get_parallel().moe_ep_rank})"
                    )
                loaded_names.add(name)
            missing_names = sorted(expected_names - loaded_names)
            if missing_names:
                raise ValueError(
                    f"Missing Ergo checkpoint weights (rank={get_parallel().tp_rank}): "
                    f"{missing_names[:10]}"
                )
        self.post_load_weights()
        self._weights_loaded = True

    def post_load_weights(self) -> None:
        """Derive what depends on the weights; loaders that skip `load_weights`
        (dummy weights) call this themselves."""
        persistent_layers = []
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoMoEFeedForward):
                if module.persistent_experts is not None:
                    persistent_layers.append(module)
        if persistent_layers:
            for module in persistent_layers:
                module.persistent_experts.finalize(
                    output_norm_scale=module.expert_output_norm.scale.data
                )
            init_ergo_persistent_experts_runtime(
                group=get_parallel().attn_tp_group,
                ep_rank=get_parallel().moe_ep_rank,
            )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.tok_embeddings

    @property
    def lm_head(self) -> nn.Module:
        return self.output

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.tok_embeddings.weight, self.output.weight

    def get_attention_sliding_window_size(self) -> int:
        return self.config.local_attention_window - 1

    @property
    def capture_aux_hidden_states(self) -> bool:
        return bool(self.model.aux_capture_layer_ids)

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= layer_id < len(self.model.layers) for layer_id in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)


class ErgoBlock(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        self.compute_dtype = torch.get_default_dtype()
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config, layer_id=layer_id, prefix=add_prefix("attention", prefix)
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward = _make_feed_forward(
            config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("feed_forward", prefix),
        )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        residual_stream: torch.Tensor,
        attention_input: torch.Tensor,
        *,
        next_norm: ErgoRMSNorm,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention_output = self.attention(
            attention_input,
            positions=positions,
            forward_batch=forward_batch,
            seq_shard=seq_shard,
        )
        residual_stream, ffn_input = _blend_branch(
            attention_output,
            residual_stream,
            branch_norm=self.post_attention_norm,
            blend=self.post_attention_residual,
            next_norm=self.ffn_norm,
        )
        if (
            ffn_input.is_cuda
            and not torch.version.hip
            and ffn_input.dtype in (torch.bfloat16, torch.float16)
            and seq_shard is None
            and isinstance(self.feed_forward, ErgoMoEFeedForward)
            and ffn_input.shape[0] > 0
        ):
            shared, routed = self.feed_forward.forward_parts(ffn_input, forward_batch)
            if shared.dtype == routed.dtype == ffn_input.dtype:
                return ergo_moe_out_norm_residual_norm(
                    shared,
                    routed,
                    residual_stream,
                    shared_norm_weight=self.feed_forward.shared_expert_output_norm.scale,
                    branch_norm_weight=self.post_ffn_norm.weight,
                    branch_coefficient=self.post_ffn_residual.branch_coefficient,
                    residual_coefficient=self.post_ffn_residual.residual_coefficient,
                    next_norm_weight=next_norm.weight,
                    eps=self.post_ffn_norm.eps,
                )
            ffn_output = fused_rmsnorm(
                shared,
                self.feed_forward.shared_expert_output_norm.scale,
                self.feed_forward.rms_norm_eps,
                residual=routed,
            ).to(ffn_input.dtype)
        else:
            ffn_output = self.feed_forward(
                ffn_input, forward_batch, seq_shard=seq_shard
            )
        return _blend_branch(
            ffn_output,
            residual_stream,
            branch_norm=self.post_ffn_norm,
            blend=self.post_ffn_residual,
            next_norm=next_norm,
        )


class ErgoAttention(nn.Module):
    """QK-normed attention: local layers are windowed with RoPE, every
    `global_attention_every_n_layers`-th layer is full-causal without positions."""

    def __init__(self, config: ErgoConfig, *, layer_id: int, prefix: str) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        is_local = (layer_id + 1) % config.global_attention_every_n_layers != 0
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=add_prefix("wqkv", prefix),
            parallel_group="attn_tp",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("wo", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                rotary_dim=config.head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                is_neox_style=False,
            )
            if is_local
            else None
        )
        softmax_scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            softmax_scale *= config.global_attention_scale
        self.attn = RadixAttention(
            self.wqkv.num_heads,
            config.head_dim,
            softmax_scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=config.local_attention_window - 1 if is_local else -1,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            hidden_states = seq_shard.gather(hidden_states)[: seq_shard.num_tokens]
        # An idle DP rank runs an empty batch, which RoPE cannot reshape. Every
        # rank of its attention TP group is idle with it, so none waits on `wo`.
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        q_size = self.wqkv.q_proj_shard_size
        kv_size = self.wqkv.kv_proj_shard_size
        if self._can_fuse_qk(qkv):
            q = self._norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                attention_output = self.attn(
                    q, None, None, forward_batch, save_kv_cache=False
                )
                output, _ = self.wo(attention_output)
                return output
        if self._can_fuse_qk(qkv):
            q, k = fused_qk_rmsnorm_from_qkv(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.eps,
                q_size=q_size,
                k_size=kv_size,
                head_dim=self.head_dim,
            )
            v = qkv[:, q_size + kv_size :]
        else:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q = self._norm_heads(q, self.q_norm)
            k = self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        attention_output = self.attn(q, k, v, forward_batch)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.wo, attention_output)
        output, _ = self.wo(attention_output)
        return output

    def _can_fuse_qk(self, qkv: torch.Tensor) -> bool:
        return (
            qkv.is_cuda
            and not torch.version.hip
            and qkv.ndim == 2
            and qkv.stride(1) == 1
            and qkv.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim in (64, 128, 256)
            and qkv.shape[1]
            == self.wqkv.q_proj_shard_size + 2 * self.wqkv.kv_proj_shard_size
            and all(
                norm.weight.shape == (self.head_dim,)
                and norm.weight.is_contiguous()
                and norm.weight.device == qkv.device
                for norm in (self.q_norm, self.k_norm)
            )
            and self.q_norm.weight.dtype == self.k_norm.weight.dtype
        )

    def _norm_rope_store_kv(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        if (
            not self._can_fuse_qk(qkv)
            or torch.cuda.get_device_capability(qkv.device)[0] < 9
        ):
            return None
        rope = self.rotary_emb
        if rope is not None and not (
            type(rope) is RotaryEmbedding
            and not rope.is_neox_style
            and not rope.use_fallback_kernel
            and rope.rotary_dim == self.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
            and rope.cos_sin_cache.is_contiguous()
            and rope.cos_sin_cache.shape[1:] == (self.head_dim,)
            and rope.cos_sin_cache.device == qkv.device
            and positions.shape == (qkv.shape[0],)
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and positions.device == qkv.device
            and not rope._force_native
        ):
            return None
        fused_kv_write_target = getattr(
            get_attn_backend(), "fused_kv_write_target", None
        )
        target = (
            fused_kv_write_target(self.attn, forward_batch)
            if fused_kv_write_target is not None
            else None
        )
        if target is None or not (
            target.cache_loc.shape == (qkv.shape[0],)
            and target.cache_loc.is_contiguous()
            and target.cache_loc.dtype in (torch.int32, torch.int64)
            and all(
                t.device == qkv.device
                for t in (
                    target.k_cache,
                    target.v_cache,
                    target.cache_loc,
                    target.k_scale,
                    target.v_scale,
                )
            )
        ):
            return None
        return fused_qk_rmsnorm_rope_kv_from_qkv(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            q_size=self.wqkv.q_proj_shard_size,
            k_size=self.wqkv.kv_proj_shard_size,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            quantize_q=target.quantize_q,
        )

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        # The kernel needs contiguous rows; q/k/v are strided slices of one
        # projection output.
        head_rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(head_rows, norm.weight, norm.eps).view(heads.shape)


class ErgoSwiGLUFeedForward(nn.Module):
    """Feed-forward of dense models."""

    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        self.up_gate = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            prefix=add_prefix("up_gate", prefix),
            parallel_group="attn_tp",
        )
        self.down = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            hidden_states = seq_shard.gather(hidden_states)
        up_gate, _ = self.up_gate(hidden_states)
        up, gate = up_gate.chunk(2, dim=-1)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.down, up * F.silu(gate))
        output, _ = self.down(up * F.silu(gate))
        return output


class ErgoReluSquaredFeedForward(nn.Module):
    """Feed-forward of the leading dense blocks of MoE models."""

    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            prefix=add_prefix("up", prefix),
            parallel_group="attn_tp",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            hidden_states = seq_shard.gather(hidden_states)
        up, _ = self.up(hidden_states)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.down, relu2(up, fast_math=False))
        output, _ = self.down(relu2(up, fast_math=False))
        return output


class ErgoMoEFeedForward(nn.Module):
    """Sigmoid-routed ReLU-squared experts plus a shared expert. Each expert's
    output is RMS-normalized with its own scale before the weighted sum."""

    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        # An expert's output is normalized before the ranks' outputs are summed,
        # so an expert cannot be split across TP ranks.
        if get_parallel().moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        self.rms_norm_eps = config.rms_norm_eps
        self.attn_tp_size = get_parallel().attn_tp_size
        self.attn_tp_rank = get_parallel().attn_tp_rank
        self.allreduce_ep = (
            get_parallel().moe_ep_size > 1 and get_moe_a2a_backend().is_none()
        )
        if self.allreduce_ep and self.attn_tp_size != get_parallel().moe_ep_size:
            raise ValueError(
                "Ergo all-reduce EP (--moe-a2a-backend none) needs every EP rank "
                "to hold all tokens: use attention TP over the whole EP group "
                "(no attention DP)."
            )
        num_local_experts = num_experts // get_parallel().moe_ep_size
        self.first_local_expert_id = get_parallel().moe_ep_rank * num_local_experts
        self.end_local_expert_id = self.first_local_expert_id + num_local_experts
        self.global_topk_ids = (
            get_moe_runner_backend().is_flashinfer_mxfp4()
            or get_moe_runner_backend().is_aiter()
        ) and get_parallel().moe_ep_size > 1

        self.gate_kernel = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.bfloat16)
        )
        self.router_bias = nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
        self.topk_router = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=self.router_bias,
            routed_scaling_factor=config.moe_routed_scaling_factor,
            apply_routed_scaling_factor_on_output=True,
            output_format=TopKOutputFormat.STANDARD,
        )
        self.quantize_experts_on_load = _quantizes_experts_on_load(quant_config)
        # Experts return one unweighted row per route; `_finalize_routes`
        # normalizes each before the dispatcher sums a token's routes.
        self.experts = FusedMoE(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=(
                _as_serialized_mxfp8(quant_config)
                if self.quantize_experts_on_load
                else quant_config
            ),
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            is_gated=False,
            inplace=False,
            no_combine=True,
            no_combine_rows=True,
        )
        self.expert_output_norm = ErgoNormScale((num_experts, hidden_size))
        self.routed_scaling_factor = config.moe_routed_scaling_factor
        self.persistent_experts: Optional[ErgoPersistentExpertsWeights] = None
        if (
            self.allreduce_ep
            and isinstance(quant_config, Mxfp4Config)
            and quant_config.is_checkpoint_mxfp4_serialized
            and ergo_persistent_experts_supported(
                hidden_size=hidden_size,
                intermediate_size=config.moe_intermediate_size,
                num_experts=num_experts,
                top_k=config.num_experts_per_tok,
                ep_size=get_parallel().moe_ep_size,
            )
        ):
            self.persistent_experts = ErgoPersistentExpertsWeights(
                rank=get_parallel().moe_ep_rank,
                windows=envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get(),
            )
        # Sharded along the intermediate dim, the attention TP group reduces the
        # output before it is normalized; otherwise every rank holds it whole.
        shard_shared_expert = (
            get_parallel().enable_shared_experts_attn_tp and self.attn_tp_size > 1
        )
        self.shard_shared_expert = shard_shared_expert
        shared_parallel_group = "attn_tp" if shard_shared_expert else "replicated"
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            prefix=add_prefix("shared_up_proj", prefix),
            parallel_group=shared_parallel_group,
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            prefix=add_prefix("shared_down_proj", prefix),
            parallel_group=shared_parallel_group,
            use_dp_attention_reduce=shard_shared_expert,
        )
        replicate = shard_shared_expert and _PREFILL_REPLICATED_SHARED_EXPERT
        dtype = self.shared_up_proj.weight.dtype
        shared_size = config.shared_intermediate_size
        self.register_buffer(
            "prefill_shared_up",
            torch.empty(shared_size, hidden_size, dtype=dtype) if replicate else None,
            persistent=False,
        )
        self.register_buffer(
            "prefill_shared_down",
            torch.empty(hidden_size, shared_size, dtype=dtype) if replicate else None,
            persistent=False,
        )
        self.shared_expert_output_norm = ErgoNormScale((hidden_size,))

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            return self._seq_parallel_forward(hidden_states, seq_shard)
        shared, routed = self.forward_parts(hidden_states, forward_batch)
        shared_normed = _rms_norm_rows_(
            shared, self.shared_expert_output_norm.scale, self.rms_norm_eps
        )
        return (routed.float() + shared_normed.float()).to(hidden_states.dtype)

    def forward_parts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Preserve prefill reduction order and avoid doubling large messages.
        combine_shared = self.shard_shared_expert and (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        )
        shared, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(
            relu2(shared, fast_math=False), skip_all_reduce=combine_shared
        )
        if self.allreduce_ep and self._use_persistent_experts(
            hidden_states, forward_batch
        ):
            routed, shared_sum = forward_ergo_persistent_experts(
                weights=self.persistent_experts,
                hidden_states=hidden_states,
                router_logits=self.compute_router_logits(hidden_states),
                router_bias=self.router_bias,
                shared_partial=shared if combine_shared else None,
                routed_scaling_factor=self.routed_scaling_factor,
                eps=self.rms_norm_eps,
            )
            if combine_shared:
                shared = shared_sum
        elif self.allreduce_ep:
            routed = self._routed_experts(hidden_states)
            shared, routed = self._reduce_allreduce_ep(
                shared, routed, combine_shared=combine_shared
            )
        elif self.attn_tp_size == 1:
            routed = self._routed_experts(hidden_states)
        else:
            # Every rank of an attention TP group holds the same tokens, so each
            # routes an equal slice of them and the group gathers the slices.
            num_tokens = hidden_states.shape[0]
            slice_size = -(-num_tokens // self.attn_tp_size)
            first_token = self.attn_tp_rank * slice_size
            routed_slice = self._routed_experts(
                hidden_states[first_token : first_token + slice_size]
            )
            shared, routed = self._gather_routed_slices(
                shared,
                routed_slice,
                num_tokens=num_tokens,
                slice_size=slice_size,
                first_token=first_token,
                combine_shared=combine_shared,
            )
        return shared, routed

    def _use_persistent_experts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> bool:
        if self.persistent_experts is None or not 1 <= hidden_states.shape[0] <= 8:
            return False
        mode = forward_batch.forward_mode
        return mode.is_decode() or mode.is_target_verify()

    def _seq_parallel_forward(
        self, hidden_states: torch.Tensor, seq_shard: _SeqShard
    ) -> torch.Tensor:
        replicated_shared = self.prefill_shared_up is not None
        all_rows = (
            seq_shard.gather(hidden_states)
            if (self.shard_shared_expert and not replicated_shared) or self.allreduce_ep
            else None
        )
        if replicated_shared:
            shared = F.linear(
                relu2(F.linear(hidden_states, self.prefill_shared_up), fast_math=False),
                self.prefill_shared_down,
            )
        elif self.shard_shared_expert:
            shared, _ = self.shared_up_proj(all_rows)
            shared = seq_shard.row_parallel(
                self.shared_down_proj, relu2(shared, fast_math=False)
            )
        else:
            shared, _ = self.shared_up_proj(hidden_states)
            shared, _ = self.shared_down_proj(relu2(shared, fast_math=False))
        if self.allreduce_ep:
            routed = seq_shard.reduce_scatter(
                self._routed_experts(all_rows[: seq_shard.num_tokens])
            )
        else:
            routed = seq_shard.pad_rows(
                self._routed_experts(hidden_states[: seq_shard.num_real_rows])
            )
        return fused_rmsnorm(
            shared,
            self.shared_expert_output_norm.scale,
            self.rms_norm_eps,
            residual=routed,
        ).to(hidden_states.dtype)

    def _reduce_allreduce_ep(
        self,
        shared: torch.Tensor,
        routed: torch.Tensor,
        *,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        group = get_parallel().attn_tp_group
        num_tokens = routed.shape[0]
        if combine_shared:
            with use_symmetric_memory(group):
                combined = shared.new_empty((2 * num_tokens, shared.shape[-1]))
            pack_shared_routed(combined, shared, routed, 0)
            if num_tokens:
                combined = group.all_reduce(combined)
            return combined[:num_tokens], combined[num_tokens:]
        if num_tokens:
            routed = group.all_reduce(routed)
        return shared, routed

    def _gather_routed_slices(
        self,
        shared: torch.Tensor,
        routed_slice: torch.Tensor,
        *,
        num_tokens: int,
        slice_size: int,
        first_token: int,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_tokens == 0:
            return shared, routed_slice
        group = get_parallel().attn_tp_group
        if combine_shared:
            # Keep shared partials separate until after reduction: RMSNorm
            # is nonlinear, while routed token slices have disjoint owners.
            with use_symmetric_memory(group):
                combined = shared.new_empty((2 * num_tokens, shared.shape[-1]))
            pack_shared_routed(combined, shared, routed_slice, first_token)
            combined = group.all_reduce(combined)
            return combined[:num_tokens], combined[num_tokens:]
        if routed_slice.shape[0] == slice_size:
            padded_slice = routed_slice
        else:
            padded_slice = routed_slice.new_zeros((slice_size, routed_slice.shape[-1]))
            padded_slice[: routed_slice.shape[0]] = routed_slice
        routed = group.all_gather(padded_slice, dim=0)[:num_tokens]
        return shared, routed

    def _routed_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # DeepEP v2 reads prefill receive counts on the host between graph segments.
        if is_in_breakable_cuda_graph() and get_moe_a2a_backend().is_deepep_v2():
            routed = torch.empty_like(hidden_states)
            self._run_routed_experts_into(hidden_states, routed)
            return routed
        return self._run_routed_experts(hidden_states)

    @eager_on_graph
    def _run_routed_experts_into(
        self, hidden_states: torch.Tensor, routed: torch.Tensor
    ) -> None:
        # Graph capture and warmup clear the extend flag the dispatcher reads.
        saved_is_extend_in_batch = get_is_extend_in_batch()
        set_is_extend_in_batch(True)
        try:
            routed.copy_(self._run_routed_experts(hidden_states))
        finally:
            set_is_extend_in_batch(saved_is_extend_in_batch)

    def compute_router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _router_logits(hidden_states, self.gate_kernel)

    def _run_routed_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits = self.compute_router_logits(hidden_states)
        topk_output = self.topk_router(hidden_states, router_logits)
        dispatcher = self.experts.dispatcher
        dispatch_output = dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        routes = self.experts.run_moe_core(dispatch_output=dispatch_output)
        return dispatcher.combine(
            combine_input=self._finalize_routes(dispatch_output, routes)
        )

    def _local_expert_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if not self.global_topk_ids:
            return topk_ids.to(torch.int32)
        local = topk_ids.to(torch.int32) - self.first_local_expert_id
        num_local = self.end_local_expert_id - self.first_local_expert_id
        return torch.where((local >= 0) & (local < num_local), local, -1)

    def _finalize_routes(
        self,
        dispatch_output: DispatchOutput,
        routes: CombineInput,
    ) -> CombineInput:
        expert_scales = self.expert_output_norm.scale[
            self.first_local_expert_id : self.end_local_expert_id
        ]
        if isinstance(routes, StandardCombineInput):
            local_topk = dispatch_output.topk_output
            if routes.route_index is not None:
                return StandardCombineInput(
                    hidden_states=expert_rmsnorm_weighted_sum_indexed(
                        routes.hidden_states,
                        routes.route_index,
                        self._local_expert_ids(local_topk.topk_ids),
                        local_topk.topk_weights.float(),
                        expert_scales,
                        self.rms_norm_eps,
                    )
                )
            return StandardCombineInput(
                hidden_states=expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    self._local_expert_ids(local_topk.topk_ids),
                    local_topk.topk_weights.float(),
                    expert_scales,
                    self.rms_norm_eps,
                )
            )
        assert isinstance(routes, DeepEPv2CombineInput)
        if routes.routewise_layout == RoutewiseLayout.TOKEN_TOPK:
            # [num_received_tokens, top_k, hidden]; -1 marks a route to another
            # rank's expert.
            return DeepEPv2CombineInput(
                expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    dispatch_output.topk_ids.to(torch.int32),
                    routes.topk_weights.float(),
                    expert_scales,
                    self.rms_norm_eps,
                ),
                routes.topk_weights,
            )
        # [num_route_rows, hidden] in expanded order: expert e's routes run from
        # its aligned start up to psum[e], and the combine skips other rows.
        expert_rmsnorm_masked_inplace(
            routes.hidden_states,
            dispatch_output.psum_num_recv_tokens_per_expert,
            expert_scales,
            self.rms_norm_eps,
            alignment=dispatch_output.expert_alignment,
            token_programs=min(32, max(8, -(-dispatch_output.expected_m // 32))),
            route_weights=routes.topk_weights.float(),
        )
        return DeepEPv2CombineInput(routes.hidden_states, None)


class ErgoRMSNorm(nn.Module):
    """RMSNorm computed and returned in fp32."""

    def __init__(self, normalized_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states.float(), self.weight.shape, self.weight, self.eps
        )


class ErgoNormScale(nn.Module):
    """Holds a norm weight under the checkpoint's `<name>.scale`."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    """Learned variance-preserving blend of a branch into the residual stream."""

    _direct_weight_update_error = (
        "ErgoResidual caches derived coefficients and requires checkpoint-format "
        "weight updates to refresh them; load_format='direct' is not supported."
    )

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.branch_coefficient * branch + self.residual_coefficient * residual

    def refresh_coefficients(self) -> None:
        scale = self.scale.data
        sigmoid = torch.sigmoid(scale)
        # Write in place: CUDA graphs captured at startup read these buffers'
        # addresses, so rebinding them would leave graphs on stale memory after
        # an online weight update.
        self.branch_coefficient.copy_(sigmoid)
        # sqrt(1 - sigmoid^2), rewritten for large scales where it cancels.
        self.residual_coefficient.copy_(
            torch.where(
                scale < 1.0,
                torch.sqrt(1.0 - sigmoid * sigmoid),
                sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
            )
        )


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _make_feed_forward(
    config: ErgoConfig,
    *,
    layer_id: int,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> nn.Module:
    if not config.num_experts:
        return ErgoSwiGLUFeedForward(config, prefix=prefix)
    if layer_id < config.num_dense_blocks:
        return ErgoReluSquaredFeedForward(config, prefix=prefix)
    return ErgoMoEFeedForward(
        config, layer_id=layer_id, quant_config=quant_config, prefix=prefix
    )


def _quantizes_experts_on_load(quant_config: Optional[QuantizationConfig]) -> bool:
    """Online MXFP8 under DeepGEMM takes canonical FP8 data and UE8M0 scales
    written slab by slab in `_load_experts` (avoids holding BF16 experts alongside
    the rest of the model)."""
    return (
        isinstance(quant_config, Fp8Config)
        and quant_config.use_mxfp8
        and not quant_config.is_checkpoint_fp8_serialized
        and get_moe_runner_backend().is_deep_gemm()
    )


def _as_serialized_mxfp8(quant_config: Fp8Config) -> Fp8Config:
    serialized = copy.copy(quant_config)
    serialized.is_checkpoint_fp8_serialized = True
    return serialized


def _blend_branch(
    branch: torch.Tensor,
    residual_stream: torch.Tensor,
    *,
    branch_norm: ErgoRMSNorm,
    blend: ErgoResidual,
    next_norm: ErgoRMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend the normed `branch` into the fp32 residual stream. Returns the new
    residual stream and `next_norm` of it in the branch's dtype."""
    # An idle DP rank has no rows, and the kernel cannot launch an empty grid.
    if branch.shape[0] == 0:
        residual_stream = blend(branch_norm(branch), residual_stream)
        return residual_stream, next_norm(residual_stream).to(branch.dtype)
    return ergo_norm_residual_norm(
        branch,
        residual_stream,
        branch_norm_weight=branch_norm.weight,
        branch_coefficient=blend.branch_coefficient,
        residual_coefficient=blend.residual_coefficient,
        next_norm_weight=next_norm.weight,
        eps=branch_norm.eps,
    )


def _rms_norm_rows_(
    rows: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    # An idle DP rank has no rows, and the kernel cannot launch an empty grid.
    if rows.shape[0] == 0:
        return rows
    return fused_rmsnorm(rows, weight, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    names = set()
    for name, _ in model.named_parameters():
        if ".experts." in name:
            continue
        if name.endswith(_SHARED_EXPERT_WEIGHT_SUFFIXES):
            name = name.removesuffix(".weight")
        names.add(name)
    for name, module in model.named_modules():
        if isinstance(module, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(module)}
    return names


def _expert_stack_params(module: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    experts = module.experts
    params = {"up_proj": experts.w13_weight, "down_proj": experts.w2_weight}
    # Online MXFP8 allocates packed buffers but derives scales from BF16 slabs.
    if not module.quantize_experts_on_load and _is_quantized_stack(experts.w13_weight):
        if isinstance(experts.quant_method, Fp8MoEMethod):
            params |= {
                "up_proj_scale": experts.w13_weight_scale_inv,
                "down_proj_scale": experts.w2_weight_scale_inv,
            }
        elif isinstance(experts.quant_method, Mxfp4MoEMethod):
            params |= {
                "up_proj_scale": experts.w13_weight_scale,
                "down_proj_scale": experts.w2_weight_scale,
            }
        else:
            raise ValueError(
                f"Unsupported Ergo expert quantization: {type(experts.quant_method).__name__}"
            )
    return params


def _is_quantized_stack(param: torch.Tensor) -> bool:
    """MXFP8 (e4m3) and packed MXFP4 (two e2m1 per uint8) take a byte per element."""
    return param.element_size() == 1


def _load_checkpoint_weight(
    module: nn.Module, *, leaf_name: str, weight: torch.Tensor
) -> None:
    if isinstance(module, QKVParallelLinear):
        num_q_rows = module.total_num_heads * module.head_size
        num_kv_rows = module.total_num_kv_heads * module.head_size
        q, k, v = weight.split([num_q_rows, num_kv_rows, num_kv_rows], dim=0)
        for shard_id, shard in (("q", q), ("k", k), ("v", v)):
            module.weight_loader(module.weight, shard, shard_id)
    elif isinstance(module, MergedColumnParallelLinear):
        for shard_id, shard in enumerate(weight.chunk(2, dim=0)):
            module.weight_loader(module.weight, shard, shard_id)
    elif isinstance(
        module,
        (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding),
    ):
        module.weight_loader(module.weight, weight)
    elif leaf_name in ("shared_up_proj", "shared_down_proj"):
        # [in, out] in the checkpoint.
        linear = getattr(module, leaf_name)
        linear.weight_loader(linear.weight, weight.t())
        replicated = (
            module.prefill_shared_up
            if leaf_name == "shared_up_proj"
            else module.prefill_shared_down
        )
        if replicated is not None:
            replicated.copy_(weight.t())
    elif leaf_name == "gate_kernel":
        # [hidden, num_experts] in the checkpoint.
        module.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(module, leaf_name)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo weight {leaf_name} has shape {tuple(weight.shape)}, "
                f"expected {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _split_expert_slab_name(checkpoint_name: str) -> tuple[str, int]:
    """`<stack>[first:end]` names experts [first, end) of an expert stack;
    returns the stack's name and `first` (0 for any other name)."""
    slab = re.fullmatch(r"(.+)\[(\d+):\d+\]", checkpoint_name)
    if slab is None:
        return checkpoint_name, 0
    return slab.group(1), int(slab.group(2))


def _load_experts(
    module: ErgoMoEFeedForward,
    *,
    leaf_name: str,
    experts: torch.Tensor,
    first_expert_id: int,
) -> range:
    """Copy the experts of this rank out of `experts`, which holds experts
    `first_expert_id` onwards. BF16 stacks are [experts, in, out]; packed
    weights and scales already have the input dimension last.
    Returns the IDs of the local experts copied.

    Other ranks' experts are never read, which matters for memory-mapped
    checkpoints."""
    param = _expert_stack_params(module)[leaf_name]
    stack = param.data
    if not module.quantize_experts_on_load and experts.dtype != param.dtype:
        raise ValueError(
            f"Ergo expert stack {leaf_name} is {experts.dtype}, expected {param.dtype}"
        )
    first_id = max(first_expert_id, module.first_local_expert_id)
    end_id = min(first_expert_id + experts.shape[0], module.end_local_expert_id)
    if first_id >= end_id:
        return range(0)
    local_slice = slice(
        first_id - module.first_local_expert_id, end_id - module.first_local_expert_id
    )
    source_slice = slice(first_id - first_expert_id, end_id - first_expert_id)
    local_experts = experts[source_slice]
    # Packed weights and UE8M0 scales already store the input dimension last.
    if module.quantize_experts_on_load or not _is_quantized_stack(param):
        local_experts = local_experts.transpose(1, 2)
    if not module.quantize_experts_on_load:
        stack[local_slice].copy_(local_experts)
        return range(first_id, end_id)
    scale = (
        module.experts.w13_weight_scale_inv
        if leaf_name == "up_proj"
        else module.experts.w2_weight_scale_inv
    )
    # Rounded to the experts' dtype first, as the copy into a BF16 stack would.
    local_experts = local_experts.to(
        param.device, module.experts.params_dtype
    ).contiguous()
    qweight, scale_u8 = mxfp8_group_quantize(
        local_experts.view(-1, local_experts.shape[-1])
    )
    stack[local_slice].copy_(qweight.view(local_experts.shape))
    scale.data[local_slice].copy_(scale_u8.view(scale.data[local_slice].shape))
    return range(first_id, end_id)


EntryClass = ErgoForCausalLM
