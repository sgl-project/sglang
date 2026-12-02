# SPDX-License-Identifier: Apache-2.0
"""Ergo dense and mixture-of-experts models.

The residual stream stays in fp32 and is rounded to the compute dtype only at
projection inputs, matching the trainer. Parameter names follow the checkpoint.
"""

from __future__ import annotations

import copy
import logging
import re
from typing import Iterable, Optional, Union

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
from sglang.kernels.ops.moe.prims_ts_routes import expert_rmsnorm_permuted_routes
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
    get_dp_global_num_tokens,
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
from sglang.srt.layers.moe.ergo_mega_moe import (
    allocate_ergo_mega_moe_buffer,
    check_ergo_mega_moe_parallelism,
    forward_ergo_mega_moe,
    forward_ergo_mega_moe_rows,
    use_ergo_jit_megamoe,
    use_ergo_mega_moe,
)
from sglang.srt.layers.moe.ergo_persistent_experts import (
    ErgoPersistentExpertsWeights,
    ergo_persistent_experts_supported,
    forward_ergo_persistent_experts,
    init_ergo_persistent_experts_runtime,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.host_backed_experts import host_backed_like
from sglang.srt.layers.moe.mega_moe import is_mega_moe_experts_ready
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    PermutedRoutes,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKOutputFormat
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
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.ergo_megamoe import (
    ergo_megamoe_token_cap,
    forward_ergo_megamoe,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)

_is_hip = is_hip()

_ROUTER_GEMV = envs.SGLANG_OPT_ERGO_ROUTER_GEMV.get()
# The MoE output norm and the post-FFN norm-blend-norm in one launch (bit-identical).
_FUSE_FFN_OUT_NORMS = envs.SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS.get()


def _router_logits(
    hidden_states: torch.Tensor, gate_kernel: torch.Tensor
) -> torch.Tensor:
    """fp32 router logits of bf16 [num_tokens, hidden] rows and the bf16 gate:
    bf16 x bf16 products are exact in fp32, so both paths match the trainer's fp32
    routing up to summation order. Small batches take the clustered GEMV
    (SGLANG_OPT_ERGO_ROUTER_GEMV), the rest a bf16 GEMM with fp32 output. On ROCm
    an fp32 GEMM of the exactly upcast operands."""
    if _is_hip:
        return torch.mm(hidden_states.float(), gate_kernel.float().t())
    if (
        _ROUTER_GEMV
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and gate_kernel.dtype == torch.bfloat16
        and router_gemv_covered(*hidden_states.shape, gate_kernel.shape[0])
    ):
        return router_gemv(hidden_states.contiguous(), gate_kernel)
    return linear_bf16_fp32(hidden_states, gate_kernel)


# SGLANG_OPT_ERGO_VR_GEMM_TABLE: Ergo TP8 dense BF16 GEMMs on VR200 (sm_107), measured
# with cold weights under CUDA-graph replay.
# Exact (m, n, k) -> FlashInfer cluster split-K (mma_m, mma_n, split_k, stages); decode
# rows are 5 x batch (DSpark block 4), and the DSpark draft's qkv shares wqkv's shape.
_VR_SPLITK_CLUSTER = {
    **{
        (m, 1024, 8192): t  # shared-expert up: 6.2 -> 2.6-3.5 us (TGV)
        for m, t in [(5, (64, 8, 8, 10)), (10, (64, 8, 4, 11))]
        + [(m, (64, 16, 4, 10)) for m in (15, 20, 25, 30)]
    },
    **{
        (m, 1280, 8192): t  # wqkv: 4.8-5.1 -> 3.0-3.8 us (cuBLAS)
        for m, t in [(4, (64, 8, 8, 10)), (5, (64, 8, 8, 10)), (8, (64, 8, 8, 10))]
        + [(m, (64, 16, 8, 12)) for m in (10, 12)]
        + [(m, (64, 16, 4, 10)) for m in (15, 16, 20, 24, 25, 28, 30, 32)]
    },
    **{
        (m, 4096, 8192): t  # dense block up: 7.8-9.6 -> 6.3-7.8 us
        for m, t in [(5, (128, 8, 4, 9)), (10, (128, 16, 4, 8))]
        + [(m, (64, 32, 2, 13)) for m in (15, 20, 25, 30)]
    },
}
# Exact (m, n, k) -> FlashInfer warp split-K (output_tile, token_tile, k_tile, stages, loaders).
_VR_SPLITK_WARP = {
    (5, 8192, 4096): (16, 8, 128, 8, 1),  # dense block down: 7.5 -> 6.3 us (TGV)
    (10, 8192, 4096): (16, 16, 128, 6, 1),
}


def _register_vr_gemm_table() -> bool:
    if not (envs.SGLANG_OPT_ERGO_VR_GEMM_TABLE.get() and current_arch().is_sm(10, 7)):
        return False
    register_bf16_splitk_tactics(cluster=_VR_SPLITK_CLUSTER, warp=_VR_SPLITK_WARP)
    return True


# Sequence-parallel extend (see `_SeqShard`); off unless asked for.
_PREFILL_SEQ_PARALLEL = envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()
_MEGA_MOE_SEQ_PARALLEL = envs.SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL.get()
_PREFILL_REPLICATED_SHARED_EXPERT = (
    envs.SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT.get()
    and (_PREFILL_SEQ_PARALLEL or _MEGA_MOE_SEQ_PARALLEL)
)
_PREFILL_SEQ_PARALLEL_MIN_TOKENS = max(
    1, envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get()
)
_prefill_seq_parallel_logged = False


class _SeqShard:
    """This rank's token rows of a sequence-parallel extend pass.

    The pass's `num_tokens` rows split into one contiguous slice of `rows` =
    ceil(num_tokens / size) per rank of the attention TP group, the last
    slices zero-padded. The fp32 residual stream and every norm stay on these
    rows: a row-parallel projection's partial sums are reduce-scattered onto
    them instead of all-reduced, and a column-parallel projection's input is
    all-gathered from them. Padding rows stay zero through every block (each
    branch maps a zero row to a zero row) and are dropped by the final gather.
    """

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
        # Rows holding tokens: the routed experts see only these, the same
        # slice the replicated path routes on this rank.
        self.num_real_rows = min(max(num_tokens - self.first_row, 0), self.rows)
        self.hidden_size = hidden_size
        # NVLS collectives on hidden-wide BF16 rows when the pass fits the
        # buffers; NCCL otherwise.
        self.multimem = (
            multimem
            if multimem is not None and multimem.fits(self.padded_tokens, hidden_size)
            else None
        )

    def shard(self, full: torch.Tensor) -> torch.Tensor:
        """This rank's rows of [num_tokens, ...] that every rank holds whole."""
        return self.pad_rows(full[self.first_row : self.first_row + self.num_real_rows])

    def pad_rows(self, local: torch.Tensor) -> torch.Tensor:
        """This rank's [num_real_rows, ...] zero-padded to [rows, ...]."""
        if local.shape[0] == self.rows:
            return local
        padded = local.new_zeros((self.rows, *local.shape[1:]))
        padded[: local.shape[0]] = local
        return padded

    def pad(self, full: torch.Tensor) -> torch.Tensor:
        """[num_tokens, ...] zero-padded to [padded_tokens, ...]."""
        if full.shape[0] == self.padded_tokens:
            return full
        padded = full.new_empty((self.padded_tokens, *full.shape[1:]))
        padded[: full.shape[0]] = full
        padded[full.shape[0] :].zero_()
        return padded

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """Every rank's rows, [padded_tokens, ...]; the first `num_tokens`
        are the pass's tokens in order. On the multimem path the result is a
        view that the next gather overwrites."""
        if (
            self.multimem is not None
            and local.dtype == torch.bfloat16
            and local.shape[-1] == self.hidden_size
        ):
            return self.multimem.all_gather(local)
        return layernorm_sp.all_gather_token_rows(local, group=self.group)

    def row_parallel(self, linear: RowParallelLinear, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the TP sum of `linear(x)`, where `x` holds every
        token (`num_tokens` or `padded_tokens` rows, padding zero). On the
        multimem path the GEMM writes its partial sums straight into the
        symmetric buffer the reduce-scatter reads."""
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
        """This rank's rows of the sum over ranks of [num_tokens or
        padded_tokens, ...]."""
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
        """The model's outputs for every token in order: the LM head and the
        draft model read all of them. The aux captures go in one gather,
        packed as the logits processor would pack them. NCCL: the outputs
        outlive the pass, so they cannot be views of the multimem buffers."""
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
    """The rows of this pass under SGLANG_ERGO_PREFILL_SEQ_PARALLEL (or, with
    MegaMoE, SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL), or None to keep every token on
    every rank. Every rank of the attention TP group runs the same batch, so
    all take the same decision."""
    if use_ergo_jit_megamoe():
        # The in-tree JIT MegaMoE (SGLANG_ERGO_MEGAMOE_IMPL=jit) has no rows-only
        # forward: its extends stay replicated whatever the knobs say.
        enabled = False
    elif use_ergo_mega_moe():
        # DeepGEMM MegaMoE must return this rank's rows only, which its own knob
        # turns on; SGLANG_ERGO_PREFILL_SEQ_PARALLEL alone keeps its extends
        # replicated.
        enabled = _MEGA_MOE_SEQ_PARALLEL
    else:
        enabled = _PREFILL_SEQ_PARALLEL
    if (
        not enabled
        # Extend only: decode, target verify, mixed and idle passes keep the
        # all-reduce path, and so do their CUDA graphs.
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
                "rank (min %d tokens, MegaMoE %s, multimem collectives %s)",
                num_tokens,
                seq_shard.rows,
                _PREFILL_SEQ_PARALLEL_MIN_TOKENS,
                use_ergo_mega_moe(),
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
        if config.num_experts:
            for layer_id in range(config.num_dense_blocks, config.num_hidden_layers):
                if _keeps_experts_in_host_memory(config, layer_id):
                    _validate_host_backed_experts(quant_config, layer_id=layer_id)
                    break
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
        if (_PREFILL_SEQ_PARALLEL or _MEGA_MOE_SEQ_PARALLEL) and not (
            is_dp_attention_enabled()
        ):
            # A collective: every rank makes the multimem buffers here, before
            # the KV cache is sized and CUDA graphs are captured.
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
        num_loaded_local_experts: dict[str, int] = {}
        for checkpoint_name, weight in weights:
            name, first_expert_id = _split_expert_slab_name(checkpoint_name)
            # Checkpoint names address the transformer body from the root.
            if not name.startswith("output."):
                name = f"model.{name}"
            if name not in expected_names:
                raise ValueError(
                    f"Unexpected Ergo checkpoint weight: {checkpoint_name}"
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
                num_loaded_local_experts[name] = num_loaded_local_experts.get(
                    name, 0
                ) + _load_experts(
                    module,
                    leaf_name=leaf_name,
                    experts=weight,
                    first_expert_id=first_expert_id,
                )
            else:
                _load_checkpoint_weight(module, leaf_name=leaf_name, weight=weight)
                loaded_names.add(name)
        for name, num_loaded in num_loaded_local_experts.items():
            num_local_experts = self.get_submodule(
                name.rpartition(".")[0]
            ).experts.num_local_experts
            if num_loaded != num_local_experts:
                raise ValueError(
                    f"Ergo checkpoint has {num_loaded} of this rank's "
                    f"{num_local_experts} experts for {name}"
                )
            loaded_names.add(name)
        missing_names = sorted(expected_names - loaded_names)
        if missing_names:
            raise ValueError(f"Missing Ergo checkpoint weights: {missing_names[:10]}")
        self.post_load_weights()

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
        """The runner's window: what the window pool keeps per request and what
        decode reads. A local layer attends to its token and the
        `local_attention_window - 1` before it (its RadixAttention window). ROCm's
        Triton backend decodes over the last `window` keys rather than
        `window + 1`, so there the runner's window is the whole
        `local_attention_window`; extend still masks by the layer's window."""
        if _is_hip:
            return self.config.local_attention_window
        return self.config.local_attention_window - 1

    @property
    def capture_aux_hidden_states(self) -> bool:
        return bool(self.model.aux_capture_layer_ids)

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= layer_id < len(self.model.layers) for layer_id in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)

    def _resolve_uniform_megamoe_layer(self) -> Optional[ErgoMoEFeedForward]:
        moe_layers = [
            (layer_id, layer.feed_forward)
            for layer_id, layer in enumerate(self.model.layers)
            if isinstance(layer.feed_forward, ErgoMoEFeedForward)
        ]
        if not moe_layers:
            return None
        parallel = get_parallel()
        first_active = next((moe for _, moe in moe_layers if moe.use_megamoe), None)
        if first_active is None or first_active.attn_tp_size != parallel.moe_ep_size:
            return None

        ready_layers: list[int] = []
        unready_layers: list[int] = []
        for layer_id, moe in moe_layers:
            if moe.use_megamoe and is_mega_moe_experts_ready(moe.experts):
                ready_layers.append(layer_id)
            else:
                unready_layers.append(layer_id)
        if ready_layers and unready_layers:
            raise ValueError(
                "Mixed Ergo MegaMoE and fallback MoE layer readiness is unsupported "
                f"with --moe-a2a-backend megamoe on attn_tp_rank={parallel.attn_tp_rank}, "
                f"moe_ep_rank={parallel.moe_ep_rank}: ready_layers={ready_layers}, "
                f"unready_layers={unready_layers} (cannot share a single "
                "sharded/global num_token_non_padded graph slot)."
            )
        return first_active

    def attn_tp_sequence_sharded(self, num_tokens: int) -> bool:
        moe = self._resolve_uniform_megamoe_layer()
        if moe is None:
            return True
        return moe.uses_megamoe_for_tokens(num_tokens)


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
        """`attention_input` is `attention_norm` of the residual stream in the
        compute dtype. Returns the new residual stream and `next_norm` of it in
        the compute dtype, the input of whatever follows this block. With
        `seq_shard`, all three hold this rank's rows only."""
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
            _FUSE_FFN_OUT_NORMS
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


# Each removes small ATen / Triton launches from the decode graph and is
# bit-identical to the path it replaces by construction. All off unless asked
# for.
#
# Normalize q and k heads straight from the strided QKV output in one launch
# (replaces 2 `.contiguous()` copies and 2 norm launches per attention layer).
_FUSE_QK_NORM = envs.SGLANG_ERGO_FUSE_QK_NORM.get()
# Decode and target verify with an FP8 KV cache on trtllm_mha: the q/k norm also
# applies RoPE (sliding-window layers), quantizes Q to FP8 and stores K/V into the
# cache (replaces the norm, RoPE and fused FP8 store launches; bit-identical).
_FUSE_QK_NORM_ROPE_KV = envs.SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV.get()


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
            # This rank's rows in, this rank's rows of the output out; the
            # heads in between see every token.
            hidden_states = seq_shard.gather(hidden_states)[: seq_shard.num_tokens]
        # An idle DP rank runs an empty batch, which RoPE cannot reshape. Every
        # rank of its attention TP group is idle with it, so none waits on `wo`.
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        q_size = self.wqkv.q_proj_shard_size
        kv_size = self.wqkv.kv_proj_shard_size
        if _FUSE_QK_NORM_ROPE_KV:
            q = self._norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                attention_output = self.attn(
                    q, None, None, forward_batch, save_kv_cache=False
                )
                output, _ = self.wo(attention_output)
                return output
        if _FUSE_QK_NORM:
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

    def _norm_rope_store_kv(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """Q (FP8 for trtllm-gen) normed and rotated, with K/V already in the
        cache; None when the backend would not store them on its fused FP8 path."""
        rope = self.rotary_emb
        # The kernel's RoPE is apply_rope_with_cos_sin_cache_inplace's (GPT-J pairs,
        # full-width rotation, fp32 table).
        if rope is not None and not (
            type(rope) is RotaryEmbedding
            and not rope.is_neox_style
            and not rope.use_fallback_kernel
            and rope.rotary_dim == self.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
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
        if target is None:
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
        """RMS-normalize each head of [num_tokens, num_heads * head_dim]."""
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
        # In-tree JIT MegaMoE (default: SGLANG_ERGO_MEGAMOE_IMPL=jit); DeepGEMM
        # MegaMoE (SGLANG_ERGO_MEGAMOE_IMPL=deepgemm) is `use_mega_moe` below.
        self.use_megamoe = get_parallel().moe_ep_size > 1 and use_ergo_jit_megamoe()
        if self.allreduce_ep and self.attn_tp_size != get_parallel().moe_ep_size:
            raise ValueError(
                "Ergo all-reduce EP (--moe-a2a-backend none) needs every EP rank "
                "to hold all tokens: use attention TP over the whole EP group "
                "(no attention DP)."
            )
        # DeepGEMM MegaMoE runs dispatch, the experts, their norms and the combine
        # in one kernel (layers/moe/ergo_mega_moe.py).
        self.use_mega_moe = use_ergo_mega_moe()
        if self.use_mega_moe:
            check_ergo_mega_moe_parallelism()
        num_local_experts = num_experts // get_parallel().moe_ep_size
        self.first_local_expert_id = get_parallel().moe_ep_rank * num_local_experts
        self.end_local_expert_id = self.first_local_expert_id + num_local_experts
        # flashinfer_mxfp4 keeps the dispatcher's global expert ids (its kernel
        # takes the local offset); the route finalizer indexes local experts.
        self.global_topk_ids = (
            get_moe_runner_backend().is_flashinfer_mxfp4()
            and get_parallel().moe_ep_size > 1
        )

        # The trainer routes in fp32 with bf16-rounded router weights. Held in
        # bf16 (lossless for bf16-rounded values): bf16 x bf16 products are exact
        # in fp32, so a tensor-core GEMM with fp32 accumulation computes the same
        # logits as an fp32 GEMM up to summation order.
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
        keep_experts_in_host = _keeps_experts_in_host_memory(config, layer_id)
        if keep_experts_in_host:
            _validate_host_backed_experts(quant_config, layer_id=layer_id)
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
        # The CPU tensors of the expert stacks kept in host memory, by checkpoint
        # name; `_load_experts` writes those stacks through them.
        self.host_expert_weights: dict[str, torch.Tensor] = {}
        if keep_experts_in_host:
            ep_rank = get_parallel().moe_ep_rank
            for leaf_name, param in (
                ("up_proj", self.experts.w13_weight),
                ("down_proj", self.experts.w2_weight),
            ):
                param.data, self.host_expert_weights[leaf_name] = host_backed_like(
                    param.data,
                    context=f"rank={ep_rank}, layer={layer_id}, stack={leaf_name}",
                )
            self.experts._has_host_backed_weights = True
            # FusedMoE allocated these stacks in GPU memory first. Give that
            # memory back now: left in the allocator's cache, one layer's worth
            # after another fills the GPU while the model is still being built.
            torch.cuda.empty_cache()
        self.expert_output_norm = ErgoNormScale((num_experts, hidden_size))
        self.routed_scaling_factor = config.moe_routed_scaling_factor
        # Decode steps of <= 8 rows on the persistent experts kernel; its own window of expert copies.
        self.persistent_experts: Optional[ErgoPersistentExpertsWeights] = None
        if (
            self.allreduce_ep
            and not self.use_mega_moe
            and isinstance(self.experts.quant_method, Mxfp4MoEMethod)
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
        # The whole shared expert too, [out, in], for this rank's rows of a
        # sequence-parallel extend; None unless that knob is on.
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
        return fused_rmsnorm(
            shared,
            self.shared_expert_output_norm.scale,
            self.rms_norm_eps,
            residual=routed,
        ).to(hidden_states.dtype)

    def forward_parts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The shared expert's output before its norm and the routed experts'
        sum, both [num_tokens, hidden]; `forward` is the norm of the first plus
        the second."""
        # Preserve prefill reduction order and avoid doubling large messages.
        # MegaMoE returns the routed rows already gathered, so the shared expert
        # reduces on its own.
        combine_shared = (
            self.shard_shared_expert
            and not self.use_mega_moe
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
        )
        shared, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(
            relu2(shared, fast_math=False), skip_all_reduce=combine_shared
        )
        if self.use_mega_moe:
            routed = forward_ergo_mega_moe(self, hidden_states)
        elif self.allreduce_ep and self._use_persistent_experts(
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
        elif self.use_megamoe:
            shared, routed = self._forward_megamoe_or_fallback(
                hidden_states,
                shared,
                forward_batch,
                combine_shared=combine_shared,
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

    def allocate_mega_moe_buffer(self):
        """MegaMoE's symmetric buffer, created before the KV cache is sized
        (`allocate_mega_moe_buffers`); None without MegaMoE."""
        return allocate_ergo_mega_moe_buffer(self)

    def _seq_parallel_forward(
        self, hidden_states: torch.Tensor, seq_shard: _SeqShard
    ) -> torch.Tensor:
        """`forward` of this rank's rows of a sequence-parallel extend pass."""
        replicated_shared = self.prefill_shared_up is not None
        all_rows = (
            seq_shard.gather(hidden_states)
            if (self.shard_shared_expert and not replicated_shared) or self.allreduce_ep
            else None
        )
        if replicated_shared:
            # The whole shared expert on this rank's rows: nothing to gather or
            # reduce.
            shared = F.linear(
                relu2(F.linear(hidden_states, self.prefill_shared_up), fast_math=False),
                self.prefill_shared_down,
            )
        elif self.shard_shared_expert:
            # Sharded along the intermediate dim, the shared expert sees every
            # token and its partial sums are reduce-scattered onto the rows.
            shared, _ = self.shared_up_proj(all_rows)
            shared = seq_shard.row_parallel(
                self.shared_down_proj, relu2(shared, fast_math=False)
            )
        else:
            shared, _ = self.shared_up_proj(hidden_states)
            shared, _ = self.shared_down_proj(relu2(shared, fast_math=False))
        if self.use_mega_moe:
            # This rank's rows in, this rank's rows out: the slice the replicated
            # path routes, with no broadcast of the result.
            routed = forward_ergo_mega_moe_rows(
                self, hidden_states, seq_shard.num_real_rows
            )
        elif self.allreduce_ep:
            # Every rank runs its own experts on every token; the partial sums
            # are reduce-scattered onto the rows instead of all-reduced.
            routed = seq_shard.reduce_scatter(
                self._routed_experts(all_rows[: seq_shard.num_tokens])
            )
        else:
            # Each rank routes its own rows, the slice the replicated path
            # routes, and keeps the result: nothing to gather.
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
        group = get_parallel().attn_tp_group
        if combine_shared:
            # Keep shared partials separate until after reduction: RMSNorm
            # is nonlinear, while routed token slices have disjoint owners.
            with use_symmetric_memory(group):
                combined = shared.new_empty((2 * num_tokens, shared.shape[-1]))
            pack_shared_routed(combined, shared, routed_slice, first_token)
            if num_tokens:
                combined = group.all_reduce(combined)
            return combined[:num_tokens], combined[num_tokens:]
        if routed_slice.shape[0] == slice_size:
            padded_slice = routed_slice
        else:
            padded_slice = routed_slice.new_zeros((slice_size, routed_slice.shape[-1]))
            padded_slice[: routed_slice.shape[0]] = routed_slice
        routed = group.all_gather(padded_slice, dim=0)[:num_tokens]
        return shared, routed

    def uses_megamoe_for_tokens(self, num_tokens: int) -> bool:
        return (
            is_mega_moe_experts_ready(self.experts)
            and -(-num_tokens // self.attn_tp_size) <= ergo_megamoe_token_cap()
        )

    def _forward_megamoe_or_fallback(
        self,
        hidden_states: torch.Tensor,
        shared: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        dp_enabled = is_dp_attention_enabled()
        if not dp_enabled and num_tokens == 0:
            return shared, hidden_states

        dp_counts = get_dp_global_num_tokens() if dp_enabled else None
        max_group_tokens = max(dp_counts) if dp_counts else num_tokens
        max_slice = -(-max_group_tokens // self.attn_tp_size)
        cap = ergo_megamoe_token_cap()
        if self.uses_megamoe_for_tokens(max_group_tokens):
            global_num_tokens: Optional[int]
            if dp_enabled:
                global_num_tokens = (
                    None
                    if not dp_counts or get_is_capture_mode()
                    else min(
                        int(sum(dp_counts)),
                        get_parallel().moe_ep_size * cap,
                    )
                )
            else:
                global_num_tokens = num_tokens

            if self.attn_tp_size == 1:
                routed = forward_ergo_megamoe(
                    self, hidden_states, global_num_tokens=global_num_tokens
                )
                return shared, routed

            slice_size = -(-num_tokens // self.attn_tp_size)
            first_token = self.attn_tp_rank * slice_size
            routed_slice = forward_ergo_megamoe(
                self,
                hidden_states[first_token : first_token + slice_size],
                global_num_tokens=global_num_tokens,
            )
            return self._gather_routed_slices(
                shared,
                routed_slice,
                num_tokens=num_tokens,
                slice_size=slice_size,
                first_token=first_token,
                combine_shared=combine_shared,
            )

        if self.attn_tp_size != get_parallel().moe_ep_size:
            raise ValueError(
                f"Ergo MegaMoE per-rank slice ({max_slice} tokens) exceeds "
                f"capacity ({cap}) on ep_rank={get_parallel().moe_ep_rank} with "
                "attention DP enabled (no all-reduce fallback); raise "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK."
            )
        w13_shape = tuple(self.experts.w13_weight.shape)
        w2_shape = tuple(self.experts.w2_weight.shape)
        if len(w13_shape) != 3 or len(w2_shape) != 3:
            raise ValueError(
                "Ergo MegaMoE oversized-prefill fallback requires 3D expert weights "
                f"on ep_rank={get_parallel().moe_ep_rank}; got "
                f"w13_weight.shape={w13_shape}, w2_weight.shape={w2_shape} "
                f"(max_slice={max_slice}, cap={cap})."
            )
        # Fallback routes un-sliced rows; pass the global count so eager callers
        # do not mask with a sharded count (CG leaves it None and uses the slot).
        routed = self._routed_experts(
            hidden_states,
            num_token_non_padded=forward_batch.global_num_token_non_padded,
        )
        return self._reduce_allreduce_ep(shared, routed, combine_shared=combine_shared)

    def _routed_experts(
        self,
        hidden_states: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The routed experts' output for these tokens, [num_tokens, hidden].
        num_token_non_padded: the real-row count when it differs from the batch's
        (the oversized MegaMoE fallback routes the whole un-sliced batch)."""
        # DeepEP v2 sizes an extend's receive layout on the host, so a breakable
        # graph runs the routed experts between its captured segments.
        if is_in_breakable_cuda_graph() and get_moe_a2a_backend().is_deepep_v2():
            routed = torch.empty_like(hidden_states)
            self._run_routed_experts_into(hidden_states, routed)
            return routed
        return self._run_routed_experts(
            hidden_states, num_token_non_padded=num_token_non_padded
        )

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

    def _run_routed_experts(
        self,
        hidden_states: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        router_logits = self.compute_router_logits(hidden_states)
        topk_output = self.topk_router(
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
        )
        dispatcher = self.experts.dispatcher
        dispatch_output = dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        routes = self.experts.run_moe_core(dispatch_output=dispatch_output)
        return dispatcher.combine(
            combine_input=self._finalize_routes(dispatch_output, routes, topk_output)
        )

    def _local_expert_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """The routes' expert ids on this rank as int32, -1 for another rank's."""
        if not self.global_topk_ids:
            return topk_ids.to(torch.int32)
        local = topk_ids.to(torch.int32) - self.first_local_expert_id
        num_local = self.end_local_expert_id - self.first_local_expert_id
        return torch.where((local >= 0) & (local < num_local), local, -1)

    def _finalize_routes(
        self,
        dispatch_output: DispatchOutput,
        routes: Union[CombineInput, PermutedRoutes],
        topk_output: StandardTopKOutput,
    ) -> CombineInput:
        """Normalize and weight each route's expert output, in the layout the
        dispatcher combines."""
        expert_scales = self.expert_output_norm.scale[
            self.first_local_expert_id : self.end_local_expert_id
        ]
        if isinstance(routes, PermutedRoutes):
            # flashinfer_prims_ts (all-reduce EP): rows in the runner's
            # expert-grouped order, indexed per route of the token rows.
            finalized = expert_rmsnorm_permuted_routes(
                routes.hidden_states,
                routes.route_rows,
                routes.route_experts,
                routes.route_weights,
                expert_scales,
                self.rms_norm_eps,
                top_k=routes.top_k,
                num_out_rows=routes.num_out_rows,
            )
            return StandardCombineInput(hidden_states=finalized)
        if isinstance(routes, StandardCombineInput):
            local_topk = dispatch_output.topk_output
            if routes.route_index is not None:
                # Expert-sorted rows + each route's row: only local routes are read.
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
            # [num_tokens, top_k, hidden].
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
        self.branch_coefficient = sigmoid
        # sqrt(1 - sigmoid^2), rewritten for large scales where it cancels.
        self.residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid * sigmoid),
            sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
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


def _keeps_experts_in_host_memory(config: ErgoConfig, layer_id: int) -> bool:
    """Whether this MoE layer's routed experts live in page-locked host memory
    (`SGLANG_ERGO_GPU_EXPERT_LAYERS`), for models whose experts do not fit in
    GPU memory. The scales and every other weight stay in GPU memory."""
    num_gpu_layers = envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.get()
    if num_gpu_layers is None:
        return False
    return layer_id - config.num_dense_blocks >= num_gpu_layers


def _validate_host_backed_experts(
    quant_config: Optional[QuantizationConfig], *, layer_id: int
) -> None:
    """Reject quantization/runner combinations whose post-load hooks repack or
    reallocate expert weights onto the GPU."""
    rank = get_parallel().moe_ep_rank
    backend = get_moe_runner_backend()
    if not backend.is_deep_gemm():
        raise ValueError(
            f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) require "
            "--moe-runner-backend deep_gemm so post-load hooks preserve host "
            f"weight pointers; got {backend.value!r}."
        )
    a2a_backend = get_moe_a2a_backend()
    if a2a_backend.is_flashinfer_megamoe():
        raise ValueError(
            f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) do not "
            f"support --moe-a2a-backend {a2a_backend.value!r}."
        )
    if quant_config is None:
        return
    if isinstance(quant_config, Fp8Config) and quant_config.use_mxfp8:
        return
    if isinstance(quant_config, Mxfp4Config):
        if quant_config.is_checkpoint_mxfp4_serialized:
            return
        raise ValueError(
            f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) do not "
            "support online MXFP4 quantization (--quantization mxfp4 on a "
            "BF16 checkpoint repacks weights onto GPU after loading); use a "
            "static pre-quantized MXFP4 checkpoint with DeepGEMM instead."
        )
    raise ValueError(
        f"Host-backed Ergo experts (rank={rank}, layer={layer_id}) only "
        "support BF16, MXFP8, and static MXFP4 checkpoints under DeepGEMM; "
        f"got {type(quant_config).__name__}."
    )


def _quantizes_experts_on_load(quant_config: Optional[QuantizationConfig]) -> bool:
    """Online MXFP8 under DeepGEMM (grouped GEMM or MegaMoE) or Prims-TS, which
    take the canonical FP8 data and UE8M0 scales `_load_experts` writes (each
    re-lays them out after loading); other runners quantize with their own
    kernels."""
    return (
        isinstance(quant_config, Fp8Config)
        and quant_config.use_mxfp8
        and not quant_config.is_checkpoint_fp8_serialized
        and (
            get_moe_runner_backend().is_deep_gemm()
            or get_moe_runner_backend().is_flashinfer_prims_ts()
            or use_ergo_mega_moe()
        )
    )


def _as_serialized_mxfp8(quant_config: Fp8Config) -> Fp8Config:
    """Experts allocated as for an MXFP8 checkpoint and quantized slab by slab in
    `_load_experts`: a TP8 rank's BF16 experts do not fit beside the rest."""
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
    """RMS-normalize contiguous [num_rows, size] rows in place, computed in fp32
    and stored in the rows' dtype."""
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
) -> int:
    """Copy the experts of this rank out of `experts`, which holds experts
    `first_expert_id` onwards. BF16 stacks are [experts, in, out]; packed
    weights and scales already have the input dimension last.
    Returns how many local experts were copied.

    Other ranks' experts are never read, which matters for memory-mapped
    checkpoints."""
    param = _expert_stack_params(module)[leaf_name]
    # A host-backed stack is written through its CPU tensor.
    stack = module.host_expert_weights.get(leaf_name, param.data)
    if not module.quantize_experts_on_load and experts.dtype != param.dtype:
        raise ValueError(
            f"Ergo expert stack {leaf_name} is {experts.dtype}, expected {param.dtype}"
        )
    first_id = max(first_expert_id, module.first_local_expert_id)
    end_id = min(first_expert_id + experts.shape[0], module.end_local_expert_id)
    if first_id >= end_id:
        return 0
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
        return end_id - first_id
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
    return end_id - first_id


EntryClass = ErgoForCausalLM
