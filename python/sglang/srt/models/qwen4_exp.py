"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import math
import os
import re
import time
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import msgspec
import sympy
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from transformers.utils import cached_file

from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.kernels.ops.embeddings.nvfp4_embedding import (
    nvfp4_embedding_gather_pinned,
)
from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.srt.configs.model_config import load_joint_head_config
from sglang.srt.configs.qwen4_exp import (
    QWEN4_MODEL_TYPES,
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.linear.utils import (
    pp_spec_stable_rows_enabled,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.cp.utils import (
    cp_gather_after_forward,
    cp_shard_hidden_states,
    cp_split_before_forward,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from sglang.srt.layers.joint_schema_head import JointSchemaHead, JointSchemaPooler
from sglang.srt.layers.layer_boundary import (
    GatedResidualState,
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe import post_experts_output_is_complete
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_num_fused_shared_experts,
)
from sglang.srt.layers.ple_host_table import (
    PLE_FILE_PREFETCH_MIN_ROWS,
    advise_rows_willneed,
    allocate_ple_host_table,
    device_faults_pageable_pages,
    make_ple_file_prefetcher,
    make_ple_file_rss_trimmer,
)
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4EmbeddingMethod,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    register_gfx950_unquantized_gemm_shapes,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.mem_cache.engram.embedding import HiCacheVocabParallelEmbedding
from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    is_partial_weight_update,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    _current_capture_var,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
    _qwen3_5_is_moe,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.runtime_context import (
    get_disagg,
    get_forward,
    get_memory,
    get_model,
    get_parallel,
    linear_attn_parallel_group,
)
from sglang.srt.utils import (
    is_cuda,
    is_gfx95_supported,
    is_npu,
    logger,
)
from sglang.srt.utils.aiter import use_aiter

_is_cuda = is_cuda()
_is_npu = is_npu()
_use_aiter = use_aiter()

if _is_npu:
    from sgl_kernel_npu.operators.activation import (
        fused_sigmoid_mul as npu_fused_sigmoid_mul,
    )
    from sgl_kernel_npu.operators.mamba import short_conv as ple_short_conv

# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024

# Unquantized weights (N, K) whose decode / verify GEMMs take the row-major small-M
# kernel on gfx950 where bf16_tiled_small_m_gemm.ROW_MAJOR tunes them: Qwen4-35B-A3B's
# attention QKV, MoE router and GDN in_proj_qkvz (rows past the packed in_proj).
_GFX950_ROWMAJOR_WEIGHTS = ((9216, 2048), (256, 2048), (12288, 2048))


def _is_mixed_precision_excluded(
    quant_config: ModelOptMixedPrecisionConfig, prefix: str
) -> bool:
    return is_layer_skipped(
        prefix,
        quant_config.exclude_modules,
        quant_config.packed_modules_mapping or {},
    ) or quant_config.is_layer_excluded(prefix)


def _ple_table_is_nvfp4(
    config: Qwen4ExpTextConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> bool:
    """Packed NVFP4 PLE shards: declared by config or a ModelOpt
    MIXED_PRECISION entry for the ngram table."""
    if config.ple_embedding_dtype == "nvfp4":
        return True
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        if _is_mixed_precision_excluded(quant_config, prefix):
            return False
        return quant_config.resolve_quant_algo(prefix) in ("NVFP4", "W4A16_NVFP4")
    return False


def _resolve_ple_nvfp4_group_size(
    quant_config: Optional[QuantizationConfig], prefix: str
) -> int:
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        for candidate in quant_config._quantized_layer_prefix_candidates(prefix):
            info = quant_config.quantized_layers.get(candidate)
            if info is not None and "group_size" in info:
                return int(info["group_size"])
        algo = quant_config.resolve_quant_algo(prefix)
        fp4_cfg = (
            quant_config.nvfp4a16_config
            if algo == "W4A16_NVFP4"
            else quant_config.nvfp4_config
        )
        return int(fp4_cfg.group_size)
    return 16


class _PleNvFp4EmbeddingQuantConfig(QuantizationConfig):
    """Minimal quant config that attaches ModelOptNvFp4EmbeddingMethod to a PLE table."""

    def __init__(self, group_size: int = 16) -> None:
        self.fp4_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=group_size
        )

    def get_name(self) -> str:
        return "modelopt_fp4"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return ModelOptFp4Config.get_min_capability()

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "_PleNvFp4EmbeddingQuantConfig":
        return cls(group_size=int(config.get("group_size", 16)))

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        if isinstance(layer, VocabParallelEmbedding):
            return ModelOptNvFp4EmbeddingMethod(self.fp4_config)
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


def _ple_table_is_fp8(
    config: Qwen4ExpTextConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> bool:
    """fp8 PLE shards: declared by config, an fp8 checkpoint, or a ModelOpt
    MIXED_PRECISION entry for the ngram table (nvidia/*-Flash-Next-NVFP4)."""
    if _ple_table_is_nvfp4(config, quant_config, prefix):
        return False
    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    if quant_config is None:
        return False
    if quant_config.get_name() == "fp8":
        return True
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config.resolve_quant_algo(prefix) == "FP8"
    return False


@eager_on_graph(True)
def _breakable_qsa_indexer(layer, hidden_states, positions, output):
    """Writes the top-k into ``output``, the caller's rows of the layer's bridge;
    allocates a new bridge when ``output`` is None."""
    # Read the live batch on every replay of this eager break.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    if forward_batch.global_num_token_non_padded_cpu == 0:
        # Idle DP ranks replay a dummy EXTEND graph for collective participation.
        # Their skipped metadata init can leave the preceding request mapping.
        assert output is not None, "qsa top-k bridge not allocated before replay"
        output.zero_()
        return
    topk = layer._compute_qsa_topk_indices_eager(
        hidden_states=hidden_states,
        positions=positions,
        forward_batch=forward_batch,
    )
    if output is None:
        # Separate buffers cost up to buckets * max_tokens * block_topk * 4B * QSA
        # layers. For 8 buckets / 16K tokens / topk512 / 12 layers: 3 GiB -> 384 MiB
        # shared. Graphs captured on a smaller bridge keep writing and reading it.
        output = topk.new_empty((hidden_states.shape[0], topk.shape[1]))
        layer._qsa_prefill_topk_bridges.insert(0, output)
    output.fill_(0)
    output[: topk.shape[0]].copy_(topk)


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    if forward_batch._original_forward_mode is not None:
        return forward_batch._original_forward_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    processed_tokens = forward_batch.global_num_token_non_padded_cpu
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens


class _PLEBatch(msgspec.Struct, frozen=True):
    mode: ForwardMode
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    valid_rows: torch.Tensor
    tokens_per_seq: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    query_start_loc: torch.Tensor | None
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]
    intermediate_state_indices: torch.Tensor | None = None
    tree_parent_indices: torch.Tensor | None = None


def _tree_parent_indices(
    next_token: torch.Tensor, next_sibling: torch.Tensor
) -> torch.Tensor:
    parents = torch.full_like(next_token, -1)
    batch_indices = torch.arange(next_token.shape[0], device=next_token.device)
    for node in range(next_token.shape[1]):
        child = next_token[:, node]
        child_index = child.clamp(min=0)
        parents[batch_indices, child_index] = torch.where(
            child.ge(0), node, parents[batch_indices, child_index]
        )

        sibling = next_sibling[:, node]
        sibling_index = sibling.clamp(min=0)
        parents[batch_indices, sibling_index] = torch.where(
            sibling.ge(0), parents[:, node], parents[batch_indices, sibling_index]
        )
    return parents


def _build_tree_windows(
    history: torch.Tensor, tokens: torch.Tensor, parents: torch.Tensor
) -> torch.Tensor:
    windows = history.new_empty(
        (
            history.shape[0],
            tokens.shape[1],
            history.shape[1] + 1,
            *history.shape[2:],
        )
    )
    batch_indices = torch.arange(tokens.shape[0], device=tokens.device)
    root_shape = (tokens.shape[0],) + (1,) * (history.dim() - 1)
    for node in range(tokens.shape[1]):
        parent = parents[:, node]
        parent_prefix = windows[
            batch_indices, parent.clamp(min=0, max=max(node - 1, 0)), 1:
        ]
        prefix = torch.where(parent.lt(0).reshape(root_shape), history, parent_prefix)
        window = torch.cat((prefix, tokens[:, node : node + 1]), dim=1)
        windows[:, node] = window
    return windows


class _BreakablePLEBatch:
    """The live batch's PLE layout for the PLE breaks of one forward. A capture
    records this holder, and ``_breakable_prepare_ple_batch`` refills it at every
    replay."""

    def __init__(self):
        self.batch: Optional[_PLEBatch] = None


@eager_on_graph(True)
def _breakable_prepare_ple_batch(
    input_ids, *, ngram_size, ngram_eos_token_id, holder: _BreakablePLEBatch
):
    holder.batch = _prepare_ple_batch(
        input_ids=input_ids,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
        ngram_size=ngram_size,
        ngram_eos_token_id=ngram_eos_token_id,
    )


@eager_on_graph(True)
def _breakable_ple_prefetch(ple, batch):
    ple.start_prefetch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


@eager_on_graph(True)
def _breakable_ple_forward(ple, hidden_states, batch, output):
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    if batch.batch is None:
        # Idle batch replayed as a dummy extend: join the collective, add nothing.
        ple.forward_idle(forward_batch)
        output.copy_(hidden_states)
        return
    # PLE pads its output to the token bucket after applying the live layout.
    torch.add(
        hidden_states,
        ple(
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            batch=batch.batch,
        ),
        out=output,
    )


@eager_on_graph(True)
def _breakable_commit_ple_batch(batch):
    _commit_ple_batch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""

    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    is_ngram = spec_algorithm is not None and spec_algorithm.is_ngram()
    if (
        not is_ngram
        and forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    is_decode = mode.is_decode()

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]
    positions = torch.arange(processed_tokens, device=tokens.device, dtype=torch.long)
    packed_query_start_loc = None

    if mode.is_target_verify():
        assert forward_batch.spec_info is not None
        tokens_per_seq = int(forward_batch.spec_info.draft_token_num)
        if tokens_per_seq <= 0 or processed_tokens % tokens_per_seq != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {tokens_per_seq=}"
            )
        sequence_count = processed_tokens // tokens_per_seq
        # Eager verify rows can be shorter than the row stride;
        # ignore the synthetic one-token lengths from DP attention's verify-as-EXTEND.
        lengths = (
            forward_batch.extend_seq_lens[:sequence_count].long()
            if forward_batch.forward_mode.is_target_verify()
            and forward_batch.extend_seq_lens is not None
            else torch.full(
                (sequence_count,),
                tokens_per_seq,
                dtype=torch.long,
                device=tokens.device,
            )
        )
        if lengths.shape[0] != sequence_count:
            raise RuntimeError(
                "target verify length metadata does not match its fixed rows: "
                f"{lengths.shape[0]=} {sequence_count=}"
            )
        req_indices = torch.div(positions, tokens_per_seq, rounding_mode="floor")
        token_offsets = positions - req_indices * tokens_per_seq
    elif is_decode:
        lengths = torch.ones(processed_tokens, dtype=torch.long, device=tokens.device)
        tokens_per_seq = 1
        req_indices = positions
        token_offsets = torch.zeros_like(positions)
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths = forward_batch.extend_seq_lens.long()
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        tokens_per_seq = (
            max(extend_seq_lens_cpu, default=0)
            if extend_seq_lens_cpu is not None
            else processed_tokens
        )
        query_start_loc = torch.cat(
            [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
        )
        if mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            packed_query_start_loc = query_start_loc
        sequence_count = lengths.shape[0]
        req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        if processed_tokens:
            req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
        token_offsets = positions - query_start_loc.index_select(0, req_indices)

    sequence_count = lengths.shape[0]
    # Use the forward's resolved slots: the request table may already be reused.
    # Both request rows and state slots reserve row 0 for padding.
    state_indices = (
        get_attn_backend()
        .forward_state_slots(sequence_count, None)
        .working.long()
        .clamp(min=0)
    )
    out_cache_loc = forward_batch.out_cache_loc
    if is_decode:
        if out_cache_loc is not None:
            state_indices = torch.where(
                out_cache_loc[:sequence_count].ne(0), state_indices, 0
            )
        # Decode has one token per row. The masked slots already encode padding.
        valid_rows = state_indices.ne(0)
        valid_tokens = valid_rows
    else:
        valid_rows = lengths.ne(0) & state_indices.ne(0)
        if out_cache_loc is not None and mode.is_target_verify():
            valid_rows = valid_rows & out_cache_loc[:processed_tokens].reshape(
                sequence_count, tokens_per_seq
            ).ne(0).any(dim=1)
        state_indices = torch.where(valid_rows, state_indices, 0)
        valid_tokens = (
            token_offsets < lengths.index_select(0, req_indices)
        ) & valid_rows.index_select(0, req_indices)

    intermediate_state_indices = None
    if mode.is_target_verify() and pp_spec_stable_rows_enabled():
        # Request rows are 1..size; size is live, so discard padding in row 0.
        # Compute once for fused/unfused convolution and the N-gram commit.
        intermediate_state_indices = torch.where(
            valid_rows, forward_batch.req_pool_indices[:sequence_count], 0
        ).to(torch.int32)

    tree_parent_indices = None
    if mode.is_target_verify() and is_ngram:
        linear_metadata = get_attn_backend().linear_attn_backend.forward_metadata
        if linear_metadata.retrieve_next_token is not None:
            tree_parent_indices = _tree_parent_indices(
                linear_metadata.retrieve_next_token[:sequence_count],
                linear_metadata.retrieve_next_sibling[:sequence_count],
            )

    ngram_context = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        if is_decode:
            # One token per decode row:
            # this view is the padded tensor the general path would materialize.
            padded = tokens.unsqueeze(1)
        else:
            padded = tokens.new_full(
                (sequence_count, tokens_per_seq), ngram_eos_token_id
            )
            if processed_tokens:
                padded[req_indices, token_offsets] = torch.where(
                    valid_tokens,
                    tokens,
                    tokens.new_full((), ngram_eos_token_id),
                )
        # Read once, before the layer loop: wait for the layer whose host
        # load-back restores the context.
        router = get_token_to_kv_pool().layer_router
        router.wait_for_part(NGRAM_PART)
        history = router.part_view(NGRAM_PART).get_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        if tree_parent_indices is None:
            ngram_context = torch.cat([history, padded], dim=1)
        else:
            ngram_context = _build_tree_windows(history, padded, tree_parent_indices)
            valid_tree_tokens = valid_tokens.reshape(sequence_count, tokens_per_seq)
            ngram_context = torch.where(
                valid_tree_tokens.unsqueeze(-1),
                ngram_context,
                torch.full_like(ngram_context, ngram_eos_token_id),
            )

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=is_decode,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        valid_rows=valid_rows,
        tokens_per_seq=tokens_per_seq,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        query_start_loc=packed_query_start_loc,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
        intermediate_state_indices=intermediate_state_indices,
        tree_parent_indices=tree_parent_indices,
    )


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    ngram = get_token_to_kv_pool().layer_router.part_view(NGRAM_PART)
    context = batch.ngram_context
    if context.dim() == 3:
        ngram.set_intermediate_context(
            context[:, :, 1:], batch.intermediate_state_indices
        )
        return

    context_len = context.shape[1] - batch.tokens_per_seq
    if batch.mode.is_target_verify():
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        valid_steps = batch.valid_tokens.reshape(
            batch.lengths.shape[0], batch.tokens_per_seq
        )
        dst_indices_raw = batch.intermediate_state_indices
        ngram.set_intermediate_context(
            torch.where(
                valid_steps.unsqueeze(-1),
                step_contexts,
                torch.full_like(step_contexts, batch.ngram_eos_token_id),
            ),
            dst_indices_raw,
        )
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.tokens_per_seq :]
        ngram.set_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            ngram.set_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.unsqueeze(1) + context_cols.unsqueeze(0)
    )
    ngram.set_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        ngram.set_context(
            track_indices,
            context.gather(1, track_offsets.unsqueeze(1) + context_cols.unsqueeze(0)),
        )


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer the radix tree caches the ping-pong track slot,
    not the working slot.
    Both PLE side states are laid out [incoming_state | chunk tokens],
    so the boundary value is the state's own gather at a smaller offset;
    callers differ only in tensor rank, hence offsets rather than a gather.
    Masked-off rows route to reserved slot 0, so the shape stays graph-capturable.
    None when tracking is inactive or its metadata is absent.
    """
    if (
        forward_batch.mamba_track_indices is None
        or forward_batch.mamba_track_mask is None
    ):
        return None
    # Metadata owns physical tracking destinations in eager and graph execution.
    # The batch field is already translated in eager mode but stays virtual on
    # decode graph replay; consuming it here would mix the two address domains.
    track_indices = get_attn_backend().linear_attn_backend.state_tracking_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None:
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


# The PLE short conv is depthwise and dilated. PyTorch does not send dilated grouped
# convs to MIOpen, so ROCm runs PyTorch's native depthwise kernel, which rejects
# inputs and outputs with 2**31 - 1 or more elements.
_SHORT_CONV_MAX_NUMEL = torch.iinfo(torch.int32).max


def _short_conv1d(conv_input: torch.Tensor, weight: torch.Tensor, dilation: int):
    """Depthwise conv of [rows, channels, halo + width] into [rows, channels, width].

    A prefill batch pads every request to the longest one, so the input can exceed
    the element limit; rows and output columns are independent, so it is split.
    """
    rows, channels, in_width = conv_input.shape

    def conv(x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(x, weight, bias=None, dilation=dilation, groups=channels)

    if conv_input.numel() < _SHORT_CONV_MAX_NUMEL:
        return conv(conv_input)
    halo = (weight.shape[-1] - 1) * dilation
    width = in_width - halo
    limit = _SHORT_CONV_MAX_NUMEL - 1
    cols = min(width, limit // channels - halo)
    rows_per_call = limit // (channels * (cols + halo))
    output = conv_input.new_empty((rows, channels, width))
    for row in range(0, rows, rows_per_call):
        for col in range(0, width, cols):
            output[row : row + rows_per_call, :, col : col + cols] = conv(
                conv_input[row : row + rows_per_call, :, col : col + cols + halo]
            )
    return output


def _pad_token_rows(
    x: torch.Tensor, total_tokens: int, pad_value: int | torch.Tensor = 0
) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_empty((total_tokens, *x.shape[1:]))
    out[x.shape[0] :] = pad_value
    out[: x.shape[0]] = x
    return out


def _use_qwen4_varlen_prefill(
    mode: ForwardMode,
    query_start_loc: torch.Tensor | None,
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    dilation: int,
) -> bool:
    if (
        not is_cuda()
        or mode
        not in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        )
        or query_start_loc is None
    ):
        return False
    from sglang.kernels.ops.mamba.qwen4_short_conv import (
        can_fuse_qwen4_varlen_conv,
    )

    return can_fuse_qwen4_varlen_conv(
        x,
        weight,
        state,
        state_indices,
        query_start_loc,
        req_indices,
        token_offsets,
        dilation,
    )


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.SGLANG_USE_ATTN_TP_NGRAM.get()


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_npu:
            from sgl_kernel_npu.operators.norm import (
                can_use_grouped_gemma_rmsnorm,
                grouped_gemma_rmsnorm,
            )

            if can_use_grouped_gemma_rmsnorm(x, self.weight, self.group_size):
                return grouped_gemma_rmsnorm(x, self.weight, self.group_size, self.eps)
        if (
            not _is_npu
            and x.is_cuda
            and self._jit_group_size is not None
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PRIME_1 = 10007

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
            and not self.use_attn_tp_ngram
        )
        ngram_prefix = f"{prefix}.ngram_embedding" if prefix else "ngram_embedding"
        is_nvfp4 = _ple_table_is_nvfp4(config, quant_config, ngram_prefix)
        offload_embedding = bool(config.ple_offload_embedding)
        if get_memory().enable_hi_engram:
            if is_nvfp4:
                raise NotImplementedError(
                    "HiCache Engram does not support packed NVFP4 PLE embeddings"
                )
            embedding_cls = HiCacheVocabParallelEmbedding
        else:
            embedding_cls = VocabParallelEmbedding
        ngram_quant_config: Optional[QuantizationConfig] = None
        if is_nvfp4:
            group_size = _resolve_ple_nvfp4_group_size(quant_config, ngram_prefix)
            if (
                isinstance(quant_config, ModelOptMixedPrecisionConfig)
                and not _is_mixed_precision_excluded(quant_config, ngram_prefix)
                and (algo := quant_config.resolve_quant_algo(ngram_prefix))
                in ("NVFP4", "W4A16_NVFP4")
                and int(
                    (
                        quant_config.nvfp4a16_config
                        if algo == "W4A16_NVFP4"
                        else quant_config.nvfp4_config
                    ).group_size
                )
                == group_size
            ):
                ngram_quant_config = quant_config
            else:
                ngram_quant_config = _PleNvFp4EmbeddingQuantConfig(
                    group_size=group_size
                )
        # Offload only needs this embedding's metadata: build it on meta so the
        # shard is never allocated on the device.
        with torch.device("meta") if offload_embedding else nullcontext():
            engram_options = {}
            if get_memory().enable_hi_engram:
                engram_options = dict(
                    engram_head_bounds=(*head_offsets, total_vocab_size),
                    engram_namespace=ngram_prefix,
                )
            ngram_embedding = embedding_cls(
                padded_vocab_size,
                self.head_dim_per_ngram,
                params_dtype=(
                    torch.float8_e4m3fn
                    if _ple_table_is_fp8(config, quant_config, ngram_prefix)
                    else torch.bfloat16
                ),
                output_dtype=torch.bfloat16,
                quant_config=ngram_quant_config,
                prefix=ngram_prefix,
                use_attn_tp_group=self.use_attn_tp_ngram,
                **engram_options,
            )
        self.is_nvfp4_ngram = isinstance(
            ngram_embedding.quant_method, ModelOptNvFp4EmbeddingMethod
        )
        if not self.is_nvfp4_ngram:
            # weight_scale stays a real device tensor for BF16/FP8 PLE tables.
            # Packed NVFP4 tables own per-block `weight_scale` and scalar `weight_scale_2`.
            ngram_embedding.register_buffer(
                "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
            )
        if offload_embedding and not get_memory().enable_hi_engram:
            ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                ngram_embedding,
                backend=getattr(config, "ple_offload_backend", "pinned"),
                table_dir=getattr(config, "ple_offload_dir", None),
            )
        self.ngram_embedding = ngram_embedding

    @classmethod
    def _splitmix64(cls, x: int) -> int:
        x = (x + cls._SPLITMIX_GAMMA) & cls._MASK64
        x = ((x ^ (x >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        x = ((x ^ (x >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (x ^ (x >> 31)) & cls._MASK64

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        seed = int(getattr(self.config, "seed", 1234))
        max_long = (1 << 63) - 1
        m_max = max_long // max(self.unigram_vocab_size, 1)
        half_bound = max(1, m_max // 2)
        values = []
        base_seed = seed + self._PRIME_1 * self.ple_layer_index
        for idx in range(size):
            x0 = (base_seed + self._SPLITMIX_GAMMA * (idx + 1)) & self._MASK64
            mixed = self._splitmix64(x0)
            values.append(int(2 * (mixed % half_bound) + 1))
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _find_nth_prime_after(start: int, n: int) -> int:
        prime = int(start)
        for _ in range(n):
            prime = int(sympy.nextprime(prime))
        return prime

    def _build_head_vocab_and_offsets(self):
        sizes = []
        offsets = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = self._find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets, total

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.ngram_embedding(lookup_ids)
        if not self.is_nvfp4_ngram:
            embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        # Idle DP ranks still join the global lookup. Padding must name a valid
        # row in every head; zero is outside all but the first head.
        padded_ngram_ids = _pad_token_rows(
            ngram_ids, physical_tokens, pad_value=self.ngram_heads_offsets
        )
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set SGLANG_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        if decode_sized:
            from sglang.kernels.ops.embeddings.qwen4_ngram import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            if can_fuse_qwen4_ngram_hash(
                contexts,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    contexts,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.ngram_context.dim() == 3:
                contexts = batch.ngram_context[batch.req_indices, batch.token_offsets]
            elif batch.use_decode_fast_path:
                contexts = batch.ngram_context
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.req_indices, batch.token_offsets
                ]
            contexts = contexts.to(torch.long)
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(
        weight_ptr + local_idx * embedding_dim + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )


def _close_fd(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """Host PLE table (pinned or mmap), gathered directly through UVA on NPU.

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, bf16 otherwise); gathers emit bf16.

    The source weight may be on the meta device; only its metadata is used.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        *,
        backend: str = "pinned",
        table_dir: Optional[str] = None,
    ) -> None:
        nn.Module.__init__(self)
        is_nvfp4 = isinstance(embedding.quant_method, ModelOptNvFp4EmbeddingMethod)
        if not is_nvfp4 and not isinstance(
            embedding.quant_method, UnquantizedEmbeddingMethod
        ):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized or NVFP4 embedding table"
            )
        if is_nvfp4:
            if _is_npu:
                raise NotImplementedError(
                    "NPU PLE embedding offload does not support packed NVFP4 tables"
                )
            if embedding.weight.dtype != torch.uint8:
                raise TypeError(
                    f"NVFP4 PLE offload requires uint8 packed weights, got {embedding.weight.dtype}"
                )
        elif embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "PLE embedding offload requires bfloat16 or fp8 weights, got "
                f"{embedding.weight.dtype}"
            )
        self.is_nvfp4 = is_nvfp4
        self.nvfp4_group_size = (
            int(embedding.quant_method.quant_config.group_size) if is_nvfp4 else 0
        )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        source_weight = embedding.weight
        host_table = allocate_ple_host_table(
            shape=source_weight.shape,
            dtype=source_weight.dtype,
            backend=backend,
            table_dir=table_dir,
            # Each TP rank holds a different vocabulary shard of the same shape.
            tag=(
                f"rows{self.shard_indices.org_vocab_start_index}"
                f"-{self.shard_indices.org_vocab_end_index}"
            ),
        )
        # CUDA prefill gathers may stage file-backed rows on the host.
        table_path = getattr(host_table, "_sglang_ple_file_path", None)
        self._stages_on_host = (
            not _is_npu
            and table_path is not None
            and torch.cuda.is_available()
            and device_faults_pageable_pages(torch.cuda.current_device())
        )
        self._table_fd: Optional[int] = None
        self._table_fd_finalizer: Optional[weakref.finalize] = None
        self._scale_table_fd: Optional[int] = None
        self._scale_table_fd_finalizer: Optional[weakref.finalize] = None
        self._file_prefetcher = None
        self._file_rss_trimmer = None
        self._scale_file_prefetcher = None
        self._scale_file_rss_trimmer = None
        try:
            # The host copy advises its rows' pages through this descriptor first.
            if self._stages_on_host:
                table_fd = os.open(table_path, os.O_RDONLY)
                self._table_fd = table_fd
                self._table_fd_finalizer = weakref.finalize(self, _close_fd, table_fd)
            cpu_weight = nn.Parameter(host_table, requires_grad=False)
            for name, value in vars(source_weight).items():
                setattr(cpu_weight, name, value)
            cpu_weight.weight_loader = self.weight_loader
            self.register_parameter("weight", cpu_weight)
            self._npu_uva_table = None
            if _is_npu:
                from sglang.srt.hardware_backend.npu.ple import create_ple_uva_table

                self._npu_uva_table = create_ple_uva_table(self.weight, backend=backend)
                self._file_prefetcher = None
                logger.info("NPU PLE lookup route: uva (backend=%s)", backend)
            else:
                self._file_prefetcher = make_ple_file_prefetcher(host_table)
            self._file_rss_trimmer = make_ple_file_rss_trimmer(host_table)
            if self.is_nvfp4:
                source_scale = embedding.weight_scale
                host_scale = allocate_ple_host_table(
                    shape=source_scale.shape,
                    dtype=source_scale.dtype,
                    backend=backend,
                    table_dir=table_dir,
                    tag=(
                        f"rows{self.shard_indices.org_vocab_start_index}"
                        f"-{self.shard_indices.org_vocab_end_index}.scale"
                    ),
                )
                scale_path = getattr(host_scale, "_sglang_ple_file_path", None)
                if self._stages_on_host and scale_path is not None:
                    scale_fd = os.open(scale_path, os.O_RDONLY)
                    self._scale_table_fd = scale_fd
                    self._scale_table_fd_finalizer = weakref.finalize(
                        self, _close_fd, scale_fd
                    )
                cpu_scale = nn.Parameter(host_scale, requires_grad=False)
                for name, value in vars(source_scale).items():
                    setattr(cpu_scale, name, value)
                cpu_scale.weight_loader = self.weight_loader
                self.register_parameter("weight_scale", cpu_scale)
                self._scale_file_prefetcher = make_ple_file_prefetcher(host_scale)
                self._scale_file_rss_trimmer = make_ple_file_rss_trimmer(host_scale)
                # Global NVFP4 scale is a single FP32 scalar; keep it on the model device.
                weight_scale_2 = nn.Parameter(
                    torch.ones(1, dtype=torch.float32), requires_grad=False
                )
                set_weight_attrs(
                    weight_scale_2,
                    {
                        "weight_loader": lambda p, w: p.data.copy_(
                            w.reshape(p.shape).float()
                        )
                    },
                )
                self.register_parameter("weight_scale_2", weight_scale_2)
                del embedding.weight_scale
            else:
                # The scale is tiny; keep it with the model instead of offloading it
                # with the table.
                self.register_buffer(
                    "weight_scale", embedding.weight_scale, persistent=True
                )
            del embedding.weight
            self._block_d = triton.next_power_of_2(self.embedding_dim)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for attr in (
            "_scale_file_rss_trimmer",
            "_scale_file_prefetcher",
            "_file_rss_trimmer",
            "_file_prefetcher",
        ):
            resource = getattr(self, attr, None)
            if resource is not None:
                setattr(self, attr, None)
                resource.close()
        if self._scale_table_fd_finalizer is not None:
            self._scale_table_fd_finalizer()
            self._scale_table_fd_finalizer = None
        self._scale_table_fd = None
        if self._table_fd_finalizer is not None:
            self._table_fd_finalizer()
            self._table_fd_finalizer = None
        self._table_fd = None

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits bf16 rows regardless of the table dtype.
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if out is None:
            output = self.allocate_output(expected_shape, input_ids.device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != torch.bfloat16 or out.device != input_ids.device:
                raise ValueError(
                    "PLE prefetch output must be bfloat16 on the id device"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        if flat_ids.numel():
            vocab_start = self.shard_indices.org_vocab_start_index
            vocab_end = self.shard_indices.org_vocab_end_index
            if self.is_nvfp4:
                table, scale_table, ids = self.weight, self.weight_scale, flat_ids
                if self._gathers_on_host(flat_ids):
                    table, scale_table, ids = self._stage_table_rows(
                        flat_ids,
                        vocab_start,
                        vocab_end,
                        (
                            (self.weight, self._table_fd),
                            (self.weight_scale, self._scale_table_fd),
                        ),
                    )
                    vocab_start, vocab_end = 0, table.shape[0]
                else:
                    if self._file_prefetcher is not None:
                        self._file_prefetcher.enqueue(
                            flat_ids, vocab_start=vocab_start, vocab_end=vocab_end
                        )
                    if self._scale_file_prefetcher is not None:
                        self._scale_file_prefetcher.enqueue(
                            flat_ids, vocab_start=vocab_start, vocab_end=vocab_end
                        )
                nvfp4_embedding_gather_pinned(
                    table.data_ptr(),
                    scale_table.data_ptr(),
                    self.weight_scale_2,
                    ids,
                    output,
                    embedding_dim=self.embedding_dim,
                    tp_vocab_start=vocab_start,
                    tp_vocab_end=vocab_end,
                    group_size=self.nvfp4_group_size,
                )
                return output
            table, ids = self.weight, flat_ids
            if self._gathers_on_host(flat_ids):
                table, ids = self._stage_rows(flat_ids, vocab_start, vocab_end)
                vocab_start, vocab_end = 0, table.shape[0]
            elif self._file_prefetcher is not None:
                self._file_prefetcher.enqueue(
                    flat_ids, vocab_start=vocab_start, vocab_end=vocab_end
                )
            mapping = self._npu_uva_table
            weight_ptr = (
                mapping.get_device_pointer(input_ids.device)
                if mapping is not None
                else table.data_ptr()
            )
            _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                weight_ptr,
                ids,
                output,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=vocab_start,
                tp_vocab_end=vocab_end,
                is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                BLOCK_D=self._block_d,
            )
        return output

    def _gathers_on_host(self, flat_ids: torch.Tensor) -> bool:
        """A prefill-sized gather from the file-backed table reads its rows on the host when
        the GPU faults pageable pages through the driver (HMM): from the kernel, every row
        whose page the GPU has not mapped is a fault served one at a time, ~0.5 ms per page,
        seconds per prefill chunk. A GPU that reads through the host's page tables (GB10),
        decode-sized gathers and captured ones stay in the kernel."""
        return (
            self._stages_on_host
            and flat_ids.is_cuda
            and flat_ids.numel() >= PLE_FILE_PREFETCH_MIN_ROWS
            and not torch.cuda.is_current_stream_capturing()
        )

    def _stage_table_rows(
        self,
        flat_ids: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
        tables: Tuple[Tuple[torch.Tensor, Optional[int]], ...],
    ):
        """Stage distinct in-shard rows from one or more host tables into pinned
        memory, copy them to the id device, and remap ``flat_ids`` into the staged
        rows (-1 outside the shard)."""
        ids = flat_ids.cpu()  # a prefill chunk's ids: one sync, as the page hint takes
        in_range = (ids >= vocab_start) & (ids < vocab_end)
        rows, inverse = torch.unique(ids[in_range] - vocab_start, return_inverse=True)
        if rows.numel() == 0:
            # The kernel reads row 0 for an id outside the shard before zeroing it.
            rows = torch.zeros(1, dtype=torch.int64)
        # [rows, row bytes], whatever the dtype; queue every cold row's read first.
        raw_tables = [(t.data.view(torch.uint8), t.dtype, fd) for t, fd in tables]
        for raw, _, fd in raw_tables:
            if fd is not None:
                advise_rows_willneed(fd, rows, raw.shape[1])
        staged_tables = []
        for raw, dtype, _ in raw_tables:
            staged = torch.empty(
                (rows.numel(), raw.shape[1]), dtype=torch.uint8, pin_memory=True
            )
            torch.index_select(raw, 0, rows, out=staged)
            staged_tables.append((staged, dtype))
        local = torch.full(ids.shape, -1, dtype=torch.int64)
        local[in_range] = inverse
        device = flat_ids.device
        device_tables = [
            staged.to(device, non_blocking=True).view(dtype)
            for staged, dtype in staged_tables
        ]
        return (*device_tables, local.pin_memory().to(device, non_blocking=True))

    def _stage_rows(self, flat_ids: torch.Tensor, vocab_start: int, vocab_end: int):
        """This rank's distinct rows of ``flat_ids``, staged from the weight table."""
        return self._stage_table_rows(
            flat_ids, vocab_start, vocab_end, ((self.weight, self._table_fd),)
        )

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
            prefix=f"{prefix}.ple_embedding" if prefix else "ple_embedding",
        )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        self._prefetch_stream = (
            torch.get_device_module().Stream() if config.ple_offload_embedding else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        short_conv = get_token_to_kv_pool().layer_router.read(
            self.layer_id, SHORT_CONV_PART
        )
        conv_state = short_conv.view.layer_cache(short_conv.view_layer_id)

        if _use_qwen4_varlen_prefill(
            batch.mode,
            batch.query_start_loc,
            x,
            self.conv1d.weight,
            conv_state,
            batch.state_indices,
            batch.req_indices,
            batch.token_offsets,
            self.short_conv_dilation,
        ):
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                fused_qwen4_varlen_conv,
            )

            track = _ple_track_targets(forward_batch, batch)
            track_indices, track_offsets = track if track is not None else (None, None)
            conv_output = fused_qwen4_varlen_conv(
                x,
                self.conv1d.weight,
                conv_state,
                batch.state_indices,
                batch.query_start_loc,
                batch.req_indices,
                batch.token_offsets,
                self.short_conv_dilation,
                track_indices=track_indices,
                track_offsets=track_offsets,
            )
            return F.silu(conv_output)

        if batch.use_decode_fast_path:
            # With tokens_per_seq=1 the padded/transpose path is x.unsqueeze(-1),
            # and each state boundary is a one-column shift; conv and SiLU stay native.
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            # The NPU kernel is graph-capturable and returns [B, C] directly.
            if _is_npu:
                conv_output = ple_short_conv(
                    conv_input,
                    self.conv1d.weight.to(dtype=x.dtype),
                    self.short_conv_dilation,
                    single_token=True,
                )
            else:
                conv_output = F.conv1d(
                    conv_input,
                    self.conv1d.weight.to(dtype=x.dtype),
                    bias=None,
                    dilation=self.short_conv_dilation,
                    groups=self.conv_channels,
                ).squeeze(-1)
            next_state = conv_input[:, :, batch.tokens_per_seq :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        padded_seq = x.new_zeros(
            (batch.lengths.shape[0], batch.tokens_per_seq, self.conv_channels)
        )
        padded_seq[batch.req_indices, batch.token_offsets] = x
        tree_windows = None
        if batch.tree_parent_indices is not None:
            tree_windows = _build_tree_windows(
                state.transpose(1, 2), padded_seq, batch.tree_parent_indices
            )
            del padded_seq
            tree_conv_input = tree_windows.permute(0, 1, 3, 2).flatten(0, 1)
            conv_output = _short_conv1d(
                tree_conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                self.short_conv_dilation,
            ).squeeze(-1)
            conv_output = conv_output.unflatten(
                0, (batch.lengths.shape[0], batch.tokens_per_seq)
            )
        else:
            conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
            del padded_seq
            # Decode/verify use the graph-capturable NPU kernel. Its output is
            # already [B, W, C]; ordinary prefill uses the chunked native convolution.
            if _is_npu and (batch.mode.is_target_verify() or batch.mode.is_decode()):
                conv_output = ple_short_conv(
                    conv_input,
                    self.conv1d.weight.to(dtype=x.dtype),
                    self.short_conv_dilation,
                )
            else:
                conv_output = _short_conv1d(
                    conv_input,
                    self.conv1d.weight.to(dtype=x.dtype),
                    self.short_conv_dilation,
                ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = short_conv.view.layer_intermediate_cache(
                short_conv.view_layer_id
            )
            if intermediate_cache is not None:
                if tree_windows is not None:
                    intermediate_state = tree_windows[:, :, 1:].permute(0, 1, 3, 2)
                elif self.short_conv_state_len:
                    intermediate_state = (
                        conv_input.unfold(2, self.short_conv_state_len, 1)[
                            :, :, 1 : batch.tokens_per_seq + 1
                        ]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                else:
                    intermediate_state = x.new_empty(
                        (
                            batch.lengths.shape[0],
                            batch.tokens_per_seq,
                            self.conv_channels,
                            0,
                        )
                    )
                valid_steps = batch.valid_tokens.reshape(
                    batch.lengths.shape[0], batch.tokens_per_seq, 1, 1
                )
                intermediate_state = torch.where(
                    valid_steps,
                    intermediate_state,
                    torch.zeros_like(intermediate_state),
                )
                intermediate_state = intermediate_state.to(
                    dtype=intermediate_cache.dtype
                )
                dst_indices_raw = batch.intermediate_state_indices
                if dst_indices_raw is None:
                    intermediate_cache[
                        : batch.lengths.shape[0], : batch.tokens_per_seq
                    ].copy_(intermediate_state)
                else:
                    intermediate_cache[
                        dst_indices_raw.to(dtype=torch.long), : batch.tokens_per_seq
                    ] = intermediate_state
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x.device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                conv_state[track_indices] = _gather_at(track_offsets).to(
                    dtype=conv_state.dtype
                )

        return F.silu(conv_output[batch.req_indices, batch.token_offsets])

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        # Breakable replays keep capture mode on but prefetch inside an eager
        # break with live token counts, so only real capture uses graph buffers.
        if get_is_capture_mode() and not is_in_breakable_cuda_graph():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        stream.wait_stream(torch.get_device_module().current_stream())
        lookup_ids.record_stream(stream)
        with torch.get_device_module().stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        torch.get_device_module().current_stream().wait_stream(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        if not self.ple_embedding.is_nvfp4_ngram:
            embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def drop_prefetch(self) -> None:
        if self._prefetch_state is not None:
            torch.get_device_module().current_stream().wait_stream(
                self._prefetch_stream
            )
            self._prefetch_state = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        sp_active = layernorm_sp.runs_sp(
            _get_ple_forward_mode(forward_batch), batch.physical_tokens
        )
        hidden_rows = hidden_states.shape[0] if sp_active else batch.processed_tokens
        hidden_states = hidden_states[:hidden_rows]
        if self._prefetch_state is not None:
            embeddings = self._consume_prefetched_embeddings(forward_batch)
        else:
            embeddings = self.ple_embedding(batch, forward_batch)
        if sp_active:
            embeddings = _pad_token_rows(embeddings, batch.physical_tokens)
            embeddings = layernorm_sp.shard_token_rows(
                embeddings, group=get_parallel().tp_group
            )
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        key = key.reshape(token_count, hc_count, hidden_size)
        query = hidden_states.reshape(token_count, hc_count, hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        query_normed = self._apply_ple_norm(self.norm_query, query)
        from sglang.kernels.ops.elementwise.qwen4_gate import (
            can_fuse_qwen4_gate_reduce,
            fused_qwen4_gate_reduce,
        )

        fused_gate_reduce = (
            batch.mode.is_target_verify()
            and can_fuse_qwen4_gate_reduce(key_normed, query_normed, value)
        )
        if fused_gate_reduce:
            gated_value = fused_qwen4_gate_reduce(key_normed, query_normed, value)
        else:
            gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
            gate = gate / math.sqrt(hidden_size)
            fused_gate_value = False
            if batch.use_decode_fast_path:
                from sglang.kernels.ops.elementwise.qwen4_gate import (
                    can_fuse_qwen4_gate_value,
                    fused_qwen4_gate_value,
                )

                fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
            if fused_gate_value:
                gated_value = fused_qwen4_gate_value(gate, value)
            else:
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gate = torch.sigmoid(gate)
                gated_value = gate * value.unsqueeze(-2)
        gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
        gated_value = gated_value.flatten(-2)
        gated_value_normed = gated_value_normed.flatten(-2)
        if not _is_npu and batch.mode.is_target_verify():
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_verify_conv,
                fused_qwen4_verify_conv,
            )

            short_conv = get_token_to_kv_pool().layer_router.read(
                self.layer_id, SHORT_CONV_PART
            )
            intermediate_cache = short_conv.view.layer_intermediate_cache(
                short_conv.view_layer_id
            )
            conv_args = (
                gated_value_normed,
                gated_value,
                self.conv1d.weight,
                short_conv.view.layer_cache(short_conv.view_layer_id),
                batch.state_indices,
                batch.valid_tokens,
                batch.tokens_per_seq,
                self.short_conv_dilation,
                intermediate_cache,
            )
            if can_fuse_qwen4_verify_conv(*conv_args):
                output = fused_qwen4_verify_conv(
                    *conv_args,
                    intermediate_state_indices=batch.intermediate_state_indices,
                )
                return _pad_token_rows(output, batch.physical_tokens)
        if sp_active:
            full_conv_input = layernorm_sp.all_gather_token_rows(
                gated_value_normed,
                total_rows=batch.processed_tokens,
                group=get_parallel().tp_group,
            )
            conv_output = self._short_conv(full_conv_input, forward_batch, batch)
            conv_output = layernorm_sp.shard_token_rows(
                _pad_token_rows(conv_output, batch.physical_tokens),
                group=get_parallel().tp_group,
            )
            output = gated_value + conv_output
            if not batch.use_decode_fast_path:
                valid_tokens = layernorm_sp.shard_token_rows(
                    _pad_token_rows(
                        batch.valid_tokens.unsqueeze(-1), batch.physical_tokens
                    ),
                    group=get_parallel().tp_group,
                )
                output = torch.where(
                    valid_tokens,
                    output,
                    torch.zeros_like(output),
                )
            return output
        conv_output = self._short_conv(gated_value_normed, forward_batch, batch)
        output = gated_value + conv_output
        if not batch.use_decode_fast_path:
            output = torch.where(
                batch.valid_tokens.unsqueeze(-1),
                output,
                torch.zeros_like(output),
            )
        return _pad_token_rows(output, batch.physical_tokens)


class _MixStreams:
    """The layer stack's terminal read: the gated mix down to one stream. The
    stack ends on the mix, with no final norm after it."""

    def __init__(self, hyper_connection_mixer, prepared_norm=None):
        self.hyper_connection_mixer = hyper_connection_mixer
        self.prepared_norm = prepared_norm

    def __call__(self, hidden_states):
        return self.hyper_connection_mixer.mix(
            hidden_states, prepared_norm=self.prepared_norm
        )[0]


@dataclass
class _HCNorms:
    """Prepared norms for one layer invocation; never carried across PLE or PP."""

    attn_input: Optional[torch.Tensor]
    next_norm: Optional[GroupedGemmaRMSNorm]
    ffn_input: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None


def _fused_kv_fp4_supported(x: torch.Tensor, head_dim: int) -> bool:
    if not x.is_cuda or head_dim & (head_dim - 1) or head_dim % 16:
        return False
    if _is_cuda:
        return torch.cuda.get_device_capability(x.device) >= (8, 9)
    return is_gfx95_supported()


def _kv_fp4_round_trip(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    if not _fused_kv_fp4_supported(x, head_dim):
        return fake_quant_compressed_kv(x)
    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
        rope_tail_fake_quant_fp4,
    )

    return rope_tail_fake_quant_fp4(
        x.view(x.shape[0], x.shape[1] // head_dim, head_dim),
        None,
        0,
        compressed_kv=True,
    ).view(x.shape)


def _has_ple(layer_id, config) -> bool:
    return (layer_id + 1) in config.ple_layer_ids


def _shards_rows_over_cp(forward_batch: ForwardBatch) -> bool:
    """A CP extend under CP-TP group sharing: every layer runs on this rank's
    zigzag token rows, and the GDN and the PLE gather the sequence in global
    token order where they need it. The batch metadata stays global."""
    return (
        get_parallel().enable_cp_tp_group_sharing
        and forward_batch.attn_cp_metadata is not None
        and is_cp_active(forward_batch)
    )


def _linear_attn_options():
    """Linear attention scans the sequence in token order, and its output owes
    the sum over the group its heads are partitioned over."""
    return dict(
        tp_group=(
            SumGroup.TP if linear_attn_parallel_group() == "tp" else SumGroup.ATTN_TP
        ),
        in_token_order=True,
    )


def _qwen4_exp_stage_facts(config, layer_id, *, residual=None, linear_attention=False):
    """The attention and FFN stages a gated hyper-connection layer of either
    kind declares: the model's shared declaration function (see make_layers),
    which the layer declares itself with. ``residual`` is the layer's own
    reads and updates of the streams; without it, the stages declare what
    those do. A PLE layer's attention read needs every row, for the PLE
    embedding is computed for all of them. ``linear_attention`` for a GDN
    layer."""
    if residual is None:
        residual = GatedResidualState.facts(
            attn_reads_every_row=_has_ple(layer_id, config)
        )
    sparse = _qwen3_5_is_moe(config)
    return (
        declare_attn(
            read=residual.attn_readout,
            update=residual.attn_update,
            **(_linear_attn_options() if linear_attention else {}),
        ),
        declare_ffn(
            sparse=sparse,
            next_layer_sparse=sparse,
            read=residual.ffn_readout,
            update=residual.ffn_update,
        ),
    )


def _build_qwen4_exp_stages(config, layer_id, residual, *, linear_attention=False):
    """The attention and FFN stage boundaries of one gated hyper-connection
    layer, declared by _qwen4_exp_stage_facts with the layer's own reads and
    updates (``residual``).

    Each read normalizes the streams itself, so neither stage binds a norm, and
    the writes are gated injections, so neither stage offers a fused
    add-and-norm candidate.
    """
    attn, ffn = _qwen4_exp_stage_facts(
        config, layer_id, residual=residual, linear_attention=linear_attention
    )
    return append_stages((attn, None), (ffn, None))


def _prepare_decode_moe_comm(mlp):
    # qwen4_decode pulls in CUDA-only communication kernels (tvm_ffi), so
    # only import it where its Blackwell decode path can be enabled.
    if not (_is_cuda and isinstance(mlp, Qwen2MoeSparseMoeBlock)):
        return None
    from sglang.srt.layers.moe.qwen4_decode import prepare_qwen4_decode_comm

    return prepare_qwen4_decode_comm(mlp)


def _sp_moe_keeps_local_rows() -> bool:
    a2a = get_moe_a2a_backend()
    return a2a.is_deepep() or a2a.is_megamoe()


class Qwen4ExpLayerExtensionMixin:
    stage_facts = staticmethod(_qwen4_exp_stage_facts)

    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        linear_attention: bool = False,
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None
        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None

        # The gated reads normalize the streams themselves, so these layers
        # have neither of the norms their base class builds.
        for attr_name in ("input_layernorm", "post_attention_layernorm"):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if _has_ple(layer_id, config):
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # Strip the block-type segment like the dense mlp (PLE is attn's sibling);
            # else the quant prefix misses the ckpt skip-list -> NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config,
                quant_config=quant_config,
                prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                layer_id=layer_id,
                ple_layer_index=ple_layer_index,
            )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.attn_boundary, self.ffn_boundary = _build_qwen4_exp_stages(
            config,
            layer_id,
            GatedResidualState(
                expand=self._widen_streams,
                attn_mix=self._attn_mix,
                ffn_mix=self._ffn_mix,
                attn_combine=self._attn_combine,
                ffn_combine=self._ffn_combine,
                # The PLE embedding is computed for every row.
                attn_reads_every_row=_has_ple(layer_id, config),
            ).residual_ops(),
            linear_attention=linear_attention,
        )

        self._decode_moe_comm = _prepare_decode_moe_comm(self.mlp)

    @contextmanager
    def hc_norms(self, prepared_norm, next_norm):
        norms = _HCNorms(prepared_norm, next_norm)
        # A prepared norm can only follow its residual without row movement.
        self._hc_norms = (
            norms
            if get_parallel().attn_dp_size == 1
            and get_parallel().attn_cp_size == 1
            and get_parallel().moe_ep_size == 1
            and not get_attn_tp_context().input_scattered
            and get_moe_a2a_backend().is_none()
            else None
        )
        try:
            yield norms
        finally:
            self._hc_norms = None

    def _widen_streams(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Open the layer stack's input into one stream per hyper connection.
        An MTP draft is handed streams that are already widened."""
        hc_dim = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] == hc_dim:
            return hidden_states
        assert hidden_states.shape[-1] == self.hidden_size
        return torch.cat([hidden_states for _ in range(self.hc_count)], dim=-1)

    def _attn_mix(self, residual: torch.Tensor):
        """The attention stage's read. A PLE layer's embedding is this layer's
        own contribution to the streams and joins them before the read."""
        if self.ple is not None:
            residual = self._add_ple_embedding(residual)
        prepared_norm = (
            self._hc_norms.attn_input
            if self._hc_norms is not None and self.ple is None
            else None
        )
        return self.attn_hyper_connection.mix(residual, prepared_norm=prepared_norm)

    def _attn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.attn_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.ffn_input = (
            self.attn_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self.mlp_hyper_connection.hc_norm
            )
        )
        return hidden_states

    def _ffn_mix(self, residual):
        prepared_norm = self._hc_norms.ffn_input if self._hc_norms is not None else None
        return self.mlp_hyper_connection.mix(residual, prepared_norm=prepared_norm)

    def _ffn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(hidden_states, residuals)
        hidden_states, self._hc_norms.output = (
            self.mlp_hyper_connection.combine_and_normalize(
                hidden_states, residuals, self._hc_norms.next_norm
            )
        )
        return hidden_states

    def _add_ple_embedding(self, residual: torch.Tensor) -> torch.Tensor:
        forward_batch, ple_batch = self._ple_forward_batch, self._ple_batch
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            output = torch.empty_like(residual)
            _breakable_ple_forward(
                ple=self.ple, hidden_states=residual, batch=ple_batch, output=output
            )
            return output
        if ple_batch is None:
            if not _get_ple_forward_mode(forward_batch).is_idle():
                raise RuntimeError("non-idle Qwen4 PLE forward is missing its batch")
            self.ple.forward_idle(forward_batch)
            return residual
        if _shards_rows_over_cp(forward_batch):
            # The n-gram window and the short conv read the sequence in global
            # token order: run on the gathered rows, keep this rank's rows.
            full_rows = cp_gather_after_forward(residual, forward_batch)
            embedding = self.ple(full_rows, forward_batch, ple_batch)
            return residual + cp_shard_hidden_states(embedding, forward_batch)
        return residual + self.ple(residual, forward_batch, ple_batch)

    def _prepare_attn_stage(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],
        captured: Optional[AuxHiddenStateList] = None,
    ) -> torch.Tensor:
        # The read runs inside prepare and reaches the PLE batch through the
        # layer for the duration of that call.
        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch
        try:
            hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        finally:
            self._ple_forward_batch = self._ple_batch = None
        if captured is not None:
            captured.capture(hidden_states)
        return hidden_states

    def _run_ffn_stage(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        if (
            self._decode_moe_comm is not None
            and hidden_states.shape[0] == 1
            and hidden_states.dtype == torch.bfloat16
            and not get_attn_tp_context().input_scattered
            and not torch.compiler.is_compiling()
        ):
            # The lease was cached at construction and the mode is a process global
            # a caller can enable later, so the run mode is re-read here.
            from sglang.srt.layers.communication.ar_fusion import (
                fused_push_plane_allowed,
            )

            if fused_push_plane_allowed():
                from sglang.srt.layers.moe.qwen4_decode import qwen4_decode_moe

                hidden_states = qwen4_decode_moe(
                    hidden_states, self.mlp, self._decode_moe_comm
                )
                return self.ffn_boundary.complete_now(
                    hidden_states, forward_batch, already_reduced=True
                )
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):
                if get_forward().sp_active:
                    if _sp_moe_keeps_local_rows():
                        with get_forward().scoped(sp_active=False):
                            hidden_states = self.mlp(
                                hidden_states,
                                forward_batch,
                                defer_finalize=False,
                            )
                    else:
                        hidden_states = layernorm_sp.run_replicated_token_rows(
                            hidden_states,
                            lambda full_tokens: self.mlp(
                                full_tokens,
                                forward_batch,
                                defer_finalize=False,
                            ),
                            output_is_tp_partial=not post_experts_output_is_complete(
                                is_tp_path=True
                            ),
                        )
                else:
                    hidden_states = self.mlp(
                        hidden_states,
                        forward_batch,
                        defer_finalize=ffn_exit.defer_moe_finalize,
                    )
            else:
                hidden_states = self.mlp(hidden_states)
        return ffn_exit.finish(hidden_states)


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    stage_facts = staticmethod(partial(_qwen4_exp_stage_facts, linear_attention=True))

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        self._init_qwen4_exp_layer_extensions(
            config, layer_id, quant_config, prefix, linear_attention=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)

        hidden_states = self._prepare_attn_stage(
            hidden_states,
            forward_batch,
            kwargs.get("ple_batch"),
            kwargs.get("captured_last_layer_outputs"),
        )

        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full_tokens: self.linear_attn(full_tokens, forward_batch),
                    output_is_tp_partial=True,
                )
            else:
                hidden_states = self.linear_attn(hidden_states, forward_batch)

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        return self._run_ffn_stage(hidden_states, forward_batch)


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        self.kv_fp4_quant = (
            config.source_model_type in QWEN4_MODEL_TYPES
            and get_model().kv_cache_dtype != "fp4_e4m3_block16"
        )
        # The prefill graphs' top-k bridges, newest first. Buckets share the newest.
        self._qsa_prefill_topk_bridges: list = []
        if self.is_qsa:
            self.indexer = build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            rows = hidden_states.shape[0]
            bridges = self._qsa_prefill_topk_bridges
            output = (
                bridges[0][:rows] if bridges and bridges[0].shape[0] >= rows else None
            )
            # A capture records the bridge it is given; the warmup before it
            # allocates one.
            assert output is not None or _current_capture_var.get() is None, (
                "qsa top-k bridge not allocated before capture"
            )
            _breakable_qsa_indexer(
                layer=self,
                hidden_states=hidden_states,
                positions=positions,
                output=output,
            )
            if output is None:  # first run: the break allocated the bridge
                output = bridges[0][:rows]
            return output
        return self._compute_qsa_topk_indices_eager(
            hidden_states=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
        )

    def _compute_qsa_topk_indices_eager(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata

        sparse_backend = get_attn_backend().resolve(forward_batch.forward_mode)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            sparse_backend, self.layer_id, forward_batch
        )
        indexer_kwargs = {}
        if _shards_rows_over_cp(forward_batch):
            # Prefill CP: this rank's rows select against the index keys of the
            # whole sequence, gathered in token order with the RoPE positions
            # the model split (the batch keeps them whole).
            indexer_kwargs["cp_global_rope_positions"] = (
                forward_batch.mrope_positions
                if positions.ndim == 2
                else forward_batch.positions
            )
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
            **indexer_kwargs,
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        if should_capture is not None and should_capture(forward_batch):
            sparse_backend.capture_mtp_sparse_indices(
                topk_indices, forward_batch, self.layer_id, metadata=indexer_metadata
            )
        return topk_indices

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        idle_qsa = self.is_qsa and _get_ple_forward_mode(forward_batch).is_idle()
        overlap_indexer = (
            self.is_qsa
            and not idle_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            # Graph breaks must stay off the decode overlap stream.
            and not is_in_breakable_cuda_graph()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )
        attention_kwargs = {}
        if overlap_indexer:
            # Safe to overlap: the indexer reads only hidden_states/positions,
            # and writes QSA-private pool buffers.
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        if idle_qsa:
            # Padded draft ranks still participate in the projections, but have
            # no live sparse indices or output gate to apply.
            output, _ = self.o_proj(q.new_zeros(q.shape[0], self.q_size))
            return output
        if self.kv_fp4_quant:
            if _is_npu:
                from sgl_kernel_npu.operators.quant import (
                    fake_quant_compressed_kv as npu_fake_quant_compressed_kv,
                )

                # One launch, with independent E4M3 scales for K and V.
                k, v = npu_fake_quant_compressed_kv(k, v)
            else:
                k = _kv_fp4_round_trip(k, self.head_dim)
                v = _kv_fp4_round_trip(v, self.head_dim)

        if overlap_indexer:
            with torch.cuda.stream(self.alt_stream):
                topk_indices = self._compute_qsa_topk_indices(
                    hidden_states, positions, forward_batch
                )
            current_stream.wait_stream(self.alt_stream)
            # Allocated on alt_stream, consumed by attention on the current
            # stream; tell the caching allocator before alt_stream is reused.
            topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
        elif self.is_qsa:
            if _shards_rows_over_cp(forward_batch) and not get_is_capture_mode():
                # Every CP rank issues the K/V gather before the index-key
                # gather, overlapping it with the indexer's local computation.
                get_attn_backend().resolve(forward_batch.forward_mode).prefetch_cp_kv(
                    self.attn, k, v, forward_batch
                )
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )

        if (
            gate is not None
            and "topk_indices" in attention_kwargs
            and not _is_npu
            and q.is_cuda
        ):
            attention_kwargs["output_gate"] = gate
            gate = None
        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        if gate is not None:
            # The NPU compatibility layer can also report is_cuda.
            if _is_npu:
                attn_output = npu_fused_sigmoid_mul(
                    attn_output, gate.reshape_as(attn_output)
                )
            elif attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        hidden_states = self._prepare_attn_stage(
            hidden_states,
            forward_batch,
            kwargs.get("ple_batch"),
            kwargs.get("captured_last_layer_outputs"),
        )

        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full_tokens: self.self_attention(
                        positions=positions,
                        hidden_states=full_tokens,
                        forward_batch=forward_batch,
                    ),
                    output_is_tp_partial=True,
                    total_rows=positions.shape[-1],
                )
            else:
                hidden_states = self.self_attention(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                )

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        return self._run_ffn_stage(hidden_states, forward_batch)


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES
    capture_final_mix = False

    def set_dflash_layers_to_capture(self, layers_to_capture: list[int]):
        num_layers = self.config.num_hidden_layers
        self.capture_final_mix = num_layers in layers_to_capture
        super().set_dflash_layers_to_capture(
            [layer_id for layer_id in layers_to_capture if layer_id != num_layers]
        )
        self.layers_to_capture = layers_to_capture

    def _build_embed_tokens(self, config: Qwen4ExpTextConfig) -> nn.Module:
        if not self.pp_group.is_first_rank:
            return PPMissingLayer()
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            use_attn_tp_group=is_dp_attention_enabled(),
        )

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
    ) -> None:
        if _use_aiter and is_gfx95_supported():
            register_gfx950_unquantized_gemm_shapes(
                rowmajor_weights=_GFX950_ROWMAJOR_WEIGHTS
            )
        super().__init__(config, quant_config, prefix, is_nextn)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = any(
            self.layers[layer_id].ple is not None
            for layer_id in range(self.start_layer, self.end_layer)
        )
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )

    def prewarm_fused_hc(self) -> None:
        # Every layer's HC sites share one kernel specialization; the mixer has no inject.
        self.layers[self.start_layer].attn_hyper_connection.prewarm_fused_hc()
        if self.pp_group.is_last_rank:
            self.hyper_connection_mixer.prewarm_fused_hc()

    def prepare_before_cuda_graph_capture(self, model_runner) -> None:
        super().prepare_before_cuda_graph_capture(model_runner)
        if get_disagg().disaggregation_mode == "decode":
            return
        for layer in self.layers[self.start_layer : self.end_layer]:
            if isinstance(layer, Qwen4ExpAttentionDecoderLayer) and layer.is_qsa:
                # Every layer runs the same kernels.
                start = time.perf_counter()
                model_runner.attn_backend.resolve(
                    ForwardMode.EXTEND
                ).precompile_prefill_kernels(
                    layer.attn, layer.indexer, model_runner.dtype
                )
                logger.info(
                    "Precompiled Qwen4 prefill kernels in %.1f s",
                    time.perf_counter() - start,
                )
                break

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        shards_rows = _shards_rows_over_cp(forward_batch)
        if shards_rows:
            hidden_states, positions = cp_split_before_forward(
                hidden_states, positions, forward_batch
            )

        breakable_ple = (
            self.has_ple
            and is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_extend()
        )
        ple_batch = None
        if breakable_ple:
            ple_batch = _BreakablePLEBatch()
            _breakable_prepare_ple_batch(
                input_ids=input_ids,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
                holder=ple_batch,
            )
        elif self.has_ple:
            ple_batch = _prepare_ple_batch(
                input_ids=input_ids,
                forward_batch=forward_batch,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
            )
        aux_hidden_states = AuxHiddenStateList()
        prepared_norm = None
        try:
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                if i + 1 < self.end_layer:
                    next_ple = self.layers[i + 1].ple
                    if next_ple is not None:
                        if breakable_ple:
                            _breakable_ple_prefetch(ple=next_ple, batch=ple_batch)
                        else:
                            next_ple.start_prefetch(
                                batch=ple_batch, forward_batch=forward_batch
                            )
                next_norm = None
                if i + 1 < self.end_layer:
                    next_layer = self.layers[i + 1]
                    if next_layer.ple is None:
                        next_norm = next_layer.attn_hyper_connection.hc_norm
                elif self.pp_group.is_last_rank:
                    next_norm = self.hyper_connection_mixer.hc_norm
                with (
                    get_global_expert_distribution_recorder().with_current_layer(i),
                    layer.hc_norms(prepared_norm, next_norm) as norms,
                ):
                    hidden_states = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        ple_batch=ple_batch,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )

                prepared_norm = norms.output
        except Exception:
            # Callers may catch a failed forward and reuse the model.
            for i in range(self.start_layer, self.end_layer):
                ple = self.layers[i].ple
                if ple is not None:
                    ple.drop_prefetch()
            raise

        if breakable_ple:
            _breakable_commit_ple_batch(batch=ple_batch)
        else:
            _commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)

        if not self.pp_group.is_last_rank:
            # The streams ride in the widened hidden state: the FFN write-back
            # already wrote them, so to_pp sends no separate residual.
            return residual_batch.to_pp(hidden_states, forward_batch)

        hc_hidden_states = hidden_states
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            _MixStreams(self.hyper_connection_mixer, prepared_norm),
        )
        if self.capture_final_mix:
            aux_hidden_states.capture(hidden_states)
        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
            # Only hidden-state capture reads the streams; gather them for it.
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
        if forward_batch.forward_mode.is_idle():
            hc_hidden_states = None
        return hidden_states, hc_hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @staticmethod
    def _captured_hc_hidden_states(
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.Tensor]:
        if not layernorm_sp.runs_sp(forward_batch.forward_mode, input_ids.shape[0]):
            return hidden_states
        capture = forward_batch.capture_hidden_mode
        if capture is None or not capture.need_capture():
            return None
        return layernorm_sp.sp_exit_gather(
            hidden_states,
            num_tokens=input_ids.shape[0],
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        # mm routine passes input_ids=None; PLE needs the real ids.
        if input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(model_output, PPProxyTensors):
            return model_output
        hidden_states, hc_hidden_states, aux_hidden_states = model_output
        if hc_hidden_states is not None:
            hc_hidden_states = self._captured_hc_hidden_states(
                hc_hidden_states,
                input_ids,
                forward_batch,
            )
        self.last_hc_hidden_states = hc_hidden_states
        if self.layers_to_capture:
            return hidden_states, aux_hidden_states
        return hidden_states


def _expert_mapping_matcher(expert_params_mapping):
    """The entries of ``expert_params_mapping`` whose weight name occurs in a
    checkpoint name, in mapping order: what a scan of the whole mapping visits,
    without testing every expert of every projection for each name."""
    by_weight_name = {}
    for index, mapping in enumerate(expert_params_mapping):
        by_weight_name.setdefault(mapping[1], (index, mapping))
    projections = sorted({name.split(".")[2] for name in by_weight_name})
    if not projections:
        return lambda name: ()
    # Lookahead so overlapping occurrences are found, as substring tests would.
    pattern = re.compile(
        r"(?=(experts\.\d+\.(?:" + "|".join(map(re.escape, projections)) + r")\.))"
    )

    def match(name: str):
        hits = {
            by_weight_name[found]
            for found in pattern.findall(name)
            if found in by_weight_name
        }
        return [mapping for _, mapping in sorted(hits)]

    return match


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_sglang_mapper = None
    capture_hc_with_aux = False
    supported_lora_modules = Qwen3_5ForCausalLM.supported_lora_modules

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        return self.model.get_hidden_dim(module_name, layer_idx)

    def should_apply_lora(self, module_name: str) -> bool:
        return module_name.startswith("model.layers.")

    def prepare_before_cuda_graph_capture(self, model_runner) -> None:
        prepare = getattr(self.model, "prepare_before_cuda_graph_capture", None)
        if prepare is not None:
            prepare(model_runner)

    shared_experts_appended_by_layer = True

    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        return "rotary_emb.inv_freq" in name or "mtp" in name

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return Qwen4ExpVLModel.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    @staticmethod
    def num_fusable_shared_experts(hf_config) -> int:
        return Qwen4ExpVLModel.num_fusable_shared_experts(hf_config)

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        # A fused shared expert is loaded into routed slot `num_experts`.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        self.is_mrope_enabled = (
            "mrope_section" in rope_config and not self.language_model_only
        )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )
        self._is_joint_head_arch = config.architectures == [
            "Qwen4ExpForConditionalGeneration"
        ]
        self._joint_head_config: Optional[dict] = None
        if self._is_joint_head_arch:
            model = get_model()
            joint_head_config = load_joint_head_config(model.model_path, model.revision)
            if joint_head_config is not None:
                # A Clef checkpoint, whose joint schema head scores every option
                # of every question from the final hidden states and LM head rows.
                self._joint_head_config = dict(joint_head_config)
                self.pooler = JointSchemaPooler(
                    JointSchemaHead(**joint_head_config), lambda: self.lm_head.weight
                )

    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
        head = self.lm_head.weight if self.pp_group.is_last_rank else None
        return embed, head

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            if not self.capture_aux_hidden_states:
                output.hidden_states = hc_hidden_states
            elif self.capture_hc_with_aux and output.hidden_states is not None:
                output.hidden_states = torch.cat(
                    (output.hidden_states, hc_hidden_states), dim=-1
                )
        return output

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # Checkpoints use the qwen3.5 head-first in_proj layout,
            # matching Qwen3_5GatedDeltaNet's forward, not qwen3-next's group-first.
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)
        # A fused shared expert lives in routed slot `num_experts`, so the
        # mapping has to cover one more expert than the config declares.
        num_fused_shared_experts = self.num_fused_shared_experts
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts + num_fused_shared_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        match_expert_params = _expert_mapping_matcher(expert_params_mapping)
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        def copy_ple_rows_to_tp_embedding(
            emb,
            loaded_weight: torch.Tensor,
            row_start: int,
            row_end: int,
            *,
            target_tensor: Optional[torch.Tensor] = None,
        ) -> None:
            dst = emb.weight.data if target_tensor is None else target_tensor
            tp_start = getattr(
                emb, "storage_row_start", emb.shard_indices.org_vocab_start_index
            )
            tp_end = getattr(
                emb, "storage_row_end", emb.shard_indices.org_vocab_end_index
            )
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                dst[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=dst.device, dtype=dst.dtype
                    )
                )

        # Print warning once per load_weights() call
        ple_warned_downcast = False

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            nonlocal ple_warned_downcast

            if ".ngram_embedding.shard_" not in name:
                return False
            import re

            match = re.search(
                r"\.ngram_embedding\.shard_(\d+)\.(weight|weight_scale)$", name
            )
            if not match:
                return False
            shard_idx = int(match.group(1))
            tensor_kind = match.group(2)
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if shard_idx < 0 or shard_idx >= ple_num_sync_shards:
                raise ValueError(
                    f"PLE shard index out of range for {name}: "
                    f"got {shard_idx}, expected [0, {ple_num_sync_shards})"
                )
            if loaded_weight.ndim != 2:
                raise ValueError(
                    f"Expected 2-D PLE shard tensor for {name}, "
                    f"got shape {tuple(loaded_weight.shape)}"
                )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            expected_rows = max(0, min(shard_size, emb.org_vocab_size - shard_start))
            if actual_rows != expected_rows:
                raise ValueError(
                    f"Row count mismatch for PLE shard {name}: expected {expected_rows} "
                    f"rows (org_vocab_size={emb.org_vocab_size}, "
                    f"split_ngram_parts={ple_num_sync_shards}), got {actual_rows}"
                )
            shard_end = shard_start + actual_rows
            shard_key = (mod_prefix, tensor_kind)
            seen_shards = loaded_ple_shards.setdefault(shard_key, set())
            if shard_idx in seen_shards:
                raise ValueError(f"Duplicate PLE shard {name}")

            if tensor_kind == "weight_scale":
                if not ple_mod.is_nvfp4_ngram:
                    raise ValueError(
                        f"Unexpected sharded PLE weight_scale {name} for non-NVFP4 "
                        'ngram_embedding (set ple_embedding_dtype="nvfp4" or declare '
                        "NVFP4 in hf_quant_config.json)"
                    )
                if loaded_weight.dtype != emb.weight_scale.dtype:
                    raise ValueError(
                        f"Dtype mismatch for {name}: expected {emb.weight_scale.dtype}, "
                        f"got {loaded_weight.dtype}"
                    )
                if loaded_weight.shape[1] != emb.weight_scale.shape[1]:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected width "
                        f"{emb.weight_scale.shape[1]}, got {tuple(loaded_weight.shape)}"
                    )
                if actual_rows > 0:
                    copy_ple_rows_to_tp_embedding(
                        emb,
                        loaded_weight,
                        shard_start,
                        shard_end,
                        target_tensor=emb.weight_scale.data,
                    )
                seen_shards.add(shard_idx)
                loaded_ple_rows[shard_key] = (
                    loaded_ple_rows.get(shard_key, 0) + actual_rows
                )
                return True

            if ple_mod.is_nvfp4_ngram:
                if loaded_weight.dtype != torch.uint8:
                    raise ValueError(
                        f"Dtype mismatch for packed NVFP4 PLE weight {name}: "
                        f"expected torch.uint8, got {loaded_weight.dtype}"
                    )
                if loaded_weight.shape[1] != emb.weight.shape[1]:
                    raise ValueError(
                        f"Shape mismatch for packed NVFP4 PLE weight {name}: "
                        f"expected width {emb.weight.shape[1]}, got {tuple(loaded_weight.shape)}"
                    )
                if actual_rows > 0:
                    copy_ple_rows_to_tp_embedding(
                        emb, loaded_weight, shard_start, shard_end
                    )
                seen_shards.add(shard_idx)
                loaded_ple_rows[shard_key] = (
                    loaded_ple_rows.get(shard_key, 0) + actual_rows
                )
                return True

            if (
                loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not ple_warned_downcast:
                    ple_warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            if actual_rows > 0:
                copy_ple_rows_to_tp_embedding(
                    emb, loaded_weight, shard_start, shard_end
                )
            seen_shards.add(shard_idx)
            loaded_ple_rows[shard_key] = loaded_ple_rows.get(shard_key, 0) + actual_rows
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        loaded_ple_shards: Dict[Tuple[str, str], Set[int]] = {}
        loaded_ple_rows: Dict[Tuple[str, str], int] = {}
        skipped_visual_count = 0

        for name, loaded_weight in weights:
            if f"pooler.head.{name}" in params_dict:
                name = f"pooler.head.{name}"
            if name.startswith("pooler.head.") and name in params_dict:
                default_weight_loader(params_dict[name], loaded_weight)
                loaded_params.add(name)
                continue
            if self.is_unused_checkpoint_weight(name):
                continue
            if "visual" in name and self.visual is None:
                skipped_visual_count += 1
                continue
            if "language_model" in name:
                name = name.replace("model.language_model.", "model.")
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")
            if name.endswith(".k_proj.k_scale"):
                name = name.replace(".k_proj.k_scale", ".attn.k_scale")
            elif name.endswith(".v_proj.v_scale"):
                name = name.replace(".v_proj.v_scale", ".attn.v_scale")

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if (
                ".ple.ple_embedding.ngram_embedding." in name
                and name.endswith(".weight")
                and name not in params_dict
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            if (
                not self.pp_group.is_last_rank
                and "model.hyper_connection_mixer." in name
            ):
                continue

            if num_fused_shared_experts > 0 and "mlp.shared_expert." in name:
                # Map mlp.shared_expert.xx_proj to mlp.experts.{num_experts}.xx_proj
                name = name.replace(
                    "mlp.shared_expert.",
                    f"mlp.experts.{num_experts}.",
                )

            is_fused_expert = (
                "experts.gate_up_proj" in name or "experts.down_proj" in name
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                current_expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else match_expert_params(name)
                )
                for mapping in current_expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        assert abs(loaded_weight.item() - 1.0) < 1e-6, (
                            f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                        )
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        partial_update = is_partial_weight_update()
        for mod_prefix, ple_mod in ple_modules.items():
            org_vocab_size = ple_mod.ngram_embedding.org_vocab_size
            w_key = (mod_prefix, "weight")
            s_key = (mod_prefix, "weight_scale")
            w_param = f"{mod_prefix}.ngram_embedding.weight"
            s_param = f"{mod_prefix}.ngram_embedding.weight_scale"
            s2_param = f"{mod_prefix}.ngram_embedding.weight_scale_2"

            if w_key in loaded_ple_rows:
                w_rows = loaded_ple_rows[w_key]
                if w_rows != org_vocab_size:
                    raise ValueError(
                        f"Incomplete PLE shards for {w_param}: "
                        f"loaded {w_rows}/{org_vocab_size} rows"
                    )
                loaded_shard_params.add(w_param)

            if ple_mod.is_nvfp4_ngram:
                if s_key in loaded_ple_rows:
                    s_rows = loaded_ple_rows[s_key]
                    if s_rows != org_vocab_size:
                        raise ValueError(
                            f"Incomplete PLE shards for {s_param}: "
                            f"loaded {s_rows}/{org_vocab_size} rows"
                        )
                    loaded_shard_params.add(s_param)
                if not partial_update:
                    w_rows = loaded_ple_rows.get(w_key, 0)
                    s_rows = loaded_ple_rows.get(s_key, 0)
                    if w_param not in loaded_params and w_rows != org_vocab_size:
                        raise ValueError(
                            f"Incomplete or missing NVFP4 PLE weight shards for {w_param}: "
                            f"loaded {w_rows}/{org_vocab_size} rows"
                        )
                    if s_param not in loaded_params and s_rows != org_vocab_size:
                        raise ValueError(
                            f"Incomplete or missing NVFP4 PLE scale shards for {s_param}: "
                            f"loaded {s_rows}/{org_vocab_size} rows"
                        )
                    if s2_param not in loaded_params:
                        raise ValueError(f"Missing NVFP4 PLE global scale {s2_param}")

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)

        if skipped_visual_count > 0:
            logger.info(
                f"Qwen4 load_weights: skipped {skipped_visual_count} visual weights"
            )

        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()

        if (
            isinstance(self.pooler, JointSchemaPooler)
            and not is_partial_weight_update()
        ):
            self._load_joint_head()
            loaded_params.update(
                f"pooler.head.{name}" for name, _ in self.pooler.head.named_parameters()
            )

        return loaded_params

    def _validate_disk_weight_update_source(
        self, model_path: str, revision: Optional[str]
    ) -> Optional[str]:
        if not self._is_joint_head_arch:
            return None
        try:
            target_head_config = load_joint_head_config.__wrapped__(
                model_path, revision
            )
        except Exception as e:
            return (
                f"Failed to read target joint_head_config.json from {model_path!r}: {e}"
            )
        if not isinstance(self.pooler, JointSchemaPooler):
            if target_head_config is not None:
                return (
                    "Cannot update a generative Qwen4Exp model from a Clef "
                    f"joint-schema checkpoint ({model_path!r}). Restart the server."
                )
            return None
        if target_head_config is None:
            return (
                f"Target checkpoint {model_path!r} is missing joint_head_config.json "
                "required by the active Clef joint-schema head."
            )
        if target_head_config != self._joint_head_config:
            return (
                f"Target checkpoint {model_path!r} joint_head_config.json does not "
                "match the loaded joint-schema head configuration."
            )
        try:
            head_path = cached_file(
                model_path, "joint_head.safetensors", revision=revision
            )
            with safe_open(head_path, framework="pt") as f:
                expected = {
                    name: tuple(tensor.shape)
                    for name, tensor in self.pooler.head.state_dict().items()
                }
                actual = {
                    name: tuple(f.get_slice(name).get_shape()) for name in f.keys()
                }
        except Exception as e:
            return (
                f"Target checkpoint {model_path!r} joint_head.safetensors is invalid "
                f"or unreadable: {e}"
            )
        if actual != expected:
            return (
                f"Target checkpoint {model_path!r} joint_head.safetensors keys or "
                "shapes do not match the loaded joint-schema head."
            )
        return None

    def _load_joint_head(self) -> None:
        model = get_model()
        state_dict = load_file(
            cached_file(
                model.model_path, "joint_head.safetensors", revision=model.revision
            )
        )
        self.pooler.head.load_state_dict(state_dict, strict=True)

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.quantization.unquant import precompile_splitk_tactics

        if precompile_splitk_tactics():
            logger.info("Precompiled BF16 split-K GEMM tactics for Qwen4-Exp")
        self.model.prewarm_fused_hc()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]
