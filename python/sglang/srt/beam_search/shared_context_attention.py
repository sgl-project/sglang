# Copyright 2026 SGLang Team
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
"""Shared-context decode attention for wide beam batches."""

from __future__ import annotations

import logging
import weakref
from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_exec,
    get_memory,
    get_parallel,
    get_platform,
    get_schedule,
)
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class BeamAttentionBucket(msgspec.Struct):
    row_indices: torch.Tensor
    context_slots: torch.Tensor
    context_cu_seqlens: torch.Tensor
    decode_slots: torch.Tensor
    beam_width: int
    decode_lens: torch.Tensor
    packed: torch.Tensor

    @classmethod
    def from_packed(cls, packed, decode_slots, *, beam_width):
        groups = decode_slots.size(0)
        sizes = (groups * beam_width, groups + 1, groups)
        rows, cu, depths, context = packed.split((*sizes, packed.numel() - sum(sizes)))
        return cls(
            rows.view(groups, beam_width),
            context,
            cu,
            decode_slots,
            beam_width,
            depths,
            packed,
        )


class BeamAttentionMetadata(msgspec.Struct):
    buckets: list[BeamAttentionBucket]
    num_rows: int
    qsa_full_context: bool = False
    qsa_keep_indexer_state: bool = True
    qsa_graph_width: Optional[int] = None
    qsa_decode_len: int = 0


def enabled(model_runner: ModelRunner) -> bool:
    override = envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get()
    if override is not None:
        return override
    if get_exec().deterministic.enable_deterministic_inference:
        return False
    config = model_runner.model_config
    return (
        model_runner.token_to_kv_pool_allocator.state is not None
        or config.num_attention_layers > config.num_hidden_layers
    )


def supports_paged_beams(allocator: BaseTokenToKVPoolAllocator) -> bool:
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    return (
        type(allocator) is PagedTokenToKVPoolAllocator
        and allocator.storage is None
        and allocator.state is not None
        and get_platform().is_cuda
        and get_memory().disable_radix_cache
        and get_parallel().attn_cp_size == 1
        and not get_parallel().dcp_enabled
        and not get_schedule().launches_before_result
    )


def resolve_attention_kernel(model_runner: ModelRunner) -> Callable:
    """The kernel the attention backend runs for every bucket, picked at its startup."""
    if envs.SGLANG_USE_BEAM_SHARED_CONTEXT_SPLIT_KV.get():
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.layers.radix_attention import RadixAttention

        if model_runner.model_config.attention_arch == AttentionArch.MHA and all(
            module.head_dim == module.v_head_dim
            for module in model_runner.model.modules()
            if isinstance(module, RadixAttention)
        ):
            from sglang.kernels.ops.attention.beam_shared_context_split_kv import (
                shared_context_attention_split_kv,
            )

            return shared_context_attention_split_kv
        logger.warning(
            "Split-KV beam attention requires MHA with matching K/V head dimensions; "
            "using the default shared-context kernel."
        )
    from sglang.kernels.ops.attention.beam_shared_context import (
        shared_context_attention,
    )

    return shared_context_attention


def has_shared_context(forward_batch: ForwardBatch) -> bool:
    return (
        forward_batch.beam is not None
        and forward_batch.beam.attention_metadata is not None
        and not forward_batch.beam.attention_metadata.qsa_full_context
    )


def qsa_shared_context(forward_batch: ForwardBatch) -> Optional[BeamAttentionMetadata]:
    beam = forward_batch.beam
    metadata = None if beam is None else beam.attention_metadata
    return metadata if metadata is not None and metadata.qsa_full_context else None


def _unsupported_reason(model_runner: ModelRunner) -> Optional[str]:
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    layers = [
        layer
        for layer in model_runner.model.modules()
        if isinstance(layer, RadixAttention)
    ]
    allocator = model_runner.token_to_kv_pool_allocator
    pool = allocator.get_kvcache()
    qsa = isinstance(pool, QSATokenToKVPool)
    relative_bias = model_runner.decode_attention_backend_str == "fa4" and any(
        layer.beam_shared_relative_bias for layer in layers
    )
    if qsa:
        if not supports_paged_beams(allocator):
            return "the QSA pool does not support paged beam search"
        if (
            not get_platform().is_sm90
            or pool.qsa_block_topk != 512
            or type(pool.full_kv_pool) is not MHATokenToKVPool
            or pool.full_kv_pool.use_hnd
            or pool.full_kv_pool.is_quantized_kv_cache
            or is_batch_invariant_mode_enabled()
        ):
            return (
                "unpruned QSA needs Hopper, top-512 block selection, an unquantized "
                "NHD KV pool, and non-deterministic mode"
            )
    elif relative_bias:
        if not get_platform().is_sm90:
            return "shared relative-bias attention uses the Hopper FA4 reduction order"
        if (
            model_runner.model_config.is_hybrid_swa
            or allocator.page_size != 1
            or not get_memory().disable_radix_cache
            or get_parallel().attn_cp_size != 1
        ):
            return "relative-bias beam attention needs a static page-size-1 pool without SWA retirement, radix caching, or context parallelism"
    elif model_runner.decode_attention_backend_str != "flashinfer":
        return "the decode backend has no compatible shared beam attention layers"
    if model_runner.sliding_window_size is not None and not relative_bias:
        return "sliding-window attention is not supported"
    if model_runner.model_config.is_encoder_decoder:
        return "encoder-decoder models are not supported"
    if model_runner.model_config.attention_arch not in (
        AttentionArch.MHA,
        AttentionArch.MLA,
    ):
        return "only dense MHA and MLA attention are supported"
    if get_parallel().dcp_enabled:
        return "decode context parallelism is not supported"
    if model_runner.token_to_kv_pool_allocator.storage is not None:
        return "unified memory uses virtual KV slot ids"
    if model_runner.kv_cache_dtype not in (torch.float16, torch.bfloat16):
        return "the KV cache dtype must be float16 or bfloat16"
    if get_exec().overlap.enable_two_batch_overlap:
        return "two-batch overlap is enabled"
    for layer in layers:
        if layer.logit_cap > 0:
            return "attention logit caps are not supported"
        if (
            relative_bias
            and layer.beam_shared_relative_bias
            and layer.v_head_dim != layer.head_dim
        ):
            return "relative-bias beam attention requires matching K/V head dimensions"
    return None


_support: weakref.WeakKeyDictionary[ModelRunner, bool] = weakref.WeakKeyDictionary()


def supports_shared_context(model_runner: ModelRunner) -> bool:
    """Evaluated once per runner; warns once when the env flag is on but the
    setup falls back to ordinary attention."""
    supported = _support.get(model_runner)
    if supported is None:
        reason = _unsupported_reason(model_runner)
        if (
            reason is not None
            and envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get()
        ):
            logger.warning(
                "SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION is set but "
                "shared-context beam attention is unsupported (%s); "
                "using ordinary attention.",
                reason,
            )
        supported = _support[model_runner] = reason is None
    return supported


def build_metadata(
    batch: ScheduleBatch,
    model_runner: ModelRunner,
) -> Optional[BeamAttentionMetadata]:
    if (
        batch.beam_tail is None
        or not batch.forward_mode.is_decode()
        or not enabled(model_runner)
    ):
        return None
    if torch.device(batch.device).type != "cuda":
        return None
    if not supports_shared_context(model_runner):
        return None
    entries = batch.beam_tail.entries
    if not entries or batch.seq_lens_cpu is None:
        return None

    widths = [entry.end - entry.start + 1 for entry in entries]
    if any(width <= 1 for width in widths):
        return None
    if sum(widths) != len(batch.seq_lens):
        return None

    from sglang.srt.layers.attention.qsa.config import qsa_covers_full_context
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    pool = model_runner.token_to_kv_pool_allocator.get_kvcache()
    if isinstance(pool, QSATokenToKVPool):
        lengths = [int(batch.seq_lens_cpu[entry.leader_idx]) for entry in entries]
        final_len = max(
            entry.group.prompt_len + entry.group.max_new_tokens - 1 for entry in entries
        )
        if not qsa_covers_full_context(
            seq_len=max(final_len, *lengths),
            budget=pool.qsa_token_topk,
            compress_ratio=pool.qsa_compress_ratio,
        ):
            return None
        graph_width = widths[0] if all(width == widths[0] for width in widths) else None
        return BeamAttentionMetadata(
            buckets=[],
            num_rows=len(batch.seq_lens),
            qsa_full_context=True,
            qsa_keep_indexer_state=any(
                not entry.group.next_step_is_final() for entry in entries
            ),
            qsa_graph_width=graph_width,
            qsa_decode_len=max(
                length - entry.group.prompt_len
                for entry, length in zip(entries, lengths, strict=True)
            ),
        )

    num_base_rows = batch.beam_tail.num_base_rows
    req_to_token = model_runner.req_to_token_pool.req_to_token
    entries_by_width: dict[int, list] = {}
    for entry, beam_width in zip(entries, widths, strict=True):
        entries_by_width.setdefault(beam_width, []).append(entry)

    from sglang.kernels.ops.attention.beam_shared_context import (
        pack_beam_attention_slots,
    )

    buckets = []
    for beam_width, bucket_entries in entries_by_width.items():
        descriptors = []
        context_size = 0
        for entry in bucket_entries:
            prompt_len = int(entry.group.prompt_len)
            seq_len = int(batch.seq_lens_cpu[entry.leader_idx])
            decode_len = seq_len - prompt_len
            if decode_len <= 0:
                return None
            descriptors.append(
                (
                    entry.leader_idx,
                    num_base_rows + entry.start,
                    context_size,
                    prompt_len,
                    decode_len,
                )
            )
            context_size += prompt_len

        packed, private = pack_beam_attention_slots(
            batch.req_pool_indices,
            req_to_token,
            async_h2d(descriptors, dtype=torch.int32, device=batch.device),
            beam_width=beam_width,
            total_prompt_tokens=context_size,
            max_prompt_len=max(desc[3] for desc in descriptors),
            max_decode_len=max(desc[4] for desc in descriptors),
        )
        buckets.append(
            BeamAttentionBucket.from_packed(packed, private, beam_width=beam_width)
        )

    return BeamAttentionMetadata(buckets=buckets, num_rows=len(batch.seq_lens))


def forward(
    *,
    q: torch.Tensor,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    shared_context_kernel: Callable,
) -> torch.Tensor:
    assert forward_batch.beam is not None
    metadata = forward_batch.beam.attention_metadata
    assert metadata is not None and layer.logit_cap == 0

    q_heads = layer.tp_q_head_num
    head_dim = layer.head_dim
    flat_q = q.contiguous().view(metadata.num_rows, q_heads, head_dim)
    value_dim = layer.v_head_dim
    output = q.new_empty((metadata.num_rows, q_heads, value_dim))
    for bucket in metadata.buckets:
        shared_context_kernel(
            flat_q,
            k_buffer,
            v_buffer,
            bucket.row_indices,
            bucket.context_slots,
            bucket.context_cu_seqlens,
            bucket.decode_slots,
            bucket.decode_lens,
            output=output,
            softmax_scale=layer.scaling,
        )
    return output.view(-1, q_heads * value_dim)


def forward_relative_bias(
    q: torch.Tensor,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    kv_layers: KVLayerRouter,
    rel_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return softmax partials for Inkling's sink/gate epilogue."""
    from sglang.kernels.ops.attention.beam_shared_context import (
        shared_context_attention,
    )

    assert forward_batch.beam is not None
    metadata = forward_batch.beam.attention_metadata
    assert metadata is not None
    k_buffer, v_buffer = kv_layers.read(layer.layer_id).kv()
    q = q.reshape(metadata.num_rows, layer.tp_q_head_num, layer.head_dim)
    output = q.new_empty(q.shape, dtype=torch.float32)
    stat = q.new_empty(q.shape[:2], dtype=torch.float32)
    total = torch.empty_like(stat)
    for bucket in metadata.buckets:
        shared_context_attention(
            q,
            k_buffer,
            v_buffer,
            bucket.row_indices,
            bucket.context_slots,
            bucket.context_cu_seqlens,
            bucket.decode_slots,
            bucket.decode_lens,
            output=output,
            softmax_scale=layer.scaling,
            rel_bias=rel_bias,
            window_left=(
                -1 if layer.sliding_window_size is None else layer.sliding_window_size
            ),
            softmax_partials=(stat, total),
        )
    return output, stat, total


def matches_hopper_paged_attention(
    layer: RadixAttention, *, rows: int, page_table_width: int
) -> bool:
    from sglang.kernels.arch import current_arch

    window = layer.sliding_window_size
    span = page_table_width if window is None or window < 0 else window + 1
    # Hopper paged decode selects one split of 128-key tiles for this shape.
    # Smaller batches can use multiple splits, changing BF16 beam rankings.
    return span >= 128 and rows * layer.tp_k_head_num > current_arch().num_sms
