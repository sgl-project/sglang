# Copyright 2023-2026 SGLang Team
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

"""Public import facade and runtime helpers for context parallel strategies."""

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from sglang.srt.layers.cp.base import (
    BaseContextParallelMetadata,
    ContextParallelStrategy,
    ContextParallelStrategyKind,
    CPAttentionBackendKind,
    get_cp_strategy,
    is_cp_enabled,
)
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
)
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.layers.cp.zigzag import (
    ContextParallelMetadata,
    ZigzagContextParallelMetadata,
    ZigzagCPStrategy,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.runtime_context import get_parallel, get_schedule, uses_mla_backend

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


def get_cp_sharded_padded(value):
    """Convert a global KV count to local storage for sharded CP storage."""
    strategy = get_cp_strategy()
    return value // strategy.cp_size


def from_cp_sharded(value):
    """Convert a local KV count back to global for sharded CP storage."""
    strategy = get_cp_strategy()
    return value * strategy.cp_size


def get_cp_sharded_padded_cache_indices(value):
    """Recover complete reserved local pages from actual cache-group rows."""
    strategy = get_cp_strategy()
    c = strategy.cp_size
    p = get_schedule().page_size
    # The interval starts at a group boundary; its last group may be partial.
    representatives = value[:: c * p]
    pages = (
        get_cp_sharded_padded_cache_transfer_indices(representatives.to(torch.int64))
        // p
    )
    local = pages[:, None] * p + torch.arange(p, device=value.device)
    return torch.where(
        representatives[:, None] > 0,
        local.to(value.dtype),
        representatives[:, None],
    ).reshape(-1)


def from_cp_sharded_expanded_indices(value):
    """Expand complete local pages into every CP column in cache-row order."""
    strategy = get_cp_strategy()
    c = strategy.cp_size
    p = get_schedule().page_size
    pages = value[::p] // p
    columns = torch.arange(c, device=value.device)
    offsets = torch.arange(p, device=value.device)
    return (
        ((pages[:, None, None] - 1) * c + 1 + columns[None, :, None]) * p
        + offsets[None, None, :]
    ).reshape(-1)


def _ceil_group_count(value, group_size):
    """Count complete groups needed to cover a token endpoint."""
    return (value + group_size - 1) // group_size


def get_cp_sharded_padded_allocation_tokens(value, *, prefix_tokens):
    """Convert raw request tokens to fresh KV capacity for sharded CP storage."""
    strategy = get_cp_strategy()
    page_size = get_schedule().page_size
    group_size = strategy.cp_size * page_size
    return (
        _ceil_group_count(prefix_tokens + value, group_size) * group_size
        - _ceil_group_count(prefix_tokens, group_size) * group_size
    )


def get_cp_sharded_padded_cache_transfer_indices(value):
    """Project cache rows to local rows, preserving shape, dtype and sentinels."""
    strategy = get_cp_strategy()
    c = strategy.cp_size
    p = get_schedule().page_size
    shifted = value.to(torch.int64) + (c - 1) * p
    local = (shifted // (c * p)) * p + shifted % p
    return torch.where(value > 0, local.to(value.dtype), value)


def get_cp_sharded_padded_allocation_lengths(value):
    """Convert request endpoints to reserved local capacity for allocation."""
    strategy = get_cp_strategy()
    page_size = get_schedule().page_size
    group_size = strategy.cp_size * page_size
    return _ceil_group_count(value, group_size) * page_size


def get_cp_sharded_padded_allocation_size(value, *, prefix_lens, extend_lens):
    """Count fresh local rows from the existing CPU request endpoints."""
    strategy = get_cp_strategy()
    page_size = get_schedule().page_size
    seq_lens = prefix_lens + extend_lens
    group_size = strategy.cp_size * page_size
    pages = _ceil_group_count(seq_lens, group_size) - _ceil_group_count(
        prefix_lens, group_size
    )
    return int(pages.sum()) * page_size


def get_cp_sharded_padded_chunk_tokens(value, *, prefix_tokens):
    """Align a chunk to complete fresh groups, retaining its reserved prefix tail."""
    strategy = get_cp_strategy()
    page_size = get_schedule().page_size
    group_size = strategy.cp_size * page_size
    tail = _ceil_group_count(prefix_tokens, group_size) * group_size - prefix_tokens
    groups = max(0, int((value - tail) // group_size))
    return min(max(value, 0), tail + groups * group_size)


def get_cp_sharded_padded_available_tokens(value, *, reserved_tokens=0):
    """Adapt free capacity before the existing chunk headroom subtraction.

    The resource group is C times the strategy's physical token page size.
    Without a prefix, allow at most one partial group's tail. A request-aware
    geometry entry bounds that allowance by the actual reserved tail.
    """
    strategy = get_cp_strategy()
    if value < 0:
        return value
    group_size = strategy.cp_size * get_schedule().page_size
    return (
        reserved_tokens
        + max(0, (value - reserved_tokens) // group_size) * group_size
        + group_size
        - 1
    )


def is_glm_dsa_cache_layer_split_enabled(model_runner: "ModelRunner") -> bool:
    """Whether DSA GPU KV/indexer cache layers are sharded across CP ranks.

    Layer split is a prefill-CP-only optimization for DSA (DeepSeek Sparse
    Attention) MLA models (e.g. GLM-5.2). Draft workers keep the full cache.
    """
    from sglang.srt.configs.model_config import is_deepseek_dsa

    return (
        not model_runner.is_draft_worker
        and get_parallel().enable_dsa_cache_layer_split
        and model_runner.use_mla_backend
        and is_deepseek_dsa(model_runner.model_config.hf_config)
    )


def get_glm_dsa_cp_layer_shard_info(
    model_runner: "ModelRunner",
) -> Tuple[Optional[int], int]:
    """Return ``(layer_shard_rank, layer_shard_size)`` for the DSA KV pool.

    ``(None, 1)`` disables sharding (feature off or only one CP rank).
    """
    if not is_glm_dsa_cache_layer_split_enabled(model_runner):
        return None, 1
    shard_size = get_parallel().attn_cp_size
    if shard_size <= 1:
        return None, 1
    return get_parallel().attn_cp_rank, shard_size


def is_dsv4_cache_layer_split_enabled(model_runner: "ModelRunner") -> bool:
    """Whether DSV4 KV cache layers are sharded across CP ranks.

    Layer split is a prefill-CP-only optimization for the compressed-KV
    (DeepSeek-V4 family) pools. Draft workers keep the full cache.
    """
    from sglang.srt.configs.model_config import uses_compressed_kv_attention

    return (
        not model_runner.is_draft_worker
        and get_parallel().enable_dsa_cache_layer_split
        and not model_runner.use_mla_backend
        and uses_compressed_kv_attention(model_runner.model_config.hf_config)
    )


def get_dsv4_cp_layer_shard_info(
    model_runner: "ModelRunner",
) -> Tuple[Optional[int], int]:
    """Return ``(layer_shard_rank, layer_shard_size)`` for the DSV4 KV pool.

    ``(None, 1)`` disables sharding (feature off or only one CP rank).
    """
    if not is_dsv4_cache_layer_split_enabled(model_runner):
        return None, 1
    shard_size = get_parallel().attn_cp_size
    if shard_size <= 1:
        return None, 1
    return get_parallel().attn_cp_rank, shard_size


def get_glm_dsa_layer_split_effective_num_layers(
    model_runner: "ModelRunner", num_layers: int
) -> int:
    """Per-rank owned layer count used when sizing the DSA KV cell.

    Under layer split each CP rank only stores ``ceil(num_layers / shard_size)``
    layers, plus one extra layer for the remote scratch buffer used when reading
    a layer owned by another CP rank.
    """
    if not is_glm_dsa_cache_layer_split_enabled(model_runner):
        return num_layers
    shard_size = get_parallel().attn_cp_size
    if shard_size <= 1:
        return num_layers
    owned_layers_upper_bound = (num_layers + shard_size - 1) // shard_size
    return max(1, owned_layers_upper_bound + 1)


def get_layer_shard_range(
    rank: int, shard_size: int, total_layers: int
) -> Tuple[int, int]:
    """Contiguous ``[start, end)`` local-layer range owned by ``rank``.

    Layers are split as evenly as possible; the first ``total_layers %
    shard_size`` ranks own one extra layer.
    """
    base = total_layers // shard_size
    rem = total_layers % shard_size
    start = rank * base + min(rank, rem)
    end = start + base + (1 if rank < rem else 0)
    return start, end


def get_layer_owner(local_layer_idx: int, shard_size: int, total_layers: int) -> int:
    """CP rank that owns ``local_layer_idx`` under the contiguous split."""
    for rank in range(shard_size):
        start, end = get_layer_shard_range(rank, shard_size, total_layers)
        if start <= local_layer_idx < end:
            return rank
    raise ValueError(
        f"Invalid local_layer_idx={local_layer_idx} for "
        f"shard_size={shard_size}, total_layers={total_layers}"
    )


def is_cp_active(forward_batch) -> bool:
    """Return whether the current forward batch is running through CP."""
    forward_mode = getattr(forward_batch, "forward_mode", None)
    if forward_mode is None or not forward_mode.is_context_parallel_extend():
        return False

    strategy = get_cp_strategy()
    if strategy is None:
        return False

    input_ids = getattr(forward_batch, "input_ids", None)
    if input_ids is None:
        return False

    return strategy.can_apply(len(input_ids), forward_batch)


def is_mla_cp_enabled() -> bool:
    """Return whether prefill CP is configured for an MLA attention backend."""
    return is_cp_enabled() and uses_mla_backend()


def is_mla_cp_active(forward_batch) -> bool:
    """Return whether this MLA forward batch is using prefill CP."""
    return is_mla_cp_enabled() and is_cp_active(forward_batch)


def prepare_cp_forward(forward_batch) -> None:
    """Build CP metadata for an active context-parallel prefill batch.

    Device metadata may be uploaded non-blocking on the current stream, so call
    this on the stream that runs the forward.
    """
    assert is_cp_active(forward_batch)
    strategy = get_cp_strategy()
    assert strategy is not None

    seq_lens_cpu = _to_int_list(getattr(forward_batch, "seq_lens_cpu", None))
    extend_lens_cpu = _to_int_list(getattr(forward_batch, "extend_seq_lens_cpu", None))
    num_tokens = (
        sum(extend_lens_cpu)
        if extend_lens_cpu is not None
        else len(forward_batch.input_ids)
    )
    if forward_batch.attn_cp_metadata is None:
        forward_batch.attn_cp_metadata = strategy.build_metadata(
            num_tokens=num_tokens,
            seqs_len=seq_lens_cpu,
            extend_seqs_len=extend_lens_cpu,
        )
        pad_logical_token_to_physical(forward_batch.attn_cp_metadata)

    # Under CP-TP group sharing the model owns the CP row layout and gathers
    # full rows for its MLPs, so their buffers keep the full-batch length.
    if (
        not get_parallel().enable_cp_tp_group_sharing
        and getattr(forward_batch, "global_num_tokens_cpu", None) is not None
    ):
        from sglang.srt.layers.dp_attention import set_local_dp_buffer_len

        set_local_dp_buffer_len(
            sum(forward_batch.attn_cp_metadata.per_rank_actual_token)
        )

    if getattr(forward_batch, "out_cache_loc", None) is not None:
        forward_batch.out_cache_loc = forward_batch.out_cache_loc[:num_tokens]


def cp_split_before_forward(
    complete_hidden_states: Any,
    complete_position_ids: Any,
    forward_batch,
) -> Tuple[Optional[Any], Optional[Any]]:
    """Shard embeddings and positions for CP model-runner forwarding."""
    assert is_cp_active(forward_batch)
    assert complete_hidden_states is not None
    assert getattr(forward_batch, "attn_cp_metadata", None) is not None
    return (
        cp_shard_hidden_states(complete_hidden_states, forward_batch),
        cp_shard_position_ids(complete_position_ids, forward_batch),
    )


def cp_shard_hidden_states(complete_hidden_states: Any, forward_batch):
    assert is_cp_active(forward_batch)
    strategy = get_cp_strategy()
    assert strategy is not None
    assert complete_hidden_states is not None
    assert getattr(forward_batch, "attn_cp_metadata", None) is not None
    return strategy.shard_hidden_states(complete_hidden_states, forward_batch)


def cp_gather_full_sequence_states(sharded_states, forward_batch, stream=None):
    """Gather CP-sharded states into the full logical sequence order."""
    assert is_cp_active(forward_batch)
    strategy = get_cp_strategy()
    assert strategy is not None
    assert sharded_states is not None
    assert getattr(forward_batch, "attn_cp_metadata", None) is not None
    return strategy.gather_hidden_states(sharded_states, forward_batch, stream)


def cp_shard_position_ids(complete_position_ids: Any, forward_batch):
    assert is_cp_active(forward_batch)
    strategy = get_cp_strategy()
    assert strategy is not None
    assert complete_position_ids is not None
    assert getattr(forward_batch, "attn_cp_metadata", None) is not None
    return strategy.shard_position_ids(complete_position_ids, forward_batch)


def cp_local_rope_positions(forward_batch, positions: Any, local_k: Any) -> Any:
    """Return the CP-local positions matching the local K shard, row for row.

    ``forward_batch.positions`` stays global in every mode (eager CP and
    breakable prefill graph capture/replay); the shard is taken here from the
    CP metadata, which BCG rewrites to the captured per-rank geometry, so the
    result is padded to the same physical rows as the local K shard.
    """
    assert is_cp_active(forward_batch)
    positions = cp_shard_position_ids(positions, forward_batch)
    assert positions.shape[0] == local_k.shape[0], (
        "CP prefill: rope positions do not match the local K shard "
        f"(positions={positions.shape[0]}, k={local_k.shape[0]})"
    )
    return positions


def cp_live_store_rows(forward_batch, gathered_rows: int, what: str) -> int:
    """Rows to write to the KV cache after a CP all-gather: the live tokens.

    The gathered tensor may carry padded bucket rows at its tail and BCG replay
    hands over a bucket-sized static out_cache_loc; both must cover the live
    rows and only those rows are written.
    """
    assert is_cp_active(forward_batch)
    n_store = int(forward_batch.attn_cp_metadata.total_seq_lens)
    n_loc = int(forward_batch.out_cache_loc.shape[0])
    assert n_store <= gathered_rows, (
        f"CP prefill ({what}): gathered rows {gathered_rows} < live tokens {n_store}"
    )
    assert n_store <= n_loc, (
        f"CP prefill ({what}): out_cache_loc has {n_loc} rows < live tokens "
        f"{n_store}; padding must sit at the tail of out_cache_loc"
    )
    return n_store


def cp_interleave_input_ids(input_ids: Any, forward_batch):
    assert is_cp_active(forward_batch)
    if not get_moe_a2a_backend().is_none():
        return cp_shard_hidden_states(input_ids, forward_batch)

    physical_tokens = sum(forward_batch.attn_cp_metadata.per_rank_actual_token)
    from sglang.srt.layers.cp.interleave import (
        cp_sequence_to_interleave_order,
        is_interleave_extend,
    )

    if is_interleave_extend(forward_batch):
        return cp_sequence_to_interleave_order(
            input_ids, forward_batch, physical_tokens
        )
    padded_input_ids = input_ids.new_zeros(physical_tokens)
    padded_input_ids[: input_ids.shape[0]] = input_ids
    return padded_input_ids.view(-1, get_parallel().attn_cp_size).T.flatten()


def cp_gather_after_forward(x: Any, forward_batch, stream: Optional[Any] = None):
    """Gather CP hidden states at the model boundary when this batch is active."""
    assert is_cp_active(forward_batch)
    strategy = get_cp_strategy()
    assert strategy is not None

    if isinstance(x, tuple):
        gathered = tuple(
            (
                strategy.gather_hidden_states(item, forward_batch, stream)
                if item is not None
                else None
            )
            for item in x
        )
        # MiMo's text-only body returns (hidden_states, None); logits expects a tensor.
        if len(gathered) == 2 and gathered[1] is None:
            return gathered[0]
        return gathered

    return strategy.gather_hidden_states(x, forward_batch, stream)


def cp_materialize_global_token_order(
    x: Any, forward_batch, stream: Optional[Any] = None
):
    """Materialize a CP tensor in the global logical token order."""
    assert is_cp_active(forward_batch)
    strategy = get_cp_strategy()
    assert strategy is not None
    return strategy.gather_kv_cache(x, forward_batch, stream)


@contextmanager
def cp_shard_model_inputs(
    complete_hidden_states: Any,
    complete_position_ids: Any,
    forward_batch,
    complete_input_ids: Optional[Any] = None,
    *,
    input_embeds_sharded: bool = False,
):
    """Restore the shared batch so logits processing keeps full-batch metadata."""
    assert is_cp_active(forward_batch)
    if input_embeds_sharded:
        sharded_hidden_states = complete_hidden_states
    else:
        sharded_hidden_states = (
            cp_shard_hidden_states(complete_hidden_states, forward_batch)
            if complete_hidden_states is not None
            else None
        )
    sharded_positions = cp_shard_position_ids(complete_position_ids, forward_batch)
    model_input_ids = (
        cp_shard_hidden_states(complete_input_ids, forward_batch)
        if complete_input_ids is not None
        else None
    )

    had_input_ids_global = hasattr(forward_batch, "input_ids_global")
    input_ids_global_backup = getattr(forward_batch, "input_ids_global", None)
    if complete_input_ids is not None:
        forward_batch.input_ids_global = cp_interleave_input_ids(
            complete_input_ids, forward_batch
        )

    spec_info = getattr(forward_batch, "spec_info", None)
    spec_hidden_states = getattr(spec_info, "hidden_states", None)
    spec_hidden_states_backup = None
    ref_len = (
        complete_input_ids.shape[0]
        if complete_input_ids is not None
        else (
            complete_hidden_states.shape[0]
            if complete_hidden_states is not None
            else None
        )
    )
    if (
        spec_hidden_states is not None
        and ref_len is not None
        and spec_hidden_states.shape[0] == ref_len
    ):
        spec_hidden_states_backup = spec_hidden_states
        spec_info.hidden_states = cp_shard_hidden_states(
            spec_hidden_states, forward_batch
        )

    try:
        yield sharded_hidden_states, sharded_positions, model_input_ids
    finally:
        if spec_hidden_states_backup is not None:
            spec_info.hidden_states = spec_hidden_states_backup
        if had_input_ids_global:
            forward_batch.input_ids_global = input_ids_global_backup
        elif hasattr(forward_batch, "input_ids_global"):
            delattr(forward_batch, "input_ids_global")


def cp_vocab_parallel_embed_reduce_scatter(
    embed_tokens: Any,
    input_ids: Any,
    forward_batch,
) -> Optional[Any]:
    """Compute a rank-local interleave-CP shard of VocabParallelEmbedding via ReduceScatter.

    Returns ``None`` when the current batch/group layout cannot use the fast path,
    so callers fall back to full-batch ``embed_tokens(input_ids)``.
    """
    if not is_cp_active(forward_batch):
        return None
    if input_ids is None or input_ids.ndim != 1 or input_ids.numel() == 0:
        return None
    from sglang.srt.layers.cp.interleave import (
        InterleaveCPStrategy,
        cp_sequence_to_interleave_order,
    )

    strategy = get_cp_strategy()
    if not isinstance(strategy, InterleaveCPStrategy):
        return None
    parallel = get_parallel()
    cp_size = parallel.attn_cp_size
    if (
        cp_size <= 1
        or getattr(embed_tokens, "use_attn_tp_group", False)
        or getattr(embed_tokens, "tp_size", 1) != cp_size
        or not hasattr(embed_tokens, "_embed_local_shard")
    ):
        return None
    tp_group = getattr(parallel, "tp_group", None)
    cp_group = getattr(parallel, "attn_cp_group", None)
    if (
        tp_group is None
        or cp_group is None
        or getattr(tp_group, "world_size", -1) != cp_size
        or list(tp_group.ranks) != list(cp_group.ranks)
    ):
        return None
    metadata = getattr(forward_batch, "attn_cp_metadata", None)
    if metadata is None or metadata.max_rank_len is None:
        return None
    total_seq_lens = metadata.total_seq_lens
    max_rank_len = int(metadata.max_rank_len[0])
    if total_seq_lens <= 0 or max_rank_len <= 0:
        return None

    gathered_rows = max_rank_len * cp_size
    rank_major_ids = cp_sequence_to_interleave_order(
        input_ids[:total_seq_lens], forward_batch, gathered_rows
    )
    partial = embed_tokens._embed_local_shard(rank_major_ids)
    local_embeds = partial.new_empty((max_rank_len, partial.shape[-1]))
    tp_group.reduce_scatter_tensor(local_embeds, partial)
    return local_embeds


def _to_int_list(values) -> Optional[list[int]]:
    if values is None:
        return None
    if hasattr(values, "tolist"):
        values = values.tolist()
    return [int(x) for x in values]


__all__ = [
    "BaseContextParallelMetadata",
    "CPAttentionBackendKind",
    "ContextParallelMetadata",
    "ContextParallelStrategy",
    "ContextParallelStrategyKind",
    "InterleaveCPStrategy",
    "InterleaveContextParallelMetadata",
    "ZigzagCPStrategy",
    "ZigzagContextParallelMetadata",
    "get_cp_strategy",
    "is_cp_active",
    "is_mla_cp_enabled",
    "is_mla_cp_active",
    "cp_gather_after_forward",
    "cp_materialize_global_token_order",
    "cp_interleave_input_ids",
    "cp_shard_hidden_states",
    "cp_shard_model_inputs",
    "cp_shard_position_ids",
    "cp_split_before_forward",
    "prepare_cp_forward",
    "is_glm_dsa_cache_layer_split_enabled",
    "get_glm_dsa_cp_layer_shard_info",
    "get_glm_dsa_layer_split_effective_num_layers",
    "get_layer_shard_range",
    "get_layer_owner",
]
