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
"""GLM LoopLM dual-bank sparse attention.

A later-cycle loop slot attends two banks in one softmax:

* the prefix bank -- the paired cycle-0 slot's KV at the Top-K that slot
  selected, which the backend has already transformed into physical slots;
* the current bank -- this slot's own KV over the causal window
  ``[pos - loop_swa_window + 1, pos]``.

Both are read by one sparse kernel, FlashMLA, trtllm-gen or Prims-TS, and merged by their
log-sum-exp, which is one softmax over the concatenation (an overlapping token
appears in both banks as a distinct key, exactly as in training).
"""

from __future__ import annotations

import functools
import inspect
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
    _is_in_piecewise_or_breakable_cuda_graph,
)
from sglang.srt.layers.cp.utils import cp_shard_position_ids, is_cp_active
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# FlashMLA sparse instantiates its index width at a 2 * B_TOPK granularity.
SPARSE_TOPK_GRANULARITY = 128


def split_decode_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_sink,
    prefix_slots: Optional[torch.Tensor] = None,
) -> bool:
    """Whether this flashmla_sparse decode-phase call runs ``forward_split_decode``."""
    del backend, layer, forward_batch, q_all, kv_cache, attn_sink, prefix_slots
    return False


def is_packed_kv(backend, kv_cache: torch.Tensor) -> bool:
    """Whether the DSA KV rows contain a block-scaled latent and a BF16 RoPE tail."""
    return kv_cache.dtype == torch.float8_e4m3fn and backend.dsa_kv_cache_store_fp8


@functools.cache
def _dequant_accepts_negative_slots(fn) -> bool:
    try:
        return "allow_negative_slots" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def gather_packed_kv(
    kv_cache: torch.Tensor, slots: torch.Tensor, *, allow_negative_slots: bool = False
) -> torch.Tensor:
    """Gather packed DSA rows in token order with BF16 latent and RoPE columns."""
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
        dequantize_k_cache_paged_dsa,
    )

    if _dequant_accepts_negative_slots(dequantize_k_cache_paged_dsa):
        return dequantize_k_cache_paged_dsa(
            kv_cache, slots.contiguous(), allow_negative_slots=allow_negative_slots
        )
    slot_arg = (
        slots.clamp(min=0).contiguous() if allow_negative_slots else slots.contiguous()
    )
    return dequantize_k_cache_paged_dsa(kv_cache, slot_arg)


def dequant_selected(kv_cache: torch.Tensor, slots: torch.Tensor):
    """``(rows, indices)``: the bf16 rows of a packed cache at ``slots``
    ``[queries, keys]`` (-1 masked), and the indices that address them, query q's
    k-th key at row ``q * keys + k``. A masked key reads the reserved slot 0.
    """
    rows = gather_packed_kv(kv_cache, slots.reshape(-1), allow_negative_slots=True)
    local = torch.arange(slots.numel(), dtype=slots.dtype, device=slots.device)
    return rows, torch.where(slots >= 0, local.view_as(slots), -1)


def trtllm_split_decode_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_nope: torch.Tensor,
    q_rope,
    cos_sin_cache,
    k_scale: float,
) -> bool:
    """Whether this trtllm decode-phase call runs ``forward_split_decode``."""
    del backend, layer, forward_batch, q_nope, q_rope, cos_sin_cache, k_scale
    return False


def _split_decode_call(
    backend, *, layer: RadixAttention, forward_batch: ForwardBatch
) -> bool:
    mode = forward_batch.forward_mode
    return (
        layer.loop_split_decode
        and (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2())
        and layer.v_head_dim == 512
        and backend.dsa_index_kpool == 1
        and backend.attn_dcp_size == 1
    )


def forward_split_decode(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    q_rope=None,
) -> torch.Tensor:
    del backend, layer, forward_batch, q, prefix_slots, sm_scale, q_rope
    raise NotImplementedError(
        "GLM LoopLM split-K sparse decode requires custom kernel support."
    )


def window_offsets(
    window: int, device: torch.device, *, leading_in_range: bool
) -> torch.Tensor:
    """The causal window relative to each query.

    ``leading_in_range`` puts a row's in-range slots first,
    ``[0, -1, ..., -(window-1)]``: the trtllm-gen sparse kernel reads only the
    leading ``min(seq_len, top_k)`` indices of a row and does not mask ``-1``.
    Otherwise the window ascends, ``[-(window-1), ..., 0]``: FlashMLA masks
    ``-1`` anywhere but accumulates its softmax in index order, and this is the
    order the reference implementation hands it.
    """
    if leading_in_range:
        return torch.arange(0, -window, -1, dtype=torch.int64, device=device)
    return torch.arange(-(window - 1), 1, dtype=torch.int64, device=device)


def request_rows(forward_batch: ForwardBatch) -> torch.Tensor:
    """The request-pool row that owns each packed query row."""
    request_indices = forward_batch.req_pool_indices
    mode = forward_batch.forward_mode
    if mode.is_decode_or_idle():
        return request_indices
    if mode.is_target_verify():
        if request_indices.numel() == 0:
            return request_indices
        tokens_per_req = forward_batch.spec_info.draft_token_num
        return request_indices.repeat_interleave(tokens_per_req)
    # extend_seq_lens_cpu counts only real query tokens, so the output size is
    # known without a device sync on repeat_interleave.
    lengths_cpu = forward_batch.extend_seq_lens_cpu
    return torch.repeat_interleave(
        request_indices,
        forward_batch.extend_seq_lens,
        output_size=int(sum(lengths_cpu)) if lengths_cpu is not None else None,
    )


def build_window_slots(
    *,
    req_to_token: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    valid_rows: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Physical KV slots of each query's causal window.

    ``-1`` marks an offset before the start of the sequence, which the sparse
    kernel masks. A padding row reads slot 0 throughout and its output is
    discarded by the caller, so no row is left entirely masked.
    """
    if not (positions.numel() == rows.numel() == valid_rows.numel()):
        raise ValueError(
            "GLM LoopLM window needs one position, request row and validity "
            f"flag per query: {positions.numel()}, {rows.numel()}, "
            f"{valid_rows.numel()}"
        )
    max_position = req_to_token.shape[1] - 1
    logical = positions.reshape(-1, 1) + offsets.reshape(1, -1)
    in_range = logical.ge(0) & logical.le(max_position)
    rows_2d = rows.reshape(-1, 1)
    safe_rows = torch.where(valid_rows.reshape(-1, 1), rows_2d, 0)
    slots = req_to_token[safe_rows, logical.clamp(0, max_position)]
    slots = torch.where(in_range, slots, -1)
    return torch.where(valid_rows.reshape(-1, 1), slots, 0)


def valid_query_rows(forward_batch: ForwardBatch, num_rows: int) -> torch.Tensor:
    """Rows that hold a real query; graph and DP padding rows read slot 0.

    KV slot 0 is the allocator's reserved dummy (see
    ``mem_cache/allocator/token.py``), so it is never a real token's slot and
    reading it cannot leak another request's keys.
    """
    valid = local_query_rows(forward_batch, forward_batch.out_cache_loc).ne(0)
    if valid.numel() < num_rows:
        return torch.nn.functional.pad(valid, (0, num_rows - valid.numel()))
    return valid[:num_rows]


def local_query_rows(forward_batch: ForwardBatch, per_token: torch.Tensor):
    """``per_token``, one entry per packed query token, for the rows this rank's
    query holds: all of them, or under prefill CP this CP rank's shard, padded
    as its query is. Positions and cache locations stay global under CP."""
    if forward_batch.attn_cp_metadata is None or not is_cp_active(forward_batch):
        return per_token
    return cp_shard_position_ids(per_token, forward_batch)


def _in_window_pool(backend, layer: RadixAttention) -> bool:
    """Whether the hybrid SWA pool keeps this slot's own KV in its window
    sub-pool, which is addressed by its own ids rather than the full ones."""
    return backend.kv_layers.plays(layer.layer_id, IdSpaceKind.SLIDING_WINDOW)


def window_write_ids(
    runner_ids,
    forward_batch: ForwardBatch,
    *,
    buffer: Optional[torch.Tensor] = None,
    in_capture: bool = False,
) -> Optional[Dict[str, torch.Tensor]]:
    """The batch's write ids in the window sub-pool the later cycles' KV goes
    to, keyed as ``KVWriteLoc.window_locs`` takes them; None on a pool whose
    window layers write the token ids.

    ``buffer`` is a capture-stable home to copy them into, which a replay
    refills before the captured store reads it.
    """
    if runner_ids is None or not runner_ids.window_sub_pools:
        return None
    ids = runner_ids.write_ids(forward_batch, IdSpaceKind.SLIDING_WINDOW)
    if ids is None:
        return None
    if buffer is not None and ids.shape[0] <= buffer.shape[0]:
        n = ids.shape[0]
        buffer[n:].zero_()
        if in_capture:
            buffer[:n].zero_()
        else:
            buffer[:n].copy_(ids)
        ids = buffer[:n]
    return window_write_locs(runner_ids, ids)


def kv_write_loc(backend, *, layer: RadixAttention, loc: KVWriteLoc):
    """The write target of ``layer``'s KV at the batch's full ids ``loc``: as
    given, or bundled with the window sub-pool's ids for a slot kept there.

    A unified pool's ids come from the iteration's plan, which the backend
    resolved once this forward (``DSAMetadata.window_locs``); a static pool
    translates the full ids through its own table.
    """
    if not _in_window_pool(backend, layer):
        return loc
    if backend.runner_ids is not None and backend.runner_ids.window_sub_pools:
        window_locs = backend.forward_metadata.window_locs
        assert window_locs is not None, (
            f"layer {layer.layer_id} writes a window sub-pool, but this "
            "forward's metadata carries no window write ids"
        )
        n = loc.loc.shape[0]
        if any(v.shape[0] != n for v in window_locs.values()):
            window_locs = {k: v[:n] for k, v in window_locs.items()}
        return replace(loc, window_locs={**(loc.window_locs or {}), **window_locs})
    pool = backend.token_to_kv_pool
    metadata = getattr(backend, "forward_metadata", None)
    if (
        metadata is not None
        and torch.cuda.is_current_stream_capturing()
        and not _is_in_piecewise_or_breakable_cuda_graph()
        and getattr(metadata, "window_locs_src", None) is loc.loc
        and metadata.window_locs is not None
        and pool.WINDOW_SUB_POOL in metadata.window_locs
    ):
        return replace(
            loc,
            window_locs={
                **(loc.window_locs or {}),
                pool.WINDOW_SUB_POOL: metadata.window_locs[pool.WINDOW_SUB_POOL],
            },
        )
    return replace(
        loc,
        window_locs={
            **(loc.window_locs or {}),
            pool.WINDOW_SUB_POOL: pool.translate_loc_from_full_to_swa(loc.loc),
        },
    )


class CurrentBankWindow:
    """The current bank's window slots, shared by one forward's later cycles.

    Every later-cycle slot reads the same query rows over the same window, so
    the slot that runs first, ``builder_layer_id``, builds the slots in every
    forward and the rest reuse them. A breakable prefill graph replays the
    attention eagerly without rerunning the forward around it, so the window
    must not depend on a reset between forwards.
    """

    __slots__ = (
        "builder_layer_id",
        "slots",
        "valid_rows",
        "lengths",
        "leading_in_range",
    )

    def __init__(self, builder_layer_id: Optional[int]):
        self.builder_layer_id = builder_layer_id
        self.reset()

    def reset(self) -> None:
        self.slots = None
        self.valid_rows = None
        self.lengths = None
        self.leading_in_range = None


class PaddedQueryBuffer:
    """The head-padded MLA query one forward's slots assemble in place.

    FlashMLA's sparse kernels run 64 or 128 query heads, more than an attention
    TP rank may hold. A slot writes only its real heads, so the zeros the first
    slot allocates stay in the padding heads for the rest of the forward and
    no slot pads or concatenates its query. The owner must ``reset`` it after
    each forward, as for :class:`CurrentBankWindow`.
    """

    __slots__ = ("query",)

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.query = None

    def take(
        self,
        *,
        num_rows: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """``[num_rows, num_heads, head_dim]``, zero outside what slots wrote."""
        query = self.query
        if query is None:
            query = torch.zeros(
                (num_rows, num_heads, head_dim), dtype=dtype, device=device
            )
            self.query = query
        elif query.shape != (num_rows, num_heads, head_dim):
            raise RuntimeError(
                "GLM LoopLM slots of one forward assemble different query shapes: "
                f"{tuple(query.shape)} vs {(num_rows, num_heads, head_dim)}"
            )
        return query


def _window_slot_ids(backend, slots: torch.Tensor, *, in_window: bool) -> torch.Tensor:
    """``slots``, built from the ids ``req_to_token`` holds, as the sub-pool
    the current bank reads indexes them.

    Both pools keep the sentinels the sparse kernels mask: -1 stays out of
    range (its page is past the table) and the padding row's 0 stays 0.
    """
    runner_ids = backend.runner_ids
    if runner_ids is None or not runner_ids.is_translating:
        if not in_window:
            return slots
        return backend.token_to_kv_pool.translate_loc_from_full_to_swa(slots)
    kind = IdSpaceKind.SLIDING_WINDOW if in_window else IdSpaceKind.FULL
    translated = runner_ids.ids_in(kind, slots.contiguous())
    return torch.where(slots < 0, slots.to(translated.dtype), translated)


def _current_bank_window(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    num_rows: int,
    dtype: torch.dtype,
    leading_in_range: bool,
):
    """``(slots, valid_rows, lengths)``; ``lengths`` counts each row's in-range
    slots (leading the row when ``leading_in_range``), and is 1 for a padding
    row reading slot 0."""
    shared = layer.loop_current_bank
    if (
        shared is not None
        and layer.layer_id != shared.builder_layer_id
        and shared.slots is not None
        and shared.leading_in_range == leading_in_range
    ):
        return shared.slots, shared.valid_rows, shared.lengths
    window = layer.loop_window
    valid_rows = valid_query_rows(forward_batch, num_rows)
    positions = _padded_positions(
        local_query_rows(forward_batch, forward_batch.positions), num_rows
    )
    slots = build_window_slots(
        req_to_token=backend.req_to_token_pool.req_to_token,
        rows=_padded_rows(
            local_query_rows(forward_batch, request_rows(forward_batch)), num_rows
        ),
        positions=positions,
        valid_rows=valid_rows,
        offsets=backend.loop_window_offsets(window, leading_in_range=leading_in_range),
    )
    # The table keeps -1 (out of range) as -1 and padding slot 0 as 0.
    slots = _window_slot_ids(backend, slots, in_window=_in_window_pool(backend, layer))
    slots = slots.to(dtype)
    lengths = torch.where(valid_rows, (positions + 1).clamp(max=window), 1).to(
        torch.int32
    )
    if shared is not None:
        shared.slots, shared.valid_rows, shared.lengths = slots, valid_rows, lengths
        shared.leading_in_range = leading_in_range
    return slots, valid_rows, lengths


def _ragged_token_ids(backend) -> torch.Tensor:
    """The full-pool ids of every token the batch's requests hold, request by
    request from position 0: the row order a RAGGED Top-K indexes."""
    metadata = backend.forward_metadata
    if metadata.page_table_1_flattened is not None:
        return metadata.page_table_1_flattened
    lens = metadata.indexer_seq_lens_cpu.tolist()
    if not lens:
        return metadata.page_table_1.new_empty((0,))
    return torch.cat([metadata.page_table_1[i, :n] for i, n in enumerate(lens)])


def _ragged_banks(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    prefix_kv: torch.Tensor,
    current_kv: torch.Tensor,
    num_rows: int,
    dtype: torch.dtype,
):
    """``(prefix rows, current rows, window slots, valid_rows)`` of a RAGGED
    prefill over a packed cache: both banks dequantized to bf16 in the
    batch's ragged row order, and each query's causal window over that order.

    The current bank is read back from the cache like the prefix one, so its
    keys carry the same rounding a later chunk or a decode step sees.
    """
    full_ids = _ragged_token_ids(backend)
    # A token past the window has no slot there and is read by no query.
    window_ids = _window_slot_ids(
        backend, full_ids, in_window=_in_window_pool(backend, layer)
    ).clamp_min(0)
    valid_rows = valid_query_rows(forward_batch, num_rows)
    positions = _padded_positions(
        local_query_rows(forward_batch, forward_batch.positions), num_rows
    )
    # Each query's request starts at this row of the ragged order.
    bases = _padded_positions(backend.forward_metadata.topk_indices_offset, num_rows)
    logical = positions.reshape(-1, 1) + backend.loop_window_offsets(
        layer.loop_window, leading_in_range=False
    ).reshape(1, -1)
    slots = torch.where(logical >= 0, logical + bases.reshape(-1, 1), -1)
    slots = torch.where(valid_rows.reshape(-1, 1), slots, 0).to(dtype)
    return (
        gather_packed_kv(prefix_kv, full_ids),
        gather_packed_kv(current_kv, window_ids),
        slots,
        valid_rows,
    )


def forward_dual_bank_q8(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
) -> torch.Tensor:
    """SM90 prefill: gather both banks and run one native Q8KV8 softmax.

    The prefix Top-K already indexes the batch's request-by-request ragged
    token order. Build the causal current window in that same order, while
    gathering current KV through its independently translated SWA pool ids.
    Packed pools use the Q8 helper's fused dequantize/requantize gather.
    """
    num_rows = q_nope.shape[0]
    if num_rows == 0:
        return q_nope.new_empty((0, layer.tp_q_head_num, v_head_dim))
    full_ids = _ragged_token_ids(backend)
    current_ids = _window_slot_ids(
        backend, full_ids, in_window=_in_window_pool(backend, layer)
    ).clamp_min(0)
    valid_rows = valid_query_rows(forward_batch, num_rows)
    positions = _padded_positions(
        local_query_rows(forward_batch, forward_batch.positions), num_rows
    )
    bases = _padded_positions(backend.forward_metadata.topk_indices_offset, num_rows)
    logical = (
        positions[:, None]
        + backend.loop_window_offsets(layer.loop_window, leading_in_range=False)[
            None, :
        ]
    )
    current_slots = torch.where(logical >= 0, logical + bases[:, None], -1)
    current_slots = torch.where(valid_rows[:, None], current_slots, -1).to(torch.int32)
    prefix_slots = torch.where(valid_rows[:, None], prefix_slots, -1)
    out = backend._forward_flashmla_sparse_q8kv8(
        q_nope=q_nope,
        q_rope=q_rope,
        kv_bf16=None,
        paged_kv_cache=backend.kv_layers.read(layer.loop_prefix_layer_id).key(),
        page_table_1_flattened=full_ids,
        page_table_1=prefix_slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        layer_id=layer.layer_id,
        extra_bank=(
            backend.kv_layers.read(layer.layer_id).key(),
            current_ids,
            current_slots,
        ),
        forward_batch=forward_batch,
    )
    return torch.where(valid_rows[:, None, None], out, 0)


def forward_dual_bank(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_all: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    ragged: bool = False,
) -> torch.Tensor:
    """Run the prefix and current banks and merge them into one softmax.

    ``q_all`` holds ``layer.tp_q_head_num`` real heads, alone or leading a
    query already padded to the kernel's head count. ``prefix_slots`` are
    physical slots, or with ``ragged`` rows of the batch's ragged token order.
    """
    num_rows = q_all.shape[0]
    if num_rows == 0:
        # An idle DP rank still runs every slot for the MoE collectives;
        # the merge cannot launch a zero-row grid.
        return q_all.new_empty((0, layer.tp_q_head_num, v_head_dim))

    window = layer.loop_window
    if prefix_slots.shape[-1] % SPARSE_TOPK_GRANULARITY or (
        window % SPARSE_TOPK_GRANULARITY
    ):
        raise ValueError(
            "GLM LoopLM dual-bank widths must be multiples of "
            f"{SPARSE_TOPK_GRANULARITY} (FlashMLA sparse index width): "
            f"prefix={prefix_slots.shape[-1]}, loop_swa_window={window}"
        )

    prefix_kv = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
    current_kv = backend.kv_layers.read(layer.layer_id).key()
    packed = is_packed_kv(backend, prefix_kv)
    if ragged:
        prefix_kv, current_kv, current_slots, valid_rows = _ragged_banks(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            prefix_kv=prefix_kv,
            current_kv=current_kv,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
        )
    else:
        current_slots, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
            leading_in_range=False,
        )
        if packed:
            prefix_kv, prefix_slots = dequant_selected(prefix_kv, prefix_slots)
            current_kv, current_slots = dequant_selected(current_kv, current_slots)
    for name, kv_cache in (("prefix", prefix_kv), ("current", current_kv)):
        if kv_cache.dtype == torch.float8_e4m3fn:
            raise NotImplementedError(
                f"GLM LoopLM dual-bank attention reads the {name} bank densely "
                "and needs a bf16 KV cache or packed fp8 rows; an unscaled fp8 "
                "cache is read by trtllm"
            )

    prefix_out, prefix_lse = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=prefix_kv,
        page_table_1=prefix_slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
    )
    current_out, current_lse = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=current_kv,
        page_table_1=current_slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
    )
    # The legacy sparse kernel reports base-2 statistics; the merge takes
    # natural-log LSEs.
    return _merge_banks(
        backend,
        prefix=(prefix_out, prefix_lse),
        current=(current_out, current_lse),
        num_heads=layer.tp_q_head_num,
        lse_scale=math.log(2.0),
        valid_rows=valid_rows,
    )


def forward_dual_bank_trtllm(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    query: torch.Tensor,
    prefix_slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    attention_kwargs: dict,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The two banks on the trtllm-gen sparse MLA kernel, merged.

    ``query`` is ``[rows, 1, heads, head_dim]`` in the KV cache dtype,
    ``prefix_slots`` the physical Top-K slots with their valid entries leading
    each row, and ``prefix_lens`` their counts (the single-bank seq_lens).
    Caller-supplied ``out`` is supported on SM100+ only.
    """
    num_rows, _, num_heads, _ = query.shape
    if num_rows == 0:
        if out is not None:
            return out
        return torch.empty(
            (0, 1, num_heads, attention_kwargs["kv_lora_rank"]),
            dtype=torch.bfloat16,
            device=query.device,
        )

    current_slots, valid_rows, current_lens = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=num_rows,
        dtype=prefix_slots.dtype,
        leading_in_range=True,
    )
    banks = [
        _trtllm_sparse_with_lse(
            query=query,
            kv_cache=kv_cache,
            slots=rows,
            lens=lens,
            attention_kwargs=attention_kwargs,
        )
        for (kv_cache, rows), lens in zip(
            _bank_rows(backend, layer, prefix_slots, current_slots),
            (prefix_lens, current_lens),
        )
    ]
    out = _merge_banks(
        backend,
        prefix=banks[0],
        current=banks[1],
        num_heads=num_heads,
        lse_scale=1.0,
        valid_rows=valid_rows,
        out=out.view(num_rows, num_heads, -1) if out is not None else None,
    )
    return out.view(num_rows, 1, num_heads, -1)


def _bank_rows(backend, layer: RadixAttention, prefix_slots, current_slots):
    banks = []
    for layer_id, slots in (
        (layer.loop_prefix_layer_id, prefix_slots),
        (layer.layer_id, current_slots),
    ):
        kv = (
            backend.kv_layers.read(layer_id)
            .key()
            .view(-1, 1, backend.physical_page_size, backend.kv_cache_dim)
        )
        banks.append((kv, slots))
    return banks


def forward_dual_bank_prims_ts(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    query: torch.Tensor,
    prefix_slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    sm_scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[rows, heads, 512]``: both banks in one Prims-TS launch, the window as
    its second pool.

    ``query`` is ``[rows, heads, 576]`` e4m3; ``prefix_slots`` / ``prefix_lens``
    are as in :func:`forward_dual_bank_trtllm`. A padding row gets no keys in
    either bank, so its output is zero.
    """
    num_rows = query.shape[0]
    current_slots, valid_rows, current_lens = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=num_rows,
        dtype=torch.int32,
        leading_in_range=True,
    )
    prefix_lens = prefix_lens[:num_rows].clamp(max=prefix_slots.shape[1])
    (prefix_kv, prefix_rows), (current_kv, current_rows) = _bank_rows(
        backend, layer, prefix_slots, current_slots
    )
    out, _ = backend._prims_ts.forward(
        q=query,
        kv_cache=prefix_kv,
        indices=prefix_rows,
        lengths=torch.where(valid_rows, prefix_lens, 0),
        sm_scale=sm_scale,
        kv_scale=1.0,
        extra_kv_cache=current_kv,
        extra_indices=current_rows,
        extra_lengths=torch.where(valid_rows, current_lens, 0),
        out=out,
    )
    return out


def _merge_banks(
    backend,
    *,
    prefix: tuple,
    current: tuple,
    num_heads: int,
    lse_scale: float,
    valid_rows: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One softmax over both banks' ``(out, lse)`` real heads, as a contiguous
    ``[rows, num_heads, dim]``; ``lse * lse_scale`` must be natural-log."""
    from sglang.srt.layers.attention.merge_state import merge_state

    (prefix_out, prefix_lse), (current_out, current_lse) = prefix, current
    prefix_out, current_out = prefix_out[:, :num_heads], current_out[:, :num_heads]
    prefix_lse, current_lse = prefix_lse[:, :num_heads], current_lse[:, :num_heads]
    merged, _ = merge_state(
        prefix_out.contiguous(),
        (prefix_lse * lse_scale).contiguous(),
        current_out.contiguous(),
        (current_lse * lse_scale).contiguous(),
    )
    merged = torch.where(valid_rows.reshape(-1, 1, 1), merged, 0)
    if out is not None:
        out.copy_(merged)
        return out
    return merged


def _trtllm_sparse_with_lse(
    *,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    lens: torch.Tensor,
    attention_kwargs: dict,
):
    """``(out [rows, heads, v_dim], natural-log lse [rows, heads])``, in calls
    of at most the rows the LSE scratch in the workspace fits."""
    import flashinfer.decode

    from sglang.srt.layers.attention.dsa.dsa_dcp import trtllm_rows_per_call

    rows, _, heads, _ = query.shape
    kwargs = dict(attention_kwargs, kv_cache=kv_cache, sparse_mla_top_k=slots.shape[1])
    workspace = kwargs["workspace_buffer"]
    step = trtllm_rows_per_call(
        workspace_bytes=workspace.numel() * workspace.element_size(), heads=heads
    )
    if rows > step:
        kwargs["enable_pdl"] = False
    lse = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
    output = torch.empty(
        (rows, 1, heads, attention_kwargs["kv_lora_rank"]),
        dtype=torch.bfloat16,
        device=query.device,
    )
    for start in range(0, rows, step):
        end = min(start + step, rows)
        flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query[start:end],
            block_tables=slots[start:end].unsqueeze(1),
            seq_lens=lens[start:end],
            out=output[start:end],
            return_lse=True,
            return_lse_base="basee",
            lse=lse[start:end],
            **kwargs,
        )
    return output.squeeze(1), lse


def _padded_rows(rows: torch.Tensor, num_rows: int) -> torch.Tensor:
    if rows.numel() >= num_rows:
        return rows[:num_rows]
    return torch.nn.functional.pad(rows, (0, num_rows - rows.numel()))


def _padded_positions(positions: torch.Tensor, num_rows: int) -> torch.Tensor:
    if positions.numel() >= num_rows:
        return positions[:num_rows]
    return torch.nn.functional.pad(positions, (0, num_rows - positions.numel()))


def check_dual_bank_supported(
    *,
    layer: RadixAttention,
    dsa_impl: str,
    fused_topk_is_ragged: bool,
    packed_kv: bool = False,
) -> None:
    """Reject the routes whose index space the two banks cannot share.

    A RAGGED transform hands back rows of the batch's gathered KV. Both banks
    follow it on flashmla_sparse_q8, or over a packed cache which
    flashmla_sparse dequantizes in that same row order (``_ragged_banks``).
    """
    if dsa_impl not in (
        "flashmla_sparse",
        "flashmla_sparse_q8",
        "trtllm",
        "prims_ts",
    ):
        raise NotImplementedError(
            "GLM LoopLM later cycles run on flashmla_sparse, flashmla_sparse_q8 "
            "prefill, trtllm or prims_ts; "
            f"got {dsa_impl!r} for layer {layer.layer_id}"
        )
    if fused_topk_is_ragged and not (
        dsa_impl == "flashmla_sparse_q8"
        or (packed_kv and dsa_impl == "flashmla_sparse")
    ):
        raise NotImplementedError(
            "GLM LoopLM later cycles need physical Top-K slots; the RAGGED "
            "transform requires flashmla_sparse_q8 or packed flashmla_sparse"
        )
