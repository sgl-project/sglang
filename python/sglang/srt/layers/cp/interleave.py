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

"""Interleave context parallel strategy shell.

For ``cp_size = 4``, each rank owns every fourth token:

    cp0: token0, token4, token8,  token12, token16, ...
    cp1: token1, token5, token9,  token13, token17, ...
    cp2: token2, token6, token10, token14, token18, ...
    cp3: token3, token7, token11, token15, token19, ...

After all-gather, tokens are restored to the original order:

    token0, token1, token2, token3, token4, token5, token6, token7, ...
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import torch

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.cp.base import (
    BaseContextParallelMetadata,
    ContextParallelStrategy,
    ContextParallelStrategyKind,
    CPAttentionBackendKind,
    get_cp_strategy,
)
from sglang.srt.layers.cp.padding import pad_local_rows
from sglang.srt.layers.dp_attention import (
    attn_cp_all_gather_into_tensor,
    is_allocation_symmetric,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel


def attn_cp_interleave_gather(hidden_states: torch.Tensor):
    """Gather equal padded interleave shards in rank order, not token order.

    Size from the actual shard: the DP scratch length can already describe a
    shard when dense FFNs run over TP, and is not a CP collective's output size.
    """
    parallel = get_parallel()
    with use_symmetric_memory(
        parallel.attn_cp_group, disabled=not is_allocation_symmetric()
    ):
        gathered = hidden_states.new_empty(
            (hidden_states.shape[0] * parallel.attn_cp_size, *hidden_states.shape[1:])
        )
    attn_cp_all_gather_into_tensor(gathered, hidden_states.contiguous())
    return gathered


def get_cp_interleave_block_size() -> int:
    """Return configured block-interleave stripe size (default 1 = token-interleave)."""
    raw = os.getenv("SGLANG_CP_INTERLEAVE_BLOCK_SIZE")
    if raw is None or raw.strip() == "":
        return 1
    return max(1, int(raw.strip()))


def interleave_prefix_count(
    total: int, cp_rank: int, cp_size: int, block_size: int = 1
) -> int:
    """Number of global indices in ``[0, total)`` owned by ``cp_rank``."""
    if total <= 0:
        return 0
    if block_size <= 1:
        return total // cp_size + int(total % cp_size > cp_rank)
    cycle = cp_size * block_size
    full_cycles, rem = divmod(total, cycle)
    extra = max(0, min(block_size, rem - cp_rank * block_size))
    return full_cycles * block_size + extra


def interleave_contiguous_runs(
    extend_lens: Sequence[int],
    cp_rank: int,
    cp_size: int,
    block_size: int = 1,
) -> List[Tuple[int, int]]:
    """Contiguous ``(req_idx, run_len)`` blocks owned by ``cp_rank`` in local order.

    Splits at both rank-stripe boundaries and request boundaries so a single run
    never mixes tokens from different requests or non-consecutive positions.
    """
    runs: List[Tuple[int, int]] = []
    if block_size <= 1:
        tok_start = 0
        for req_idx, raw_len in enumerate(extend_lens):
            ext_len = int(raw_len)
            if ext_len > 0:
                offset = (cp_rank - tok_start) % cp_size
                if offset < ext_len:
                    count = (ext_len - 1 - offset) // cp_size + 1
                    runs.extend((req_idx, 1) for _ in range(count))
            tok_start += ext_len
        return runs

    cycle = cp_size * block_size
    tok_start = 0
    for req_idx, raw_len in enumerate(extend_lens):
        ext_len = int(raw_len)
        if ext_len > 0:
            req_end = tok_start + ext_len
            k_first = tok_start // cycle
            k_last = (req_end - 1) // cycle
            for k in range(k_first, k_last + 1):
                stripe_lo = k * cycle + cp_rank * block_size
                stripe_hi = stripe_lo + block_size
                lo = tok_start if tok_start > stripe_lo else stripe_lo
                hi = req_end if req_end < stripe_hi else stripe_hi
                if lo < hi:
                    runs.append((req_idx, hi - lo))
        tok_start += ext_len
    return runs


@dataclass
class InterleaveContextParallelMetadata(BaseContextParallelMetadata):
    per_rank_actual_token: Optional[List[int]] = None
    max_rank_len: Optional[List[int]] = None
    per_rank_logical_token: Optional[List[int]] = None
    # Tail row -> packed all-gather slot; local tail metadata rows include padding.
    gather_index: Optional[torch.Tensor] = None
    local_index: Optional[torch.Tensor] = None
    moe_local_token_count: Optional[torch.Tensor] = None
    # Only sequence-dependent graph segments use this capacity. Eager cache
    # operations and gathers must continue using total_seq_lens (live tokens).
    graph_num_tokens: Optional[int] = None
    # Effective contiguous stripe size for this batch (1 = single-token interleave).
    block_size: int = 1


def is_interleave_extend(forward_batch):
    return forward_batch.forward_mode.is_context_parallel_extend() and isinstance(
        forward_batch.attn_cp_metadata, InterleaveContextParallelMetadata
    )


def cp_interleave_to_sequence_order(hidden_states, forward_batch):
    """Restore sequence order after CP attention and before linear attention.

    With CP2 and seven tokens, the boundary all-gathers the interleaved shards
    as ``[t0, t2, t4, t6, t1, t3, t5, pad]``. This returns
    ``[t0, t1, t2, t3, t4, t5, t6]`` for sequence-dependent compute.

    The residual and mHC coefficients do not move: only the already-read mixer
    input is reordered. Eager execution removes physical CP padding. Graph
    execution keeps the capture shape; KDA's refreshed sequence table masks
    padded rows out of its recurrent state updates.
    """
    if not is_interleave_extend(forward_batch):
        return hidden_states
    metadata = forward_batch.attn_cp_metadata
    if metadata.gather_index is not None:
        return hidden_states.index_select(0, metadata.gather_index)
    size = get_parallel().attn_cp_size
    block_size = getattr(metadata, "block_size", 1)
    rows = hidden_states.shape[0] // size
    num_tokens = (
        metadata.graph_num_tokens
        if metadata.graph_num_tokens is not None
        else metadata.total_seq_lens
    )
    if _use_interleave_rows(hidden_states):
        from sglang.kernels.ops.memory.interleave_rows import interleave_rows

        return interleave_rows(hidden_states, size, num_tokens, block_size=block_size)
    if block_size == 1:
        return (
            hidden_states.reshape(size, rows, *hidden_states.shape[1:])
            .transpose(0, 1)
            .flatten(0, 1)[:num_tokens]
            .contiguous()
        )
    if rows % block_size == 0:
        return (
            hidden_states.reshape(
                size, rows // block_size, block_size, *hidden_states.shape[1:]
            )
            .transpose(0, 1)
            .flatten(0, 2)[:num_tokens]
            .contiguous()
        )
    flat_indices = torch.arange(num_tokens, device=hidden_states.device)
    rank_idx = (flat_indices // block_size) % size
    local_idx = (flat_indices // (size * block_size)) * block_size + (
        flat_indices % block_size
    )
    return hidden_states.index_select(0, rank_idx * rows + local_idx).contiguous()


def _use_interleave_rows(x) -> bool:
    """interleave_rows is a Triton kernel: any GPU/NPU device, >=2D contiguous rows."""
    return x.device.type != "cpu" and x.is_contiguous() and x.ndim >= 2


def cp_interleave_to_sequence_order_and_split(
    hidden_states: torch.Tensor,
    forward_batch,
    split_sizes: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Restore sequence order and split the last dim into contiguous tensors."""
    if not is_interleave_extend(forward_batch):
        return tuple(
            t.contiguous()
            for t in torch.split(hidden_states, list(split_sizes), dim=-1)
        )
    metadata = forward_batch.attn_cp_metadata
    if metadata.gather_index is not None:
        seq = hidden_states.index_select(0, metadata.gather_index)
        return tuple(
            t.contiguous() for t in torch.split(seq, list(split_sizes), dim=-1)
        )
    size = get_parallel().attn_cp_size
    block_size = getattr(metadata, "block_size", 1)
    num_tokens = (
        metadata.graph_num_tokens
        if metadata.graph_num_tokens is not None
        else metadata.total_seq_lens
    )
    if (
        hidden_states.device.type != "cpu"
        and hidden_states.ndim == 2
        and hidden_states.stride(1) == 1
    ):
        from sglang.kernels.ops.memory.interleave_rows import interleave_rows_split

        return interleave_rows_split(
            hidden_states, size, num_tokens, split_sizes, block_size=block_size
        )
    seq = cp_interleave_to_sequence_order(hidden_states, forward_batch)
    return tuple(t.contiguous() for t in torch.split(seq, list(split_sizes), dim=-1))


def warmup_interleave_rows(model_config: Any, device: Any, cp_size: int) -> None:
    """Pre-compile the distinct (WIDTH, dtype, to_rank_major) Triton specializations
    of ``interleave_rows`` using tiny dummy tensors during model initialization.
    """
    if cp_size <= 1 or torch.device(device).type == "cpu":
        return
    strategy = get_cp_strategy()
    if getattr(strategy, "kind", None) != ContextParallelStrategyKind.INTERLEAVE:
        return

    from sglang.kernels.ops.memory.interleave_rows import interleave_rows
    from sglang.srt.configs.model_config import (
        get_dsa_index_kpool,
        get_dsa_mtp_topk_width,
        is_deepseek_dsa,
    )

    hf_cfg = getattr(model_config, "hf_config", None)
    text_cfg = getattr(model_config, "hf_text_config", None) or hf_cfg
    dsa_cfg = hf_cfg if hf_cfg is not None else text_cfg
    dtype = getattr(model_config, "dtype", torch.bfloat16)
    specs: list[tuple[int, torch.dtype, bool]] = []

    hidden_size = getattr(model_config, "hidden_size", None)
    if hidden_size:
        specs.append((int(hidden_size), dtype, False))
        specs.append((int(hidden_size), dtype, True))

    split_widths: Optional[tuple[int, int, int]] = None
    if text_cfg is not None:
        kv_lora_rank = getattr(text_cfg, "kv_lora_rank", None)
        qk_rope_head_dim = getattr(text_cfg, "qk_rope_head_dim", 0) or 0
        if kv_lora_rank:
            specs.append((int(kv_lora_rank) + int(qk_rope_head_dim), dtype, False))
        if dsa_cfg is not None and is_deepseek_dsa(dsa_cfg):
            index_head_dim = getattr(text_cfg, "index_head_dim", None)
            if index_head_dim and get_dsa_index_kpool(dsa_cfg) > 1:
                specs.append((2 * int(index_head_dim), dtype, False))
            if getattr(text_cfg, "index_topk", None):
                specs.append((int(get_dsa_mtp_topk_width(dsa_cfg)), torch.int32, False))
        linear_attn_cfg = getattr(text_cfg, "linear_attn_config", None)
        if isinstance(linear_attn_cfg, dict):
            num_heads = linear_attn_cfg.get("num_heads")
            head_dim = linear_attn_cfg.get("head_dim")
            if num_heads and head_dim:
                from sglang.srt.runtime_context import linear_attn_tp_size

                try:
                    head_shard_size = max(1, linear_attn_tp_size())
                except ValueError:
                    head_shard_size = 1
                if int(num_heads) % head_shard_size == 0:
                    local_num_heads = int(num_heads) // head_shard_size
                    local_proj_size = local_num_heads * int(head_dim)
                    specs.append((local_proj_size, dtype, True))
                    split_widths = (
                        3 * local_proj_size,
                        local_num_heads,
                        2 * int(head_dim),
                    )

    seen = set()
    block_size = getattr(strategy, "block_size", 1)
    for width, spec_dtype, to_rank_major in specs:
        key = (width, spec_dtype, to_rank_major)
        if width <= 0 or key in seen:
            continue
        seen.add(key)
        dummy = torch.empty((cp_size, width), dtype=spec_dtype, device=device)
        interleave_rows(dummy, cp_size, cp_size, to_rank_major=to_rank_major)
        if block_size > 1:
            dummy_blk = torch.empty(
                (cp_size * block_size, width), dtype=spec_dtype, device=device
            )
            interleave_rows(
                dummy_blk,
                cp_size,
                cp_size * block_size,
                to_rank_major=to_rank_major,
                block_size=block_size,
            )

    if split_widths is not None:
        from sglang.kernels.ops.memory.interleave_rows import interleave_rows_split

        total_split_width = sum(split_widths)
        dummy = torch.empty((cp_size, total_split_width), dtype=dtype, device=device)
        interleave_rows_split(dummy, cp_size, cp_size, split_widths)
        if block_size > 1:
            dummy_blk = torch.empty(
                (cp_size * block_size, total_split_width), dtype=dtype, device=device
            )
            interleave_rows_split(
                dummy_blk,
                cp_size,
                cp_size * block_size,
                split_widths,
                block_size=block_size,
            )


def cp_sequence_to_interleave_order(hidden_states, forward_batch, gathered_rows):
    """Restore interleave order after linear attention and before CP attention.

    With CP2 and seven tokens, ``[t0, t1, t2, t3, t4, t5, t6]`` becomes
    ``[t0, t2, t4, t6, t1, t3, t5, 0]``. These padded rank-major rows match
    the boundary's reduce-scatter and the local residual/mHC rows. The reorder
    itself performs no communication or reduction.
    """
    if not is_interleave_extend(forward_batch):
        return hidden_states
    metadata = forward_batch.attn_cp_metadata
    size = get_parallel().attn_cp_size
    block_size = getattr(metadata, "block_size", 1)
    if metadata.gather_index is None and _use_interleave_rows(hidden_states):
        from sglang.kernels.ops.memory.interleave_rows import interleave_rows

        return interleave_rows(
            hidden_states,
            size,
            gathered_rows,
            to_rank_major=True,
            block_size=block_size,
        )
    padded = hidden_states.new_zeros((gathered_rows, *hidden_states.shape[1:]))
    if metadata.gather_index is not None:
        return padded.index_copy_(0, metadata.gather_index, hidden_states)
    rank_rows = gathered_rows // size
    if block_size == 1:
        padded[: hidden_states.shape[0]] = hidden_states
        return (
            padded.reshape(-1, size, *hidden_states.shape[1:])
            .transpose(0, 1)
            .flatten(0, 1)
            .contiguous()
        )
    if rank_rows % block_size == 0:
        padded[: hidden_states.shape[0]] = hidden_states
        return (
            padded.reshape(
                rank_rows // block_size, size, block_size, *hidden_states.shape[1:]
            )
            .transpose(0, 1)
            .flatten(0, 2)
            .contiguous()
        )
    out_idx = torch.arange(gathered_rows, device=hidden_states.device)
    rank_idx = out_idx // rank_rows
    local_idx = out_idx % rank_rows
    src = (
        (local_idx // block_size) * (size * block_size)
        + rank_idx * block_size
        + (local_idx % block_size)
    )
    in_rows = hidden_states.shape[0]
    if in_rows == 0:
        return padded
    valid = src < in_rows
    safe_src = src.clamp_max(in_rows - 1)
    out = hidden_states.index_select(0, safe_src)
    mask_shape = (gathered_rows,) + (1,) * (hidden_states.ndim - 1)
    return torch.where(valid.view(mask_shape), out, out.new_zeros(())).contiguous()


class _AsyncH2DRingBuffer:
    """Reusable ring of pinned host buffers for non-blocking small H2D copies."""

    def __init__(self, num_slots: int = 8, min_capacity: int = 256):
        self.num_slots = num_slots
        self.min_capacity = min_capacity
        self._slots: dict[torch.dtype, list[Optional[torch.Tensor]]] = {}
        self._cursor: dict[torch.dtype, int] = {}

    def copy_to(
        self,
        values: Sequence[int],
        device: Any,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        device_type = (
            device.type if hasattr(device, "type") else torch.device(device).type
        )
        n = len(values)
        if device_type == "cpu" or n == 0:
            return torch.tensor(values, dtype=dtype, device=device)

        slots = self._slots.setdefault(dtype, [None] * self.num_slots)
        idx = self._cursor.get(dtype, 0)
        self._cursor[dtype] = (idx + 1) % self.num_slots
        buf = slots[idx]
        if buf is None or buf.numel() < n:
            cap = max(self.min_capacity, n)
            try:
                buf = torch.empty(cap, dtype=dtype, pin_memory=True)
            except RuntimeError:
                # Fall back cleanly in CPU-only environments without a device runtime.
                buf = torch.empty(cap, dtype=dtype)
            slots[idx] = buf

        host_view = buf[:n]
        host_view.copy_(torch.tensor(values, dtype=dtype))
        return host_view.to(device=device, non_blocking=True)


class InterleaveCPStrategy(ContextParallelStrategy):
    name = "interleave"
    kind = ContextParallelStrategyKind.INTERLEAVE

    def __init__(self, cp_size: int, block_size: Optional[int] = None):
        super().__init__(cp_size=cp_size)
        self.block_size = max(
            1,
            get_cp_interleave_block_size() if block_size is None else int(block_size),
        )
        self._ensure_h2d_helpers()

    def _ensure_h2d_helpers(self) -> None:
        if not hasattr(self, "_moe_local_token_count_cache"):
            self._moe_local_token_count_cache: dict[tuple[Any, int], torch.Tensor] = {}
        if not hasattr(self, "_q_lens_h2d_buf"):
            self._q_lens_h2d_buf = _AsyncH2DRingBuffer()
        if not hasattr(self, "_bs_idx_h2d_buf"):
            self._bs_idx_h2d_buf = _AsyncH2DRingBuffer()

    def _effective_block_size(self, forward_batch=None) -> int:
        metadata = getattr(forward_batch, "attn_cp_metadata", None)
        if metadata is not None and hasattr(metadata, "block_size"):
            return int(metadata.block_size)
        return self.block_size

    def moe_num_token_non_padded(self, forward_batch):
        """Mask physical CP padding before the dispatch/combine all-to-alls.

        Attention-TP localization does not split the count over CP ranks.
        Interleave's valid rows form a prefix of each padded local shard.
        """
        self._ensure_h2d_helpers()
        metadata = forward_batch.attn_cp_metadata
        if metadata.moe_local_token_count is None:
            lengths = metadata.per_rank_logical_token or metadata.per_rank_actual_token
            count = int(lengths[self.cp_rank])
            device = forward_batch.input_ids.device
            key = (device, count)
            cached = self._moe_local_token_count_cache.get(key)
            if cached is None:
                cached = torch.full((), count, dtype=torch.int32, device=device)
                if len(self._moe_local_token_count_cache) < 256:
                    self._moe_local_token_count_cache[key] = cached
            metadata.moe_local_token_count = cached
        return metadata.moe_local_token_count

    def can_apply(self, num_tokens: int, forward_batch) -> bool:
        if not forward_batch.forward_mode.is_context_parallel_extend():
            return False
        cp_size = self.cp_size
        seq_len = sum(forward_batch.extend_seq_lens_cpu)
        return seq_len > 0 and seq_len >= cp_size and cp_size > 1

    def build_metadata(
        self,
        num_tokens: int,
        seqs_len: Optional[List[int]],
        extend_seqs_len: Optional[List[int]] = None,
    ) -> InterleaveContextParallelMetadata:
        if extend_seqs_len is None:
            extend_seqs_len = seqs_len or [num_tokens]
        extend_seqs_len = [int(x) for x in extend_seqs_len]

        pad_len = int(num_tokens) - sum(extend_seqs_len)
        if pad_len > 0:
            extend_seqs_len[-1] += pad_len

        total_seq_lens = sum(extend_seqs_len)
        eff_block = self.block_size
        if eff_block > 1 and total_seq_lens <= (self.cp_size - 1) * eff_block:
            # Shrink stripe size on tiny batches so every CP rank owns >= 1 real token.
            eff_block = max(1, total_seq_lens // self.cp_size)

        per_rank_actual_token = [
            interleave_prefix_count(total_seq_lens, rank, self.cp_size, eff_block)
            for rank in range(self.cp_size)
        ]

        return InterleaveContextParallelMetadata(
            per_rank_actual_token=per_rank_actual_token,
            max_rank_len=[max(per_rank_actual_token)] * self.cp_size,
            total_seq_lens=total_seq_lens,
            bs=len(extend_seqs_len),
            block_size=eff_block,
        )

    def shard_hidden_states(self, x: Any, forward_batch) -> Any:
        metadata = forward_batch.attn_cp_metadata
        block_size = self._effective_block_size(forward_batch)
        local_x = self._interleave_shard(
            x[: metadata.total_seq_lens], block_size=block_size
        )
        return pad_local_rows(local_x, metadata, dim=0)

    def shard_position_ids(self, positions: Any, forward_batch) -> Any:
        metadata = forward_batch.attn_cp_metadata
        block_size = self._effective_block_size(forward_batch)
        local_positions = self._interleave_shard(
            positions[: metadata.total_seq_lens], block_size=block_size
        )
        return pad_local_rows(local_positions, metadata, dim=0)

    def _interleave_shard(self, input_: Any, block_size: Optional[int] = None) -> Any:
        cp_size = self.cp_size
        cp_rank = self.cp_rank
        blk = self.block_size if block_size is None else block_size
        if blk <= 1:
            if isinstance(input_, (tuple, list)):
                indices = range(cp_rank, len(input_), cp_size)
                return input_[indices]

            tokens = len(input_)
            if tokens % cp_size != 0:
                cur_len = tokens // cp_size + (tokens % cp_size > cp_rank)
                if cur_len == 0:
                    return input_.new_empty(0, *input_.shape[1:])
                indices = torch.arange(cp_rank, tokens, cp_size, device=input_.device)
                return input_[indices]

            return input_.view(-1, cp_size, *input_.shape[1:])[:, cp_rank].contiguous()

        tokens = len(input_)
        cycle = cp_size * blk
        if isinstance(input_, (tuple, list)):
            out = []
            for start in range(cp_rank * blk, tokens, cycle):
                out.extend(input_[start : min(start + blk, tokens)])
            return type(input_)(out)

        if tokens % cycle == 0:
            return (
                input_.view(-1, cp_size, blk, *input_.shape[1:])[:, cp_rank]
                .reshape(-1, *input_.shape[1:])
                .contiguous()
            )

        cur_len = interleave_prefix_count(tokens, cp_rank, cp_size, blk)
        if cur_len == 0:
            return input_.new_empty(0, *input_.shape[1:])
        local_l = torch.arange(cur_len, device=input_.device, dtype=torch.long)
        indices = (local_l // blk) * cycle + cp_rank * blk + (local_l % blk)
        return input_.index_select(0, indices)

    def local_q_indices(self, num_tokens: int, forward_batch) -> Any:
        device = getattr(getattr(forward_batch, "input_ids", None), "device", None)
        if device is None:
            device = getattr(getattr(forward_batch, "positions", None), "device", None)
        if device is None:
            device = torch.device("cpu")
        blk = self._effective_block_size(forward_batch)
        if blk <= 1:
            return torch.arange(
                self.cp_rank,
                int(num_tokens),
                self.cp_size,
                device=device,
                dtype=torch.long,
            )
        cur_len = interleave_prefix_count(
            int(num_tokens), self.cp_rank, self.cp_size, blk
        )
        if cur_len == 0:
            return torch.empty(0, device=device, dtype=torch.long)
        local_l = torch.arange(cur_len, device=device, dtype=torch.long)
        return (
            (local_l // blk) * (self.cp_size * blk)
            + self.cp_rank * blk
            + (local_l % blk)
        )

    def shard_local_tokens(self, input_: Any) -> Any:
        blk = self.block_size
        if blk > 1 and len(input_) <= (self.cp_size - 1) * blk:
            blk = max(1, len(input_) // self.cp_size)
        return self._interleave_shard(input_, block_size=blk)

    def shard_per_request(
        self,
        extend_seqs_cpu: List[int],
        extend_seqs: Any,
    ):
        """Build device outputs in the shared kernel to keep the split graph-safe."""
        cp_size = self.cp_size
        cp_rank = self.cp_rank
        if self.block_size > 1:
            total = sum(int(x) for x in extend_seqs_cpu)
            eff_block = self.block_size
            if total <= (cp_size - 1) * eff_block:
                eff_block = max(1, total // cp_size)
            counts = interleave_rows_per_request(
                extend_seqs_cpu, cp_rank, cp_size, block_size=eff_block
            )
            bs_idx_cpu = [i for i, q_len in enumerate(counts) if q_len > 0]
            q_lens_cpu = [q_len for q_len in counts if q_len > 0]
            self._ensure_h2d_helpers()
            q_lens = self._q_lens_h2d_buf.copy_to(
                q_lens_cpu, device=extend_seqs.device, dtype=extend_seqs.dtype
            )
            bs_idx = self._bs_idx_h2d_buf.copy_to(
                bs_idx_cpu, device=extend_seqs.device, dtype=torch.int32
            )
            return q_lens_cpu, q_lens, bs_idx_cpu, bs_idx

        from sglang.kernels.ops.attention.dsa.cp_split import dsa_cp_interleave_q_seqs

        extra_seq = 0
        q_lens_cpu = []
        for cur_len in extend_seqs_cpu:
            cur_len += extra_seq
            cur_seq = cur_len // cp_size + int(cur_len % cp_size > cp_rank)
            q_lens_cpu.append(cur_seq)
            extra_seq = cur_len - cur_seq * cp_size
        bs_idx_cpu = [i for i, q_len in enumerate(q_lens_cpu) if q_len > 0]
        q_lens_cpu = [q_len for q_len in q_lens_cpu if q_len > 0]

        q_lens, bs_idx = dsa_cp_interleave_q_seqs(
            extend_seqs, len(bs_idx_cpu), cp_size, cp_rank
        )
        return q_lens_cpu, q_lens, bs_idx_cpu, bs_idx

    def gather_hidden_states(
        self, x: Any, forward_batch, stream: Optional[Any] = None
    ) -> Any:
        return self._gather_interleaved_tensor(x, forward_batch)

    def gather_kv_cache(
        self, x: Any, forward_batch, stream: Optional[Any] = None
    ) -> Any:
        return self._gather_interleaved_tensor(x, forward_batch)

    def _gather_interleaved_tensor(self, x: Any, forward_batch) -> Any:
        metadata = getattr(forward_batch, "attn_cp_metadata", None)
        if metadata is None:
            raise RuntimeError("Interleave CP gather requires attn_cp_metadata.")

        total_tokens = int(metadata.total_seq_lens)
        if total_tokens < 0:
            raise RuntimeError(
                f"Invalid interleave CP total_seq_lens={total_tokens}; expected >= 0."
            )

        logical_rank_lens = (
            metadata.per_rank_logical_token or metadata.per_rank_actual_token
        )
        local_logical_len = logical_rank_lens[self.cp_rank]
        if x.shape[0] < local_logical_len:
            raise RuntimeError(
                "Interleave CP gather received an unexpected local token count: "
                f"rank={self.cp_rank}, got={x.shape[0]}, "
                f"expected_at_least={local_logical_len}, "
                f"total={total_tokens}, cp_size={self.cp_size}."
            )

        physical_rank_len = max(metadata.per_rank_actual_token)
        if physical_rank_len == 0:
            return x.new_empty((0, *x.shape[1:]))

        # Equal shards already have the collective shape. Avoid a zero fill
        # and D2D staging copy before launching the attention KV collective.
        if local_logical_len == physical_rank_len and x.is_contiguous():
            padded_x = x[:physical_rank_len]
        else:
            padded_x = x.new_zeros((physical_rank_len, *x.shape[1:]))
            padded_x[:local_logical_len] = x[:local_logical_len]

        with use_symmetric_memory(
            get_parallel().attn_cp_group, disabled=not is_allocation_symmetric()
        ):
            gathered = x.new_empty((self.cp_size * physical_rank_len, *x.shape[1:]))
        attn_cp_all_gather_into_tensor(gathered, padded_x.contiguous())

        if metadata.gather_index is not None:
            return gathered.index_select(0, metadata.gather_index)

        block_size = self._effective_block_size(forward_batch)
        if _use_interleave_rows(gathered):
            from sglang.kernels.ops.memory.interleave_rows import interleave_rows

            return interleave_rows(
                gathered, self.cp_size, total_tokens, block_size=block_size
            )

        if block_size <= 1:
            # Equal per-rank lengths: one interleave copy restores the original
            # token order; cheaper than the index_select fallback below.
            actual = metadata.per_rank_actual_token
            if total_tokens == self.cp_size * physical_rank_len and all(
                int(n) == physical_rank_len for n in actual
            ):
                return (
                    gathered.view(self.cp_size, physical_rank_len, *x.shape[1:])
                    .transpose(0, 1)
                    .reshape(total_tokens, *x.shape[1:])
                )

            flat_indices = torch.arange(total_tokens, device=x.device)
            gather_indices = (
                flat_indices % self.cp_size
            ) * physical_rank_len + flat_indices // self.cp_size
            return gathered.index_select(0, gather_indices)

        if physical_rank_len % block_size == 0:
            return (
                gathered.view(
                    self.cp_size,
                    physical_rank_len // block_size,
                    block_size,
                    *x.shape[1:],
                )
                .transpose(0, 1)
                .reshape(self.cp_size * physical_rank_len, *x.shape[1:])[:total_tokens]
                .contiguous()
            )

        flat_indices = torch.arange(total_tokens, device=x.device)
        rank_idx = (flat_indices // block_size) % self.cp_size
        local_idx = (flat_indices // (self.cp_size * block_size)) * block_size + (
            flat_indices % block_size
        )
        gather_indices = rank_idx * physical_rank_len + local_idx
        return gathered.index_select(0, gather_indices)

    def get_supported_attention_backend(self):
        return [CPAttentionBackendKind.DSA]

    def materialize_full_indexer_k_cache(self, key: Any, forward_batch) -> Any:
        return self.gather_kv_cache(
            key.contiguous(), forward_batch, torch.cuda.current_stream()
        )

    def run_attention(
        self,
        q: Any,
        forward_batch,
        device: Any,
        attn_fn,
        attention_backend: CPAttentionBackendKind = CPAttentionBackendKind.FLASH_ATTENTION,
        **kwargs,
    ) -> Any:
        # No-op: run_attention is the FlashAttention/zigzag dispatch hook.
        # Interleave serves the DSA backend, which runs attention itself.
        return None

    def all_gather_dsa_trtllm_fp8_kv(self, forward_batch, k: Any, k_rope: Any) -> Any:
        kv_lora_rank = k.shape[-1]
        qk_rope_head_dim = k_rope.shape[-1]
        kv_dtype = k.dtype
        # Pack → gather in raw bytes to avoid dtype issues with FP8
        kv = torch.cat((k, k_rope), dim=-1).view(torch.uint8)
        kv = self.gather_kv_cache(
            kv.contiguous(), forward_batch, torch.cuda.current_stream()
        ).view(kv_dtype)
        return kv.split((kv_lora_rank, qk_rope_head_dim), dim=-1)

    def materialize_full_kv(
        self,
        forward_batch,
        layer: Any = None,
        k: Any = None,
        v: Any = None,
        window_locs: Optional[Any] = None,
    ) -> Any:
        raise NotImplementedError(
            f"{self.name} strategy does not support dense K/V materialization"
        )

    def materialize_full_mla_kv(
        self,
        forward_batch,
        layer: Any,
        k_nope: Any,
        k_rope: Any,
    ) -> Any:
        kv_lora_rank = k_nope.shape[-1]
        latent_cache = torch.cat([k_nope, k_rope], dim=-1).squeeze(1)
        full_latent = self.gather_kv_cache(
            latent_cache.contiguous(), forward_batch, torch.cuda.current_stream()
        )
        k_nope = full_latent[..., :kv_lora_rank].unsqueeze(1)
        k_rope = full_latent[..., kv_lora_rank:].unsqueeze(1)
        return k_nope, k_rope


def interleave_rows_per_request(
    extend_lens: List[int], cp_rank: int, cp_size: int, block_size: int = 1
) -> List[int]:
    """Rows of each request a CP rank holds under token- or block-interleave."""
    counts, start = [], 0
    for n in extend_lens:
        end = start + n
        counts.append(
            interleave_prefix_count(end, cp_rank, cp_size, block_size)
            - interleave_prefix_count(start, cp_rank, cp_size, block_size)
        )
        start = end
    return counts


class DSAInterleaveCPIndexerOverlap:
    """Per-forward MLA orchestration for attention KV/indexer overlap.

    No-RoPE models can launch the indexer at its original boundary. RoPE
    models defer it until the final local KV is available. All state belongs
    to this forward call, including while tracing a breakable CUDA graph.
    """

    def __init__(self, attention, forward_batch):
        self.attention = attention
        self.forward_batch = forward_batch
        self._kv = None
        self._deferred = None

    @property
    def can_fuse_bmm(self):
        # Deferred RoPE indexers need materialized absorbed Q before attention.
        return not (
            self.attention.rotary_emb is not None
            and is_interleave_extend(self.forward_batch)
        )

    def _can_overlap(self):
        # Function-local: dsa_backend imports sglang.srt.layers.cp, which imports this.
        from sglang.srt.layers.attention.dsa_backend import (
            DeepseekSparseAttnBackend,
            uses_raw_fp8_dsa_kv_layout,
        )
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.utils import is_cuda

        attention = self.attention
        if not (
            is_cuda()
            and is_interleave_extend(self.forward_batch)
            and hasattr(attention.indexer, "topk_output_width")
        ):
            return False
        if not attention._fuse_rope_for_trtllm_mla(self.forward_batch):
            return True
        backend = get_attn_backend().resolve(self.forward_batch.forward_mode)
        return (
            isinstance(backend, DeepseekSparseAttnBackend)
            and uses_raw_fp8_dsa_kv_layout(backend.dsa_prefill_impl)
            and not backend.use_mha
        )

    def run_indexer(self, *, k_nope, latent_cache, **indexer_args):
        attention = self.attention
        if not self._can_overlap():
            return attention.indexer(**indexer_args)
        if attention.rotary_emb is not None:
            self._deferred = indexer_args
            return None
        kv_local = torch.cat(
            (k_nope.squeeze(1), latent_cache[..., attention.kv_lora_rank :]),
            dim=-1,
        )
        topk, self._kv = indexer_with_cp_kv(
            attention.indexer, kv_local=kv_local, **indexer_args
        )
        return topk

    def prepare_qkv(self, q_nope, q_pe, k_nope, k_pe, topk, *, defer_materialization):
        from sglang.srt.layers.attention.dsa_backend import prepare_kv_for_attention

        attention = self.attention
        if self._deferred is not None:
            if defer_materialization:
                from sglang.kernels.ops.attention.utils import (
                    mla_quantize_and_rope_for_fp8,
                )

                # Preserve the backend's fused numerics, with local Q/K rows
                # and local positions, before the KV all-gather.
                q_nope, k_nope, k_pe = mla_quantize_and_rope_for_fp8(
                    q_nope,
                    q_pe,
                    k_nope.squeeze(1),
                    k_pe.squeeze(1),
                    self._deferred["positions"],
                    attention.rotary_emb.cos_sin_cache,
                    attention.rotary_emb.is_neox_style,
                    attention.kv_lora_rank,
                    attention.qk_rope_head_dim,
                )
                # The backend must consume prepared Q/K without a second RoPE.
                q_pe = None
            kv_local = torch.cat(
                (
                    k_nope.reshape(-1, attention.kv_lora_rank),
                    k_pe.reshape(-1, attention.qk_rope_head_dim),
                ),
                dim=-1,
            )
            topk, self._kv = indexer_with_cp_kv(
                attention.indexer, kv_local=kv_local, **self._deferred
            )

        if self._kv is not None:
            k_nope = self._kv[..., : attention.kv_lora_rank].unsqueeze(1)
            k_pe = self._kv[..., attention.kv_lora_rank :].unsqueeze(1)
        else:
            k_nope, k_pe = prepare_kv_for_attention(
                attention,
                self.forward_batch,
                k_nope,
                k_pe,
                defer_materialization=defer_materialization,
            )
        return q_nope, q_pe, k_nope, k_pe, topk


def indexer_with_cp_kv(
    indexer, x, q_lora, positions, forward_batch, layer_id, kv_local
):
    if is_in_breakable_cuda_graph():
        from sglang.srt.layers.cp.bcg.interleave_bcg import bcg_indexer_with_kv

        output = torch.empty(
            (x.shape[0], indexer.topk_output_width), dtype=torch.int32, device=x.device
        )
        kv_output = kv_local.new_empty(
            (forward_batch.extend_num_tokens, kv_local.shape[-1])
        )
        bcg_indexer_with_kv(
            indexer, x, q_lora, positions, output, layer_id, kv_local, kv_output
        )
        return output, kv_output
    return run_indexer_with_kv_gather(
        indexer, x, q_lora, positions, forward_batch, layer_id, kv_local
    )


def run_indexer_with_kv_gather(
    indexer, x, q_lora, positions, forward_batch, layer_id, kv_local
):
    """Start KV replication before indexer projection, compression and scoring.

    The producer event covers only local KV preparation. All ranks submit the
    attention KV collective before the index-key collective, including short
    prefills that skip scoring. Join before returning to attention or the BCG
    bridge so both eager and graph consumers observe completed KV writes.
    """
    from sglang.srt.runtime_context import get_stream

    current_stream = torch.cuda.current_stream()
    stream = get_stream("dsa_cp_kv")
    stream.wait_stream(current_stream)

    def gather_kv():
        with torch.cuda.stream(stream):
            # Match the serial TRT-LLM FP8 path: communicate and reorder raw
            # bytes, since not all collectives/indexing kernels support FP8.
            if kv_local.dtype == torch.float8_e4m3fn:
                return (
                    get_cp_strategy()
                    .gather_kv_cache(kv_local.view(torch.uint8), forward_batch)
                    .view(kv_local.dtype)
                )
            return get_cp_strategy().gather_kv_cache(kv_local, forward_batch)

    try:
        kv_full = gather_kv()
        topk = indexer.forward_cuda(
            x=x,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
            # This region already owns the eager break and stable BCG buffers.
            use_cuda_graph=False,
        )
    finally:
        current_stream.wait_stream(stream)
    # The result was allocated on the side stream and outlives this function.
    # Keep its storage until attention (or the BCG bridge copy) finishes.
    kv_full.record_stream(current_stream)
    return topk, kv_full
