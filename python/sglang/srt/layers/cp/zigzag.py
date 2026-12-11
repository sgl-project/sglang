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

"""Zigzag context parallel strategy shell.

For ``cp_size = 4``, each sequence is split into ``2 * cp_size`` blocks. Each
rank owns one early block and one late block:

    cp0: block0, block7
    cp1: block1, block6
    cp2: block2, block5
    cp3: block3, block4

After all-gather, the blocks are reranged back to their original order:

    block0 | block7 | block1 | block6 | block2 | block5 | block3 | block4
      -> block0 | block1 | block2 | block3 | block4 | block5 | block6 | block7
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Callable, List, Optional

import torch
import torch.nn.functional as F

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.cp.base import (
    BaseContextParallelMetadata,
    ContextParallelStrategy,
    ContextParallelStrategyKind,
    CPAttentionBackendKind,
)
from sglang.srt.layers.cp.padding import pad_local_rows
from sglang.srt.layers.dp_attention import (
    is_allocation_symmetric,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_kv_layers,
    has_forward_context,
)
from sglang.srt.runtime_context import attention_backends, get_device, get_parallel
from sglang.srt.utils.device import async_h2d

logger = logging.getLogger(__name__)

# int32 elements per 16 bytes: attention kernels may specialize on alignment.
_SEGMENT_ALIGN = 4


def _lists_to_device(
    lists: dict[str, list[int]], device: torch.device
) -> dict[str, torch.Tensor]:
    """Upload int32 host lists as 16-byte-aligned views of one device buffer.

    A pageable ``torch.tensor(..., device=...)`` is a synchronous copy that
    waits for queued work on the stream; ``async_h2d`` stages in pinned memory
    so the copy is ordered on the current stream without blocking the host.
    """
    flat: list[int] = []
    starts: list[int] = []
    for values in lists.values():
        starts.append(len(flat))
        flat.extend(values)
        flat.extend([0] * (-len(flat) % _SEGMENT_ALIGN))
    buffer = async_h2d(flat, dtype=torch.int32, device=device)
    return {
        name: buffer[start : start + len(values)]
        for (name, values), start in zip(lists.items(), starts)
    }


@dataclass
class ZigzagContextParallelMetadata(BaseContextParallelMetadata):
    # Layout lists have length bs * cp_segment_num (= bs * 2 * cp_size).
    split_list: Optional[List[int]] = None
    zigzag_index: Optional[List[int]] = None
    cp_reverse_index: Optional[List[int]] = None
    reverse_split_len: Optional[List[int]] = None

    # Per-rank aggregate lists have length cp_size.
    per_rank_actual_token: Optional[List[int]] = None
    max_rank_len: Optional[List[int]] = None
    per_rank_logical_token: Optional[List[int]] = None
    moe_local_token_count: Optional[Any] = None  # PR43277 remainder

    # Per-sequence FlashAttention tensors (shape [bs] or [bs + 1]).
    kv_len_prev_tensor: Optional[Any] = None
    kv_len_next_tensor: Optional[Any] = None
    cu_seqlens_kv_prev_tensor: Optional[Any] = None
    cu_seqlens_kv_next_tensor: Optional[Any] = None
    actual_seq_q_prev_tensor: Optional[Any] = None
    actual_seq_q_next_tensor: Optional[Any] = None
    cu_seqlens_q_prev_tensor: Optional[Any] = None
    cu_seqlens_q_next_tensor: Optional[Any] = None

    # Combined prev-then-next TRT-LLM geometry (shape [2 * bs] or [2 * bs + 1]).
    actual_seq_q_combined_tensor: Optional[Any] = None
    kv_len_combined_tensor: Optional[Any] = None
    cu_seqlens_q_combined_tensor: Optional[Any] = None
    cu_seqlens_kv_combined_tensor: Optional[Any] = None

    # Scalars derived from the per-sequence lists above.
    total_q_prev_tokens: int = 0
    total_q_next_tokens: int = 0
    max_seqlen_q_prev: int = 0
    max_seqlen_q_next: int = 0
    max_seqlen_q_combined: int = 0

    # Per-sequence CPU lists, useful for indexers and diagnostics.
    kv_len_prev_list: Optional[List[int]] = None
    kv_len_next_list: Optional[List[int]] = None
    actual_seq_q_prev_list: Optional[List[int]] = None
    actual_seq_q_next_list: Optional[List[int]] = None


ContextParallelMetadata = ZigzagContextParallelMetadata


def zigzag_rows_per_request(
    extend_lens: List[int], cp_rank: int, cp_size: int
) -> List[int]:
    """Local token rows each request contributes on this zigzag CP rank.

    Rank ``r`` owns block ``r`` (early) and block ``2C-1-r`` (late) of every
    request's ``2C`` contiguous blocks.
    """
    cp_segment_num = cp_size * 2
    counts: List[int] = []
    for length in extend_lens:
        base = int(length) // cp_segment_num
        rem = int(length) % cp_segment_num
        block_sizes = [
            base + 1 if block_id < rem else base for block_id in range(cp_segment_num)
        ]
        counts.append(block_sizes[cp_rank] + block_sizes[cp_segment_num - 1 - cp_rank])
    return counts


def is_zigzag_extend(forward_batch) -> bool:
    return forward_batch.forward_mode.is_context_parallel_extend() and isinstance(
        forward_batch.attn_cp_metadata, ZigzagContextParallelMetadata
    )


def _zigzag_rank_major_logical(hidden_states: torch.Tensor, forward_batch):
    """Strip CP padding from a boundary all-gather into rank-major logical rows.

    Layer-boundary DSA/MLA CP uses ``attn_cp_interleave_gather``, which stacks
    equal physical shards ``[rank0_pad | rank1_pad | ...]``. Zigzag KDA needs
    the unpadded concatenation before ``cp_reverse_index`` reordering.
    """
    meta = forward_batch.attn_cp_metadata
    cp_size = get_parallel().attn_cp_size
    per_rank = meta.per_rank_logical_token or meta.per_rank_actual_token
    physical = max(meta.per_rank_actual_token)
    expected_padded = cp_size * physical
    expected_logical = sum(int(n) for n in per_rank)
    if hidden_states.shape[0] == expected_padded:
        chunks = torch.split(hidden_states, physical, dim=0)
        return torch.cat(
            [chunks[rank][: per_rank[rank]] for rank in range(cp_size)], dim=0
        )
    if hidden_states.shape[0] == expected_logical:
        return hidden_states
    raise RuntimeError(
        "Zigzag CP sequence restore got unexpected gathered rows: "
        f"got={hidden_states.shape[0]}, expected_padded={expected_padded}, "
        f"expected_logical={expected_logical}, cp_size={cp_size}."
    )


def cp_zigzag_gathered_to_sequence_order(hidden_states, forward_batch):
    """Reorder already-gathered zigzag shards to chronological token order.

    Communication already happened at the layer boundary; this only permutes.
    Without it, KDA would recur over rank-major zigzag blocks and go wrong.
    """
    if not is_zigzag_extend(forward_batch):
        return hidden_states
    meta = forward_batch.attn_cp_metadata
    gathered = _zigzag_rank_major_logical(hidden_states, forward_batch)
    chunks = torch.split(gathered, meta.reverse_split_len, dim=0)
    return torch.cat([chunks[i] for i in meta.cp_reverse_index], dim=0).contiguous()


def cp_sequence_to_zigzag_gathered_order(hidden_states, forward_batch, gathered_rows):
    """Chronological tokens → rank-major padded zigzag layout for reduce-scatter."""
    if not is_zigzag_extend(forward_batch):
        return hidden_states
    meta = forward_batch.attn_cp_metadata
    cp_size = get_parallel().attn_cp_size
    per_rank = meta.per_rank_logical_token or meta.per_rank_actual_token
    physical = max(meta.per_rank_actual_token)
    chrono_lens = [meta.reverse_split_len[i] for i in meta.cp_reverse_index]
    if hidden_states.shape[0] != sum(chrono_lens):
        raise RuntimeError(
            "Zigzag CP sequence→gathered got unexpected chrono rows: "
            f"got={hidden_states.shape[0]}, expected={sum(chrono_lens)}."
        )
    chrono_parts = torch.split(hidden_states, chrono_lens, dim=0)
    slots: List[Optional[torch.Tensor]] = [None] * len(meta.reverse_split_len)
    for chrono_i, slot_i in enumerate(meta.cp_reverse_index):
        slots[slot_i] = chrono_parts[chrono_i]
    gathered_logical = torch.cat(slots, dim=0)

    rank_chunks = []
    offset = 0
    for rank in range(cp_size):
        n = int(per_rank[rank])
        piece = gathered_logical[offset : offset + n]
        offset += n
        pad = physical - piece.shape[0]
        if pad > 0:
            padding = [0, 0] * (piece.ndim - 1) + [0, pad]
            piece = F.pad(piece, padding, mode="constant", value=0)
        rank_chunks.append(piece)
    out = torch.cat(rank_chunks, dim=0)
    if out.shape[0] != gathered_rows:
        # Boundary AG may have used a different pad align; match caller size.
        if out.shape[0] < gathered_rows:
            padding = [0, 0] * (out.ndim - 1) + [0, gathered_rows - out.shape[0]]
            out = F.pad(out, padding, mode="constant", value=0)
        else:
            out = out[:gathered_rows]
    return out.contiguous()


class ZigzagCPStrategy(ContextParallelStrategy):
    name = "zigzag"
    kind = ContextParallelStrategyKind.ZIGZAG
    _prefill_backend_supported: Optional[bool] = None
    _short_requests_allowed: bool = False

    def allow_short_requests(self) -> None:
        """Keep an EXTEND batch on CP when one of its requests extends by at least
        2 x cp_size tokens.

        A shorter request in that batch leaves some ranks' zigzag blocks empty, so
        call this only when the prefill attention backend runs empty blocks. By
        default one such request runs the whole batch without CP.
        """
        self._short_requests_allowed = True

    def moe_num_token_non_padded(self, forward_batch):
        """Local MoE dispatch consumes the logical prefix of a padded shard."""
        # PR43277 remainder
        metadata = forward_batch.attn_cp_metadata
        if getattr(metadata, "moe_local_token_count", None) is None:
            lengths = metadata.per_rank_logical_token or metadata.per_rank_actual_token
            import torch

            metadata.moe_local_token_count = torch.tensor(
                lengths[self.cp_rank],
                dtype=torch.int32,
                device=forward_batch.input_ids.device,
            )
        return metadata.moe_local_token_count

    def can_apply(self, num_tokens: int, forward_batch) -> bool:
        if self.cp_size <= 1 or num_tokens < self.cp_size * 2:
            return False
        forward_mode = getattr(forward_batch, "forward_mode", None)
        if forward_mode is not None and not forward_mode.is_context_parallel_extend():
            return False

        extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if extend_lens:
            lengths = [int(length) for length in extend_lens]
            # Mixed-chunk decode rows keep the per-request rule.
            short_ok = (
                self._short_requests_allowed
                and forward_mode is not None
                and not forward_mode.is_mixed()
            )
            if (max(lengths) if short_ok else min(lengths)) < self.cp_size * 2:
                return False
        return self._prefill_backend_supports_cp()

    def _prefill_backend_supports_cp(self) -> bool:
        """Whether the prefill attention backend can run zigzag CP.

        Only FlashInfer's limits are checked here. The answer is fixed for the
        process, so it is cached once a forward context exposes the backend.
        """
        if self._prefill_backend_supported is not None:
            return self._prefill_backend_supported
        try:
            prefill_backend, _ = attention_backends()
            backend_kind = CPAttentionBackendKind.from_string(prefill_backend)
        except ValueError:
            # Unpublished config, or a backend with no CP kind.
            return True
        if backend_kind != CPAttentionBackendKind.FLASHINFER:
            self._prefill_backend_supported = True
            return True
        if not has_forward_context():
            return True

        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
        )
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = get_attn_backend().resolve(ForwardMode.EXTEND)
        if isinstance(backend, QwenSparseAttnBackend):
            # QSA replaces FlashInfer as Qwen4-Exp's full-attention backend and
            # runs zigzag CP itself.
            self._prefill_backend_supported = True
            return True
        if not isinstance(backend, FlashInferAttnBackend):
            raise ValueError(
                "Zigzag prefill CP is not validated with "
                f"{type(backend).__name__} as the full-attention backend."
            )
        reason = backend.prefill_cp_unsupported_reason()
        if reason is not None:
            logger.warning(
                "Prefill context parallelism is disabled for FlashInfer: %s.",
                reason,
            )
        self._prefill_backend_supported = reason is None
        return self._prefill_backend_supported

    def build_metadata(
        self,
        num_tokens: int,
        seqs_len: Optional[List[int]],
        extend_seqs_len: Optional[List[int]] = None,
    ) -> ZigzagContextParallelMetadata:
        if extend_seqs_len is None:
            extend_seqs_len = seqs_len or [num_tokens]
        extend_seqs_len = [int(x) for x in extend_seqs_len]

        pad_len = int(num_tokens) - sum(extend_seqs_len)
        if pad_len > 0:
            extend_seqs_len[-1] += pad_len
            if seqs_len is not None and len(seqs_len) == len(extend_seqs_len):
                seqs_len = list(seqs_len)
                seqs_len[-1] += pad_len

        bs = len(extend_seqs_len)
        cp_segment_num = self.cp_size * 2
        if seqs_len is not None and len(seqs_len) == bs:
            prefix_offsets = [
                max(int(seqs_len[i]) - extend_seqs_len[i], 0) for i in range(bs)
            ]
        else:
            prefix_offsets = [0] * bs

        # TODO: move these per-request layout/index computations to a Triton
        # kernel if Python-side metadata construction becomes a bottleneck.
        per_seq_block_sizes: List[List[int]] = []
        split_list: List[int] = []
        for length in extend_seqs_len:
            base = length // cp_segment_num
            rem = length % cp_segment_num
            block_sizes = [
                base + 1 if block_id < rem else base
                for block_id in range(cp_segment_num)
            ]
            per_seq_block_sizes.append(block_sizes)
            split_list.extend(block_sizes)

        per_rank_actual_token = []
        for rank in range(self.cp_size):
            per_rank_actual_token.append(
                sum(
                    block_sizes[rank] + block_sizes[cp_segment_num - 1 - rank]
                    for block_sizes in per_seq_block_sizes
                )
            )
        max_rank_len = [max(per_rank_actual_token)] * self.cp_size

        cp_rank = self.cp_rank
        zigzag_index = list(
            range(cp_rank, cp_rank + bs * cp_segment_num, cp_segment_num)
        ) + list(
            range(
                cp_segment_num - cp_rank - 1,
                bs * cp_segment_num,
                cp_segment_num,
            )
        )

        cp_reverse_index: List[int] = []
        for batch_id in range(bs):
            cp_reverse_index.extend(
                list(range(batch_id, cp_segment_num * bs, 2 * bs))
                + list(
                    range(
                        (cp_segment_num - 1) * bs + batch_id,
                        0,
                        -2 * bs,
                    )
                )
            )

        reverse_split_len: List[int] = []
        for rank in range(self.cp_size):
            for batch_id in range(bs):
                reverse_split_len.append(per_seq_block_sizes[batch_id][rank])
            for batch_id in range(bs):
                reverse_split_len.append(
                    per_seq_block_sizes[batch_id][cp_segment_num - 1 - rank]
                )

        kv_len_prev_list: List[int] = []
        kv_len_next_list: List[int] = []
        actual_seq_q_prev_list: List[int] = []
        actual_seq_q_next_list: List[int] = []
        for batch_id, block_sizes in enumerate(per_seq_block_sizes):
            kv_len_prev_list.append(
                prefix_offsets[batch_id] + sum(block_sizes[: cp_rank + 1])
            )
            kv_len_next_list.append(
                prefix_offsets[batch_id] + sum(block_sizes[: cp_segment_num - cp_rank])
            )
            actual_seq_q_prev_list.append(block_sizes[cp_rank])
            actual_seq_q_next_list.append(block_sizes[cp_segment_num - cp_rank - 1])

        try:
            device = torch.device(get_device().device)
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cu_prev = [0] + list(accumulate(actual_seq_q_prev_list))
        cu_next = [0] + list(accumulate(actual_seq_q_next_list))
        cu_kv_prev = [0] + list(accumulate(kv_len_prev_list))
        cu_kv_next = [0] + list(accumulate(kv_len_next_list))
        actual_seq_q_combined_list = actual_seq_q_prev_list + actual_seq_q_next_list
        kv_len_combined_list = kv_len_prev_list + kv_len_next_list
        cu_q_combined = [0] + list(accumulate(actual_seq_q_combined_list))
        cu_kv_combined = [0] + list(accumulate(kv_len_combined_list))

        total_seq_lens = sum(extend_seqs_len)
        assert len(split_list) == bs * cp_segment_num
        assert sum(split_list) == total_seq_lens
        assert len(zigzag_index) == 2 * bs
        assert len(cp_reverse_index) == bs * cp_segment_num
        assert sorted(cp_reverse_index) == list(range(bs * cp_segment_num))
        assert sum(per_rank_actual_token) == total_seq_lens

        device_lists = {
            "kv_len_prev_tensor": kv_len_prev_list,
            "kv_len_next_tensor": kv_len_next_list,
            "cu_seqlens_kv_prev_tensor": cu_kv_prev,
            "cu_seqlens_kv_next_tensor": cu_kv_next,
            "actual_seq_q_prev_tensor": actual_seq_q_prev_list,
            "actual_seq_q_next_tensor": actual_seq_q_next_list,
            "cu_seqlens_q_prev_tensor": cu_prev,
            "cu_seqlens_q_next_tensor": cu_next,
            "actual_seq_q_combined_tensor": actual_seq_q_combined_list,
            "kv_len_combined_tensor": kv_len_combined_list,
            "cu_seqlens_q_combined_tensor": cu_q_combined,
            "cu_seqlens_kv_combined_tensor": cu_kv_combined,
        }
        return ZigzagContextParallelMetadata(
            split_list=split_list,
            zigzag_index=zigzag_index,
            cp_reverse_index=cp_reverse_index,
            reverse_split_len=reverse_split_len,
            per_rank_actual_token=per_rank_actual_token,
            max_rank_len=max_rank_len,
            **_lists_to_device(device_lists, device),
            total_q_prev_tokens=cu_prev[-1],
            total_q_next_tokens=cu_next[-1],
            max_seqlen_q_prev=(
                max(actual_seq_q_prev_list) if actual_seq_q_prev_list else 0
            ),
            max_seqlen_q_next=(
                max(actual_seq_q_next_list) if actual_seq_q_next_list else 0
            ),
            max_seqlen_q_combined=(
                max(actual_seq_q_combined_list) if actual_seq_q_combined_list else 0
            ),
            kv_len_prev_list=kv_len_prev_list,
            kv_len_next_list=kv_len_next_list,
            actual_seq_q_prev_list=actual_seq_q_prev_list,
            actual_seq_q_next_list=actual_seq_q_next_list,
            total_seq_lens=total_seq_lens,
            bs=bs,
        )

    def shard_hidden_states(self, x: Any, forward_batch) -> Any:
        metadata = forward_batch.attn_cp_metadata
        x = x[: metadata.total_seq_lens]
        chunks = torch.split(x, metadata.split_list, dim=0)
        local_x = torch.cat([chunks[i] for i in metadata.zigzag_index], dim=0)
        return pad_local_rows(local_x, metadata, dim=0)

    def shard_position_ids(self, positions: Any, forward_batch) -> Any:
        metadata = forward_batch.attn_cp_metadata
        positions = positions[..., : metadata.total_seq_lens]
        chunks = torch.split(positions, metadata.split_list, dim=-1)
        local_positions = torch.cat([chunks[i] for i in metadata.zigzag_index], dim=-1)
        return pad_local_rows(local_positions, metadata, dim=-1)

    def gather_hidden_states(
        self, x: Any, forward_batch, stream: Optional[Any] = None
    ) -> Any:
        gathered = self._all_gather_reorganized(x, forward_batch)
        chunks = torch.split(
            gathered, forward_batch.attn_cp_metadata.reverse_split_len, dim=0
        )
        return torch.cat(
            [chunks[i] for i in forward_batch.attn_cp_metadata.cp_reverse_index], dim=0
        )

    def gather_kv_cache(
        self, x: Any, forward_batch, stream: Optional[Any] = None
    ) -> Any:
        gathered = self._all_gather_reorganized(x, forward_batch)
        chunks = torch.split(
            gathered, forward_batch.attn_cp_metadata.reverse_split_len, dim=0
        )
        return torch.cat(
            [chunks[i] for i in forward_batch.attn_cp_metadata.cp_reverse_index], dim=0
        )

    def local_q_indices(self, num_tokens: int, forward_batch) -> Any:
        meta = forward_batch.attn_cp_metadata
        device = getattr(getattr(forward_batch, "input_ids", None), "device", None)
        if device is None and meta.cu_seqlens_q_prev_tensor is not None:
            device = meta.cu_seqlens_q_prev_tensor.device
        if device is None:
            device = torch.device("cpu")

        offsets = [0] + list(accumulate(meta.split_list))
        pieces = []
        for chunk_idx in meta.zigzag_index:
            start = offsets[chunk_idx]
            end = offsets[chunk_idx + 1]
            if end > start:
                pieces.append(torch.arange(start, end, device=device, dtype=torch.long))
        if not pieces:
            return torch.empty(0, device=device, dtype=torch.long)
        return torch.cat(pieces, dim=0)

    def get_supported_attention_backend(self):
        return [
            CPAttentionBackendKind.FLASH_ATTENTION,
            CPAttentionBackendKind.TRTLLM_MHA,
            CPAttentionBackendKind.FLASHINFER,
            CPAttentionBackendKind.DSA,
        ]

    def shard_local_tokens(self, input_: Any, forward_batch=None) -> Any:
        """Select this rank's zigzag token rows from a global-order tensor."""
        if (
            forward_batch is None
            or getattr(forward_batch, "attn_cp_metadata", None) is None
        ):
            raise RuntimeError(
                "Zigzag shard_local_tokens requires forward_batch.attn_cp_metadata."
            )
        if isinstance(input_, (tuple, list)):
            indices = self.local_q_indices(len(input_), forward_batch)
            if indices.numel() == 0:
                return input_.__class__()
            index_list = indices.tolist()
            return input_.__class__(input_[i] for i in index_list)

        tokens = int(input_.shape[0]) if hasattr(input_, "shape") else len(input_)
        indices = self.local_q_indices(tokens, forward_batch)
        if indices.numel() == 0:
            if hasattr(input_, "new_empty"):
                return input_.new_empty(0, *input_.shape[1:])
            return input_[:0]
        # local_q_indices follows input_ids / metadata device; the tensor being
        # sliced (e.g. CPU expand buffers in DSA metadata) may differ.
        if hasattr(input_, "device") and indices.device != input_.device:
            indices = indices.to(device=input_.device)
        return input_[indices]

    def shard_per_request(
        self,
        extend_seqs_cpu: List[int],
        extend_seqs: Any,
    ):
        """Local Q segments in early-all / late-all order (PR #43277).

        Zigzag owns block ``r`` then block ``2C-1-r``. DSA metadata must keep
        those as separate Q segments with repeated request IDs; merging them
        into one contiguous length per request makes late tokens attend with
        early causal bounds.
        """
        # PR43277_ZIGZAG_DSA_SEGMENTS
        q_lens_cpu: List[int] = []
        bs_idx_cpu: List[int] = []
        for block in (self.cp_rank, 2 * self.cp_size - 1 - self.cp_rank):
            for request, length in enumerate(extend_seqs_cpu):
                base, remainder = divmod(int(length), 2 * self.cp_size)
                count = base + int(block < remainder)
                if count:
                    q_lens_cpu.append(count)
                    bs_idx_cpu.append(request)
        q_lens = extend_seqs.new_tensor(q_lens_cpu)
        bs_idx = torch.tensor(bs_idx_cpu, device=extend_seqs.device, dtype=torch.int32)
        return q_lens_cpu, q_lens, bs_idx_cpu, bs_idx

    def materialize_full_indexer_k_cache(self, key: Any, forward_batch) -> Any:
        return self.gather_kv_cache(
            key.contiguous(), forward_batch, torch.cuda.current_stream()
        )

    def all_gather_dsa_trtllm_fp8_kv(self, forward_batch, k: Any, k_rope: Any) -> Any:
        kv_lora_rank = k.shape[-1]
        qk_rope_head_dim = k_rope.shape[-1]
        kv_dtype = k.dtype
        kv = torch.cat((k, k_rope), dim=-1).view(torch.uint8)
        kv = self.gather_kv_cache(
            kv.contiguous(), forward_batch, torch.cuda.current_stream()
        ).view(kv_dtype)
        return kv.split((kv_lora_rank, qk_rope_head_dim), dim=-1)

    def run_attention(
        self,
        q: Any,
        forward_batch,
        device: Any,
        attn_fn: Callable[..., Any],
        attention_backend: CPAttentionBackendKind = CPAttentionBackendKind.FLASH_ATTENTION,
        **kwargs,
    ) -> Any:
        assert attention_backend in self.get_supported_attention_backend(), (
            f"{self.name} CP does not support {attention_backend=}"
        )
        if attention_backend == CPAttentionBackendKind.DSA:
            # DSA backend runs attention itself (same contract as interleave).
            return None

        meta = forward_batch.attn_cp_metadata
        logical_tokens = meta.total_q_prev_tokens + meta.total_q_next_tokens
        queries = q if isinstance(q, tuple) else (q,)

        if attention_backend == CPAttentionBackendKind.FLASHINFER:
            assert not isinstance(q, tuple)
            result = attn_fn(q[:logical_tokens])
        elif attention_backend == CPAttentionBackendKind.TRTLLM_MHA:
            assert not isinstance(q, tuple)
            result = attn_fn(
                q[:logical_tokens],
                meta.cu_seqlens_q_combined_tensor,
                meta.kv_len_combined_tensor,
                meta.max_seqlen_q_combined,
                cu_seqlens_kv=meta.cu_seqlens_kv_combined_tensor,
                use_zigzag_page_table=True,
            )
        else:
            # MLA passes separate query components to avoid concatenating them just
            # to split the token dimension. Slice every component identically.
            q_prev = tuple(t[: meta.total_q_prev_tokens] for t in queries)
            q_next = tuple(
                t[meta.total_q_prev_tokens : logical_tokens] for t in queries
            )
            if not isinstance(q, tuple):
                q_prev, q_next = q_prev[0], q_next[0]
            result_prev = attn_fn(
                q_prev,
                meta.cu_seqlens_q_prev_tensor,
                meta.kv_len_prev_tensor,
                meta.max_seqlen_q_prev,
            )
            result_next = attn_fn(
                q_next,
                meta.cu_seqlens_q_next_tensor,
                meta.kv_len_next_tensor,
                meta.max_seqlen_q_next,
            )
            result = torch.cat([result_prev, result_next], dim=0)

        pad_size = queries[0].shape[0] - logical_tokens
        assert pad_size >= 0
        if pad_size > 0:
            result = torch.cat(
                [result, result.new_zeros(pad_size, *result.shape[1:])], dim=0
            )
        return result

    def materialize_full_kv(
        self,
        forward_batch,
        layer: Any = None,
        k: Any = None,
        v: Any = None,
        window_locs: Optional[Any] = None,
    ) -> Any:
        k_dim = k.shape[-1]
        v_dim = v.shape[-1]
        kv_cache = torch.cat([k, v], dim=-1).contiguous()
        key_cache_full, value_cache_full = self.gather_kv_cache(
            kv_cache, forward_batch
        ).split([k_dim, v_dim], dim=-1)
        key_cache_full = key_cache_full.contiguous()
        value_cache_full = value_cache_full.contiguous()
        get_kv_layers().layer(layer.layer_id).store(
            layer,
            KVWriteLoc.for_layer(forward_batch, layer, window_locs=window_locs),
            key_cache_full,
            value_cache_full,
            layer.k_scale,
            layer.v_scale,
        )

    def materialize_full_mla_kv(
        self,
        forward_batch,
        layer: Any,
        k_nope: Any,
        k_rope: Any,
        stream: Optional[Any] = None,
    ) -> Any:
        # Match InterleaveCPStrategy: DSA ``prepare_kv_for_attention`` unpacks
        # the returned (k_nope, k_rope) pair. Writing only the MLA KV pool and
        # returning None breaks absorb-prepare unpacking.
        del layer
        kv_lora_rank = k_nope.shape[-1]
        latent_cache = torch.cat([k_nope, k_rope], dim=-1).squeeze(1)
        full_latent = self.gather_kv_cache(
            latent_cache.contiguous(),
            forward_batch,
            stream if stream is not None else torch.cuda.current_stream(),
        )
        k_nope = full_latent[..., :kv_lora_rank].unsqueeze(1)
        k_rope = full_latent[..., kv_lora_rank:].unsqueeze(1)
        return k_nope, k_rope

    def _all_gather_reorganized(self, x: torch.Tensor, forward_batch):
        meta = forward_batch.attn_cp_metadata
        per_rank_token = meta.per_rank_logical_token or meta.per_rank_actual_token
        max_len = max(per_rank_token)
        if per_rank_token == meta.per_rank_actual_token:
            local_len = x.shape[0]
        else:
            local_len = per_rank_token[self.cp_rank]
        assert x.shape[0] >= local_len
        x = x[:local_len]
        pad_size = max_len - x.shape[0]
        if pad_size > 0:
            padding = [0, 0] * (x.ndim - 1) + [0, pad_size]
            x = F.pad(x, padding, mode="constant", value=0)

        group = get_parallel().attn_cp_group
        ctx = (
            use_symmetric_memory(group, disabled=not is_allocation_symmetric())
            if x.is_cuda
            else nullcontext()
        )
        with ctx:
            gathered = torch.empty(
                max_len * self.cp_size,
                *x.shape[1:],
                device=x.device,
                dtype=x.dtype,
            )
        group.all_gather_into_tensor(gathered, x)

        chunks = torch.split(gathered, [max_len] * self.cp_size, dim=0)
        return torch.cat(
            [
                chunks[rank][:per_rank_len]
                for rank, per_rank_len in enumerate(per_rank_token)
            ],
            dim=0,
        )
