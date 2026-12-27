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

from dataclasses import dataclass
from typing import Any, List, Optional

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
from sglang.srt.layers.cp.cp_mnnvl_comm import (
    CP_MNNVL_CHANNEL_INDEXER,
    CP_MNNVL_CHANNEL_KV,
    CP_MNNVL_CHANNEL_PRIMARY,
    try_cp_mnnvl_all_gather_interleave,
    try_cp_mnnvl_all_gather_rank_major,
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
from sglang.srt.utils import is_gfx1250_supported

# Stage CP gather inputs without a zero fill and cache the gather index.
# TODO: try gfx950/gfx942.
_FAST_CP_GATHER = is_gfx1250_supported()


def _rows_for_gather(x: torch.Tensor, n: int, n_valid: int) -> torch.Tensor:
    # Rows past n_valid are never selected after the gather, so they need no fill.
    if x.shape[0] >= n and x.is_contiguous():
        return x[:n]
    out = x.new_empty((n, *x.shape[1:]))
    out[:n_valid] = x[:n_valid]
    return out


def attn_cp_interleave_gather(hidden_states: torch.Tensor):
    """Gather equal padded interleave shards in rank order, not token order.

    Size from the actual shard: the DP scratch length can already describe a
    shard when dense FFNs run over TP, and is not a CP collective's output size.
    """
    parallel = get_parallel()
    cp_group = parallel.attn_cp_group
    with use_symmetric_memory(cp_group, disabled=not is_allocation_symmetric()):
        gathered = hidden_states.new_empty(
            (hidden_states.shape[0] * parallel.attn_cp_size, *hidden_states.shape[1:])
        )
    if not try_cp_mnnvl_all_gather_rank_major(cp_group, hidden_states, gathered):
        attn_cp_all_gather_into_tensor(gathered, hidden_states.contiguous())
    return gathered


@dataclass
class InterleaveContextParallelMetadata(BaseContextParallelMetadata):
    per_rank_actual_token: Optional[List[int]] = None
    max_rank_len: Optional[List[int]] = None
    per_rank_logical_token: Optional[List[int]] = None
    # Tail row -> packed all-gather slot; local tail metadata rows include padding.
    gather_index: Optional[torch.Tensor] = None
    # Read only by the CP all-gather; the reorders keep their own index path.
    cp_gather_index: Optional[torch.Tensor] = None
    local_index: Optional[torch.Tensor] = None
    moe_local_token_count: Optional[torch.Tensor] = None
    # Only sequence-dependent graph segments use this capacity. Eager cache
    # operations and gathers must continue using total_seq_lens (live tokens).
    graph_num_tokens: Optional[int] = None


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
    rows = hidden_states.shape[0] // size
    num_tokens = (
        metadata.graph_num_tokens
        if metadata.graph_num_tokens is not None
        else metadata.total_seq_lens
    )
    if _use_interleave_rows(hidden_states):
        from sglang.kernels.ops.memory.interleave_rows import interleave_rows

        return interleave_rows(hidden_states, size, num_tokens)
    return (
        hidden_states.reshape(size, rows, *hidden_states.shape[1:])
        .transpose(0, 1)
        .flatten(0, 1)[:num_tokens]
        .contiguous()
    )


def _use_interleave_rows(x) -> bool:
    """interleave_rows is a Triton kernel: any GPU device, contiguous rows."""
    return x.device.type != "cpu" and x.is_contiguous()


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
    if metadata.gather_index is None and _use_interleave_rows(hidden_states):
        from sglang.kernels.ops.memory.interleave_rows import interleave_rows

        return interleave_rows(hidden_states, size, gathered_rows, to_rank_major=True)
    padded = hidden_states.new_zeros((gathered_rows, *hidden_states.shape[1:]))
    if metadata.gather_index is not None:
        return padded.index_copy_(0, metadata.gather_index, hidden_states)
    padded[: hidden_states.shape[0]] = hidden_states
    return (
        padded.reshape(-1, size, *hidden_states.shape[1:])
        .transpose(0, 1)
        .flatten(0, 1)
        .contiguous()
    )


class InterleaveCPStrategy(ContextParallelStrategy):
    name = "interleave"
    kind = ContextParallelStrategyKind.INTERLEAVE

    def moe_num_token_non_padded(self, forward_batch):
        """Mask physical CP padding before the dispatch/combine all-to-alls.

        Attention-TP localization does not split the count over CP ranks.
        Interleave's valid rows form a prefix of each padded local shard.
        """
        metadata = forward_batch.attn_cp_metadata
        if metadata.moe_local_token_count is None:
            lengths = metadata.per_rank_logical_token or metadata.per_rank_actual_token
            metadata.moe_local_token_count = torch.tensor(
                lengths[self.cp_rank],
                dtype=torch.int32,
                device=forward_batch.input_ids.device,
            )
        return metadata.moe_local_token_count

    def __init__(self, cp_size: int, min_tokens: int = 0):
        super().__init__(cp_size)
        self.min_tokens = min_tokens

    def can_apply(self, num_tokens: int, forward_batch) -> bool:
        if not forward_batch.forward_mode.is_context_parallel_extend():
            return False
        cp_size = self.cp_size
        seq_len = sum(forward_batch.extend_seq_lens_cpu)
        return seq_len > 0 and seq_len >= max(cp_size, self.min_tokens) and cp_size > 1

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
        base_len, extra = divmod(total_seq_lens, self.cp_size)
        per_rank_actual_token = [
            base_len + (rank < extra) for rank in range(self.cp_size)
        ]
        return InterleaveContextParallelMetadata(
            per_rank_actual_token=per_rank_actual_token,
            max_rank_len=[max(per_rank_actual_token)] * self.cp_size,
            total_seq_lens=total_seq_lens,
            bs=len(extend_seqs_len),
        )

    def shard_hidden_states(self, x: Any, forward_batch) -> Any:
        metadata = forward_batch.attn_cp_metadata
        local_x = self._interleave_shard(x[: metadata.total_seq_lens])
        return pad_local_rows(local_x, metadata, dim=0)

    def shard_position_ids(self, positions: Any, forward_batch) -> Any:
        """Shard the token dim, the last one: MRoPE positions are
        ``[sections, tokens]``, as zigzag's ``shard_position_ids`` takes them."""
        metadata = forward_batch.attn_cp_metadata
        positions = positions[..., : metadata.total_seq_lens]
        if positions.dim() == 1:
            local_positions = self._interleave_shard(positions)
        else:
            local_positions = self._interleave_shard(positions.movedim(-1, 0))
            local_positions = local_positions.movedim(0, -1).contiguous()
        return pad_local_rows(local_positions, metadata, dim=-1)

    def _interleave_shard(self, input_: Any) -> Any:
        cp_size = self.cp_size
        cp_rank = self.cp_rank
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

    def local_q_indices(self, num_tokens: int, forward_batch) -> Any:
        device = getattr(getattr(forward_batch, "input_ids", None), "device", None)
        if device is None:
            device = torch.device("cpu")
        return torch.arange(
            self.cp_rank, int(num_tokens), self.cp_size, device=device, dtype=torch.long
        )

    def shard_local_tokens(self, input_: Any) -> Any:
        return self._interleave_shard(input_)

    def shard_per_request(
        self,
        extend_seqs_cpu: List[int],
        extend_seqs: Any,
    ):
        """Build device outputs in the shared kernel to keep the split graph-safe."""
        from sglang.kernels.ops.attention.dsa.cp_split import dsa_cp_interleave_q_seqs

        cp_size = self.cp_size
        cp_rank = self.cp_rank

        extra_seq = 0
        q_lens_cpu: List[int] = []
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
        self,
        x: Any,
        forward_batch,
        stream: Optional[Any] = None,
        *,
        mnnvl_channel: int = CP_MNNVL_CHANNEL_PRIMARY,
    ) -> Any:
        return self._gather_interleaved_tensor(
            x, forward_batch, mnnvl_channel=mnnvl_channel
        )

    def _gather_interleaved_tensor(
        self,
        x: Any,
        forward_batch,
        *,
        mnnvl_channel: int = CP_MNNVL_CHANNEL_PRIMARY,
    ) -> Any:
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
        if _FAST_CP_GATHER:
            padded_x = _rows_for_gather(x, physical_rank_len, local_logical_len)
        elif local_logical_len == physical_rank_len and x.is_contiguous():
            padded_x = x[:physical_rank_len]
        else:
            padded_x = x.new_zeros((physical_rank_len, *x.shape[1:]))
            padded_x[:local_logical_len] = x[:local_logical_len]

        actual = metadata.per_rank_actual_token
        equal_lengths = (
            metadata.gather_index is None
            and total_tokens == self.cp_size * physical_rank_len
            and all(int(n) == physical_rank_len for n in actual)
        )
        cp_group = get_parallel().attn_cp_group
        if equal_lengths:
            fused = try_cp_mnnvl_all_gather_interleave(
                cp_group, padded_x, channel=mnnvl_channel
            )
            if fused is not None:
                return fused

        with use_symmetric_memory(cp_group, disabled=not is_allocation_symmetric()):
            gathered = x.new_empty((self.cp_size * physical_rank_len, *x.shape[1:]))
        if not try_cp_mnnvl_all_gather_rank_major(
            cp_group, padded_x, gathered, channel=mnnvl_channel
        ):
            attn_cp_all_gather_into_tensor(gathered, padded_x.contiguous())

        if metadata.gather_index is not None:
            return gathered.index_select(0, metadata.gather_index)

        # Equal per-rank lengths: one interleave copy restores the original
        # token order; cheaper than the index_select fallback below.
        if equal_lengths:
            if _use_interleave_rows(gathered):
                from sglang.kernels.ops.memory.interleave_rows import interleave_rows

                return interleave_rows(gathered, self.cp_size, total_tokens)
            return (
                gathered.view(self.cp_size, physical_rank_len, *x.shape[1:])
                .transpose(0, 1)
                .reshape(total_tokens, *x.shape[1:])
            )

        if metadata.cp_gather_index is not None:
            return gathered.index_select(0, metadata.cp_gather_index)
        flat_indices = torch.arange(total_tokens, device=x.device)
        gather_indices = (
            flat_indices % self.cp_size
        ) * physical_rank_len + flat_indices // self.cp_size
        if _FAST_CP_GATHER:
            metadata.cp_gather_index = gather_indices
        return gathered.index_select(0, gather_indices)

    def get_supported_attention_backend(self):
        return [CPAttentionBackendKind.DSA]

    def materialize_full_indexer_k_cache(self, key: Any, forward_batch) -> Any:
        return self._gather_interleaved_tensor(
            key.contiguous(),
            forward_batch,
            mnnvl_channel=CP_MNNVL_CHANNEL_INDEXER,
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
        # Pack -> gather in raw bytes to avoid dtype issues with FP8.
        packed = _as_packed_kv(k, k_rope)
        kv = (packed if packed is not None else torch.cat((k, k_rope), dim=-1)).view(
            torch.uint8
        )
        if not kv.is_contiguous():
            kv = kv.contiguous()
        kv = self.gather_kv_cache(kv, forward_batch, torch.cuda.current_stream()).view(
            kv_dtype
        )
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
    extend_lens: List[int], cp_rank: int, cp_size: int
) -> List[int]:
    """Rows of each request a CP rank holds: global token index congruent to cp_rank."""
    counts, start = [], 0
    for n in extend_lens:
        end = start + n
        counts.append((end - 1 - cp_rank) // cp_size - (start - 1 - cp_rank) // cp_size)
        start = end
    return counts


def _as_packed_kv(k: torch.Tensor, k_rope: torch.Tensor) -> Optional[torch.Tensor]:
    """Return a zero-copy ``[N, D_nope + D_rope]`` view when ``k`` and ``k_rope``
    are already adjacent slices of one contiguous row buffer."""
    if k.dim() != 2 or k_rope.dim() != 2 or k.shape[0] != k_rope.shape[0]:
        return None
    if k.dtype != k_rope.dtype or k.device != k_rope.device or k.shape[0] == 0:
        return None
    total_dim = k.shape[1] + k_rope.shape[1]
    if (
        k.stride(1) != 1
        or k_rope.stride(1) != 1
        or k.stride(0) != total_dim
        or k_rope.stride(0) != total_dim
    ):
        return None
    if k.data_ptr() + k.shape[1] * k.element_size() != k_rope.data_ptr():
        return None
    if k.untyped_storage().data_ptr() != k_rope.untyped_storage().data_ptr():
        return None
    return k.as_strided((k.shape[0], total_dim), (total_dim, 1))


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
        self._kv_pending = None
        self._kv_stream = None
        self._kv_local_ref = None

    def can_early_kv_gather(self, *, defer_materialization: bool) -> bool:
        """Whether an interleave-CP skip-topk layer can launch the KV all-gather
        as soon as local k_nope/k_pe are ready (overlapping with local MLA Q-prep).

        Disabled under CUDA graph capture / breakable / piecewise graphs: side-stream
        allocations with record_stream inside capture bloat the graph pool across
        buckets; prepare_qkv still packs local KV to raw FP8 on the current stream
        before the CP gather."""
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
            is_in_tc_piecewise_cuda_graph,
        )
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )
        from sglang.srt.utils import is_cuda

        return (
            is_cuda()
            and not defer_materialization
            and is_interleave_extend(self.forward_batch)
            and not get_is_capture_mode()
            and not is_in_breakable_cuda_graph()
            and not is_in_tc_piecewise_cuda_graph()
        )

    def start_kv_gather(self, k_nope: torch.Tensor, k_pe: torch.Tensor) -> None:
        """Pack local KV (FP8 when raw-FP8 backend) and start async CP KV gather."""
        from sglang.srt.runtime_context import get_stream

        kv_local = self._pack_local_kv(k_nope, k_pe)
        current_stream = torch.cuda.current_stream()
        stream = get_stream("dsa_cp_kv")
        stream.wait_stream(current_stream)
        kv_local.record_stream(stream)
        with torch.cuda.stream(stream):
            if kv_local.dtype == torch.float8_e4m3fn:
                kv_full = (
                    get_cp_strategy()
                    .gather_kv_cache(
                        kv_local.view(torch.uint8),
                        self.forward_batch,
                        mnnvl_channel=CP_MNNVL_CHANNEL_KV,
                    )
                    .view(kv_local.dtype)
                )
            else:
                kv_full = get_cp_strategy().gather_kv_cache(
                    kv_local,
                    self.forward_batch,
                    mnnvl_channel=CP_MNNVL_CHANNEL_KV,
                )
        self._kv_local_ref = kv_local
        self._kv_pending = kv_full
        self._kv_stream = stream

    def finish_kv_gather(self) -> None:
        """Join the async CP KV gather started by :meth:`start_kv_gather`."""
        if self._kv_pending is None:
            return
        current_stream = torch.cuda.current_stream()
        current_stream.wait_stream(self._kv_stream)
        self._kv_pending.record_stream(current_stream)
        self._kv = self._kv_pending
        self._kv_pending = None
        self._kv_stream = None
        self._kv_local_ref = None

    @property
    def can_fuse_bmm(self):
        # Deferred RoPE indexers need materialized absorbed Q before attention.
        return not (
            self.attention.rotary_emb is not None
            and is_interleave_extend(self.forward_batch)
        )

    def _uses_raw_fp8_kv(self) -> bool:
        from sglang.srt.layers.attention.dsa_backend import (
            DeepseekSparseAttnBackend,
            uses_raw_fp8_dsa_kv_layout,
        )
        from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        if isinstance(backend, TboAttnBackend):
            backend = backend.primary
        return (
            isinstance(backend, DeepseekSparseAttnBackend)
            and backend.kv_cache_dtype == torch.float8_e4m3fn
            and uses_raw_fp8_dsa_kv_layout(backend.dsa_prefill_impl)
            and not backend.use_mha
        )

    def _pack_local_kv(self, k_nope: torch.Tensor, k_pe: torch.Tensor) -> torch.Tensor:
        attention = self.attention
        k_nope2 = k_nope.reshape(-1, attention.kv_lora_rank)
        k_pe2 = k_pe.reshape(-1, attention.qk_rope_head_dim)
        packed = _as_packed_kv(k_nope2, k_pe2)
        if packed is not None:
            return packed
        # Cast local KV rows to FP8 before the CP all-gather when attention
        # stores raw FP8 latent KV, halving collective bytes and skipping the
        # post-gather full-sequence K cast.
        if self._uses_raw_fp8_kv() and k_nope2.dtype != torch.float8_e4m3fn:
            from sglang.kernels.ops.attention.mla_fp8_cast import (
                mla_pack_kv_fp8,
                mla_pack_kv_fp8_supported,
            )

            if mla_pack_kv_fp8_supported(k_nope2, k_pe2):
                return mla_pack_kv_fp8(k_nope2, k_pe2)
        return torch.cat((k_nope2, k_pe2), dim=-1)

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
        kv_local = self._pack_local_kv(
            k_nope, latent_cache[..., attention.kv_lora_rank :]
        )
        topk, self._kv = indexer_with_cp_kv(
            attention.indexer, kv_local=kv_local, **indexer_args
        )
        return topk

    def prepare_qkv(self, q_nope, q_pe, k_nope, k_pe, topk, *, defer_materialization):
        from sglang.srt.layers.attention.dsa_backend import prepare_kv_for_attention

        attention = self.attention
        if self._kv_pending is not None:
            self.finish_kv_gather()
        elif self._deferred is not None:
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
                    pack_kv=True,
                )
                # The backend must consume prepared Q/K without a second RoPE.
                q_pe = None
            kv_local = self._pack_local_kv(k_nope, k_pe)
            topk, self._kv = indexer_with_cp_kv(
                attention.indexer, kv_local=kv_local, **self._deferred
            )

        if self._kv is not None:
            k_nope = self._kv[..., : attention.kv_lora_rank].unsqueeze(1)
            k_pe = self._kv[..., attention.kv_lora_rank :].unsqueeze(1)
        elif (
            not defer_materialization
            and attention.save_kv_cache
            and self._uses_raw_fp8_kv()
            and k_nope.dtype != torch.float8_e4m3fn
            and is_interleave_extend(self.forward_batch)
        ):
            # Pack local KV to raw FP8 before the CP all-gather so 24K/32K
            # stay inside the 24 MiB MNNVL channel and skip redundant full-seq
            # BF16->FP8 casts on every rank.
            kv_local = self._pack_local_kv(k_nope, k_pe)
            if kv_local.dtype == torch.float8_e4m3fn:
                kv_full = (
                    get_cp_strategy()
                    .gather_kv_cache(
                        kv_local.view(torch.uint8),
                        self.forward_batch,
                        mnnvl_channel=CP_MNNVL_CHANNEL_KV,
                    )
                    .view(kv_local.dtype)
                )
            else:
                kv_full = get_cp_strategy().gather_kv_cache(
                    kv_local,
                    self.forward_batch,
                    mnnvl_channel=CP_MNNVL_CHANNEL_KV,
                )
            k_nope = kv_full[..., : attention.kv_lora_rank].unsqueeze(1)
            k_pe = kv_full[..., attention.kv_lora_rank :].unsqueeze(1)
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
                    .gather_kv_cache(
                        kv_local.view(torch.uint8),
                        forward_batch,
                        mnnvl_channel=CP_MNNVL_CHANNEL_KV,
                    )
                    .view(kv_local.dtype)
                )
            return get_cp_strategy().gather_kv_cache(
                kv_local, forward_batch, mnnvl_channel=CP_MNNVL_CHANNEL_KV
            )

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
