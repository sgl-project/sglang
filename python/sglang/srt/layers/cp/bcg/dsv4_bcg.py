"""DeepSeek-V4.1 interleave CP inputs for breakable prefill graphs."""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.bcg.bcg import PrefillCPBCGInput
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
)
from sglang.srt.layers.cp.padding import get_cp_padding_align_size
from sglang.srt.layers.cp.utils import (
    cp_interleave_input_ids,
    cp_shard_hidden_states,
    cp_split_before_forward,
    prepare_cp_forward,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.runtime_context import get_parallel, get_platform

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )

logger = logging.getLogger(__name__)


def _as_host_ints(values):
    if isinstance(values, (list, tuple)):
        return values
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu" or values.ndim != 1:
            return None
        return values.tolist()
    return None


def _mm_chunk_refs(mm_inputs):
    refs = []
    for mm_input in mm_inputs:
        if mm_input is None:
            refs.append(None)
            continue
        try:
            ref = weakref.ref(mm_input)
        except TypeError:
            return None
        items = mm_input.mm_items
        refs.append((ref, id(items), len(items)))
    return tuple(refs)


def _matches_cached_mm_chunk(cached, mm_inputs, prefixes, extends) -> bool:
    cached_refs, cached_prefixes, cached_extends = cached
    if (
        len(cached_refs) != len(mm_inputs)
        or cached_prefixes != prefixes
        or cached_extends != extends
    ):
        return False
    for entry, mm_input in zip(cached_refs, mm_inputs):
        if entry is None:
            if mm_input is not None:
                return False
            continue
        if mm_input is None:
            return False
        ref, items_id, items_len = entry
        if (
            ref() is not mm_input
            or id(mm_input.mm_items) != items_id
            or len(mm_input.mm_items) != items_len
        ):
            return False
    return True


def _chunk_overlaps_mm_span(
    mm_inputs, prefixes: tuple[int, ...], extends: tuple[int, ...]
) -> bool:
    for mm_input, chunk_start, chunk_len in zip(mm_inputs, prefixes, extends):
        if mm_input is None or chunk_len <= 0:
            continue
        chunk_end = chunk_start + chunk_len
        for item in mm_input.mm_items:
            if not item.is_valid():
                continue
            offsets = item.offsets
            if not offsets or any(
                max(span_start, chunk_start) < min(span_end + 1, chunk_end)
                for span_start, span_end in offsets
            ):
                return True
    return False


@dataclass
class DSV4CPBCGInput(PrefillCPBCGInput):
    input_ids: Optional[torch.Tensor] = None
    global_input_ids: Optional[torch.Tensor] = None
    num_token_non_padded: Optional[torch.Tensor] = None
    _cached_non_overlapping_mm_chunk: Optional[tuple] = field(
        default=None, init=False, repr=False
    )
    supports_max_context_size = True

    @staticmethod
    def supports(server_args) -> bool:
        # HIP compression metadata does not support padded CP graph replay yet.
        # The V4.1 adapter prepares embeddings on every rank and requires PP=1.
        return not get_platform().is_hip and resolving_view(server_args).pp_size == 1

    def allows_replay(self, batch_size, num_tokens, prefix_lens, contains_mm_inputs):
        # Defer multimodal chunk span checks to allows_mm_replay after size/bucket checks.
        return True

    def _reject_overlapping_mm(self) -> bool:
        self._cached_non_overlapping_mm_chunk = None
        logger.info_once(
            "DSV4 CP breakable CUDA graph falling back to eager CP prefill "
            "for chunks overlapping multimodal spans."
        )
        return False

    def allows_mm_replay(self, prefix_lens, extend_seq_lens, mm_inputs) -> bool:
        if not mm_inputs:
            return self._reject_overlapping_mm()
        prefixes = _as_host_ints(prefix_lens)
        extends = _as_host_ints(extend_seq_lens)
        if (
            prefixes is None
            or extends is None
            or len(mm_inputs) != len(prefixes)
            or len(mm_inputs) != len(extends)
        ):
            if any(
                mm_input is not None and mm_input.contains_mm_input()
                for mm_input in mm_inputs
            ):
                return self._reject_overlapping_mm()
            self._cached_non_overlapping_mm_chunk = None
            return True

        prefix_key = tuple(int(v) for v in prefixes)
        extend_key = tuple(int(v) for v in extends)
        cached = self._cached_non_overlapping_mm_chunk
        if cached is not None and _matches_cached_mm_chunk(
            cached, mm_inputs, prefix_key, extend_key
        ):
            self._cached_non_overlapping_mm_chunk = None
            return True

        if _chunk_overlaps_mm_span(mm_inputs, prefix_key, extend_key):
            return self._reject_overlapping_mm()

        refs = _mm_chunk_refs(mm_inputs)
        self._cached_non_overlapping_mm_chunk = (
            (refs, prefix_key, extend_key) if refs is not None else None
        )
        return True

    def _max_local_tokens(self, extend_seq_lens):
        size = get_parallel().attn_cp_size
        return (sum(int(length) for length in extend_seq_lens) + size - 1) // size

    def model_positions(self, forward_batch):
        if forward_batch.cp_positions is None:
            raise RuntimeError("CP BCG positions must be prepared before capture")
        return forward_batch.cp_positions

    def model_input_ids(self, forward_batch):
        if forward_batch.cp_input_ids is None:
            raise RuntimeError("CP BCG token IDs must be prepared before capture")
        return forward_batch.cp_input_ids

    @classmethod
    def create(cls, runner: PrefillCudaGraphRunner) -> PrefillCPBCGInput:
        strategy = get_cp_strategy()
        global_id_capacity = 0
        if (
            isinstance(strategy, InterleaveCPStrategy)
            and get_moe_a2a_backend().is_none()
        ):
            align = get_cp_padding_align_size()
            local_capacity = (
                runner.max_num_tokens + strategy.cp_size - 1
            ) // strategy.cp_size
            local_capacity = (local_capacity + align - 1) // align * align
            global_id_capacity = strategy.cp_size * local_capacity
        with torch.device(runner.device):
            return cls(
                input_embeds=torch.zeros(
                    (
                        runner.max_num_tokens,
                        runner.model_runner.model_config.hidden_size,
                    ),
                    dtype=runner.model_runner.dtype,
                ),
                positions=torch.zeros(
                    (runner.max_num_tokens,),
                    dtype=torch.int64,
                ),
                input_ids=torch.zeros((runner.max_num_tokens,), dtype=torch.int64),
                global_input_ids=(
                    torch.zeros((global_id_capacity,), dtype=torch.int64)
                    if global_id_capacity
                    else None
                ),
                num_token_non_padded=torch.zeros((), dtype=torch.int32),
            )

    def prepare(
        self,
        runner: PrefillCudaGraphRunner,
        forward_batch: ForwardBatch,
        *,
        static_num_tokens: int,
        capture: bool,
    ) -> None:
        """Shard global prefill inputs into fixed-address CP-local buffers."""
        # Replay batches may reuse a ForwardBatch object whose metadata was
        # built for a different request layout. Always rebuild before sharding.
        forward_batch.attn_cp_metadata = None
        forward_batch.cp_positions = None
        forward_batch.cp_input_ids = None
        out_cache_loc = forward_batch.out_cache_loc
        prepare_cp_forward(forward_batch)
        metadata = forward_batch.attn_cp_metadata
        if not isinstance(metadata, InterleaveContextParallelMetadata):
            raise TypeError(
                "DSV4 CP BCG requires InterleaveContextParallelMetadata, "
                f"got {type(metadata).__name__}"
            )

        captured_local_tokens = None
        if not capture:
            try:
                captured_local_tokens = self.bucket_local_tokens[static_num_tokens]
            except KeyError as exc:
                raise RuntimeError(
                    "Missing CP-local capture capacity for global prefill bucket "
                    f"{static_num_tokens}"
                ) from exc

            # Breakable graph segments retain their captured row geometry when
            # a smaller live batch reuses the same global token bucket.
            live_physical_tokens = max(metadata.per_rank_actual_token)
            if live_physical_tokens > captured_local_tokens:
                raise RuntimeError(
                    f"Live batch needs {live_physical_tokens} local CP rows, "
                    f"but global prefill bucket {static_num_tokens} has "
                    f"captured capacity {captured_local_tokens}"
                )
            cp_size = len(metadata.per_rank_actual_token)
            metadata.per_rank_actual_token = [captured_local_tokens] * cp_size
            metadata.max_rank_len = [captured_local_tokens] * cp_size

        raw_tokens = int(forward_batch.extend_num_tokens)
        global_input_ids = forward_batch.input_ids[:raw_tokens]
        global_positions = forward_batch.positions[:raw_tokens]
        local_input_ids = cp_shard_hidden_states(global_input_ids, forward_batch)
        global_input_embeds = runner.model_runner.model.get_input_embeddings()(
            global_input_ids
        )
        local_input_embeds, local_positions = cp_split_before_forward(
            global_input_embeds,
            global_positions,
            forward_batch,
        )
        live_local_tokens = int(local_input_embeds.shape[0])

        if capture:
            captured_local_tokens = live_local_tokens
            self.bucket_local_tokens[static_num_tokens] = captured_local_tokens
        else:
            assert captured_local_tokens is not None
            if live_local_tokens > captured_local_tokens:
                raise RuntimeError(
                    f"Live batch needs {live_local_tokens} local CP rows, but global "
                    f"prefill bucket {static_num_tokens} has captured capacity "
                    f"{captured_local_tokens}"
                )

        if captured_local_tokens > self.input_embeds.shape[0]:
            raise RuntimeError(
                f"CP-local capture needs {captured_local_tokens} rows, but the "
                f"fixed input buffer has capacity {self.input_embeds.shape[0]}"
            )

        input_embeds = self.input_embeds[:captured_local_tokens]
        positions = self.positions[:captured_local_tokens]
        assert self.input_ids is not None
        input_ids = self.input_ids[:captured_local_tokens]
        input_embeds.zero_()
        positions.zero_()
        input_ids.zero_()
        input_embeds[:live_local_tokens].copy_(local_input_embeds)
        positions[:live_local_tokens].copy_(local_positions)
        input_ids[:live_local_tokens].copy_(local_input_ids)
        forward_batch.input_embeds = input_embeds
        forward_batch.cp_positions = positions
        # Keep the global input_ids field intact: the runner uses its length to
        # select the global capture bucket. MegaMoE routes local rows, whereas
        # TP-MoE all-gathers hidden rows in CP rank order before routing.
        forward_batch.cp_input_ids = input_ids
        if self.global_input_ids is not None:
            global_ids = cp_interleave_input_ids(global_input_ids, forward_batch)
            if global_ids.numel() > self.global_input_ids.numel():
                raise RuntimeError("CP global token IDs exceed the capture buffer")
            forward_batch.input_ids_global = self.global_input_ids[: global_ids.numel()]
            forward_batch.input_ids_global.copy_(global_ids)
        else:
            forward_batch.input_ids_global = input_ids
        if forward_batch.num_token_non_padded is not None:
            assert self.num_token_non_padded is not None
            metadata = forward_batch.attn_cp_metadata
            logical_tokens = (
                metadata.per_rank_logical_token or metadata.per_rank_actual_token
            )
            strategy = get_cp_strategy()
            assert strategy is not None
            self.num_token_non_padded.fill_(logical_tokens[strategy.cp_rank])
            forward_batch.num_token_non_padded = self.num_token_non_padded
        self.live_local_tokens = live_local_tokens

        if isinstance(get_cp_strategy(), InterleaveCPStrategy):
            metadata = forward_batch.attn_cp_metadata
            cp_size = len(metadata.per_rank_actual_token)
            base, remainder = divmod(static_num_tokens, cp_size)
            metadata.total_seq_lens = static_num_tokens
            metadata.per_rank_logical_token = [
                base + int(rank < remainder) for rank in range(cp_size)
            ]
            forward_batch.out_cache_loc = out_cache_loc
