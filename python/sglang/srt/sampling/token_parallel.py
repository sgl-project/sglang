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
"""Token-parallel sampling after the vocab-sharded lm_head.

Each rank's lm_head GEMM yields ``[T, vocab/tp]``. With
``--enable-token-parallel-sampling``, ``LogitsProcessor`` returns that shard on
decode steps and ``all_to_all_logits`` exchanges it into ``[per_rank, vocab]``:
this rank's contiguous slice of batch rows with the full vocabulary. The
unchanged sampling stages then run on those rows with per-row state sliced to
the same range, and the per-row outputs are all-gathered back to ``[T, ...]``.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, List, Optional

import msgspec
import torch

from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.srt.sampling.penalties import PenaltyRows
from sglang.srt.sampling.sampling_batch_info import ProcessorRows

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

_SAMPLING_ROW_TENSORS = (
    "temperatures",
    "top_ps",
    "top_ks",
    "min_ps",
    "sampling_seeds",
    "rids_int",
    "bootstrap_room_ids_int",
)


def token_parallel_group() -> Any:
    """The process group whose lm_head vocab all-gather is replaced."""
    parallel = get_parallel()
    if parallel.attn_dp_enabled and parallel.enable_dp_lm_head:
        return parallel.attn_tp_group
    return parallel.tp_group


def is_token_parallel_step(forward_batch: ForwardBatch) -> bool:
    """Decode steps sample on this rank's rows; prefill keeps the all-gather."""
    return (
        get_parallel().enable_token_parallel_sampling
        and forward_batch.forward_mode.is_decode()
    )


class TokenParallelRows(msgspec.Struct, frozen=True):
    """This rank's contiguous slice of a ``total``-row batch.

    Every rank holds ``per_rank`` rows (padded when ``total`` does not divide
    evenly) so collectives observe equal shapes across the group.
    """

    group: Any
    total: int
    per_rank: int
    start: int
    stop: int  # min(total, start + per_rank)

    @classmethod
    def for_rank(
        cls,
        total: int,
        group: Any = None,
    ) -> TokenParallelRows:
        """Split ``total`` rows evenly across ``group``."""
        group = group if group is not None else token_parallel_group()
        per_rank = (total + group.world_size - 1) // group.world_size
        start = min(total, group.rank_in_group * per_rank)
        return cls(
            group=group,
            total=total,
            per_rank=per_rank,
            start=start,
            stop=min(total, start + per_rank),
        )

    def slice_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """``tensor[start:stop]``, padded to ``per_rank`` rows with the last row."""
        real = tensor[self.start : self.stop]
        missing = self.per_rank - real.shape[0]
        if missing == 0:
            return real
        return torch.cat([real, tensor[-1:].expand(missing, *tensor.shape[1:])], dim=0)

    def slice_list(self, items: list, fill: Any = None) -> list:
        real = list(items[self.start : self.stop])
        return real + [fill] * (self.per_rank - len(real))

    def _slice_penalties(self, penalties: PenaltyRows) -> Optional[PenaltyRows]:
        keep = (penalties.rows >= self.start) & (penalties.rows < self.stop)
        rows = penalties.rows[keep] - self.start
        if rows.numel() == 0:
            return None
        return PenaltyRows(
            pool=penalties.pool,
            batch_size=self.per_rank,
            rows=rows,
            penalty_indices=penalties.penalty_indices[keep],
            kinds=penalties.kinds,
        )

    def _slice_logit_bias(self, bias: LogitBiasRows) -> Optional[LogitBiasRows]:
        keep = (bias.rows >= self.start) & (bias.rows < self.stop)
        rows = bias.rows[keep] - self.start
        if rows.numel() == 0:
            return None
        return LogitBiasRows(
            rows=rows,
            token_ids=bias.token_ids[keep],
            values=bias.values[keep],
        )

    def _slice_custom_logit_processors(
        self, processors: List[ProcessorRows]
    ) -> List[ProcessorRows]:
        sliced: List[ProcessorRows] = []
        for entry in processors:
            positions = [
                idx
                for idx, row in enumerate(entry.rows_host)
                if self.start <= row < self.stop
            ]
            if not positions:
                continue
            rows_host = [entry.rows_host[idx] - self.start for idx in positions]
            if positions[-1] - positions[0] + 1 == len(positions):
                local_rows = entry.rows[positions[0] : positions[-1] + 1] - self.start
            else:
                local_rows = (
                    entry.rows[
                        torch.tensor(
                            positions, dtype=torch.long, device=entry.rows.device
                        )
                    ]
                    - self.start
                )
            sliced.append(
                ProcessorRows(
                    processor=entry.processor,
                    rows_host=rows_host,
                    rows=local_rows,
                )
            )
        return sliced

    def _local_sampling_info(
        self, sampling_info: SamplingBatchInfo
    ) -> SamplingBatchInfo:
        local = sampling_info.copy_for_forward()
        local.is_token_parallel = True
        for name in _SAMPLING_ROW_TENSORS:
            tensor = getattr(sampling_info, name, None)
            if tensor is not None:
                setattr(local, name, self.slice_tensor(tensor))
        fact_updates = {}
        if sampling_info.penalties is not None:
            local.penalties = self._slice_penalties(sampling_info.penalties)
            fact_updates["penalties"] = local.penalties is not None
        if sampling_info.logit_bias is not None:
            local.logit_bias = self._slice_logit_bias(sampling_info.logit_bias)
            fact_updates["logit_bias"] = local.logit_bias is not None
        if sampling_info.grammars is not None:
            local_grammars = self.slice_list(sampling_info.grammars, None)
            # Clear an all-None slice so ranks with only plain-text rows skip
            # grammar masking instead of passing an empty grammar list.
            local.grammars = local_grammars if any(local_grammars) else None
            fact_updates["grammar"] = local.grammars is not None
        if sampling_info.custom_logit_processors is not None:
            local_processors = self._slice_custom_logit_processors(
                sampling_info.custom_logit_processors
            )
            local.custom_logit_processors = local_processors or None
            local.custom_params = (
                self.slice_list(sampling_info.custom_params, None)
                if local.custom_logit_processors is not None
                and sampling_info.custom_params is not None
                else None
            )
            fact_updates["custom_logit_processor"] = (
                local.custom_logit_processors is not None
            )
        elif sampling_info.custom_params is not None:
            local.custom_params = self.slice_list(sampling_info.custom_params, None)
        if fact_updates:
            local.facts = msgspec.structs.replace(local.facts, **fact_updates)
        return local

    def local_forward_batch(self, forward_batch: ForwardBatch) -> ForwardBatch:
        """A shallow copy of ``forward_batch`` scoped to this rank's rows."""
        local = copy.copy(forward_batch)
        local.sampling_info = self._local_sampling_info(forward_batch.sampling_info)
        if forward_batch.positions is not None:
            local.positions = self.slice_tensor(forward_batch.positions)
        if forward_batch.seq_lens is not None:
            local.seq_lens = self.slice_tensor(forward_batch.seq_lens)
        if forward_batch.return_logprob:
            if forward_batch.top_logprobs_nums is not None:
                local.top_logprobs_nums = self.slice_list(
                    forward_batch.top_logprobs_nums, 0
                )
            if forward_batch.token_ids_logprobs is not None:
                local.token_ids_logprobs = self.slice_list(
                    forward_batch.token_ids_logprobs
                )
        return local

    def all_to_all(self, shard_logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
        """``[T, vocab/tp]`` vocab shard -> this rank's ``[per_rank, vocab_size]`` rows."""
        width = shard_logits.shape[1]
        x = shard_logits
        pad = self.per_rank * self.group.world_size - self.total
        if pad:
            x = torch.cat([x, x[-1:].expand(pad, width)], dim=0)
        x = x.contiguous()
        out = torch.empty_like(x)
        # Flat views: all_to_all_single splits the leading dimension into equal chunks.
        self.group.all_to_all_single(out.view(-1), x.view(-1))
        # Source-major [world * per_rank, width] -> row-major [per_rank, world * width].
        world_size = self.group.world_size
        rows = out.view(world_size, self.per_rank, width).permute(1, 0, 2)
        logits = rows.reshape(self.per_rank, world_size * width)[:, :vocab_size]
        # Cast after the all-to-all so BF16/FP16 shards stay half-width on the wire.
        if logits.dtype != torch.float32:
            logits = logits.float()
        return logits

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """``[per_rank, ...]`` per rank -> ``[total, ...]``."""
        full = self.group.all_gather(local.contiguous(), dim=0)
        return full[: self.total]

    def gather_logprobs(
        self,
        logits_output: LogitsProcessorOutput,
        top_logprobs_nums: Optional[List[int]],
        token_ids_logprobs: Optional[List[Optional[List[int]]]],
    ) -> None:
        """Gather per-row logprob outputs back to the whole batch, in place.

        Whether to gather top-k or token-id logprobs comes from the batch-wide
        lists so every rank joins the collective even if its own rows asked for
        none.
        """
        device = logits_output.next_token_logprobs.device
        logits_output.next_token_logprobs = self.gather(
            logits_output.next_token_logprobs
        )
        top_ks = top_logprobs_nums or []
        token_id_lists = token_ids_logprobs or []

        def gather_ragged(
            parts: Optional[List], width: int, dtype: torch.dtype
        ) -> torch.Tensor:
            parts = parts if parts is not None else [()] * self.per_rank
            padded = torch.zeros(self.per_rank, width, dtype=dtype, device=device)
            for i, part in enumerate(parts):
                if len(part):
                    padded[i, : len(part)] = part
            return self.gather(padded)

        if any(k > 0 for k in top_ks):
            kmax = max(top_ks)
            val = gather_ragged(
                logits_output.next_token_top_logprobs_val, kmax, torch.float32
            )
            idx = gather_ragged(
                logits_output.next_token_top_logprobs_idx, kmax, torch.int64
            )
            logits_output.next_token_top_logprobs_val = [
                val[j, :k] for j, k in enumerate(top_ks)
            ]
            logits_output.next_token_top_logprobs_idx = [
                idx[j, :k] for j, k in enumerate(top_ks)
            ]
        if any(t is not None for t in token_id_lists):
            ids = [t if t is not None else [] for t in token_id_lists]
            lmax = max(len(t) for t in ids)
            val = gather_ragged(
                logits_output.next_token_token_ids_logprobs_val, lmax, torch.float32
            )
            logits_output.next_token_token_ids_logprobs_val = [
                val[j, : len(t)] if t else [] for j, t in enumerate(ids)
            ]
            logits_output.next_token_token_ids_logprobs_idx = ids


def all_to_all_logits(
    logits_output: Any,
    forward_batch: ForwardBatch,
    vocab_size: int,
) -> None:
    """Exchange vocab-sharded decode logits into this rank's rows, in place.

    Runs in ``ModelRunner.forward`` outside CUDA-graph replay so the row count
    matches ``forward_batch.batch_size``.
    """
    if not is_token_parallel_step(forward_batch):
        return
    shard = getattr(logits_output, "next_token_logits", None)
    if shard is None or shard.shape[0] == 0:
        return
    rows = TokenParallelRows.for_rank(shard.shape[0])
    logits_output.next_token_logits = rows.all_to_all(shard, vocab_size)
