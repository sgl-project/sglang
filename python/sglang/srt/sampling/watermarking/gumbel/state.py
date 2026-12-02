from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence

import torch

from ..config import MAX_WATERMARKED_CONTEXTS_PER_REQUEST, parse_watermark_key
from .algorithm import force_watermark_tokens, hash_contexts

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


class DraftWatermarkBuffers(NamedTuple):
    hist: torch.Tensor
    base_len: torch.Tensor
    win: torch.Tensor
    key: torch.Tensor
    key_b: torch.Tensor
    mix: torch.Tensor
    active: torch.Tensor
    prefix: torch.Tensor
    dtok: torch.Tensor
    temps: torch.Tensor
    dual_key: bool


class WatermarkState:
    def __init__(
        self,
        *,
        max_num_reqs: int,
        context_window: int,
        max_contexts_per_req: int,
        device: str,
        vocab_size: int = 0,
        key_b: Optional[str] = None,
        mixing_probability: float = 0.5,
        max_probability: float = 1.0,
    ) -> None:
        self.default_key_b = parse_watermark_key(key_b) if key_b is not None else None
        if not 0 < mixing_probability < 1:
            raise ValueError(
                "watermark mixing probability must be strictly between 0 and 1"
            )
        if not 0 < max_probability <= 1:
            raise ValueError(
                "watermark max probability must be greater than 0 and at most 1"
            )
        self.mixing_threshold = int(mixing_probability * (1 << 32))
        self.max_probability = max_probability
        self.context_window = context_window
        history_capacity = min(
            max_contexts_per_req, MAX_WATERMARKED_CONTEXTS_PER_REQUEST
        )
        self.token_ids = torch.zeros(
            (max_num_reqs, context_window), dtype=torch.int32, device=device
        )
        self.lengths = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.write_positions = torch.zeros(
            max_num_reqs, dtype=torch.int64, device=device
        )
        self.watermarked_context_hashes = torch.empty(
            (max_num_reqs, history_capacity), dtype=torch.int32, device=device
        )
        self.num_watermarked_contexts = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.context_history_positions = torch.arange(
            history_capacity, dtype=torch.int32, device=device
        )
        self.context_hash_buffer = torch.empty(
            max_num_reqs, dtype=torch.int64, device=device
        )
        self.context_length_buffer = torch.empty(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.eligible_buffer = torch.empty(
            max_num_reqs, dtype=torch.bool, device=device
        )
        self.key_b_buffer = torch.full(
            (max_num_reqs,),
            self.default_key_b if self.default_key_b is not None else 0,
            dtype=torch.int64,
            device=device,
        )
        self.mixing_threshold_buffer = torch.full(
            (max_num_reqs,),
            self.mixing_threshold,
            dtype=torch.int64,
            device=device,
        )
        self.partial_scores_buffer = torch.empty(0, dtype=torch.float32, device=device)
        self.partial_token_ids_buffer = torch.empty(0, dtype=torch.int32, device=device)
        self.output_token_ids_buffer = torch.empty(0, dtype=torch.int32, device=device)
        self.chain_masks: dict[int, torch.Tensor] = {}
        if vocab_size > 0 and self.token_ids.is_cuda:
            self._ensure_selection_buffers(max_num_reqs, vocab_size)

    def init_from_prompt(
        self,
        req_pool_indices: torch.Tensor,
        prompt_tail_ids: Optional[Sequence[Optional[Sequence[int]]]],
        context_hash_history: Optional[Sequence[Optional[Sequence[int]]]] = None,
    ) -> None:
        if prompt_tail_ids is None:
            return
        assert len(prompt_tail_ids) == req_pool_indices.shape[0]

        valid_positions = [
            index
            for index, token_ids in enumerate(prompt_tail_ids)
            if token_ids is not None
        ]
        if not valid_positions:
            return

        device = self.token_ids.device
        batch_positions = torch.tensor(
            valid_positions, dtype=torch.int64, device=device
        )
        pool_indices = req_pool_indices[batch_positions].to(torch.int64)
        tails = [list(prompt_tail_ids[index]) for index in valid_positions]
        lengths = torch.tensor(
            [len(token_ids) for token_ids in tails], dtype=torch.int32, device=device
        )
        padded = torch.tensor(
            [
                token_ids + [0] * (self.context_window - len(token_ids))
                for token_ids in tails
            ],
            dtype=torch.int32,
            device=device,
        )
        self.token_ids[pool_indices] = padded
        self.lengths[pool_indices] = lengths
        self.write_positions[pool_indices] = (
            lengths.to(torch.int64) % self.context_window
        )
        self.num_watermarked_contexts[pool_indices] = 0
        if context_hash_history is None:
            return
        assert len(context_hash_history) == req_pool_indices.shape[0]
        for batch_position, pool_index in zip(
            valid_positions, pool_indices.tolist(), strict=True
        ):
            history = context_hash_history[batch_position]
            if history is None:
                continue
            history = list(history)[: self.watermarked_context_hashes.shape[1]]
            if history:
                self.watermarked_context_hashes[pool_index, : len(history)] = (
                    torch.tensor(history, dtype=torch.int32, device=device)
                )
            self.num_watermarked_contexts[pool_index] = len(history)

    def contexts_tail(
        self,
        req_pool_indices: torch.Tensor,
        context_windows: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pool_indices = req_pool_indices.to(torch.int64)
        lengths = self.lengths[pool_indices]
        write_positions = self.write_positions[pool_indices]
        starts = torch.where(lengths == self.context_window, write_positions, 0)
        offsets = torch.arange(self.context_window, device=self.token_ids.device)
        gather_indices = (
            starts.view(-1, 1) + offsets.view(1, -1)
        ) % self.context_window
        contexts = self.token_ids[pool_indices].gather(1, gather_indices)
        if context_windows is None:
            return contexts, lengths

        context_lengths = torch.minimum(lengths, context_windows.to(torch.int32))
        source_starts = lengths - context_lengths
        output_positions = torch.arange(
            self.context_window, device=self.token_ids.device
        ).view(1, -1)
        suffix_indices = (source_starts.view(-1, 1) + output_positions).clamp(
            max=self.context_window - 1
        )
        contexts = contexts.gather(1, suffix_indices.to(torch.int64))
        contexts = torch.where(
            output_positions < context_lengths.view(-1, 1), contexts, 0
        )
        return contexts, context_lengths

    def _ensure_selection_buffers(
        self, batch_size: int, vocab_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.sampling.textseal_selector import (
            watermark_selector_num_splits,
        )

        num_splits = watermark_selector_num_splits(vocab_size)
        partial_size = batch_size * num_splits
        if self.partial_scores_buffer.numel() < partial_size:
            self.partial_scores_buffer = torch.empty(
                partial_size, dtype=torch.float32, device=self.token_ids.device
            )
            self.partial_token_ids_buffer = torch.empty(
                partial_size, dtype=torch.int32, device=self.token_ids.device
            )
        if self.output_token_ids_buffer.numel() < batch_size:
            self.output_token_ids_buffer = torch.empty(
                batch_size, dtype=torch.int32, device=self.token_ids.device
            )
        return (
            self.partial_scores_buffer[:partial_size],
            self.partial_token_ids_buffer[:partial_size],
            self.output_token_ids_buffer[:batch_size],
        )

    def _ensure_context_buffers(
        self, num_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.context_hash_buffer.numel() < num_rows:
            self.context_hash_buffer = torch.empty(
                num_rows, dtype=torch.int64, device=self.token_ids.device
            )
            self.context_length_buffer = torch.empty(
                num_rows, dtype=torch.int32, device=self.token_ids.device
            )
            self.eligible_buffer = torch.empty(
                num_rows, dtype=torch.bool, device=self.token_ids.device
            )
        return (
            self.context_hash_buffer[:num_rows],
            self.context_length_buffer[:num_rows],
            self.eligible_buffer[:num_rows],
        )

    def _dual_key_rows(
        self, req_pool_indices: torch.Tensor
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.default_key_b is None:
            return None, None
        pool_indices = req_pool_indices.to(torch.int64)
        return (
            self.key_b_buffer[pool_indices],
            self.mixing_threshold_buffer[pool_indices],
        )

    def _new_context_mask(
        self,
        req_pool_indices: torch.Tensor,
        context_hashes: torch.Tensor,
        eligible: torch.Tensor,
    ) -> torch.Tensor:
        pool_indices = req_pool_indices.to(torch.int64)
        counts = self.num_watermarked_contexts[pool_indices]
        repeated = (
            (
                self.watermarked_context_hashes[pool_indices]
                == context_hashes.to(torch.int32).view(-1, 1)
            )
            & (self.context_history_positions.view(1, -1) < counts.view(-1, 1))
        ).any(dim=1)
        return (
            eligible
            & repeated.logical_not()
            & (counts < self.watermarked_context_hashes.shape[1])
        )

    def _record_contexts(
        self,
        req_pool_indices: torch.Tensor,
        context_hashes: torch.Tensor,
        selected: torch.Tensor,
    ) -> None:
        rows = selected.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return
        pool_indices = req_pool_indices[rows].to(torch.int64)
        counts = self.num_watermarked_contexts[pool_indices]
        within_capacity = counts < self.watermarked_context_hashes.shape[1]
        rows = rows[within_capacity]
        pool_indices = pool_indices[within_capacity]
        counts = counts[within_capacity]
        if rows.numel() == 0:
            return
        self.watermarked_context_hashes[pool_indices, counts.to(torch.int64)] = (
            context_hashes[rows].to(torch.int32)
        )
        self.num_watermarked_contexts[pool_indices] = counts + 1

    def speculative_contexts(
        self,
        req_pool_indices: torch.Tensor,
        draft_tokens: torch.Tensor,
        custom_mask: torch.Tensor,
        positions: torch.Tensor,
        draft_token_num: int,
        full_mask: bool,
        context_windows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = req_pool_indices.shape[0]
        draft_tokens = (
            draft_tokens[: batch_size * draft_token_num]
            .view(batch_size, draft_token_num)
            .to(torch.int32)
        )
        positions = positions[: batch_size * draft_token_num].view(
            batch_size, draft_token_num
        )

        if full_mask:
            prefix_lengths = positions[:, 0].to(torch.int64)
            request_spans = draft_token_num * (prefix_lengths + draft_token_num)
            request_offsets = torch.cumsum(request_spans, dim=0) - request_spans
            rows = torch.arange(
                draft_token_num, dtype=torch.int64, device=positions.device
            ).view(1, -1, 1)
            columns = torch.arange(
                draft_token_num, dtype=torch.int64, device=positions.device
            ).view(1, 1, -1)
            tree_indices = (
                request_offsets.view(-1, 1, 1)
                + rows * (prefix_lengths.view(-1, 1, 1) + draft_token_num)
                + prefix_lengths.view(-1, 1, 1)
                + columns
            )
            tree_mask = custom_mask[tree_indices]
        else:
            tree_mask = custom_mask[: batch_size * draft_token_num**2].view(
                batch_size, draft_token_num, draft_token_num
            )

        base_contexts, base_lengths = self.contexts_tail(
            req_pool_indices, context_windows
        )
        base_contexts = base_contexts.unsqueeze(1).expand(-1, draft_token_num, -1)
        base_valid = (
            torch.arange(self.context_window, device=positions.device).view(1, 1, -1)
            < base_lengths.view(-1, 1, 1)
        ).expand(-1, draft_token_num, -1)
        ancestor_tokens = (
            draft_tokens[:, 1:].unsqueeze(1).expand(-1, draft_token_num, -1)
        )
        candidate_tokens = torch.cat((base_contexts, ancestor_tokens), dim=-1)
        candidate_valid = torch.cat((base_valid, tree_mask[:, :, 1:].bool()), dim=-1)
        ranks = candidate_valid.cumsum(dim=-1)
        total_lengths = candidate_valid.sum(dim=-1)
        context_lengths = torch.minimum(
            total_lengths,
            context_windows.view(-1, 1).expand(-1, draft_token_num),
        ).to(torch.int32)
        output_positions = torch.arange(
            self.context_window, device=positions.device
        ).view(1, 1, -1)
        desired_ranks = (
            (total_lengths - context_lengths.to(total_lengths.dtype)).unsqueeze(-1)
            + output_positions
            + 1
        )
        matches = candidate_valid.unsqueeze(-2) & (
            ranks.unsqueeze(-2) == desired_ranks.unsqueeze(-1)
        )
        gather_indices = matches.to(torch.int32).argmax(dim=-1)
        contexts = candidate_tokens.gather(dim=-1, index=gather_indices)
        contexts = torch.where(
            output_positions < context_lengths.unsqueeze(-1), contexts, 0
        )
        return contexts.flatten(0, 1), context_lengths.flatten()

    def force_speculative(
        self,
        logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
        contexts: torch.Tensor,
        context_lengths: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        draft_token_num: int,
        keys: torch.Tensor,
        watermark_enabled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context_hashes = hash_contexts(contexts, context_lengths)
        expanded_req_pool_indices = req_pool_indices.repeat_interleave(draft_token_num)
        keys = keys.repeat_interleave(draft_token_num)
        keys_b, mixing_thresholds = self._dual_key_rows(expanded_req_pool_indices)
        watermark_enabled = watermark_enabled.repeat_interleave(draft_token_num)
        top_ks = sampling_info.top_ks.repeat_interleave(draft_token_num, dim=0)
        eligible = (
            watermark_enabled & (top_ks <= 1).logical_not() & (context_lengths > 0)
        )
        selected = self._new_context_mask(
            expanded_req_pool_indices, context_hashes, eligible
        )
        context_hash_matrix = context_hashes.view(-1, draft_token_num)
        prior_rows = torch.tril(
            torch.ones(
                (draft_token_num, draft_token_num),
                dtype=torch.bool,
                device=logits.device,
            ),
            diagonal=-1,
        )
        repeated_in_tree = (
            (context_hash_matrix.unsqueeze(2) == context_hash_matrix.unsqueeze(1))
            & prior_rows.view(1, draft_token_num, draft_token_num)
        ).any(dim=2)
        selected &= repeated_in_tree.flatten().logical_not()
        partial_scores, partial_token_ids, output_token_ids = (
            self._ensure_selection_buffers(logits.shape[0], logits.shape[1])
        )
        selected = force_watermark_tokens(
            logits=logits,
            context_hashes=context_hashes,
            eligible=selected,
            temperatures=sampling_info.temperatures.repeat_interleave(
                draft_token_num, dim=0
            ),
            top_ks=top_ks,
            top_ps=sampling_info.top_ps.repeat_interleave(draft_token_num, dim=0),
            min_ps=sampling_info.min_ps.repeat_interleave(draft_token_num, dim=0),
            keys=keys,
            keys_b=keys_b,
            mixing_thresholds=mixing_thresholds,
            max_top_k=sampling_info.facts.max_top_k,
            partial_scores=partial_scores,
            partial_token_ids=partial_token_ids,
            output_token_ids=output_token_ids,
            max_probability=self.max_probability,
        )
        return context_hashes, selected

    def alloc_draft_buffers(
        self, max_bs: int, *, max_steps: int = 16
    ) -> DraftWatermarkBuffers:
        device = self.token_ids.device
        width = max(1, int(max_steps))
        return DraftWatermarkBuffers(
            hist=torch.zeros(
                (max_bs, self.context_window), dtype=torch.int32, device=device
            ),
            base_len=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            win=torch.ones((max_bs,), dtype=torch.int32, device=device),
            key=torch.zeros((max_bs,), dtype=torch.int64, device=device),
            key_b=torch.zeros((max_bs,), dtype=torch.int64, device=device),
            mix=torch.zeros((max_bs,), dtype=torch.int64, device=device),
            active=torch.zeros((max_bs,), dtype=torch.uint8, device=device),
            prefix=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            dtok=torch.zeros((max_bs, width), dtype=torch.int64, device=device),
            temps=torch.ones((max_bs,), dtype=torch.float32, device=device),
            dual_key=self.default_key_b is not None,
        )

    def stage_draft_buffers(
        self,
        buffers: DraftWatermarkBuffers,
        req_pool_indices: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        keys: torch.Tensor,
        context_windows: torch.Tensor,
        watermark_enabled: torch.Tensor,
    ) -> None:
        from sglang.kernels.ops.sampling.textseal_selector import (
            stage_draft_watermark_triton,
        )

        bs = req_pool_indices.shape[0]
        keys_b, mixing_thresholds = self._dual_key_rows(req_pool_indices)
        stage_draft_watermark_triton(
            self.token_ids,
            self.lengths,
            self.write_positions,
            self.num_watermarked_contexts,
            req_pool_indices,
            context_windows,
            watermark_enabled,
            sampling_info.top_ks,
            keys,
            keys_b,
            mixing_thresholds,
            buffers.hist,
            buffers.base_len,
            buffers.win,
            buffers.key,
            buffers.key_b,
            buffers.mix,
            buffers.active,
            self.watermarked_context_hashes.shape[1],
        )
        torch.clamp(
            sampling_info.temperatures.reshape(-1)[:bs].to(torch.float32),
            min=1e-5,
            out=buffers.temps[:bs],
        )

    def _ensure_pivot_buffers(
        self, num_rows: int, vocab_size: int
    ) -> dict[str, torch.Tensor]:
        from sglang.kernels.ops.sampling.textseal_selector import (
            watermark_selector_num_splits,
        )

        p_sz = num_rows * watermark_selector_num_splits(vocab_size)
        bufs = getattr(self, "_pivot_buffers", None)
        if (
            bufs is None
            or bufs["split_max"].numel() < p_sz
            or bufs["tau_u_buf"].numel() < num_rows
        ):
            dev = self.token_ids.device
            bufs = {
                "split_max": torch.empty((p_sz,), dtype=torch.float32, device=dev),
                "split_max_u": torch.empty((p_sz,), dtype=torch.int32, device=dev),
                "split_sum_exp": torch.empty((p_sz,), dtype=torch.float32, device=dev),
                "tau_u_buf": torch.empty((num_rows,), dtype=torch.int32, device=dev),
                "max_tie_buf": torch.empty((num_rows,), dtype=torch.int32, device=dev),
                "row_max_buf": torch.empty(
                    (num_rows,), dtype=torch.float32, device=dev
                ),
                "active_out": torch.empty((num_rows,), dtype=torch.bool, device=dev),
            }
            self._pivot_buffers = bufs
        return bufs

    def _can_use_unsorted_triton(
        self, logits: torch.Tensor, sampling_info: SamplingBatchInfo
    ) -> bool:
        facts = sampling_info.facts
        return (
            logits.is_cuda
            and self.max_probability >= 1.0
            and facts.max_top_k is None
            and not facts.need_top_k
            and not facts.need_top_p
            and not facts.need_min_p
        )

    def force_speculative_from_tree(
        self,
        logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
        draft_tokens: torch.Tensor,
        custom_mask: torch.Tensor,
        positions: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        draft_token_num: int,
        full_mask: bool,
        keys: torch.Tensor,
        context_windows: torch.Tensor,
        watermark_enabled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.sampling.textseal_selector import (
            can_use_finite_topk_watermark,
            force_speculative_watermark_tokens_triton,
            force_watermark_tokens_pivot_triton,
            force_watermark_tokens_unsorted_triton,
            prepare_speculative_watermark_contexts_triton,
        )

        finite_top_k = can_use_finite_topk_watermark(
            sampling_info.facts.max_top_k, logits.shape[1]
        )
        if not finite_top_k and not logits.is_cuda:
            contexts, context_lengths = self.speculative_contexts(
                req_pool_indices=req_pool_indices,
                draft_tokens=draft_tokens,
                custom_mask=custom_mask,
                positions=positions,
                draft_token_num=draft_token_num,
                full_mask=full_mask,
                context_windows=context_windows,
            )
            return self.force_speculative(
                logits=logits,
                req_pool_indices=req_pool_indices,
                contexts=contexts,
                context_lengths=context_lengths,
                sampling_info=sampling_info,
                draft_token_num=draft_token_num,
                keys=keys,
                watermark_enabled=watermark_enabled,
            )

        num_rows = req_pool_indices.shape[0] * draft_token_num
        context_hashes, context_lengths, eligible = self._ensure_context_buffers(
            num_rows
        )
        prepare_speculative_watermark_contexts_triton(
            self.token_ids,
            self.lengths,
            self.write_positions,
            self.watermarked_context_hashes,
            self.num_watermarked_contexts,
            req_pool_indices,
            draft_tokens,
            custom_mask,
            positions,
            context_windows,
            watermark_enabled,
            sampling_info.top_ks,
            context_hashes,
            context_lengths,
            eligible,
            draft_token_num,
            full_mask,
        )
        if not finite_top_k:
            keys_b, mixing_thresholds = self._dual_key_rows(req_pool_indices)
            partial_scores, partial_token_ids, output_token_ids = (
                self._ensure_selection_buffers(num_rows, logits.shape[1])
            )
            if self._can_use_unsorted_triton(logits, sampling_info):
                selected_tokens = force_watermark_tokens_unsorted_triton(
                    logits=logits,
                    context_hashes=context_hashes,
                    eligible=eligible,
                    temperatures=sampling_info.temperatures,
                    keys=keys,
                    keys_b=keys_b,
                    mixing_thresholds=mixing_thresholds,
                    rows_per_config=draft_token_num,
                    partial_scores=partial_scores,
                    partial_token_ids=partial_token_ids,
                    output_token_ids=output_token_ids,
                )
                return context_hashes, eligible & (selected_tokens >= 0)
            selected_tokens = force_watermark_tokens_pivot_triton(
                logits=logits,
                context_hashes=context_hashes,
                eligible=eligible,
                temperatures=sampling_info.temperatures,
                keys=keys,
                keys_b=keys_b,
                mixing_thresholds=mixing_thresholds,
                top_ks=sampling_info.top_ks,
                top_ps=sampling_info.top_ps,
                min_ps=sampling_info.min_ps,
                max_probability=self.max_probability,
                rows_per_config=draft_token_num,
                partial_scores=partial_scores,
                partial_token_ids=partial_token_ids,
                output_token_ids=output_token_ids,
                **self._ensure_pivot_buffers(num_rows, logits.shape[1]),
            )
            return context_hashes, eligible & (selected_tokens >= 0)
        keys_b, mixing_thresholds = self._dual_key_rows(req_pool_indices)
        _, _, output_token_ids = self._ensure_selection_buffers(
            num_rows, logits.shape[1]
        )
        selected_tokens = force_speculative_watermark_tokens_triton(
            logits=logits,
            context_hashes=context_hashes,
            eligible=eligible,
            temperatures=sampling_info.temperatures,
            top_ks=sampling_info.top_ks,
            top_ps=sampling_info.top_ps,
            min_ps=sampling_info.min_ps,
            keys=keys,
            keys_b=keys_b,
            mixing_thresholds=mixing_thresholds,
            draft_token_num=draft_token_num,
            max_top_k=sampling_info.facts.max_top_k,
            output_token_ids=output_token_ids,
            max_probability=self.max_probability,
        )
        return context_hashes, eligible & (selected_tokens >= 0)

    def record_speculative(
        self,
        req_pool_indices: torch.Tensor,
        context_hashes: torch.Tensor,
        selected: torch.Tensor,
        accept_index: torch.Tensor,
        accept_lens: torch.Tensor,
    ) -> None:
        if self.token_ids.is_cuda:
            from sglang.kernels.ops.sampling.textseal_selector import (
                record_speculative_watermark_contexts_triton,
            )

            record_speculative_watermark_contexts_triton(
                self.watermarked_context_hashes,
                self.num_watermarked_contexts,
                req_pool_indices,
                context_hashes,
                selected,
                accept_index,
                accept_lens,
            )
            return
        for position in range(accept_index.shape[1]):
            valid = position < accept_lens
            rows = accept_index[:, position].clamp(min=0).to(torch.int64)
            self._record_contexts(
                req_pool_indices,
                context_hashes[rows],
                valid & selected[rows],
            )

    def append_speculative(
        self,
        req_pool_indices: torch.Tensor,
        accept_tokens: torch.Tensor,
        accept_lens: torch.Tensor,
    ) -> None:
        if self.token_ids.is_cuda:
            from sglang.kernels.ops.sampling.textseal_selector import (
                append_speculative_watermark_tokens_triton,
            )

            append_speculative_watermark_tokens_triton(
                self.token_ids,
                self.lengths,
                self.write_positions,
                req_pool_indices,
                accept_tokens,
                accept_lens,
            )
            return
        for position in range(accept_tokens.shape[1]):
            valid = position < accept_lens
            self.append(req_pool_indices[valid], accept_tokens[valid, position])

    def chain_mask(self, chain_length: int) -> torch.Tensor:
        mask = self.chain_masks.get(chain_length)
        if mask is None:
            mask = (
                torch.ones(
                    (chain_length, chain_length),
                    dtype=torch.bool,
                    device=self.token_ids.device,
                )
                .tril()
                .expand(self.token_ids.shape[0], -1, -1)
                .contiguous()
            )
            self.chain_masks[chain_length] = mask
        return mask

    def force(
        self,
        logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        keys: torch.Tensor,
        context_windows: torch.Tensor,
        watermark_enabled: torch.Tensor,
    ) -> None:
        max_top_k = sampling_info.facts.max_top_k
        if max_top_k == 1:
            return
        partial_scores, partial_token_ids, output_token_ids = (
            self._ensure_selection_buffers(logits.shape[0], logits.shape[1])
        )
        keys_b, mixing_thresholds = self._dual_key_rows(req_pool_indices)
        if logits.is_cuda:
            from sglang.kernels.ops.sampling.textseal_selector import (
                can_use_finite_topk_watermark,
                force_watermark_tokens_pivot_triton,
                force_watermark_tokens_unsorted_triton,
                force_watermark_tokens_with_state_triton,
                prepare_watermark_contexts_triton,
                record_watermark_contexts_triton,
            )

            batch_size = req_pool_indices.shape[0]
            context_hashes = self.context_hash_buffer[:batch_size]
            eligible = self.eligible_buffer[:batch_size]
            if can_use_finite_topk_watermark(max_top_k, logits.shape[1]):
                force_watermark_tokens_with_state_triton(
                    logits,
                    self.token_ids,
                    self.lengths,
                    self.write_positions,
                    self.watermarked_context_hashes,
                    self.num_watermarked_contexts,
                    req_pool_indices,
                    context_windows,
                    watermark_enabled,
                    sampling_info.temperatures,
                    sampling_info.top_ks,
                    sampling_info.top_ps,
                    sampling_info.min_ps,
                    keys,
                    keys_b,
                    mixing_thresholds,
                    context_hashes,
                    eligible,
                    output_token_ids,
                    max_top_k,
                    self.max_probability,
                )
                return
            use_unsorted = self._can_use_unsorted_triton(logits, sampling_info)
            prepare_watermark_contexts_triton(
                self.token_ids,
                self.lengths,
                self.write_positions,
                self.watermarked_context_hashes,
                self.num_watermarked_contexts,
                req_pool_indices,
                context_windows,
                watermark_enabled,
                sampling_info.top_ks,
                context_hashes,
                eligible,
                record_context=False,
            )
            if use_unsorted:
                selected_tokens = force_watermark_tokens_unsorted_triton(
                    logits=logits,
                    context_hashes=context_hashes,
                    eligible=eligible,
                    temperatures=sampling_info.temperatures,
                    keys=keys,
                    keys_b=keys_b,
                    mixing_thresholds=mixing_thresholds,
                    rows_per_config=1,
                    partial_scores=partial_scores,
                    partial_token_ids=partial_token_ids,
                    output_token_ids=output_token_ids,
                )
            else:
                selected_tokens = force_watermark_tokens_pivot_triton(
                    logits=logits,
                    context_hashes=context_hashes,
                    eligible=eligible,
                    temperatures=sampling_info.temperatures,
                    keys=keys,
                    keys_b=keys_b,
                    mixing_thresholds=mixing_thresholds,
                    top_ks=sampling_info.top_ks,
                    top_ps=sampling_info.top_ps,
                    min_ps=sampling_info.min_ps,
                    max_probability=self.max_probability,
                    rows_per_config=1,
                    partial_scores=partial_scores,
                    partial_token_ids=partial_token_ids,
                    output_token_ids=output_token_ids,
                    **self._ensure_pivot_buffers(logits.shape[0], logits.shape[1]),
                )
            record_watermark_contexts_triton(
                self.watermarked_context_hashes,
                self.num_watermarked_contexts,
                req_pool_indices,
                context_hashes,
                eligible & (selected_tokens >= 0),
            )
            return
        else:
            contexts, context_lengths = self.contexts_tail(
                req_pool_indices, context_windows
            )
            context_hashes = hash_contexts(contexts, context_lengths)
            eligible = self._new_context_mask(
                req_pool_indices,
                context_hashes,
                watermark_enabled
                & (sampling_info.top_ks <= 1).logical_not()
                & (context_lengths > 0),
            )
        selected = force_watermark_tokens(
            logits=logits,
            context_hashes=context_hashes,
            eligible=eligible,
            temperatures=sampling_info.temperatures,
            top_ks=sampling_info.top_ks,
            top_ps=sampling_info.top_ps,
            min_ps=sampling_info.min_ps,
            keys=keys,
            keys_b=keys_b,
            mixing_thresholds=mixing_thresholds,
            max_top_k=max_top_k,
            partial_scores=partial_scores,
            partial_token_ids=partial_token_ids,
            output_token_ids=output_token_ids,
            max_probability=self.max_probability,
        )
        self._record_contexts(req_pool_indices, context_hashes, selected)

    def append(
        self,
        req_pool_indices: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> None:
        if self.token_ids.is_cuda:
            from sglang.kernels.ops.sampling.textseal_selector import (
                append_watermark_tokens_triton,
            )

            append_watermark_tokens_triton(
                self.token_ids,
                self.lengths,
                self.write_positions,
                req_pool_indices,
                token_ids,
            )
            return

        pool_indices = req_pool_indices.to(torch.int64)
        write_positions = self.write_positions[pool_indices]
        self.token_ids[pool_indices, write_positions] = token_ids.to(torch.int32)
        self.write_positions[pool_indices] = (write_positions + 1) % self.context_window
        self.lengths[pool_indices] = torch.clamp(
            self.lengths[pool_indices] + 1, max=self.context_window
        )
