from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch

from ..config import MAX_WATERMARKED_CONTEXTS_PER_REQUEST, parse_watermark_key
from .algorithm import force_watermark_tokens, hash_contexts

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

# Pads a request's sorted prompt-context row; `num_prompt_contexts` marks where the
# real entries end, so a real hash equal to the pad is still found.
_PROMPT_CONTEXT_PAD = torch.iinfo(torch.int32).max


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
        prompt_history: int = 0,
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
        # Per request, the sorted 32-bit hashes of the contexts that precede the
        # last `prompt_history` prompt tokens; None leaves the watermark as
        # it was, with no prompt lookup and no memory.
        self.prompt_context_hashes: Optional[torch.Tensor] = None
        self.num_prompt_contexts: Optional[torch.Tensor] = None
        if prompt_history > 0:
            self.prompt_context_hashes = torch.full(
                (max_num_reqs, prompt_history),
                _PROMPT_CONTEXT_PAD,
                dtype=torch.int32,
                device=device,
            )
            self.num_prompt_contexts = torch.zeros(
                max_num_reqs, dtype=torch.int32, device=device
            )
        if vocab_size > 0 and self.token_ids.is_cuda:
            self._ensure_selection_buffers(max_num_reqs, vocab_size)

    def init_from_prompt(
        self,
        req_pool_indices: torch.Tensor,
        prompt_tail_ids: Optional[Sequence[Optional[Sequence[int]]]],
        context_hash_history: Optional[Sequence[Optional[Sequence[int]]]] = None,
        prompt_context_ids: Optional[Sequence[Optional[Sequence[int]]]] = None,
        prompt_context_windows: Optional[Sequence[Optional[int]]] = None,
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
        if self.prompt_context_hashes is not None:
            self._seed_prompt_contexts(
                valid_positions,
                pool_indices,
                prompt_context_ids,
                prompt_context_windows,
            )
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

    def _seed_prompt_contexts(
        self,
        valid_positions: Sequence[int],
        pool_indices: torch.Tensor,
        prompt_context_ids: Optional[Sequence[Optional[Sequence[int]]]],
        prompt_context_windows: Optional[Sequence[Optional[int]]],
    ) -> None:
        """Store, per seeded request, the contexts that precede the prompt tokens
        in `prompt_context_ids` (the prompt's last tokens, with the context window
        of tokens before them). The prompt's final context is left out: it precedes
        the first generated token, not a prompt token. A request without ids keeps
        an empty set."""
        device = self.token_ids.device
        table = self.prompt_context_hashes
        width = table.shape[1]
        pool_list = pool_indices.tolist()
        table[pool_indices] = _PROMPT_CONTEXT_PAD
        self.num_prompt_contexts[pool_indices] = 0
        if prompt_context_ids is None or prompt_context_windows is None:
            return
        for batch_position, pool_index in zip(valid_positions, pool_list, strict=True):
            token_ids = prompt_context_ids[batch_position]
            window = prompt_context_windows[batch_position]
            if token_ids is None or window is None or len(token_ids) <= window:
                continue
            tokens = torch.tensor(token_ids, dtype=torch.int64, device=device)
            windows = tokens.unfold(0, window, 1)[:-1][-width:]
            hashes = hash_contexts(
                windows,
                torch.full(
                    (windows.shape[0],), window, dtype=torch.int32, device=device
                ),
            )
            hashes = hashes.to(torch.int32).sort().values
            table[pool_index, : hashes.numel()] = hashes
            self.num_prompt_contexts[pool_index] = hashes.numel()

    def _without_prompt_contexts(
        self,
        req_pool_indices: torch.Tensor,
        context_hashes: torch.Tensor,
        eligible: torch.Tensor,
        rows_per_request: int = 1,
    ) -> torch.Tensor:
        """`eligible` minus the rows whose context also precedes a prompt token.

        `context_hashes` and `eligible` hold `rows_per_request` consecutive rows for
        each request in `req_pool_indices`. The result is `eligible` itself when
        prompt contexts are off."""
        if self.prompt_context_hashes is None:
            return eligible
        pool_indices = req_pool_indices.to(torch.int64)
        sorted_hashes = self.prompt_context_hashes[pool_indices]
        counts = self.num_prompt_contexts[pool_indices].view(-1, 1)
        queries = context_hashes.to(torch.int32).reshape(-1, rows_per_request)
        found = torch.searchsorted(sorted_hashes, queries)
        in_prompt = (found < counts) & (
            sorted_hashes.gather(1, found.clamp(max=sorted_hashes.shape[1] - 1))
            == queries
        )
        return eligible & in_prompt.reshape(-1).logical_not()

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
        selected = self._without_prompt_contexts(
            req_pool_indices, context_hashes, selected, draft_token_num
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
            prepare_speculative_watermark_contexts_triton,
        )

        # The fused kernels decide eligibility inside, so they cannot skip prompt
        # contexts; with them on, take the unfused path.
        if self.prompt_context_hashes is not None or not can_use_finite_topk_watermark(
            sampling_info.facts.max_top_k, logits.shape[1]
        ):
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
                force_watermark_tokens_with_state_triton,
                prepare_watermark_contexts_triton,
            )

            batch_size = req_pool_indices.shape[0]
            context_hashes = self.context_hash_buffer[:batch_size]
            eligible = self.eligible_buffer[:batch_size]
            # The fused kernel decides eligibility inside, so it cannot skip prompt
            # contexts; with them on, a finite top-k takes the unfused path below.
            if self.prompt_context_hashes is None and can_use_finite_topk_watermark(
                max_top_k, logits.shape[1]
            ):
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
            eligible = self._without_prompt_contexts(
                req_pool_indices, context_hashes, eligible
            )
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
            eligible = self._without_prompt_contexts(
                req_pool_indices, context_hashes, eligible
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
