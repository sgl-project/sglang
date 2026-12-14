"""Standalone XGrammar drafts for target verification."""

from copy import copy
from functools import cached_property

import numpy as np
import torch

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.gaad_planner import plan_grammar_draft
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.ngram_worker import NGRAMWorker

# Bound the rectangular verification work when some rows have no draft.
# This is a token budget for dense Triton batches, including their roots.
_MIXED_VERIFY_TOKEN_BUDGET = 128


def _pack_chains(mask: np.ndarray, bs: int, width: int):
    """Pack live prefixes into a smaller graph bucket without moving KV slots."""
    # Only reachable nodes see the root. Keep enough *existing* unreachable
    # suffix slots to round the total up to an integer graph width.
    lengths = mask.reshape(bs, width, width)[:, :, 0].sum(axis=1)
    total = int(lengths.sum())
    bucket = max(2, (total + bs - 1) // bs)
    if bucket >= width:
        return None
    slack = bs * bucket - total
    if slack:
        free = width - lengths
        lengths += np.clip(slack - (free.cumsum() - free), 0, free)
    offsets = np.empty(bs + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    live = np.arange(width) < lengths[:, None]
    gather = np.flatnonzero(live)
    # The sampler only follows real tree edges. Map discarded padding to
    # the same row's root, never to a different request.
    restore = np.broadcast_to(offsets[:-1, None], live.shape).copy()
    restore[live] = np.arange(gather.size)
    return bucket, gather, restore.ravel(), offsets


class GaaDWorker(NGRAMWorker):
    """Build one chain per request from its committed XGrammar state."""

    # Reuse the host verify path without creating or updating an NGRAM trie.
    _uses_ngram_corpus = False

    @property
    def uses_causal_verify(self) -> bool:
        # Match the mask mode captured by the eligible dense Triton runner.
        # Each real draft is a contiguous prefix. Padding has no parent and
        # cannot affect an earlier token or enter the accepted path.
        runner = getattr(self.model_runner, "decode_cuda_graph_runner", None)
        return getattr(runner, "gaad_causal_verify", False) is True

    @cached_property
    def _cuda_dynamic_width(self) -> bool:
        # A width without a captured graph runs eagerly. Both attention
        # paths must accept the per-forward query width.
        runner = self.model_runner
        backend = runner.decode_attention_backend_str
        return (
            backend in ("flashinfer", "triton", "fa3", "fa4", "torch_native")
            and runner.prefill_attention_backend_str == backend
            and not runner.use_mla_backend
            and not runner.is_hybrid_swa
            and not runner.model_config.is_encoder_decoder
            and mambaish_config(runner.model_config) is None
            and get_parallel().tp_size == 1
        )

    @staticmethod
    def _host_tree_links(mask, bs, width):
        reachable = mask.reshape(bs, width, width)[:, 1:, 0]
        child = np.full((bs, width), -1, dtype=np.int64)
        child[:, :-1] = np.where(reachable, np.arange(1, width), -1)
        return torch.from_numpy(child), torch.from_numpy(np.full_like(child, -1))

    def _can_pack(self, batch, width):
        return (
            2 < width <= 8
            and not batch.return_logprob
            and not batch.return_hidden_states
            and not self.model_runner.model_config.is_multimodal
        )

    def _forward_verify(self, batch, pp_proxy_tensors):
        # Compact only the target forward. The original tree, accept indices
        # and scheduler relay retain their logical per-request stride.
        info = batch.spec_info
        width = info.draft_token_num
        grammars = batch.sampling_info.grammars
        if (
            not self.uses_causal_verify
            or not grammars
            or not any(g is None for g in grammars)
            or not self._can_pack(batch, width)
        ):
            return super()._forward_verify(batch, pp_proxy_tensors)

        bs = len(batch.reqs)
        plan = _pack_chains(self.staged_tree_parts[0], bs, width)
        if plan is None:
            return super()._forward_verify(batch, pp_proxy_tensors)
        bucket, gather, restore, offsets = plan
        indices = torch.from_numpy(np.concatenate((gather, restore, offsets))).to(
            batch.input_ids.device, non_blocking=True
        )
        take, undo, ptr = indices.split((gather.size, restore.size, offsets.size))
        packed = copy(batch)
        spec = packed.spec_info = copy(info)
        spec.gaad_query_offsets = ptr
        spec.draft_token_num = spec.num_tokens_per_req = bucket
        spec.num_tokens_for_logprob_per_req = bucket
        spec.positions = info.positions.index_select(0, take)
        packed.input_ids = spec.draft_token = batch.input_ids.index_select(0, take)
        packed.out_cache_loc = batch.out_cache_loc.index_select(0, take)
        result = super()._forward_verify(packed, pp_proxy_tensors)
        output = result.logits_output
        output.next_token_logits = output.next_token_logits.index_select(0, undo)
        return result

    def _stage_draft_tokens(self, batch, flat_tokens, dst):
        prev = batch.spec_info
        if not isinstance(prev, NgramVerifyInput) or prev.future_indices is None:
            super()._stage_draft_tokens(batch, flat_tokens, dst)
            return

        # Under overlap, req.output_ids can lag a launch. The relay is
        # already gathered in current request order and keeps a fixed stride
        # even after a short verification. Never read counts back to the CPU.
        bs = len(batch.reqs)
        rows = dst.view(bs, -1)
        if rows.shape[1] > 1:
            super()._stage_draft_tokens(batch, flat_tokens, dst)
        last = prev.accept_lens.long().view(bs, 1) - 1
        roots = prev.accept_tokens.view(bs, self.draft_token_num).gather(1, last)
        rows[:, :1].copy_(roots)

    def _prepare_draft_tokens(
        self, batch: ScheduleBatch
    ) -> tuple[np.ndarray, np.ndarray | None]:
        # The scheduler retires grammar batches before planning the next
        # launch. Unconstrained rows need only the relayed root.
        info = batch.sampling_info
        bs, width = len(batch.reqs), self.draft_token_num
        variable = torch.device(self.device).type == "cpu" or (
            self._cuda_dynamic_width
            and batch.hisparse_coordinator is None
            and batch.beam_tail is None
        )
        # A CPU forward pays for every padded position. Keep that path
        # narrow. On CUDA an unconstrained row gets a root and no children
        # while the same forward verifies the other requests' grammar jumps.
        if variable and info.grammars and any(g is None for g in info.grammars):
            if torch.device(self.device).type == "cpu":
                width = 1
            elif self.uses_causal_verify:
                # The short graphs cover up to 32 requests. Inside this grid
                # packing can remove padding without shortening useful chains.
                if bs > 32 or not self._can_pack(batch, width):
                    width = min(width, max(1, _MIXED_VERIFY_TOKEN_BUDGET // bs))
        if variable and (width == 1 or not info.facts.all_greedy or not info.grammars):
            roots = np.fromiter(
                ((r.output_ids or r.origin_input_ids_unpadded)[-1] for r in batch.reqs),
                dtype=np.int64,
                count=bs,
            )
            return roots, None

        tokens = np.zeros((bs, width), dtype=np.int64)
        lengths = np.ones(bs, dtype=np.int32)
        for i, req in enumerate(batch.reqs):
            tokens[i, 0] = (req.output_ids or req.origin_input_ids_unpadded)[-1]
            if not info.facts.all_greedy or not info.grammars:
                continue

            grammar = info.grammars[i]
            if isinstance(grammar, ReasonerGrammarObject):
                if not grammar._is_generation():
                    continue
                grammar = grammar.grammar
            if not isinstance(grammar, XGrammarGrammar) or grammar.finished:
                continue

            draft = plan_grammar_draft(
                matcher=grammar.matcher,
                vocab_size=info.vocab_size,
                max_draft_tokens=width - 1,
                remaining_tokens=req.sampling_params.max_new_tokens
                - len(req.output_ids),
            )
            lengths[i] += len(draft.token_ids)
            tokens[i, 1 : lengths[i]] = draft.token_ids

        if variable:
            width = int(lengths.max())
            if width == 1:
                return tokens[:, 0].copy(), None
            tokens = tokens[:, :width]

        # Padding has no parent. A real target prediction of token zero must
        # never match padding, even in a mixed constrained/unconstrained batch.
        rows = np.arange(width)
        mask = (rows[None, :, None] < lengths[:, None, None]) & (
            rows[None, :, None] > rows[None, None, :]
        )
        mask[:, rows, rows] = True
        return tokens.ravel(), mask.ravel()
