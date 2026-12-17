"""Use the shared host verification path for standalone grammar drafts."""

import numpy as np

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.ngram_worker import NGRAMWorker


class GaaDWorker(NGRAMWorker):
    _uses_ngram_corpus = False

    def decode_only(self, batch: ScheduleBatch, *, pending_grammar: bool) -> bool:
        # A deferred mixed step must be sampled before a host planner can read
        # the matcher, even if the last text request has just left the batch.
        if pending_grammar:
            return True
        grammars = batch.sampling_info.grammars
        if grammars and all(g is not None for g in grammars):
            return False
        runner = getattr(self.model_runner, "decode_cuda_graph_runner", None)
        has_bucket = getattr(runner, "has_decode_bucket", None)
        return has_bucket is not None and has_bucket(len(batch.reqs)) is True

    def _stage_draft_tokens(self, batch, flat_tokens, dst):
        prev = batch.spec_info
        if not isinstance(prev, NgramVerifyInput) or prev.future_indices is None:
            return super()._stage_draft_tokens(batch, flat_tokens, dst)

        # Under overlap req.output_ids may lag. The relay is in current batch order.
        rows = dst.view(len(batch.reqs), -1)
        if rows.shape[1] > 1:
            super()._stage_draft_tokens(batch, flat_tokens, dst)
        accepted = prev.accept_tokens.view(-1, self.draft_token_num)
        last = prev.accept_lens.long().view(-1, 1) - 1
        rows[:, :1].copy_(accepted.gather(1, last))

    def _init_preallocated_tensors(self):
        super()._init_preallocated_tensors()
        # Only the row lengths vary across decode steps.
        self._rows = np.arange(self.draft_token_num)
        self._causal = np.tri(self.draft_token_num, k=-1, dtype=bool)

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch):
        if not batch.forward_mode.is_decode():
            return
        planned = self._prepare_draft_tokens(batch)
        tokens, mask = planned
        if mask is not None:
            return self._prepare_verify(batch, planned)

        # One token in the reserved root slot. No verify buffers or prefix masks.
        self.staged_tree_parts = None
        batch.input_ids = self.draft_tokens[: len(batch.reqs)]
        self._stage_draft_tokens(batch, tokens, batch.input_ids)
        batch.spec_info = None
        batch.out_cache_loc = batch.req_to_token_pool.req_to_token[
            batch.req_pool_indices, batch.seq_lens
        ].long()
        batch.seq_lens = batch.seq_lens + 1
        if batch.seq_lens_cpu is not None:
            batch.seq_lens_cpu = batch.seq_lens_cpu + 1
        batch.orig_seq_lens = batch.seq_lens.int()
        batch.seq_lens_sum = None

    def _prepare_draft_tokens(
        self, batch: ScheduleBatch
    ) -> tuple[np.ndarray, np.ndarray | None]:
        info = batch.sampling_info
        bs, width = len(batch.reqs), self.draft_token_num
        roots = np.fromiter(
            ((r.output_ids or r.origin_input_ids_unpadded)[-1] for r in batch.reqs),
            dtype=np.int64,
            count=bs,
        )
        if not info.facts.all_greedy or not info.grammars or batch.gaad_decode_only:
            return roots, None

        tokens = None
        for i, (req, grammar) in enumerate(zip(batch.reqs, info.grammars, strict=True)):
            if grammar is None:
                continue
            draft = grammar.plan_draft(
                target_vocab_size=info.vocab_size,
                max_draft_tokens=width - 1,
                remaining_tokens=req.sampling_params.max_new_tokens
                - len(req.output_ids),
            )
            if draft is None or not draft.tokens:
                continue
            if tokens is None:
                tokens = np.zeros((bs, width), dtype=np.int64)
                tokens[:, 0] = roots
                lengths = np.ones(bs, dtype=np.int32)
            lengths[i] = 1 + len(draft.tokens)
            tokens[i, 1 : lengths[i]] = draft.tokens

        if tokens is None:
            return roots, None

        # Padding sees only itself, so token zero cannot match a padded node.
        rows = self._rows
        mask = (rows[None, :, None] < lengths[:, None, None]) & self._causal
        mask[:, rows, rows] = True
        return tokens.ravel(), mask.ravel()
