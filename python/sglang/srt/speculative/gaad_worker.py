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
            super()._stage_draft_tokens(batch, flat_tokens, dst)
            return

        # Under overlap req.output_ids may lag. The relay is in current batch order.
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
        rows = np.arange(width)
        mask = (rows[None, :, None] < lengths[:, None, None]) & np.tri(
            width, k=-1, dtype=bool
        )
        mask[:, rows, rows] = True
        return tokens.ravel(), mask.ravel()
