"""The stage order of one sampling step, written once for decode and for every
speculative target verify:

    penalty -> grammar mask -> logit_bias -> watermark -> custom logit processor
    -> sanitize -> sampler or accept core -> commit

Two entries run it:

- decode: `SamplingPipeline.sample`, which binds, applies, samples, and commits
  in one call;
- verify: `SamplingPipeline.plan_verify` returns a `VerifyStep` before the
  target forward launches; its facts pick the verify's fast paths. After the
  launch EAGLE, NGRAM, and DFlash make one call, `VerifyStep.run`, which takes
  the worker's accept core as a function; DSpark calls `build_row_inputs`, the
  stages (`VerifyStep.adjust`), its accept core, the first-row restriction
  (`restrict_chain_accept_to_first_row`), and `commit`.

Each stage reads its step state from `SamplingBatchInfo`, which the scheduler
builds at each launch (`set_step_state`). A verify differs only in what each
stage gets: several rows per request, the penalty along the draft tree or
chain, a grammar mask built over the draft tree, and custom logit processors
that read each row's draft prefix. Penalty and watermark keep
per-request state, so each commits the sampled tokens or the verify's
`VerifyAccept`. A `SamplingObserver` sees the decode logits between the penalty
and the grammar mask.

Each entry probes the model's logits for NaN before the stages, where no mask
can hide a NaN yet: decode in `SamplingPipeline.sample`, verify (a vocab shard
included) in `VerifyStep.build_row_inputs`; `VerifyStep.run` also probes them for
inf. The sanitize, which heals NaN and inf only under SGLANG_SANITIZE_NAN_LOGITS,
ends the stages on every path; in that mode the `sanitize` fact turns off the
fast paths that skip the stages.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple, TypeVar

import msgspec
import torch

from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.sampling.custom_logit_processor import (
    apply_custom_logit_processor,
    first_row_only_indices,
)
from sglang.srt.sampling.grammar_mask import apply_grammar_mask
from sglang.srt.sampling.logit_bias import apply_logit_bias
from sglang.srt.sampling.verify_accept import ChainAccept, VerifyAccept
from sglang.srt.utils.async_probe import (
    maybe_detect_inf,
    maybe_detect_nan,
    sanitize_nan_logits,
)

if TYPE_CHECKING:
    from sglang.srt.constrained.base_grammar_backend import GrammarMask
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.sampling.sampling_batch_info import (
        SamplingBatchInfo,
        SamplingFacts,
    )
    from sglang.srt.sampling.sampling_observer import SamplingObserver
    from sglang.srt.sampling.watermarking.interface import (
        VerifyWatermark,
        WatermarkEngine,
    )
    from sglang.srt.speculative.eagle_info import EagleVerifyInput
    from sglang.srt.speculative.host_verify_tree import HostVerifyTree

# A tree verify's accept, or a chain verify's.
_Accept = TypeVar("_Accept", VerifyAccept, ChainAccept)


class SamplingPipeline(msgspec.Struct, frozen=True):
    sampler: Sampler
    watermark: Optional[WatermarkEngine]

    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        *,
        observer: Optional[SamplingObserver],
        graph_token_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Sample the step's next tokens and commit them; logprobs and the
        observer's output land in `logits_output`.

        `graph_token_ids`: tokens a CUDA graph already sampled from these
        logits; they replace the stages after the watermark.
        """
        sampling_info = forward_batch.sampling_info
        maybe_detect_nan(logits_output.next_token_logits, "sampler: model logits")
        if observer is not None and not observer.is_active(sampling_info):
            observer = None
        observer_state = _adjust_before_watermark(
            logits_output.next_token_logits, sampling_info, observer=observer
        )

        watermark = (
            self.watermark.bind_sample(forward_batch)
            if self.watermark is not None
            else None
        )
        sampler_info = sampling_info
        logprob_logits = None
        next_token_ids = None
        if watermark is not None:
            next_token_ids = watermark.sample_if_fused(
                logits_output.next_token_logits,
                keep_logits=forward_batch.return_logprob,
            )
            if next_token_ids is None:
                logprob_logits = watermark.apply(
                    logits_output.next_token_logits,
                    keep_logits=forward_batch.return_logprob,
                )
                sampler_info = _without_request_filters(
                    sampling_info, watermark.request_filtered_rows
                )
        if next_token_ids is None:
            next_token_ids = graph_token_ids

        if next_token_ids is None:
            _adjust_after_watermark(
                logits_output.next_token_logits,
                sampler_info,
                logprob_logits=logprob_logits,
            )
            next_token_ids = self.sampler(
                logits_output,
                sampler_info,
                forward_batch.return_logprob,
                forward_batch.top_logprobs_nums,
                forward_batch.token_ids_logprobs,
                # For prefill, we only use the position of the last token.
                (
                    forward_batch.positions
                    if forward_batch.forward_mode.is_decode()
                    else forward_batch.seq_lens - 1
                ),
                **(
                    {"logprob_logits": logprob_logits}
                    if logprob_logits is not None
                    else {}
                ),
            )
        if observer_state is not None:
            logits_output.auxiliary_device_output = observer.after_sample(
                observer_state, next_token_ids
            )

        if watermark is not None:
            watermark.commit(next_token_ids)
        if sampling_info.step_penalties is not None:
            sampling_info.step_penalties.commit(next_token_ids)
        return next_token_ids

    def plan_verify(
        self, batch: ScheduleBatch, *, watermark_full_mask: bool
    ) -> VerifyStep:
        """Plan a target verify's sampling: take the batch's facts and bind its
        watermark. Call it before the target forward launches, so the facts can
        pick the forward's own fast paths.

        `watermark_full_mask`: the verify's custom mask has the FULL_MASK layout,
        prefix columns included.
        """
        info = batch.sampling_info
        watermark = None
        if self.watermark is not None:
            watermark = self.watermark.bind_verify(
                info.watermark, full_mask=watermark_full_mask
            )
        return VerifyStep(
            batch=batch,
            facts=info.facts,
            watermark=watermark,
            watermark_full_mask=watermark_full_mask,
        )

    def compute_logprobs_only(
        self, logits_output: LogitsProcessorOutput, forward_batch: ForwardBatch
    ) -> None:
        """The requested tokens' logprobs, without sampling or the watermark."""
        if not forward_batch.token_ids_logprobs:
            return
        sampling_info = forward_batch.sampling_info
        _adjust_before_watermark(
            logits_output.next_token_logits, sampling_info, observer=None
        )
        self.sampler.compute_logprobs_only(
            logits_output,
            forward_batch.top_logprobs_nums,
            forward_batch.token_ids_logprobs,
            preprocess_fn=partial(_adjust_after_watermark, sampling_info=sampling_info),
        )


def _adjust_before_watermark(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    observer: Optional[SamplingObserver] = None,
    draft_tokens: Optional[torch.Tensor] = None,
    next_child: Optional[torch.Tensor] = None,
    next_sibling: Optional[torch.Tensor] = None,
    grammar_mask: Optional[GrammarMask] = None,
) -> Any:
    """Penalty, grammar mask, then logit_bias, in place; returns the observer's
    state.

    Without ``draft_tokens``, one row per request, and the grammar mask is built
    here from the step's grammars. A verify passes ``draft_tokens`` [bs, width]
    (row ``i * width + j`` is request i's draft token j) and the mask it built
    over the draft tree: the penalty follows the draft chain, or the tree
    ``next_child`` / ``next_sibling`` give, and logit_bias gets ``width`` rows
    per request.
    """
    penalties = sampling_info.step_penalties
    if penalties is not None:
        if draft_tokens is None:
            penalties.apply(logits)
        else:
            penalties.apply_verify(
                logits, draft_tokens, next_child=next_child, next_sibling=next_sibling
            )
    observer_state = (
        observer.before_grammar(logits, sampling_info) if observer is not None else None
    )
    if draft_tokens is None:
        apply_grammar_mask(logits, sampling_info)
    elif grammar_mask is not None:
        grammar_mask.apply(logits)
    rows_per_request = 1 if draft_tokens is None else draft_tokens.shape[1]
    apply_logit_bias(logits, sampling_info, rows_per_request=rows_per_request)
    return observer_state


def _adjust_after_watermark(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    logprob_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    _custom_logit_processor_stage(logits, sampling_info, logprob_logits=logprob_logits)
    _sanitize_stage(logits, logprob_logits=logprob_logits)
    return logits


def _without_request_filters(
    sampling_info: SamplingBatchInfo, rows: Optional[torch.Tensor]
) -> SamplingBatchInfo:
    """The sampling info the sampler or the accept draws with when the watermark
    already ran the request top-p and min-p of `rows` (None: no such rows). The
    facts stay, so the other rows keep their sampling path."""
    if rows is None:
        return sampling_info
    return dataclasses.replace(
        sampling_info,
        top_ps=sampling_info.top_ps.index_fill(0, rows, 1.0),
        min_ps=sampling_info.min_ps.index_fill(0, rows, 0.0),
    )


def _custom_logit_processor_stage(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    logprob_logits: Optional[torch.Tensor],
    rows_per_request: int = 1,
    row_prefixes: Optional[List[List[int]]] = None,
) -> None:
    """The custom logit processor stage, in place, on the logits the sampler or
    accept core reads and on `logprob_logits`, the unwatermarked copy the
    watermark keeps for the logprobs."""
    apply_custom_logit_processor(
        logits,
        sampling_info,
        rows_per_request=rows_per_request,
        row_prefixes=row_prefixes,
    )
    if logprob_logits is not None:
        apply_custom_logit_processor(
            logprob_logits,
            sampling_info,
            rows_per_request=rows_per_request,
            row_prefixes=row_prefixes,
        )


def _sanitize_stage(
    logits: torch.Tensor, *, logprob_logits: Optional[torch.Tensor]
) -> None:
    """The last stage, in place, on the logits the sampler or accept core reads."""
    sanitize_nan_logits(logits, "sampling: logits after the stages")
    if logprob_logits is not None:
        sanitize_nan_logits(logprob_logits, "sampling: logprob logits after the stages")


class VerifyStep(msgspec.Struct):
    """One target verify's sampling state, from `SamplingPipeline.plan_verify`:
    the facts its fast paths read, the bound watermark, and what the stages read
    from the draft tree, built after the target forward launches."""

    batch: ScheduleBatch
    facts: SamplingFacts
    watermark: Optional[VerifyWatermark]
    watermark_full_mask: bool
    grammar_mask: Optional[GrammarMask] = None
    row_prefixes: Optional[List[List[int]]] = None
    first_row_only_indices: Optional[torch.Tensor] = None

    @property
    def needs_host_tree(self) -> bool:
        return self.facts.grammar or self.facts.custom_logit_processor

    def run(
        self,
        logits_output: LogitsProcessorOutput,
        *,
        host_tree: Optional[HostVerifyTree],
        barrier: Optional[Callable[[], None]],
        accept_core: Callable[[torch.Tensor, SamplingBatchInfo], _Accept],
        tree: Optional[EagleVerifyInput] = None,
        draft_tokens: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None,
    ) -> _Accept:
        """A verify after its target forward, in one call. A tree verify passes
        its verify input as `tree`, and its `accept_core` returns a
        `VerifyAccept`; a chain verify passes its [bs, width] `draft_tokens` and
        the `prefix_lens` its accept commits after, and its `accept_core`
        returns a `ChainAccept`.
        `accept_core(logits, sampling_info)` is the worker's accept: over the
        stages' output when some stage edits the logits (on the full logits, a
        vocabulary shard gathered first), else over the model's logits
        (possibly a shard) and the batch's sampling info."""
        self.build_row_inputs(host_tree, logits_output=logits_output, barrier=barrier)
        maybe_detect_inf(logits_output.next_token_logits, "verify: target model logits")
        batch = self.batch
        logits, sampling_info = logits_output.next_token_logits, batch.sampling_info
        if self.facts.edits_logits and not batch.forward_mode.is_idle():
            if tree is not None:
                draft_tokens = tree.draft_token.reshape(
                    len(batch.seq_lens), tree.draft_token_num
                )
            logits, sampling_info = self.adjust(
                logits_output.gather_vocab_shard(), draft_tokens, tree=tree
            )
        result = accept_core(logits, sampling_info)
        if tree is not None:
            self.restrict_tree_accept_to_first_row(
                result.accept_lens, result.accept_index
            )
            committed = result
        else:
            self.restrict_chain_accept_to_first_row(result, prefix_lens=prefix_lens)
            committed = VerifyAccept(
                tokens=result.out_tokens, accept_lens=result.commit_lens
            )
        self.commit(committed, logits_output=logits_output)
        return result

    def build_row_inputs(
        self,
        tree: Optional[HostVerifyTree],
        *,
        logits_output: LogitsProcessorOutput,
        barrier: Optional[Callable[[], None]],
    ) -> None:
        """Call after the target verify launches, so host work overlaps the forward.
        It also probes the target's logits for NaN."""
        maybe_detect_nan(logits_output.next_token_logits, "verify: model logits")
        if tree is None:
            return
        # Lazy: spec_utils imports the scheduler stack.
        from sglang.srt.speculative.spec_utils import build_grammar_vocab_mask

        batch = self.batch
        if self.facts.grammar:
            self.grammar_mask = build_grammar_vocab_mask(
                reqs=batch.reqs,
                tree=tree,
                sampling_info=batch.sampling_info,
                device=logits_output.next_token_logits.device,
                barrier=barrier,
            )
        if self.facts.custom_logit_processor:
            self.row_prefixes = tree.row_prefixes()
            self.first_row_only_indices = first_row_only_indices(batch.sampling_info)

    def adjust(
        self,
        logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        *,
        positions: Optional[torch.Tensor] = None,
        tree: Optional[EagleVerifyInput] = None,
    ) -> Tuple[torch.Tensor, SamplingBatchInfo]:
        """The stages over a verify's logits, in sampling's order (see
        `_adjust_before_watermark` for the rows); returns the logits and the
        sampling info to accept with. The watermark may replace the logits with
        a watermarked copy, keeping the unwatermarked ones for the logprobs (the
        custom logit processor then runs on both, as in sampling), and its
        request-filtered rows accept with top_p=1 and min_p=0. `draft_tokens` is
        [bs, width]. A chain verify passes `positions` [bs, width], read by the
        watermark; a tree verify passes its verify input as `tree` instead: the
        penalty walks its `retrieve_next_token` / `retrieve_next_sibling`, and
        the watermark reads its flat draft tokens, positions, and custom mask."""
        batch = self.batch
        sampling_info = batch.sampling_info
        _adjust_before_watermark(
            logits,
            sampling_info,
            draft_tokens=draft_tokens,
            next_child=None if tree is None else tree.retrieve_next_token,
            next_sibling=None if tree is None else tree.retrieve_next_sibling,
            grammar_mask=self.grammar_mask,
        )
        verify_logits = logits
        if self.watermark is not None:
            if tree is None:
                geometry = dict(
                    draft_tokens=draft_tokens, positions=positions, custom_mask=None
                )
            else:
                geometry = dict(
                    draft_tokens=tree.draft_token,
                    positions=tree.positions,
                    custom_mask=tree.custom_mask,
                )
            verify_logits = self.watermark.apply(
                logits,
                sampling_info=sampling_info,
                req_pool_indices=batch.req_pool_indices,
                draft_token_num=draft_tokens.shape[1],
                # compute_spec_logprobs reads the unwatermarked logits after verify.
                keep_logits=batch.return_logprob,
                **geometry,
            )
            sampling_info = _without_request_filters(
                sampling_info, self.watermark.request_filtered_rows
            )
        if self.facts.custom_logit_processor:
            assert self.row_prefixes is not None, "verify needs the draft row prefixes"
            _custom_logit_processor_stage(
                verify_logits,
                sampling_info,
                logprob_logits=None if verify_logits is logits else logits,
                rows_per_request=draft_tokens.shape[1],
                row_prefixes=self.row_prefixes,
            )
        _sanitize_stage(
            verify_logits, logprob_logits=None if verify_logits is logits else logits
        )
        return verify_logits, sampling_info

    def restrict_tree_accept_to_first_row(
        self, accept_lens: torch.Tensor, accept_index: torch.Tensor
    ) -> None:
        """Cut the tree accept of each request in `first_row_only_indices` to its
        first token, in place: the first row's own distribution, so sampling stays
        exact. The verify ran the full width and the cut follows the accept,
        unlike the cutoff (`cap_trim_lens`), which verifies fewer rows."""
        if self.first_row_only_indices is None:
            return
        accept_lens.index_fill_(0, self.first_row_only_indices, 1)
        accept_index[:, 1:].index_fill_(0, self.first_row_only_indices, -1)

    def restrict_chain_accept_to_first_row(
        self, accept: ChainAccept, *, prefix_lens: torch.Tensor
    ) -> None:
        """Cut the chain accept of each request in `first_row_only_indices` to
        its first token (see `restrict_tree_accept_to_first_row`). The accept
        core's `correct_len` stays whole: the acceptance estimators read it.
        Replaces `commit_lens`, `bonus`, and `new_seq_lens` with new tensors:
        the accept's may be views of static graph or ring buffers."""
        if self.first_row_only_indices is None:
            return
        first_row_only = torch.zeros_like(accept.commit_lens, dtype=torch.bool)
        first_row_only.index_fill_(0, self.first_row_only_indices, True)
        accept.commit_lens = torch.where(first_row_only, 1, accept.commit_lens)
        accept.bonus = torch.where(
            first_row_only, accept.out_tokens[:, 0].to(accept.bonus.dtype), accept.bonus
        )
        accept.new_seq_lens = prefix_lens + accept.commit_lens.to(prefix_lens.dtype)

    def commit(
        self, accept: VerifyAccept, *, logits_output: LogitsProcessorOutput
    ) -> None:
        batch = self.batch
        info = batch.sampling_info
        if info.step_penalties is not None:
            info.step_penalties.commit(
                accept.accept_tokens(), accept_mask=accept.accept_mask()
            )
        if self.watermark is not None:
            self.watermark.commit(accept)
        if not batch.return_logprob or batch.forward_mode.is_idle():
            return
        if accept.accept_index is not None:
            compute_spec_logprobs(
                batch, logits_output, accept.tokens, accept_index=accept.accept_index
            )
        else:
            compute_spec_logprobs(
                batch,
                logits_output,
                accept.tokens.reshape(-1),
                chain_stride=accept.tokens.shape[1],
            )
