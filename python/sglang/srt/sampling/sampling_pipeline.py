"""The stage order of one sampling step, written once for decode and for every
speculative target verify:

    penalty -> grammar mask -> logit_bias -> watermark -> custom logit processor
    -> sanitize -> sampler or accept -> commit

Two entries run it:

- decode: `SamplingPipeline.sample`, which binds, applies, samples, and commits
  in one call;
- verify: `SamplingPipeline.bind_verify` returns a `VerifyStep` over the
  verify's `VerifyRows` before the target forward launches; the batch's facts
  pick the verify's fast paths. After the launch every verify worker calls
  `VerifyStep.adjust` for the stages, runs its own accept on their output, and
  hands the accept to `VerifyStep.commit`.

Each stage reads its launch state from `SamplingBatchInfo`, which the scheduler
builds at each launch (`set_launch_state`). A verify differs only in what each
stage gets: several rows per request, the penalty along the draft tree or
block, a grammar mask built over the draft tree, and custom logit processors
that read each row's uncommitted output ids. Penalty and watermark keep
per-request state, so each commits the sampled tokens or the verify's
`VerifyAccept`. A `SamplingObserver` sees the decode logits between the penalty
and the grammar mask.

Each entry probes the model's logits for NaN before the stages, where no mask
can hide a NaN yet. The sanitize (SGLANG_SANITIZE_NAN_LOGITS) ends the stages on
every path; in that mode the `sanitize` fact turns off the fast paths that skip
them.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, TypeVar

import msgspec
import torch

from sglang.srt.sampling.custom_logit_processor import (
    apply_custom_logit_processor,
    first_row_only_batch_indices,
)
from sglang.srt.sampling.grammar_mask import (
    apply_grammar_mask,
    build_verify_grammar_mask,
)
from sglang.srt.sampling.logit_bias import apply_logit_bias
from sglang.srt.sampling.token_parallel import TokenParallelRows
from sglang.srt.sampling.verify_accept import VerifyAccept
from sglang.srt.utils.async_probe import (
    maybe_detect_inf,
    maybe_detect_nan,
    sanitize_nan_logits,
)

if TYPE_CHECKING:
    from sglang.srt.constrained.base_grammar_backend import GrammarMask
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.sampling.host_verify_tree import HostVerifyTree
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_observer import SamplingObserver
    from sglang.srt.sampling.verify_rows import VerifyRows
    from sglang.srt.sampling.watermarking.interface import (
        VerifyWatermark,
        WatermarkEngine,
    )

_Accept = TypeVar("_Accept", bound=VerifyAccept)


class SamplingPipeline(msgspec.Struct, frozen=True):
    sampler: Sampler
    watermark: Optional[WatermarkEngine]
    enable_token_parallel: bool = False

    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        *,
        observer: Optional[SamplingObserver],
        graph_token_ids: Optional[torch.Tensor],
        uncommitted_output_ids: Optional[List[List[int]]] = None,
    ) -> torch.Tensor:
        """Sample the step's next tokens and commit them; logprobs and the
        observer's output land in `logits_output`.

        `graph_token_ids`: tokens a CUDA graph already sampled from these
        logits; they replace the stages after the watermark.
        `uncommitted_output_ids`: per row, the output ids the queued results have yet to
        append, read by the custom logit processors.
        """
        if (
            self.enable_token_parallel
            and logits_output.next_token_logits is not None
            and forward_batch.forward_mode.is_decode()
            and forward_batch.batch_size > 0
        ):
            return self._sample_token_parallel(
                logits_output,
                forward_batch,
                observer=observer,
                graph_token_ids=graph_token_ids,
                uncommitted_output_ids=uncommitted_output_ids,
            )
        return self._sample_rows(
            logits_output,
            forward_batch,
            observer=observer,
            graph_token_ids=graph_token_ids,
            uncommitted_output_ids=uncommitted_output_ids,
            commit=True,
        )

    def _sample_token_parallel(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        *,
        observer: Optional[SamplingObserver],
        graph_token_ids: Optional[torch.Tensor],
        uncommitted_output_ids: Optional[List[List[int]]] = None,
    ) -> torch.Tensor:
        sampling_info = forward_batch.sampling_info
        if observer is not None and observer.is_active(sampling_info):
            raise NotImplementedError(
                "--enable-token-parallel-sampling does not support SamplingObserver."
            )
        if sampling_info.sampling_mask_batch_indices is not None:
            raise NotImplementedError(
                "--enable-token-parallel-sampling does not support return_sampling_mask."
            )
        if graph_token_ids is not None:
            raise NotImplementedError(
                "--enable-token-parallel-sampling does not support graph-sampled token IDs."
            )
        rows = TokenParallelRows.for_rank(forward_batch.batch_size)
        local_batch = rows.local_forward_batch(forward_batch)
        local_uncommitted = (
            rows.slice_list(uncommitted_output_ids, [])
            if uncommitted_output_ids is not None
            else None
        )
        local_token_ids = self._sample_rows(
            logits_output,
            local_batch,
            observer=None,
            graph_token_ids=None,
            uncommitted_output_ids=local_uncommitted,
            commit=False,
        )
        next_token_ids = rows.gather(local_token_ids)
        if forward_batch.return_logprob:
            rows.gather_logprobs(
                logits_output,
                forward_batch.top_logprobs_nums,
                forward_batch.token_ids_logprobs,
            )
        if sampling_info.penalties is not None:
            sampling_info.penalties.commit(next_token_ids)
        return next_token_ids

    def _sample_rows(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        *,
        observer: Optional[SamplingObserver],
        graph_token_ids: Optional[torch.Tensor],
        uncommitted_output_ids: Optional[List[List[int]]],
        commit: bool,
    ) -> torch.Tensor:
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
                uncommitted_output_ids=uncommitted_output_ids,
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

        if commit:
            if watermark is not None:
                watermark.commit(next_token_ids)
            if sampling_info.penalties is not None:
                sampling_info.penalties.commit(next_token_ids)
        return next_token_ids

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

    def bind_verify(self, batch: ScheduleBatch, rows: VerifyRows) -> VerifyStep:
        """Bind a target verify's sampling to its rows and its watermark. Call it
        before the target forward launches, so the batch's facts can pick the
        forward's own fast paths."""
        watermark = None
        if self.watermark is not None:
            watermark = self.watermark.bind_verify(batch.sampling_info.watermark)
        return VerifyStep(batch=batch, rows=rows, watermark=watermark)


class VerifyStep(msgspec.Struct, frozen=True):
    """One target verify's sampling state, from `SamplingPipeline.bind_verify`:
    the batch, whose sampling info holds the facts its fast paths read, the
    verify's rows, and the bound watermark."""

    batch: ScheduleBatch
    rows: VerifyRows
    watermark: Optional[VerifyWatermark]

    @property
    def needs_host_tree(self) -> bool:
        facts = self.batch.sampling_info.facts
        return facts.grammar or facts.custom_logit_processor

    def adjust(
        self,
        logits_output: LogitsProcessorOutput,
        *,
        host_tree: Optional[HostVerifyTree],
        barrier: Optional[Callable[[], Dict[Req, List[int]]]],
    ) -> Tuple[torch.Tensor, SamplingBatchInfo]:
        """The logits and sampling info for the worker's accept: the stages'
        output when a stage edits the logits, else the model's logits (possibly
        a vocab shard) and the batch's info. Call after the target forward
        launches, so the host work on `host_tree` overlaps it.

        Under overlap, `barrier` advances the grammar FSM over the queued results
        and returns per request the output ids they have yet to append."""
        maybe_detect_nan(logits_output.next_token_logits, "verify: model logits")
        maybe_detect_inf(logits_output.next_token_logits, "verify: model logits")
        batch = self.batch
        facts = batch.sampling_info.facts
        grammar_mask = uncommitted_output_ids = None
        if host_tree is not None:
            pending_output_ids = barrier() if barrier is not None else {}
            if facts.grammar:
                grammar_mask = build_verify_grammar_mask(
                    grammars=batch.sampling_info.grammars,
                    tree=host_tree,
                    vocab_size=batch.sampling_info.vocab_size,
                    device=logits_output.next_token_logits.device,
                )
            if facts.custom_logit_processor:
                uncommitted_output_ids = host_tree.uncommitted_output_ids(
                    [pending_output_ids.get(req, []) for req in batch.reqs]
                )
        logits, sampling_info = logits_output.next_token_logits, batch.sampling_info
        if facts.edits_logits and not batch.forward_mode.is_idle():
            logits, sampling_info = self._run_stages(
                logits_output.gather_vocab_shard(),
                grammar_mask=grammar_mask,
                uncommitted_output_ids=uncommitted_output_ids,
            )
        return logits, sampling_info

    def commit(
        self, accept: _Accept, *, logits_output: LogitsProcessorOutput
    ) -> _Accept:
        """Cut each request whose custom logit processor reads no uncommitted
        output ids to its first token (into a new accept), commit the accept to
        the penalty and watermark state, and write its logprobs; returns the
        accept it committed."""
        batch = self.batch
        info = batch.sampling_info
        if info.facts.custom_logit_processor:
            batch_indices = first_row_only_batch_indices(info)
            if batch_indices is not None:
                accept = accept.first_row_only(batch_indices)
        if info.penalties is not None:
            info.penalties.commit(
                accept.accept_tokens(), accept_mask=accept.accept_mask()
            )
        if self.watermark is not None:
            self.watermark.commit(accept)
        if batch.return_logprob and not batch.forward_mode.is_idle():
            accept.compute_logprobs(batch, logits_output)
        return accept

    def _run_stages(
        self,
        logits: torch.Tensor,
        *,
        grammar_mask: Optional[GrammarMask],
        uncommitted_output_ids: Optional[List[List[int]]],
    ) -> Tuple[torch.Tensor, SamplingBatchInfo]:
        """The stages over a verify's logits, in sampling's order. The watermark
        may return a watermarked copy and keep the unwatermarked logits for the
        logprobs (the custom logit processor edits both); its request-filtered
        rows accept with top_p=1 and min_p=0."""
        batch = self.batch
        sampling_info = batch.sampling_info
        _adjust_before_watermark(
            logits, sampling_info, rows=self.rows, grammar_mask=grammar_mask
        )
        verify_logits = logits
        if self.watermark is not None:
            verify_logits = self.watermark.apply(
                logits,
                sampling_info=sampling_info,
                req_pool_indices=batch.req_pool_indices,
                verify_rows=self.rows,
                # commit's logprobs read the unwatermarked logits.
                keep_logits=batch.return_logprob,
            )
            sampling_info = _without_request_filters(
                sampling_info, self.watermark.request_filtered_rows
            )
        if sampling_info.facts.custom_logit_processor:
            assert uncommitted_output_ids is not None, (
                "verify needs the uncommitted output ids"
            )
        _adjust_after_watermark(
            verify_logits,
            sampling_info,
            logprob_logits=None if verify_logits is logits else logits,
            rows_per_request=self.rows.width,
            uncommitted_output_ids=uncommitted_output_ids,
        )
        return verify_logits, sampling_info


def _adjust_before_watermark(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    observer: Optional[SamplingObserver] = None,
    rows: Optional[VerifyRows] = None,
    grammar_mask: Optional[GrammarMask] = None,
) -> Any:
    """Penalty, grammar mask, then logit_bias, in place; returns the observer's
    state.

    Without ``rows``, one row per request, and the grammar mask is built here
    from the step's grammars. A verify passes its ``rows`` and the mask it built
    over the draft tree: the penalty follows the draft block or tree, and
    logit_bias gets ``rows.width`` rows per request.
    """
    penalties = sampling_info.penalties
    if penalties is not None:
        if rows is None:
            penalties.apply(logits)
        else:
            penalties.apply_verify(logits, rows)
    observer_state = (
        observer.before_grammar(logits, sampling_info) if observer is not None else None
    )
    if rows is None:
        apply_grammar_mask(logits, sampling_info)
    elif grammar_mask is not None:
        grammar_mask.apply(logits)
    rows_per_request = 1 if rows is None else rows.width
    apply_logit_bias(logits, sampling_info, rows_per_request=rows_per_request)
    return observer_state


def _adjust_after_watermark(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    logprob_logits: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
    uncommitted_output_ids: Optional[List[List[int]]] = None,
) -> torch.Tensor:
    """Custom logit processor, then sanitize, in place. A verify passes its
    width as ``rows_per_request``; a verify or an overlap decode passes each
    row's uncommitted output ids."""
    _custom_logit_processor_stage(
        logits,
        sampling_info,
        logprob_logits=logprob_logits,
        rows_per_request=rows_per_request,
        uncommitted_output_ids=uncommitted_output_ids,
    )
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
    uncommitted_output_ids: Optional[List[List[int]]] = None,
) -> None:
    """In place, on the logits and on `logprob_logits`, the unwatermarked copy."""
    apply_custom_logit_processor(
        logits,
        sampling_info,
        rows_per_request=rows_per_request,
        uncommitted_output_ids=uncommitted_output_ids,
    )
    if logprob_logits is not None:
        apply_custom_logit_processor(
            logprob_logits,
            sampling_info,
            rows_per_request=rows_per_request,
            uncommitted_output_ids=uncommitted_output_ids,
        )


def _sanitize_stage(
    logits: torch.Tensor, *, logprob_logits: Optional[torch.Tensor]
) -> None:
    sanitize_nan_logits(logits, "sampling: logits after the stages")
    if logprob_logits is not None:
        sanitize_nan_logits(logprob_logits, "sampling: logprob logits after the stages")
