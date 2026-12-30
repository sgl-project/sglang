from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import msgspec
import torch

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec
from sglang.srt.sampling.custom_logit_processor import (
    UOCR_PAGE_GUARD_PROCESSOR,
    CustomLogitProcessor,
)
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.srt.sampling.penalties import PenaltyRows
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.watermarking.batch_layout import seed_and_commit_masks
from sglang.srt.sampling.watermarking.interface import WatermarkPrefill, WatermarkRows
from sglang.srt.sampling.watermarking.runtime import build_watermark_prefill
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


class ProcessorRows(msgspec.Struct, frozen=True, eq=False):
    """A custom logit processor and the batch rows it applies to, on the device
    (`rows`) and on the host (`rows_host`)."""

    processor: CustomLogitProcessor
    rows_host: List[int]
    rows: torch.Tensor


class SamplingFacts(msgspec.Struct, frozen=True):
    """Facts over one launch's sampling, derived once. The param facts come from
    `from_top_ks` (over the host side of `SamplingParamsPool` in `gather`), the
    stage facts from the launch state (`for_launch`). The defaults describe a
    sampled batch with no truncation and no stage."""

    # Every row is greedy (top_k 1); `SamplingBatchInfo.empty` sets it for no rows.
    all_greedy: bool = False
    any_greedy: bool = False
    # Some row truncates with top-k, top-p, or min-p.
    need_top_k: bool = False
    need_top_p: bool = False
    need_min_p: bool = False
    # A top_p=1 row skips the top-p kernel, whose rounded prefix sums can drop its
    # tail: some such row is captured, or its watermark already filtered it.
    top_p_one_skips_renorm: bool = False
    # Whether torch_npu.npu_top_k_top_p takes every row.
    npu_top_k_top_p_eligible: bool = False
    # The largest top_k, or None when some row samples from the whole vocabulary.
    max_top_k: Optional[int] = None

    # Which stages run this step, each set when some row has one.
    grammar: bool = False
    watermark: bool = False
    penalties: bool = False
    logit_bias: bool = False
    custom_logit_processor: bool = False
    # The sanitize stage heals NaN and inf on every row (SGLANG_SANITIZE_NAN_LOGITS).
    sanitize: bool = False
    # Some row samples with its own seed (deterministic mode seeds every row).
    seeded: bool = False

    @classmethod
    def from_top_ks(
        cls, lo: int, hi: int, *, need_top_p: bool, need_min_p: bool
    ) -> SamplingFacts:
        """The param facts of rows whose top_ks span [lo, hi]."""
        return cls(
            all_greedy=hi <= 1,
            any_greedy=lo <= 1,
            need_top_p=need_top_p,
            need_top_k=(lo, hi) != (TOP_K_ALL, TOP_K_ALL),
            need_min_p=need_min_p,
            npu_top_k_top_p_eligible=lo >= 1 and hi <= 1024,
            max_top_k=hi if lo >= 1 and hi < TOP_K_ALL else None,
        )

    @property
    def truncates(self) -> bool:
        return self.need_top_k or self.need_top_p or self.need_min_p

    @property
    def edits_logits(self) -> bool:
        """Whether some stage edits the logits the sampler or accept reads."""
        return (
            self.grammar
            or self.watermark
            or self.penalties
            or self.logit_bias
            or self.custom_logit_processor
            or self.sanitize
        )


class SamplingBatchInfo(msgspec.Struct, frozen=True, eq=False):
    """One launch's immutable sampling inputs, built by `for_launch` at each
    launch (or reused across steady decode launches via `DecodeRows`)."""

    # Constants, set at construction.
    vocab_size: int
    device: str | torch.device = "cuda"

    # The rows gathered by slot from `SamplingParamsPool`, in batch order.
    temperatures: Optional[torch.Tensor] = None
    top_ps: Optional[torch.Tensor] = None
    top_ks: Optional[torch.Tensor] = None
    min_ps: Optional[torch.Tensor] = None
    # Per-row seeds, or None to sample unseeded; deterministic mode seeds every row.
    sampling_seeds: Optional[torch.Tensor] = None
    penalties: Optional[PenaltyRows] = None
    # Per-row watermark policy, None unless some row is a watermark candidate.
    watermark: Optional[WatermarkRows] = None
    # The rows' logit_bias entries, None unless some row has a logit_bias.
    logit_bias: Optional[LogitBiasRows] = None

    # The stages' inputs, built from the step's requests.
    # The step's grammar objects, None when no request has one (see grammar_mask.py).
    grammars: Optional[List[Optional[BaseGrammarObject]]] = None
    custom_params: Optional[List[Optional[Dict[str, Any]]]] = None
    custom_logit_processors: Optional[List[ProcessorRows]] = None
    # The watermark rows' seeds and unfinished prefill chunks (see
    # `WatermarkPrefill`), None when no row seeds and every row commits.
    watermark_prefill: Optional[WatermarkPrefill] = None
    # Rows of the requests whose sampling is captured, and each mask-returning
    # row's index among them; None when no row has one. They limit capture to those rows.
    sampling_mask_batch_indices: Optional[torch.Tensor] = None
    sampling_support_logprobs_capture_indices: Optional[torch.Tensor] = None
    # Per-row top_k of mask requests (0 elsewhere); bounds the capture width.
    sampling_mask_top_ks: Optional[List[int]] = None

    # The facts over the rows and the stages' inputs, built last.
    facts: SamplingFacts = SamplingFacts()

    @classmethod
    def greedy(cls, bs: int, *, vocab_size: int, device) -> SamplingBatchInfo:
        """`bs` argmax rows at temperature 1 with no stage, built rather than gathered
        from `SamplingParamsPool`: for a step that decides greedily whatever its
        requests ask."""
        return cls(
            vocab_size=vocab_size,
            device=device,
            temperatures=torch.ones((bs, 1), dtype=torch.float32, device=device),
            top_ps=torch.ones(bs, dtype=torch.float32, device=device),
            top_ks=torch.ones(bs, dtype=torch.int32, device=device),
            min_ps=torch.zeros(bs, dtype=torch.float32, device=device),
            facts=msgspec.structs.replace(
                SamplingFacts.from_top_ks(1, 1, need_top_p=False, need_min_p=False),
                sanitize=envs.SGLANG_SANITIZE_NAN_LOGITS.get(),
            ),
        )

    @classmethod
    def empty(cls, *, vocab_size: int, device) -> SamplingBatchInfo:
        """Zero-row launch state for an idle batch."""
        sampling_seeds = (
            torch.empty(0, dtype=torch.int64, device=device)
            if get_exec().deterministic.enable_deterministic_inference
            else None
        )
        return cls(
            vocab_size=vocab_size,
            device=device,
            temperatures=torch.empty((0, 1), dtype=torch.float32, device=device),
            top_ps=torch.empty(0, dtype=torch.float32, device=device),
            top_ks=torch.empty(0, dtype=torch.int32, device=device),
            min_ps=torch.empty(0, dtype=torch.float32, device=device),
            sampling_seeds=sampling_seeds,
            facts=SamplingFacts(
                all_greedy=True,
                any_greedy=False,
                need_top_p=False,
                need_top_k=False,
                need_min_p=False,
                npu_top_k_top_p_eligible=True,
                max_top_k=None,
                sanitize=envs.SGLANG_SANITIZE_NAN_LOGITS.get(),
                seeded=sampling_seeds is not None,
            ),
        )

    @classmethod
    def for_launch(
        cls,
        reqs: Sequence[Req],
        *,
        vocab_size: int,
        device,
        num_prefill_rows: int = 0,
        temperatures: Optional[torch.Tensor] = None,
        top_ps: Optional[torch.Tensor] = None,
        top_ks: Optional[torch.Tensor] = None,
        min_ps: Optional[torch.Tensor] = None,
        sampling_seeds: Optional[torch.Tensor] = None,
        penalties: Optional[PenaltyRows] = None,
        watermark: Optional[WatermarkRows] = None,
        logit_bias: Optional[LogitBiasRows] = None,
        facts: SamplingFacts = SamplingFacts(),
    ) -> SamplingBatchInfo:
        """Build one launch's sampling state from the pool-gathered columns and
        the stages' inputs built from `reqs`.

        `num_prefill_rows`: how many leading rows prefill; 0 unless the batch extends.
        """
        enable_custom_processor = get_exec().features.enable_custom_logit_processor
        grammars: Optional[List[Optional[BaseGrammarObject]]] = None
        rows_by_processor: Dict[str, List[int]] = {}
        has_custom_logit_processor = False
        mask_rows: List[int] = []
        capture_rows: List[int] = []
        for i, r in enumerate(reqs):
            if r.grammar is not None:
                if grammars is None:
                    grammars = [None] * len(reqs)
                grammars[i] = r.grammar
            proc = r.custom_logit_processor
            if proc is not None:
                rows_by_processor.setdefault(proc, []).append(i)
                if proc and (
                    enable_custom_processor or proc == UOCR_PAGE_GUARD_PROCESSOR
                ):
                    has_custom_logit_processor = True
            if r.return_sampling_logprobs:
                if r.return_sampling_mask:
                    capture_rows.append(len(mask_rows))
                mask_rows.append(i)

        if has_custom_logit_processor:
            custom_params = [r.sampling_params.custom_params for r in reqs]
            custom_logit_processors = [
                ProcessorRows(
                    processor=CustomLogitProcessor.from_str(processor_str),
                    rows_host=proc_rows,
                    rows=async_h2d(proc_rows, dtype=torch.long, device=device),
                )
                for processor_str, proc_rows in rows_by_processor.items()
            ]
        else:
            custom_params = None
            custom_logit_processors = None

        watermark_prefill = (
            build_watermark_prefill(watermark, reqs, num_prefill_rows)
            if watermark is not None and num_prefill_rows > 0
            else None
        )

        if mask_rows and not any(seed_and_commit_masks(reqs, num_prefill_rows)[1]):
            # Unfinished prompt chunks commit no token to describe.
            mask_rows = []
        if mask_rows:
            # One copy for both int64 lists.
            device_rows = async_h2d(
                mask_rows + capture_rows, dtype=torch.int64, device=device
            )
            sampling_mask_batch_indices = device_rows[: len(mask_rows)]
            sampling_support_logprobs_capture_indices = (
                device_rows[len(mask_rows) :] if capture_rows else None
            )
            sampling_mask_top_ks = [
                r.sampling_params.top_k if r.return_sampling_mask else 0 for r in reqs
            ]
        else:
            sampling_mask_batch_indices = None
            sampling_support_logprobs_capture_indices = None
            sampling_mask_top_ks = None

        facts = msgspec.structs.replace(
            facts,
            top_p_one_skips_renorm=facts.need_top_p
            and any(reqs[i].sampling_params.top_p == 1.0 for i in mask_rows),
            grammar=grammars is not None,
            watermark=watermark is not None,
            penalties=penalties is not None,
            logit_bias=logit_bias is not None,
            custom_logit_processor=has_custom_logit_processor,
            sanitize=envs.SGLANG_SANITIZE_NAN_LOGITS.get(),
            seeded=sampling_seeds is not None,
        )

        return cls(
            vocab_size=vocab_size,
            device=device,
            temperatures=temperatures,
            top_ps=top_ps,
            top_ks=top_ks,
            min_ps=min_ps,
            sampling_seeds=sampling_seeds,
            penalties=penalties,
            watermark=watermark,
            logit_bias=logit_bias,
            grammars=grammars,
            custom_params=custom_params,
            custom_logit_processors=custom_logit_processors,
            watermark_prefill=watermark_prefill,
            sampling_mask_batch_indices=sampling_mask_batch_indices,
            sampling_support_logprobs_capture_indices=sampling_support_logprobs_capture_indices,
            sampling_mask_top_ks=sampling_mask_top_ks,
            facts=facts,
        )

    def for_another_launch(self) -> SamplingBatchInfo:
        """The same state for another decode launch of the same requests in the
        same slots; only `penalties` holds per-launch state."""
        if self.penalties is None:
            return self
        return msgspec.structs.replace(
            self, penalties=self.penalties.for_another_launch()
        )
