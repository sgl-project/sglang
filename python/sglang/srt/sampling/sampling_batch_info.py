from __future__ import annotations

import dataclasses
import operator
from typing import TYPE_CHECKING, Any, Dict, List, Optional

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
from sglang.srt.sampling.watermarking.interface import WatermarkPrefill, WatermarkRows
from sglang.srt.sampling.watermarking.runtime import build_watermark_prefill
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.sampling_params_pool import SamplingRows


@dataclasses.dataclass
class ProcessorRows:
    """A custom logit processor and the batch rows it applies to, on the device
    (`rows`) and on the host (`rows_host`)."""

    processor: CustomLogitProcessor
    rows_host: List[int]
    rows: torch.Tensor


class SamplingFacts(msgspec.Struct, frozen=True):
    """Facts over one launch's sampling, derived once. The param facts come from
    `from_top_ks` (over the host side of `SamplingParamsPool` in `gather`), the
    stage facts from the launch state (`set_launch_state`). The defaults describe a
    sampled batch with no truncation and no stage."""

    # Every row is greedy (top_k 1); `SamplingRows.empty` sets it for no rows.
    all_greedy: bool = False
    any_greedy: bool = False
    # Some row truncates with top-k, top-p, or min-p.
    need_top_k: bool = False
    need_top_p: bool = False
    need_min_p: bool = False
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


@dataclasses.dataclass
class SamplingBatchInfo:
    """One launch's sampling inputs, grouped by writer: apart from the constants
    and the forward-time ids, `set_launch_state` writes every field at each launch."""

    # Constants, set at construction.
    vocab_size: int
    device: str = "cuda"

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
    # Rows of the requests that return sampling masks, and each support-mode row's
    # index among them; None when no row has one. They limit capture to those rows.
    sampling_mask_batch_indices: Optional[torch.Tensor] = None
    sampling_support_logprobs_capture_indices: Optional[torch.Tensor] = None
    # Per-row top_k of mask requests (1 elsewhere); bounds the capture width.
    sampling_mask_top_ks: Optional[List[int]] = None

    # The facts over the rows and the stages' inputs, built last.
    facts: SamplingFacts = SamplingFacts()

    # Hashed request ids for the KV canary's token oracle; ForwardBatch.init_new
    # sets them, and its padding extends them.
    rids_int: Optional[torch.Tensor] = None
    bootstrap_room_ids_int: Optional[torch.Tensor] = None

    # Optional per-step request references & precomputed row partitions for
    # SGLANG_OPT_DSV41_FAST_MIXED_VERIFY; declared as dataclass fields so
    # copy_for_forward() preserves them across forward copies.
    reqs: Optional[List[Any]] = None
    _greedy_row_indices: Optional[torch.Tensor] = None
    _temp_only_row_indices: Optional[torch.Tensor] = None
    _truncated_row_indices: Optional[torch.Tensor] = None
    _trunc_need_top_p: bool = False
    _trunc_need_top_k: bool = False
    _trunc_need_min_p: bool = False
    _trunc_max_top_k: Optional[int] = None
    _trunc_active_top_p_row_indices: Optional[torch.Tensor] = None
    _trunc_active_top_k_row_indices: Optional[torch.Tensor] = None
    _active_top_p_row_indices: Optional[torch.Tensor] = None
    _active_top_k_row_indices: Optional[torch.Tensor] = None
    _active_row_stride: Optional[int] = None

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
            facts=SamplingFacts.from_top_ks(1, 1, need_top_p=False, need_min_p=False),
        )

    def set_launch_state(
        self, reqs: List[Req], rows: SamplingRows, *, num_prefill_rows: int
    ) -> None:
        """Set one launch's state: the gathered `rows`, the stages' inputs built from
        `reqs`, then the facts over both.

        `num_prefill_rows`: how many leading rows prefill; 0 unless the batch extends.
        """
        for name, value in zip(rows._fields, rows):
            setattr(self, name, value)

        grammars = [r.grammar for r in reqs]
        self.grammars = grammars if any(grammars) else None

        # Group the step's requests by custom logit processor.
        enable_custom_processor = get_exec().features.enable_custom_logit_processor
        has_custom_logit_processor = any(
            r.custom_logit_processor
            and (
                enable_custom_processor
                or r.custom_logit_processor == UOCR_PAGE_GUARD_PROCESSOR
            )
            for r in reqs
        )
        if has_custom_logit_processor:
            rows_by_processor: Dict[str, List[int]] = {}
            for i, r in enumerate(reqs):
                if r.custom_logit_processor is not None:
                    rows_by_processor.setdefault(r.custom_logit_processor, []).append(i)
            self.custom_params = [r.sampling_params.custom_params for r in reqs]
            self.custom_logit_processors = [
                ProcessorRows(
                    processor=CustomLogitProcessor.from_str(processor_str),
                    rows_host=rows,
                    rows=async_h2d(rows, dtype=torch.long, device=self.device),
                )
                for processor_str, rows in rows_by_processor.items()
            ]
        else:
            self.custom_params = None
            self.custom_logit_processors = None

        self.watermark_prefill = (
            build_watermark_prefill(self.watermark, reqs, num_prefill_rows)
            if self.watermark is not None and num_prefill_rows > 0
            else None
        )

        mask_rows = [i for i, r in enumerate(reqs) if r.return_sampling_mask]
        capture_rows = [
            j
            for j, i in enumerate(mask_rows)
            if reqs[i].sampling_logprobs_mode == "support"
        ]
        if mask_rows:
            # One copy for both int64 lists.
            device_rows = async_h2d(
                mask_rows + capture_rows, dtype=torch.int64, device=self.device
            )
            self.sampling_mask_batch_indices = device_rows[: len(mask_rows)]
            self.sampling_support_logprobs_capture_indices = (
                device_rows[len(mask_rows) :] if capture_rows else None
            )
        else:
            self.sampling_mask_batch_indices = None
            self.sampling_support_logprobs_capture_indices = None
        self.sampling_mask_top_ks = (
            [r.sampling_params.top_k if r.return_sampling_mask else 1 for r in reqs]
            if mask_rows
            else None
        )

        self.reqs = reqs
        self._greedy_row_indices = None
        self._temp_only_row_indices = None
        self._truncated_row_indices = None
        self._trunc_need_top_p = False
        self._trunc_need_top_k = False
        self._trunc_need_min_p = False
        self._trunc_max_top_k = None
        self._trunc_active_top_p_row_indices = None
        self._trunc_active_top_k_row_indices = None
        self._active_top_p_row_indices = None
        self._active_top_k_row_indices = None
        self._active_row_stride = None

        self.facts = msgspec.structs.replace(
            self.facts,
            grammar=self.grammars is not None,
            watermark=self.watermark is not None,
            penalties=self.penalties is not None,
            logit_bias=self.logit_bias is not None,
            custom_logit_processor=has_custom_logit_processor,
            sanitize=envs.SGLANG_SANITIZE_NAN_LOGITS.get(),
            seeded=self.sampling_seeds is not None,
        )

    def copy_for_forward(self):
        if type(self) is SamplingBatchInfo:
            # The same fields as dataclasses.replace (no __post_init__, no init=False
            # field), without a keyword __init__ call per forward.
            try:
                values = _FIELD_GETTER(self.__dict__)
            except KeyError:
                return dataclasses.replace(self)
            new = object.__new__(SamplingBatchInfo)
            new.__dict__.update(zip(_FIELD_NAMES, values))
            return new
        return dataclasses.replace(self)


_FIELD_NAMES = tuple(f.name for f in dataclasses.fields(SamplingBatchInfo))
_FIELD_GETTER = operator.itemgetter(*_FIELD_NAMES)
