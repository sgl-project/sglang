"""The Aaronson-Gumbel watermark behind ``interface``'s contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import torch

from sglang.srt.utils.device import async_h2d

from ..batch_layout import seed_and_commit_masks
from ..config import (
    MAX_WATERMARK_CONTEXT_WINDOW,
    MAX_WATERMARKED_CONTEXTS_PER_REQUEST,
    WatermarkRequestConfig,
    parse_watermark_key,
)
from ..interface import DraftWatermarkCoupler, SampleWatermark, VerifyWatermark
from .detector import hash_context
from .state import DraftWatermarkBuffers, WatermarkState

if TYPE_CHECKING:
    from sglang.srt.arg_groups.fields.exec_ import ExecFeatures
    from sglang.srt.arg_groups.model_override_base import ResolvingConfig
    from sglang.srt.managers.req import Req
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.sampling.verify_accept import VerifyAccept


def _as_signed_int32(value: int) -> int:
    return value if value < (1 << 31) else value - (1 << 32)


class GumbelRows(msgspec.Struct, frozen=True):
    keys: torch.Tensor
    context_windows: torch.Tensor
    enabled: torch.Tensor
    candidates_host: list[bool]

    def __repr__(self) -> str:
        return f"GumbelRows(rows={len(self.candidates_host)!r})"


def resolve_watermark_request(
    config: Optional[WatermarkRequestConfig],
    *,
    server_enabled: bool,
    default_key: Optional[str],
    default_context_window: int,
    default_enabled: bool,
    enforce_all: bool,
) -> tuple[Optional[str], int, bool]:
    context_window = (
        config.context_window
        if config is not None and config.context_window is not None
        else default_context_window
    )
    if config is not None and config.context_window is not None:
        if config.context_window > default_context_window:
            raise ValueError(
                "request watermark context_window cannot exceed the server's "
                "watermark context_window"
            )

    if config is None:
        enabled = default_enabled or enforce_all
        request_key = None
    else:
        if config.enabled is False:
            if config.key is not None:
                raise ValueError(
                    "request watermark key cannot be combined with enabled=false"
                )
            if enforce_all:
                raise ValueError(
                    "request watermark enabled=false is not allowed when the "
                    "server sets watermark enforce_all"
                )
            return None, context_window, False
        enabled = config.enabled is True or config.key is not None
        request_key = config.key
        if not enabled:
            raise ValueError("request watermark must set enabled or key")

    if not enabled:
        return None, context_window, False
    if not server_enabled:
        raise ValueError(
            "request watermarking requires the server to enable --enable-watermark"
        )
    resolved_key = request_key if request_key is not None else default_key
    if resolved_key is None:
        raise ValueError(
            "request watermark enabled=true requires a server default key or "
            "request key"
        )
    return resolved_key, context_window, True


# The fields a request keeps in `SamplingParamsPool`: its int64 key as (low, high)
# int32 halves, its context window, and whether it is enabled.
NUM_POOL_FIELDS = 4
_KEY_LO, _KEY_HI, _CONTEXT_WINDOW, _ENABLED = range(NUM_POOL_FIELDS)


def pool_values(
    request: Req, *, features: ExecFeatures
) -> tuple[bool, tuple[int, int, int, int]]:
    key, context_window, request_enabled = resolve_watermark_request(
        request.sampling_params.watermark,
        server_enabled=True,
        default_key=features.watermark_key,
        default_context_window=features.watermark_context_window,
        default_enabled=features.watermark_default_enabled,
        enforce_all=features.watermark_enforce_all,
    )
    key_value = parse_watermark_key(key) if key is not None else 0
    candidate = request_enabled and request.sampling_params.top_k > 1
    return candidate, (
        _as_signed_int32(key_value & 0xFFFFFFFF),
        key_value >> 32,
        context_window,
        int(request_enabled),
    )


def build_rows(values: torch.Tensor, candidates_host: list[bool]) -> GumbelRows:
    keys = torch.stack((values[_KEY_LO], values[_KEY_HI]), dim=1)
    return GumbelRows(
        keys=keys.view(torch.int64).view(-1),
        context_windows=values[_CONTEXT_WINDOW],
        enabled=values[_ENABLED].bool(),
        candidates_host=candidates_host,
    )


class GumbelPrefill(msgspec.Struct, frozen=True):
    # Per batch row, the fill tail a row whose prefill completes seeds its context
    # from; None for every other row.
    prompt_tails: list[Optional[list[int]]]
    # Per batch row, the contexts a retracted request already watermarked, for
    # the seeded rows; None without a seeded retracted request.
    histories: Optional[list[Optional[list[int]]]]
    # Batch rows that commit, every row but the unfinished prefill chunks; None
    # when every row commits.
    commit_rows: Optional[torch.Tensor]

    def __repr__(self) -> str:
        return f"GumbelPrefill(rows={len(self.prompt_tails)!r})"


def build_prefill(
    rows: GumbelRows,
    reqs: Sequence[Req],
    num_prefill_rows: int,
    *,
    features: ExecFeatures,
) -> GumbelPrefill:
    seeds, commits = seed_and_commit_masks(reqs, num_prefill_rows)
    context_window = features.watermark_context_window
    histories = [
        (
            _retracted_context_hashes(req, features)
            if seed and req.retracted_stain
            else None
        )
        for seed, req in zip(seeds, reqs)
    ]
    return GumbelPrefill(
        prompt_tails=[
            list(req.get_fill_ids()[-context_window:]) if seed else None
            for seed, req in zip(seeds, reqs)
        ],
        histories=histories if any(h is not None for h in histories) else None,
        commit_rows=(
            None
            if all(commits)
            else async_h2d(
                [index for index, commit in enumerate(commits) if commit],
                dtype=torch.int64,
                device=rows.keys.device,
            )
        ),
    )


def _retracted_context_hashes(req: Req, features: ExecFeatures) -> list[int]:
    """The distinct contexts the retracted request watermarked, in order, at most
    ``MAX_WATERMARKED_CONTEXTS_PER_REQUEST``; ``init_from_prompt`` keeps as many
    as the state holds."""
    request_config = req.sampling_params.watermark
    _, context_window, request_enabled = resolve_watermark_request(
        request_config,
        server_enabled=True,
        default_key=features.watermark_key,
        default_context_window=features.watermark_context_window,
        default_enabled=features.watermark_default_enabled,
        enforce_all=features.watermark_enforce_all,
    )
    if not request_enabled or req.sampling_params.top_k <= 1:
        return []

    token_ids = list(req.origin_input_ids) + list(req.output_ids)
    seen = set()
    history = []
    for position in range(len(req.origin_input_ids), len(token_ids)):
        context = token_ids[max(0, position - context_window) : position]
        if not context:
            continue
        context_hash = hash_context(context)
        if context_hash in seen:
            continue
        seen.add(context_hash)
        history.append(_as_signed_int32(context_hash))
        if len(history) == MAX_WATERMARKED_CONTEXTS_PER_REQUEST:
            break
    return history


def request_enabled(sampling_params: SamplingParams, *, features: ExecFeatures) -> bool:
    _, _, enabled = resolve_watermark_request(
        sampling_params.watermark,
        server_enabled=features.enable_watermark,
        default_key=features.watermark_key,
        default_context_window=features.watermark_context_window,
        default_enabled=features.watermark_default_enabled,
        enforce_all=features.watermark_enforce_all,
    )
    return enabled


def make_engine(
    features: ExecFeatures,
    *,
    max_num_reqs: int,
    max_contexts_per_req: int,
    vocab_size: int,
    device: str,
) -> GumbelEngine:
    state = WatermarkState(
        max_num_reqs=max_num_reqs,
        context_window=features.watermark_context_window,
        max_contexts_per_req=max_contexts_per_req,
        vocab_size=vocab_size,
        key_b=features.watermark_key_b,
        mixing_probability=features.watermark_mixing_probability,
        max_probability=features.watermark_max_probability,
        device=device,
    )
    return GumbelEngine(state)


class GumbelDraftCoupler(DraftWatermarkCoupler):
    def __init__(
        self, state: WatermarkState, max_bs: int, *, max_steps: int = 16
    ) -> None:
        self.state = state
        self.buffers: DraftWatermarkBuffers = state.alloc_draft_buffers(
            max_bs, max_steps=max_steps
        )
        self._dirty = False
        self._last_bs = 0

    def stage(
        self,
        req_pool_indices: torch.Tensor,
        sampling_info: Optional[SamplingBatchInfo],
    ) -> bool:
        rows = None if sampling_info is None else sampling_info.watermark
        bs = req_pool_indices.shape[0]
        assert bs <= self.buffers.prefix.shape[0], (
            f"batch size {bs} exceeds draft watermark buffer capacity "
            f"{self.buffers.prefix.shape[0]}"
        )
        if isinstance(rows, GumbelRows):
            self.state.stage_draft_buffers(
                self.buffers,
                req_pool_indices,
                sampling_info,
                rows.keys,
                rows.context_windows,
                rows.enabled,
            )
            if bs < self._last_bs:
                self.buffers.active[bs : self._last_bs].zero_()
            self._last_bs = bs
            self._dirty = True
            return True
        if self._dirty:
            self.buffers.active.zero_()
            self._last_bs = 0
            self._dirty = False
        return False

    def select_topk1(
        self,
        logits: torch.Tensor,
        *,
        positions: Optional[torch.Tensor],
        draft_tokens: Optional[torch.Tensor],
        draft_token_column: int,
        step: int,
        drafted_tokens: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.sampling.textseal_selector import (
            compute_draft_watermark_prefix_triton,
        )
        from sglang.kernels.ops.speculative.topk1 import (
            draft_topk1_watermark_postprocess,
        )

        bs = logits.shape[0]
        assert bs <= self.buffers.prefix.shape[0], (
            f"batch size {bs} exceeds draft watermark buffer capacity "
            f"{self.buffers.prefix.shape[0]}"
        )
        if drafted_tokens is None:
            assert step < self.buffers.dtok.shape[1], (
                f"draft step {step} exceeds dtok width {self.buffers.dtok.shape[1]}"
            )
        src_drafted = (
            drafted_tokens if drafted_tokens is not None else self.buffers.dtok[:bs]
        )
        compute_draft_watermark_prefix_triton(
            self.buffers,
            src_drafted if step > 0 else None,
            step,
            self.buffers.prefix[:bs],
            bs=bs,
        )
        topk_p, topk_index = draft_topk1_watermark_postprocess(
            logits,
            positions,
            draft_tokens,
            draft_token_column,
            self.buffers.prefix[:bs],
            self.buffers.active[:bs],
            self.buffers.temps[:bs],
        )
        if drafted_tokens is None:
            self.buffers.dtok[:bs, step].copy_(topk_index.reshape(-1))
        return topk_p, topk_index


class GumbelEngine:
    def __init__(self, state: WatermarkState) -> None:
        self.state = state

    def bind_sample(self, forward_batch: ForwardBatch) -> Optional[GumbelSample]:
        rows = forward_batch.sampling_info.watermark
        if rows is None:
            return None
        return GumbelSample(self.state, rows, forward_batch)

    def bind_verify(
        self, rows: Optional[GumbelRows], *, full_mask: bool
    ) -> Optional[GumbelVerify]:
        if rows is None:
            return None
        return GumbelVerify(self.state, rows, full_mask)

    def make_draft_coupler(
        self, max_bs: int, *, max_steps: int = 16
    ) -> Optional[GumbelDraftCoupler]:
        if not self.state.token_ids.is_cuda:
            return None
        return GumbelDraftCoupler(self.state, max_bs, max_steps=max_steps)


class GumbelSample(SampleWatermark):
    def __init__(
        self, state: WatermarkState, rows: GumbelRows, forward_batch: ForwardBatch
    ) -> None:
        self.state = state
        self.rows = rows
        self.forward_batch = forward_batch

    def apply(
        self, logits: torch.Tensor, *, keep_logits: bool
    ) -> Optional[torch.Tensor]:
        forward_batch = self.forward_batch
        logprob_logits = logits.clone() if keep_logits else None
        req_pool_indices = forward_batch.req_pool_indices[: logits.shape[0]]
        prefill = forward_batch.sampling_info.watermark_prefill
        if prefill is not None:
            self.state.init_from_prompt(
                req_pool_indices, prefill.prompt_tails, prefill.histories
            )
        self.state.force(
            logits,
            req_pool_indices,
            forward_batch.sampling_info,
            self.rows.keys,
            self.rows.context_windows,
            self.rows.enabled,
        )
        return logprob_logits

    def commit(self, token_ids: torch.Tensor) -> None:
        req_pool_indices = self.forward_batch.req_pool_indices[: token_ids.shape[0]]
        prefill = self.forward_batch.sampling_info.watermark_prefill
        if prefill is None or prefill.commit_rows is None:
            self.state.append(req_pool_indices, token_ids)
        elif prefill.commit_rows.numel() > 0:
            self.state.append(
                req_pool_indices[prefill.commit_rows], token_ids[prefill.commit_rows]
            )


class GumbelVerify(VerifyWatermark):
    """One verify's forcing."""

    def __init__(
        self, state: WatermarkState, rows: GumbelRows, full_mask: bool
    ) -> None:
        self.state = state
        self.rows = rows
        self.full_mask = full_mask
        # (req_pool_indices, context_hashes, selected) of the applied verify.
        self._forced: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def apply(
        self,
        logits: torch.Tensor,
        *,
        sampling_info: SamplingBatchInfo,
        req_pool_indices: torch.Tensor,
        draft_tokens: torch.Tensor,
        positions: torch.Tensor,
        draft_token_num: int,
        custom_mask: Optional[torch.Tensor],
        keep_logits: bool,
    ) -> torch.Tensor:
        if keep_logits:
            logits = logits.clone()
        if custom_mask is None:
            batch_size = draft_tokens.shape[0]
            custom_mask = self.state.chain_mask(draft_token_num)[:batch_size].reshape(
                -1
            )
            draft_tokens = draft_tokens.reshape(-1)
            positions = positions.reshape(-1)
        if logits.is_cuda:
            context_hashes, selected = self.state.force_speculative_from_tree(
                logits=logits,
                req_pool_indices=req_pool_indices,
                draft_tokens=draft_tokens,
                custom_mask=custom_mask,
                positions=positions,
                sampling_info=sampling_info,
                draft_token_num=draft_token_num,
                full_mask=self.full_mask,
                keys=self.rows.keys,
                context_windows=self.rows.context_windows,
                watermark_enabled=self.rows.enabled,
            )
        else:
            contexts, context_lengths = self.state.speculative_contexts(
                req_pool_indices=req_pool_indices,
                draft_tokens=draft_tokens,
                custom_mask=custom_mask,
                positions=positions,
                draft_token_num=draft_token_num,
                full_mask=self.full_mask,
                context_windows=self.rows.context_windows,
            )
            context_hashes, selected = self.state.force_speculative(
                logits=logits,
                req_pool_indices=req_pool_indices,
                contexts=contexts,
                context_lengths=context_lengths,
                sampling_info=sampling_info,
                draft_token_num=draft_token_num,
                keys=self.rows.keys,
                watermark_enabled=self.rows.enabled,
            )
        self._forced = (req_pool_indices, context_hashes, selected)
        return logits

    def commit(self, accept: VerifyAccept) -> None:
        req_pool_indices, context_hashes, selected = self._forced
        self.state.record_speculative(
            req_pool_indices,
            context_hashes,
            selected,
            accept.accept_rows(),
            accept.accept_lens,
        )
        self.state.append_speculative(
            req_pool_indices, accept.accept_tokens(), accept.accept_lens
        )


def check_server_args(cfg: ResolvingConfig) -> None:
    if cfg.watermark_key is not None:
        parse_watermark_key(cfg.watermark_key)
    if cfg.watermark_key_b is not None:
        parse_watermark_key(cfg.watermark_key_b)
    if (
        isinstance(cfg.watermark_context_window, bool)
        or not isinstance(cfg.watermark_context_window, int)
        or not 1 <= cfg.watermark_context_window <= MAX_WATERMARK_CONTEXT_WINDOW
    ):
        raise ValueError("watermark context_window must be an integer from 1 to 64")
    if cfg.watermark_key_b is not None and cfg.watermark_key is None:
        raise ValueError("watermark key_b requires a server key")
    if not 0 < cfg.watermark_mixing_probability < 1:
        raise ValueError(
            "watermark mixing_probability must be strictly between 0 and 1"
        )
    if cfg.watermark_key_b is None and cfg.watermark_mixing_probability != 0.5:
        raise ValueError("watermark mixing_probability requires key_b")
    if not 0 < cfg.watermark_max_probability <= 1:
        raise ValueError(
            "watermark max_probability must be greater than 0 and at most 1"
        )
    if (
        cfg.watermark_default_enabled or cfg.watermark_enforce_all
    ) and cfg.watermark_key is None:
        raise ValueError(
            "watermark default_enabled and enforce_all require a server key"
        )
    if cfg.speculative_use_rejection_sampling:
        raise ValueError(
            "--enable-watermark is incompatible with "
            "--speculative-use-rejection-sampling"
        )
