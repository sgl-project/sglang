from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.sampling.synthid import MAX_CHAIN_WIDTH
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.async_probe import sanitize_nan_logits
from sglang.srt.utils.device import async_h2d, is_cuda, is_npu, rows_where

from ..batch_layout import seed_and_commit_masks
from ..config import SYNTHID_CONFIG_FIELDS, WatermarkRequestConfig
from ..interface import SampleWatermark, VerifyWatermark
from .algorithm import SynthIDConfig
from .watermark import FilterProbs, SynthIDWatermark

if TYPE_CHECKING:
    from sglang.srt.arg_groups.fields.exec_ import ExecFeatures
    from sglang.srt.arg_groups.model_override_base import ResolvingConfig
    from sglang.srt.managers.req import Req
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.sampling.verify_accept import VerifyAccept
    from sglang.srt.sampling.verify_rows import VerifyRows


class SynthIDRows(msgspec.Struct, frozen=True):
    # Batch indices of the watermarked rows, int64 on the batch device.
    indices: torch.Tensor
    candidates_host: list[bool]

    def __repr__(self) -> str:
        return f"SynthIDRows(rows={len(self.candidates_host)!r})"

    @property
    def all_on(self) -> bool:
        return self.indices.shape[0] == len(self.candidates_host)

    def take(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor if self.all_on else tensor[self.indices]

    @property
    def take_index(self) -> Optional[torch.Tensor]:
        return None if self.all_on else self.indices


def _resolve_enabled(
    config: Optional[WatermarkRequestConfig],
    *,
    server_enabled: bool,
    default_enabled: bool,
    enforce_all: bool,
) -> bool:
    if config is None:
        enabled = default_enabled or enforce_all
    else:
        if config.key is not None or config.context_window is not None:
            raise ValueError(
                "request watermark key and context_window are not supported "
                "with --watermark-algorithm synthid"
            )
        if config.enabled is None:
            raise ValueError("request watermark must set enabled")
        if not config.enabled and enforce_all:
            raise ValueError(
                "request watermark enabled=false is not allowed when the "
                "server sets watermark enforce_all"
            )
        enabled = config.enabled
    if enabled and not server_enabled:
        raise ValueError(
            "request watermarking requires the server to enable --enable-watermark"
        )
    return enabled


NUM_POOL_FIELDS = 1


def pool_values(request: Req, *, features: ExecFeatures) -> tuple[bool, tuple[int]]:
    candidate = (
        _resolve_enabled(
            request.sampling_params.watermark,
            server_enabled=True,
            default_enabled=features.watermark_default_enabled,
            enforce_all=features.watermark_enforce_all,
        )
        and request.sampling_params.top_k > 1
    )
    return candidate, (int(candidate),)


def build_rows(values: torch.Tensor, candidates_host: list[bool]) -> SynthIDRows:
    return SynthIDRows(
        indices=rows_where(values[0] != 0, sum(candidates_host)),
        candidates_host=candidates_host,
    )


class SynthIDPrefill(msgspec.Struct, frozen=True):
    # Batch indices of the watermarked rows whose prefill completes, on the batch
    # device, and the tokens each one's request already generated; None when no
    # watermarked row seeds.
    seed_rows: Optional[torch.Tensor]
    replay_token_ids: list[list[int]]
    # Batch indices of the watermarked rows that commit, every one but the
    # unfinished prefill chunks; None when every watermarked row commits.
    commit_rows: Optional[torch.Tensor]

    def __repr__(self) -> str:
        return f"SynthIDPrefill(seeds={len(self.replay_token_ids)!r})"


def build_prefill(
    rows: SynthIDRows,
    reqs: Sequence[Req],
    num_prefill_rows: int,
    *,
    features: ExecFeatures,
) -> Optional[SynthIDPrefill]:
    seeds, commits = seed_and_commit_masks(reqs, num_prefill_rows)
    watermarked = [
        index for index, candidate in enumerate(rows.candidates_host) if candidate
    ]
    seed_rows = [index for index in watermarked if seeds[index]]
    commit_rows = [index for index in watermarked if commits[index]]
    all_commit = len(commit_rows) == len(watermarked)
    if not seed_rows and all_commit:
        return None
    device = rows.indices.device
    return SynthIDPrefill(
        seed_rows=(
            async_h2d(seed_rows, dtype=torch.int64, device=device)
            if seed_rows
            else None
        ),
        replay_token_ids=[list(reqs[index].output_ids) for index in seed_rows],
        commit_rows=(
            None
            if all_commit
            else async_h2d(commit_rows, dtype=torch.int64, device=device)
        ),
    )


def request_enabled(sampling_params: SamplingParams, *, features: ExecFeatures) -> bool:
    return _resolve_enabled(
        sampling_params.watermark,
        server_enabled=features.enable_watermark,
        default_enabled=features.watermark_default_enabled,
        enforce_all=features.watermark_enforce_all,
    )


def _synthid_config(cfg: ExecFeatures | ResolvingConfig) -> SynthIDConfig:
    optional = {
        name: getattr(cfg, f"watermark_{name}")
        for name in SYNTHID_CONFIG_FIELDS
        if name != "keys" and getattr(cfg, f"watermark_{name}") is not None
    }
    return SynthIDConfig(keys=tuple(cfg.watermark_keys), **optional)


def make_engine(
    features: ExecFeatures,
    *,
    max_num_reqs: int,
    max_contexts_per_req: int,
    vocab_size: int,
    device: str,
) -> SynthIDEngine:
    watermark = SynthIDWatermark(_synthid_config(features), max_num_reqs, device)
    return SynthIDEngine(
        watermark,
        # At TP > 1 the stock sampler all-reduces token ids under
        # SGLANG_SYNC_TOKEN_IDS_ACROSS_TP or with grammars; the fused sample
        # bypasses the stock sampler.
        allow_fused_sample=get_parallel().tp_size == 1 and watermark.can_fuse_sample(),
    )


class SynthIDEngine:
    def __init__(
        self, watermark: SynthIDWatermark, *, allow_fused_sample: bool
    ) -> None:
        self.watermark = watermark
        self.allow_fused_sample = allow_fused_sample

    def handoff_settings(self, features: ExecFeatures) -> dict[str, object]:
        return {
            name: getattr(self.watermark.config, name) for name in SYNTHID_CONFIG_FIELDS
        }

    def seed_disagg_decode(self, reqs: Sequence[Req], features: ExecFeatures) -> None:
        state = self.watermark.state
        slots = async_h2d(
            [req.kv.req_pool_idx for req in reqs],
            dtype=torch.int64,
            device=state.context.device,
        )
        state.seed(slots, [req.output_ids for req in reqs])

    def bind_sample(self, forward_batch: ForwardBatch) -> Optional[SynthIDSample]:
        rows = forward_batch.sampling_info.watermark
        if rows is None:
            return None
        return SynthIDSample(
            self.watermark,
            rows,
            forward_batch,
            allow_fused_sample=self.allow_fused_sample,
        )

    def bind_verify(self, rows: Optional[SynthIDRows]) -> Optional[SynthIDVerify]:
        if rows is None:
            return None
        return SynthIDVerify(self.watermark, rows)


def _request_filter(
    sampling_info: SamplingBatchInfo, rows: SynthIDRows, *, width: int = 1
) -> Optional[FilterProbs]:
    """The watermarked rows' request top-k, top-p, and min-p, each repeated
    ``width`` times, as the stock sampler applies them."""
    if not sampling_info.facts.truncates:
        return None

    # lazy: sampling_batch_info imports this module, and the stock sampler it.
    from sglang.srt.layers.sampler import top_k_top_p_min_p_filter_sorted_probs_torch

    def per_row(values: torch.Tensor) -> torch.Tensor:
        values = rows.take(values)
        return values if width == 1 else values.repeat_interleave(width)

    top_ks = per_row(sampling_info.top_ks)
    top_ps = per_row(sampling_info.top_ps)
    min_ps = per_row(sampling_info.min_ps)

    def filter_probs(probs: torch.Tensor) -> torch.Tensor:
        probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
        top_k_top_p_min_p_filter_sorted_probs_torch(
            probs_sort, top_ks, top_ps, min_ps, sampling_info.facts.need_min_p
        )
        filtered = torch.zeros_like(probs).scatter_(1, probs_idx, probs_sort)
        return filtered / filtered.sum(dim=-1, keepdim=True)

    return filter_probs


class SynthIDSample(SampleWatermark):
    def __init__(
        self,
        watermark: SynthIDWatermark,
        rows: SynthIDRows,
        forward_batch: ForwardBatch,
        *,
        allow_fused_sample: bool,
    ) -> None:
        self.watermark = watermark
        self.rows = rows
        self.forward_batch = forward_batch
        self.allow_fused_sample = allow_fused_sample
        # apply runs the request filters of every row it watermarks.
        self.request_filtered_rows = rows.indices

    def sample_if_fused(
        self, logits: torch.Tensor, *, keep_logits: bool
    ) -> Optional[torch.Tensor]:
        if not self._can_fuse(keep_logits):
            return None
        slots, temperatures = self._seed_sanitize_and_take(logits)
        return self.watermark.sample(logits, temperatures, slots)

    def apply(
        self, logits: torch.Tensor, *, keep_logits: bool
    ) -> Optional[torch.Tensor]:
        logprob_logits = logits.clone() if keep_logits else None
        slots, temperatures = self._seed_sanitize_and_take(logits)
        self.watermark.apply(
            logits,
            temperatures,
            slots,
            rows=self.rows.take_index,
            filter_probs=_request_filter(self.forward_batch.sampling_info, self.rows),
        )
        return logprob_logits

    def _seed_sanitize_and_take(
        self, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Seed the rows whose prefill completes, sanitize ``logits``, and
        return the watermarked rows' slots and temperatures."""
        forward_batch = self.forward_batch
        rows = self.rows
        req_pool_indices = forward_batch.req_pool_indices[: logits.shape[0]]
        prefill = forward_batch.sampling_info.watermark_prefill
        if prefill is not None and prefill.seed_rows is not None:
            self.watermark.state.seed(
                req_pool_indices[prefill.seed_rows], prefill.replay_token_ids
            )
        slots = rows.take(req_pool_indices)
        temperatures = rows.take(forward_batch.sampling_info.temperatures)
        # The stock sampler sanitizes too, but after the candidate top-k here.
        sanitize_nan_logits(logits, "watermark: next_token_logits")
        return slots, temperatures

    def commit(self, token_ids: torch.Tensor) -> None:
        req_pool_indices = self.forward_batch.req_pool_indices[: token_ids.shape[0]]
        prefill = self.forward_batch.sampling_info.watermark_prefill
        if prefill is None or prefill.commit_rows is None:
            self.watermark.state.commit(
                self.rows.take(req_pool_indices), self.rows.take(token_ids)
            )
        elif prefill.commit_rows.numel() > 0:
            self.watermark.state.commit(
                req_pool_indices[prefill.commit_rows], token_ids[prefill.commit_rows]
            )

    def _can_fuse(self, keep_logits: bool) -> bool:
        sampling_info = self.forward_batch.sampling_info
        return (
            self.allow_fused_sample
            and self.rows.all_on
            and not keep_logits
            and not sampling_info.facts.truncates
            and not sampling_info.facts.seeded
            and sampling_info.sampling_mask_batch_indices is None
            # The fused sample skips the stages after the watermark.
            and not sampling_info.facts.custom_logit_processor
        )


class SynthIDVerify(VerifyWatermark):
    def __init__(self, watermark: SynthIDWatermark, rows: SynthIDRows) -> None:
        self.watermark = watermark
        self.rows = rows
        # apply runs the request filters of every row it watermarks.
        self.request_filtered_rows = rows.indices
        # Set by apply, read by commit.
        self._req_pool_indices: Optional[torch.Tensor] = None

    def apply(
        self,
        logits: torch.Tensor,
        *,
        sampling_info: SamplingBatchInfo,
        req_pool_indices: torch.Tensor,
        verify_rows: VerifyRows,
        keep_logits: bool,
    ) -> torch.Tensor:
        if keep_logits:
            logits = logits.clone()
        # As in SynthIDSample.apply: the candidate top-k reads these logits.
        sanitize_nan_logits(logits, "watermark: verify logits")
        rows = self.rows
        self._req_pool_indices = req_pool_indices
        self.watermark.apply_verify(
            logits,
            rows.take(sampling_info.temperatures),
            rows.take(req_pool_indices),
            rows.take(verify_rows.draft_tokens),
            request_rows=rows.take_index,
            filter_probs=_request_filter(sampling_info, rows, width=verify_rows.width),
        )
        return logits

    def commit(self, accept: VerifyAccept) -> None:
        rows = self.rows
        self.watermark.state.commit(
            rows.take(self._req_pool_indices),
            rows.take(accept.accept_tokens()),
            rows.take(accept.accept_lens),
        )


def check_server_args(cfg: ResolvingConfig) -> None:
    if cfg.watermark_keys is None:
        raise ValueError("--watermark-algorithm synthid requires watermark config keys")
    # SynthIDConfig validates the keys and the other fields.
    _synthid_config(cfg)
    if not is_cuda() and not is_npu():
        raise ValueError(
            "--watermark-algorithm synthid requires NVIDIA CUDA or Ascend NPU"
        )
    if cfg.rl_on_policy_target is not None:
        raise ValueError(
            "--watermark-algorithm synthid is incompatible with "
            "--rl-on-policy-target: it changes the sampling distribution"
        )
    if envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get():
        raise ValueError(
            "--watermark-algorithm synthid is not supported with "
            "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION"
        )
    if cfg.speculative_algorithm is None:
        return
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algorithm = SpeculativeAlgorithm.from_string(cfg.speculative_algorithm)
    if cfg.speculative_algorithm in ("EAGLE", "EAGLE3"):
        if (
            cfg.speculative_eagle_topk != 1
            or cfg.speculative_accept_threshold_single != 1.0
            or cfg.speculative_accept_threshold_acc != 1.0
        ):
            raise ValueError(
                "SynthID with EAGLE or EAGLE3 requires --speculative-eagle-topk 1 "
                "and acceptance thresholds of 1"
            )
    elif not algorithm.supports_watermark_block_verify():
        raise ValueError(
            f"--watermark-algorithm synthid does not support speculative algorithm {algorithm.name}"
        )
    from sglang.srt.arg_groups.model_override_base import record_of
    from sglang.srt.arg_groups.overrides import max_speculative_num_draft_tokens

    max_draft_tokens = max_speculative_num_draft_tokens(record_of(cfg))
    if max_draft_tokens is None or max_draft_tokens > MAX_CHAIN_WIDTH:
        raise ValueError(
            "--watermark-algorithm synthid supports at most "
            f"{MAX_CHAIN_WIDTH} --speculative-num-draft-tokens"
        )
