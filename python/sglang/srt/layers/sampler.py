import logging
import os
from functools import partial
from types import SimpleNamespace
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn

from sglang._lazy_import import LazyImport
from sglang.kernels.ops.sampling import argmax as sampler_argmax
from sglang.kernels.ops.sampling import softmax as sampler_softmax
from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32
from sglang.srt.arg_groups.choices import BUILT_IN_SAMPLING_BACKENDS
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
)
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskOutput,
    SamplingMaskStatus,
)
from sglang.srt.layers.logprob_processor import (
    OutputLogprobProcessor,
)
from sglang.srt.runtime_context import get_exec, get_parallel, get_server_args
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import _SAMPLING_EPS, TOP_K_ALL
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import get_bool_env_var
from sglang.srt.utils.device import (
    async_h2d,
    is_cuda,
    is_gfx1250_supported,
    is_hip,
    is_musa,
    is_npu,
    is_xpu,
)

if is_cuda():
    from sglang.srt.layers.sampling_renorm import (
        top_k_renorm_prob,
        top_p_renorm_prob,
    )

    # Resolved on first call: CUDA builds without FlashInfer must still import
    # this module; they default to the pytorch sampling backend.
    min_p_sampling_from_probs = LazyImport(
        "flashinfer.sampling", "min_p_sampling_from_probs"
    )
    top_k_top_p_sampling_from_probs = LazyImport(
        "flashinfer.sampling", "top_k_top_p_sampling_from_probs"
    )

if is_musa() or is_xpu():
    from sgl_kernel import (
        min_p_sampling_from_probs,
        top_k_top_p_sampling_from_probs,
    )

    from sglang.srt.layers.sampling_renorm import (
        top_k_renorm_prob,
        top_p_renorm_prob,
    )

_is_hip = is_hip()
_use_aiter = use_aiter()
if _use_aiter:
    from aiter import greedy_sample as _aiter_greedy_sample

# The aiter greedy_sample kernel can return an out-of-range token id (== vocab_size,
# e.g. 151666 for MiniCPM-V) for all-NaN / all -inf logit rows on ROCm, which decodes
# to an empty string and breaks downstream consumers. Set this to 1 to fall back to
# torch.argmax (which always returns a valid index). Default off so behavior is
# unchanged elsewhere.
_disable_aiter_greedy_sample = (
    get_bool_env_var("SGLANG_DISABLE_AITER_GREEDY_SAMPLE") or is_gfx1250_supported()
)

if is_npu():
    import torch_npu
    from sgl_kernel_npu.operators import sampler as npu_sampler_ops

logger = logging.getLogger(__name__)

SYNC_TOKEN_IDS_ACROSS_TP = envs.SGLANG_SYNC_TOKEN_IDS_ACROSS_TP.get()
SGLANG_RETURN_ORIGINAL_LOGPROB = get_bool_env_var("SGLANG_RETURN_ORIGINAL_LOGPROB")
_CUSTOM_SAMPLER_FACTORIES: Dict[str, Callable[[], "Sampler"]] = {}

_FAST_MIXED_VERIFY_ENV = "SGLANG_OPT_DSV41_FAST_MIXED_VERIFY"
_fast_mixed_verify_cache: Optional[tuple[str, bool]] = None


def _fast_mixed_verify_on() -> bool:
    global _fast_mixed_verify_cache
    raw = os.environ.get(_FAST_MIXED_VERIFY_ENV, "0")
    if _fast_mixed_verify_cache is not None and _fast_mixed_verify_cache[0] == raw:
        return _fast_mixed_verify_cache[1]
    enabled = raw.strip().lower() in ("1", "true", "yes", "on")
    _fast_mixed_verify_cache = (raw, enabled)
    return enabled


def _reset_fast_mixed_verify_cache() -> None:
    global _fast_mixed_verify_cache
    _fast_mixed_verify_cache = None


def attach_fast_mixed_sampling_metadata(
    sampling_info: SamplingBatchInfo,
    reqs,
    *,
    vocab_size: Optional[int] = None,
) -> None:
    """Populate precomputed row-partition indices on ``sampling_info`` purely from CPU ``reqs``."""
    bs = len(reqs)
    if bs <= 0:
        return
    resolved_vocab = int(
        vocab_size if vocab_size is not None else sampling_info.vocab_size
    )
    top_k_cap = min(TOP_K_ALL, resolved_vocab)

    greedy_idx: list[int] = []
    temp_only_idx: list[int] = []
    trunc_idx: list[int] = []
    trunc_top_ks: list[int] = []
    trunc_active_top_p_sub: list[int] = []
    trunc_active_top_k_sub: list[int] = []
    trunc_active_min_p_sub: list[int] = []

    for i, req in enumerate(reqs):
        sp = getattr(req, "sampling_params", None)
        if sp is None:
            return
        temp = float(sp.temperature)
        raw_top_k = int(sp.top_k)
        if temp <= 0.0 or temp < _SAMPLING_EPS or raw_top_k == 1:
            greedy_idx.append(i)
            continue
        top_p = float(sp.top_p)
        min_p = float(getattr(sp, "min_p", 0.0) or 0.0)
        req_top_p = 0.0 < top_p < 1.0
        req_top_k = 1 < raw_top_k < top_k_cap
        req_min_p = min_p > 0.0
        if req_top_p or req_top_k or req_min_p:
            sub_pos = len(trunc_idx)
            trunc_idx.append(i)
            trunc_top_ks.append(
                raw_top_k if 1 <= raw_top_k < resolved_vocab else resolved_vocab
            )
            if req_top_p:
                trunc_active_top_p_sub.append(sub_pos)
            if req_top_k:
                trunc_active_top_k_sub.append(sub_pos)
            if req_min_p:
                trunc_active_min_p_sub.append(sub_pos)
        else:
            temp_only_idx.append(i)

    k = len(trunc_idx)
    need_partial_top_p = 0 < len(trunc_active_top_p_sub) < k
    need_partial_top_k = 0 < len(trunc_active_top_k_sub) < k

    packed: list[int] = []
    g_end = len(greedy_idx)
    packed.extend(greedy_idx)
    t_end = g_end + len(temp_only_idx)
    packed.extend(temp_only_idx)
    r_end = t_end + k
    packed.extend(trunc_idx)
    p_end = r_end + (len(trunc_active_top_p_sub) if need_partial_top_p else 0)
    if need_partial_top_p:
        packed.extend(trunc_active_top_p_sub)
    k_end = p_end + (len(trunc_active_top_k_sub) if need_partial_top_k else 0)
    if need_partial_top_k:
        packed.extend(trunc_active_top_k_sub)

    device = torch.device(sampling_info.device)
    staged = async_h2d(packed, dtype=torch.int64, device=device) if packed else None
    empty = None
    if staged is None:
        empty = torch.empty(0, dtype=torch.int64, device=device)

    def _slice(start: int, end: int) -> torch.Tensor:
        if staged is None or start == end:
            return (
                empty
                if empty is not None
                else torch.empty(0, dtype=torch.int64, device=device)
            )
        return staged[start:end]

    sampling_info._greedy_row_indices = _slice(0, g_end)
    sampling_info._temp_only_row_indices = _slice(g_end, t_end)
    sampling_info._truncated_row_indices = _slice(t_end, r_end)
    sampling_info._trunc_need_top_p = len(trunc_active_top_p_sub) > 0
    sampling_info._trunc_need_top_k = len(trunc_active_top_k_sub) > 0
    sampling_info._trunc_need_min_p = len(trunc_active_min_p_sub) > 0
    sampling_info._trunc_max_top_k = max(trunc_top_ks) if trunc_top_ks else None
    sampling_info._trunc_active_top_p_row_indices = (
        _slice(r_end, p_end) if need_partial_top_p else None
    )
    sampling_info._trunc_active_top_k_row_indices = (
        _slice(p_end, k_end) if need_partial_top_k else None
    )
    if k == bs:
        sampling_info._active_row_stride = 1
        sampling_info._active_top_p_row_indices = (
            sampling_info._trunc_active_top_p_row_indices
        )
        sampling_info._active_top_k_row_indices = (
            sampling_info._trunc_active_top_k_row_indices
        )


def _trace_e2e_sampler(stage: str, **fields) -> None:
    if not envs.SGLANG_TRACE_SAMPLER_E2E.get():
        return
    try:
        parallel = get_parallel()
        rank = f"dp={parallel.attn_dp_rank} tp={parallel.tp_rank}"
    except Exception:
        rank = "rank=unknown"
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"SGLANG_TRACE_SAMPLER_E2E {rank} stage={stage} {details}", flush=True)


class _SamplingMaskCapture(NamedTuple):
    """Compact post-filter weights and their original batch-row mapping."""

    weights: torch.Tensor
    token_ids: Optional[torch.Tensor]
    selected_weight: Optional[torch.Tensor]
    batch_rows: torch.Tensor


def _select_sampling_mask_rows(
    tensor: torch.Tensor, batch_indices: torch.Tensor
) -> torch.Tensor:
    """Select opted-in rows, returning the input when every row opts in."""
    if batch_indices.numel() == tensor.shape[0]:
        return tensor
    return tensor.index_select(0, batch_indices)


class Sampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.tp_sync_group = get_parallel().tp_group.device_group
        self.cp_sync_group = None
        if is_dp_attention_enabled():
            self.tp_sync_group = get_parallel().attn_tp_group.device_group
            # Single-shard drafts may have no context-parallel group.
            if get_parallel().attn_cp_size > 1:
                self.cp_sync_group = get_parallel().attn_cp_group.device_group

        self.rl_on_policy_target = get_exec().deterministic.rl_on_policy_target
        # In RL on-policy mode, deterministic inference is automatically enabled.
        self.enable_deterministic = (
            get_exec().deterministic.enable_deterministic_inference
        )
        # In RL on-policy mode, we use log_softmax to compute logprobs to match the trainer.
        self.use_log_softmax_logprob = self.rl_on_policy_target is not None
        self.use_ascend_backend = get_exec().kernel.sampling_backend == "ascend"
        self.sampling_mask_max_tokens = get_exec().features.sampling_mask_max_tokens

        self.output_logprob_processor = OutputLogprobProcessor()

    def forward(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        return_logprob: bool,
        top_logprobs_nums: List[int],
        token_ids_logprobs: List[List[int]],
        positions: torch.Tensor,
        *,
        logprob_logits: Optional[torch.Tensor] = None,
    ):
        """Run a sampler & compute logprobs and update logits_output accordingly.

        Args:
            logits_output: The logits from the model forward, adjusted by every
                stage of `SamplingPipeline` before the sampler
            sampling_info: Metadata for sampling
            return_logprob: If set, store the output logprob information to
                logits_output
            top_logprobs_nums: Number of top lobprobs per sequence in a batch
            token_ids_logprobs: Per-sequence list of specific token IDs to retrieve
                logprobs for. Each element is a list of token IDs (or None) for one
                sequence in the batch. This is used in speculative decoding.
            positions: The positions of the tokens in the sequence. Used for seeded sampling
                to get the unique seed for each position.
            logprob_logits: Optional pre-watermark logits for returned log probabilities.
        """
        logits = logits_output.next_token_logits
        _trace_e2e_sampler(
            "forward_enter",
            logits_shape=tuple(logits.shape),
            all_greedy=sampling_info.facts.all_greedy,
        )

        if _is_hip and logits.shape[0] == 0:
            return torch.empty((0,), dtype=torch.int64, device=logits.device)

        target_logprobs = None
        if logprob_logits is not None:
            if sampling_info.facts.all_greedy or SGLANG_RETURN_ORIGINAL_LOGPROB:
                target_logprobs = torch.nn.functional.log_softmax(
                    logprob_logits, dim=-1
                )
            else:
                target_logprobs = torch.nn.functional.log_softmax(
                    logprob_logits / sampling_info.temperatures, dim=-1
                )
            target_logprobs.clamp_(min=torch.finfo(target_logprobs.dtype).min)
        sampling_mask_batch_indices = sampling_info.sampling_mask_batch_indices
        return_sampling_mask = sampling_mask_batch_indices is not None
        sampling_support_logprobs_capture_indices = (
            sampling_info.sampling_support_logprobs_capture_indices
        )
        sampling_mask_capture = None

        if sampling_info.facts.all_greedy:
            _trace_e2e_sampler("greedy_enter")
            if _use_aiter and not _disable_aiter_greedy_sample:
                batch_next_token_ids = torch.empty(
                    logits.shape[0], device=logits.device, dtype=torch.int32
                )
                _aiter_greedy_sample(batch_next_token_ids, logits)
            else:
                batch_next_token_ids = sampler_argmax(logits)
            _trace_e2e_sampler(
                "greedy_returned", output_shape=tuple(batch_next_token_ids.shape)
            )
            if return_logprob:
                original_logprobs = logprobs = torch.nn.functional.log_softmax(
                    logits, dim=-1
                )
        else:
            simple_sampling_case = not sampling_info.facts.truncates

            # If requested, cache original logprobs before temperature scaling.
            if (
                return_logprob
                and SGLANG_RETURN_ORIGINAL_LOGPROB
                and target_logprobs is None
            ):
                original_logprobs = torch.log_softmax(logits, dim=-1)

            # In RL on-policy mode, we use log_softmax to compute logprobs to match the trainer.
            logprobs_via_logsoftmax_kernel = None
            if self.rl_on_policy_target is not None:
                # TODO: use more inplace ops to save memory
                logits_div_temperature = (
                    logits.bfloat16().div(sampling_info.temperatures).bfloat16()
                )
                logprobs_via_logsoftmax_kernel = torch.log_softmax(
                    logits_div_temperature, dim=-1
                )
                del logits_div_temperature

            if self.use_ascend_backend:
                # Ascend backend: sample from logits directly.
                batch_next_token_ids, logprobs, sampling_mask_capture = (
                    self._forward_ascend_backend(
                        logits,
                        sampling_info,
                        simple_sampling_case,
                        return_logprob,
                        positions,
                    )
                )
            elif (
                self.use_log_softmax_logprob
                and self.enable_deterministic
                and simple_sampling_case
            ):
                # RL on-policy path: sample from logprobs to match the trainer.
                batch_next_token_ids = self._sample_from_logprobs(
                    logprobs_via_logsoftmax_kernel,
                    sampling_info,
                    positions,
                )
                if return_logprob and not SGLANG_RETURN_ORIGINAL_LOGPROB:
                    logprobs = logprobs_via_logsoftmax_kernel
            else:
                # Standard path: do softmax and sample from probs.
                if self.enable_deterministic:
                    logits.div_(sampling_info.temperatures)
                    # Deterministic inference must derive the returned logprobs
                    # from F.log_softmax — the same kernel prefill rescoring uses —
                    # not log(softmax(x)) below: the two disagree at ~1e-6 despite
                    # being mathematically equivalent, which breaks bitwise
                    # prefill/decode logprob alignment.
                    if (
                        return_logprob
                        and logprobs_via_logsoftmax_kernel is None
                        and not SGLANG_RETURN_ORIGINAL_LOGPROB
                        and target_logprobs is None
                    ):
                        logprobs_via_logsoftmax_kernel = (
                            torch.nn.functional.log_softmax(logits, dim=-1)
                        )
                    logits[:] = torch.softmax(logits, dim=-1)
                else:
                    # Temperature fused; the probs overwrite the logits in place.
                    sampler_softmax(logits, sampling_info.temperatures, out=logits)
                probs = logits

                batch_next_token_ids, sampling_mask_capture = self._sample_from_probs(
                    probs,
                    sampling_info,
                    positions,
                    simple_sampling_case,
                )
                if (
                    return_logprob
                    and not SGLANG_RETURN_ORIGINAL_LOGPROB
                    and target_logprobs is None
                ):
                    logprobs = (
                        logprobs_via_logsoftmax_kernel
                        if logprobs_via_logsoftmax_kernel is not None
                        else torch.log(probs)
                    )
                del probs

        if return_logprob:
            if target_logprobs is not None:
                logprobs = target_logprobs
            elif SGLANG_RETURN_ORIGINAL_LOGPROB:
                logprobs = original_logprobs
            logprob_result = self.output_logprob_processor.compute_logprobs(
                logprobs,
                top_logprobs_nums,
                token_ids_logprobs,
                batch_next_token_ids,
            )
            logprob_result.write_output_to(logits_output)

        _trace_e2e_sampler("token_sync_enter")
        self._sync_token_ids_across_tp(batch_next_token_ids, sampling_info)
        _trace_e2e_sampler("token_sync_returned")

        if return_sampling_mask:
            assert sampling_mask_batch_indices is not None
            if sampling_info.facts.all_greedy:
                logits_output.sampling_mask_output = (
                    self._build_greedy_sampling_mask_output(
                        sampling_mask_batch_indices,
                        batch_next_token_ids,
                        sampling_support_logprobs_capture_indices,
                    )
                )
            else:
                assert sampling_mask_capture is not None
                if SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars:
                    # Token synchronization can replace the producer-selected token.
                    sampling_mask_capture = sampling_mask_capture._replace(
                        selected_weight=None
                    )
                logits_output.sampling_mask_output = self._build_sampling_mask_output(
                    batch_next_token_ids,
                    sampling_mask_capture,
                    sampling_support_logprobs_capture_indices,
                )

        _trace_e2e_sampler("forward_returned")
        return batch_next_token_ids

    def _apply_selective_min_p_renorms(
        self,
        probs: torch.Tensor,
        sampling_info,
    ) -> torch.Tensor:
        """Apply top-p and top-k renorms before min-p, skipping inactive filters/rows.

        Never mutates the caller's ``probs`` buffer in place (``Sampler.forward``
        reads ``torch.log(probs)`` afterwards when ``return_logprob`` is set).
        """
        n_rows = int(probs.shape[0])
        owns_buffer = False

        if sampling_info.facts.need_top_p:
            active_top_p = getattr(sampling_info, "_active_top_p_row_indices", None)
            if active_top_p is not None and active_top_p.numel() < n_rows:
                if active_top_p.numel() > 0:
                    active_top_p = active_top_p.to(
                        device=probs.device, dtype=torch.int64
                    )
                    sub_probs = top_p_renorm_prob(
                        probs.index_select(0, active_top_p),
                        sampling_info.top_ps.index_select(0, active_top_p),
                    )
                    if not owns_buffer:
                        probs = probs.clone()
                        owns_buffer = True
                    probs.index_copy_(0, active_top_p, sub_probs.to(probs.dtype))
            else:
                probs = top_p_renorm_prob(probs, sampling_info.top_ps)
                owns_buffer = True

        if sampling_info.facts.need_top_k:
            active_top_k = getattr(sampling_info, "_active_top_k_row_indices", None)
            if active_top_k is not None and active_top_k.numel() < n_rows:
                if active_top_k.numel() > 0:
                    active_top_k = active_top_k.to(
                        device=probs.device, dtype=torch.int64
                    )
                    sub_probs = top_k_renorm_prob(
                        probs.index_select(0, active_top_k),
                        sampling_info.top_ks.index_select(0, active_top_k),
                    )
                    if not owns_buffer:
                        probs = probs.clone()
                        owns_buffer = True
                    probs.index_copy_(0, active_top_k, sub_probs.to(probs.dtype))
            else:
                probs = top_k_renorm_prob(probs, sampling_info.top_ks)
                owns_buffer = True

        return probs

    def _sample_truncated_rows_unmasked(
        self,
        probs: torch.Tensor,
        sampling_info,
        positions: Optional[torch.Tensor],
        backend: str,
    ) -> torch.Tensor:
        """Sample unmasked, unseeded truncated rows with row-selective top-p/top-k."""
        n_rows = int(probs.shape[0])
        active_top_p = getattr(sampling_info, "_active_top_p_row_indices", None)
        if (
            not sampling_info.facts.need_min_p
            and not sampling_info.facts.need_top_k
            and not sampling_info.facts.any_greedy
            and sampling_info.facts.need_top_p
            and active_top_p is not None
            and active_top_p.numel() < n_rows
        ):
            if active_top_p.numel() == 0:
                return sampling_from_probs_torch(
                    probs, sampling_seeds=None, positions=positions
                )
            active_top_p = active_top_p.to(device=probs.device, dtype=torch.int64)
            sub_probs_in = probs.index_select(0, active_top_p)
            sub_top_ps = sampling_info.top_ps.index_select(0, active_top_p)
            if (
                backend in ("flashinfer", "intel_xpu")
                and globals().get("top_p_renorm_prob") is not None
            ):
                renormed = top_p_renorm_prob(sub_probs_in, sub_top_ps)
            else:
                renormed = top_p_normalize_probs_torch(sub_probs_in, sub_top_ps)
            work_probs = probs.clone()
            work_probs.index_copy_(0, active_top_p, renormed.to(probs.dtype))
            return sampling_from_probs_torch(
                work_probs, sampling_seeds=None, positions=positions
            )

        if backend in ("flashinfer", "intel_xpu"):
            if sampling_info.facts.need_min_p:
                probs = self._apply_selective_min_p_renorms(probs, sampling_info)
                return min_p_sampling_from_probs(probs, sampling_info.min_ps)
            return top_k_top_p_sampling_from_probs(
                probs.contiguous(),
                sampling_info.top_ks,
                sampling_info.top_ps,
                filter_apply_order="joint",
            )
        if backend == "pytorch":
            return top_k_top_p_min_p_sampling_from_probs_torch(
                probs,
                sampling_info.top_ks,
                sampling_info.top_ps,
                sampling_info.min_ps,
                sampling_info.facts.need_min_p,
                None,
                positions,
                return_filtered_probs=False,
                max_top_k=sampling_info.facts.max_top_k,
            )
        raise ValueError(f"Invalid sampling backend: {backend}")

    def _try_fast_mixed_sample_from_probs(
        self,
        probs: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        positions: Optional[torch.Tensor],
        backend: str,
    ) -> Optional[torch.Tensor]:
        """Partitioned/row-selective sampling using only CPU-precomputed indices (no sync)."""
        bs = int(probs.shape[0])
        if bs <= 0:
            return None

        trunc_rows = getattr(sampling_info, "_truncated_row_indices", None)
        if trunc_rows is None and getattr(sampling_info, "reqs", None) is not None:
            attach_fast_mixed_sampling_metadata(
                sampling_info, sampling_info.reqs, vocab_size=int(probs.shape[-1])
            )
            trunc_rows = getattr(sampling_info, "_truncated_row_indices", None)

        if trunc_rows is not None:
            greedy_rows = getattr(sampling_info, "_greedy_row_indices", None)
            temp_rows = getattr(sampling_info, "_temp_only_row_indices", None)
            n_greedy = 0 if greedy_rows is None else int(greedy_rows.numel())
            n_temp = 0 if temp_rows is None else int(temp_rows.numel())
            n_trunc = int(trunc_rows.numel())
            if n_greedy + n_temp + n_trunc == bs:
                if n_trunc == 0:
                    if n_greedy == 0:
                        return sampling_from_probs_torch(
                            probs, sampling_seeds=None, positions=positions
                        )
                    if n_temp == 0:
                        return sampler_argmax(probs).to(torch.int32)
                if n_trunc < bs:
                    out = torch.empty(bs, dtype=torch.int32, device=probs.device)
                    if n_greedy > 0:
                        g_idx = greedy_rows.to(device=probs.device, dtype=torch.int64)
                        g_tokens = sampler_argmax(probs.index_select(0, g_idx)).to(
                            torch.int32
                        )
                        out.index_copy_(0, g_idx, g_tokens)
                    if n_temp > 0:
                        t_idx = temp_rows.to(device=probs.device, dtype=torch.int64)
                        t_pos = (
                            None
                            if positions is None
                            else positions.index_select(0, t_idx)
                        )
                        t_tokens = sampling_from_probs_torch(
                            probs.index_select(0, t_idx),
                            sampling_seeds=None,
                            positions=t_pos,
                        ).to(torch.int32)
                        out.index_copy_(0, t_idx, t_tokens)
                    if n_trunc > 0:
                        r_idx = trunc_rows.to(device=probs.device, dtype=torch.int64)
                        r_pos = (
                            None
                            if positions is None
                            else positions.index_select(0, r_idx)
                        )
                        sub_facts = SamplingFacts(
                            any_greedy=False,
                            need_top_p=bool(
                                getattr(
                                    sampling_info,
                                    "_trunc_need_top_p",
                                    sampling_info.facts.need_top_p,
                                )
                            ),
                            need_top_k=bool(
                                getattr(
                                    sampling_info,
                                    "_trunc_need_top_k",
                                    sampling_info.facts.need_top_k,
                                )
                            ),
                            need_min_p=bool(
                                getattr(
                                    sampling_info,
                                    "_trunc_need_min_p",
                                    sampling_info.facts.need_min_p,
                                )
                            ),
                            max_top_k=getattr(
                                sampling_info,
                                "_trunc_max_top_k",
                                sampling_info.facts.max_top_k,
                            ),
                        )
                        sub_info = SimpleNamespace(
                            top_ks=sampling_info.top_ks.index_select(0, r_idx),
                            top_ps=sampling_info.top_ps.index_select(0, r_idx),
                            min_ps=(
                                None
                                if sampling_info.min_ps is None
                                else sampling_info.min_ps.index_select(0, r_idx)
                            ),
                            facts=sub_facts,
                            sampling_seeds=None,
                            _active_top_p_row_indices=getattr(
                                sampling_info, "_trunc_active_top_p_row_indices", None
                            ),
                            _active_top_k_row_indices=getattr(
                                sampling_info, "_trunc_active_top_k_row_indices", None
                            ),
                        )
                        r_tokens = self._sample_truncated_rows_unmasked(
                            probs.index_select(0, r_idx),
                            sub_info,
                            r_pos,
                            backend,
                        ).to(torch.int32)
                        out.index_copy_(0, r_idx, r_tokens)
                    return out

        return self._sample_truncated_rows_unmasked(
            probs, sampling_info, positions, backend
        )

    def _sample_from_probs(
        self,
        probs: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        positions: torch.Tensor,
        simple_sampling_case: bool,
    ) -> Tuple[torch.Tensor, Optional[_SamplingMaskCapture]]:
        """Sample from probability distribution (after softmax).

        Used for standard sampling with flashinfer/pytorch backends.
        Handles both simple (direct multinomial) and complex (top-k/top-p/min-p) cases.
        Capture work is performed only when return_sampling_mask is enabled.
        """
        capture_rows = sampling_info.sampling_mask_batch_indices
        return_sampling_mask = capture_rows is not None
        sampling_mask_capture = None
        if return_sampling_mask:
            select_capture_rows = partial(
                _select_sampling_mask_rows, batch_indices=capture_rows
            )

        if simple_sampling_case:
            batch_next_token_ids = sampling_from_probs_torch(
                probs,
                sampling_seeds=sampling_info.sampling_seeds,
                positions=positions,
            )
            if return_sampling_mask:
                capture_probs = select_capture_rows(probs)
                capture_tokens = select_capture_rows(batch_next_token_ids)
                selected_weight = torch.gather(
                    capture_probs, 1, capture_tokens.long().view(-1, 1)
                ).squeeze(1)
                sampling_mask_capture = _SamplingMaskCapture(
                    weights=capture_probs,
                    token_ids=None,
                    selected_weight=selected_weight,
                    batch_rows=capture_rows,
                )
        else:
            backend = get_exec().kernel.sampling_backend
            if sampling_info.sampling_seeds is not None:
                # Seeded draws must not depend on the row's batch slot; FlashInfer's seeds do,
                # the torch sampler's hash of (seed, position) does not.
                backend = "pytorch"
            if (
                _fast_mixed_verify_on()
                and not return_sampling_mask
                and sampling_info.sampling_seeds is None
                and backend in ("flashinfer", "intel_xpu", "pytorch")
            ):
                fast_out = self._try_fast_mixed_sample_from_probs(
                    probs, sampling_info, positions, backend
                )
                if fast_out is not None:
                    return fast_out, None
            if backend in ("flashinfer", "intel_xpu"):
                if sampling_info.facts.need_min_p:
                    # Apply top-p before top-k renormalization to preserve the original
                    # nucleus and match the other samplers' joint support. A renorm is
                    # the identity when no row asks for it, so skip it rather than
                    # allocating a full [B, V] copy that changes nothing.
                    if sampling_info.facts.need_top_p:
                        probs = top_p_renorm_prob(probs, sampling_info.top_ps)
                    if sampling_info.facts.need_top_k:
                        probs = top_k_renorm_prob(probs, sampling_info.top_ks)
                    batch_next_token_ids = min_p_sampling_from_probs(
                        probs, sampling_info.min_ps
                    )
                    if return_sampling_mask:
                        capture_probs = select_capture_rows(probs)
                        capture_min_ps = select_capture_rows(sampling_info.min_ps)
                        capture_tokens = select_capture_rows(batch_next_token_ids)
                        min_p_thresholds = (
                            capture_probs.max(dim=-1).values * capture_min_ps
                        )
                        filtered_probs = capture_probs.masked_fill(
                            capture_probs < min_p_thresholds.view(-1, 1), 0
                        )
                        selected_weight = torch.gather(
                            filtered_probs,
                            1,
                            capture_tokens.long().view(-1, 1),
                        ).squeeze(1)
                        sampling_mask_capture = _SamplingMaskCapture(
                            weights=filtered_probs,
                            token_ids=None,
                            selected_weight=selected_weight,
                            batch_rows=capture_rows,
                        )
                else:
                    batch_next_token_ids = top_k_top_p_sampling_from_probs(
                        probs.contiguous(),
                        sampling_info.top_ks,
                        sampling_info.top_ps,
                        filter_apply_order="joint",
                    )
                    if return_sampling_mask:
                        # Correctness invariant: the fused joint sampler and these
                        # separate renormalization primitives must share cutoff,
                        # tie, and joint-support semantics so captured positive
                        # support exactly describes the sampler's action space.
                        capture_probs = select_capture_rows(probs)
                        capture_top_ks = select_capture_rows(sampling_info.top_ks)
                        capture_top_ps = select_capture_rows(sampling_info.top_ps)
                        capture_tokens = select_capture_rows(batch_next_token_ids)
                        filtered_probs = capture_probs
                        if sampling_info.facts.need_top_k:
                            filtered_probs = top_k_renorm_prob(
                                capture_probs, capture_top_ks
                            )
                        if sampling_info.facts.need_top_p:
                            top_p_probs = top_p_renorm_prob(
                                capture_probs, capture_top_ps
                            )
                            if filtered_probs is capture_probs:
                                filtered_probs = top_p_probs
                            else:
                                filtered_probs.masked_fill_(top_p_probs <= 0, 0)
                        selected_weight = torch.gather(
                            filtered_probs,
                            1,
                            capture_tokens.long().view(-1, 1),
                        ).squeeze(1)
                        sampling_mask_capture = _SamplingMaskCapture(
                            weights=filtered_probs,
                            token_ids=None,
                            selected_weight=selected_weight,
                            batch_rows=capture_rows,
                        )
            elif backend == "pytorch":
                # A slower fallback implementation with torch native operations.
                sample_result = top_k_top_p_min_p_sampling_from_probs_torch(
                    probs,
                    sampling_info.top_ks,
                    sampling_info.top_ps,
                    sampling_info.min_ps,
                    sampling_info.facts.need_min_p,
                    sampling_info.sampling_seeds,
                    positions,
                    return_filtered_probs=return_sampling_mask,
                    max_top_k=sampling_info.facts.max_top_k,
                )
                if return_sampling_mask:
                    (
                        batch_next_token_ids,
                        filtered_probs,
                        token_ids,
                        selected_weight,
                    ) = sample_result
                    sampling_mask_capture = _SamplingMaskCapture(
                        weights=select_capture_rows(filtered_probs),
                        token_ids=select_capture_rows(token_ids),
                        selected_weight=select_capture_rows(selected_weight),
                        batch_rows=capture_rows,
                    )
                else:
                    batch_next_token_ids = sample_result
            else:
                raise ValueError(f"Invalid sampling backend: {backend}")
        return batch_next_token_ids, sampling_mask_capture

    def _build_greedy_sampling_mask_output(
        self,
        batch_indices: torch.Tensor,
        batch_next_token_ids: torch.Tensor,
        support_capture_indices: Optional[torch.Tensor],
    ) -> SamplingMaskOutput:
        token_ids = batch_next_token_ids.index_select(0, batch_indices).to(torch.int32)
        num_requests = batch_indices.numel()
        return SamplingMaskOutput(
            token_ids=token_ids.view(-1, 1),
            lengths=torch.ones(
                num_requests, dtype=torch.int32, device=token_ids.device
            ),
            selected_logprobs=torch.zeros(
                num_requests, dtype=torch.float32, device=token_ids.device
            ),
            support_logprobs=(
                torch.zeros(
                    (support_capture_indices.numel(), 1),
                    dtype=torch.float32,
                    device=token_ids.device,
                )
                if support_capture_indices is not None
                else None
            ),
            statuses=torch.full(
                (num_requests,),
                SamplingMaskStatus.OK,
                dtype=torch.int32,
                device=token_ids.device,
            ),
        )

    def _build_sampling_mask_output(
        self,
        batch_next_token_ids: torch.Tensor,
        sampling_mask_capture: _SamplingMaskCapture,
        support_capture_indices: Optional[torch.Tensor],
    ) -> SamplingMaskOutput:
        """Pack captured positive support into the fixed-cap device result."""
        batch_indices = sampling_mask_capture.batch_rows
        weights = sampling_mask_capture.weights
        token_ids = sampling_mask_capture.token_ids
        selected_weight = sampling_mask_capture.selected_weight
        sampled_tokens = batch_next_token_ids.index_select(0, batch_indices).view(-1, 1)
        sampled_tokens_int32 = sampled_tokens.to(torch.int32)
        if token_ids is None:
            selected_from_weights = torch.gather(
                weights, 1, sampled_tokens.long()
            ).squeeze(1)
            sampled_in_capture = selected_from_weights > 0
        else:
            sampled_matches = token_ids == sampled_tokens_int32
            sampled_in_capture = sampled_matches.any(dim=-1)
            selected_positions = sampled_matches.to(torch.int32).argmax(
                dim=-1, keepdim=True
            )
            selected_from_weights = torch.gather(
                weights, 1, selected_positions
            ).squeeze(1)
        if selected_weight is None:
            selected_weight = selected_from_weights

        support = weights > 0
        support_mass = torch.where(support, weights, torch.zeros_like(weights)).sum(
            dim=-1, dtype=torch.float32
        )
        selected_weight = selected_weight.float()
        selected_logprobs = torch.log(selected_weight / support_mass)
        invalid = ~(
            sampled_in_capture
            & (selected_weight > 0)
            & (support_mass > 0)
            & torch.isfinite(selected_logprobs)
        )
        realized_lengths = support.sum(dim=-1, dtype=torch.int32)
        overflow = realized_lengths > self.sampling_mask_max_tokens
        statuses = torch.where(
            invalid,
            SamplingMaskStatus.INVALID,
            torch.where(
                overflow,
                SamplingMaskStatus.OVERFLOW,
                SamplingMaskStatus.OK,
            ),
        ).to(torch.int32)

        # All replicas must make the same request-abort decision.
        if dist.is_initialized():
            if dist.get_world_size(self.tp_sync_group) > 1:
                dist.all_reduce(
                    statuses, op=dist.ReduceOp.MAX, group=self.tp_sync_group
                )
            if (
                self.cp_sync_group is not None
                and dist.get_world_size(self.cp_sync_group) > 1
            ):
                dist.all_reduce(
                    statuses, op=dist.ReduceOp.MAX, group=self.cp_sync_group
                )

        packed_size = min(self.sampling_mask_max_tokens, weights.shape[-1])
        if token_ids is None:
            packed_weights, packed_positions = torch.topk(
                weights, k=packed_size, dim=-1, largest=True, sorted=True
            )
            packed_token_ids = packed_positions.to(torch.int32)
        else:
            # The PyTorch producer already sorts weights and IDs together.
            packed_token_ids = token_ids[:, :packed_size].contiguous()
            packed_weights = weights[:, :packed_size]

        support_logprobs = None
        if support_capture_indices is not None:
            support_logprobs = torch.log(
                packed_weights.index_select(0, support_capture_indices).float()
                / support_mass.index_select(0, support_capture_indices).unsqueeze(-1)
            )

        return SamplingMaskOutput(
            token_ids=packed_token_ids,
            lengths=realized_lengths.clamp(max=packed_size),
            selected_logprobs=selected_logprobs,
            support_logprobs=support_logprobs,
            statuses=statuses,
        )

    def _sample_from_logprobs(
        self,
        logprobs: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Sample from log-probabilities using the Gumbel trick.

        Used for deterministic sampling with simple cases (no top-k/top-p/min-p).
        Requires sampling_info.sampling_seeds to be set.
        """
        assert sampling_info.sampling_seeds is not None, (
            "sampling_seeds is required for sampling from logprobs"
        )
        sampled_index = multinomial_with_seed(
            logprobs, sampling_info.sampling_seeds, positions
        )
        return sampled_index.view(-1).to(torch.int32)

    def _sample_from_logits(
        self,
        logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        simple_sampling_case: bool,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Sample from temperature-scaled logits without softmax.

        Used for the Ascend NPU backend which handles softmax internally.
        Also returns vocab-ordered filtered weights when a mask is requested.
        """
        return_sampling_mask = sampling_info.sampling_mask_batch_indices is not None
        filtered_probs = None
        if simple_sampling_case:
            probs = torch.softmax(logits, dim=-1)
            if sampling_info.sampling_seeds is not None:
                probabilities = probs.to(torch.float64).log_()
                batch_next_token_ids = multinomial_with_seed(
                    probabilities, sampling_info.sampling_seeds, positions
                ).view(-1)
            else:
                batch_next_token_ids = torch.multinomial(probs, num_samples=1).view(-1)
        else:
            assert self.use_ascend_backend, (
                "Only ascend backend supports sampling from logits"
            )
            batch_next_token_ids, filtered_probs = (
                top_k_top_p_min_p_sampling_from_logits_ascend(
                    logits,
                    sampling_info.top_ks,
                    sampling_info.top_ps,
                    sampling_info.min_ps,
                    sampling_info.facts.need_min_p,
                    sampling_info.sampling_seeds,
                    positions,
                    npu_top_k_top_p_eligible=sampling_info.facts.npu_top_k_top_p_eligible,
                    return_filtered_probs=return_sampling_mask,
                )
            )
        return batch_next_token_ids.to(torch.int32), filtered_probs

    def _forward_ascend_backend(
        self,
        logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        simple_sampling_case: bool,
        return_logprob: bool,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[_SamplingMaskCapture]]:
        """Handle the full Ascend backend sampling path.

        Ascend backend has fused kernels that handle softmax internally,
        so we sample directly from temperature-scaled logits.

        Returns:
            A tuple of (batch_next_token_ids, logprobs, sampling_mask_capture).
            logprobs is None when return_logprob is False or
            SGLANG_RETURN_ORIGINAL_LOGPROB is set. sampling_mask_capture is None
            unless a sampling mask is requested.
        """
        return_sampling_mask = sampling_info.sampling_mask_batch_indices is not None
        logits.div_(sampling_info.temperatures)
        batch_next_token_ids, filtered_probs = self._sample_from_logits(
            logits, sampling_info, simple_sampling_case, positions
        )
        sampling_mask_capture = None
        if return_sampling_mask:
            assert filtered_probs is not None
            sampling_mask_capture = self._build_ascend_sampling_mask_capture(
                filtered_probs, sampling_info
            )
        logprobs = None
        if return_logprob and not SGLANG_RETURN_ORIGINAL_LOGPROB:
            logprobs = torch.log_softmax(logits, dim=-1)
        return batch_next_token_ids, logprobs, sampling_mask_capture

    def _build_ascend_sampling_mask_capture(
        self,
        filtered_probs: torch.Tensor,
        sampling_info: SamplingBatchInfo,
    ) -> _SamplingMaskCapture:
        """Capture exported weights without replaying top-k/top-p."""
        capture_rows = sampling_info.sampling_mask_batch_indices
        assert capture_rows is not None, (
            "Sampling-mask capture requested without any opted-in batch rows."
        )

        return _SamplingMaskCapture(
            weights=_select_sampling_mask_rows(filtered_probs, capture_rows),
            token_ids=None,
            selected_weight=None,
            batch_rows=capture_rows,
        )

    def _sync_token_ids_across_tp(
        self, batch_next_token_ids: torch.Tensor, sampling_info: SamplingBatchInfo
    ):
        if SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars:
            # Off by default to save an all-reduce; correct only while the last all-reduce,
            # the lm_head matmul and every sampling kernel agree across ranks (the top-p /
            # top-k renorm kernels run deterministically whenever tp_size > 1, see
            # sampling_renorm.py). Enable this when TP ranks still desynchronize. Grammar
            # always syncs: xgrammar makes it likely.

            # A 1-rank all-reduce is the identity, but its first call lazily creates
            # the communicator, which stalls the first grammar batch after startup.
            if dist.get_world_size(self.tp_sync_group) > 1:
                torch.distributed.all_reduce(
                    batch_next_token_ids,
                    op=dist.ReduceOp.MIN,
                    group=self.tp_sync_group,
                )

    def compute_logprobs_only(
        self,
        logits_output: LogitsProcessorOutput,
        top_logprobs_nums: List[int],
        token_ids_logprobs: List[List[int]],
        *,
        preprocess_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        logprob_result = self.output_logprob_processor.compute_logprobs_only(
            next_token_logits=logits_output.next_token_logits,
            top_logprobs_nums=top_logprobs_nums,
            token_ids_logprobs=token_ids_logprobs,
            preprocess_fn=preprocess_fn,
        )
        if logprob_result is not None:
            logprob_result.write_output_to(logits_output)


def register_sampler_backend(backend: str, factory: Callable[[], "Sampler"]) -> None:
    """Register a custom sampler factory for a backend string."""

    if not backend:
        raise ValueError("backend must be a non-empty string")

    from sglang.srt.arg_groups.choices import SAMPLING_BACKEND_CHOICES

    if backend in _CUSTOM_SAMPLER_FACTORIES:
        logger.warning("Overriding existing sampler factory for backend '%s'", backend)
    SAMPLING_BACKEND_CHOICES.add(backend)
    _CUSTOM_SAMPLER_FACTORIES[backend] = factory


def create_sampler(backend: Optional[str] = None) -> "Sampler":
    """Create a sampler honoring custom backend registrations."""

    server_args = get_server_args()
    backend = backend or (get_exec().kernel.sampling_backend if server_args else None)

    if backend in _CUSTOM_SAMPLER_FACTORIES:
        sampler = _CUSTOM_SAMPLER_FACTORIES[backend]()
        if not isinstance(sampler, Sampler):
            raise TypeError(
                f"Custom sampler factory for backend '{backend}' must return a Sampler"
            )
        return sampler

    if backend is None or backend in BUILT_IN_SAMPLING_BACKENDS:
        return Sampler()

    raise ValueError(
        f"Unknown sampling backend '{backend}'. Register it via register_sampler_backend()."
    )


def top_k_top_p_min_p_filter_sorted_probs_torch(
    probs_sort: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    need_min_p_sampling: bool,
) -> None:
    """Zero, in place, the entries of descending-sorted ``probs_sort`` that
    top-k, top-p, and min-p remove."""
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[
        torch.arange(0, probs_sort.shape[-1], device=probs_sort.device).view(1, -1)
        >= top_ks.view(-1, 1)
    ] = 0.0
    # In-place: the top-k zeroing above means ``probs_sum`` now holds the prefix
    # sum, i.e. exactly the operand the subtraction below used to allocate.
    probs_sum.sub_(probs_sort)
    probs_sort[probs_sum > top_ps.view(-1, 1)] = 0.0
    del probs_sum

    if need_min_p_sampling:
        min_p_thresholds = probs_sort[:, 0] * min_ps
        probs_sort[probs_sort < min_p_thresholds.view(-1, 1)] = 0.0


def top_k_top_p_min_p_sampling_from_probs_torch(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    need_min_p_sampling: bool,
    sampling_seeds: Optional[torch.Tensor],
    positions: torch.Tensor,
    *,
    return_filtered_probs: bool = False,
    max_top_k: Optional[int] = None,
):
    """
    A top-k, top-p and min-p sampling implementation with native pytorch operations.
    When sampling_seeds is not None, it samples each row with its seed.

    By default, returns only sampled token IDs. With return_filtered_probs=True,
    also returns the actual filtered weights, their token-ID permutation, and
    the selected weights.

    max_top_k, when given, must be >= every value in top_ks.
    """
    # The top-k mask below zeroes every column at rank >= top_k, so the max_top_k
    # leading columns carry all the mass that survives and sorting only those is
    # exact. The seeded path keeps the full sort because the order of tied
    # probabilities may depend on k, which is a batch-wide value, and a seeded draw
    # must not depend on the batch composition.
    if (
        max_top_k is not None
        and max_top_k < probs.shape[-1]
        and sampling_seeds is None
        and not return_filtered_probs
    ):
        probs_sort, probs_idx = torch.topk(probs, k=max_top_k, dim=-1, sorted=True)
    else:
        probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    top_k_top_p_min_p_filter_sorted_probs_torch(
        probs_sort, top_ks, top_ps, min_ps, need_min_p_sampling
    )

    if sampling_seeds is None:
        sampled_index = torch.multinomial(probs_sort, num_samples=1)
    else:
        # NOTE: when using top-k/top-p/min-p sampling, we need to modify probs before we
        # apply log to get logprobs. Therefore, we cannot use log_softmax directly.
        # For now, we use log to the modified probs to get logprobs, but for numerical
        # stability, we'd better come up with a solution to use log_softmax.
        logprobs = probs_sort.to(torch.float64, copy=return_filtered_probs)
        if not return_filtered_probs:
            del probs_sort
        logprobs.log_()
        sampled_index = multinomial_with_seed(logprobs, sampling_seeds, positions)

    if return_filtered_probs:
        selected_weight = torch.gather(probs_sort, 1, sampled_index).view(-1)

    if return_filtered_probs:
        # int32 range is enough to represent the token ids
        probs_idx = probs_idx.to(torch.int32)
        batch_next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index).view(
            -1
        )
        return batch_next_token_ids, probs_sort, probs_idx, selected_weight
    # Gather first: converting the whole [B, V] permutation to int32 only to read
    # one column per row would allocate a full vocabulary for nothing.
    return torch.gather(probs_idx, dim=1, index=sampled_index).view(-1).to(torch.int32)


def top_k_top_p_min_p_sampling_from_logits_ascend(
    logits: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    need_min_p_sampling: bool,
    sampling_seeds: Optional[torch.Tensor],
    positions: torch.Tensor,
    npu_top_k_top_p_eligible: bool = False,
    *,
    return_filtered_probs: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """A top-k, top-p and min-p sampling implementation for ascend npu with torch_npu interface.

    Takes temperature-scaled logits as input (softmax is applied internally).
    Always returns (token_ids, filtered_probs). The vocab-ordered filtered
    weights are None unless return_filtered_probs is enabled.
    """
    filtered_probs = None
    # torch_npu.npu_top_k_top_p requires top_k value range in [1, 1024]
    use_npu_top_k_top_p = (
        hasattr(torch_npu, "npu_top_k_top_p") and npu_top_k_top_p_eligible
    )
    if use_npu_top_k_top_p:
        from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

        use_npu_top_k_top_p = is_npu_op_supported(npu_sampler_ops.top_k_top_p)
    if use_npu_top_k_top_p:
        top_ps = top_ps.to(logits.dtype)
        logits_top_k_top_p = npu_sampler_ops.top_k_top_p(logits, top_ps, top_ks)
        probs_top_k_top_p = logits_top_k_top_p.softmax(dim=-1)

        if need_min_p_sampling:
            min_p_thresholds = probs_top_k_top_p.max(dim=-1).values * min_ps
            min_p_mask = probs_top_k_top_p < min_p_thresholds.view(-1, 1)
            probs_top_k_top_p.masked_fill_(min_p_mask, 0.0)

        if return_filtered_probs:
            filtered_probs = probs_top_k_top_p

        if sampling_seeds is None:
            batch_next_token_ids = torch.multinomial(probs_top_k_top_p, num_samples=1)
        else:
            logprobs_top_k_top_p = probs_top_k_top_p.to(
                torch.float64
            )  # Using float64 for numerical stability
            del probs_top_k_top_p
            logprobs_top_k_top_p.log_()
            batch_next_token_ids = multinomial_with_seed(
                logprobs_top_k_top_p, sampling_seeds, positions
            )
    else:
        probs = torch.softmax(logits, dim=-1)
        probs_sort, probs_idx = probs.sort(dim=-1, descending=True)

        # when top_k is -1 (in which sglang turns it to TOP_K_ALL), make it explicitly equal to logit's size
        topk_all_mask = top_ks == TOP_K_ALL
        top_ks = top_ks.masked_fill(topk_all_mask, probs.shape[1])
        top_k_mask = torch.arange(0, probs.shape[-1], device=probs.device).view(
            1, -1
        ) >= top_ks.view(-1, 1)
        probs_sort.masked_fill_(top_k_mask, 0.0)

        probs_sum = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = probs_sum - probs_sort > top_ps.view(-1, 1)
        probs_sort.masked_fill_(top_p_mask, 0.0)

        if need_min_p_sampling:
            min_p_thresholds = probs_sort[:, 0] * min_ps
            min_p_mask = probs_sort < min_p_thresholds.view(-1, 1)
            probs_sort.masked_fill_(min_p_mask, 0.0)

        if return_filtered_probs:
            # Reuse the softmax buffer; preserve the logits dtype and vocab order.
            filtered_probs = probs.scatter_(1, probs_idx, probs_sort)

        if sampling_seeds is None:
            sampled_index = torch.multinomial(probs_sort, num_samples=1)
        else:
            logprobs = probs_sort.to(
                torch.float64
            )  # Using float64 for numerical stability
            del probs_sort
            logprobs.log_()
            sampled_index = multinomial_with_seed(logprobs, sampling_seeds, positions)
        probs_idx = probs_idx.to(torch.int32)
        batch_next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index)

    batch_next_token_ids = batch_next_token_ids.view(-1)
    return batch_next_token_ids, filtered_probs


@torch.compile(dynamic=True, disable=is_npu())
def multinomial_with_seed(
    logprobs: torch.Tensor, seed: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """
    Samples n elements from an input tensor `inputs` of shape (n, m) using
    a unique random seed for each row. This is a deterministic batched alternative to
    `torch.multinomial`.

    Args:
        inputs: A float tensor of shape (n, m) representing n categorical
                distributions with m categories each. The values are treated
                as weights and do not need to sum to 1.
        seed:   An integer tensor of shape (n,) containing the random seed
                for each corresponding row in `inputs`.
        positions: The positions of the tokens in the sequence. Used for deterministic sampling
                to get the unique seed for each position.

    Returns:
        A tensor of shape (n,) where the i-th element is an index sampled
        from the distribution in `inputs[i]` using `seed[i]`.
    """
    n, m = logprobs.shape
    seed = seed.to(torch.uint64)
    col_indices = torch.arange(m, device=logprobs.device)
    hashed = murmur_hash32(seed, positions, col_indices)

    # NOTE (sehoon): it is critical to keep gumbel noise calculation in float64 to avoid numerical instability.
    # keeping logprobs in float64 is less critical, but we found it's still safer to keep it in float64.
    x = hashed.to(torch.float64) / torch.iinfo(torch.uint32).max

    # x is a uniform sample in [0, 1]. get gumbel noise from it.
    # which is equivalent to -log(-log(x))
    # keep everything in in-place operations to avoid unnecessary memory allocations.
    # clamp both ends: x == 1 gives gumbel +inf (NaN at -inf logprobs); the cap is
    # the hash spacing so that bucket matches its neighbor instead of dominating
    x.log_().clamp_(min=torch.finfo(x.dtype).min, max=-(2.0**-32)).neg_()
    x.log_().neg_()  # -log(-log(x)) == gumbel noise

    # add gumbel noise to logprobs
    x.add_(logprobs.to(torch.float64))

    return torch.argmax(x, dim=1, keepdim=True)


def sampling_from_probs_torch(
    probs: torch.Tensor,
    sampling_seeds: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
):
    """A sampling implementation with native pytorch operations, without
    top-k, top-p, or min-p filtering.

    Note: For deterministic sampling from logprobs, use Sampler._sample_from_logprobs instead.
    """
    if sampling_seeds is None:
        if envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get():
            # Gumbel-max trick: distributionally equivalent to torch.multinomial,
            # but avoids multinomial's CPU-side philox offset bookkeeping and
            # distribution-validity assert that stall the decode critical path.
            q = torch.empty_like(probs, dtype=torch.float32).exponential_(1.0)
            q.clamp_min_(torch.finfo(torch.float32).tiny)
            sampled_index = (probs.float() / q).argmax(dim=-1, keepdim=True)
        else:
            sampled_index = torch.multinomial(probs, num_samples=1)
    else:
        # Deterministic sampling: convert probs to logprobs and use gumbel trick
        sampled_index = multinomial_with_seed(
            torch.log(probs), sampling_seeds, positions
        )
    batch_next_token_ids = sampled_index.view(-1).to(torch.int32)
    return batch_next_token_ids


def top_p_normalize_probs_torch(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
):
    # See also top_k_top_p_min_p_sampling_from_probs_torch
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    return torch.zeros_like(probs_sort).scatter_(-1, probs_idx, probs_sort)
