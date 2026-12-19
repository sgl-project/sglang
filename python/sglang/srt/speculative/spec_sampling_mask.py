from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import SamplingMaskOutput, SamplingMaskStatus
from sglang.srt.runtime_context import get_spec
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.dflash_utils import (
    build_speculative_verify_target_probs,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.eagle_utils import is_eagle_sampling_verify_available

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def validate_spec_sampling_mask_request(
    req: Req, spec_algorithm: SpeculativeAlgorithm
) -> Optional[str]:
    """Reject configurations whose committed tokens are not exact samples from
    the captured target distribution."""
    is_eagle = spec_algorithm.is_eagle() and not spec_algorithm.is_frozen_kv_mtp()
    if not (spec_algorithm.is_dflash_family() or is_eagle):
        return "return_sampling_mask is not supported with speculative decoding."

    if req.sampling_params.min_p > 0:
        return "return_sampling_mask with speculative decoding does not support min_p."

    # These verifiers size capture from the request's finite top-k.
    if req.sampling_params.top_k == TOP_K_ALL:
        return "DFlash/DSpark sampling masks require a finite top_k."

    if envs.SGLANG_SIMULATE_ACC_LEN.get() > 0:
        return (
            "return_sampling_mask is not supported with simulated speculative "
            "acceptance."
        )

    if spec_algorithm.is_dflash() or is_eagle:
        if (
            get_spec().speculative_accept_threshold_single != 1.0
            or get_spec().speculative_accept_threshold_acc != 1.0
        ):
            return (
                f"return_sampling_mask with {spec_algorithm.name} requires acceptance "
                "thresholds of 1.0."
            )

    if spec_algorithm.is_dflash():
        # Without the kernel DFlash verifies non-greedy rows by greedy argmax.
        if req.sampling_params.top_k > 1 and not is_dflash_sampling_verify_available():
            return (
                "return_sampling_mask with non-greedy DFlash decoding requires "
                "sampling verification support."
            )

    if is_eagle:
        # On CPU/XPU (and HIP without rejection sampling) EAGLE forces greedy verify.
        if req.sampling_params.top_k > 1 and not is_eagle_sampling_verify_available():
            return (
                f"return_sampling_mask with non-greedy {spec_algorithm.name} decoding "
                "requires sampling verification support."
            )

    return None


class SpeculativeSamplingMaskCapture(msgspec.Struct):
    target_probs: torch.Tensor | None
    batch_indices: torch.Tensor
    max_top_k: int
    greedy_mask: torch.Tensor | None = None
    support_capture_indices: torch.Tensor | None = None

    @classmethod
    def from_logits(
        cls,
        sampling_info,
        *,
        next_token_logits: torch.Tensor,
        draft_input,
        draft_token_num: int,
        bs: int,
        greedy_mask: torch.Tensor | None = None,
    ) -> SpeculativeSamplingMaskCapture | None:
        """Rebuild the verified target policy after acceptance; returns None
        when no request in the batch asked for sampling masks."""
        if sampling_info.sampling_mask_batch_indices is None:
            return None
        target_probs = None
        if not sampling_info.facts.all_greedy:
            target_probs = build_speculative_verify_target_probs(
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=draft_token_num,
                bs=bs,
                max_top_k=draft_input.max_top_k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
            )
        return cls(
            target_probs=target_probs,
            batch_indices=sampling_info.sampling_mask_batch_indices,
            max_top_k=max(sampling_info.sampling_mask_top_ks),
            greedy_mask=greedy_mask,
            support_capture_indices=sampling_info.sampling_support_logprobs_capture_indices,
        )

    def build_output(
        self,
        *,
        accept_tokens: torch.Tensor,
        accept_lens: torch.Tensor,
    ) -> SamplingMaskOutput:
        batch_indices = self.batch_indices
        output_tokens = accept_tokens.index_select(0, batch_indices).clone()
        num_accept_tokens = accept_lens.index_select(0, batch_indices).clone()
        greedy_mask = (
            None
            if self.greedy_mask is None
            else self.greedy_mask.index_select(0, batch_indices).clone()
        )

        support_logprobs = None
        if self.target_probs is None:
            support_tokens = output_tokens.unsqueeze(-1).to(torch.int32)
            support_lens = torch.ones_like(output_tokens, dtype=torch.int32)
            selected_logprobs = torch.zeros_like(output_tokens, dtype=torch.float32)
            if self.support_capture_indices is not None:
                support_logprobs = selected_logprobs.index_select(
                    0, self.support_capture_indices
                ).unsqueeze(-1)
        else:
            max_top_k = min(int(self.max_top_k), self.target_probs.shape[-1])
            if max_top_k <= 0:
                raise ValueError(
                    "Sampling-mask capture requires a positive finite top_k."
                )
            target_probs = self.target_probs.index_select(0, batch_indices)
            support_probs, support_tokens = torch.topk(
                target_probs, k=max_top_k, dim=-1
            )
            support_tokens = support_tokens.to(torch.int32)
            support_lens = (support_probs > 0).sum(dim=-1, dtype=torch.int32)
            selected_logprobs = torch.log(
                target_probs.gather(-1, output_tokens.unsqueeze(-1)).squeeze(-1)
            )
            if self.support_capture_indices is not None:
                support_logprobs = torch.log(
                    support_probs.index_select(0, self.support_capture_indices)
                )
            if greedy_mask is not None:
                greedy_rows = greedy_mask[:, None]
                support_tokens = torch.where(
                    greedy_rows[:, :, None],
                    output_tokens[:, :, None],
                    support_tokens,
                )
                support_lens = torch.where(
                    greedy_rows,
                    torch.ones_like(support_lens),
                    support_lens,
                )
                selected_logprobs = torch.where(
                    greedy_rows,
                    torch.zeros_like(selected_logprobs),
                    selected_logprobs,
                )
                if support_logprobs is not None:
                    support_logprobs = torch.where(
                        greedy_rows.index_select(0, self.support_capture_indices)[
                            :, :, None
                        ],
                        torch.zeros_like(support_logprobs),
                        support_logprobs,
                    )

        statuses = torch.where(
            torch.isfinite(selected_logprobs),
            int(SamplingMaskStatus.OK),
            int(SamplingMaskStatus.INVALID),
        ).to(torch.int8)
        return SamplingMaskOutput(
            token_ids=support_tokens,
            lengths=support_lens,
            selected_logprobs=selected_logprobs,
            support_logprobs=support_logprobs,
            statuses=statuses,
            num_accept_tokens=num_accept_tokens,
        )


def capture_eagle_sampling_mask(
    batch,
    logits_output,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    accept_lens: torch.Tensor,
    *,
    next_token_logits: torch.Tensor | None = None,
) -> None:
    """Populate ``logits_output.sampling_mask_output`` for EAGLE/EAGLE3/NEXTN verify."""
    sampling_info = batch.sampling_info
    if (
        batch.forward_mode.is_idle()
        or sampling_info is None
        or sampling_info.sampling_mask_batch_indices is None
    ):
        return

    bs = len(batch.seq_lens)
    max_accept = accept_index.shape[1]
    safe_accept_idx = accept_index.long().clamp_min(0)
    source_logits = (
        logits_output.next_token_logits
        if next_token_logits is None
        else next_token_logits
    )
    gathered_logits = source_logits[safe_accept_idx.reshape(-1)]
    accept_tokens = torch.where(accept_index >= 0, predict[safe_accept_idx], 0)
    greedy_mask = (
        None if sampling_info.facts.all_greedy else (sampling_info.top_ks <= 1)
    )
    capture = SpeculativeSamplingMaskCapture.from_logits(
        sampling_info,
        next_token_logits=gathered_logits,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
        draft_token_num=max_accept,
        bs=bs,
        greedy_mask=greedy_mask,
    )
    if capture is not None:
        logits_output.sampling_mask_output = capture.build_output(
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
        )
