from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.verify_sampling import (
    SUPPORTS_EXACT_NPU_TREE_ACCEPTANCE,
)
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import SamplingMaskOutput, SamplingMaskStatus
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.dflash_utils import (
    build_speculative_verify_target_probs,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


def supports_ascend_eagle_sampling_mask(spec_algorithm: SpeculativeAlgorithm) -> bool:
    return SUPPORTS_EXACT_NPU_TREE_ACCEPTANCE and spec_algorithm in (
        SpeculativeAlgorithm.EAGLE,
        SpeculativeAlgorithm.EAGLE3,
    )


def validate_spec_sampling_mask_request(
    req: Req, spec_algorithm: SpeculativeAlgorithm
) -> Optional[str]:
    """Reject configurations whose committed tokens are not exact samples from
    the captured target distribution."""
    ascend_eagle = supports_ascend_eagle_sampling_mask(spec_algorithm)
    if not (spec_algorithm.is_dflash_family() or ascend_eagle):
        return "return_sampling_mask is not supported with speculative decoding."

    if req.sampling_params.min_p > 0:
        return "return_sampling_mask with speculative decoding does not support min_p."

    if envs.SGLANG_SIMULATE_ACC_LEN.get() > 0:
        return (
            "return_sampling_mask is not supported with simulated speculative "
            "acceptance."
        )

    if ascend_eagle or spec_algorithm.is_dflash():
        cfg = get_spec()
        if ascend_eagle:
            if cfg.speculative_use_rejection_sampling:
                return "Ascend EAGLE sampling masks require target-only verification."
            if cfg.enable_multi_layer_eagle and cfg.speculative_eagle_topk > 1:
                return "Ascend multi-layer EAGLE sampling masks require chain drafting."
            if envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.get():
                return (
                    "Ascend EAGLE sampling masks require full-vocabulary verification."
                )
        if (
            cfg.speculative_accept_threshold_single != 1.0
            or cfg.speculative_accept_threshold_acc != 1.0
        ):
            verifier = "Ascend EAGLE" if ascend_eagle else "DFlash"
            return f"return_sampling_mask with {verifier} requires acceptance thresholds of 1.0."

    if spec_algorithm.is_dflash():
        # Without the kernel DFlash verifies non-greedy rows by greedy argmax.
        if req.sampling_params.top_k > 1 and not is_dflash_sampling_verify_available():
            return (
                "return_sampling_mask with non-greedy DFlash decoding requires "
                "sampling verification support."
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
        accept_index: torch.Tensor | None = None,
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
            if accept_index is None:
                target_probs = self.target_probs.index_select(0, batch_indices)
            else:
                rows = accept_index.index_select(0, batch_indices)
                target_probs = self.target_probs.flatten(0, 1)[rows]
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


def build_ascend_tree_sampling_mask(
    sampling_info, target_probs, predict, accept_index, accept_lens, max_tokens
) -> SamplingMaskOutput:
    # Padding slots use -1 and are dropped using accept_lens.
    rows = accept_index.clamp_min(0)
    # One extra column detects support truncated at the configured capacity.
    capture = SpeculativeSamplingMaskCapture(
        target_probs=target_probs,
        batch_indices=sampling_info.sampling_mask_batch_indices,
        max_top_k=max_tokens + 1,
        support_capture_indices=sampling_info.sampling_support_logprobs_capture_indices,
    )
    output = capture.build_output(
        accept_tokens=predict[rows].long(), accept_lens=accept_lens, accept_index=rows
    )
    if output.token_ids.shape[-1] > max_tokens:
        output.statuses.masked_fill_(
            (output.statuses == SamplingMaskStatus.OK) & (output.lengths > max_tokens),
            SamplingMaskStatus.OVERFLOW,
        )
        output.lengths.clamp_max_(max_tokens)
        output.token_ids = output.token_ids[..., :max_tokens].contiguous()
        if output.support_logprobs is not None:
            output.support_logprobs = output.support_logprobs[
                ..., :max_tokens
            ].contiguous()
    return output
