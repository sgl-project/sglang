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
from sglang.srt.utils import is_cuda, is_npu

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def validate_spec_sampling_mask_request(
    req: Req, spec_algorithm: SpeculativeAlgorithm
) -> Optional[str]:
    """Reject configurations whose committed tokens are not exact samples from
    the captured target distribution."""
    is_eagle = spec_algorithm.is_eagle()
    tree_verify = is_eagle or spec_algorithm.is_ngram()
    if not (spec_algorithm.is_dflash_family() or tree_verify):
        return "return_sampling_mask is not supported with speculative decoding."

    if tree_verify and is_npu():
        if not is_eagle or spec_algorithm.is_frozen_kv_mtp():
            return "Ascend tree sampling masks require EAGLE or EAGLE3."
        if not SUPPORTS_EXACT_NPU_TREE_ACCEPTANCE:
            return "Ascend EAGLE sampling masks require an exact target-only verifier."
        if get_spec().speculative_use_rejection_sampling:
            return "Ascend EAGLE sampling masks require target-only verification."
        if envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.get():
            return "Ascend EAGLE sampling masks require full-vocabulary verification."
    elif tree_verify and (
        not is_cuda() or envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
    ):
        return f"return_sampling_mask with {spec_algorithm.name} requires the CUDA tree verifier."

    if is_eagle:
        cfg = get_spec()
        # The multi-layer worker does not compact a branching tree into
        # output order. A skipped sibling would misalign the returned mask.
        if cfg.enable_multi_layer_eagle and cfg.speculative_eagle_topk > 1:
            return "Multi-layer EAGLE sampling masks require chain drafting."
        if (
            cfg.speculative_use_rejection_sampling
            and cfg.speculative_use_block_verification
        ):
            return "EAGLE sampling masks require classic chain rejection verification."

    if req.sampling_params.min_p > 0:
        return "return_sampling_mask with speculative decoding does not support min_p."

    if envs.SGLANG_SIMULATE_ACC_LEN.get() > 0:
        return (
            "return_sampling_mask is not supported with simulated speculative "
            "acceptance."
        )

    if spec_algorithm.is_dflash() or tree_verify:
        if (
            get_spec().speculative_accept_threshold_single != 1.0
            or get_spec().speculative_accept_threshold_acc != 1.0
        ):
            return (
                f"return_sampling_mask with {spec_algorithm.name} requires acceptance thresholds "
                "of 1.0."
            )
        # Without the kernel DFlash verifies non-greedy rows by greedy argmax.
        if (
            spec_algorithm.is_dflash()
            and req.sampling_params.top_k > 1
            and not is_dflash_sampling_verify_available()
        ):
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
        target_ids: torch.Tensor | None = None,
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
                # Tree slots can skip siblings. Each accepted index identifies
                # both the committed token and the target row that emitted it.
                rows = accept_index.index_select(0, batch_indices)
                target_probs = self.target_probs.flatten(0, 1)[rows]
            support_probs, support_tokens = torch.topk(
                target_probs, k=max_top_k, dim=-1
            )
            if target_ids is None:
                selected_probs = target_probs.gather(
                    -1, output_tokens.unsqueeze(-1)
                ).squeeze(-1)
            else:
                # Compact rows contain candidate offsets. Map them to the
                # original vocabulary only after selecting the committed rows.
                ids = target_ids.flatten(0, 1)[rows]
                support_tokens = ids.gather(-1, support_tokens)
                selected_probs = target_probs.masked_fill(
                    ids != output_tokens.unsqueeze(-1), 0
                ).sum(dim=-1)
            support_tokens = support_tokens.to(torch.int32)
            support_lens = (support_probs > 0).sum(dim=-1, dtype=torch.int32)
            selected_logprobs = selected_probs.log()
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


def build_tree_sampling_mask(
    sampling_info,
    target_probs,
    predict,
    accept_index,
    accept_lens,
    max_tokens,
    *,
    target_ids=None,
):
    # Unused tree slots are -1. Materialization discards them using accept_lens.
    rows = accept_index.clamp_min(0)
    # Until shared speculative packing detects truncated support (#51653),
    # ask for a sentinel column so ties cannot silently exceed the server cap.
    capture = SpeculativeSamplingMaskCapture(
        target_probs=target_probs,
        batch_indices=sampling_info.sampling_mask_batch_indices,
        max_top_k=max_tokens + 1,
        # Renormalization can leave a greedy row's only token just below probability 1.
        greedy_mask=None if target_probs is None else sampling_info.top_ks <= 1,
        support_capture_indices=sampling_info.sampling_support_logprobs_capture_indices,
    )
    output = capture.build_output(
        accept_tokens=predict[rows].long(),
        accept_lens=accept_lens,
        accept_index=rows,
        target_ids=target_ids,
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
