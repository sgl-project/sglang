from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import SamplingMaskOutput, SamplingMaskStatus
from sglang.srt.runtime_context import get_exec, get_spec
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
        if is_eagle:
            return f"{spec_algorithm.name} sampling masks require a finite top_k."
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


def _resolve_sampling_mask_cap(sampling_info, vocab_size: int) -> int:
    """Resolve the packed sampling-mask width cap without a host sync."""
    cap = None
    try:
        cap = get_exec().features.sampling_mask_max_tokens
    except Exception:
        cap = None
    if cap is None:
        top_ks = getattr(sampling_info, "sampling_mask_top_ks", None)
        cap = max(top_ks) if top_ks else 0
    return min(int(cap), int(vocab_size))


def capture_eagle_greedy_sampling_mask(
    sampling_info,
    logits_output,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    accept_lens: torch.Tensor,
) -> None:
    """Populate ``logits_output.sampling_mask_output`` for greedy EAGLE verify without reading logits."""
    batch_indices = sampling_info.sampling_mask_batch_indices
    if batch_indices is None:
        return

    sel_accept = accept_index.index_select(0, batch_indices)
    safe_sel = sel_accept.long().clamp_min(0)
    output_tokens = torch.where(sel_accept >= 0, predict[safe_sel], 0)
    num_accept_tokens = accept_lens.index_select(0, batch_indices).clone()

    support_tokens = output_tokens.unsqueeze(-1).to(torch.int32)
    support_lens = torch.ones_like(output_tokens, dtype=torch.int32)
    selected_logprobs = torch.zeros_like(output_tokens, dtype=torch.float32)
    support_capture_indices = sampling_info.sampling_support_logprobs_capture_indices
    support_logprobs = (
        selected_logprobs.index_select(0, support_capture_indices).unsqueeze(-1)
        if support_capture_indices is not None
        else None
    )
    statuses = torch.full_like(
        output_tokens, int(SamplingMaskStatus.OK), dtype=torch.int8
    )
    logits_output.sampling_mask_output = SamplingMaskOutput(
        token_ids=support_tokens,
        lengths=support_lens,
        selected_logprobs=selected_logprobs,
        support_logprobs=support_logprobs,
        statuses=statuses,
        num_accept_tokens=num_accept_tokens,
    )


def capture_eagle_sampling_mask_from_probs(
    *,
    sampling_info,
    logits_output,
    target_probs: torch.Tensor,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    accept_lens: torch.Tensor,
    tp_group=None,
) -> None:
    """Build ``logits_output.sampling_mask_output`` directly from the verifier's ``target_probs``.

    Slices only the rows requested in ``sampling_info.sampling_mask_batch_indices``,
    preserves tied entries kept by dense top-k/top-p renormalization up to
    ``sampling_mask_max_tokens`` (marking ``OVERFLOW`` when ties exceed the cap), and
    performs no host synchronization.
    """
    batch_indices = sampling_info.sampling_mask_batch_indices
    if batch_indices is None:
        return

    sel_accept = accept_index.index_select(0, batch_indices)
    valid_pos = sel_accept >= 0
    safe_sel = sel_accept.long().clamp_min(0)
    probs_flat = target_probs.reshape(-1, target_probs.shape[-1])
    mask_probs = probs_flat[safe_sel]
    output_tokens = torch.where(valid_pos, predict[safe_sel], 0)
    num_accept_tokens = accept_lens.index_select(0, batch_indices).clone()

    packed_size = _resolve_sampling_mask_cap(sampling_info, mask_probs.shape[-1])
    if packed_size <= 0:
        raise ValueError("Sampling-mask capture requires a positive finite top_k.")

    realized_lengths = (mask_probs > 0).sum(dim=-1, dtype=torch.int32)
    support_probs, support_tokens = torch.topk(
        mask_probs, k=packed_size, dim=-1, largest=True, sorted=True
    )
    support_tokens = support_tokens.to(torch.int32)
    support_lens = realized_lengths.clamp_max(packed_size)

    selected_prob = mask_probs.gather(-1, output_tokens.unsqueeze(-1)).squeeze(-1)
    selected_logprobs = torch.log(selected_prob)
    invalid = ~(selected_prob > 0) | ~torch.isfinite(selected_logprobs)
    overflow = realized_lengths > packed_size
    statuses = torch.where(
        invalid,
        int(SamplingMaskStatus.INVALID),
        torch.where(
            overflow,
            int(SamplingMaskStatus.OVERFLOW),
            int(SamplingMaskStatus.OK),
        ),
    ).to(torch.int8)

    support_capture_indices = sampling_info.sampling_support_logprobs_capture_indices
    support_logprobs = (
        torch.log(support_probs.index_select(0, support_capture_indices))
        if support_capture_indices is not None
        else None
    )

    greedy_mask = (sampling_info.top_ks <= 1).index_select(0, batch_indices)
    greedy_rows = greedy_mask[:, None]
    support_tokens = torch.where(
        greedy_rows[:, :, None],
        output_tokens[:, :, None].to(torch.int32),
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
    statuses = torch.where(
        greedy_rows,
        int(SamplingMaskStatus.OK),
        statuses,
    ).to(torch.int8)
    if support_logprobs is not None:
        support_logprobs = torch.where(
            greedy_rows.index_select(0, support_capture_indices)[:, :, None],
            torch.zeros_like(support_logprobs),
            support_logprobs,
        )

    # Padded accept slots are ignored by consumers; keep their status OK.
    statuses = torch.where(valid_pos, statuses, int(SamplingMaskStatus.OK)).to(
        torch.int8
    )

    if (
        tp_group is not None
        and tp_group.world_size > 1
        and dist.is_initialized()
        and tp_group.device_group is not None
    ):
        statuses_i32 = statuses.to(torch.int32)
        dist.all_reduce(statuses_i32, op=dist.ReduceOp.MAX, group=tp_group.device_group)
        statuses = statuses_i32.to(torch.int8)

    logits_output.sampling_mask_output = SamplingMaskOutput(
        token_ids=support_tokens,
        lengths=support_lens,
        selected_logprobs=selected_logprobs,
        support_logprobs=support_logprobs,
        statuses=statuses,
        num_accept_tokens=num_accept_tokens,
    )
