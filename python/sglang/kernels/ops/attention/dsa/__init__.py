"""DeepSeek DSA kernels (RFC #29630, Phase 2.5)."""

from .paged_mqa_logits import (
    aiter_paged_mqa_logits,
    aiter_paged_mqa_logits_grouped_schedule,
    aiter_paged_mqa_logits_persistent_schedule,
    aiter_paged_mqa_logits_verify,
    can_use_aiter_paged_mqa_logits_grouped_schedule,
    deepgemm_paged_mqa_logits_native,
    deepgemm_paged_mqa_logits_split,
    flashinfer_paged_mqa_logits,
    flashinfer_paged_mqa_split,
)

__all__ = [
    "aiter_paged_mqa_logits",
    "aiter_paged_mqa_logits_grouped_schedule",
    "aiter_paged_mqa_logits_persistent_schedule",
    "aiter_paged_mqa_logits_verify",
    "can_use_aiter_paged_mqa_logits_grouped_schedule",
    "deepgemm_paged_mqa_logits_native",
    "deepgemm_paged_mqa_logits_split",
    "flashinfer_paged_mqa_logits",
    "flashinfer_paged_mqa_split",
]
