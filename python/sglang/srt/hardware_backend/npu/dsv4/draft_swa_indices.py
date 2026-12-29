"""Build physical FlashMLA slots for a block-noncausal DSpark window."""

from sgl_kernel_npu.operators.speculative import (
    DraftSWAReplay,
    build_draft_swa_slots,
)

__all__ = ["DraftSWAReplay", "build_draft_swa_slots"]
