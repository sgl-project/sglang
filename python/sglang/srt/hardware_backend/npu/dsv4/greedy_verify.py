"""Greedy fixed-width DSpark acceptance without a rank broadcast."""

import torch

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.srt.hardware_backend.npu.dsv4.fused_ops import get_dsv41_fused_op
from sglang.srt.sampling.verify_accept import BlockAccept


def try_greedy_verify(
    candidates: torch.Tensor,
    logits: torch.Tensor | None,
    draft_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> BlockAccept | None:
    """Keep target selection unchanged and fuse only the subsequent bookkeeping."""
    batch, width = candidates.shape
    if (
        not batch
        or not 3 <= width <= 9
        or logits is None
        or logits.ndim != 2
        or logits.shape[0] != batch * width
        or candidates.dtype != torch.int64
        or candidates.stride(1) != 1
        or draft_tokens.shape != (batch, width - 1)
        or draft_tokens.dtype != torch.int64
        or draft_tokens.stride(1) != 1
        or prefix_lens.shape != (batch,)
        or prefix_lens.dtype not in (torch.int32, torch.int64)
        or not candidates.device
        == logits.device
        == draft_tokens.device
        == prefix_lens.device
        or torch.compiler.is_compiling()
    ):
        return None
    verify = get_dsv41_fused_op(candidates.device.type, "sample", "greedy_verify_tail")
    if verify is None:
        return None
    predictions = sampling_argmax(logits).view(batch, width)
    correct, bonus, trim, accepted, updated, tokens = verify(
        candidates, predictions, draft_tokens, prefix_lens
    )
    return BlockAccept(
        num_correct_drafts=correct,
        bonus_tokens=bonus,
        cap_trim_lens=trim,
        accept_lens=accepted,
        new_seq_lens=updated,
        tokens=tokens,
    )
