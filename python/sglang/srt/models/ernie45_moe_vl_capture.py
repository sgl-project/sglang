"""Helpers for capturing routed experts from ERNIE-4.5-VL mixed-modal batches."""

from contextlib import contextmanager

import torch


@contextmanager
def suppress_routed_experts_capture(*topk_modules):
    """Temporarily stop TopK from capturing compacted token rows."""
    previous = [
        module.topk_config.allow_routed_experts_capture
        for module in topk_modules
    ]
    for module in topk_modules:
        module.topk_config.allow_routed_experts_capture = False
    try:
        yield
    finally:
        for module, value in zip(topk_modules, previous):
            module.topk_config.allow_routed_experts_capture = value


def scatter_mixed_routed_experts(text_ids, vision_ids, visual_token_rows):
    """Place compacted text/vision ids back at their original batch rows."""
    result = torch.empty(
        (visual_token_rows.numel(), text_ids.shape[1]),
        dtype=text_ids.dtype,
        device=text_ids.device,
    )
    result[~visual_token_rows] = text_ids
    result[visual_token_rows] = vision_ids
    return result
