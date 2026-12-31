# SPDX-License-Identifier: Apache-2.0
from sglang.srt.hardware_backend.npu import utils as npu_utils


def get_vit_grid(item) -> tuple[int, int]:
    """Read the processor's grid directly, without two dynamic attribute lookups."""
    metadata = item.model_specific_data
    return int(metadata["n_vit_h"]), int(metadata["n_vit_w"])


def use_fp32_vision_gate(forward_batch) -> bool:
    """Keep text routing stable when a neighbour adds an image to prefill."""
    if forward_batch is None:
        return False
    mode = forward_batch.global_forward_mode or forward_batch.forward_mode
    return mode.is_extend_without_speculative() and npu_utils.is_npu_arch35()


def needs_vision_topk(forward_batch, *, gather_dp_rows: bool) -> bool:
    """Decide from host metadata, without synchronizing the device token IDs."""
    if forward_batch is None:
        return True
    # A DP gather may include images from another rank even on a local idle
    # rank. Use the global mode in that case. A2A routes before dispatch.
    if gather_dp_rows:
        mode = forward_batch.global_forward_mode
        return mode is None or mode.is_extend_without_speculative()
    return (
        forward_batch.forward_mode.is_extend_without_speculative()
        and forward_batch.mm_input_embeds is not None
    )
