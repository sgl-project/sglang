import weakref
from typing import Optional

import torch

from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)

# Only the current forward owns the cached masks. Never reuse eager decisions
# during graph capture: the image positions can change on replay.
_mask_owner = None
_masks = {}


def get_image_mask(
    rows: int,
    input_ids: torch.Tensor,
    image_token_id: int,
    *,
    skip_text_only: bool = False,
) -> Optional[torch.Tensor]:
    if (
        torch.compiler.is_compiling()
        or not has_forward_context()
        or (input_ids.device.type == "npu" and torch.npu.is_current_stream_capturing())
        or is_in_prefill_graph_scope()
    ):
        return input_ids[:rows] == image_token_id

    owner = get_forward_context().moe_num_token_non_padded
    if owner is None:
        return input_ids[:rows] == image_token_id
    global _mask_owner
    if _mask_owner is None or _mask_owner() is not owner:
        _mask_owner = weakref.ref(owner)
        _masks.clear()

    # Attention TP creates a new view of the same slice at each layer.
    key = (
        input_ids.untyped_storage(),
        input_ids.storage_offset(),
        input_ids.stride(),
        input_ids.dtype,
        rows,
        image_token_id,
        skip_text_only,
    )
    if key not in _masks:
        mask = input_ids[:rows] == image_token_id
        if skip_text_only:
            has_image = mask.any().to("cpu", non_blocking=True)
            ready = None if mask.is_cpu else torch.npu.current_stream().record_event()
            _masks[key] = (mask, has_image, ready)
        else:
            _masks[key] = mask

    entry = _masks[key]
    if isinstance(entry, tuple):
        mask, has_image, ready = entry
        # Until the copy completes, run both gates and select on device.
        if ready is not None and not ready.query():
            return mask
        _masks[key] = mask if has_image else None
    return _masks[key]
