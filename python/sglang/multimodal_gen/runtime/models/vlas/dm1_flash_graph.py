# SPDX-License-Identifier: Apache-2.0
"""Tensor parallel helpers shared by the DM1-Flash CUDA graph runners."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch


def tp_graph_capture_ctx(stream: torch.cuda.Stream, tp_size: int, tp_group: Any = None):
    if tp_size <= 1:
        return nullcontext()
    from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
        GraphCaptureContext,
    )

    if tp_group is not None:
        return tp_group.graph_capture(GraphCaptureContext(stream))
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_tp_group,
        model_parallel_is_initialized,
    )

    if model_parallel_is_initialized() and get_tp_group().world_size > 1:
        return get_tp_group().graph_capture(GraphCaptureContext(stream))
    return nullcontext()


def tp_sync_any_failed(
    failed: bool, device: torch.device, tp_size: int, tp_group: Any = None
) -> bool:
    if tp_size <= 1:
        return failed
    flag = torch.tensor([1 if failed else 0], dtype=torch.int32, device=device)
    if tp_group is not None:
        flag = tp_group.all_reduce(flag)
    else:
        from sglang.multimodal_gen.runtime.distributed.communication_op import (
            tensor_model_parallel_all_reduce,
        )

        flag = tensor_model_parallel_all_reduce(flag)
    return int(flag.item()) > 0
