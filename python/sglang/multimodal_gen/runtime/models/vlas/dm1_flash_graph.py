# SPDX-License-Identifier: Apache-2.0
"""Tensor parallel helpers shared by the DM1-Flash CUDA graph runners."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch

from sglang.multimodal_gen.runtime.distributed import communication_op
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    GraphCaptureContext,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_group
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def build_on_every_rank(
    what: str,
    build: Callable[[], Any],
    device: torch.device,
    tp_size: int,
) -> Any:
    """Return ``build()``, or None on every rank when one rank fails or builds nothing."""
    built = None
    try:
        built = build()
    except Exception as exc:  # the other ranks wait for this rank's vote below
        logger.warning("DM1-Flash runs without the %s: %s", what, exc)
    if tp_size > 1:
        failed = torch.tensor([int(not built)], dtype=torch.int32, device=device)
        if communication_op.tensor_model_parallel_all_reduce(failed).item():
            return None
    return built or None


def capture_or_none(what: str, capture: Callable[[], Any], tp_size: int) -> Any:
    """Return ``capture()``, or None when it fails and no other rank takes part."""
    try:
        return capture()
    except Exception as exc:
        # The peers still wait in this capture's collectives, so startup must abort.
        if tp_size > 1:
            raise
        logger.warning("DM1-Flash runs without the %s: %s", what, exc)
        return None


def capture_graph(
    run: Callable[[], Any],
    device: torch.device,
    tp_size: int,
    *,
    warm_runs: int = 2,
    stream: torch.cuda.Stream | None = None,
    pool: Any = None,
) -> tuple[torch.cuda.CUDAGraph, Any]:
    """Settle lazy allocations with eager runs, then record one run and its output."""
    stream = stream or torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(warm_runs):
            run()
    current.wait_stream(stream)
    if tp_size > 1:
        torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with (
        get_tp_group().graph_capture(GraphCaptureContext(stream))
        if tp_size > 1
        else nullcontext(),
        torch.cuda.graph(graph, pool=pool, stream=stream),
    ):
        output = run()
    current.wait_stream(stream)
    return graph, output
