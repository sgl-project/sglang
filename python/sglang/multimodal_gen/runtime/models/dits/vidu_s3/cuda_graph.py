# SPDX-License-Identifier: Apache-2.0
"""Breakable CUDA graphs for the Vidu S3 Mini backbone's rolling-window steps."""

from __future__ import annotations

from collections.abc import Callable

import torch

from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)


def graphs_enabled(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        from sglang.multimodal_gen.runtime.server_args import get_global_server_args

        return bool(get_global_server_args().enable_breakable_cuda_graph)
    except Exception:
        return False


class RollingWindowGraphRunner(BaseBreakableCudaGraphRunner):
    """Capture a step signature the second time it runs, then replay it.

    Once the KV window is full every chunk repeats the same shapes, so the
    first sighting runs eager and later ones replay. Inputs are copied into
    the captured buffers on each replay and outputs are cloned, so cached KV
    never aliases graph memory.
    """

    def __init__(self, forward: Callable, device: torch.device) -> None:
        super().__init__(forward, device)
        self._seen: set[tuple] = set()

    def _should_capture_on_call(self, key: tuple) -> bool:
        if key in self._seen:
            return True
        self._seen.add(key)
        return False


def _request_quality() -> str | None:
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context_or_none,
    )

    context = get_forward_context_or_none()
    forward_batch = getattr(context, "forward_batch", None)
    return getattr(getattr(forward_batch, "sampling_params", None), "quality", None)


def graph_runner(module, name: str, forward: Callable) -> RollingWindowGraphRunner:
    """The runner for ``name`` at this request's quality level.

    A graph bakes in the fast paths its quality level selected at capture, and
    the signature covers only tensors, so each level gets its own runner.
    """
    # Kept out of nn.Module registration so runners never show up in state_dict.
    runners = module.__dict__.setdefault("_vidu_s3_graph_runners", {})
    key = (name, _request_quality())
    runner = runners.get(key)
    if runner is None:
        runner = runners[key] = RollingWindowGraphRunner(forward, module.device)
    return runner
