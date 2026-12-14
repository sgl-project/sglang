# SPDX-License-Identifier: Apache-2.0
"""Helpers for weight cache loads and the weights they share."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.overrides import TorchFunctionMode

from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadFormat, LoadGroup
from sglang.srt.runtime_context import get_model, get_parallel

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.model_loader.loader import BaseModelLoader


def assert_weight_cache_inactive(op: str) -> None:
    """Refuse ``op`` while the weight cache is active: the model weights are the
    daemon's, shared with every engine attached to it, so changing them in place
    would change them for all of them."""
    mode = get_model().weight_cache_mode
    if mode != "off":
        raise RuntimeError(
            f"[weight_cache] {op} is not supported while the weight cache is "
            f"active (--weight-cache-mode {mode}): model weights are shared with "
            "the daemon and every co-attached engine, so changing them in place "
            "would corrupt them all. Restart with --weight-cache-mode off to use "
            "this operation."
        )


def shares_weights(loader: Optional[BaseModelLoader]) -> bool:
    """Whether the weights that ``loader`` loaded or published are shared.

    Shared weights are read-only: nothing may write them in place (weight updates,
    EPLB rebalancing, releasing or restoring weight memory).
    """
    return bool(getattr(loader, "has_shared_weights", False))


def load_format_identity(fmt: Any) -> tuple[str, str]:
    """Canonical identity of a load format, including custom loader classes."""
    if isinstance(fmt, str):
        return ("format", LoadFormat(fmt.lower()).value)
    if isinstance(fmt, type):
        return ("class", f"{fmt.__module__}.{fmt.__qualname__}")
    raise ValueError(f"Unsupported load format {fmt!r}")


def resolve_load_group(load_group: LoadGroup) -> Optional[GroupCoordinator]:
    """The ranks that synchronize on one load, from ``LoadConfig.load_group``.

    SnapshotLoader resolves this inside load_model() and reuses the same group
    for publish_snapshot().
    The default is every rank of a distributed run: each TP and PP rank, across
    nodes (EP and DP groups are subsets of those ranks and add none). A single
    process has no group (None), and an explicit None, as for collective
    loading, means each rank loads alone. A model that loads on one PP stage
    only, such as a draft, passes get_pp_stage_load_group(), taken before the
    draft's contexts change the parallel topology.
    """
    if load_group is _DEFAULT_LOAD_GROUP:
        return (
            get_parallel().world_group if torch.distributed.is_initialized() else None
        )
    return load_group


class MetaDeviceGuard(TorchFunctionMode):
    """Reject explicit accelerator placement that overrides the meta default."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        device = kwargs.get("device")
        if func is torch.Tensor.to and len(args) > 1:
            target = args[1]
            if isinstance(target, (str, int, torch.device)):
                device = target
            elif isinstance(target, torch.Tensor):
                device = target.device
        if (
            getattr(func, "__name__", None) in ("cuda", "xpu", "npu")
            or isinstance(device, int)
            or (device is not None and torch.device(device).type not in ("cpu", "meta"))
        ):
            raise RuntimeError(
                "Meta-device initialization attempted to allocate accelerator memory"
            )
        return func(*args, **kwargs)
