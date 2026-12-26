"""Stateless, device-aware CUDA compute-capability predicates (no process cache)."""

from __future__ import annotations

from collections.abc import Collection
from typing import Optional

import torch

SM100_SM103_CAPABILITIES: tuple[tuple[int, int], ...] = ((10, 0), (10, 3))


def cuda_device_capability(
    device: torch.device | int | None = None,
) -> Optional[tuple[int, int]]:
    if (
        torch.version.cuda is None
        or getattr(torch.version, "hip", None) is not None
        or not torch.cuda.is_available()
    ):
        return None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        device_index: Optional[int] = device.index
    else:
        device_index = device
    return (
        torch.cuda.get_device_capability()
        if device_index is None
        else torch.cuda.get_device_capability(device_index)
    )


def is_cuda_sm_at_least(
    min_major: int, device: torch.device | int | None = None
) -> bool:
    cap = cuda_device_capability(device)
    return cap is not None and cap[0] >= min_major


def is_cuda_sm(major: int, device: torch.device | int | None = None) -> bool:
    cap = cuda_device_capability(device)
    return cap is not None and cap[0] == major


def is_cuda_sm_in(
    capabilities: Collection[tuple[int, int]],
    device: torch.device | int | None = None,
) -> bool:
    cap = cuda_device_capability(device)
    return cap is not None and cap in capabilities
