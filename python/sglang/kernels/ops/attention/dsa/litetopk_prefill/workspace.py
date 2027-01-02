"""Shared fixed-size per-device zero-initialized workspace for LiteTopK prefill kernels."""

from __future__ import annotations

from typing import Dict

import torch

from sglang.kernels.arch import current_arch

# One per device: launches sharing it must not overlap (indexer calls on two streams at once).
# Every kernel leaves its slice zeroed between launches.
# TODO(DarkSharpness): borrow it from a per-stream zero allocator;
# a kernel that leaves its scratch zero can share it.
_WORKSPACE: Dict[int, torch.Tensor] = {}


def _init_full_workspace(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _WORKSPACE.get(idx)
    if buf is None:
        # Round the indexer slice up to 32 int32s (128 B) so fallback_state sits on its own cache line.
        ws_len = ((2 * current_arch().num_sms + 31) // 32) * 32
        buf = torch.zeros((ws_len + 4,), dtype=torch.int32, device=device)
        _WORKSPACE[idx] = buf
    return buf


def get_workspace(device: torch.device) -> torch.Tensor:
    return _init_full_workspace(device)[:-4]


def get_fallback_state(device: torch.device) -> torch.Tensor:
    return _init_full_workspace(device)[-4:]
