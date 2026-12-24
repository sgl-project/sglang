# SPDX-License-Identifier: Apache-2.0
"""SANA-WM per-block streaming state and tensor cache keys."""

from typing import Tuple

import torch

# Streaming per-block cache: a 10-slot list per block (mirrors the reference
# SANA-WM forward_long). GDN blocks store recurrent state (0/1 main, 2 cam),
# the K short-conv prefix (4), and a STATE type flag (6); softmax blocks store
# a K/V concat-window (0/1 main, 2/3 cam) and a CONCAT type flag (6); all blocks
# store the FFN temporal-conv tail (9). Slots 5/7/8 are unused.
_NUM_STREAM_CACHE_SLOTS = 10
_SLOT_K = 0
_SLOT_V = 1
_SLOT_CAM_K = 2
_SLOT_CAM_V = 3
_SLOT_SHORTCONV = 4
_SLOT_TYPE_FLAG = 6
_SLOT_FFN_TCONV = 9
_CACHE_TYPE_CONCAT = 0.0
_CACHE_TYPE_STATE = 1.0


def _tensor_cache_key(tensor: torch.Tensor) -> Tuple:
    # Inference-mode tensors (e.g. an un-laundered camera tensor on the cfg=1.0
    # streaming path) raise on ._version access; they are never mutated, so 0 is safe.
    try:
        version = int(tensor._version)
    except (RuntimeError, AttributeError):
        version = 0
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.device),
        tensor.dtype,
        tensor.data_ptr(),
        version,
    )
