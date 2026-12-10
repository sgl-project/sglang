# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Ascend Triton-NPU device helpers for DCP kernels."""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_cann_extension = None
if triton is not None:
    try:
        import triton.language.extra.cann.extension as _cann_extension  # type: ignore
    except ImportError:
        _cann_extension = None


def _resolve_triton_ascend_op(op_name: str):
    if triton is None:
        return None
    if _cann_extension is not None:
        op = getattr(_cann_extension, op_name, None)
        if op is not None:
            return op
    return getattr(tl, op_name, None)


get_element = _resolve_triton_ascend_op("get_element")

_NUM_VECTORCORE = -1


def is_triton_ascend_available() -> bool:
    return triton is not None and get_element is not None


def init_npu_triton_device_properties() -> int:
    """Query and cache NPU vector-core count once outside graph capture."""
    global _NUM_VECTORCORE
    if _NUM_VECTORCORE > 0:
        return _NUM_VECTORCORE
    if triton is None:
        raise RuntimeError("Triton-Ascend is not installed.")
    device_properties: dict[str, Any] = (
        triton.runtime.driver.active.utils.get_device_properties(
            torch.npu.current_device()
        )
    )
    num_vectorcore = int(device_properties.get("num_vectorcore", -1))
    if num_vectorcore <= 0:
        raise RuntimeError(
            f"Failed to query NPU vector-core count from Triton driver: {device_properties!r}"
        )
    _NUM_VECTORCORE = num_vectorcore
    return _NUM_VECTORCORE


def get_npu_vectorcore_num() -> int:
    if _NUM_VECTORCORE <= 0:
        return init_npu_triton_device_properties()
    return _NUM_VECTORCORE
