"""Resolve optional V4.1 operators after the NPU device has been selected."""

import functools
from importlib import import_module
from typing import Callable, Optional

import torch

from sglang.srt.hardware_backend.npu.utils import (
    is_npu_arch22,
    is_npu_arch35,
    is_npu_op_supported,
)


@functools.cache
def get_dsv41_fused_op(device_type: str, group: str, name: str) -> Optional[Callable]:
    """Restrict the shared path to A3 and A5, not all arch22 devices."""
    if device_type != "npu" or not (
        is_npu_arch35()
        or (is_npu_arch22() and torch.npu.get_device_name().startswith("Ascend910_93"))
    ):
        return None
    module_name = f"sgl_kernel_npu.operators.{group}"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        return None
    operator = getattr(module, name, None)
    return operator if operator is not None and is_npu_op_supported(operator) else None
