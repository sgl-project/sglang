"""Optional TileKernels operators for the Ascend 950 V4.1 paths."""

import logging
from functools import cache
from importlib import import_module
from importlib.util import find_spec

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

logger = logging.getLogger(__name__)


@cache
def _load_tile_kernels_op(module, name):
    if find_spec("tile_kernels") is None or find_spec("tilelang") is None:
        return None
    if find_spec("tilelang.ascend") is None:
        return None
    op = getattr(import_module(f"tile_kernels.{module}"), name, None)
    if op is not None:
        logger.info("DSV41_TILE_KERNELS=%s", name)
    return op


def get_tile_kernels_op(device, module, name):
    if device.type == "npu" and is_npu_arch35():
        return _load_tile_kernels_op(module, name)
    return None
