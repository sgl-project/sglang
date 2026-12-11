"""The TP group's TLX workspace for the Muse Spark decode-step gathers on gfx950 (``SGLANG_USE_TLX_DECODE_GATHERS``): the
FP32 vocab-shard logits before the final softcap, and the DFlash context fc's column slices (decode steps, and the
prefill chunks the workspace is sized for). Both pull from the workspace's symmetric input
(``kernels/ops/communication/tlx.py``), so a caller stages its local block there first.

Calls are collective and ordered on one stream; the workspace is separate from the sequence-parallel prefill one, so
the two never race on the input buffer or the barrier counters.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_ENABLED = envs.SGLANG_USE_TLX_DECODE_GATHERS.get()
_ws = None


def make_workspace(max_bytes: int) -> None:
    """Create the workspace once, holding up to ``max_bytes`` of input per rank. Collective over the TP group: at load
    time only, never inside a forward or a graph capture."""
    global _ws
    if not (_ENABLED and _ws is None and torch.version.hip):
        return
    from sglang.kernels.ops.communication import tlx as tlx_comm

    group = get_parallel().tp_group
    if group.world_size == 1 or not tlx_comm.collectives_supported(group.device):
        logger.warning(
            "SGLANG_USE_TLX_DECODE_GATHERS needs gfx950, TP > 1 and TLX that keeps volatile spin loops "
            "(uTLX 3.9.0.post8 or later, or fbtriton); using the default gathers"
        )
        return
    # The workspace counts BF16 elements.
    _ws = tlx_comm.make_workspace(-(-max_bytes // 2), group.device_group)


def staging_view(rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor | None:
    """The workspace input view a ``[rows, cols]`` gather reads from (the same on every rank), for a producer to write
    into directly; None when it does not fit or its rows are not whole 16-byte vectors."""
    size = dtype.itemsize
    if _ws is None or cols * size % 16 or rows * cols * size > 2 * _ws.max_numel:
        return None
    return _ws.input(rows, cols, dtype=dtype)


def _stage(x: torch.Tensor) -> torch.Tensor | None:
    """``x`` at the start of the workspace input (copied there unless a producer already wrote it in place), or None
    when the workspace does not take it."""
    if x.dim() != 2:
        return None
    staged = staging_view(x.shape[0], x.shape[1], x.dtype)
    if staged is not None and staged.data_ptr() != x.data_ptr():
        staged.copy_(x)
    return staged


def gather_rank_major(x: torch.Tensor) -> torch.Tensor | None:
    """Every rank's ``x [rows, C]`` as ``[world, rows, C]``, or None when the workspace does not take ``x``."""
    staged = _stage(x)
    if staged is None:
        return None
    from sglang.kernels.ops.communication import tlx as tlx_comm

    out = x.new_empty((_ws.world, *x.shape))
    tlx_comm.all_gather(staged, _ws, out.view(-1, x.shape[1]))
    return out


def gather_columns(x: torch.Tensor) -> torch.Tensor | None:
    """Every rank's ``x [rows, C]`` concatenated along columns, ``[rows, world * C]``, or None when the workspace does
    not take ``x``."""
    staged = _stage(x)
    if staged is None:
        return None
    from sglang.kernels.ops.communication import tlx as tlx_comm

    out = x.new_empty((x.shape[0], _ws.world * x.shape[1]))
    tlx_comm.all_gather_columns(staged, _ws, out)
    return out
