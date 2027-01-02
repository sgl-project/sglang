from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa.dcp_topk_hip import TOPK
from sglang.kernels.ops.communication.dcp_a2a_hip import (
    TOPK_DATA_BYTES,
    TOPK_DATA_OFFSET,
    WORLD_SIZE,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.communication.dcp_a2a_hip import DcpLLComm

GATHER_MAX_ROWS = 384


@cache_once
def _gather_module() -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    return load_jit(
        "dcp_topk_gather_hip",
        cuda_files=["dsa/dcp_topk_gather_hip.cuh"],
        cuda_wrappers=[
            ("run", "DcpTopkGatherHip::run"),
            ("grid_size", "DcpTopkGatherHip::grid_size"),
        ],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
    )


def preload_dcp_topk_gather_hip() -> None:
    """Compile dcp_topk_gather_hip's kernel; a launch inside graph capture must not."""
    _gather_module()


def supports_dcp_topk_gather_hip(
    rows: int, topk: int, world: int, comm: Optional[DcpLLComm], device: torch.device
) -> bool:
    """Whether dcp_topk_gather_hip serves this batch; the same on every rank, which hold the
    communicator collectively and see the same row count."""
    return (
        comm is not None
        and comm.topk_state is not None
        and comm.topk_state.device == device
        and topk == TOPK
        and world == WORLD_SIZE
        and 0 < rows <= min(comm.topk_max_rows, GATHER_MAX_ROWS)
    )


def dcp_topk_gather_hip(
    scores: torch.Tensor,
    positions: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    out_len: torch.Tensor,
    span: int,
    comm: DcpLLComm,
) -> torch.Tensor:
    """The global top-2048 of the ranks' dcp_local_candidates_hip scores, exchanged inside the
    launch: this rank's winners as local KV slots (slot // world) compacted to the front of
    out [rows, 2048], -1 after, and their counts in out_len [rows].

    Equal to dcp_global_slots_hip over the all-gathered scores followed by
    dcp_localize_compact. Every rank of the group must run it in the same order."""
    _gather_module().run(
        scores,
        positions,
        global_lens,
        page_table,
        out,
        out_len,
        int(comm.comm._ptr),
        comm.data_ptrs,
        TOPK_DATA_OFFSET,
        TOPK_DATA_BYTES,
        comm.topk_state,
        span,
    )
    return out
