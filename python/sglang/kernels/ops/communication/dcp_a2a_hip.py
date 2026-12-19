"""Fused DCP8 XGMI pull all-to-all + LSE combine on ROCm (csrc/dsa/dcp_a2a_hip.cuh)."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from tvm_ffi.module import Module

WORLD_SIZE: int = 8
NUM_BLOCKS: int = 64
MAX_SLOTS: int = 4608
MAX_HEAD_DIM: int = 512
_VECS_PER_SLOT: int = MAX_HEAD_DIM // 8 + 1
_A2A_DATA_BYTES: int = 2 * MAX_SLOTS * WORLD_SIZE * _VECS_PER_SLOT * 16
# csrc/dsa/dcp_topk_gather_hip.cuh shares the IPC memory: two halves of [rows, kRowWords]
# words (2048 fp32 scores, 512 cut keys, a 4-word header) after the a2a data, and one flag word
# per row per rank after the a2a flags. 384 rows cover c48 DCP8 verify batches (48 x 6..8).
TOPK_MAX_ROWS: int = 384
_TOPK_ROW_WORDS: int = 2048 + 512 + 4
TOPK_DATA_OFFSET: int = _A2A_DATA_BYTES
TOPK_DATA_BYTES: int = 2 * TOPK_MAX_ROWS * _TOPK_ROW_WORDS * 4
DATA_BYTES: int = _A2A_DATA_BYTES + TOPK_DATA_BYTES
_FLAG_BYTES: int = (NUM_BLOCKS + TOPK_MAX_ROWS) * WORLD_SIZE * 4


class DcpLLComm(NamedTuple):
    comm: CustomAllreduce
    data_ptrs: torch.Tensor
    epochs: torch.Tensor
    # Per-row epochs, followed by the cumulative count of full-row pulls.
    topk_state: Optional[torch.Tensor] = None
    # maximum rows supported by the top-k gather IPC region (grid capped to CU count)
    topk_max_rows: int = 0
    # collectively agreed at init: every rank has unmasked HSA_CU_MASK and >= NUM_BLOCKS stream CUs
    a2a_enabled: bool = True
    a2a_stream: Optional[torch.cuda.Stream] = None
    a2a_validated_streams: frozenset[int] = frozenset()


def preflight_dcp_a2a_hip() -> bool:
    """Local preflight: verify AITER CustomAllreduce import and JIT compile succeed."""
    try:
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        from sglang.kernels.ops.communication.dcp_topk_gather_hip import (
            preload_dcp_topk_gather_hip,
        )

        _ = CustomAllreduce
        _module()
        # the top-k gather shares this communicator; a rank failing to build it opts every rank out
        preload_dcp_topk_gather_hip()
        return True
    except Exception:
        return False


def create_dcp_ll_comm(
    cpu_group, device: torch.device, data_ptrs_list: list[int]
) -> Optional[DcpLLComm]:
    """Wrap an aiter signal communicator + cached IPC data pointers for DCP8."""
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    with torch.cuda.device(device):
        comm = CustomAllreduce(cpu_group, device, max_size=max(_FLAG_BYTES, 4096))
        if comm.disabled or comm.world_size != WORLD_SIZE:
            return None
        if len(data_ptrs_list) != WORLD_SIZE:
            return None
        data_ptrs = torch.tensor(data_ptrs_list, dtype=torch.int64, device="cpu")
        epochs = torch.zeros(NUM_BLOCKS, dtype=torch.int32, device=device)
        topk_state = torch.zeros(TOPK_MAX_ROWS + 1, dtype=torch.int32, device=device)
        # Pre-compile JIT module outside graph capture.
        _module()
        return DcpLLComm(
            comm=comm,
            data_ptrs=data_ptrs,
            epochs=epochs,
            topk_state=topk_state,
            topk_max_rows=TOPK_MAX_ROWS,
        )


@cache_once
def _module() -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    return load_jit(
        "dsa_dcp_a2a_hip",
        cuda_files=["dsa/dcp_a2a_hip.cuh"],
        cuda_wrappers=[
            ("run", "dcp_a2a_hip::DcpA2aLseKernel::run"),
        ],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
        extra_cuda_cflags=["-O3"],
    )


def dcp_a2a_hip_shape_eligible(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    comm: Optional[DcpLLComm],
) -> bool:
    """Rank-invariant shape, dtype, and device eligibility for fused DCP8 HIP kernel.

    Contiguity and pointer alignment are normalized per rank inside
    ``dcp_a2a_lse_reduce_hip`` so ranks never diverge on collective selection.
    """
    if comm is None or not comm.a2a_enabled:
        return False
    if cp_attn_out.dim() != 3 or cp_attn_lse.dim() != 2:
        return False
    if not (cp_attn_out.is_cuda and cp_attn_lse.is_cuda):
        return False
    if (
        cp_attn_out.device != comm.epochs.device
        or cp_attn_lse.device != comm.epochs.device
    ):
        return False
    b, h_total, d = cp_attn_out.shape
    return (
        b > 0
        and h_total > 0
        and h_total % WORLD_SIZE == 0
        and b * (h_total // WORLD_SIZE) <= MAX_SLOTS
        and d in (128, 512)
        and cp_attn_out.dtype == torch.bfloat16
        and cp_attn_lse.dtype == torch.float32
        and cp_attn_lse.shape == (b, h_total)
    )


def dcp_a2a_lse_reduce_hip(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    comm: DcpLLComm,
    *,
    is_lse_base_on_e: bool = True,
) -> torch.Tensor:
    """Fused XGMI pull all-to-all + LSE combine for DCP8 BF16 attention partials."""
    if not (cp_attn_out.is_contiguous() and cp_attn_out.data_ptr() % 16 == 0):
        cp_attn_out = cp_attn_out.clone(memory_format=torch.contiguous_format)
    if not (cp_attn_lse.is_contiguous() and cp_attn_lse.data_ptr() % 4 == 0):
        cp_attn_lse = cp_attn_lse.clone(memory_format=torch.contiguous_format)
    b, h_total, d = cp_attn_out.shape
    h_local = h_total // WORLD_SIZE
    out = cp_attn_out.new_empty((b, h_local, d))
    caller_stream = torch.cuda.current_stream(cp_attn_out.device)
    if (
        comm.a2a_stream is not None
        and caller_stream.cuda_stream not in comm.a2a_validated_streams
    ):
        pinned = comm.a2a_stream
        pinned.wait_stream(caller_stream)
        with torch.cuda.stream(pinned):
            _module().run(
                cp_attn_out,
                cp_attn_lse,
                out,
                int(comm.comm._ptr),
                comm.data_ptrs,
                comm.epochs,
                bool(is_lse_base_on_e),
            )
        caller_stream.wait_stream(pinned)
    else:
        _module().run(
            cp_attn_out,
            cp_attn_lse,
            out,
            int(comm.comm._ptr),
            comm.data_ptrs,
            comm.epochs,
            bool(is_lse_base_on_e),
        )
    return out
