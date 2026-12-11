"""Zero-barrier LL xGMI push-allgather for TP-row-sharded DCP=1 DSA top-2048 on gfx950.

See ``csrc/dsa/dsa_ll_allgather_hip.cuh``: exchanges ``slot`` rows of 2048 int32
per rank directly over uncached HIP IPC peer scratch using tagged 16-byte LL lines,
with no global barrier (~3.5-4.5 us vs ~10.2 us for AITER allgather_vec) and
overlapping cross-rank topk jitter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from tvm_ffi.module import Module

TOPK = 2048
WORLD_SIZES = (2, 4, 8)
MAX_SLOTS = 8
_CHUNKS_PER_ROW = TOPK // 4 // 64  # 8
_LINES_PER_CHUNK = 128


class DsaLLAllGatherComm(NamedTuple):
    comm: CustomAllreduce
    world_size: int
    rank: int
    max_slots: int
    epochs: torch.Tensor


def _scratch_bytes(world_size: int, max_slots: int) -> int:
    return 2 * world_size * max_slots * _CHUNKS_PER_ROW * _LINES_PER_CHUNK * 16


_COMM_CACHE: dict[tuple[int, int], Optional[DsaLLAllGatherComm]] = {}


def get_or_create_dsa_ll_ag_comm(
    tp_group, device: torch.device, max_slots: int = MAX_SLOTS
) -> Optional[DsaLLAllGatherComm]:
    """Lazily initialize the LL allgather communicator (must be called outside graph
    capture; returns None during capture if not yet initialized)."""
    world_size = getattr(tp_group, "world_size", 1)
    if world_size not in WORLD_SIZES:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (id(tp_group), dev_idx)
    if key in _COMM_CACHE:
        return _COMM_CACHE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is None:
        _COMM_CACHE[key] = None
        return None
    try:
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        nbytes = _scratch_bytes(world_size, max_slots)
        comm = CustomAllreduce(cpu_group, device, max_size=(nbytes + 1) // 2)
        if comm.disabled or comm.world_size != world_size:
            _COMM_CACHE[key] = None
            return None
        epochs = torch.zeros(
            max_slots * _CHUNKS_PER_ROW * (world_size - 1),
            dtype=torch.int32,
            device=device,
        )
        obj = DsaLLAllGatherComm(
            comm=comm,
            world_size=world_size,
            rank=tp_group.rank_in_group,
            max_slots=max_slots,
            epochs=epochs,
        )
        # Compile the JIT module and touch both epoch halves outside graph capture.
        warm_buf = torch.zeros((world_size, TOPK), dtype=torch.int32, device=device)
        for _ in range(2):
            dsa_ll_allgather_topk(obj, warm_buf, 1)
        torch.cuda.synchronize(device)
        _COMM_CACHE[key] = obj
        return obj
    except Exception:
        _COMM_CACHE[key] = None
        return None


@cache_once
def _module(world_size: int) -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    args = make_cpp_args(world_size)
    return load_jit(
        "dsa_ll_allgather_hip",
        *args,
        cuda_files=["dsa/dsa_ll_allgather_hip.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::dsa_ll_allgather::DsaLLAllGatherKernel<{args}>::run"),
        ],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
        extra_cuda_cflags=["-O3"],
    )


def dsa_ll_allgather_topk(
    comm: DsaLLAllGatherComm, buf: torch.Tensor, slot: int
) -> bool:
    """In-place LL allgather of ``buf`` [world * slot, 2048] int32 where
    ``buf[rank * slot : (rank + 1) * slot]`` holds this rank's rows."""
    if slot < 1 or slot > comm.max_slots:
        return False
    _module(comm.world_size).run(
        int(comm.comm._ptr),
        buf,
        comm.epochs,
        int(slot),
        int(comm.max_slots),
        int(comm.rank),
    )
    return True
