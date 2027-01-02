"""DCP sparse-attention top-2048 over LL xGMI peer scratch on gfx950, on with the
Kimi-K3.1 runtime master (SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION).

See ``csrc/dsa/dcp_ll_topk_hip.cuh``: exchanges only ``kCandK`` (448 at world=8)
ordered keys per rank via tagged 16-byte LL lines in the meta buffer tail of a
dedicated ``aiter.CustomAllreduce``, checks a certificate, and falls back
in-kernel to a 4-round radix histogram exchange on skewed rows. Replaces
``dcp_local_candidates_hip`` + all-gather + ``dcp_global_slots_localized_hip``
with 1 launch (2 when a local row spans 3+ register blocks). Same selected
scores; tied positions and slot order may differ.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch
import triton

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from tvm_ffi.module import Module

TOPK = 2048
_LOCAL_PER_THREAD = 16
_LOCAL_MIN_CHUNKS = 3
_FLAG_LINES = 16
_CLOCK_HZ = 100_000_000
WORLD_SIZES = (2, 4, 8)
_CAND_K = {8: 448, 4: 784, 2: 1400}
_ROW_LINES = {8: 128, 4: 224, 2: 400}


class DcpLLTopKComm(NamedTuple):
    comm: CustomAllreduce
    world_size: int
    max_rows: int
    epochs: torch.Tensor
    status: torch.Tensor
    deadline_ticks: int
    stop: bool


def scratch_bytes(world_size: int, max_rows: int) -> int:
    return (_FLAG_LINES + 2 * world_size * max_rows * _ROW_LINES[world_size]) * 16


def create_dcp_ll_topk_comm(
    cpu_group,
    device: torch.device,
    max_rows: int,
    *,
    deadline_s: float = 30.0,
    stop: bool = True,
) -> Optional[DcpLLTopKComm]:
    """Collective over ``cpu_group``; call once per process outside graph capture."""
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    world_size = torch.distributed.get_world_size(group=cpu_group)
    if world_size not in WORLD_SIZES or max_rows <= 0:
        return None
    comm = CustomAllreduce(
        cpu_group, device, max_size=(scratch_bytes(world_size, max_rows) + 1) // 2
    )
    if comm.disabled or comm.world_size not in WORLD_SIZES:
        return None
    return DcpLLTopKComm(
        comm=comm,
        world_size=comm.world_size,
        max_rows=max_rows,
        epochs=torch.zeros(max_rows, dtype=torch.int32, device=device),
        status=torch.zeros(1, dtype=torch.int32, device=device),
        deadline_ticks=int(deadline_s * _CLOCK_HZ),
        stop=stop,
    )


@cache_once
def _module(world_size: int, per: int, stop: bool) -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    args = make_cpp_args(world_size, per, stop)
    return load_jit(
        "dcp_ll_topk_hip",
        *args,
        cuda_files=["dsa/dcp_ll_topk_hip.cuh"],
        cuda_wrappers=[
            ("run_single", f"dcp_ll_topk::DcpLLTopKKernel<{args}>::run_single"),
            ("run_chunked", f"dcp_ll_topk::DcpLLTopKKernel<{args}>::run_chunked"),
        ],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
        extra_cuda_cflags=["-O3"],
    )


def _max_chunks(width: int, world_size: int) -> int:
    chunks = triton.cdiv(width, _LOCAL_PER_THREAD * 1024)
    if chunks < _LOCAL_MIN_CHUNKS:
        return 1
    return min(chunks, _LOCAL_PER_THREAD * 1024 // _CAND_K[world_size])


def dcp_ll_topk_localized_hip(
    comm: DcpLLTopKComm,
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    out_len: torch.Tensor,
    *,
    span: int,
    local_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The global top-2048 over LL xGMI peer scratch -> this rank's compacted
    local KV slots ``[rows, 2048]`` (int32, -1 padded), counts in ``out_len``."""
    rows = local_lens.shape[0]
    if local_out is None:
        local_out = torch.empty((rows, TOPK), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return local_out
    ll = local_lens.to(torch.int32)
    gl = global_lens.to(torch.int32)
    mod = _module(comm.world_size, _LOCAL_PER_THREAD, comm.stop)
    max_chunks = _max_chunks(logits.shape[1], comm.world_size)
    if max_chunks > 1:
        cand_k = _CAND_K[comm.world_size]
        chunk_keys = torch.empty(
            (rows, max_chunks, cand_k), dtype=torch.int32, device=logits.device
        )
        chunk_pos = torch.empty(
            (rows, max_chunks, cand_k), dtype=torch.int32, device=logits.device
        )
        mod.run_chunked(
            comm.comm._ptr,
            logits,
            ll,
            gl,
            page_table,
            chunk_keys,
            chunk_pos,
            local_out,
            out_len,
            comm.epochs,
            comm.status,
            comm.deadline_ticks,
            span,
            _LOCAL_MIN_CHUNKS,
        )
    else:
        mod.run_single(
            comm.comm._ptr,
            logits,
            ll,
            gl,
            page_table,
            local_out,
            out_len,
            comm.epochs,
            comm.status,
            comm.deadline_ticks,
            span,
        )
    return local_out


def warm_dcp_ll_topk(comm: DcpLLTopKComm, device: torch.device, page_size: int) -> None:
    """Compile the HIP module and touch both parity halves of every peer scratch
    row slot outside CUDA graph capture."""
    rows = comm.max_rows
    world = comm.world_size
    span = page_size * world
    n = max(2 * TOPK // world, _CAND_K[world] + 16)
    logits = torch.zeros((rows, n), dtype=torch.float32, device=device)
    ll = torch.full((rows,), n, dtype=torch.int32, device=device)
    gl = ll * world
    pt = torch.zeros(
        (rows, max(1, (n * world + span - 1) // span)), dtype=torch.int32, device=device
    )
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
    out_len = torch.empty((rows,), dtype=torch.int32, device=device)
    for _ in range(2):
        dcp_ll_topk_localized_hip(
            comm, logits, ll, gl, pt, out_len, span=span, local_out=out
        )
    torch.cuda.synchronize(device)
