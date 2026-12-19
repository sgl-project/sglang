# SPDX-License-Identifier: Apache-2.0
"""Symmetric-memory ``multimem.st`` all-gather along the hidden (last) dim.

Each rank stores its ``[T, H/TP]`` shard into a multicast buffer in one NVLink
pass instead of an NCCL ring; ``create_state`` rendezvous once so launches are
CUDA-graph capturable.
"""

import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl

from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
)
from sglang.srt.utils import is_cuda, is_gfx95_supported

logger = logging.getLogger(__name__)

# Each thread moves _NUMEL_PER_THREAD bf16 via one 128-bit multimem op; the
# grid-strided block count is tunable in [_MIN_BLOCKS, _MAX_BLOCKS].
_BLOCK_THREADS = 1024
_NUMEL_PER_THREAD = 8
_MIN_BLOCKS = 4
_MAX_BLOCKS = 32


# ------------------------------------------------------------------------------
# Low-level PTX helpers
# ------------------------------------------------------------------------------


@triton.jit
def _multimem_st_128(multicast_ptrs, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[multicast_ptrs, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _local_ld_128(in_ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra end;
            ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[in_ptr, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_tid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_ntid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_flat_tid():
    tid_x, tid_y, tid_z = _get_tid()
    ntid_x, ntid_y, _ = _get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def _sync_threads():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _send_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.relaxed.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _send_signal_release(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.release.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.relaxed.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal_acquire(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.acquire.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _blockwise_barrier(
    signal_pad_ptrs,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    sem: tl.constexpr,
):
    block_id = (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )
    flat_tid = _get_flat_tid()

    remote_ranks = tl.arange(0, world_size)
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(signal_pad_ptrs + remote_ranks).to(
        tl.pointer_type(tl.uint32)
    )
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        if sem == "relaxed":
            _send_signal(send_addrs)
            _wait_signal(wait_addrs)
        else:
            _send_signal_release(send_addrs)
            _wait_signal_acquire(wait_addrs)


@triton.jit
def _all_gather_kernel_inner(
    input_ptr,
    multicast_ptr,
    signal_pad_ptr,
    total_tokens,
    hidden_offset,
    LOCAL_HIDDEN: tl.constexpr,
    TOTAL_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SKIP_ENTRY_SYNC: tl.constexpr,
) -> None:
    if SKIP_ENTRY_SYNC == 0:
        _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
        _sync_threads()

    chunks_per_row: tl.constexpr = LOCAL_HIDDEN // NUMEL_PER_THREAD
    total_hidden_chunks: tl.constexpr = TOTAL_HIDDEN // NUMEL_PER_THREAD
    hidden_offset_chunks = hidden_offset // NUMEL_PER_THREAD
    total_chunks = total_tokens * chunks_per_row

    pid = tl.program_id(axis=0)
    tid = _get_flat_tid()
    block_start = pid * BLOCK_SIZE

    while block_start < total_chunks:
        chunk = block_start + tid
        mask = chunk < total_chunks
        row = chunk // chunks_per_row
        col_chunk = chunk % chunks_per_row

        in_ptr = input_ptr.to(tl.pointer_type(tl.uint64)) + chunk * 2
        out_chunk = row * total_hidden_chunks + hidden_offset_chunks + col_chunk
        out_ptr = (
            multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64)) + out_chunk * 2
        )
        x, y, z, w = _local_ld_128(in_ptr, mask)
        _multimem_st_128(out_ptr, x, y, z, w, mask)
        block_start += tl.num_programs(axis=0) * BLOCK_SIZE

    _sync_threads()
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")


# ------------------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------------------


@dataclass
class MultimemAllGatherState:
    group: dist.ProcessGroup
    rank_in_group: int
    world_size: int
    device: torch.device
    max_token_num: int
    hidden_dim: int
    comm_buff: torch.Tensor
    # Rendezvous handle; stable for the buffer's lifetime, resolved once.
    symm_mem_hdl: Any


def create_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_tokens: int,
    hidden_size: int,
    device: torch.device | None = None,
) -> MultimemAllGatherState:
    """Allocate and rendezvous the symmetric-memory buffer. Collective: call
    once outside CUDA-graph capture with identical args on every rank."""
    assert type(group) is dist.ProcessGroup, f"Expected ProcessGroup, got {type(group)}"
    assert hidden_size % _NUMEL_PER_THREAD == 0, (
        f"hidden_size={hidden_size} must be a multiple of {_NUMEL_PER_THREAD} "
        f"bf16 for 16-byte multimem.st row alignment"
    )
    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")

    # Pad holds _MAX_BLOCKS * world_size uint32 slots; max() never shrinks it.
    pad_bytes = _MAX_BLOCKS * group.size() * 4
    symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
    with torch.inference_mode(False), torch.no_grad():
        comm_buff = symm_mem.empty(
            (max_tokens, hidden_size), dtype=torch.bfloat16, device=device
        )
    hdl = symm_mem.rendezvous(comm_buff, group=group)
    assert hdl.rank == rank_in_group, (
        f"symm_mem handle rank {hdl.rank} != rank_in_group {rank_in_group}; the "
        f"hidden-shard offset would be wrong"
    )
    return MultimemAllGatherState(
        group=group,
        rank_in_group=rank_in_group,
        world_size=group.size(),
        device=device,
        max_token_num=max_tokens,
        hidden_dim=hidden_size,
        comm_buff=comm_buff,
        symm_mem_hdl=hdl,
    )


def _launch_config(local_numel: int):
    assert local_numel % _NUMEL_PER_THREAD == 0
    blocks = min(_MAX_BLOCKS, max(_MIN_BLOCKS, local_numel >> 17))
    return blocks, _BLOCK_THREADS, _BLOCK_THREADS // 32, _NUMEL_PER_THREAD


def all_gather_inner(
    state: MultimemAllGatherState,
    hidden_states: torch.Tensor,
    tp_hidden_dim: int,
    skip_entry_sync: bool = False,
    safe: bool = True,
) -> torch.Tensor:
    """Gather ``[T, H/TP]`` shards into ``[T, H]`` along the hidden dim.

    ``tp_hidden_dim`` is the gathered width ``H``. Returns a clone when ``safe``,
    else a view into the symmetric buffer (valid until the next collective)."""
    world_size = state.world_size
    assert hidden_states.dtype == torch.bfloat16, "Only bfloat16 is supported"
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    assert hidden_states.data_ptr() % 16 == 0, (
        f"hidden_states.data_ptr()={hex(hidden_states.data_ptr())} must be "
        f"16-byte aligned for 128-bit multimem.st"
    )
    assert tp_hidden_dim % world_size == 0, (
        f"tp_hidden_dim={tp_hidden_dim} must be divisible by world_size={world_size}"
    )
    local_hidden = tp_hidden_dim // world_size
    assert local_hidden % _NUMEL_PER_THREAD == 0, (
        f"per-rank hidden shard ({local_hidden}) must be a multiple of "
        f"{_NUMEL_PER_THREAD} bf16"
    )
    assert tp_hidden_dim <= state.hidden_dim, (
        f"comm buffer too narrow: tp_hidden_dim={tp_hidden_dim} > "
        f"state.hidden_dim={state.hidden_dim}"
    )
    total_tokens, in_hidden = hidden_states.shape
    assert in_hidden == local_hidden, (
        f"input hidden ({in_hidden}) != this rank's shard ({local_hidden})"
    )
    assert total_tokens <= state.max_token_num, (
        f"total_tokens={total_tokens} exceeds max_token_num={state.max_token_num}"
    )

    hidden_offset = local_hidden * state.rank_in_group
    symm_mem_hdl = state.symm_mem_hdl
    num_blocks, block_size, num_warps, numel_per_thread = _launch_config(
        total_tokens * local_hidden
    )
    grid = (num_blocks, 1, 1)
    _all_gather_kernel_inner[grid](
        input_ptr=hidden_states,
        multicast_ptr=symm_mem_hdl.multicast_ptr,
        signal_pad_ptr=symm_mem_hdl.signal_pad_ptrs_dev,
        total_tokens=total_tokens,
        hidden_offset=hidden_offset,
        LOCAL_HIDDEN=local_hidden,
        TOTAL_HIDDEN=state.hidden_dim,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        SKIP_ENTRY_SYNC=1 if skip_entry_sync else 0,
        num_warps=num_warps,
    )
    output = state.comm_buff[:total_tokens, :tp_hidden_dim]
    return output.clone() if safe else output


@triton.jit
def _st_128(out_ptr, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            st.global.v4.b32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[out_ptr, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _bf16x2_plus_zero(word):
    # bf16 -0.0 -> +0.0 in both halves, as adding the other ranks' zeros does.
    lo = word & 0xFFFF
    hi = word >> 16
    lo = tl.where(lo == 0x8000, 0, lo)
    hi = tl.where(hi == 0x8000, 0, hi)
    return (hi << 16) | lo


@triton.jit
def _block0_wait(tid, pid, delay_ns):
    # Block 0 spins on %globaltimer for at least delay_ns; returns tid, so the wait stays
    # ahead of the code that uses it.
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0, %p1;
            .reg .u64 %t0, %t1, %d;
            setp.eq.s32 %p0, $2, 0;
            @!%p0 bra end;
            cvt.u64.u32 %d, $3;
            mov.u64 %t0, %globaltimer;
            spin:
            mov.u64 %t1, %globaltimer;
            sub.u64 %t1, %t1, %t0;
            setp.lt.u64 %p1, %t1, %d;
            @%p1 bra spin;
            end:
            mov.u32 $0, $1;
        }
        """,
        "=r,r,r,r",
        args=[tid, pid + tid * 0, delay_ns + tid * 0],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _dp_rows_gather_kernel(
    local_ptr,
    comm_ptr,
    multicast_ptr,
    signal_pad_ptr,
    out_ptr,
    start_ptr,
    num_ptr,
    counts_ptr,
    num_counts,
    out_rows,
    ROW_CHUNKS: tl.constexpr,
    COUNTS_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    WRITES: tl.constexpr,
    WRITER_DELAY_NS: tl.constexpr,
) -> None:
    # Entry barrier: no peer stores into this rank's buffer before its last copy-out ended.
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
    _sync_threads()

    pid = tl.program_id(axis=0)
    tid = _get_flat_tid()
    stride = tl.num_programs(axis=0) * BLOCK_SIZE
    if WRITES:
        if WRITER_DELAY_NS > 0:
            tid = _block0_wait(tid, pid, WRITER_DELAY_NS)
        first = tl.load(start_ptr).to(tl.int64) * ROW_CHUNKS
        end = first + tl.load(num_ptr).to(tl.int64) * ROW_CHUNKS
        # Each block stores only the gathered chunks its own copy-out reads, since the barrier
        # below orders a block's stores only for the same block on every rank.
        block_start = (first // stride) * stride + pid * BLOCK_SIZE
        while block_start < end:
            chunk = block_start + tid
            mask = (chunk >= first) & (chunk < end)
            in_ptr = local_ptr.to(tl.pointer_type(tl.uint64)) + (chunk - first) * 2
            mc_ptr = (
                multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64)) + chunk * 2
            )
            x, y, z, w = _local_ld_128(in_ptr, mask)
            _multimem_st_128(mc_ptr, x, y, z, w, mask)
            block_start += stride

    _sync_threads()
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")
    _sync_threads()

    offs = tl.arange(0, COUNTS_BLOCK)
    counts = tl.load(counts_ptr + offs, mask=offs < num_counts, other=0)
    filled_chunks = tl.sum(counts.to(tl.int64), axis=0) * ROW_CHUNKS
    out_chunks = out_rows * ROW_CHUNKS
    block_start = pid * BLOCK_SIZE
    while block_start < out_chunks:
        chunk = block_start + tid
        mask = chunk < out_chunks
        filled = chunk < filled_chunks
        src = comm_ptr.to(tl.pointer_type(tl.uint64)) + chunk * 2
        x, y, z, w = _local_ld_128(src, mask & filled)
        x = tl.where(filled, _bf16x2_plus_zero(x), 0)
        y = tl.where(filled, _bf16x2_plus_zero(y), 0)
        z = tl.where(filled, _bf16x2_plus_zero(z), 0)
        w = tl.where(filled, _bf16x2_plus_zero(w), 0)
        dst = out_ptr.to(tl.pointer_type(tl.uint64)) + chunk * 2
        _st_128(dst, x, y, z, w, mask)
        block_start += stride


def dp_rows_gather_inner(
    state: MultimemAllGatherState,
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    *,
    start: torch.Tensor,
    num: torch.Tensor,
    counts: torch.Tensor,
    writes: bool,
    writer_delay_ns: int = 0,
) -> None:
    """``global_tokens`` [R, H] bf16 = the SUM_LEN DP gather by all-reduce: rows
    ``[start, start + num)`` from each DP group's writer rank (``writes``), rows past
    ``sum(counts)`` zero, -0.0 as +0.0. ``start`` / ``num`` / ``counts`` are device
    tensors (``counts``: every DP group's row count); one launch, no host sync.
    ``writer_delay_ns`` is for tests: a writer's block 0 waits that long before its
    stores, so a copy-out that does not wait for every store it reads shows."""
    rows, hidden = global_tokens.shape
    assert hidden == state.hidden_dim and rows <= state.max_token_num
    assert global_tokens.is_contiguous() and local_tokens.is_contiguous()
    num_blocks = min(_MAX_BLOCKS, max(_MIN_BLOCKS, (rows * hidden) >> 17))
    hdl = state.symm_mem_hdl
    _dp_rows_gather_kernel[(num_blocks, 1, 1)](
        local_ptr=local_tokens,
        comm_ptr=state.comm_buff,
        multicast_ptr=hdl.multicast_ptr,
        signal_pad_ptr=hdl.signal_pad_ptrs_dev,
        out_ptr=global_tokens,
        start_ptr=start,
        num_ptr=num,
        counts_ptr=counts,
        num_counts=counts.numel(),
        out_rows=rows,
        ROW_CHUNKS=hidden // _NUMEL_PER_THREAD,
        COUNTS_BLOCK=triton.next_power_of_2(max(counts.numel(), 2)),
        BLOCK_SIZE=_BLOCK_THREADS,
        RANK=hdl.rank,
        WORLD_SIZE=hdl.world_size,
        WRITES=1 if writes else 0,
        WRITER_DELAY_NS=writer_delay_ns,
        num_warps=_BLOCK_THREADS // 32,
    )


class MultimemDpRowGatherer:
    """The logits path's DP gather of hidden-state rows (``--enable-logits-dp-gather-multimem``)
    as one multimem store per writer rank into a TP-group symmetric buffer, in place of the
    SUM_LEN all-reduce of a zero buffer. Built by ``prebuild`` or on the first eager call;
    ``gather`` returns False (caller takes the stock path) when the state or the input does
    not fit, on every rank alike (TP-replicated shapes)."""

    _UNINIT = object()

    def __init__(self, max_tokens: int, *, enabled: bool):
        self._max_tokens = int(max_tokens)
        self._state = self._UNINIT if enabled and get_platform().is_cuda else None

    def gather(
        self,
        global_tokens: torch.Tensor,
        local_tokens: torch.Tensor,
        *,
        start: torch.Tensor,
        num: torch.Tensor,
        counts: torch.Tensor,
        writes: bool,
    ) -> bool:
        if self._state is None:
            return False
        if (
            global_tokens.dtype != torch.bfloat16
            or local_tokens.dtype != torch.bfloat16
            or global_tokens.dim() != 2
            or global_tokens.shape[-1] % _NUMEL_PER_THREAD != 0
            or not global_tokens.is_contiguous()
            or not local_tokens.is_contiguous()
            or global_tokens.data_ptr() % 16 != 0
            or local_tokens.data_ptr() % 16 != 0
            or global_tokens.shape[0] > self._max_tokens
        ):
            return False
        if self._state is self._UNINIT:
            if torch.cuda.is_current_stream_capturing():
                return False
            self._state = self._build(hidden_size=global_tokens.shape[-1])
            if self._state is None:
                return False
        if global_tokens.shape[-1] != self._state.hidden_dim:
            return False
        dp_rows_gather_inner(
            self._state,
            global_tokens,
            local_tokens,
            start=start,
            num=num,
            counts=counts,
            writes=writes,
        )
        return True

    @property
    def prebuild_pending(self) -> bool:
        return self._state is self._UNINIT

    def prebuild(self, *, hidden_size: int, dtype: torch.dtype) -> bool:
        """Build the state outside graph capture, for captures that no eager forward
        precedes (CUDA graph persistence); True when built. A dtype or hidden size
        ``gather`` declines disables it."""
        if self._state is not self._UNINIT:
            return False
        if dtype != torch.bfloat16 or hidden_size % _NUMEL_PER_THREAD != 0:
            self._state = None
            return False
        self._state = self._build(hidden_size=hidden_size)
        return self._state is not None

    def _build(self, *, hidden_size: int):
        state = self._create_state(hidden_size=hidden_size)
        if state is not None:
            _log_dp_row_gather(state.world_size, self._max_tokens)
        return state

    def _create_state(self, *, hidden_size: int):
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            tp_group = get_tp_group()
            if tp_group.world_size <= 1:
                return None
            state = create_state(
                group=tp_group.device_group,
                rank_in_group=tp_group.rank_in_group,
                max_tokens=self._max_tokens,
                hidden_size=hidden_size,
            )
            if state.symm_mem_hdl.multicast_ptr == 0:
                logger.warning(
                    "multimem DP row gather disabled (no multicast for world_size=%d)",
                    tp_group.world_size,
                )
                return None
            return state
        except Exception as e:
            logger.warning("multimem DP row gather disabled (%s)", e)
            return None


def _log_dp_row_gather(world_size: int, max_tokens: int) -> None:
    from sglang.srt.utils.log_utils import log_info_on_rank0

    log_info_on_rank0(
        logger,
        f"--enable-logits-dp-gather-multimem: the logits path gathers DP hidden rows by "
        f"multimem stores over TP {world_size} (up to {max_tokens} rows) instead of an all-reduce",
    )


# ------------------------------------------------------------------------------
# Guarded wrapper
# ------------------------------------------------------------------------------


def recommended_max_tokens(include_prefill: bool, floor: int = 0) -> int:
    """Largest batch (tokens) to keep on the fast path; bigger falls back to
    NCCL. Covers the spec-decode batch plus, if ``include_prefill``, a prefill
    chunk. Returns ``floor`` if server args are unavailable."""
    try:

        def g(value) -> int:
            return value if isinstance(value, int) and value > 0 else 0

        schedule, spec = get_schedule(), get_spec()
        tokens = g(schedule.max_running_requests) * max(
            g(spec.speculative_num_draft_tokens), g(spec.speculative_eagle_topk), 1
        )
        if include_prefill:
            tokens = max(
                tokens, g(schedule.chunked_prefill_size), g(schedule.max_prefill_tokens)
            )
        return max(tokens, floor)
    except Exception:
        return floor


class MultimemAllGatherer:
    """Guarded multimem all-gather (last dim) with NCCL fallback; the single
    entry point for every caller. Owns one symmetric buffer built lazily on the
    first eager call, and uses the kernel only when the input fits its
    dtype/shape/alignment contract. Guards use TP-replicated quantities so all
    ranks pick the same path. ``skip_entry_sync=True`` drops the entry barrier;
    only safe when a cross-rank sync sits between consecutive calls."""

    _UNINIT = object()

    def __init__(
        self,
        max_tokens: int,
        *,
        enabled: bool = True,
        skip_entry_sync: bool = False,
    ):
        self._max_tokens = int(max_tokens)
        self._skip_entry_sync = skip_entry_sync
        # None => always NCCL; _UNINIT => build on first eager call.
        if not get_platform().is_cuda:
            # Multimem symmetric-memory all-gather is an NVLink/CUDA feature;
            # other platforms (e.g. NPU) always take the standard gather path.
            self._state = None
        elif is_gfx95_supported():
            # gfx950 has no multicast; the build's symm-mem rendezvous hung MI355X start.
            self._state = None
        else:
            self._state = self._UNINIT if enabled else None
        if self._state is self._UNINIT:
            # Lazy import avoids a module-load dependency on the distributed facade.
            from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
                is_one_nvlink_clique,
            )
            from sglang.srt.distributed.parallel_state import (
                get_tp_group,
                in_the_same_node_as,
            )

            tp_group = get_tp_group()
            # Only probe node topology when the deployment can actually span
            # nodes. Check world_size first so a TP=1 gatherer short-circuits
            # before reading the parallel config (which may be unpublished on
            # offline paths). On a single node every TP rank is co-located, so skip the
            # in_the_same_node_as() all-reduce, which can segfault under some
            # EP/mooncake setups, and keep multimem enabled.
            if (
                tp_group.world_size > 1
                and get_parallel().nnodes > 1
                and not all(in_the_same_node_as(tp_group.cpu_group, source_rank=0))
            ):
                if is_cuda() and is_one_nvlink_clique(
                    tp_group.cpu_group,
                    torch.device("cuda", torch.cuda.current_device()),
                ):
                    return
                logger.warning(
                    "multimem all-gather disabled because the TP group spans "
                    "nodes outside one NVLink clique."
                )
                self._state = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        state = self._state
        if state is self._UNINIT:
            state = self._build(x)
            if state is not self._UNINIT:
                self._state = state
        if (
            state is not None
            and state is not self._UNINIT
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.is_contiguous()
            and 0 < x.shape[0] <= state.max_token_num
            and x.data_ptr() % 16 == 0
            and x.shape[-1] * state.world_size <= state.hidden_dim
        ):
            return all_gather_inner(
                state,
                x,
                tp_hidden_dim=x.shape[-1] * state.world_size,
                skip_entry_sync=self._skip_entry_sync,
                safe=False,
            )
        # Lazy import avoids a module-load dependency on the distributed facade.
        from sglang.srt.distributed import tensor_model_parallel_all_gather

        return tensor_model_parallel_all_gather(x, dim=-1)

    @property
    def prebuild_pending(self) -> bool:
        return self._state is self._UNINIT

    def prebuild(self, *, hidden_size: int, dtype: torch.dtype) -> bool:
        """Build the bf16 state outside graph capture; True when built.
        Other dtypes disable it, as ``_build`` does."""
        if self._state is not self._UNINIT:
            return False
        if dtype != torch.bfloat16:
            self._state = None
            return False
        self._state = self._create_state(hidden_size=hidden_size)
        return self._state is not None

    def _build(self, x: torch.Tensor):
        if x.dim() != 2 or x.dtype != torch.bfloat16:
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # Can't allocate under capture; retry later.
            return self._UNINIT
        return self._create_state(hidden_size=x.shape[-1])

    def _create_state(self, *, hidden_size: int):
        if hidden_size % _NUMEL_PER_THREAD != 0:
            return None
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            tp_group = get_tp_group()
            if tp_group.world_size <= 1:
                return None
            state = create_state(
                group=tp_group.device_group,
                rank_in_group=tp_group.rank_in_group,
                max_tokens=self._max_tokens,
                hidden_size=hidden_size * tp_group.world_size,
            )
            if state.symm_mem_hdl.multicast_ptr == 0:
                # No multicast for this world size / arch; multimem.st would
                # write nowhere. Fall back to NCCL.
                logger.warning(
                    "multimem all-gather disabled (no multicast for world_size=%d)",
                    tp_group.world_size,
                )
                return None
            return state
        except Exception as e:
            logger.warning("multimem all-gather disabled (%s)", e)
            return None
