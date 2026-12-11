"""gfx950 TLX push all-gather: every rank stores its block into every rank's uncached peer-mapped receive buffer, then
copies the gathered blocks out to an ordinary tensor, in one launch per chunk.

Writes over xGMI are posted, so a push moves large blocks faster than a pull (``tlx_collectives_pull``, whose remote
reads settle near 260 GB/s inbound per rank on 8 x MI355X; this kernel reaches ~390 GB/s, ahead of RCCL). Each program
owns chunk indices ``pid, pid + P, ...`` of every rank's block, the same on every rank:

1. a barrier with the same program of every rank (the pulled collectives' ``_barrier``): every rank has started this
   call, so it has finished reading its receive buffer in the previous one;
2. its chunks of the local block, stored into block ``rank`` of every rank's receive buffer;
3. a release barrier: the same chunks of every rank's block have landed here;
4. those chunks of all ``W`` blocks copied from the (uncached) receive buffer to the output.

The input can live anywhere (no staging copy). A block larger than the receive buffer's slot goes in slot-sized pieces,
one launch each.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.communication.tlx_collectives_all_reduce import (
    _BARRIERS_PER_CALL,
    MAX_PROGRAMS,
    _barrier,
    _device_bytes,
    _hip,
    _signals,
)
from sglang.kernels.ops.communication.tlx_collectives_hip_ipc import (
    HipIpcWorkspace,
    _check,
)

# 16 bytes per lane and peer per iteration, as int32 words; one wave per program (measured: more waves per program
# are no faster at 4-16 MB per rank).
VEC = 4
BLOCK = 64 * VEC


class PushGatherWorkspace(HipIpcWorkspace):
    """Uncached peer-mapped receive buffer (``world`` slots of ``slot_bytes``), barrier signals and per-program call
    counters for one process group. Setup is collective; calls must not overlap (one stream, or ordered streams).
    """

    def __init__(self, slot_bytes: int, group) -> None:
        import torch.distributed as dist

        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.slot_bytes = slot_bytes // 16 * 16
        self.device = torch.device("cuda", torch.cuda.current_device())
        super().__init__(self.device, self.rank, hip=_hip())
        local = error = None
        try:
            recv = self._uncached_alloc(self.world * self.slot_bytes)
            sig = self._uncached_alloc(
                _BARRIERS_PER_CALL.value * MAX_PROGRAMS * self.world * 4
            )
            self.flags = torch.zeros(
                MAX_PROGRAMS, device=self.device, dtype=torch.int32
            )
            self.recv = _device_bytes(recv, self.world * self.slot_bytes, self.device)
            _check(self._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
            local = (self._ipc_handle(recv), self._ipc_handle(sig))
        except Exception as exc:
            error = exc
        gathered = [None] * self.world
        dist.all_gather_object(
            gathered, None if error is not None else local, group=group
        )
        if any(item is None for item in gathered):
            self._free()
            raise RuntimeError("push all-gather workspace setup failed") from error
        self.recv_ptrs = self._open_peers(recv, [h[0] for h in gathered])
        self.sig_ptrs = self._open_peers(sig, [h[1] for h in gathered])
        torch.cuda.synchronize(self.device)
        dist.barrier(group)

    def close(self) -> None:
        """Release the buffers. Collective: only after every rank's calls finished."""
        import torch.distributed as dist

        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._free()


@triton.jit
def _push_all_gather_kernel(
    SRC,
    OUT,
    RECV_PTRS,
    RECV_LOCAL,
    SIG_PTRS,
    FLAGS,
    words,
    out_block_words,
    rank,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``OUT[p * out_block_words + i] = SRC_p[i]`` for ``i < words`` (32-bit words), through block ``rank`` of every
    rank's receive buffer (``words`` per block)."""
    pid = tl.program_id(0)
    count = tl.load(FLAGS + pid)
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    ranks = tl.arange(0, W)
    recv = tl.multiple_of(
        tl.load(RECV_PTRS + ranks).to(tl.pointer_type(tl.int32)), [16]
    )
    for start in range(pid * BLOCK, words, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < words
        v = tl.load(SRC + i, mask=mask)
        dst = tl.max_contiguous(tl.multiple_of(rank * words + i, 4), 4)
        tl.store(
            recv[:, None] + dst[None, :],
            tl.broadcast_to(v[None, :], (W, BLOCK)),
            mask=mask[None, :] & (ranks[:, None] >= 0),
        )
    _barrier(peer_sig, own, rank, 1, count + 2, W, True)
    tl.store(FLAGS + pid, count + 2)
    for start in range(pid * BLOCK, words, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = (i < words)[None, :] & (ranks[:, None] >= 0)
        src = tl.max_contiguous(
            tl.multiple_of(ranks[:, None] * words + i[None, :], [1, 4]), [1, 4]
        )
        dst = tl.max_contiguous(
            tl.multiple_of(
                ranks[:, None].to(tl.int64) * out_block_words + i[None, :], [1, 4]
            ),
            [1, 4],
        )
        tl.store(OUT + dst, tl.load(RECV_LOCAL + src, mask=mask), mask=mask)


def push_all_gather_supported(
    x: torch.Tensor, workspace: PushGatherWorkspace, out: torch.Tensor
) -> bool:
    """Contiguous, 16-byte-aligned ``x`` of a whole number of 16-byte vectors, and a contiguous, 16-byte-aligned
    ``out`` of ``world`` times its bytes."""
    nbytes = x.numel() * x.element_size()
    return (
        x.is_contiguous()
        and out.is_contiguous()
        and nbytes % 16 == 0
        and x.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
        and out.numel() * out.element_size() == workspace.world * nbytes
    )


def push_all_gather(
    x: torch.Tensor, workspace: PushGatherWorkspace, out: torch.Tensor
) -> torch.Tensor:
    """``out`` = every rank's ``x`` in rank order (``out`` holds ``world`` times ``x``'s bytes, both contiguous, ``x`` a
    whole number of 16-byte vectors). Collective: every rank calls it with the same sizes.
    """
    W = workspace.world
    src = x.reshape(-1).view(torch.uint8).view(torch.int32)
    dst = out.reshape(-1).view(torch.uint8).view(torch.int32)
    total = src.numel()
    if total == 0:
        return out
    assert dst.numel() == W * total, "out must hold world times x"
    piece = workspace.slot_bytes // 4
    recv_local = workspace.recv.view(torch.int32)
    for start in range(0, total, piece):
        words = min(piece, total - start)
        programs = min(MAX_PROGRAMS, triton.cdiv(words, BLOCK))
        _push_all_gather_kernel[(programs,)](
            src[start:],
            dst[start:],
            workspace.recv_ptrs,
            recv_local,
            workspace.sig_ptrs,
            workspace.flags,
            words,
            total,
            workspace.rank,
            W=W,
            BLOCK=BLOCK,
            num_warps=1,
            num_stages=1,
        )
    return out
