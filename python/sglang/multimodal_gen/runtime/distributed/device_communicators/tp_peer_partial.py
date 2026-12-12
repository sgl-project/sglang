# SPDX-License-Identifier: Apache-2.0
"""Peer-readable staging for the partial sums of a two-rank TP group.

A row-parallel layer's all-reduce moves each rank's partial sum to the other
rank and adds the two. Here each rank's GEMM writes its partial into a buffer
the peer has mapped and the rank publishes a sequence number; the epilogue
kernel that would have read the reduced tensor reads both partials instead, so
the transfer is that kernel's loads and the separate reduce pass is gone.

Two slots alternate per call. A rank rewrites a slot two calls later, queued
behind its wait for the peer's next publish, and the peer issues that publish
in stream order after the kernel that read the slot.

On PCIe pairs without NVLink, each rank instead overlaps row-chunked GEMMs on
the compute stream with copy-engine P2P pushes into the peer's local receive
slot, so the epilogue kernel reads both partials from local HBM.

A model opts a row-parallel layer in with ``row_parallel_deferred`` and hands
the result to an epilogue kernel that takes a ``PartialSum`` (its input loaded
through ``load_partial_sum``); every other case gets the all-reduced tensor.
"""

import logging

import torch
import torch.distributed as dist

from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
    _Unsupported,
    ipc_shareable_zeros,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    _member_devices,
    _StreamMemOps,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.device_errors import is_out_of_memory_error

logger = logging.getLogger(__name__)

# Floor per PCIe push chunk: smaller slices can trigger cuBLAS split-K kernels
# and alter BF16 accumulation order, hurting precision and bitwise parity.
_PUSH_CHUNK_BYTES = 20 << 20


def _open_peer(t: torch.Tensor | None, group, rank: int) -> torch.Tensor:
    """The peer's `t`, opened in this rank's device context.

    The handle exchange runs even when this rank has nothing to export, and a
    local error is raised only after it: a rank that left early would pair its
    next collective with the peer's exchange.
    """
    from torch.multiprocessing.reductions import reduce_tensor

    handle, error = None, None
    try:
        if t is None:
            raise _Unsupported("this rank has no buffer to export")
        handle = reduce_tensor(t)
    except Exception as e:
        error = e
    handles: list = [None, None]
    dist.all_gather_object(handles, handle, group=group)
    if error is not None:
        raise error
    if handles[1 - rank] is None:
        raise _Unsupported("the peer rank could not export its buffer")
    fn, args = handles[1 - rank]
    dev = torch.cuda.current_device()
    args = list(args)
    for i, v in enumerate(args):
        if isinstance(v, torch.device):
            args[i] = torch.device(f"cuda:{dev}")
        elif isinstance(v, int) and i == 6:
            # rebuild_cuda_tensor positional device index
            args[i] = dev
    return fn(*args)


# How long a rank waits for the peer's probe write before giving up on the path.
_PEER_SIGNAL_TIMEOUT_S = 5.0
_PEER_SIGNAL_PROBE_VALUE = 0x5EED


def _peer_signal_delivered(memops, group, rank: int) -> bool:
    """Whether a stream write into the peer's memory actually lands there.

    ``can_device_access_peer`` reports the capability, not delivery: on two RTX
    PRO 6000s on different CPU sockets (``nvidia-smi topo``: SYS) it returns
    True, yet a ``cuStreamWriteValue32`` into the peer mapping never shows up,
    so both ranks wait on each other forever at the first denoising step. Each
    rank writes a probe value into the other's flag and watches its own from the
    host with a timeout; the ranks then agree, so both take the same path.
    """
    import time

    # A rank that fails locally still runs every collective below and votes
    # False: leaving early would pair its next all-reduce with the peer's vote
    # and strand the peer at the barrier.
    probe = peer_probe = None
    local_error = None
    try:
        probe = ipc_shareable_zeros(1, dtype=torch.int32)
    except Exception as e:
        local_error = e
    try:
        peer_probe = _open_peer(probe, group, rank)
    except Exception as e:
        local_error = local_error or e
    if local_error is None:
        try:
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            memops.write(stream, peer_probe, _PEER_SIGNAL_PROBE_VALUE)
        except Exception as e:
            local_error = e
    delivered = False
    deadline = time.monotonic() + _PEER_SIGNAL_TIMEOUT_S
    while local_error is None and time.monotonic() < deadline:
        if probe.item() == _PEER_SIGNAL_PROBE_VALUE:
            delivered = True
            break
        time.sleep(0.001)
    agreed = torch.tensor([int(delivered)], dtype=torch.int32, device="cuda")
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    # neither rank touches the probe mappings again; keep them alive until both
    # are past the exchange
    torch.cuda.synchronize()
    dist.barrier(group=group)
    del peer_probe, probe
    if local_error is not None:
        raise local_error
    return bool(agreed.item())


class TpPeerPartials:
    def __init__(self):
        self.group = None
        self.cpu_group = None
        self.rank = None
        self.memops = None
        # non-None on PCIe pairs: push chunks to the peer over the copy engine
        self.copy_stream = None
        # written by the peer: calls whose partial it has finished
        self.flag = None
        self.peer_flag = None
        # dtype -> (shared, peer, push_mine); push_mine is absent or smaller after OOM
        self.buffers = {}
        # smallest two-slot push allocation in bytes that OOM'd on either rank
        self.push_oom_bytes = float("inf")
        # True when the active/previous call signals peer_flag on copy_stream
        self.pushed = False
        self.calls = 0
        self.failed = False
        self.inited = False

    def reset(self) -> None:
        self.__init__()

    def init(self, tp_group) -> None:
        import ctypes

        from sglang.multimodal_gen.runtime.platforms.cuda import (
            NonNvmlCudaPlatform,
            device_id_to_physical_device_id,
        )

        group = tp_group.device_group
        if dist.get_world_size(group=group) != 2:
            raise _Unsupported("requires a two-rank TP group")
        self.rank = dist.get_rank(group=group)
        dev = torch.cuda.current_device()
        devices = _member_devices(group, dev)
        peer_dev = devices[1 - self.rank]
        reachable = torch.cuda.can_device_access_peer(dev, peer_dev)
        memops_error = None
        try:
            memops = _StreamMemOps()
        except _Unsupported as e:
            memops_error = e
        # agree before the handle exchange: a rank that bailed out here alone
        # would leave the other blocked inside that collective
        agreed = torch.tensor(
            [int(reachable and memops_error is None)], dtype=torch.int32, device="cuda"
        )
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        if agreed.item() == 0:
            raise _Unsupported(
                str(memops_error)
                if memops_error
                else "the TP ranks lack peer-to-peer access"
            )
        # a kernel dereferencing the peer mapping needs explicit peer access
        ctypes.CDLL("libcudart.so").cudaDeviceEnablePeerAccess(peer_dev, 0)
        if not _peer_signal_delivered(memops, group, self.rank):
            raise _Unsupported(
                "a stream write into the peer's memory never arrived (peer access "
                "is reported but not delivered, e.g. PCIe across CPU sockets)"
            )
        # Pull mode is verified above; keep it if NVML is absent
        # (NonNvmlCudaPlatform.is_full_nvlink returns False) or topology lookup
        # fails. Vote before _open_peer so a one-rank import failure reaches
        # ready()'s vote without cross-pairing, and both ranks agree on push.
        want_push = False
        if not isinstance(current_platform, NonNvmlCudaPlatform):
            try:
                want_push = not current_platform.is_full_nvlink(
                    sorted(device_id_to_physical_device_id(d) for d in devices)
                )
            except Exception as e:
                logger.info(
                    "TP peer partials topology lookup unavailable (%s); keeping pull mode",
                    e,
                )
        push = torch.tensor([int(want_push)], dtype=torch.int32, device="cuda")
        dist.all_reduce(push, op=dist.ReduceOp.MIN, group=group)
        self.memops = memops
        self.flag = ipc_shareable_zeros(1, dtype=torch.int32)
        self.peer_flag = _open_peer(self.flag, group, self.rank)
        self.group = group
        self.cpu_group = tp_group.cpu_group
        if push.item():
            self.copy_stream = torch.cuda.Stream()
        self.inited = True

    def ready(self, tp_group) -> bool:
        if not envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS or self.failed:
            return False
        if torch.compiler.is_compiling() or not current_platform.is_cuda():
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        if self.group is not None and tp_group.device_group is not self.group:
            self.reset()
        if self.inited:
            return True
        ok = True
        try:
            self.init(tp_group)
        except _Unsupported as e:
            logger.info("TP peer partials unavailable (%s); using all-reduce", e)
            ok = False
        except Exception as e:
            logger.warning("TP peer partials unavailable (%s); using all-reduce", e)
            ok = False
        # both ranks must take the same path, or one waits on a publish the
        # other never issues
        agreed = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=tp_group.device_group)
        if agreed.item() == 0:
            self.reset()
            self.failed = True
            return False
        return True

    def next_slot(
        self, numel: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """This call's flat (mine, theirs, peer_recv) staging views of numel
        elements; peer_recv is set only for PCIe push calls.

        Growing the buffers is a group collective, so both ranks must reach a
        new size at the same call.
        """
        shared, peer, mine = self.buffers.get(dtype, (None, None, None))
        if shared is None or shared.shape[1] < numel:
            # queued kernels and copy-engine pushes may still read the old mappings
            torch.cuda.synchronize()
            self.buffers.pop(dtype, None)
            shared = peer = mine = None
            shared = ipc_shareable_zeros(2, numel, dtype=dtype)
            peer = _open_peer(shared, self.group, self.rank)
            self.buffers[dtype] = (shared, peer, None)
        # Push needs a local staging buffer beyond the shared pull buffers; on
        # OOM, cap push_oom_bytes so only >= push_bytes falls back to pull.
        if (
            self.copy_stream is not None
            and (mine is None or mine.shape[1] < numel)
            and (push_bytes := 2 * numel * shared.element_size()) < self.push_oom_bytes
        ):
            if mine is not None:
                # Drain prior copy-engine reads and free old mine before regrowing.
                torch.cuda.synchronize()
                self.buffers[dtype] = (shared, peer, None)
                mine = None
            try:
                mine = torch.empty(2, numel, dtype=dtype, device="cuda")
            except RuntimeError as e:
                if not is_out_of_memory_error(e):
                    raise
                logger.warning(
                    "TP peer partials push staging OOM (%s); "
                    "using pull buffers for >= %d bytes",
                    e,
                    push_bytes,
                )
            # Agree over the CPU group to avoid a CUDA alloc right after OOM so
            # both ranks choose push or pull identically on every call.
            agreed = torch.tensor([int(mine is not None)], dtype=torch.int32)
            dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=self.cpu_group)
            if not agreed.item():
                mine = None
                self.push_oom_bytes = push_bytes
                torch.cuda.empty_cache()
            self.buffers[dtype] = (shared, peer, mine)
        self.calls += 1
        slot = self.calls & 1
        if mine is not None and mine.shape[1] >= numel:
            self.pushed = True
            return mine[slot, :numel], shared[slot, :numel], peer[slot, :numel]
        if self.pushed:
            # Drain the previous push's peer_flag write before main publishes.
            torch.cuda.current_stream().wait_event(self.copy_stream.record_event())
            self.pushed = False
        return shared[slot, :numel], peer[slot, :numel], None

    def publish_and_wait(self) -> None:
        """Tell the peer this call's partial is written; hold the stream until
        the peer's is. Neither takes an SM."""
        stream = torch.cuda.current_stream()
        self.memops.write(
            self.copy_stream if self.pushed else stream, self.peer_flag, self.calls
        )
        self.memops.wait(stream, self.flag, self.calls)


TP_PEER_PARTIALS = TpPeerPartials()


def staged_partials(
    layer, hidden: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run the RowParallelLinear ``layer`` on ``hidden`` without its all-reduce:
    this rank's and the peer's partial sums of the ``like``-shaped output, as
    ``[rows, dim]``, for a kernel that adds them as it reads.

    None, before anything is exchanged, when the layer or the group cannot.
    Every rank decides alike: the checks read only what the ranks share.
    """
    if (
        layer.tp_size != 2
        or not layer.reduce_results
        or not layer.supports_partial_into(hidden)
        or like.numel() == 0
        or not TP_PEER_PARTIALS.ready(layer.tp_group)
    ):
        return None
    dim = like.shape[-1]
    mine, theirs, peer_recv = TP_PEER_PARTIALS.next_slot(like.numel(), like.dtype)
    mine, theirs = mine.view(-1, dim), theirs.view(-1, dim)
    if peer_recv is None:
        layer.partial_into(hidden, mine)
    else:
        # Posted copy-engine writes outrun non-posted SM peer reads over PCIe
        # and overlap with the next GEMM chunk, leaving epilogue reads local.
        peer_recv = peer_recv.view(-1, dim)
        rows = hidden.reshape(-1, hidden.shape[-1])
        total_rows = rows.shape[0]
        chunks = max(1, like.nbytes // _PUSH_CHUNK_BYTES)
        step = (total_rows + chunks - 1) // chunks
        main = torch.cuda.current_stream()
        copy_stream = TP_PEER_PARTIALS.copy_stream
        for start in range(0, total_rows, step):
            end = min(start + step, total_rows)
            layer.partial_into(rows[start:end], mine[start:end])
            copy_stream.wait_event(main.record_event())
            with torch.cuda.stream(copy_stream):
                peer_recv[start:end].copy_(mine[start:end], non_blocking=True)
    TP_PEER_PARTIALS.publish_and_wait()
    return mine, theirs


def defers_reduce(layer) -> bool:
    """Whether ``row_parallel_deferred`` may leave ``layer``'s all-reduce to the
    kernel that reads its output: an unquantized RowParallelLinear (not a
    wrapper such as LoRA) on a two-rank TP group. Static; the per-call checks
    are ``staged_partials``'."""
    return (
        type(layer) is RowParallelLinear
        and type(layer.quant_method) is UnquantizedLinearMethod
        and layer.tp_size == 2
        and layer.reduce_results
    )


def row_parallel_deferred(
    layer, hidden: torch.Tensor, like: torch.Tensor
) -> torch.Tensor | PartialSum:
    """``layer(hidden)``, or, where the two ranks' partial sums can be staged,
    a ``PartialSum`` of them shaped like ``like`` for an epilogue kernel that
    adds them as it reads. Every rank decides alike."""
    if like.is_cuda and like.dtype == torch.bfloat16 and defers_reduce(layer):
        partials = staged_partials(layer, hidden, like)
        if partials is not None:
            return PartialSum(*(p.view(like.shape) for p in partials))
    return layer(hidden)[0]
