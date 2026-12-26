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

from sglang.kernels.ops.diffusion.common.partial_sum import (
    MultiRankPartialSum,
    PartialSum,
)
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
            device_id_to_physical_device_id,
            query_nvlink_connected,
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
        # Pull mode is verified above; enable push only when NVML confirms no
        # NVLink between the pair (keeping pull on unknown status or error).
        # Vote before _open_peer so a one-rank import failure reaches ready()'s
        # vote without cross-pairing, and both ranks agree on push.
        want_push = False
        try:
            d0, d1 = sorted(device_id_to_physical_device_id(d) for d in devices)
            want_push = query_nvlink_connected(d0, d1) is False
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


_TP4_MAX_BLOCKS = 256
# 32 int32s (128 bytes) per block for cache-line-isolated two-phase semaphores.
_TP4_SEMAPHORE_INTS = _TP4_MAX_BLOCKS * 32
_TP4_ALIGN_ELEMS = 16
# L2-resident chunk inbox size (fits comfortably inside Hopper/Blackwell L2).
_TP4_CHUNK_BYTES = 64 * 1024 * 1024


def _open_all_peers(
    t: torch.Tensor, group, rank: int, world_size: int
) -> tuple[torch.Tensor, ...]:
    """Export ``t`` over CUDA IPC to all ranks in ``group`` and return a
    rank-ordered tuple ``(peer_0, ..., peer_{W-1})`` with ``t`` at ``rank``."""
    from torch.multiprocessing.reductions import reduce_tensor

    handle = None
    error = None
    try:
        handle = reduce_tensor(t)
    except Exception as e:
        error = e
    handles: list = [None] * world_size
    dist.all_gather_object(handles, handle, group=group)
    if error is not None:
        raise error
    if any(h is None for h in handles):
        raise _Unsupported("a peer rank could not export its CUDA IPC buffer")
    dev = torch.cuda.current_device()
    out: list[torch.Tensor] = []
    for r in range(world_size):
        if r == rank:
            out.append(t)
            continue
        fn, args = handles[r]
        args = list(args)
        for i, v in enumerate(args):
            if isinstance(v, torch.device):
                args[i] = torch.device(f"cuda:{dev}")
            elif isinstance(v, int) and i == 6:
                args[i] = dev
        out.append(fn(*args))
    return tuple(out)


def _all_peer_signals_delivered(memops, group, rank: int, world_size: int) -> bool:
    """Verify stream writes from every rank arrive in every other rank's IPC memory."""
    import time

    probe = None
    peers = None
    local_error = None
    try:
        probe = ipc_shareable_zeros(world_size, dtype=torch.int32)
        peers = _open_all_peers(probe, group, rank, world_size)
    except Exception as e:
        local_error = e
    if local_error is None:
        try:
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            for r in range(world_size):
                if r != rank:
                    memops.write(
                        stream, peers[r][rank : rank + 1], _PEER_SIGNAL_PROBE_VALUE
                    )
        except Exception as e:
            local_error = e
    delivered = False
    deadline = time.monotonic() + _PEER_SIGNAL_TIMEOUT_S
    while local_error is None and time.monotonic() < deadline:
        vals = probe.tolist()
        if all(
            vals[r] == _PEER_SIGNAL_PROBE_VALUE for r in range(world_size) if r != rank
        ):
            delivered = True
            break
        time.sleep(0.001)
    torch.cuda.synchronize()
    agreed = torch.tensor(
        [int(local_error is None and delivered)], dtype=torch.int32, device="cuda"
    )
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    if local_error is not None:
        raise local_error
    return bool(agreed.item())


class Tp4PeerPartials:
    """Single-node all-NVLink TP4 IPC staging for 2-stage chunked fused reduction.

    Allocates ``P`` (this rank's partial, ``N`` elems) and ``R`` (L2-resident
    chunk inbox, ``min(N, 64 MiB)`` elems) plus GPU-resident per-block
    semaphores, supporting both eager and multi-resolution CUDA Graph / BCG
    replay with unified fallback across all 4 ranks.
    """

    def __init__(self):
        self.group = None
        self.cpu_group = None
        self.rank = None
        self.semaphores = None
        # dtype -> [partials_tuple, reduced_tuple, partial_cap, used_in_graph]
        self.buffers: dict[torch.dtype, list] = {}
        # IPC buffers referenced by captured CUDA graphs must remain mapped if
        # a later larger shape regrows self.buffers[dtype].
        self._retired_buffers: list = []
        self.oom_elems = float("inf")
        self.calls = 0
        self.failed = False
        self.inited = False

    def reset(self) -> None:
        self.__init__()

    def init(self, tp_group) -> None:
        import ctypes

        from sglang.multimodal_gen.runtime.platforms.cuda import (
            device_id_to_physical_device_id,
            query_nvlink_connected,
        )

        group = tp_group.device_group
        if dist.get_world_size(group=group) != 4:
            raise _Unsupported("requires a four-rank TP group")
        self.rank = dist.get_rank(group=group)
        dev = torch.cuda.current_device()
        devices = _member_devices(group, dev)
        reachable = all(
            torch.cuda.can_device_access_peer(dev, p_dev)
            for p_dev in devices
            if p_dev != dev
        )
        all_nvlink = False
        try:
            phys = [device_id_to_physical_device_id(d) for d in devices]
            all_nvlink = all(
                query_nvlink_connected(min(phys[i], phys[j]), max(phys[i], phys[j]))
                is True
                for i in range(4)
                for j in range(i + 1, 4)
            )
        except Exception as e:
            logger.info("TP4 peer partials NVLink check unavailable (%s)", e)
        memops_error = None
        try:
            memops = _StreamMemOps()
        except _Unsupported as e:
            memops_error = e
        agreed = torch.tensor(
            [int(reachable and all_nvlink and memops_error is None)],
            dtype=torch.int32,
            device="cuda",
        )
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        if agreed.item() == 0:
            raise _Unsupported(
                str(memops_error)
                if memops_error
                else "requires single-node all-pairs NVLink P2P access"
            )
        cudart = ctypes.CDLL("libcudart.so")
        for p_dev in devices:
            if p_dev != dev:
                cudart.cudaDeviceEnablePeerAccess(p_dev, 0)
        if not _all_peer_signals_delivered(memops, group, self.rank, 4):
            raise _Unsupported("peer signal write did not arrive on all TP4 ranks")
        sem_local = ipc_shareable_zeros(_TP4_SEMAPHORE_INTS, dtype=torch.int32)
        self.semaphores = _open_all_peers(sem_local, group, self.rank, 4)
        self.group = group
        self.cpu_group = tp_group.cpu_group
        self.inited = True

    def ready(self, tp_group) -> bool:
        if not envs.SGLANG_DIFFUSION_TP_PEER_PARTIALS or self.failed:
            return False
        if torch.compiler.is_compiling() or not current_platform.is_cuda():
            return False
        if self.group is not None and tp_group.device_group is not self.group:
            if torch.cuda.is_current_stream_capturing():
                return False
            self.reset()
        if self.inited:
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        ok = True
        try:
            self.init(tp_group)
        except _Unsupported as e:
            logger.info("TP4 peer partials unavailable (%s); using all-reduce", e)
            ok = False
        except Exception as e:
            logger.warning("TP4 peer partials unavailable (%s); using all-reduce", e)
            ok = False
        agreed = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=tp_group.device_group)
        if agreed.item() == 0:
            self.reset()
            self.failed = True
            return False
        return True

    def next_buffers(
        self, numel: int, dtype: torch.dtype
    ) -> (
        tuple[
            tuple[torch.Tensor, ...],
            tuple[torch.Tensor, ...],
            tuple[torch.Tensor, ...],
        ]
        | None
    ):
        elem_size = torch.empty((), dtype=dtype).element_size()
        chunk_max = (
            _TP4_CHUNK_BYTES // elem_size // _TP4_ALIGN_ELEMS
        ) * _TP4_ALIGN_ELEMS
        entry = self.buffers.get(dtype)
        if entry is not None and entry[2] >= numel:
            if torch.cuda.is_current_stream_capturing():
                entry[3] = True
            partials, reduced = entry[0], entry[1]
            inbox_numel = min(
                ((numel + _TP4_ALIGN_ELEMS - 1) // _TP4_ALIGN_ELEMS) * _TP4_ALIGN_ELEMS,
                chunk_max,
            )
            self.calls += 1
            return (
                tuple(p[:numel] for p in partials),
                tuple(r[:inbox_numel] for r in reduced),
                self.semaphores,
            )
        if torch.cuda.is_current_stream_capturing() or numel >= self.oom_elems:
            return None
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        old_entry = self.buffers.pop(dtype, None)
        if old_entry is not None and old_entry[3]:
            self._retired_buffers.append(old_entry)
        cap = ((numel + _TP4_ALIGN_ELEMS - 1) // _TP4_ALIGN_ELEMS) * _TP4_ALIGN_ELEMS
        shard_cap = min(cap, chunk_max)
        p_local = r_local = None
        try:
            p_local = ipc_shareable_zeros(cap, dtype=dtype)
            r_local = ipc_shareable_zeros(shard_cap, dtype=dtype)
        except RuntimeError as e:
            if not is_out_of_memory_error(e):
                raise
            logger.warning(
                "TP4 peer partials buffer OOM (%s); falling back to all-reduce for >= %d elems",
                e,
                numel,
            )
            p_local = r_local = None
        agreed = torch.tensor(
            [int(p_local is not None and r_local is not None)], dtype=torch.int32
        )
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=self.cpu_group)
        if not agreed.item():
            del p_local, r_local
            self.oom_elems = min(self.oom_elems, numel)
            torch.cuda.empty_cache()
            return None
        partials = _open_all_peers(p_local, self.group, self.rank, 4)
        reduced = _open_all_peers(r_local, self.group, self.rank, 4)
        self.buffers[dtype] = [partials, reduced, cap, False]
        self.calls += 1
        return (
            tuple(p[:numel] for p in partials),
            tuple(r[:shard_cap] for r in reduced),
            self.semaphores,
        )


TP4_PEER_PARTIALS = Tp4PeerPartials()


def staged_partials_tp4(
    layer, hidden: torch.Tensor, like: torch.Tensor
) -> MultiRankPartialSum | None:
    """Run ``layer`` on ``hidden`` into this rank's IPC-mapped partial buffer on
    a single-node NVLink TP4 group, returning a ``MultiRankPartialSum`` for a
    2-stage fused epilogue kernel. Every rank makes the exact same decision."""
    bias_ok = (
        layer.bias is None
        or layer.skip_bias_add
        or (layer.bias.dtype == hidden.dtype and hidden.is_contiguous())
    )
    if (
        layer.tp_size != 4
        or not layer.reduce_results
        or not bias_ok
        or not layer.supports_partial_into(hidden)
        or like.numel() == 0
        or not TP4_PEER_PARTIALS.ready(layer.tp_group)
    ):
        return None
    bufs = TP4_PEER_PARTIALS.next_buffers(like.numel(), like.dtype)
    if bufs is None:
        return None
    partials, reduced, semaphores = bufs
    dim = like.shape[-1]
    layer.partial_into(hidden, partials[TP4_PEER_PARTIALS.rank].view(-1, dim))
    return MultiRankPartialSum(
        partials=partials,
        reduced=reduced,
        semaphores=semaphores,
        rank=TP4_PEER_PARTIALS.rank,
        shape=tuple(like.shape),
    )


def defers_reduce(layer, *, allow_tp4: bool = False) -> bool:
    """Whether ``row_parallel_deferred`` may leave ``layer``'s all-reduce to the
    kernel that reads its output: an unquantized RowParallelLinear (not a
    wrapper such as LoRA) on a two-rank (or opt-in four-rank NVLink) TP group.
    Static; the per-call checks are ``staged_partials`` / ``staged_partials_tp4``."""
    return (
        type(layer) is RowParallelLinear
        and type(layer.quant_method) is UnquantizedLinearMethod
        and (layer.tp_size == 2 or (allow_tp4 and layer.tp_size == 4))
        and layer.reduce_results
    )


def row_parallel_deferred(
    layer, hidden: torch.Tensor, like: torch.Tensor, *, allow_tp4: bool = False
) -> torch.Tensor | PartialSum | MultiRankPartialSum:
    """``layer(hidden)``, or, where the TP ranks' partial sums can be staged,
    a ``PartialSum`` (TP2) or ``MultiRankPartialSum`` (TP4 NVLink) shaped like
    ``like`` for an epilogue kernel that reduces them as it reads."""
    if (
        like.is_cuda
        and like.dtype == torch.bfloat16
        and defers_reduce(layer, allow_tp4=allow_tp4)
    ):
        if layer.tp_size == 2:
            partials = staged_partials(layer, hidden, like)
            if partials is not None:
                return PartialSum(*(p.view(like.shape) for p in partials))
        elif layer.tp_size == 4:
            mp = staged_partials_tp4(layer, hidden, like)
            if mp is not None:
                return mp
    return layer(hidden)[0]
