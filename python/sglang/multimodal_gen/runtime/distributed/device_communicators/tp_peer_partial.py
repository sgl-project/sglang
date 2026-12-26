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
    PartialSum,
    PipelinedPartialSum,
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

# Hopper SM90 NVLink double-overlapped 3-stage push thresholds:
# - Minimum payload where overlapped copy-engine P2P push + local HBM epilogue
#   outperforms SM peer-pull over NVLink (~32 MiB avoids overhead on small
#   tensors such as audio streams).
# - Row alignment matches Hopper cuBLAS BF16 GEMM 192-row CTA tiles so 3-chunk
#   GEMMs stay bit-exact and avoid wave-quantization tails.
_NVLINK_PUSH_MIN_BYTES = 32 << 20
_NVLINK_WAVE_ROW_ALIGN = 192


def _is_sm90_device(dev: int) -> bool:
    try:
        return torch.cuda.get_device_capability(dev) == (9, 0)
    except Exception:
        return False


def _nvlink_push_chunk_bounds(total_rows: int) -> tuple[tuple[int, int], ...] | None:
    """Return 3 wave-aligned row slices ``[(0, c), (c, 2c), (2c, M)]`` or None."""
    align = _NVLINK_WAVE_ROW_ALIGN
    if total_rows < 3 * align:
        return None
    c = int(round(total_rows / 3.0 / align)) * align
    c = max(align, min(c, ((total_rows - align) // 2 // align) * align))
    if c <= 0 or 2 * c >= total_rows:
        return None
    return ((0, c), (c, 2 * c), (2 * c, total_rows))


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
        # non-None on PCIe or SM90 NVLink pairs: push chunks over the copy engine
        self.copy_stream = None
        # True when using SM90 NVLink large-tensor 3-stage pipelined push
        self.nvlink_push = False
        # written by the peer: [0] = all chunks done, [1] = early chunks ready, [2] = buffers consumed
        self.flag = None
        self.peer_flag = None
        # dtype -> (shared, peer, push_mine); push_mine is absent or smaller after OOM
        self.buffers = {}
        # smallest two-slot push allocation in bytes that OOM'd on either rank
        self.push_oom_bytes = float("inf")
        # Per-slot copy_stream completion events guarding local_mine reuse
        self.slot_copy_done = [None, None]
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
        # Pull mode is verified above; vote on push mode before _open_peer so
        # both ranks agree identically:
        #   0 = pull only (non-SM90 NVLink or unknown topology)
        #   1 = PCIe push (NVML confirms no NVLink; push all tensor sizes)
        #   2 = Hopper SM90 NVLink 3-stage pipelined push (large tensors >= 32 MiB)
        want_push_mode = 0
        try:
            d0, d1 = sorted(device_id_to_physical_device_id(d) for d in devices)
            nvlink = query_nvlink_connected(d0, d1)
            if nvlink is False:
                want_push_mode = 1
            elif nvlink is True and _is_sm90_device(dev):
                want_push_mode = 2
        except Exception as e:
            logger.info(
                "TP peer partials topology lookup unavailable (%s); keeping pull mode",
                e,
            )
        push = torch.tensor([want_push_mode], dtype=torch.int32, device="cuda")
        dist.all_reduce(push, op=dist.ReduceOp.MIN, group=group)
        push_mode = int(push.item())
        self.memops = memops
        self.nvlink_push = push_mode == 2
        flag_len = 3 if self.nvlink_push else 1
        self.flag = ipc_shareable_zeros(flag_len, dtype=torch.int32)
        self.peer_flag = _open_peer(self.flag, group, self.rank)
        self.group = group
        self.cpu_group = tp_group.cpu_group
        if push_mode:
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

    @property
    def has_early_flag(self) -> bool:
        return (
            isinstance(self.flag, torch.Tensor)
            and isinstance(self.peer_flag, torch.Tensor)
            and self.flag.numel() >= 2
            and self.peer_flag.numel() >= 2
        )

    @property
    def has_consumed_flag(self) -> bool:
        return (
            isinstance(self.flag, torch.Tensor)
            and isinstance(self.peer_flag, torch.Tensor)
            and self.flag.numel() >= 3
            and self.peer_flag.numel() >= 3
        )

    def next_slot(
        self, numel: int, dtype: torch.dtype, *, allow_push: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """This call's flat (mine, theirs, peer_recv) staging views of numel
        elements; peer_recv is set only for push calls.

        Growing the buffers is a group collective, so both ranks must reach a
        new size at the same call.
        """
        shared, peer, mine = self.buffers.get(dtype, (None, None, None))
        if shared is None or shared.shape[1] < numel:
            # queued kernels and copy-engine pushes may still read the old mappings
            torch.cuda.synchronize()
            self.slot_copy_done = [None, None]
            self.buffers.pop(dtype, None)
            shared = peer = mine = None
            shared = ipc_shareable_zeros(2, numel, dtype=dtype)
            peer = _open_peer(shared, self.group, self.rank)
            self.buffers[dtype] = (shared, peer, None)
        call_bytes = numel * shared.element_size()
        want_push = (
            allow_push
            and self.copy_stream is not None
            and (
                not self.nvlink_push
                or (call_bytes >= _NVLINK_PUSH_MIN_BYTES and self.has_consumed_flag)
            )
        )
        # On SM90 NVLink, reuse the existing 2-slot IPC buffer with ZERO extra
        # allocation: shared[0] holds local partials (mine) and shared[1] holds
        # the peer's pushed partials (theirs). This avoids pinning an extra
        # 2-slot buffer AND avoids per-call torch.empty + record_stream growth.
        if self.nvlink_push:
            main = torch.cuda.current_stream()
            prev_seq = self.calls
            if prev_seq > 0 and self.has_consumed_flag:
                # Signal peer that our main stream has finished reading call prev_seq.
                self.memops.write(main, self.peer_flag[2:3], prev_seq)
            if self.pushed:
                done_ev = self.slot_copy_done[0]
                if done_ev is not None:
                    main.wait_event(done_ev)
                    self.slot_copy_done[0] = None
            if want_push:
                if prev_seq > 0 and self.has_consumed_flag:
                    if not self.pushed:
                        # Transition PULL -> PUSH: ensure peer finished pulling shared[0].
                        self.memops.wait(main, self.flag[2:3], prev_seq)
                    # Ensure peer finished reading peer[1] before copy_stream overwrites it.
                    self.memops.wait(self.copy_stream, self.flag[2:3], prev_seq)
                self.calls += 1
                self.pushed = True
                return shared[0, :numel], shared[1, :numel], peer[1, :numel]
            # Transition PUSH -> PULL (e.g. small < 32 MiB audio projection):
            if self.pushed:
                if prev_seq > 0:
                    # Ensure peer copy_stream finished writing shared[1] from prev_seq.
                    self.memops.wait(main, self.flag, prev_seq)
                main.wait_event(self.copy_stream.record_event())
                self.pushed = False
            self.calls += 1
            slot = self.calls & 1
            return shared[slot, :numel], peer[slot, :numel], None
        # PCIe push keeps a 2-slot local staging buffer beyond the shared pull
        # buffers; on OOM, cap push_oom_bytes so only >= push_bytes falls back.
        if (
            want_push
            and (mine is None or mine.shape[1] < numel)
            and (push_bytes := 2 * call_bytes) < self.push_oom_bytes
        ):
            if mine is not None:
                # Drain prior copy-engine reads and free old mine before regrowing.
                torch.cuda.synchronize()
                self.slot_copy_done = [None, None]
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
        if want_push and mine is not None and mine.shape[1] >= numel:
            done_ev = self.slot_copy_done[slot]
            if done_ev is not None:
                torch.cuda.current_stream().wait_event(done_ev)
                self.slot_copy_done[slot] = None
            self.pushed = True
            return mine[slot, :numel], shared[slot, :numel], peer[slot, :numel]
        if self.pushed:
            # Drain the previous push's peer_flag write before main publishes.
            torch.cuda.current_stream().wait_event(self.copy_stream.record_event())
            self.pushed = False
        return shared[slot, :numel], peer[slot, :numel], None

    def publish_early(self) -> None:
        """Signal on copy_stream that early chunks [0:split_row] have landed."""
        self.memops.write(self.copy_stream, self.peer_flag[1:2], self.calls)

    def publish_done(self) -> None:
        """Signal that all chunks have landed, without yet waiting on main."""
        stream = torch.cuda.current_stream()
        self.memops.write(
            self.copy_stream if self.pushed else stream, self.peer_flag, self.calls
        )

    def make_pipelined_waiters(self):
        """Return idempotent ``(wait_early, wait_done)`` closures for current call."""
        seq = self.calls
        early_flag = self.flag[1:2]
        done_flag = self.flag
        memops = self.memops
        early_done = [False]
        all_done = [False]

        def wait_early() -> None:
            if not early_done[0] and not all_done[0]:
                early_done[0] = True
                memops.wait(torch.cuda.current_stream(), early_flag, seq)

        def wait_done() -> None:
            if not all_done[0]:
                all_done[0] = True
                early_done[0] = True
                memops.wait(torch.cuda.current_stream(), done_flag, seq)

        return wait_early, wait_done

    def publish_and_wait(self) -> None:
        """Tell the peer this call's partial is written; hold the stream until
        the peer's is. Neither takes an SM."""
        stream = torch.cuda.current_stream()
        self.memops.write(
            self.copy_stream if self.pushed else stream, self.peer_flag, self.calls
        )
        self.memops.wait(stream, self.flag, self.calls)


TP_PEER_PARTIALS = TpPeerPartials()


def _run_staged_partials(
    layer, hidden: torch.Tensor, like: torch.Tensor, *, pipelined: bool = False
) -> PartialSum | tuple[torch.Tensor, torch.Tensor] | None:
    if (
        layer.tp_size != 2
        or not layer.reduce_results
        or not layer.supports_partial_into(hidden)
        or like.numel() == 0
        or not TP_PEER_PARTIALS.ready(layer.tp_group)
    ):
        return None
    dim = like.shape[-1]
    rows = hidden.reshape(-1, hidden.shape[-1])
    total_rows = rows.shape[0]
    nvlink_bounds = (
        _nvlink_push_chunk_bounds(total_rows) if TP_PEER_PARTIALS.nvlink_push else None
    )
    allow_push = not TP_PEER_PARTIALS.nvlink_push or nvlink_bounds is not None
    mine, theirs, peer_recv = TP_PEER_PARTIALS.next_slot(
        like.numel(), like.dtype, allow_push=allow_push
    )
    mine, theirs = mine.view(-1, dim), theirs.view(-1, dim)
    if peer_recv is None:
        layer.partial_into(hidden, mine)
        TP_PEER_PARTIALS.publish_and_wait()
        return mine, theirs

    peer_recv = peer_recv.view(-1, dim)
    main = torch.cuda.current_stream()
    copy_stream = TP_PEER_PARTIALS.copy_stream
    if nvlink_bounds is not None:
        # Hopper SM90 NVLink 3-stage double-overlapped push:
        # chunks 0+1 push overlaps with chunks 1+2 GEMM; chunk 2 push overlaps
        # with the epilogue consuming chunks 0+1 from local HBM.
        (s0, e0), (s1, e1), (s2, e2) = nvlink_bounds
        layer.partial_into(rows[s0:e0], mine[s0:e0])
        copy_stream.wait_event(main.record_event())
        with torch.cuda.stream(copy_stream):
            peer_recv[s0:e0].copy_(mine[s0:e0], non_blocking=True)

        layer.partial_into(rows[s1:e1], mine[s1:e1])
        copy_stream.wait_event(main.record_event())
        with torch.cuda.stream(copy_stream):
            peer_recv[s1:e1].copy_(mine[s1:e1], non_blocking=True)
        can_pipeline = pipelined and TP_PEER_PARTIALS.has_early_flag and like.dim() == 2
        if can_pipeline:
            TP_PEER_PARTIALS.publish_early()

        layer.partial_into(rows[s2:e2], mine[s2:e2])
        copy_stream.wait_event(main.record_event())
        with torch.cuda.stream(copy_stream):
            peer_recv[s2:e2].copy_(mine[s2:e2], non_blocking=True)
        TP_PEER_PARTIALS.slot_copy_done[0] = copy_stream.record_event()
        if can_pipeline:
            TP_PEER_PARTIALS.publish_done()
            wait_early, wait_done = TP_PEER_PARTIALS.make_pipelined_waiters()
            return PipelinedPartialSum(
                mine.view(like.shape),
                theirs.view(like.shape),
                split_row=e1,
                wait_first=wait_early,
                wait_rest=wait_done,
            )
        TP_PEER_PARTIALS.publish_and_wait()
        return mine, theirs

    # PCIe push: posted copy-engine writes outrun non-posted SM peer reads and
    # overlap with the next GEMM chunk, leaving epilogue reads local.
    chunks = max(1, like.nbytes // _PUSH_CHUNK_BYTES)
    step = (total_rows + chunks - 1) // chunks
    for start in range(0, total_rows, step):
        end = min(start + step, total_rows)
        layer.partial_into(rows[start:end], mine[start:end])
        copy_stream.wait_event(main.record_event())
        with torch.cuda.stream(copy_stream):
            peer_recv[start:end].copy_(mine[start:end], non_blocking=True)
    TP_PEER_PARTIALS.publish_and_wait()
    return mine, theirs


def staged_partials(
    layer, hidden: torch.Tensor, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run the RowParallelLinear ``layer`` on ``hidden`` without its all-reduce:
    this rank's and the peer's partial sums of the ``like``-shaped output, as
    ``[rows, dim]``, for a kernel that adds them as it reads.

    None, before anything is exchanged, when the layer or the group cannot.
    Every rank decides alike: the checks read only what the ranks share.
    """
    res = _run_staged_partials(layer, hidden, like, pipelined=False)
    if res is None:
        return None
    if isinstance(res, PipelinedPartialSum):
        res.wait_all()
        return res.mine, res.theirs
    return res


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
    layer, hidden: torch.Tensor, like: torch.Tensor, *, pipelined: bool = False
) -> torch.Tensor | PartialSum:
    """``layer(hidden)``, or, where the two ranks' partial sums can be staged,
    a ``PartialSum`` of them shaped like ``like`` for an epilogue kernel that
    adds them as it reads. When ``pipelined=True``, may return a
    ``PipelinedPartialSum`` so row-independent epilogues overlap with the final
    copy-engine push. Every rank decides alike."""
    if like.is_cuda and like.dtype == torch.bfloat16 and defers_reduce(layer):
        partials = _run_staged_partials(layer, hidden, like, pipelined=pipelined)
        if partials is not None:
            if isinstance(partials, PipelinedPartialSum):
                return partials
            return PartialSum(*(p.view(like.shape) for p in partials))
    return layer(hidden)[0]
