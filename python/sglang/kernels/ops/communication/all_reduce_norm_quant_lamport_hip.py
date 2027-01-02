"""The TP4 decode layer boundary (hidden size 6144) in one barrier-free kernel: a lamport
all-reduce (one-shot, or two-shot for more rows) + residual add + Gemma RMSNorm + the
per-token fp8 quant of gemma_add_rmsnorm_fp8. Its inboxes are a separate uncached IPC
buffer in the pool of AITER's CustomAllreduce, so the input needs no registration and no
staging copy.

Needs AITER with ``IPCBufferPool.open_peer_buffers`` and ``IPCBufferPool.create(..., uncached=True)``
(AITER commit de06bd30b, 2026-10-28, or later). ``pool_supports_lamport`` tells whether the pool has them;
the model's fusion declines (and warns once) when it does not."""

import torch
import torch.distributed as dist
from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

from sglang.kernels.jit.utils import cache_once, load_jit

HIDDEN_SIZE = 6144
WORLD_SIZE = 4
# Inbox capacity in rows, as the kernel's kMaxOneShotRows / kMaxTwoShotRows (checked against the
# loaded kernel in _LamportState).
MAX_ONE_SHOT_ROWS = 64
MAX_TWO_SHOT_ROWS = 128
_POOL_KEY = "sglang_ar_norm_quant_lamport"
# >= 2 MiB (coarse grained) so the IPC handle always exports, as AITER's lamport buffer
_COARSE_GRAIN = 2 << 20


def pool_supports_lamport(pool) -> bool:
    """Whether AITER's IPC buffer pool can hold the inboxes (open_peer_buffers, uncached buffers)."""
    return callable(getattr(pool, "open_peer_buffers", None))


@cache_once
def _module():
    return load_jit(
        "all_reduce_norm_quant_lamport_hip",
        cuda_files=["distributed/all_reduce_norm_quant_lamport_hip.cuh"],
        cuda_wrappers=[
            (
                "run",
                "all_reduce_norm_quant_lamport_hip::AllReduceNormQuantLamport::run",
            ),
            (
                "inbox_bytes",
                "all_reduce_norm_quant_lamport_hip::AllReduceNormQuantLamport::inbox_bytes",
            ),
            (
                "num_counters",
                "all_reduce_norm_quant_lamport_hip::AllReduceNormQuantLamport::num_counters",
            ),
            (
                "max_rows",
                "all_reduce_norm_quant_lamport_hip::AllReduceNormQuantLamport::max_rows",
            ),
            (
                "init_inbox",
                "all_reduce_norm_quant_lamport_hip::AllReduceNormQuantLamport::init_inbox",
            ),
        ],
    )


class _LamportState:
    def __init__(self, communicator: CustomAllreduce):
        module = _module()
        size = int(module.inbox_bytes())
        size = (size + _COARSE_GRAIN - 1) // _COARSE_GRAIN * _COARSE_GRAIN
        pool = communicator._pool
        if not pool_supports_lamport(pool):
            raise RuntimeError(
                "all_reduce_norm_quant_lamport needs AITER's IPCBufferPool.open_peer_buffers "
                "(AITER de06bd30b or later)"
            )
        pool.create(_POOL_KEY, size, uncached=True)
        self.inboxes = pool.open_peer_buffers(_POOL_KEY)
        module.init_inbox(pool[_POOL_KEY].data_ptr)
        self.counters = torch.zeros(
            int(module.num_counters()), dtype=torch.int32, device=communicator.device
        )
        self.rank = communicator.rank
        # The stream of the last eager launch, and whether a graph captured the kernel since then (see _launch).
        self.stream = None
        self.captured = False
        self.max_rows = (int(module.max_rows(False)), int(module.max_rows(True)))
        if self.max_rows != (MAX_ONE_SHOT_ROWS, MAX_TWO_SHOT_ROWS):
            raise RuntimeError(
                f"all_reduce_norm_quant_lamport: kernel inbox rows {self.max_rows}, "
                f"expected {(MAX_ONE_SHOT_ROWS, MAX_TWO_SHOT_ROWS)}"
            )
        # every rank's inbox holds the sentinel before any rank sends
        torch.cuda.synchronize(communicator.device)
        dist.barrier(group=communicator.group)


# One state per AITER CustomAllreduce (id -> (communicator, state); the communicator is held so the id
# stays valid), i.e. per device and process group. The state's inboxes and round counters are
# mutated by every launch, so the launches of one communicator must run one at a time, in order.
# _launch keeps the stream of the last eager launch. An eager launch first synchronizes the device
# when it comes from another stream (e.g. the side stream graph_capture() runs its warm-up forwards
# on, then the scheduler's stream) or when a graph captured the kernel since the last eager launch
# (its replays may have been issued from any stream, e.g. the scheduler's, before a re-capture's
# warm-up on the side stream): everything queued before it, eager launches and replays alike, has
# finished. This happens around graph capture only, never in steady-state decode. Replays issued
# after that must come from the stream of the eager launches that follow them (or be ordered before
# them by the caller), and from one stream at a time, as SGLang's graph runners do. An eager launch on
# a side stream must likewise be ordered before later replays on another stream, as the device
# synchronize at torch.cuda.graph() entry does in SGLang's capture.
_states: dict = {}


def lamport_state(communicator: CustomAllreduce):
    """The inboxes of `communicator`'s group, built on the first call, which is a collective: every rank must
    call it at the same point (the layer constructors do), outside graph capture. Raises if the state does not
    exist yet and a graph is being captured, rather than leaving the ranks to decide differently."""
    state = _states.get(id(communicator))
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "all_reduce_norm_quant_lamport: first use inside graph capture"
            )
        if communicator.world_size != WORLD_SIZE or communicator.disabled:
            raise RuntimeError(
                "all_reduce_norm_quant_lamport: needs an enabled TP4 communicator"
            )
        state = _LamportState(communicator)
        _states[id(communicator)] = (communicator, state)
        return state
    return state[1]


def _launch(
    input,
    residual,
    weight,
    eps,
    communicator,
    *,
    q,
    scale,
    keep_bf16,
    two_shot,
):
    state = lamport_state(communicator)
    if torch.cuda.is_current_stream_capturing():
        state.captured = True
    else:
        stream = torch.cuda.current_stream(input.device)
        if state.captured or (state.stream is not None and state.stream != stream):
            # hand the inboxes over: every launch queued before, on any stream (graph replays
            # included), finishes first
            torch.cuda.synchronize(input.device)
        state.stream = stream
        state.captured = False
    residual_out = torch.empty_like(residual)
    norm = torch.empty_like(residual) if keep_bf16 else residual_out
    inboxes = state.inboxes
    _module().run(
        input,
        residual,
        weight,
        residual_out,
        q.view(torch.uint8),
        scale,
        norm,
        state.counters,
        inboxes[0],
        inboxes[1],
        inboxes[2],
        inboxes[3],
        state.rank,
        eps,
        keep_bf16,
        two_shot,
    )
    return norm, residual_out


def all_reduce_gemma_norm_fp8_lamport(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    communicator: CustomAllreduce,
    keep_bf16: bool = False,
    two_shot: bool = False,
):
    """``gemma_add_rmsnorm_fp8(all_reduce(input), residual, weight, eps, keep_bf16=...)``
    in one kernel, returned the same way: ``((fp8, scale[, bf16 norm]), residual_out)``.

    ``input`` and ``residual`` are bf16 [m, 6144]; ``weight`` is GemmaRMSNorm's (applied
    as 1 + weight). Every rank must pass the same m and ``two_shot``."""
    m = input.shape[0]
    q = torch.empty((m, HIDDEN_SIZE), dtype=torch.float8_e4m3fn, device=input.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=input.device)
    norm, residual_out = _launch(
        input, residual, weight, eps, communicator, q=q, scale=scale,
        keep_bf16=keep_bf16, two_shot=two_shot,
    )  # fmt: skip
    quantized = (q, scale, norm) if keep_bf16 else (q, scale)
    return quantized, residual_out
