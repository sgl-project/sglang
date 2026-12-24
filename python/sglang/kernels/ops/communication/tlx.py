"""gfx950 intra-node collectives from upstream ``tlx.ops``, vendored as ``tlx_all_reduce``,
``tlx_all_reduce_norm_residual_norm``, ``tlx_mm_all_reduce_norm_residual_norm``, ``tlx_all_gather``,
``tlx_reduce_scatter`` and ``tlx_all_to_all`` (over ``tlx_pull``), and the older ``tlx_allreduce``.

Every rank reads its peers' buffers over xGMI (HIP IPC). The reducing ops add the ranks' BF16 values in FP32 in rank
order and round once, so every rank and every op gets the same bits for an element whatever the token count.

- ``all_reduce``: the input must be ``workspace.input(*shape)`` of an ``all_reduce_workspace``.
- ``all_reduce_norm_residual_norm``: ``norm_residual_norm`` (``sglang.kernels.ops.layernorm.tlx``) of the stream and
  the all-reduce of ``branch``, bitwise equal to the two ops in sequence; one launch at decode sizes.
- ``mm_all_reduce_norm_residual_norm``: a row-parallel projection (``x @ weight.T``), its all-reduce and the
  boundary in one persistent launch; with ``route`` also the MoE routing front end that follows (FP8 pooler slice per
  rank, router, sigmoid top-8, pre-expert norm) with the bits of the FP8 joint router / pooler kernel.
- ``all_gather``, ``reduce_scatter``, ``all_to_all``: the pulled collectives, which read every peer's copy of ``x``
  from an ``all_reduce_workspace`` (``make_workspace``); ``x`` must lie in that workspace's input
  (``workspace.offset(x)`` is not None), at the same offset on every rank. ``all_gather`` and ``all_to_all`` move
  bytes of any dtype. ``srt/rocm_muse_spark/sequence_parallel.py`` owns their workspace
  (``SGLANG_USE_TLX_SP_COLLECTIVES``).
- ``one_stage_all_reduce``: the one-stage kernel of ``tlx_allreduce`` on BF16 messages, reading the caller's tensor
  where it is instead of from a workspace input; ``OneStageAllReduceState`` holds its peer-mapped staging banks. The
  communicator in ``srt/distributed/device_communicators/tlx_all_reduce.py`` (``SGLANG_USE_TLX_ALLREDUCE``) owns it
  and decides which messages come here.

Workspaces are collective over a group of 2, 4 or 8 ranks, one GPU each (a CPU (Gloo) group, except the
sequence-parallel workspace, which ``sequence_parallel.py`` makes over the device group), and allocate peer-mapped
memory: make them once after loading, outside graph capture. Calls on one workspace must not overlap. Waits for other
ranks are bounded (``timeout_s``), except in the plain ``all_reduce``, which ``all_reduce_norm_residual_norm`` also
runs for calls larger than its fused kernels, in the pulled collectives and in ``one_stage_all_reduce``; a wait that
gives up sets ``workspace.err`` on every rank and traps. Triton with the uTLX plugin needs triton-utlx-rocm
3.9.0.post8 or later (earlier builds drop the barriers' spin loops); fbtriton works.
``mm_all_reduce_norm_residual_norm`` with a residual gate (``alpha`` / ``beta``) needs fbtriton: uTLX through post8
rejects the gate's ``tl.fma`` on operands of different layouts.
The caller gates the architecture (``collectives_supported`` checks it and the spin loops for the pulled
collectives and ``one_stage_all_reduce``). Runtime requirements are in ``sglang/kernels/jit/utils/tlx_runtime.py``.
"""

import torch

# H of ``all_reduce_norm_residual_norm``; (H, K) of ``mm_all_reduce_norm_residual_norm`` without and with ``route``.
_BOUNDARY_HIDDEN_SIZES = (4096, 8192, 16384)
_MM_SHAPES = ((4096, 512), (4096, 1024), (8192, 1024))
_MM_ROUTE_SHAPES = ((8192, 1024),)
_MM_MAX_ROWS = 64


def _runtime() -> None:
    from sglang.kernels.jit.utils.tlx_runtime import (
        add_missing_hip_options,
        add_missing_triton_knobs,
    )

    add_missing_triton_knobs()
    add_missing_hip_options()


def all_reduce_workspace(max_numel: int, group, gather_bytes: int = 0):
    """Peer-mapped buffers of ``all_reduce`` / ``all_reduce_norm_residual_norm`` (and the TP-expert collectives of
    ``sglang.kernels.ops.moe.tlx``) on the current device; ``group`` is a CPU group. Collective."""
    _runtime()
    from sglang.kernels.ops.communication.tlx_all_reduce import Workspace

    return Workspace(int(max_numel), group, int(gather_bytes))


def all_reduce(x: torch.Tensor, workspace, out: torch.Tensor | None = None):
    """Sum of ``x`` (BF16, ``workspace.input(*x.shape)``) over the workspace's ranks, on every rank."""
    from sglang.kernels.ops.communication.tlx_all_reduce import (
        all_reduce as _all_reduce,
    )

    return _all_reduce(x, workspace, out)


def all_reduce_norm_residual_norm_supported(
    stream: torch.Tensor, branch: torch.Tensor, workspace
) -> bool:
    """Host-only check of ``all_reduce_norm_residual_norm``'s operands."""
    return (
        stream.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and stream.dim() == 2
        and stream.shape == branch.shape
        and stream.shape[0] > 0
        and stream.shape[1] in _BOUNDARY_HIDDEN_SIZES
        and stream.is_contiguous()
        and workspace.holds(branch)
    )


def all_reduce_norm_residual_norm(
    stream: torch.Tensor,
    branch: torch.Tensor,
    workspace,
    *,
    post_weight: torch.Tensor | None,
    post_norm_input_scale: bool,
    pre_weight: torch.Tensor | None,
    alpha: torch.Tensor | None,
    beta: torch.Tensor | None,
    post_eps: float,
    pre_eps: float,
    pre_norm_bf16: bool,
    timeout_s: float | None = 30.0,
    trap: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(output, new_stream)`` of ``norm_residual_norm(stream, all_reduce(branch))``; ``branch`` is this rank's
    partial in ``workspace.input(T, H)``. The fused kernels' waits are bounded by ``timeout_s`` (see the module
    docstring); without ``trap`` a timed-out call returns and leaves ``workspace.err`` set, its outputs are undefined
    on every rank, and no call may run on the workspace until ``workspace.reset()``."""
    from sglang.kernels.ops.communication.tlx_all_reduce_norm_residual_norm import (
        all_reduce_norm_residual_norm as _fused,
    )

    return _fused(
        stream,
        branch,
        workspace,
        post_weight,
        post_norm_input_scale,
        pre_weight,
        alpha,
        beta,
        post_eps,
        pre_eps,
        pre_norm_bf16,
        None,
        None,
        timeout_s=timeout_s,
        trap=trap,
    )


def mm_all_reduce_norm_residual_norm_workspace(H: int, group, route: bool = False):
    """Buffers of ``mm_all_reduce_norm_residual_norm`` for outputs of width ``H`` (8192 with ``route``) on the
    current device; ``group`` is a CPU group of 2, 4 or 8 ranks. Collective."""
    _runtime()
    from sglang.kernels.ops.communication.tlx_mm_all_reduce_norm_residual_norm import (
        Workspace,
    )

    return Workspace(int(H), group, route=bool(route))


def mm_all_reduce_norm_residual_norm_supported(
    x: torch.Tensor, weight: torch.Tensor, world: int, route: bool = False
) -> bool:
    """Host-only check of the projection's operands and the op's envelope (1-64 rows, world 2, 4 or 8)."""
    return (
        x.dim() == 2
        and weight.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and 0 < x.shape[0] <= _MM_MAX_ROWS
        and world in (2, 4, 8)
        and tuple(weight.shape) in (_MM_ROUTE_SHAPES if route else _MM_SHAPES)
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
    )


def mm_all_reduce_norm_residual_norm(x, weight, stream, workspace, **kwargs):
    """``norm_residual_norm`` of ``stream`` and the all-reduce of ``x @ weight.T`` in one launch. Keyword arguments
    and returns are those of the vendored kernel: ``(out, new_stream, out_fp8, out_scale)``, and with ``route`` also
    ``(expert_input, topk_weights, topk_ids)``."""
    from sglang.kernels.ops.communication.tlx_mm_all_reduce_norm_residual_norm import (
        mm_all_reduce_norm_residual_norm as _fused,
    )

    return _fused(x, weight, stream, workspace, **kwargs)


# The pulled collectives (SGLANG_USE_TLX_SP_COLLECTIVES) and the one-stage all-reduce (SGLANG_USE_TLX_ALLREDUCE).
ONE_STAGE_ALL_REDUCE_WORLD_SIZES = (2, 4, 8)


def collectives_supported(device: torch.device) -> bool:
    """Whether ``one_stage_all_reduce`` / ``all_gather`` / ``reduce_scatter`` / ``all_to_all`` run correctly here:
    gfx950, TLX present, and a Triton that keeps their barriers' volatile spin loops (uTLX 3.9.0.post8 or later, or
    fbtriton).
    Identical on every rank of one installation, so ranks agree without communicating."""
    from sglang.kernels.jit.utils.tlx_runtime import (
        tlx_missing,
        volatile_spin_loops_kept,
    )

    if "gfx950" not in torch.cuda.get_device_properties(device).gcnArchName:
        return False
    try:
        return volatile_spin_loops_kept()
    except ImportError as e:
        if not tlx_missing(e):
            raise
        return False


class OneStageAllReduceState:
    """The peer-mapped buffers of ``tlx_allreduce._one_stage_kernel``: a signal block and two staging banks of
    ``max_bytes`` per rank, both uncached. ``tlx_allreduce.CustomAllReduce`` also maps the input and scratch
    buffers of its two-stage kernel, which this path never runs.

    Setup is collective and all-or-nothing: each rank's outcome is exchanged after the local allocations and again
    after the peer mappings, and a failure on any rank frees every rank's partial setup and raises on every rank, so
    no rank keeps a state whose peers fell back. A failure inside the exchange itself (the process group) is not
    covered.
    """

    def __init__(self, group, max_bytes: int):
        import torch.distributed as dist

        from sglang.kernels.ops.communication import tlx_allreduce as kernels
        from sglang.kernels.ops.communication.tlx_allreduce_ipc import DevicePtr
        from sglang.kernels.ops.communication.tlx_hip_ipc import (
            HipIpcWorkspace,
            _check,
        )

        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.max_bytes = max_bytes
        self._kernel = kernels._one_stage_kernel
        self._max_programs = kernels.ONE_STAGE_PROGRAMS
        self._block = 2 * 64 * kernels.PACK
        self._ipc = None
        device = torch.device("cuda", torch.cuda.current_device())
        local = error = None
        try:
            self._ipc = HipIpcWorkspace(device, self.rank)
            sig = self._ipc._uncached_alloc(kernels.SIGNAL_BYTES)
            stage = self._ipc._uncached_alloc(2 * max_bytes)
            _check(self._ipc._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
            local = (self._ipc._ipc_handle(sig), self._ipc._ipc_handle(stage))
        except Exception as exc:
            error = exc
        handles = self._agree(local, error)
        try:
            sigs = self._ipc._open_peers(sig, [h[0] for h in handles]).tolist()
            stages = self._ipc._open_peers(stage, [h[1] for h in handles]).tolist()
            self._sigs = tuple(DevicePtr(p, torch.uint32) for p in sigs)
            self._stages = tuple(DevicePtr(p, torch.bfloat16) for p in stages)
            # Per-program flag counters, in cached memory: every program starts with this load.
            self._ctr = torch.zeros(
                self._max_programs, dtype=torch.int32, device=device
            ).view(torch.uint32)
            torch.cuda.synchronize(device)
        except Exception as exc:
            error = exc
        self._agree(True, error)

    def _agree(self, value, error):
        """Every rank's ``value``, or, when any rank failed, this rank's setup freed and an error raised."""
        import torch.distributed as dist

        gathered = [None] * self.world_size
        dist.all_gather_object(
            gathered, None if error is not None else value, group=self.group
        )
        failed = [rank for rank, item in enumerate(gathered) if item is None]
        if failed:
            self.close()
            if error is not None:
                raise error
            raise RuntimeError(f"TLX all-reduce setup failed on rank(s) {failed}")
        return gathered

    def one_stage(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        """Launched as ``tlx_allreduce.CustomAllReduce.one_stage`` launches it, but on ``inp`` with no registered
        input: the kernel stages this rank's input itself and peers read only the staging banks."""
        n = inp.numel()
        grid = (min(self._max_programs, (n + self._block - 1) // self._block),)
        self._kernel[grid](
            inp,
            self._stages,
            self._sigs,
            self._sigs[self.rank],
            self._ctr,
            out,
            self.rank,
            n,
            STAGE=self.max_bytes // 2,
            NGPUS=self.world_size,
            BLOCK=self._block,
            num_warps=2,
        )

    def close(self):
        """Free the mappings and allocations. Barrier-free: the caller ensures no rank's kernel still uses them."""
        if self._ipc is not None:
            self._ipc._free()


def make_one_stage_all_reduce_state(group, max_bytes: int) -> OneStageAllReduceState:
    """Peer-mapped staging buffers for ``one_stage_all_reduce`` of up to ``max_bytes`` per call. Collective over
    ``group``: returns on every rank or raises on every rank."""
    return OneStageAllReduceState(group, max_bytes=max_bytes)


def one_stage_all_reduce_supported(x: torch.Tensor, max_bytes: int) -> bool:
    """Whether ``one_stage_all_reduce`` takes ``x``: contiguous bf16, a multiple of 8 elements, 1 to ``max_bytes``
    bytes."""
    n = x.numel()
    return (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and n % 8 == 0
        and 0 < n * 2 <= max_bytes
    )


def one_stage_all_reduce(state, x: torch.Tensor) -> torch.Tensor:
    """The sum of ``x`` over the ranks of ``state``'s group, into a new tensor (fp32 sum in rank order, so every
    rank's result is bitwise equal)."""
    out = torch.empty_like(x)
    state.one_stage(x.view(-1), out.view(-1))
    return out


def make_workspace(max_numel: int, group):
    """The symmetric workspace of the pulled collectives, ``max_numel`` bf16 elements of input per rank. Collective
    over ``group``; allocate it at load time, never inside a forward or a graph capture."""
    return all_reduce_workspace(max_numel, group)


def all_gather(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out [world * rows, ...]`` = every rank's ``x [rows, ...]`` in rank order."""
    from sglang.kernels.ops.communication.tlx_all_gather import (
        all_gather as _all_gather,
    )

    _all_gather(x, workspace, out)


def reduce_scatter(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out`` = this rank's ``1 / world`` slice of the sum of every rank's bf16 ``x``."""
    from sglang.kernels.ops.communication.tlx_reduce_scatter import (
        reduce_scatter as _reduce_scatter,
    )

    _reduce_scatter(x, workspace, out)


def all_to_all(x: torch.Tensor, workspace, out: torch.Tensor) -> None:
    """``out[r]`` = rank ``r``'s ``x[rank]``, for ``x`` and ``out`` of shape ``[world, ...]``."""
    from sglang.kernels.ops.communication.tlx_all_to_all import (
        all_to_all as _all_to_all,
    )

    _all_to_all(x, workspace, out)
