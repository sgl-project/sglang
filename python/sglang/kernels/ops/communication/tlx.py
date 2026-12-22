"""gfx950 intra-node collectives from upstream ``tlx.ops``, vendored as ``tlx_all_reduce``,
``tlx_all_reduce_norm_residual_norm`` and ``tlx_mm_all_reduce_norm_residual_norm``.

Every rank reads its peers' buffers over xGMI (HIP IPC). All three ops add the ranks' BF16 values in FP32 in rank
order and round once, so every rank and every op gets the same bits for an element whatever the token count.

- ``all_reduce``: the input must be ``workspace.input(*shape)`` of an ``all_reduce_workspace``.
- ``all_reduce_norm_residual_norm``: ``norm_residual_norm`` (``sglang.kernels.ops.layernorm.tlx``) of the stream and
  the all-reduce of ``branch``, bitwise equal to the two ops in sequence; one launch at decode sizes.
- ``mm_all_reduce_norm_residual_norm``: a row-parallel projection (``x @ weight.T``), its all-reduce and the
  boundary in one persistent launch; with ``route`` also the MoE routing front end that follows (FP8 pooler slice per
  rank, router, sigmoid top-8, pre-expert norm) with the bits of the FP8 joint router / pooler kernel.

Workspaces are collective over a CPU (Gloo) group of 2, 4 or 8 ranks, one GPU each, and allocate peer-mapped memory:
make them once after loading, outside graph capture. Calls on one workspace must not overlap. Waits for other ranks
are bounded (``timeout_s``), except in the plain ``all_reduce``, which ``all_reduce_norm_residual_norm`` also runs
for calls larger than its fused kernels; a wait that gives up sets ``workspace.err`` on every rank and traps. Triton
with the uTLX plugin needs triton-utlx-rocm 3.9.0.post8 or later (earlier builds drop the barriers' spin loops);
fbtriton works.
``mm_all_reduce_norm_residual_norm`` with a residual gate (``alpha`` / ``beta``) needs fbtriton: uTLX through post8
rejects the gate's ``tl.fma`` on operands of different layouts.
The caller gates the architecture. Runtime requirements are in ``sglang/kernels/jit/utils/tlx_runtime.py``.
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
