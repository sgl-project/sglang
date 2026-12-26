"""Decode layers of ROCm Muse Spark on the vendored gfx950 TLX collectives (``sglang.kernels.ops.communication.tlx``,
``sglang.kernels.ops.moe.tlx``). Each switch is off by default; ``prepare`` builds what the enabled ones need after
loading, collectively over the TP group, and the decode paths fall back to the stock layer whenever they do not apply.

- ``SGLANG_USE_TLX_TP_MOE``: every rank also keeps 1/TP of every MXFP4 expert (gate/up rows of its ``I / TP``
  intermediate columns, down rows of its ``H / TP`` output columns), gathered from the EP layout with one
  all-to-all per layer at load time; prefill and wider batches keep the EP experts. Decode steps of 1-64 rows then
  run ``tpmoe_mxfp4`` with ``boundary=``: MXFP4 quantization, both expert stages, the intermediate all-gather, the
  sharded finalize, this rank's K slice of the unpooler, its all-reduce and the FFN boundary, in one launch. Every
  rank does the same share of work for every token, where expert parallelism waits for the rank that drew the most.
- ``SGLANG_USE_TLX_ATTN_BOUNDARY_ROUTE``: decode steps of 1-64 rows run ``mm_all_reduce_norm_residual_norm`` with
  ``route=``: the output projection, its all-reduce, the attention boundary, this rank's slice of the FP8 pooler and
  of the router, the sigmoid top-8 and the pre-expert norm, in one launch. Its routing has the bits of the FP8 joint
  router / pooler, which the stock layer runs from 17 rows; at 1-16 rows the stock layer runs the BF16 pooler.
- ``SGLANG_USE_TLX_ALL_REDUCE_BOUNDARY``: on the decode rows of up to 8 where neither of the above runs, the output projection writes its partial into the TLX all-reduce
  workspace and ``all_reduce_norm_residual_norm`` sums the ranks' partials and runs the attention boundary in one
  launch. Its output has no FP8 copy, so these rows take the BF16 router / pooler.

The first two need TP8 = EP8 = attention TP8 with matching ranks and the Muse Spark MXFP4 expert shapes; the TP expert
copy holds as many bytes as the EP experts (``prepare`` logs the amount). The collectives need fbtriton or uTLX
3.9.0.post8 and later (see ``sglang.kernels.ops.communication.tlx``), ``tpmoe_mxfp4`` also ``tlx.local_gather`` /
``local_scatter`` / ``local_reshape``, and ``mm_all_reduce_norm_residual_norm`` on a gated residual boundary fbtriton.
``prepare`` checks these and the TP / EP layout on every rank and agrees on the result over the TP group before any
rank gathers experts or builds a workspace, so a path is either on everywhere or off everywhere. When the online
expert placement moves experts, ``renumber_experts`` applies the same permutation to the TP expert slices and the
route's router copies.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

TP_MOE = envs.SGLANG_USE_TLX_TP_MOE.get()
ATTN_BOUNDARY_ROUTE = envs.SGLANG_USE_TLX_ATTN_BOUNDARY_ROUTE.get()
ALL_REDUCE_BOUNDARY = envs.SGLANG_USE_TLX_ALL_REDUCE_BOUNDARY.get()
# The cooperative fused kernel's range (more rows run the all-reduce and the boundary as two kernels).
ALL_REDUCE_BOUNDARY_MAX_ROWS = 8
ENABLED = TP_MOE or ATTN_BOUNDARY_ROUTE or ALL_REDUCE_BOUNDARY

# Row envelope of tpmoe_mxfp4 and mm_all_reduce_norm_residual_norm.
_MAX_ROWS = 64
# Bound on every cross-rank wait of the TLX collectives; a wait past it traps instead of hanging. ``prepare`` sets it
# from --watchdog-timeout, as the monokernel plugins set their wait deadline: half the watchdog timeout, so every rank
# gives up with ``workspace.err`` set before the watchdog kills the server, within [_MIN_TIMEOUT_S, _MAX_TIMEOUT_S].
_MIN_TIMEOUT_S, _MAX_TIMEOUT_S = 5.0, 60.0
_timeout_s = _MAX_TIMEOUT_S
# tpmoe_mxfp4 deals the units of the experts with the most rows first.
_UNIT_ORDER = "count"
_BOUNDARY_HIDDEN_SIZES = (4096, 8192, 16384)

_workspaces = {}  # one set per process; calls run in layer order on one stream


class _LayerOperands:
    """Per-layer operands, built in ``prepare``."""

    def __init__(self):
        self.tp_weights = None  # (w13, s13, w2, s2) in tpmoe_mxfp4's layout
        self.unpool = (
            None  # BF16 (H, H_expert / TP): this rank's K slice of the unpooler
        )
        self.route = None  # route= operands of mm_all_reduce_norm_residual_norm


def _opt(t):
    return None if t is None or t.numel() == 0 else t


def _layer_ok(layer) -> bool:
    from sglang.srt.rocm_muse_spark.model import (
        MuseSpark1xMoE,
        MuseSpark1xMxfp4Experts,
    )

    moe = getattr(layer, "mlp", None)
    return (
        isinstance(moe, MuseSpark1xMoE)
        and isinstance(moe.experts, MuseSpark1xMxfp4Experts)
        and not moe.experts.native_dropped
        and moe.experts.w13_weight.numel() > 0
        and moe.expert_hidden_size == 4096
        and moe.intermediate_size == 4096
        and moe.hidden_size == 8192
        and moe.num_experts == 256
        and moe.top_k == 8
        and moe.post_expert_proj is not None
        and moe.pre_expert_proj is not None
    )


@torch.no_grad()
def _gather_tp_experts(experts, group, world: int):
    """EP layout (this rank's whole experts) -> this rank's 1/world slice of every expert, in tpmoe_mxfp4's layout."""
    from sglang.kernels.ops.moe.tlx import tpmoe_mxfp4_prepare_weights

    w13, s13 = experts.w13_weight.data, experts.w13_weight_scale.data
    w2, s2 = experts.w2_weight.data, experts.w2_weight_scale.data
    e_loc, two_i, hh = w13.shape
    i = two_i // 2
    ir, c = i // world, w2.shape[1] // world
    parts = []
    for j in range(world):
        gate_up = torch.cat(
            [w13[:, j * ir : (j + 1) * ir], w13[:, i + j * ir : i + (j + 1) * ir]], 1
        )
        gate_up_scale = torch.cat(
            [s13[:, j * ir : (j + 1) * ir], s13[:, i + j * ir : i + (j + 1) * ir]], 1
        )
        parts.append(
            torch.cat(
                [
                    gate_up.reshape(e_loc, -1),
                    gate_up_scale.reshape(e_loc, -1),
                    w2[:, j * c : (j + 1) * c].reshape(e_loc, -1),
                    s2[:, j * c : (j + 1) * c].reshape(e_loc, -1),
                ],
                1,
            )
        )
    send = torch.stack(parts).contiguous()  # [world, e_loc, bytes per expert slice]
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    del send, parts
    recv = recv.view(world * e_loc, -1)  # global expert order (rank-major EP placement)
    n13, ns13, n2 = 2 * ir * hh, 2 * ir * s13.shape[2], c * w2.shape[2]
    tp = tpmoe_mxfp4_prepare_weights(
        recv[:, :n13].reshape(-1, 2 * ir, hh).contiguous(),
        recv[:, n13 : n13 + ns13].reshape(-1, 2 * ir, s13.shape[2]).contiguous(),
        recv[:, n13 + ns13 : n13 + ns13 + n2].reshape(-1, c, w2.shape[2]).contiguous(),
        recv[:, n13 + ns13 + n2 :].reshape(-1, c, s2.shape[2]).contiguous(),
    )
    return tuple(t.contiguous() for t in tp)


def _route_operands(moe) -> dict:
    from sglang.kernels.ops.moe.router_pooler_topk import (
        pack_joint_router_pooler_weight,
        quantize_joint_pooler,
    )

    packed = getattr(moe, "router_pooler_packed_weight", None)
    fp8 = getattr(moe, "router_pooler_fp8_weight", None)
    if packed is None:
        packed = pack_joint_router_pooler_weight(
            moe.router.weight, moe.pre_expert_proj.weight
        )
    pooler_fp8 = (
        (fp8, moe.router_pooler_fp8_scale)
        if fp8 is not None
        else quantize_joint_pooler(packed)
    )
    return dict(
        pooler_fp8=pooler_fp8,
        router=packed[moe.expert_hidden_size :].contiguous(),
        bias=moe.expert_bias.float().contiguous(),
        norm_weight=None,  # set in finalize_prepare, from the norm's cached effective weight
        multiplier=float(moe.router_multiplier),
        scale=float(moe.route_scale),
        eps=float(moe.pre_expert_norm.eps),
    )


def _deadline_s(watchdog_timeout) -> float:
    """The TLX collectives' wait bound for a watchdog timeout in seconds (None or <= 0: no watchdog)."""
    if not watchdog_timeout or watchdog_timeout <= 0:
        return _MAX_TIMEOUT_S
    return min(_MAX_TIMEOUT_S, max(_MIN_TIMEOUT_S, 0.5 * float(watchdog_timeout)))


def _watchdog_timeout():
    """--watchdog-timeout, or None outside a server (the device config is not published)."""
    from sglang.srt.runtime_context import get_device

    try:
        return get_device().watchdog_timeout
    except ValueError:
        return None


def _all_ranks(flags, cpu) -> list[bool]:
    """Each of ``flags`` (bools) and-ed over the ranks of the CPU group, so every rank takes the same paths."""
    t = torch.tensor([int(bool(f)) for f in flags], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=cpu)
    return [bool(v) for v in t.tolist()]


def _runtime_flags():
    """(collectives, tpmoe_mxfp4, fbtriton) of this process's TLX build."""
    from sglang.kernels.jit.utils.tlx_runtime import (
        collectives_supported,
        tlx_build,
        tpmoe_mxfp4_supported_runtime,
    )

    build = tlx_build()
    return (
        collectives_supported(build),
        tpmoe_mxfp4_supported_runtime(build),
        build is not None and build[0] == "fb",
    )


@torch.no_grad()
def prepare(model) -> None:
    """Build the TLX operands and workspaces of the enabled paths. Collective over the TP group; call from
    ``post_load_weights`` before the A4W4 copies drop the stored expert layout. Every eligibility decision is agreed
    over the group before any rank acts on it."""
    global _timeout_s
    if not ENABLED:
        return
    from sglang.srt.runtime_context import get_parallel

    # The same server argument on every rank, so every rank compiles the same kernel variants.
    _timeout_s = _deadline_s(_watchdog_timeout())
    par = get_parallel()
    group = par.tp_group
    world = dist.get_world_size(group.device_group)
    rank = dist.get_rank(group.device_group)
    cpu = group.cpu_group
    hidden = model.config.hidden_size
    aligned = (
        world == 8
        and par.moe_ep_size == world
        and par.moe_ep_rank == rank
        and par.attn_tp_size == world
    )
    collectives, tpmoe, fb, aligned = _all_ranks(_runtime_flags() + (aligned,), cpu)
    if not collectives:
        logger.warning(
            "SGLANG_USE_TLX_TP_MOE / SGLANG_USE_TLX_ATTN_BOUNDARY_ROUTE / SGLANG_USE_TLX_ALL_REDUCE_BOUNDARY need "
            "fbtriton or triton-utlx-rocm 3.9.0.post8 or later on every rank (earlier uTLX builds drop the "
            "collectives' barrier spin loops); leaving them off"
        )
        return
    if ALL_REDUCE_BOUNDARY and world > 1 and hidden in _BOUNDARY_HIDDEN_SIZES:
        from sglang.kernels.ops.communication.tlx import all_reduce_workspace

        _workspaces["all_reduce"] = all_reduce_workspace(
            ALL_REDUCE_BOUNDARY_MAX_ROWS * hidden, cpu
        )
    if not (TP_MOE or ATTN_BOUNDARY_ROUTE):
        return
    if not aligned:
        logger.warning(
            "SGLANG_USE_TLX_TP_MOE / SGLANG_USE_TLX_ATTN_BOUNDARY_ROUTE need TP8 = EP8 = attention TP8 with "
            "matching ranks on every rank; leaving them off"
        )
        return
    tp_moe = TP_MOE and tpmoe
    if TP_MOE and not tpmoe:
        logger.warning(
            "SGLANG_USE_TLX_TP_MOE needs TLX with tlx.local_gather / local_scatter / local_reshape; leaving it off"
        )
    layers = [layer for layer in model.model.layers if _layer_ok(layer)]
    # uTLX rejects the gate of a gated residual boundary in mm_all_reduce_norm_residual_norm.
    route_layers = {
        id(layer)
        for layer in layers
        if fb or not layer._fused_attn_boundary._use_residual_gate
    }
    if ATTN_BOUNDARY_ROUTE and len(route_layers) < len(layers):
        logger.warning(
            "SGLANG_USE_TLX_ATTN_BOUNDARY_ROUTE: %d layers with a gated residual boundary need fbtriton; they keep "
            "the stock path",
            len(layers) - len(route_layers),
        )
    if not (tp_moe or (ATTN_BOUNDARY_ROUTE and route_layers)):
        return
    before = torch.cuda.memory_allocated()
    for layer in layers:
        ops = _LayerOperands()
        moe = layer.mlp
        if tp_moe:
            ops.tp_weights = _gather_tp_experts(moe.experts, group.device_group, world)
            c = moe.expert_hidden_size // world
            ops.unpool = moe.post_expert_proj.weight.data[
                :, rank * c : (rank + 1) * c
            ].contiguous()
        o_proj = layer.self_attn.o_proj.weight
        if (
            ATTN_BOUNDARY_ROUTE
            and id(layer) in route_layers
            and o_proj.dtype == torch.bfloat16
            and tuple(o_proj.shape) == (hidden, 1024)
        ):
            ops.route = _route_operands(moe)
        layer._tlx_decode_moe = moe._tlx_decode_moe = ops
    torch.cuda.synchronize()
    if tp_moe:
        from sglang.kernels.ops.moe.tlx import tpmoe_mxfp4_workspace

        _workspaces["tp_moe"] = tpmoe_mxfp4_workspace(4096, cpu, boundary_cols=hidden)
    if ATTN_BOUNDARY_ROUTE and route_layers:
        from sglang.kernels.ops.communication.tlx import (
            mm_all_reduce_norm_residual_norm_workspace,
        )

        _workspaces["route"] = mm_all_reduce_norm_residual_norm_workspace(
            hidden, cpu, route=True
        )
    logger.info(
        "TLX decode MoE: %d layers, tp_moe=%s attn_boundary_route=%s; extra weights %.1f GB per GPU",
        len(layers),
        tp_moe,
        ATTN_BOUNDARY_ROUTE,
        (torch.cuda.memory_allocated() - before) / 1e9,
    )


@torch.no_grad()
def renumber_experts(moe, perm: torch.Tensor) -> None:
    """After the online expert placement filled each slot p from slot ``perm[p]`` and renumbered the router: the same
    permutation of this layer's TP expert slices (every rank holds a slice of every expert, so nothing moves between
    ranks) and the route's router copies refreshed from the renumbered router, in place, so captured graphs keep
    their addresses."""
    ops = getattr(moe, "_tlx_decode_moe", None)
    if ops is None:
        return
    if ops.tp_weights is not None:
        perm = perm.to(ops.tp_weights[0].device)
        moved = torch.nonzero(
            perm != torch.arange(perm.numel(), device=perm.device)
        ).flatten()
        src = perm[moved]
        for t in ops.tp_weights:
            t[moved] = t[src]
    if ops.route is not None:
        fresh = _route_operands(moe)
        pairs = list(zip(ops.route["pooler_fp8"], fresh["pooler_fp8"]))
        pairs += [(ops.route[k], fresh[k]) for k in ("router", "bias")]
        for old, new in pairs:
            if old.data_ptr() != new.data_ptr():
                old.copy_(new)


def finalize_prepare(model) -> None:
    """After the norms cached their effective weights (end of ``post_load_weights``)."""
    for layer in model.model.layers:
        ops = getattr(layer, "_tlx_decode_moe", None)
        if ops is not None and ops.route is not None:
            weight = layer.mlp.pre_expert_norm._get_effective_weight()
            ops.route["norm_weight"] = weight.contiguous()


def _decode_rows(layer, rows: int, forward_batch, sp, ffn_boundary):
    ops = getattr(layer, "_tlx_decode_moe", None)
    if (
        ops is None
        or sp is not None
        or ffn_boundary is None
        or not forward_batch.forward_mode.is_decode()
        or not 0 < rows <= _MAX_ROWS
    ):
        return None
    return ops


def plain_routing(moe, replaces_op: bool) -> bool:
    """Whether a TLX path may take the place of the stock routing's outputs: sigmoid scores and global expert ids for
    every row. ``replaces_op``: the TLX path also replaces the routing op itself, so it must not skip the op's
    capture into ``sol_topk_out`` either (the conditions of the shared router / pooler front)."""
    op = moe._routing_op()
    return (
        op.router_score_normalization == "sigmoid"
        and op.local_expert_mapping is None
        and op.num_valid_tokens is None
        and (not replaces_op or op.sol_topk_out is None)
    )


def route_applies(layer, rows: int, forward_batch, sp, ffn_boundary) -> bool:
    ops = _decode_rows(layer, rows, forward_batch, sp, ffn_boundary)
    return (
        ops is not None
        and ops.route is not None
        and plain_routing(layer.mlp, replaces_op=True)
        and layer._fused_attn_boundary.tlx_boundary_supported()
        and (ops.tp_weights is None or ffn_boundary.tlx_boundary_supported())
    )


def tp_moe_applies(layer, rows: int, forward_batch, sp, ffn_boundary) -> bool:
    ops = _decode_rows(layer, rows, forward_batch, sp, ffn_boundary)
    return (
        ops is not None
        and ops.tp_weights is not None
        and plain_routing(layer.mlp, replaces_op=False)
        and ffn_boundary.tlx_boundary_supported()
    )


def all_reduce_boundary_applies(layer, rows: int, forward_batch, sp) -> bool:
    ws = _workspaces.get("all_reduce")
    return (
        ws is not None
        and sp is None
        and forward_batch.forward_mode.is_decode()
        and 0 < rows <= ALL_REDUCE_BOUNDARY_MAX_ROWS
        and layer._fused_attn_boundary.tlx_boundary_supported()
    )


def _boundary_kwargs(boundary, pre_norm_dtype=None) -> dict:
    boundary._ensure_cached_weights(torch.bfloat16)
    gated = boundary._use_residual_gate
    return dict(
        post_weight=(
            _opt(boundary._cc_post_weight) if boundary._post_norm.has_weight else None
        ),
        post_norm_input_scale=bool(boundary._post_norm_is_input_scale),
        pre_weight=(
            _opt(boundary._cc_pre_weight) if boundary._pre_norm.has_weight else None
        ),
        alpha=_opt(boundary._cc_alpha) if gated else None,
        beta=_opt(boundary._cc_beta) if gated else None,
        post_eps=float(boundary._post_norm.eps),
        pre_eps=float(boundary._pre_norm.eps),
        pre_norm_bf16=pre_norm_dtype is torch.bfloat16,
    )


def attention_all_reduce_boundary(
    layer, positions, stream, attn_input, forward_batch, attn_input_fp8
):
    """Attention, its output projection into the TLX all-reduce workspace, and ``all_reduce_norm_residual_norm``:
    returns (FFN input, new stream)."""
    from sglang.kernels.ops.communication.tlx import all_reduce_norm_residual_norm

    core = layer.self_attn(
        positions, attn_input, forward_batch, x_fp8=attn_input_fp8, skip_o_proj=True
    )
    rows = core.shape[0]
    ws = _workspaces["all_reduce"]
    partial = ws.input(rows, stream.shape[1])
    projected, _ = layer.self_attn.o_proj(core, skip_all_reduce=True)
    partial.copy_(projected)
    return all_reduce_norm_residual_norm(
        stream,
        partial,
        ws,
        **_boundary_kwargs(layer._fused_attn_boundary),
        timeout_s=_timeout_s,
    )


def _post_expert_norm(moe):
    from sglang.srt.rocm_muse_spark.model import _post_expert_norm_args

    weight, gain, _ = _post_expert_norm_args(moe.post_expert_norm)
    weight = None if weight is None else weight.detach()
    return weight, float(gain), float(moe.post_expert_norm.eps)


def _tp_moe(layer, expert_input, ids, scores, stream, ffn_boundary, pre_norm_dtype):
    from sglang.kernels.ops.moe.tlx import tpmoe_mxfp4
    from sglang.kernels.ops.moe.tlx_tpmoe_mxfp4 import TpBoundary

    ops = layer._tlx_decode_moe
    kw = _boundary_kwargs(ffn_boundary, pre_norm_dtype)
    boundary = TpBoundary(
        ops.unpool,
        stream,
        kw["post_weight"],
        kw["pre_weight"],
        kw["alpha"],
        kw["beta"],
        kw["post_eps"],
        kw["pre_eps"],
        kw["post_norm_input_scale"],
        kw["pre_norm_bf16"],
    )
    weight, gain, eps = _post_expert_norm(layer.mlp)
    return tpmoe_mxfp4(
        expert_input.contiguous(),
        ids.to(torch.int32).contiguous(),
        scores.float().contiguous(),
        *ops.tp_weights,
        _workspaces["tp_moe"],
        norm_weight=weight,
        eps=eps,
        gain=gain,
        mids_quant="flydsl",
        accumulate="fp32",
        boundary=boundary,
        unit_order=_UNIT_ORDER,
        timeout_s=_timeout_s,
    )


def _experts_and_boundary(
    layer,
    expert_input,
    ids,
    scores,
    stream,
    ffn_boundary,
    pre_norm_dtype,
    forward_batch,
):
    """The stock MoE tail: EP experts, their all-reduce, the unpooler and the FFN boundary."""
    from sglang.srt.layers.layer_boundary import SumGroup

    moe = layer.mlp
    rows = expert_input.shape[0]
    output = moe.run_experts(
        expert_input, scores, ids, False, moe.uses_a4w4(rows, False)
    )
    output = layer.ffn_boundary.sum_part(output, forward_batch, SumGroup.TP)
    nxt, stream, _ = ffn_boundary.forward(
        stream,
        moe.unpool(output),
        branch_dtype=torch.bfloat16,
        pre_norm_dtype=pre_norm_dtype,
    )
    return nxt, stream


def forward_route(
    layer,
    positions,
    stream,
    attn_input,
    forward_batch,
    ffn_boundary,
    pre_norm_dtype,
    attn_input_fp8,
):
    """The decode layer with the attention boundary and routing in one launch (and the TP experts when enabled);
    returns (stream, next attention input, None)."""
    from sglang.kernels.ops.communication.tlx import mm_all_reduce_norm_residual_norm

    ops = layer._tlx_decode_moe
    rows = attn_input.shape[0]
    core = layer.self_attn(
        positions, attn_input, forward_batch, x_fp8=attn_input_fp8, skip_o_proj=True
    )
    core = core.reshape(rows, -1).contiguous()
    res = mm_all_reduce_norm_residual_norm(
        core,
        layer.self_attn.o_proj.weight.detach(),
        stream,
        _workspaces["route"],
        **_boundary_kwargs(layer._fused_attn_boundary),
        fp8_out=True,
        timeout_s=_timeout_s,
        route=ops.route,
    )
    _, stream, _, _, expert_input, scores, ids = res
    stream = layer.attn_boundary.finish(stream, forward_batch)
    expert_input = layer.ffn_boundary.prepare(
        stream, forward_batch, read_context=expert_input
    )
    if ops.tp_weights is not None:
        nxt, stream = _tp_moe(
            layer, expert_input, ids, scores, stream, ffn_boundary, pre_norm_dtype
        )
    else:
        nxt, stream = _experts_and_boundary(
            layer,
            expert_input,
            ids,
            scores,
            stream,
            ffn_boundary,
            pre_norm_dtype,
            forward_batch,
        )
    return stream, nxt, None


def forward_tp_moe(
    layer, stream, ffn_input, ffn_input_fp8, ffn_boundary, pre_norm_dtype
):
    """The MoE half of a decode layer after the attention boundary: the stock routing, then ``tpmoe_mxfp4`` with
    ``boundary=``; returns (stream, next attention input, None)."""
    scores, ids, expert_input, _ = layer.mlp.route(ffn_input, x_fp8=ffn_input_fp8)
    nxt, stream = _tp_moe(
        layer, expert_input, ids, scores, stream, ffn_boundary, pre_norm_dtype
    )
    return stream, nxt, None
