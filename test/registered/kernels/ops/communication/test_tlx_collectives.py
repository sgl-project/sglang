"""Vendored gfx950 TLX collectives (``sglang.kernels.ops.communication.tlx``) and the tensor-parallel MoE block
(``sglang.kernels.ops.moe.tlx.tpmoe_mxfp4``) on up to 8 GPUs, against the chains of ops they replace:

- ``all_reduce``: bitwise equal to the FP32 sum of the ranks' values in rank order, on every rank.
- ``all_reduce_norm_residual_norm``: bitwise equal to ``all_reduce`` then ``norm_residual_norm``.
- ``mm_all_reduce_norm_residual_norm``: the new stream bitwise equal to the TLX ``mm`` partial, ``all_reduce`` and
  ``norm_residual_norm``; the BF16 output within one BF16 ulp (the fused row kernel adds the pre-norm sum of squares
  in its own order). With ``route``, the expert input, scores and ids bitwise equal to SGLang's FP8 joint router /
  pooler on the op's own boundary outputs (17-64 rows, where that kernel runs). With a residual gate only on
  fbtriton: uTLX (through 3.9.0.post8) rejects the gate's ``tl.fma`` on operands of different layouts.
- ``all_reduce_norm_residual_norm``'s bounded waits: a rank that never launches, or a row word that never comes, makes
  every rank give up within the timeout and report it in ``err``; ``reset()`` recovers.
- ``tpmoe_mxfp4``: bitwise equal to ``moe_mxfp4``'s stage kernels on the unsplit experts followed by
  ``moe_finalize_sharded``; with ``boundary=`` (8 ranks: it takes 512 unpooler columns per rank), to that block, the
  K-sharded unpooler, ``all_reduce`` and ``norm_residual_norm``.
- A cross-rank swap of the online expert placement: the TP expert slices that ``tlx_decode_moe`` gathers move with the
  EP experts and the router, so the same logical experts give bitwise the same ``tpmoe_mxfp4`` output, eagerly and in
  graph replay; the route's router copy follows the router.

The collectives need Triton with TLX that keeps their barriers' spin loops (fbtriton, or uTLX 3.9.0.post8 and later);
``tpmoe_mxfp4`` also needs ``tlx.local_gather`` / ``local_scatter`` / ``local_reshape`` (fbtriton).
"""

import multiprocessing as mp
import os
import socket
import sys
import time
import traceback
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=300, suite="base-c-test-large-8-gpu-amd-mi35x")

H = 8192
EXPERT_H = 4096
EXPERTS = 64
TOPK = 8
EPS = 1e-6


def _tlx_version():
    from sglang.kernels.jit.utils.tlx_runtime import tlx_build

    return tlx_build()


def _collectives_ok() -> bool:
    from sglang.kernels.jit.utils.tlx_runtime import collectives_supported

    return collectives_supported(_tlx_version())


def _tpmoe_ok() -> bool:
    from sglang.kernels.jit.utils.tlx_runtime import tpmoe_mxfp4_supported_runtime

    return tpmoe_mxfp4_supported_runtime(_tlx_version())


def _gfx950_count() -> int:
    from sglang.srt.utils import is_gfx95_supported

    return torch.cuda.device_count() if is_gfx95_supported() else 0


def _world() -> int:
    n = _gfx950_count()
    return 8 if n >= 8 else 4 if n >= 4 else 2 if n >= 2 else 0


def _open_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gather(x):
    import torch.distributed as dist

    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return parts


def _rank_order_sum(x):
    parts = _gather(x)
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc.bfloat16()


def _boundary_operands(g, width):
    return dict(
        post_weight=(
            torch.randn(width, device="cuda", generator=g) * 0.1 + 1
        ).bfloat16(),
        post_norm_input_scale=True,
        pre_weight=(
            torch.randn(width, device="cuda", generator=g) * 0.1 + 1
        ).bfloat16(),
        alpha=torch.rand(width, device="cuda", generator=g) * 0.5 + 0.7,
        beta=torch.rand(width, device="cuda", generator=g) * 0.5 + 0.9,
        post_eps=1e-8,
        pre_eps=1e-5,
        pre_norm_bf16=False,
    )


def _check_all_reduce(rank, world, cpu):
    from sglang.kernels.ops.communication import tlx
    from sglang.kernels.ops.layernorm.tlx import norm_residual_norm

    ws = tlx.all_reduce_workspace(64 * H, cpu)
    kw = _boundary_operands(torch.Generator(device="cuda").manual_seed(3), H)
    for width in (4096, H):
        for rows in (1, 7, 8, 9, 40, 64):
            g = torch.Generator(device="cuda").manual_seed(100 * rows + rank)
            x = ws.input(rows, width)
            x.copy_(torch.randn(rows, width, device="cuda", generator=g).bfloat16())
            ref = _rank_order_sum(x)
            assert torch.equal(tlx.all_reduce(x, ws), ref), (width, rows)
            if width != H:
                continue
            stream = (
                torch.randn(
                    rows,
                    H,
                    device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(rows),
                )
                * 3
            )
            got = tlx.all_reduce_norm_residual_norm(stream, x, ws, **kw)
            want = norm_residual_norm(stream, ref, **kw)
            assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]), rows
    assert int(ws.err.item()) == 0
    ws.close()


def _check_boundary_timeout(rank, world, cpu):
    import torch.distributed as dist

    from sglang.kernels.ops.communication import (
        tlx,
    )
    from sglang.kernels.ops.communication import (
        tlx_all_reduce_norm_residual_norm as fused,
    )
    from sglang.kernels.ops.layernorm.tlx import norm_residual_norm

    ws = tlx.all_reduce_workspace(8 * H, cpu)
    bounded = dict(timeout_s=0.5, trap=False)
    rows = 4
    for width in (H, 4096):  # the cooperative kernel, then the row kernel
        kw = _boundary_operands(torch.Generator(device="cuda").manual_seed(3), width)
        g = torch.Generator(device="cuda").manual_seed(10 + rank)
        x = ws.input(rows, width)
        x.copy_(torch.randn(rows, width, device="cuda", generator=g).bfloat16())
        stream = torch.randn(rows, width, device="cuda", generator=g) * 3
        want = norm_residual_norm(stream, _rank_order_sum(x), **kw)

        def check():
            got = tlx.all_reduce_norm_residual_norm(stream, x, ws, **kw, **bounded)
            assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]), width

        def gives_up(call):
            start = time.monotonic()
            if call is not None:
                call()
                torch.cuda.synchronize()
                assert time.monotonic() - start < 20, width
            dist.barrier(cpu)
            assert int(ws.err.item()) == 1, width
            ws.reset()
            check()

        check()
        assert int(ws.err.item()) == 0
        # The last rank never launches: the others' peer barrier gives up.
        gives_up(
            None
            if rank == world - 1
            else lambda: tlx.all_reduce_norm_residual_norm(
                stream, x, ws, **kw, **bounded
            )
        )
        if width == H:
            # Rank 0's row 0 loses one row word: that row's local wait gives up.
            gives_up(
                lambda: fused.all_reduce_norm_residual_norm(
                    stream, x, ws, **kw, out=None, new_stream=None, fault=1, **bounded
                )
            )
    ws.close()


def _route_operands(g):
    from sglang.kernels.ops.moe import router_pooler_topk as rp

    router = torch.randn(H, 256, device="cuda", generator=g) * H**-0.5
    pooler = (torch.randn(EXPERT_H, H, device="cuda", generator=g) * H**-0.5).bfloat16()
    packed = rp.pack_joint_router_pooler_weight(router, pooler)
    route = dict(
        pooler_fp8=rp.quantize_joint_pooler(packed),
        router=packed[EXPERT_H:].contiguous(),
        bias=torch.randn(256, device="cuda", generator=g) * 0.1,
        norm_weight=(
            torch.randn(EXPERT_H, device="cuda", generator=g) * 0.1 + 1
        ).bfloat16(),
        multiplier=1.0,
        scale=2.5,
        eps=1e-6,
    )
    return packed, route


def _check_mm_all_reduce(rank, world, cpu):
    from sglang.kernels.jit.utils.tlx_runtime import add_missing_triton_knobs
    from sglang.kernels.ops.communication import tlx
    from sglang.kernels.ops.gemm.tlx_mm import mm
    from sglang.kernels.ops.layernorm.tlx import norm_residual_norm
    from sglang.kernels.ops.moe import router_pooler_topk as rp

    add_missing_triton_knobs()
    g = torch.Generator(device="cuda").manual_seed(77)
    packed, route = _route_operands(g)
    gated = _boundary_operands(g, H)
    variants = [dict(gated, alpha=None, beta=None)]
    if _tlx_version()[0] == "fb":
        variants.append(gated)
    ws = tlx.mm_all_reduce_norm_residual_norm_workspace(H, cpu, route=True)
    ar = tlx.all_reduce_workspace(64 * H, cpu)
    K = 1024
    for kw, rows in (
        (kw, rows) for kw in variants for rows in (1, 2, 8, 9, 16, 17, 24, 32, 47, 64)
    ):
        gr = torch.Generator(device="cuda").manual_seed(1000 * rows + rank)
        x = torch.randn(rows, K, device="cuda", generator=gr).bfloat16()
        weight = (torch.randn(H, K, device="cuda", generator=gr) * 0.03).bfloat16()
        stream = (
            torch.randn(
                rows,
                H,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(rows),
            )
            * 3
        )
        assert tlx.mm_all_reduce_norm_residual_norm_supported(
            x, weight, world, route=True
        )
        plain = tlx.mm_all_reduce_norm_residual_norm(x, weight, stream, ws, **kw)
        part = ar.input(rows, H)
        part.copy_(mm(x, weight.t()))
        want = norm_residual_norm(stream, tlx.all_reduce(part, ar), **kw)
        assert torch.equal(plain[1], want[1]), rows
        diff = (plain[0].float() - want[0].float()).abs()
        assert bool((diff <= want[0].float().abs() * 2**-7).all()), rows
        fp8 = tlx.mm_all_reduce_norm_residual_norm(
            x, weight, stream, ws, **kw, fp8_out=True
        )
        routed = tlx.mm_all_reduce_norm_residual_norm(
            x, weight, stream, ws, **kw, fp8_out=True, route=route
        )
        for a, b in zip(routed[:4], fp8):
            assert torch.equal(a, b), rows
        if rows >= rp.FP8_JOINT_MIN_M:
            scores, ids, expert_input = rp.joint_router_pooler_topk_fp8(
                fp8[2], fp8[3], fp8[0], packed, route["pooler_fp8"], route["bias"],
                route["norm_weight"], route["multiplier"], route["scale"], route["eps"],
            )  # fmt: skip
            assert torch.equal(routed[4], expert_input), rows
            assert torch.equal(routed[5], scores.float()), rows
            assert torch.equal(routed[6].long(), ids.long()), rows
    assert int(ws.err.item()) == 0
    ws.close()
    ar.close()


def _expert(e):
    g = torch.Generator(device="cuda").manual_seed(1009 + e)
    h = EXPERT_H
    return (
        torch.randint(0, 256, (2 * h, h // 2), generator=g, device="cuda", dtype=torch.uint8),
        torch.randint(119, 124, (2 * h, h // 32), generator=g, device="cuda", dtype=torch.uint8),
        torch.randint(0, 256, (h, h // 2), generator=g, device="cuda", dtype=torch.uint8),
        torch.randint(119, 124, (h, h // 32), generator=g, device="cuda", dtype=torch.uint8),
    )  # fmt: skip


def _check_tpmoe(rank, world, cpu):
    from sglang.kernels.ops.communication import tlx as ctlx
    from sglang.kernels.ops.gemm.tlx_mm import mm
    from sglang.kernels.ops.layernorm.tlx import norm_residual_norm
    from sglang.kernels.ops.moe import tlx
    from sglang.kernels.ops.moe import tlx_moe_mxfp4 as mx
    from sglang.kernels.ops.moe.tlx_moe import _align
    from sglang.kernels.ops.moe.tlx_moe_finalize_sharded import moe_finalize_sharded
    from sglang.kernels.ops.moe.tlx_tpmoe_mxfp4 import TpBoundary

    h, ir = EXPERT_H, EXPERT_H // world
    full = [_expert(e) for e in range(EXPERTS)]
    rank_rows = lambda t, n: torch.cat(
        [t[rank * n : (rank + 1) * n], t[h + rank * n : h + (rank + 1) * n]]
    )  # noqa: E731
    weights = tlx.tpmoe_mxfp4_prepare_weights(
        torch.stack([rank_rows(f[0], ir) for f in full]),
        torch.stack([rank_rows(f[1], ir) for f in full]),
        torch.stack([f[2][rank * ir : (rank + 1) * ir] for f in full]),
        torch.stack([f[3][rank * ir : (rank + 1) * ir] for f in full]),
    )
    fw13, fs13 = mx.prepare_w13(
        torch.stack([f[0] for f in full]), torch.stack([f[1] for f in full])
    )
    fw2, fs2 = mx.prepare_w2(
        torch.stack([f[2] for f in full]), torch.stack([f[3] for f in full])
    )
    # boundary= takes C = 512 unpooler columns per rank: TP8 of the 4096 expert dimension.
    boundary = ir == 512
    ws = tlx.tpmoe_mxfp4_workspace(h, cpu, boundary_cols=H if boundary else 0)
    ar = ctlx.all_reduce_workspace(64 * H, cpu)
    g = torch.Generator(device="cuda").manual_seed(500 + rank)
    unpool = (torch.randn(H, ir, generator=g, device="cuda") * 0.03).bfloat16()
    kw = _boundary_operands(torch.Generator(device="cuda").manual_seed(900), H)
    for rows in (1, 5, 16, 17, 48, 64):
        gc = torch.Generator().manual_seed(31 + 1000 * rows)
        x = torch.randn(rows, h, generator=gc).bfloat16().cuda()
        ids = (
            torch.stack(
                [torch.randperm(EXPERTS, generator=gc)[:TOPK] for _ in range(rows)]
            )
            .int()
            .cuda()
        )
        wts = torch.rand(rows, TOPK, generator=gc).cuda()
        pen = (torch.randn(h, generator=gc) * 0.1 + 1.0).bfloat16().cuda()
        assert tlx.tpmoe_mxfp4_supported(x, ids, EXPERTS, world)
        got = tlx.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS)
        nv = rows * TOPK
        cfg = dict(BLOCK_M=32, WN=8, A_LDS=False)
        sids, eids, npost = _align(ids, EXPERTS, 0, 32)
        xq, xs = mx.quantize_rows(x, packed=True)
        iq = torch.empty((nv, h // 2), dtype=torch.uint8, device="cuda")
        isc = torch.empty((h // 512, nv, 16), dtype=torch.uint8, device="cuda")
        mx._launch(
            xq,
            xs,
            fw13,
            fs13,
            iq,
            isc,
            sids,
            eids,
            npost,
            h,
            h,
            nv,
            rows,
            TOPK,
            True,
            True,
            cfg,
        )
        slots = torch.empty((nv, h), dtype=torch.bfloat16, device="cuda")
        mx._launch(
            iq,
            isc,
            fw2,
            fs2,
            slots,
            None,
            sids,
            eids,
            npost,
            h,
            h,
            nv,
            nv,
            TOPK,
            False,
            False,
            cfg,
        )
        mine = slots[:, rank * ir : (rank + 1) * ir].contiguous()
        assert torch.equal(
            got, moe_finalize_sharded(mine, wts, ar, pen, EPS, 0.0, None)
        ), rows
        if not boundary:
            continue
        # boundary=: the block, the K-sharded unpooler, its all-reduce and the FFN boundary in the same launch.
        stream = (
            torch.randn(
                rows,
                H,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(rows),
            )
            * 3
        )
        block = dict(norm_weight=pen, eps=EPS, mids_quant="flydsl", accumulate="fp32")
        bnd = TpBoundary(
            unpool, stream, kw["post_weight"], kw["pre_weight"], kw["alpha"], kw["beta"],
            kw["post_eps"], kw["pre_eps"], True, False,
        )  # fmt: skip
        fused = tlx.tpmoe_mxfp4(
            x, ids, wts, *weights, ws, boundary=bnd, unit_order="count", **block
        )
        cols = tlx.tpmoe_mxfp4(x, ids, wts, *weights, ws, **block)
        part = ar.input(rows, H)
        part.copy_(mm(cols, unpool.t()))
        want = norm_residual_norm(stream, ctlx.all_reduce(part, ar), **kw)
        assert torch.equal(fused[0], want[0]) and torch.equal(fused[1], want[1]), rows
    assert int(ws.err.item()) == 0
    ws.close()
    ar.close()


def _check_placement(rank, world, cpu):
    import torch.distributed as dist

    from sglang.kernels.ops.moe import tlx
    from sglang.srt.rocm_muse_spark import expert_placement, tlx_decode_moe

    h, n, rows = EXPERT_H, EXPERTS // world, 16
    full = [_expert(e) for e in range(EXPERTS)]
    local = full[rank * n : (rank + 1) * n]
    experts = SimpleNamespace(
        **{name: torch.stack([f[i] for f in local]) for i, name in enumerate(
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"))},
        native_dropped=False,
    )  # fmt: skip
    ops = tlx_decode_moe._LayerOperands()
    ops.tp_weights = tlx_decode_moe._gather_tp_experts(experts, dist.group.WORLD, world)

    def tp_slices(order):
        ir = h // world
        rank_rows = lambda t: torch.cat(
            [t[rank * ir : (rank + 1) * ir], t[h + rank * ir : h + (rank + 1) * ir]]
        )  # noqa: E731
        return tlx.tpmoe_mxfp4_prepare_weights(
            torch.stack([rank_rows(full[e][0]) for e in order]),
            torch.stack([rank_rows(full[e][1]) for e in order]),
            torch.stack([full[e][2][rank * ir : (rank + 1) * ir] for e in order]),
            torch.stack([full[e][3][rank * ir : (rank + 1) * ir] for e in order]),
        )

    for a, b in zip(ops.tp_weights, tp_slices(range(EXPERTS))):
        assert torch.equal(a, b)
    gc = torch.Generator(device="cuda").manual_seed(7)
    router = torch.randn(64, EXPERTS, device="cuda", generator=gc)
    moe = SimpleNamespace(
        num_local_experts=n,
        experts=experts,
        router=SimpleNamespace(weight=router),
        expert_bias=torch.randn(EXPERTS, device="cuda", generator=gc),
        router_weight_ek=router.t().contiguous(),
        _tlx_decode_moe=ops,
    )
    feats = torch.randn(rows, 64, device="cuda", generator=gc)

    def route():
        logits = feats @ moe.router.weight + moe.expert_bias
        return logits.topk(TOPK, dim=1).indices.int()

    x = torch.randn(rows, h, device="cuda", generator=gc).bfloat16()
    wts = torch.rand(rows, TOPK, device="cuda", generator=gc)
    pen = (torch.randn(h, device="cuda", generator=gc) * 0.1 + 1.0).bfloat16()
    ws = tlx.tpmoe_mxfp4_workspace(h, cpu)
    ids = route()
    want = tlx.tpmoe_mxfp4(x, ids, wts, *ops.tp_weights, ws, norm_weight=pen, eps=EPS)
    ids_in = ids.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = tlx.tpmoe_mxfp4(
            x, ids_in, wts, *ops.tp_weights, ws, norm_weight=pen, eps=EPS
        )
    graph.replay()
    assert torch.equal(captured, want)

    # Slot 0 of rank 0 with slot 0 of rank 1, slot 1 of rank 0 with the last slot of the last rank.
    src = expert_placement._source_slots([(0, n), (1, EXPERTS - 1)], EXPERTS)
    group = SimpleNamespace(
        rank_in_group=rank, ranks=list(range(world)), device_group=dist.group.WORLD
    )
    expert_placement._move_experts(moe, src, group)
    expert_placement._renumber_router(moe, src)
    torch.cuda.synchronize()
    for k in range(n):
        assert torch.equal(experts.w13_weight[k], full[src[rank * n + k]][0])
    for a, b in zip(ops.tp_weights, tp_slices(src)):
        assert torch.equal(a, b)
    assert torch.equal(moe.router_weight_ek, router.t())
    moved = route()
    perm = torch.tensor(src, device="cuda")
    assert torch.equal(perm[moved.long()], ids.long())  # the same logical experts
    got = tlx.tpmoe_mxfp4(x, moved, wts, *ops.tp_weights, ws, norm_weight=pen, eps=EPS)
    assert torch.equal(got, want)
    ids_in.copy_(moved)
    graph.replay()
    assert torch.equal(captured, want)
    assert int(ws.err.item()) == 0
    del graph
    ws.close()

    # The route's router copy (packed here, not aliased) follows the renumbered router in place.
    gr = torch.Generator(device="cuda").manual_seed(8)
    router = torch.randn(H, 256, device="cuda", generator=gr) * H**-0.5
    moe = SimpleNamespace(
        router=SimpleNamespace(weight=router),
        pre_expert_proj=SimpleNamespace(
            weight=(torch.randn(EXPERT_H, H, device="cuda", generator=gr) * H**-0.5).bfloat16()
        ),
        expert_hidden_size=EXPERT_H,
        expert_bias=torch.randn(256, device="cuda", generator=gr),
        router_multiplier=1.0,
        route_scale=2.5,
        pre_expert_norm=SimpleNamespace(eps=1e-6),
        _tlx_decode_moe=tlx_decode_moe._LayerOperands(),
    )  # fmt: skip
    route_ops = moe._tlx_decode_moe.route = tlx_decode_moe._route_operands(moe)
    ptr = route_ops["router"].data_ptr()
    expert_placement._renumber_router(
        moe, expert_placement._source_slots([(0, 32), (5, 200)], 256)
    )
    fresh = tlx_decode_moe._route_operands(moe)
    assert route_ops["router"].data_ptr() == ptr
    for key in ("router", "bias"):
        assert torch.equal(route_ops[key], fresh[key]), key


_CHECKS = {
    "all_reduce": _check_all_reduce,
    "boundary_timeout": _check_boundary_timeout,
    "mm_all_reduce": _check_mm_all_reduce,
    "tpmoe": _check_tpmoe,
    "placement": _check_placement,
}


def _worker(name, world, rank, port, failures):
    import torch.distributed as dist

    try:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world,
            device_id=torch.device("cuda", rank),
        )
        cpu = dist.new_group(backend="gloo")
        _CHECKS[name](rank, world, cpu)
        dist.barrier(cpu)
    except Exception:
        failures.put(f"rank {rank}: {traceback.format_exc()}")
    finally:
        # RCCL's communicator teardown can hang after every rank has passed the last barrier, so the worker exits
        # without destroy_process_group once its report is flushed.
        failures.close()
        failures.join_thread()
        os._exit(0)


def _run(name):
    world = _world()
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    port = _open_port()
    procs = [
        ctx.Process(target=_worker, args=(name, world, r, port, failures))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=1200)
    errors = []
    while not failures.empty():
        errors.append(failures.get())
    for p in procs:
        if p.is_alive():
            p.kill()
            errors.append(f"pid {p.pid} timed out")
        elif p.exitcode != 0:
            errors.append(f"pid {p.pid} exit code {p.exitcode}")
    assert not errors, "\n".join(errors)


_needs_gpus = pytest.mark.skipif(_world() < 2, reason="needs at least 2 gfx950 GPUs")


@_needs_gpus
@pytest.mark.skipif(not _collectives_ok(), reason="needs fbtriton or uTLX 3.9.0.post8+")
def test_all_reduce_and_fused_boundary():
    _run("all_reduce")


@_needs_gpus
@pytest.mark.skipif(not _collectives_ok(), reason="needs fbtriton or uTLX 3.9.0.post8+")
def test_fused_boundary_waits_are_bounded():
    _run("boundary_timeout")


@_needs_gpus
@pytest.mark.skipif(not _collectives_ok(), reason="needs fbtriton or uTLX 3.9.0.post8+")
def test_mm_all_reduce_norm_residual_norm_and_route():
    _run("mm_all_reduce")


@_needs_gpus
@pytest.mark.skipif(
    not _tpmoe_ok(),
    reason="needs TLX local_gather / local_scatter / local_reshape (fbtriton)",
)
def test_tpmoe_mxfp4_and_boundary():
    _run("tpmoe")


@_needs_gpus
@pytest.mark.skipif(
    not _tpmoe_ok(),
    reason="needs TLX local_gather / local_scatter / local_reshape (fbtriton)",
)
def test_expert_placement_moves_tp_experts():
    _run("placement")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
