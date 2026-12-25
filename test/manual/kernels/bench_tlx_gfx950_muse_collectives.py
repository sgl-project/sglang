"""Manual MI350X timing of the vendored gfx950 TLX collectives, MoE routing and tensor-parallel MoE block against
the kernels ROCm Muse Spark runs today, at Muse-Spark-Open TP8/EP8 decode shapes (hidden 8192, expert width 4096).

Multi-GPU ops run on ``--world`` GPUs, each timed inside a HIP graph of back-to-back calls (median over replays),
reported for the slowest rank:

- ``ar``: ``all_reduce`` against AITER's custom all-reduce (SGLang's ROCm default, inputs registered for capture).
- ``boundary``: ``all_reduce_norm_residual_norm`` against AITER's all-reduce followed by Muse Spark's Triton
  residual-stream boundary (``FusedPostNormResidualPreNorm``), 1-8 rows.
- ``mm_route``: ``mm_all_reduce_norm_residual_norm`` with ``route=`` against the chain it replaces: the output
  projection (``F.linear``), AITER's all-reduce, the Triton boundary, and the router / pooler front (the shared
  ``router_pooler_topk`` up to 16 rows; from 17 rows the FP8 copy and ``joint_router_pooler_topk_fp8``).
- ``tpmoe``: ``tpmoe_mxfp4`` with ``boundary=`` (experts, unpooler slice, all-reduce, FFN boundary in one launch),
  next to the bytes of expert weights it reads at 8 TB/s. Its comparator, the EP FlyDSL experts with their finalize,
  all-reduce, unpooler and boundary, depends on the routing skew across ranks, so it is compared in the server profile
  instead. Needs ``tlx.local_gather`` (fbtriton).

``routing`` (one GPU) times ``moe_routing`` after ``router_gemm`` (split-K partials above its GEMV range) against
``router_gemm`` and Muse Spark's fused routing op, with ``marker.do_bench`` (cold L2).

Usage (fbtriton, or uTLX 3.9.0.post8+ without ``tpmoe``):
    python test/manual/kernels/bench_tlx_gfx950_muse_collectives.py [--ops ar,boundary,mm_route,tpmoe,routing]
"""

import argparse
import json
import os
import socket
import statistics

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

H, K_O, POOL, EXPERTS, TOPK = 8192, 1024, 4096, 256, 8
ROWS = (1, 2, 4, 8, 16, 32, 64)
HBM_BYTES_PER_US = 8e6


def _open_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _graph_us(fn, cpu, capture_ctx=None, calls=20, replays=10):
    """Median per-call µs of ``fn`` replayed in a HIP graph of ``calls`` calls; the slowest rank's value."""
    import contextlib

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier(cpu)
    graph = torch.cuda.CUDAGraph()
    with capture_ctx() if capture_ctx else contextlib.nullcontext():
        with torch.cuda.graph(graph):
            for _ in range(calls):
                fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(replays):
        dist.barrier(cpu)
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000 / calls)
    t = torch.tensor([statistics.median(times)])
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=cpu)
    return round(t.item(), 2)


def _boundary(g):
    from sglang.srt.rocm_muse_spark.fused_norm_residual import (
        FusedPostNormResidualPreNorm,
    )
    from sglang.srt.rocm_muse_spark.layers import (
        MuseSpark1xNormPreservingResidualConnection,
        MuseSpark1xRMSNorm,
    )

    post, pre = MuseSpark1xRMSNorm(H), MuseSpark1xRMSNorm(H)
    gate = MuseSpark1xNormPreservingResidualConnection(H)
    with torch.no_grad():
        for p in (post.weight, pre.weight, gate.gate):
            p.copy_(torch.randn(p.shape, generator=g) * 0.1 + 1)
            p.requires_grad_(False)
    return FusedPostNormResidualPreNorm(post.cuda(), gate.cuda(), pre.cuda())


def _boundary_kwargs(bnd):
    bnd._ensure_cached_weights(torch.bfloat16)
    return dict(
        post_weight=bnd._cc_post_weight,
        post_norm_input_scale=bnd._post_norm_is_input_scale,
        pre_weight=bnd._cc_pre_weight,
        alpha=bnd._cc_alpha,
        beta=bnd._cc_beta,
        post_eps=bnd._post_norm.eps,
        pre_eps=bnd._pre_norm.eps,
        pre_norm_bf16=False,
    )


def _emit(rank, row):
    if rank == 0:
        print(json.dumps(row), flush=True)


def _ar(rank, world, cpu, car):
    from sglang.kernels.ops.communication import tlx

    ws = tlx.all_reduce_workspace(64 * H, cpu)
    for rows in ROWS:
        x = torch.randn(rows, H, device="cuda").bfloat16()
        tin = ws.input(rows, H)
        tin.copy_(x)
        _emit(rank, dict(op="all_reduce", world=world, rows=rows,
                         aiter_us=_graph_us(lambda: car.custom_all_reduce(x), cpu, car.capture),
                         tlx_us=_graph_us(lambda: tlx.all_reduce(tin, ws), cpu)))  # fmt: skip
    ws.close()


def _boundary_op(rank, world, cpu, car):
    from sglang.kernels.ops.communication import tlx

    bnd = _boundary(torch.Generator().manual_seed(3))
    kw = _boundary_kwargs(bnd)
    ws = tlx.all_reduce_workspace(8 * H, cpu)
    for rows in (1, 2, 4, 8):
        x = torch.randn(rows, H, device="cuda").bfloat16()
        stream = torch.randn(rows, H, device="cuda") * 3
        tin = ws.input(rows, H)
        tin.copy_(x)

        def stock():
            return bnd.forward(
                stream, car.custom_all_reduce(x), branch_dtype=torch.bfloat16
            )

        got = tlx.all_reduce_norm_residual_norm(stream, tin, ws, **kw)
        want = stock()
        _emit(rank, dict(op="all_reduce_norm_residual_norm", world=world, rows=rows,
                         stock_us=_graph_us(stock, cpu, car.capture),
                         tlx_us=_graph_us(lambda: tlx.all_reduce_norm_residual_norm(stream, tin, ws, **kw), cpu),
                         max_abs_vs_stock=(got[0].float() - want[0].float()).abs().max().item()))  # fmt: skip
    ws.close()


def _mm_route(rank, world, cpu, car):
    from sglang.kernels.ops.communication import tlx
    from sglang.kernels.ops.moe import router_pooler_topk as rp

    g = torch.Generator(device="cuda").manual_seed(77)
    router = torch.randn(H, EXPERTS, device="cuda", generator=g) * H**-0.5
    pooler = (torch.randn(POOL, H, device="cuda", generator=g) * H**-0.5).bfloat16()
    packed = rp.pack_joint_router_pooler_weight(router, pooler)
    pooler_fp8 = rp.quantize_joint_pooler(packed)
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.1
    norm = (torch.randn(POOL, device="cuda", generator=g) * 0.1 + 1).bfloat16()
    route = dict(pooler_fp8=pooler_fp8, router=packed[POOL:].contiguous(), bias=bias, norm_weight=norm,
                 multiplier=1.0, scale=2.5, eps=1e-6)  # fmt: skip
    bnd = _boundary(torch.Generator().manual_seed(5))
    kw = _boundary_kwargs(bnd)
    ws = tlx.mm_all_reduce_norm_residual_norm_workspace(H, cpu, route=True)
    weight = (torch.randn(H, K_O, device="cuda", generator=g) * 0.03).bfloat16()
    for rows in ROWS:
        x = torch.randn(rows, K_O, device="cuda", generator=g).bfloat16()
        stream = torch.randn(rows, H, device="cuda", generator=g) * 3

        def stock():
            branch = car.custom_all_reduce(torch.nn.functional.linear(x, weight))
            if rows >= rp.FP8_JOINT_MIN_M:
                y, _, _, xq, xs = bnd.forward_fp8(
                    stream, branch, branch_dtype=torch.bfloat16
                )
                return rp.joint_router_pooler_topk_fp8(
                    xq, xs, y, packed, pooler_fp8, bias, norm, 1.0, 2.5, 1e-6
                )
            y, _, _ = bnd.forward(stream, branch, branch_dtype=torch.bfloat16)
            return rp.router_pooler_topk(y, router, pooler, bias, norm, 1.0, 2.5, 1e-6)

        def fused():
            return tlx.mm_all_reduce_norm_residual_norm(
                x, weight, stream, ws, **kw, fp8_out=True, route=route
            )

        got, want = fused(), stock()
        same_ids = (
            (got[6].long().sort(1).values == want[1].long().sort(1).values)
            .float()
            .mean()
            .item()
        )
        _emit(rank, dict(op="mm_all_reduce_norm_residual_norm[route]", world=world, rows=rows,
                         stock_us=_graph_us(stock, cpu, car.capture), tlx_us=_graph_us(fused, cpu),
                         ids_same_vs_stock=same_ids))  # fmt: skip
    ws.close()


def _tpmoe(rank, world, cpu, car):
    import triton.language.extra.tlx as tlx_lang

    if not hasattr(tlx_lang, "local_gather"):
        _emit(rank, dict(op="tpmoe_mxfp4", skipped="needs tlx.local_gather (fbtriton)"))
        return
    if POOL // world != 512:
        _emit(rank, dict(op="tpmoe_mxfp4[boundary]", world=world,
                         skipped="boundary= takes 512 unpooler columns per rank (--world 8)"))  # fmt: skip
        return
    from sglang.kernels.ops.moe import tlx
    from sglang.kernels.ops.moe.tlx_tpmoe_mxfp4 import TpBoundary

    eh, ir = POOL, POOL // world
    g = torch.Generator(device="cuda").manual_seed(11 + rank)
    w13 = torch.randint(
        0,
        256,
        (EXPERTS, 2 * ir, eh // 2),
        generator=g,
        device="cuda",
        dtype=torch.uint8,
    )
    s13 = torch.randint(
        119,
        124,
        (EXPERTS, 2 * ir, eh // 32),
        generator=g,
        device="cuda",
        dtype=torch.uint8,
    )
    w2 = torch.randint(
        0, 256, (EXPERTS, ir, eh // 2), generator=g, device="cuda", dtype=torch.uint8
    )
    s2 = torch.randint(
        119, 124, (EXPERTS, ir, eh // 32), generator=g, device="cuda", dtype=torch.uint8
    )
    weights = tlx.tpmoe_mxfp4_prepare_weights(w13, s13, w2, s2)
    ws = tlx.tpmoe_mxfp4_workspace(eh, cpu, boundary_cols=H)
    unpool = (torch.randn(H, ir, generator=g, device="cuda") * 0.03).bfloat16()
    kw = _boundary_kwargs(_boundary(torch.Generator().manual_seed(9)))
    per_expert = 2 * ir * eh // 2 + 2 * ir * eh // 32 + ir * eh // 2 + ir * eh // 32
    for rows in ROWS:
        gc = torch.Generator().manual_seed(31 + rows)
        x = torch.randn(rows, eh, generator=gc).bfloat16().cuda()
        ids = (
            torch.stack(
                [torch.randperm(EXPERTS, generator=gc)[:TOPK] for _ in range(rows)]
            )
            .int()
            .cuda()
        )
        wts = torch.rand(rows, TOPK, generator=gc).cuda()
        pen = (torch.randn(eh, generator=gc) * 0.1 + 1).bfloat16().cuda()
        stream = torch.randn(rows, H, device="cuda") * 3
        bnd = TpBoundary(unpool, stream, kw["post_weight"], kw["pre_weight"], kw["alpha"], kw["beta"],
                         kw["post_eps"], kw["pre_eps"], False, False)  # fmt: skip

        def fused():
            return tlx.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=1e-6, mids_quant="flydsl",
                                   accumulate="fp32", boundary=bnd, unit_order="count")  # fmt: skip

        touched = ids.unique().numel()
        _emit(rank, dict(op="tpmoe_mxfp4[boundary]", world=world, rows=rows, experts_touched=touched,
                         tlx_us=_graph_us(fused, cpu),
                         weight_bound_us=round((touched * per_expert + H * ir * 2) / HBM_BYTES_PER_US, 2)))  # fmt: skip
    ws.close()


_OPS = {"ar": _ar, "boundary": _boundary_op, "mm_route": _mm_route, "tpmoe": _tpmoe}


def _worker(rank, world, port, ops):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank)
    )
    cpu = dist.new_group(backend="gloo")
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    car = CustomAllreduce(cpu, torch.device("cuda", rank))
    try:
        for name in ops:
            _OPS[name](rank, world, cpu, car)
    finally:
        car.close()
        dist.barrier(cpu)
        dist.destroy_process_group()


def _routing():
    from sglang.kernels.jit.benchmark import marker
    from sglang.kernels.ops.gemm import tlx_router_gemm
    from sglang.kernels.ops.moe.tlx import moe_routing
    from sglang.srt.rocm_muse_spark.fused_muse_spark_routing import (
        FusedMuseSparkRouting,
    )

    g = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn(EXPERTS, H, device="cuda", generator=g) * H**-0.5
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.1
    op = FusedMuseSparkRouting(expert_bias=bias, route_scale=2.5, router_output_multiplier=1.0,
                               router_score_division_eps=1e-15)  # fmt: skip
    for rows in (1, 9, 64, 512, 2048, 8192):
        x = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16, generator=g)

        def stock(x):
            return op.forward(
                None, tlx_router_gemm.router_gemm(x, weight, None), TOPK, True
            )

        def tlx(x):
            if rows <= tlx_router_gemm.GEMV_MAX_TOKENS:
                logits, splits = tlx_router_gemm.router_gemm(x, weight, None), 1
            else:
                logits, splits = tlx_router_gemm.router_gemm_partials(x, weight)
            return moe_routing(
                logits, bias, TOPK, route_scale=2.5, eps=1e-15, splits=splits
            )

        us = {name: round(marker.do_bench(f, input_args=(x,), metrics=(0.5,), disable_log_bandwidth=True).times[0] * 1e6, 2)
              for name, f in (("stock", stock), ("tlx", tlx))}  # fmt: skip
        same = torch.equal(
            stock(x)[1].long().sort(1).values, tlx(x)[1].long().sort(1).values
        )
        print(json.dumps(dict(op="router_gemm+moe_routing", rows=rows, stock_us=us["stock"], tlx_us=us["tlx"],
                              ids_equal=same)), flush=True)  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", default="routing,ar,boundary,mm_route,tpmoe")
    parser.add_argument("--world", type=int, default=8)
    args = parser.parse_args()
    ops = args.ops.split(",")
    print(
        json.dumps(
            {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
        ),
        flush=True,
    )
    if "routing" in ops:
        _routing()
    multi = [o for o in ops if o in _OPS]
    if multi:
        mp.spawn(_worker, args=(args.world, _open_port(), multi), nprocs=args.world)


if __name__ == "__main__":
    main()
