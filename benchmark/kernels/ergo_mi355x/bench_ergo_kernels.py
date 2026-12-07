"""Microbenchmarks of the Ergo MI355X (gfx950) attention, layer-boundary and GEMM
kernels at one TP4 rank's shapes, each against the path it replaces.

Every arm is captured in one CUDA graph over LAYERS layers, each with its own
weights or KV buffers (so they stream from HBM), and timed over replays; the
lines report us per layer. Multi-rank modes report the slowest rank, median
over repetitions.

  verify    target verify on the global layers (16 Q / 2 KV heads, head dim 128,
            FP8 KV, 7 rows a request): verify_splitkv_fwd (stock on gfx950), the
            grouped kernel of --baseline-verify-mla (e.g. main's verify_mla.py)
            and this tree's verify_shared_kv_fwd
  window    the same on the window layers (512-key window): extend_attention_fwd
            (stock for window layers) and verify_shared_kv_fwd
  prefill   causal extend over a cached FP8 prefix: extend_attention_fwd (stock)
            and extend_attention_prefix_split
  gemm      the QKV [2560, 8192] and O [8192, 2048] projections at verify rows:
            aiter tgemm (stock unquantized path) and splitk_gemm; with
            --large-m, tgemm at the prefill rows of the in-tree bf16 rows
            (run once with SGLANG_AITER_INTREE_GEMM_TUNE=0 for aiter's own rows)
  boundary  4 GPUs: a layer's two boundaries, the attention one (bf16 [T, 8192]
            partial) then the MoE one (fp32 [2T, 8192]): custom all-reduce + norm
            kernel against ErgoBoundary where its dispatch has a plan for T rows
  seqx      4 GPUs: RCCL reduce-scatter + all-gather of [T, 8192] bf16 against
            ErgoSeqExchange on the copy engines, alone and behind compute

usage: python bench_ergo_kernels.py MODE [options]
"""

import argparse
import importlib.util
import json
import math
import os
import statistics

import torch

HQ, HKV, D = 16, 2, 128
HIDDEN = 8192
ROWS = 7  # verify rows a request: DSpark block 6 + the anchor


def graph_us(step, layers, iters=20):
    """us per layer of `step(i)` for i in range(layers), captured in one graph
    (warmed on the capture stream, where aiter caches its scratch buffers)."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(layers):
            step(i)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i in range(layers):
            step(i)
    for _ in range(3):
        graph.replay()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters / layers


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(**line):
    print(json.dumps(line), flush=True)


def exact_attention(q, k_ext, v_ext, k_pre, v_pre, scale, window=-1):
    """FP32 attention of one request's rows: q [R, HQ, D] over its cached prefix
    rows k_pre / v_pre [P, HKV, D] (upcast exactly) and causally over its own
    rows k_ext / v_ext [R, HKV, D]; with a window, row r sees prefix key j only
    if P + r <= j + window (the extend kernel's rule)."""
    rows, n = q.shape[0], k_pre.shape[0]
    k = torch.cat([k_pre.float(), k_ext.float()]).repeat_interleave(HQ // HKV, dim=1)
    v = torch.cat([v_pre.float(), v_ext.float()]).repeat_interleave(HQ // HKV, dim=1)
    row = torch.arange(rows, device=q.device)[:, None]
    key = torch.arange(n + rows, device=q.device)[None, :]
    visible = torch.where(key < n, True, key - n <= row)
    if window > 0:
        visible &= (key >= n) | (n + row <= key + window)
    out = torch.empty(rows, HQ, D, device=q.device)
    for h in range(HQ):
        s = (q[:, h].float() @ k[:, h].t()) * scale
        p = torch.softmax(s.masked_fill(~visible, float("-inf")), dim=-1)
        out[:, h] = p @ v[:, h]
    return out


def rel_l2(got, want):
    return float((got.float() - want).norm() / want.norm())


def attention_inputs(batch, prefix, layers, rows, dtype=torch.float8_e4m3fn, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    total = batch * prefix
    kv_indptr = torch.arange(0, total + 1, prefix, dtype=torch.int32, device="cuda")
    kv_indices = torch.randperm(total, generator=g, device="cuda").to(torch.int64)
    qo_indptr = torch.arange(
        0, (batch + 1) * rows, rows, dtype=torch.int32, device="cuda"
    )
    bufs = [
        tuple(
            torch.randn(total, HKV, D, generator=g, device="cuda").to(dtype)
            for _ in range(2)
        )
        for _ in range(layers)
    ]
    q, k, v = (
        torch.randn(batch * rows, h, D, generator=g, device="cuda").to(torch.bfloat16)
        for h in (HQ, HKV, HKV)
    )
    return q, k, v, bufs, qo_indptr, kv_indptr, kv_indices


def bench_verify(args, window):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd
    from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd

    base = None
    if args.baseline_verify_mla:
        base = load_module(args.baseline_verify_mla, "baseline_verify_mla")
    sw = 511 if window else -1
    scale = 1 / math.sqrt(D)
    for batch in args.batches:
        prefix = 512 if window else args.prefix
        q, k, v, bufs, qo, kvp, kvi = attention_inputs(batch, prefix, args.layers, ROWS)
        outs = [torch.empty_like(q) for _ in bufs]
        common = (qo, kvp, kvi, None, True, None, ROWS, 1.0, 1.0, scale)

        def arm(fn, **kw):
            def step(i):
                ok = fn(
                    q, k, v, outs[i], *bufs[i], *common, sliding_window_size=sw, **kw
                )
                if ok is False:
                    raise RuntimeError("declined the shape")

            return step

        arms = {}
        if window:
            arms["stock_extend"] = lambda i: extend_attention_fwd(
                q, k, v, outs[i], *bufs[i], *common, sliding_window_size=sw
            )
            if base is not None:
                arms["baseline_shared"] = arm(
                    base.verify_shared_kv_fwd, max_bs=batch, allow_sliding_window=True
                )
            arms["ergo_shared"] = arm(
                verify_shared_kv_fwd, max_bs=batch, allow_causal_window=True
            )
        else:
            arms["stock_splitkv"] = arm(verify_splitkv_fwd, max_bs=batch)
            if base is not None:
                arms["baseline_shared"] = arm(base.verify_shared_kv_fwd, max_bs=batch)
            arms["ergo_shared"] = arm(verify_shared_kv_fwd, max_bs=batch)
        line = dict(
            mode="window" if window else "verify", requests=batch, prefix=prefix
        )
        results = {}
        for name, step in arms.items():
            try:
                line[name + "_us"] = round(graph_us(step, len(bufs)), 2)
                results[name] = torch.stack(outs).float()
            except Exception as err:  # noqa: BLE001 - report and keep going
                line[name + "_us"] = repr(err)[:120]
        if batch <= args.reference_max_requests:  # layer 0 against FP32 attention
            kb, vb = bufs[0]
            ref = torch.cat([
                exact_attention(q[b * ROWS:(b + 1) * ROWS], k[b * ROWS:(b + 1) * ROWS],
                                v[b * ROWS:(b + 1) * ROWS], kb[kvi[kvp[b]:kvp[b + 1]]],
                                vb[kvi[kvp[b]:kvp[b + 1]]], scale, sw)
                for b in range(batch)
            ])  # fmt: skip
            for name, out in results.items():
                line[name + "_rel_l2_vs_fp32"] = rel_l2(out[0], ref)
        emit(**line)
        torch.cuda.empty_cache()


def bench_prefill(args):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.prefix_split_flash_attention import (
        _Plan,
        extend_attention_prefix_split,
    )

    scale = 1 / math.sqrt(D)
    for case in args.cases:
        prefix, new = (int(x) for x in case.split(":"))
        g = torch.Generator(device="cuda").manual_seed(1)
        pool = prefix + 64
        bufs = [
            tuple(
                (torch.randn(pool, HKV, D, generator=g, device="cuda") * 0.5).to(
                    torch.float8_e4m3fn
                )
                for _ in range(2)
            )
            for _ in range(args.prefill_layers)
        ]
        q = torch.randn(new, HQ, D, generator=g, device="cuda").to(torch.bfloat16)
        k, v = (
            (torch.randn(new, HKV, D, generator=g, device="cuda") * 0.5).to(
                torch.bfloat16
            )
            for _ in range(2)
        )
        kvi = torch.randperm(pool, generator=g, device="cuda")[:prefix].to(torch.int64)
        qo = torch.tensor([0, new], dtype=torch.int32, device="cuda")
        kvp = torch.tensor([0, prefix], dtype=torch.int32, device="cuda")
        plan = _Plan([prefix], [new], "cuda")
        outs = [torch.empty_like(q) for _ in bufs]

        def stock(i):
            extend_attention_fwd(
                q, k, v, outs[i], *bufs[i], qo, kvp, kvi, None, True, None, new,
                1.0, 1.0, scale, extend_seq_lens_cpu=[new],
            )  # fmt: skip

        def ergo(i):
            extend_attention_prefix_split(
                q, k, v, outs[i], *bufs[i], kvi, plan, 1.0, 1.0, scale
            )

        line = dict(mode="prefill", prefix=prefix, new_tokens=new)
        exact = None
        if new <= args.reference_max_new:  # layer 0 against FP32 attention
            kb, vb = bufs[0]
            exact = exact_attention(q, k, v, kb[kvi], vb[kvi], scale)
        for name, step in (("stock_extend", stock), ("ergo_prefix_split", ergo)):
            line[name + "_us"] = round(graph_us(step, len(bufs), 5), 1)
            if exact is not None:
                line[name + "_rel_l2_vs_fp32"] = rel_l2(outs[0], exact)
        emit(**line)
        torch.cuda.empty_cache()


def bench_gemm(args):
    from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

    report = install_aiter_tuned_tables()  # before aiter's first GEMM config lookup
    from aiter.tuned_gemm import tgemm

    from sglang.kernels.ops.gemm.splitk_bf16_gemm import (
        splitk_gemm,
        splitk_gemm_applies,
    )

    emit(mode="gemm", aiter_intree_tables=report)
    shapes = (
        [(2560, 8192), (8192, 2048)]
        if not args.large_m
        else [(8192, 8192), (8192, 2048)]
    )
    rows = args.gemm_rows if not args.large_m else [512, 1024, 2048]
    g = torch.Generator(device="cuda").manual_seed(2)
    for n, k in shapes:
        ws = [
            (torch.randn(n, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
            for _ in range(args.layers)
        ]
        for m in rows:
            if args.large_m and (n, k, m) not in (
                (8192, 8192, 512),
                (8192, 8192, 1024),
                (8192, 2048, 1024),
                (8192, 2048, 2048),
            ):
                continue  # fmt: skip
            x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
            outs = [torch.empty(m, n, dtype=torch.bfloat16, device="cuda") for _ in ws]
            line = dict(mode="gemm", n=n, k=k, m=m)

            def stock(i):
                outs[i].copy_(tgemm.mm(x, ws[i]))

            line["stock_tgemm_us"] = round(graph_us(stock, len(ws)), 2)
            ref = torch.stack(outs).float()
            if not args.large_m and splitk_gemm_applies(x, ws[0]):
                line["ergo_splitk_us"] = round(
                    graph_us(lambda i: splitk_gemm(x, ws[i], outs[i]), len(ws)), 2
                )
                got = torch.stack(outs).float()
                line["ergo_rel_l2_vs_stock"] = float((got - ref).norm() / ref.norm())
                again = torch.stack([splitk_gemm(x, w) for w in ws]).float()
                line["ergo_bitwise_rerun"] = bool(torch.equal(again, got))
            emit(**line)


# ---- 4-GPU modes -------------------------------------------------------------


def init_tp4(rank, port):
    import torch.distributed as dist

    from sglang.srt.distributed import init_distributed_environment
    from sglang.srt.distributed.parallel_state import initialize_model_parallel
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from sglang.test.test_utils import publish_build_topology

    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=4, rank=rank, local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}", backend="nccl",
    )  # fmt: skip
    publish_build_topology(tp_size=4, ep_size=4, world_rank=rank)
    initialize_model_parallel()
    set_global_server_args_for_scheduler(
        ServerArgs(model_path="dummy", tp_size=4, ep_size=4)
    )
    return dist


def slowest_median(dist, samples):
    t = torch.tensor(samples, device="cuda")
    ranks = [torch.empty_like(t) for _ in range(4)]
    dist.all_gather(ranks, t)
    return statistics.median(torch.stack(ranks).max(0).values.tolist())


def boundary_worker(rank, args):
    dist = init_tp4(rank, args.port)
    from sglang.kernels.ops.communication.ergo_boundary import (
        ATTENTION,
        MOE,
        ErgoBoundary,
        plan_for,
    )
    from sglang.kernels.ops.layernorm.ergo_norm_residual import (
        ergo_moe_out_norm_residual_norm,
        ergo_norm_residual_norm,
    )
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce as all_reduce,
    )
    from sglang.srt.distributed.parallel_state import get_tp_group, graph_capture

    dev = torch.device("cuda", rank)
    boundary = ErgoBoundary(
        get_tp_group().cpu_group, rank, dev, max_rows=max(args.rows)
    )
    g = torch.Generator(device=dev).manual_seed(7)
    w = [1 + 0.1 * torch.randn(HIDDEN, generator=g, device=dev) for _ in range(3)]
    c = [0.5 + 0.1 * torch.randn(HIDDEN, generator=g, device=dev) for _ in range(2)]
    norms = dict(branch_norm_weight=w[1], branch_coefficient=c[0],
                 residual_coefficient=c[1], next_norm_weight=w[2], eps=1e-6)  # fmt: skip
    for t in args.rows:
        plans = {kind: plan_for(kind, t) for kind in (ATTENTION, MOE)}
        gp = torch.Generator(device=dev).manual_seed(
            100 * t + rank
        )  # partials differ by rank
        src = {
            ATTENTION: (torch.randn(t, HIDDEN, generator=gp, device=dev) * 0.3).to(
                torch.bfloat16
            ),
            MOE: torch.randn(2 * t, HIDDEN, generator=gp, device=dev) * 0.3,
        }
        stock_in = {kind: torch.empty_like(x) for kind, x in src.items()}
        residual = torch.randn(t, HIDDEN, generator=g, device=dev) * 4
        q = -(-t // 4)
        owned = torch.zeros(q, HIDDEN, device=dev)
        first = min(rank * q, t)
        owned[: max(0, min(q, t - first))] = residual[first : first + q]

        def pair(kind):
            stock_in[kind].copy_(src[kind])
            summed = all_reduce(stock_in[kind])
            if kind == ATTENTION:
                return ergo_norm_residual_norm(summed, residual, **norms)
            return ergo_moe_out_norm_residual_norm(
                summed[:t], summed[t:], residual, shared_norm_weight=w[0],
                compute_dtype=torch.bfloat16, **norms,
            )  # fmt: skip

        def launch(kind, slot):
            plan = plans[kind]
            res = owned if plan.sharded else residual
            if kind == ATTENTION:
                boundary.attention_partial(t).copy_(src[kind])
                return boundary.attention(t, res, slot=slot, plan=plan, **norms)
            boundary.moe_partial(t).copy_(src[kind])
            return boundary.moe(
                t, res, slot=slot, plan=plan, shared_norm_weight=w[0], **norms
            )

        def stock(i):
            pair(ATTENTION)
            pair(MOE)

        def fused(i):
            if i == 0:
                boundary.begin_step()
            for kind in (ATTENTION, MOE):
                launch(kind, 2 * i + kind) if plans[kind] else pair(kind)

        line = dict(mode="boundary", rows=t,
                    attention_plan=repr(plans[ATTENTION]), moe_plan=repr(plans[MOE]))  # fmt: skip
        for arm, step in (("stock_allreduce_norm", stock), ("ergo_boundary", fused)):
            with graph_capture() as ctx:
                for i in range(args.calls):
                    step(i)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=ctx.stream):
                    for i in range(args.calls):
                        step(i)
            graph.replay()
            samples = []
            for _ in range(args.reps):
                torch.cuda.synchronize()
                dist.barrier()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                torch.cuda.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / args.calls)
            line[arm + "_us_per_layer"] = round(slowest_median(dist, samples), 2)
        if rank == 0:
            emit(**line)
    dist.barrier()


def seqx_worker(rank, args):
    import types

    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(args.port))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=4, device_id=dev)
    cpu = dist.new_group(backend="gloo")
    from sglang.kernels.ops.communication.ergo_seq_exchange import ErgoSeqExchange

    group = types.SimpleNamespace(world_size=4, rank_in_group=rank, cpu_group=cpu)
    ex = ErgoSeqExchange(group, max(args.tokens), HIDDEN)
    w = torch.randn(HIDDEN, HIDDEN, device=dev).to(torch.bfloat16) * 0.01

    def timed(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(args.reps):
            dist.barrier(group=cpu)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) * 1000)
        return round(slowest_median(dist, samples), 1)

    for t in args.tokens:
        q = t // 4
        part = torch.randn(t, HIDDEN, device=dev).to(torch.bfloat16)
        rs_out = torch.empty(q, HIDDEN, device=dev, dtype=torch.bfloat16)
        ag_out = torch.empty(t, HIDDEN, device=dev, dtype=torch.bfloat16)
        xb = torch.randn(t, HIDDEN, device=dev).to(torch.bfloat16)
        ob = torch.empty_like(xb)

        def compute():  # a layer segment of the other micro-batch: one [t, 8192]^2 GEMM
            torch.matmul(xb, w, out=ob)

        def stock_pair():
            dist.reduce_scatter_tensor(rs_out, part)
            dist.all_gather_into_tensor(ag_out, rs_out)

        def ergo_pair():
            rows = ex.wait_reduce_scatter(ex.issue_reduce_scatter(part))
            ex.gather_rows(q).copy_(rows)
            ex.wait_all_gather(ex.issue_all_gather(ex.gather_rows(q)))

        def stock_serial():
            dist.reduce_scatter_tensor(rs_out, part)
            compute()
            dist.all_gather_into_tensor(ag_out, rs_out)
            compute()

        def ergo_overlap():
            pending = ex.issue_reduce_scatter(part)
            compute()
            rows = ex.wait_reduce_scatter(pending)
            ex.gather_rows(q).copy_(rows)
            pending = ex.issue_all_gather(ex.gather_rows(q))
            compute()
            ex.wait_all_gather(pending)

        line = dict(mode="seqx", tokens=t, compute_us=timed(compute))
        for name, fn in (("stock_rccl_pair", stock_pair), ("ergo_sdma_pair", ergo_pair),
                         ("stock_serial_with_compute", stock_serial),
                         ("ergo_overlapped_with_compute", ergo_overlap)):  # fmt: skip
            line[name + "_us"] = timed(fn)
        if rank == 0:
            emit(**line)
    dist.barrier(group=cpu)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "mode", choices=["verify", "window", "prefill", "gemm", "boundary", "seqx"]
    )
    ints = lambda s: [int(x) for x in s.split(",")]  # noqa: E731
    p.add_argument(
        "--batches", type=ints, default=[1, 8, 32, 64], help="verify requests"
    )
    p.add_argument(
        "--prefix", type=int, default=80000, help="verify prefix keys a request"
    )
    p.add_argument("--layers", type=int, default=16)
    p.add_argument(
        "--baseline-verify-mla", help="a verify_mla.py to time as baseline_shared"
    )
    p.add_argument("--cases", default="0:8192,32768:2048,32768:8192,98304:2048",
                   help="prefill PREFIX:NEW_TOKENS cases")  # fmt: skip
    p.add_argument("--prefill-layers", type=int, default=4)
    p.add_argument(
        "--reference-max-requests",
        type=int,
        default=8,
        help="verify / window: FP32 reference of layer 0 up to this many requests",
    )
    p.add_argument(
        "--reference-max-new",
        type=int,
        default=2048,
        help="prefill: FP32 reference of layer 0 up to this many new tokens",
    )
    p.add_argument(
        "--gemm-rows", type=ints, default=[7, 14, 28, 42, 56, 105, 168, 238, 280]
    )
    p.add_argument("--large-m", action="store_true")
    p.add_argument(
        "--rows", type=ints, default=[7, 42, 56, 168, 336, 448], help="boundary rows"
    )
    p.add_argument("--calls", type=int, default=32, help="boundary layers a graph")
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--tokens", type=ints, default=[2048, 4096, 8192], help="seqx rows")
    p.add_argument("--port", type=int, default=29741)
    args = p.parse_args()
    args.cases = args.cases.split(",")
    emit(device=torch.cuda.get_device_name(0), args=vars(args))
    if args.mode in ("verify", "window"):
        bench_verify(args, window=args.mode == "window")
    elif args.mode == "prefill":
        bench_prefill(args)
    elif args.mode == "gemm":
        bench_gemm(args)
    else:
        import torch.multiprocessing as mp

        worker = boundary_worker if args.mode == "boundary" else seqx_worker
        mp.spawn(worker, args=(args,), nprocs=4, join=True)


if __name__ == "__main__":
    main()
