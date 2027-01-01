"""Calibrate prefill_graph_buckets.py: Muse Spark breakable prefill graph buckets on MI355X (one GPU, random weights).

A captured bucket B serves every real token count M in (previous bucket, B]. Replay runs the M-dependent kernel
choices of B, so it equals eager only where each op returns, for the first M rows, bitwise what it returns for M
rows alone. This checks the M-dependent single-GPU ops of a Muse Spark layer at this TP's shapes (dense GEMM dispatch
incl. aiter tgemm / hipBLASLt / small-M Triton, the router front: shared / joint router-pooler at <= 128 rows,
router logits + routing + pooler above), plus the aiter all-reduce kernel class by message size (analytic), and
adds buckets until every M <= cap maps to an equivalent bucket (eager M rows against a graph captured at the bucket).
This is a first cut: the server can choose other GEMM solutions than this process for some widths, so check every
M end to end (replay against eager prefill) and add the buckets that check asks for.
Usage: python -m sglang.srt.rocm_muse_spark.calibrate_prefill_graph_buckets <tp: 4|8> <cap> [base buckets csv]
"""

import json
import os
import sys
import types

import torch

if __name__ == "__main__":
    os.environ.setdefault("SGLANG_USE_AITER", "1")
    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
        rowmajor_gemm,
        rowmajor_gemm_applies,
    )
    from sglang.kernels.ops.gemm.router_gemm_fp32 import (
        router_gemm_tuned,
        router_gemv_fp32,
        router_gemv_fp32_supported,
    )
    from sglang.kernels.ops.moe.router_pooler_topk import (
        joint_router_pooler_applies,
        pack_joint_router_pooler_weight,
    )
    from sglang.srt.arg_groups.cuda_graph_hook import (
        generate_prefill_cuda_graph_batch_sizes,
    )
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.rocm_muse_spark import router_pooler
    from sglang.srt.rocm_muse_spark.fused_muse_spark_routing import (
        FusedMuseSparkRouting,
    )

    tp = int(sys.argv[1])
    cap = int(sys.argv[2])
    EAGER_REF = (
        os.environ.get("CALIB_EAGER_BUCKET") == "1"
    )  # 1: compare against eager B rows instead of a graph replay
    base = (
        [int(v) for v in sys.argv[3].split(",")]
        if len(sys.argv) > 3
        else generate_prefill_cuda_graph_batch_sizes(cap)
    )
    dev = "cuda"
    torch.manual_seed(0)
    unquant.register_gfx950_unquantized_gemm_shapes(
        tiled_weights=((8192, 1024), (7168, 8192), (8192, 3584)),
        rowmajor_weights=((8192, 2048), (8192, 1024)),
        fp8_weights=(),
        triton_a16w16=((24, 7168, 8192), (24, 8192, 3584)),
    )
    method = unquant.UnquantizedLinearMethod()

    def make_linear(n, k, rowmajor=False, weight=None):
        layer = torch.nn.Module()
        w = (
            weight
            if weight is not None
            else (torch.randn(n, k, device=dev) * 0.02).bfloat16()
        )
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        if rowmajor:
            layer.small_m_rowmajor = True
        method.process_weights_after_loading(layer)
        return layer

    qkv_n, o_k = (2304, 1024) if tp == 8 else (4608, 2048)
    qkv = make_linear(qkv_n, 8192)
    oproj = make_linear(8192, o_k, rowmajor=True)
    unpool = make_linear(8192, 4096)
    router_w = (torch.randn(8192, 256, device=dev) * 0.01).float().contiguous()
    pooler_w = (torch.randn(4096, 8192, device=dev) * 0.02).bfloat16()
    packed = pack_joint_router_pooler_weight(router_w, pooler_w)
    pooler = make_linear(4096, 8192, weight=packed[:4096])
    expert_bias = (torch.randn(256, device=dev) * 0.01).float()
    norm_w = (torch.rand(4096, device=dev) + 0.5).bfloat16()
    moe = types.SimpleNamespace(
        pre_expert_norm=types.SimpleNamespace(
            _get_effective_weight=lambda: norm_w, eps=1e-5
        ),
        router_pooler_packed_weight=packed,
        pre_expert_proj=pooler,
        layer_idx=0,
        expert_bias=expert_bias,
        router_multiplier=1.0,
        route_scale=1.0,
        router=types.SimpleNamespace(weight=router_w),
    )
    routing = FusedMuseSparkRouting(
        expert_bias=expert_bias,
        route_scale=1.0,
        router_output_multiplier=1.0,
        router_score_division_eps=1e-20,
    )

    def dense(
        x, layer
    ):  # rocm_muse_spark.model._dense_linear below the FP8 prefill widths (no muse tuned table)
        if rowmajor_gemm_applies(x, layer.weight):
            return rowmajor_gemm(x, layer.weight)
        return method.apply(layer, x)

    def router_logits(x):  # MuseSpark1xMoE._router_logits (TLX off, router in FP32)
        if router_gemv_fp32_supported(x, router_w):
            return router_gemv_fp32(x, router_w)
        r = router_gemm_tuned(x, router_w)
        return r if r is not None else torch.mm(x.float(), router_w)

    def front(x):  # MuseSpark1xMoE.route
        m = x.shape[0]
        if 0 < m <= max(64, router_pooler.JOINT_MAX_ROWS) and (
            m <= 64 or joint_router_pooler_applies(x, packed)
        ):
            s, i, e, _ = router_pooler.route_with_shared_pooler(moe, x)
            return (s, i, e)
        logits = router_logits(x)
        s, i = routing.forward(None, logits, 8, True)
        return (logits, s, i, dense(x, pooler))

    def ar_attn(
        m,
    ):  # aiter custom AR kernel class of the [m, 8192] bf16 attention output
        # 1-stage and 2-stage both sum the ranks in order 0..n-1 (bitwise equal); the LL / LL128 kernels are kept apart
        numel = 8192 * m
        if tp == 8:
            return "ll" if numel <= 4 * 8192 else "fixed"
        if numel <= 4 * 7168:
            return "ll"
        if numel <= 4 * 8192:
            return "ll128"
        return "fixed"

    def ar_moe(
        m,
    ):  # MoE output all-reduce: the fused finalize-AR (rank-order sum) or the aiter AR of [m, 4096]
        if tp == 8:
            if m <= 512 and m % 8 == 0 and (m < 16 or m >= 128):
                return "fixed"
            return "ll" if 4096 * m <= 4 * 8192 else "fixed"
        return "fixed"  # TP4 column-split finalize-AR (M <= 1024) and the aiter 2-stage above: rank order 0..3

    X = torch.randn(cap + 8, 8192, device=dev).bfloat16()
    XO = torch.randn(cap + 8, o_k, device=dev).bfloat16()
    XU = torch.randn(cap + 8, 4096, device=dev).bfloat16()
    ops = {
        "qkv": lambda m: (method.apply(qkv, X[:m]),),
        "o_proj": lambda m: (method.apply(oproj, XO[:m]),),
        "unpool": lambda m: (dense(XU[:m], unpool),),
        "front": lambda m: front(X[:m]),
    }
    cache = {}

    def out(name, m):  # eager, as an eager prefill of m rows runs it
        key = (name, m)
        if key not in cache:
            cache[key] = tuple(t.clone() for t in ops[name](m))
        return cache[key]

    gcache = {}

    def out_graph(
        name, b
    ):  # replayed from a graph captured at b rows, as a prefill graph bucket runs it
        key = (name, b)
        if key not in gcache:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                ops[name](b)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                res = ops[name](b)
            g.replay()
            torch.cuda.synchronize()
            gcache[key] = tuple(t.clone() for t in res)
            del g, res
        return gcache[key]

    def same(name, m, b):
        a, p = out(name, m), (out(name, b) if EAGER_REF else out_graph(name, b))
        return len(a) == len(p) and all(
            u.shape[1:] == v.shape[1:] and torch.equal(u, v[:m]) for u, v in zip(a, p)
        )

    def diff_ops(m, b):
        bad = [n for n in ops if not same(n, m, b)]
        if ar_attn(m) != ar_attn(b):
            bad.append("ar_attn")
        if ar_moe(m) != ar_moe(b):
            bad.append("ar_moe")
        return bad

    def bucket_of(m, bs):
        return min(b for b in bs if b >= m)

    base = sorted(set(b for b in base if b <= cap) | {cap})
    # diagnostics on the base list
    stats = {}
    for m in range(1, cap + 1):
        b = bucket_of(m, base)
        if b != m:
            for n in diff_ops(m, b):
                stats.setdefault(n, []).append(m)

    def ranges(ms):
        r = []
        for m in ms:
            if r and r[-1][1] == m - 1:
                r[-1][1] = m
            else:
                r.append([m, m])
        return [tuple(x) for x in r]

    for n, ms in stats.items():
        print(f"base list: {n}: {len(ms)} M differ: {ranges(ms)}", flush=True)

    final = set(base)
    for m in range(cap, 0, -1):
        b = bucket_of(m, final)
        if b != m and diff_ops(m, b):
            final.add(m)
    final = sorted(final)
    # verify
    assert all(not diff_ops(m, bucket_of(m, final)) for m in range(1, cap + 1))
    print(
        f"TP{tp} cap {cap}: base {len(base)} buckets -> {len(final)} buckets (+{len(final) - len(base)})"
    )
    print("FINAL", json.dumps(final))
    print(
        "Check replay against eager prefill over every M before pasting into prefill_graph_buckets._BUCKETS[%d]."
        % tp
    )
