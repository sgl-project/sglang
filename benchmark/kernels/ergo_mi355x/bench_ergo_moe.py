"""Microbenchmark of Ergo's MXFP4 ReLU2 experts on MI355X (gfx950) at one EP4
rank's shapes: hidden 8192, expert intermediate 4096, 256 experts (64 on this
rank), top-8, random routes over all 256 experts.

One provider a process, so each runs on the tree it belongs to:

  --provider ergo    this tree's kernels: up to 512 rows the FlyDSL decode
                     experts (fused_experts_mxfp4_w4a16: sort + both projections,
                     [T, 8, H] route rows); above, the large-M module's
                     BF16-activation Triton experts (W4A16, the default) and,
                     with SGLANG_ERGO_MOE_W4A8, its MXFP8-activation FlyDSL
                     experts (W4A8), rows of this rank's routes
  --provider aiter   the AITER MXFP4 ReLU2 runner on the SGLang tree on the path
                     (AiterRunnerCore with the A16W4 shuffled weights, the
                     expert mask and one top-1 row a route, as
                     Mxfp4MoEMethod.apply runs non-gated experts on AITER)
  --mode front       the decode routing front (router GEMM, top-k, local ids
                     and sort in one launch) against the BF16 router GEMM,
                     moe_fused_gate and moe_align_block_size

Each case is captured in one CUDA graph over --layers layers, each with its own
expert weights, and timed over replays (us per layer). --dump DIR saves the
route rows of a few cases (ergo) and --compare DIR reports the relative L2 of
this provider's rows of this rank's routes against them.

usage: python bench_ergo_moe.py --provider ergo|aiter [--mode experts|front]
"""

import argparse
import json
import os

import torch

HIDDEN, INTER, EXPERTS, LOCAL, TOP_K = 8192, 4096, 256, 64, 8
DUMP_ROWS = (7, 56, 448, 2048)


def emit(**line):
    print(json.dumps(line), flush=True)


def graph_us(step, layers, iters):
    # warmed on the capture stream, where aiter caches its scratch buffers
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
    for _ in range(2):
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


def random_experts(layers, seed=0):
    """Per layer: packed E2M1 w1 [64, I, H/2], w2 [64, H, I/2] and UE8M0 scales
    2^-8..2^-6 (route rows of RMS ~1 to ~3)."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mxfp4(n, k):
        packed = torch.randint(0, 256, (LOCAL, n, k // 2), generator=g, device="cuda",
                               dtype=torch.int16).to(torch.uint8)  # fmt: skip
        scale = torch.randint(119, 122, (LOCAL, n, k // 32), generator=g, device="cuda",
                              dtype=torch.int16).to(torch.uint8)  # fmt: skip
        return packed, scale

    return [(*mxfp4(INTER, HIDDEN), *mxfp4(HIDDEN, INTER)) for _ in range(layers)]


def routes(rows, seed):
    """x [T, H] bf16, global expert ids [T, 8] (distinct a row) and weights."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack(
        [torch.randperm(EXPERTS, generator=g)[:TOP_K] for _ in range(rows)]
    )
    x = torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16)
    weights = torch.rand(rows, TOP_K, generator=g)
    return x.cuda(), ids.to(torch.int32).cuda(), weights.cuda()


def ergo_provider(args, layers):
    from sglang.kernels.ops.moe import mxfp4_w4a16_moe_large_m_rocm as large_m
    from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import (
        M_SPLIT,
        fused_experts_mxfp4_w4a16,
    )
    from sglang.srt.environ import envs

    for w1, s1, w2, s2 in layers:
        for w4a8 in (False, True):
            with envs.SGLANG_ERGO_MOE_W4A8.override(w4a8):
                large_m.build(w1, w2, s1, s2, top_k=TOP_K)
    for rows in args.rows:
        x, ids, weights = routes(rows, rows)
        remote = (ids < 0) | (ids >= LOCAL)  # rank 0 holds experts 0..63
        arms = {}
        if rows <= M_SPLIT:

            def decode(i):
                w1, s1, w2, s2 = layers[i]
                return fused_experts_mxfp4_w4a16(
                    x, w1, w2, s1, s2, weights, ids, activation="relu2", is_gated=False,
                    no_combine=True,
                )  # fmt: skip

            arms["ergo_w4a16_decode"] = decode
        else:
            local = ids.masked_fill(remote, LOCAL)

            def large(i, w4a8):
                w1, s1, w2, s2 = layers[i]
                with envs.SGLANG_ERGO_MOE_W4A8.override(w4a8):
                    return large_m.fused_experts_mxfp4_w4a16_large_m(
                        x, w1, w2, s1, s2, local
                    )

            arms["ergo_w4a16_large_m"] = lambda i: large(i, False)
            arms["ergo_w4a8_large_m"] = lambda i: large(i, True)
        line = dict(provider="ergo", rows=rows)
        for name, fn in arms.items():
            line[name + "_us"] = round(graph_us(fn, len(layers), args.iters), 1)
            if args.dump and rows in DUMP_ROWS:
                out = fn(0)
                if isinstance(
                    out, tuple
                ):  # rows of this rank's routes, and each route's row
                    rows_, index = out
                    out = rows_[index.clamp_min(0)].masked_fill(
                        (index < 0).unsqueeze(-1), 0
                    )
                torch.save(out.view(rows, TOP_K, HIDDEN).cpu(),
                           os.path.join(args.dump, f"{name}_{rows}.pt"))  # fmt: skip
        emit(**line)


def aiter_provider(args, layers):
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    from sglang.srt.layers.moe.moe_runner.aiter import (
        AiterMoeQuantInfo,
        AiterQuantType,
        AiterRunnerCore,
        AiterRunnerInput,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    config = MoeRunnerConfig(
        num_experts=EXPERTS, num_local_experts=LOCAL, hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER, top_k=TOP_K, params_dtype=torch.bfloat16,
        activation="relu2", is_gated=False, inplace=False, no_combine=False,
    )  # fmt: skip
    core = AiterRunnerCore(config)
    mask = torch.zeros(EXPERTS, dtype=torch.int32, device="cuda")
    mask[:LOCAL] = 1  # rank 0 of EP4
    fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    infos = []
    for w1, s1, w2, s2 in layers:
        w13, w2_ = (shuffle_weight_a16w4(w, 16, False) for w in (w1, w2))
        s13, s2_ = (
            shuffle_scale_a16w4(s.view(-1, s.shape[-1]), LOCAL, False) for s in (s1, s2)
        )
        if fp4 is not None:
            w13, w2_ = w13.view(fp4), w2_.view(fp4)
        w13.is_shuffled = w2_.is_shuffled = True
        infos.append(AiterMoeQuantInfo(
            w13_weight=w13, w2_weight=w2_, quant_type=AiterQuantType.PER_1X32,
            w13_scale=s13, w2_scale=s2_, expert_mask=mask,
        ))  # fmt: skip
    for rows in args.rows:
        x, ids, _ = routes(rows, rows)
        ones = torch.ones(rows * TOP_K, 1, dtype=torch.float32, device="cuda")

        def run(i):
            runner_input = AiterRunnerInput(
                hidden_states=x.repeat_interleave(TOP_K, dim=0), topk_ids=ids.reshape(-1, 1),
                topk_weights=ones, quant_type=AiterQuantType.PER_1X32,
            )  # fmt: skip
            out = core.run(runner_input, infos[i], {}).hidden_states
            return out[..., :HIDDEN].view(rows, TOP_K, HIDDEN)

        line = dict(provider="aiter", rows=rows)
        try:
            line["aiter_runner_us"] = round(graph_us(run, len(layers), args.iters), 1)
        except Exception as err:  # noqa: BLE001 - report and keep going
            line["aiter_runner_us"] = repr(err)[:300]
            emit(**line)
            continue
        if args.compare:
            got = run(0).float().cpu()
            local = (ids.cpu() < LOCAL).unsqueeze(-1)
            for path in sorted(os.listdir(args.compare)):
                if path.endswith(f"_{rows}.pt"):
                    ref = torch.load(os.path.join(args.compare, path)).float()
                    diff = (got - ref) * local
                    line["rel_l2_vs_" + path[:-3]] = float(
                        diff.norm() / (ref * local).norm()
                    )
        emit(**line)


def front_mode(args):
    import torch.nn.functional as F

    from sglang.kernels.ops.moe.ergo_decode_front_gfx950 import (
        COUNTER_WORDS,
        ergo_decode_front,
    )
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    g = torch.Generator(device="cuda").manual_seed(3)
    gates = [(torch.randn(EXPERTS, HIDDEN, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
             for _ in range(args.layers)]  # fmt: skip
    bias = torch.randn(EXPERTS, generator=g, device="cuda") * 0.05
    counter = torch.zeros(COUNTER_WORDS, dtype=torch.int32, device="cuda")
    for rows in args.rows:
        if rows > 448:
            continue
        x = torch.randn(rows, HIDDEN, generator=g, device="cuda").to(torch.bfloat16)

        def stock(i):
            logits = F.linear(x, gates[i]).float()
            w, ids = moe_fused_gate(
                logits, bias, topk=TOP_K, scoring_func="sigmoid", renormalize=True,
                routed_scaling_factor=2.83, apply_routed_scaling_factor_on_output=True,
                local_experts=(0, LOCAL),
            )  # fmt: skip
            return moe_align_block_size(ids.masked_fill(ids == LOCAL, -1), 16, LOCAL)

        def front(i):
            return ergo_decode_front(
                x, gates[i], bias, counter, top_k=TOP_K, first_local=0, num_local=LOCAL,
                routed_scaling_factor=2.83,
            )  # fmt: skip

        emit(mode="front", rows=rows,
             stock_router_gate_sort_us=round(graph_us(stock, args.layers, args.iters), 1),
             ergo_front_us=round(graph_us(front, args.layers, args.iters), 1))  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--provider", choices=["ergo", "aiter"], default="ergo")
    p.add_argument("--mode", choices=["experts", "front"], default="experts")
    p.add_argument("--rows", default="7,14,28,56,112,168,224,336,448,2048,4096,8192",
                   type=lambda s: [int(x) for x in s.split(",")])  # fmt: skip
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--dump")
    p.add_argument("--compare")
    args = p.parse_args()
    emit(device=torch.cuda.get_device_name(0), args=vars(args))
    if args.mode == "front":
        front_mode(args)
        return
    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
    layers = random_experts(args.layers)
    (ergo_provider if args.provider == "ergo" else aiter_provider)(args, layers)


if __name__ == "__main__":
    main()
