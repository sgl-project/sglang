"""Ascend 950 eager/graph checks and A/B timings for DSV4.1 projections.

Run in the serving environment with DeepGEMM-Ascend installed:
  python test/manual/kernels/test_npu_dsv41_gemm.py --rows 8 32 --iters 100
Add --profile-dir /tmp/dsv41-gemm to capture the replacement kernel names.
"""

import argparse
import json
from contextlib import nullcontext
from types import SimpleNamespace

import torch
from sgl_kernel_npu.operators.matmul import bf16_gemm_nt

from sglang.srt.hardware_backend.npu.dsv4.gemm import (
    prepare_fp8_projection,
    project_index_q,
    project_wq_b,
    quantize_shared_q,
)


def accuracy(actual, reference):
    difference = actual.float() - reference.float()
    relative_rmse = (
        difference.square().mean().sqrt()
        / reference.float().square().mean().sqrt().clamp_min(1e-8)
    ).item()
    assert relative_rmse < 0.005, relative_rmse
    return relative_rmse


def capture(fn):
    # Warm up JIT compilation and allocator state before capture.
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = fn()
    graph.replay()
    torch.npu.synchronize()
    return graph, result


def time_graph(graph, iters):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def check_case(label, rows, n, k, iters, fp8=False):
    x = torch.randn(rows, k, device="npu", dtype=torch.bfloat16) * 0.1
    w = torch.randn(n, k, device="npu", dtype=torch.bfloat16) * 0.1
    if fp8:
        qw, ws = torch.ops.npu.npu_dynamic_mx_quant(w, dst_type=torch.float8_e4m3fn)
        layer = SimpleNamespace(
            weight=qw.T,
            weight_scale_inv=ws.transpose(0, 1),
            input_size=k,
            output_size=n,
            bias=None,
        )
        layer._npu_deepgemm_weight = prepare_fp8_projection(layer)
        assert layer._npu_deepgemm_weight is not None

        def baseline():
            qx, xs = torch.ops.npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            return torch.ops.npu.npu_quant_matmul(
                qx,
                layer.weight,
                scale=layer.weight_scale_inv,
                scale_dtype=torch.float8_e8m0fnu,
                pertoken_scale=xs,
                pertoken_scale_dtype=torch.float8_e8m0fnu,
                output_dtype=torch.bfloat16,
                group_sizes=(1, 1, 32),
            )

        def optimized():
            return project_index_q(layer, x)

        reference = baseline().float()
        if label == "indexer_wq_b":
            attn = SimpleNamespace(wq_b=layer, indexer=SimpleNamespace(wq_b=layer))
            quant = quantize_shared_q(attn, x)
            assert quant is not None
            accuracy(project_wq_b(layer, x, quant), reference)
            accuracy(project_index_q(layer, x[:1], quant), reference[:1])
    else:

        def baseline():
            return torch.matmul(x, w.T).float()

        def optimized():
            return bf16_gemm_nt(x, w)

        reference = x.float() @ w.float().T
    error_eager = accuracy(optimized(), reference)
    old_graph, _ = capture(baseline)
    new_graph, result = capture(optimized)
    error_graph = accuracy(result, reference)
    # Replay with changed inputs to catch captured stale activation buffers.
    x.mul_(0.5)
    expected = optimized().clone()
    new_graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(result, expected)
    print(
        json.dumps(
            {
                "case": label,
                "M": rows,
                "N": n,
                "K": k,
                "eager_relative_rmse": error_eager,
                "graph_relative_rmse": error_graph,
                "cann_graph_us": time_graph(old_graph, iters),
                "deepgemm_graph_us": time_graph(new_graph, iters),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--profile-dir")
    args = parser.parse_args()
    import torch_npu

    torch.npu.set_device(args.device)
    torch.manual_seed(20261211)
    profiler = nullcontext()
    if args.profile_dir:
        profiler = torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                args.profile_dir
            ),
        )
    with torch.inference_mode(), profiler:
        for rows in args.rows:
            for name, n, k, fp8 in (
                ("target_and_draft_lm_head", 129280, 5120, False),
                ("attention_wq_b", 32768, 1280, True),
                ("indexer_wq_b", 4096, 1280, True),
                ("engram_wkv_layers_1_14", 25600, 6144, True),
            ):
                check_case(name, rows, n, k, args.iters, fp8)


if __name__ == "__main__":
    main()
