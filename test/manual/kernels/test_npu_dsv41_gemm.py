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

from sglang.kernels.ops.gemm.npu_deep_gemm import npu_bf16_gemm
from sglang.srt.hardware_backend.npu.dsv4.gemm import (
    apply_fp8_projection,
    prepare_fp8_projection,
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
        layer = SimpleNamespace(weight=qw.T, weight_scale_inv=ws.transpose(0, 1))
        layer._npu_deepgemm_weight = prepare_fp8_projection(
            layer, input_size=k, output_size=n
        )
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
            return apply_fp8_projection(layer, x)[0]

        reference = baseline().float()
    else:

        def baseline():
            return torch.matmul(x, w.T).float()

        def optimized():
            return npu_bf16_gemm(x, w)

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


def check_model_entrypoints():
    from sglang.srt.layers.engram import Engram
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.models.deepseek_v4 import MqaAttentionBase
    from sglang.srt.models.deepseek_v4_dspark import (
        DeepseekV4ForCausalLMDSpark,
        DSparkV4MarkovHead,
    )

    def shell(cls):
        instance = cls.__new__(cls)
        torch.nn.Module.__init__(instance)
        return instance

    x = torch.randn(8, 256, device="npu", dtype=torch.bfloat16)
    x1 = x[:1]
    head = torch.nn.Linear(256, 128, bias=False, device="npu", dtype=x.dtype)
    reference = x.float() @ head.weight.float().T
    target = shell(LogitsProcessor)
    target.use_npu_bf16_lm_head = True
    target.use_fp32_lm_head = False
    target.use_fp32_lm_head_output = True
    target.rl_on_policy_target = None
    output = torch.empty_like(reference)
    result = target._compute_lm_head(x, head, out=output)
    assert result is output and result.dtype == torch.float32
    accuracy(result, reference)
    accuracy(target._compute_lm_head(x1, head), reference[:1])

    draft = shell(DeepseekV4ForCausalLMDSpark)
    draft.lm_head = head
    stage = torch.nn.Module()
    stage.norm = torch.nn.Identity()
    draft.stages = torch.nn.ModuleList([stage])
    draft._use_fp32_lm_head = False
    draft._use_npu_bf16_lm_head = True
    draft._opt_markov_w2_tp_shard = True
    accuracy(draft._logits_from_x_post_hc(x), reference)

    markov = shell(DSparkV4MarkovHead)
    markov.markov_w2 = head
    markov._opt_markov_w2_bf16 = True
    markov._use_npu_bf16_lm_head = True
    accuracy(markov.project_bias(x), reference)

    attention = shell(MqaAttentionBase)
    attention._npu_fp8_wq_b = True
    attention.q_lora_rank = 256
    attention.n_local_heads = 1
    attention.head_dim = 128
    attention.layer_id = 0
    qw, sf = torch.ops.npu.npu_dynamic_mx_quant(
        head.weight, dst_type=torch.float8_e4m3fn
    )
    attention.wq_b = SimpleNamespace(weight=qw.T, weight_scale_inv=sf.transpose(0, 1))
    attention.setup_npu_wq_b()
    expected = apply_fp8_projection(attention.wq_b, x)[0]
    actual, _ = attention._project_q_b(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        attention._project_q_b(x1)[0], apply_fp8_projection(attention.wq_b, x1)[0]
    )
    engram = shell(Engram)
    engram._npu_fp8_wkv = True
    engram.wkv = SimpleNamespace(
        weight=qw.T,
        weight_scale_inv=sf.transpose(0, 1),
        input_size=256,
        output_size=128,
    )
    engram.setup_npu_wkv()
    torch.testing.assert_close(engram.project_wkv(x), expected)
    torch.testing.assert_close(engram.project_wkv(x1), expected[:1])
    graph, result = capture(lambda: engram.project_wkv(x))
    x.mul_(0.5)
    expected = engram.project_wkv(x).clone()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(result, expected)
    # Exercise stage-0's real main_proj -> main_norm entry, including replay
    # with changed inputs and rebuilding the prepared weights after a reload.
    stage.main_proj = SimpleNamespace(
        weight=qw.T,
        weight_scale_inv=sf.transpose(0, 1),
        input_size=256,
        output_size=128,
    )
    stage.main_norm = torch.nn.RMSNorm(128, device="npu", dtype=x.dtype)
    draft._use_npu_fp8_main_proj = True
    draft.setup_npu_main_proj()
    expected = stage.main_norm(apply_fp8_projection(stage.main_proj, x)[0])
    torch.testing.assert_close(
        stage.main_norm(draft._project_main_hidden(x, False)), expected
    )
    torch.testing.assert_close(
        stage.main_norm(draft._project_main_hidden(x1, False)),
        stage.main_norm(apply_fp8_projection(stage.main_proj, x1)[0]),
    )
    graph, result = capture(
        lambda: stage.main_norm(draft._project_main_hidden(x, False))
    )
    x.mul_(0.5)
    expected = stage.main_norm(draft._project_main_hidden(x, False)).clone()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(result, expected)
    draft._use_npu_fp8_main_proj = False
    draft.setup_npu_main_proj()
    assert stage.main_proj._npu_deepgemm_weight is None
    draft._use_npu_fp8_main_proj = True
    draft.setup_npu_main_proj()
    torch.testing.assert_close(
        stage.main_norm(draft._project_main_hidden(x, False)), expected
    )
    print(json.dumps({"model_entrypoints": "passed"}), flush=True)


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
        check_model_entrypoints()
        for rows in args.rows:
            for name, n, k, fp8 in (
                ("target_and_draft_lm_head", 129280, 5120, False),
                ("draft_markov_w2", 129280, 256, False),
                ("attention_wq_b", 32768, 1280, True),
                ("indexer_wq_b", 4096, 1280, True),
                ("fused_attention_indexer_wq_b", 36864, 1280, True),
                ("engram_wkv_layers_1_14", 25600, 6144, True),
                ("dspark_main_proj", 5120, 15360, True),
            ):
                check_case(name, rows, n, k, args.iters, fp8)


if __name__ == "__main__":
    main()
