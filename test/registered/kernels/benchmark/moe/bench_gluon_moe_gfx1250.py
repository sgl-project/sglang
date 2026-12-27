"""gfx1250 Gluon per-tensor FP8 MoE on one GPT-OSS-120B TP2/EP2 rank.

128 experts with 64 on this rank, hidden and intermediate size 2880, top-4,
uniform random routing (about half the gates are local).

* ``gemm1``: gate/up GEMM with gathered rows and fused SwiGLU.
* ``gemm2``: down GEMM with fused router-weight scaling.
* ``experts``: the backend's whole expert step: EP sort, both activation quants,
  both GEMMs and the top-k reduction (what one MoE layer costs past the router).

TFLOPS count only the local gates. The 1.6 GB of FP8 expert weights is far
larger than L2, so weight reads come from HBM even though they are not rotated.
"""

import functools
import types

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=300,
    stage="base-a-jit-kernel-benchmark",
    runner_config="amd",
    disabled="manual microbenchmark: needs a gfx1250 GPU",
)

HIDDEN = 2880
INTERMEDIATE = 2880
NUM_EXPERTS = 128
LOCAL_EXPERTS = 64
TOP_K = 4
EP_RANK = 0


def _quantized_experts(n: int, k: int):
    weights = torch.empty(LOCAL_EXPERTS, n, k, dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty(LOCAL_EXPERTS, dtype=torch.float32, device="cuda")
    for e in range(LOCAL_EXPERTS):
        w = torch.randn(n, k, device="cuda") * k**-0.5
        scales[e] = w.abs().amax() / 448.0
        weights[e] = (w / scales[e]).to(torch.float8_e4m3fn)
    return weights, scales


@functools.cache
def _backend():
    from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
        _import_aiter_w4a8,
    )
    from sglang.srt.layers.moe.gpt_oss_fp8_gluon import GptOssFp8GluonMoeBackend

    routing = _import_aiter_w4a8()
    if routing is None:
        raise RuntimeError("aiter triton MoE routing is not available")
    torch.manual_seed(0)
    w13, w13_scale = _quantized_experts(2 * INTERMEDIATE, HIDDEN)
    w2, w2_scale = _quantized_experts(HIDDEN, INTERMEDIATE)
    backend = GptOssFp8GluonMoeBackend()
    backend.layer = types.SimpleNamespace(layer_id=1)
    backend.experts = types.SimpleNamespace(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=w13_scale,
        w2_weight_scale=w2_scale,
        w13_weight_bias=torch.randn(LOCAL_EXPERTS, 2 * INTERMEDIATE, device="cuda"),
        w2_weight_bias=torch.randn(LOCAL_EXPERTS, HIDDEN, device="cuda"),
        w13_input_scale=None,
        w2_input_scale=None,
    )
    backend.top_k = TOP_K
    backend.num_experts = NUM_EXPERTS
    backend.num_local_experts = LOCAL_EXPERTS
    backend.ep_rank = EP_RANK
    backend.alpha = 1.702
    backend.limit = 7.0
    backend.routing_mod = routing[0]
    backend.prepare_weights()
    return backend


def _inputs(num_tokens: int):
    torch.manual_seed(num_tokens)
    x = torch.randn(num_tokens, HIDDEN, device="cuda").to(torch.bfloat16)
    topk_ids = torch.argsort(torch.rand(num_tokens, NUM_EXPERTS, device="cuda"), -1)
    topk_ids = topk_ids[:, :TOP_K].to(torch.int32)
    topk_weights = torch.softmax(torch.randn(num_tokens, TOP_K, device="cuda"), -1)
    return x, topk_weights, topk_ids


def _bench_experts(backend, x, topk_weights, topk_ids, flops):
    def run(x, topk_weights, topk_ids):
        return backend._run_experts(
            hidden_states=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            num_token_non_padded=None,
        )

    return marker.do_bench(
        run,
        input_args=(x, topk_weights, topk_ids),
        disable_log_bandwidth=True,
        flops=flops,
    )


def _bench_gemm(backend, x, topk_weights, topk_ids, impl, flops):
    from sglang.kernels.ops.moe.gluon_moe_gfx1250.moe_gemm_a8w8 import moe_gemm_a8w8
    from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
    from sglang.srt.layers.moe.gpt_oss_fp8_gluon import _ep_sort

    w13, w13_scale, b13, w2, w2_scale, b2 = backend.parameters
    routing_data, gather_idx, _, _ = _ep_sort(
        routing_mod=backend.routing_mod,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        expert_map=backend.expert_map,
        num_local_experts=LOCAL_EXPERTS,
        num_valid=torch.tensor([x.shape[0]], dtype=torch.int32, device="cuda"),
        n_expts_tot=NUM_EXPERTS,
    )
    n_gates = x.shape[0] * TOP_K
    if impl == "gemm1":
        x_fp8, x_scale = scaled_fp8_quant(x)
        out = torch.zeros(n_gates, INTERMEDIATE, dtype=torch.bfloat16, device="cuda")

        def run(x_fp8):
            return moe_gemm_a8w8(
                x=x_fp8,
                x_scale=x_scale,
                w=w13,
                w_scale=w13_scale,
                bias=b13,
                routing_data=routing_data,
                gather_indx=gather_idx,
                apply_swiglu=True,
                alpha=backend.alpha,
                limit=backend.limit,
                out=out,
            )

        args = (x_fp8,)
    else:
        h = torch.randn(n_gates, INTERMEDIATE, device="cuda").to(torch.bfloat16)
        h_fp8, h_scale = scaled_fp8_quant(h)

        def run(h_fp8):
            return moe_gemm_a8w8(
                x=h_fp8,
                x_scale=h_scale,
                w=w2,
                w_scale=w2_scale,
                bias=b2,
                routing_data=routing_data,
                gammas=routing_data.gate_scal,
            )

        args = (h_fp8,)
    return marker.do_bench(
        run, input_args=args, disable_log_bandwidth=True, flops=flops
    )


@marker.parametrize("num_tokens", [1, 16, 64, 272, 1024, 4096, 16384], [16, 272, 4096])
@marker.benchmark("impl", ["gemm1", "gemm2", "experts"])
def benchmark(num_tokens: int, impl: str):
    from sglang.srt.utils import is_gfx1250_supported

    if not is_gfx1250_supported():
        marker.skip("gfx1250 only")
    backend = _backend()
    x, topk_weights, topk_ids = _inputs(num_tokens)
    local_gates = int((topk_ids < LOCAL_EXPERTS).sum())
    gemm1_flops = 2.0 * local_gates * 2 * INTERMEDIATE * HIDDEN
    gemm2_flops = 2.0 * local_gates * HIDDEN * INTERMEDIATE
    if impl == "experts":
        return _bench_experts(
            backend, x, topk_weights, topk_ids, gemm1_flops + gemm2_flops
        )
    flops = gemm1_flops if impl == "gemm1" else gemm2_flops
    return _bench_gemm(backend, x, topk_weights, topk_ids, impl, flops)


if __name__ == "__main__":
    benchmark.run()
