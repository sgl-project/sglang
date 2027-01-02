from __future__ import annotations

import math

import torch
import triton
import triton.testing

from sglang.kernels.jit.benchmark.utils import run_benchmark_no_cudagraph
from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd
from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import (
    sparse_mla_q8kv8_prefill_fwd,
)
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.utils import is_in_ci

register_cuda_ci(
    est_time=120, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

IS_CI = is_in_ci()
DTYPE_FP8 = torch.float8_e4m3fn
D_V = 512
H_KV = 1

if IS_CI:
    CASES = [
        (2, 1024, 64, 512, 128),
        (2, 1024, 64, 576, 128),
        (64, 8192, 8, 512, 640),
        (64, 8192, 16, 576, 2048),
    ]
else:
    CASES = [
        (4096, 8192, 128, 576, 2048),
        (4096, 32768, 128, 576, 2048),
        (4096, 65536, 128, 576, 2048),
        (4096, 8192, 64, 512, 512),
        (4096, 32768, 64, 512, 512),
        *[
            (256, 8192, h, d, k)
            for h in (8, 16, 32)
            for d, k in ((512, 640), (576, 2176))
        ],
    ]

    # This official benchmark intentionally measures the no-sink path. Current
    # DeepSeek NSA E2E does not pass a per-head attention sink into sparse MLA, so
    # sink-enabled timings are kernel feature coverage rather than E2E proxy data.

LINE_VALS = ["q16_bf16_flashmla", "q8_fp8_jit", "q8_fp8_padded"]
LINE_NAMES = ["Q16 BF16 FlashMLA", "Q8 FP8 JIT", "Q8 FP8 padded heads"]
STYLES = [("orange", "--"), ("blue", "-"), ("green", "--")]


def _sm90_available() -> bool:
    return is_sm90_supported()


def _make_indices(s_q: int, s_kv: int, topk: int, d_qk: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1000 + d_qk + topk)
    return torch.randint(
        0,
        s_kv,
        (s_q, H_KV, topk),
        dtype=torch.int32,
        device="cuda",
        generator=generator,
    )


def _make_q16_inputs(s_q: int, s_kv: int, h_q: int, d_qk: int, topk: int):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(2000 + d_qk + s_kv)
    q = torch.randn(
        (s_q, h_q, d_qk), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    kv = torch.randn(
        (s_kv + 1, H_KV, d_qk), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    indices = _make_indices(s_q, s_kv, topk, d_qk)
    sm_scale = 1.0 / math.sqrt(d_qk)
    return q, kv, indices, sm_scale


def _make_q8_inputs(s_q: int, s_kv: int, h_q: int, d_qk: int, topk: int):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(3000 + d_qk + s_kv)
    q = (torch.randn((s_q, h_q, d_qk), device="cuda", generator=generator) * 0.05).to(
        DTYPE_FP8
    )
    kv = torch.zeros((s_kv + 1, H_KV, d_qk), dtype=DTYPE_FP8, device="cuda")
    kv[:s_kv] = (
        torch.randn((s_kv, H_KV, d_qk), device="cuda", generator=generator) * 0.05
    ).to(DTYPE_FP8)
    indices = _make_indices(s_q, s_kv, topk, d_qk)
    q_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    kv_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    sm_scale = 1.0 / math.sqrt(d_qk)
    return q, kv, indices, sm_scale, q_scale, kv_scale


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["s_q", "s_kv", "h_q", "d_qk", "topk"],
        x_vals=CASES,
        line_arg="provider",
        line_vals=LINE_VALS,
        line_names=LINE_NAMES,
        styles=STYLES,
        ylabel="us",
        plot_name="sparse-mla-q8kv8-prefill-sm90-performance",
        args={},
    )
)
def bench_sparse_mla_q8kv8_prefill_sm90(
    s_q: int, s_kv: int, h_q: int, d_qk: int, topk: int, provider: str
):
    if provider == "q16_bf16_flashmla":
        q, kv, indices, sm_scale = _make_q16_inputs(s_q, s_kv, h_q, d_qk, topk)
        if h_q < 64:
            # The BF16 provider has no small-head kernel; compare against the
            # padded layout, as the correctness test does.
            padded_q = torch.zeros(s_q, 64, d_qk, dtype=q.dtype, device=q.device)
            padded_q[:, :h_q].copy_(q)
            q = padded_q

        def fn():
            return flash_mla_sparse_fwd(q, kv, indices, sm_scale, D_V)

    elif provider in ("q8_fp8_jit", "q8_fp8_padded"):
        if not _sm90_available():
            raise RuntimeError("Q8KV8 sparse prefill benchmark requires SM90 CUDA")
        q, kv, indices, sm_scale, q_scale, kv_scale = _make_q8_inputs(
            s_q, s_kv, h_q, d_qk, topk
        )
        if provider == "q8_fp8_padded" and h_q < 64:
            padded_q = torch.zeros(s_q, 64, d_qk, device=q.device, dtype=q.dtype)
            padded_q[:, :h_q].copy_(q)
            q = padded_q

        def fn():
            return sparse_mla_q8kv8_prefill_fwd(
                q, kv, indices, sm_scale, q_scale, kv_scale, D_V
            )

    else:
        raise ValueError(f"Unknown provider: {provider}")

    return run_benchmark_no_cudagraph(fn)


if __name__ == "__main__":
    bench_sparse_mla_q8kv8_prefill_sm90.run(print_data=True)
