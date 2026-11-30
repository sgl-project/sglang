#!/usr/bin/env python3

from __future__ import annotations

import json
import statistics

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fast_topk import fast_topk
from sglang.kernels.ops.elementwise.hc_combine import hc_combine
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
    grouped_gemma_rmsnorm,
)


def time_ms(fn, *, warmup: int = 10, iterations: int = 30) -> float:
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="musa")
    for _ in range(warmup):
        cache.zero_()
        fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(iterations):
        cache.zero_()
        torch.musa.synchronize()
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def repeated(fn, rounds: int = 3) -> float:
    return statistics.median(time_ms(fn) for _ in range(rounds))


def grouped_reference(x, weight, group_size, eps=1e-6):
    rows, hidden = x.shape
    groups = hidden // group_size
    values = x.float().reshape(rows, groups, group_size)
    variance = values.square().mean(dim=-1, keepdim=True)
    normalized = values * torch.rsqrt(variance + eps)
    scale = (weight.float() + 1.0).reshape(1, groups, group_size)
    return (normalized * scale).reshape_as(x).to(x.dtype)


def hc_mix_reference(x, w_down, w_up, hc, hs):
    scaled = F.linear(x.float(), w_down.float()) / hc
    gates = F.linear(F.silu(scaled), w_up.float())
    residual = x.float().reshape(x.shape[0], hc, hs)
    gate = gates.reshape(x.shape[0], hc, hs)
    return (residual * torch.sigmoid(gate)).mean(dim=1).to(x.dtype)


def hc_combine_reference(block, residual, normed, weight, hc, hs):
    gate = 2.0 * torch.sigmoid(F.linear(normed.float(), weight.float()) / hc)
    residual_f = residual.float().reshape(residual.shape[0], hc, hs)
    combined = block.float().unsqueeze(1) * gate.unsqueeze(-1) + residual_f
    return combined.reshape(block.shape[0], hc * hs).to(block.dtype)


def topk_reference(scores, lengths, topk):
    columns = scores.shape[1]
    positions = torch.arange(columns, device=scores.device)
    valid = positions.unsqueeze(0) < lengths.unsqueeze(1)
    return torch.topk(
        torch.where(valid, scores, -torch.inf),
        topk,
        dim=1,
        sorted=False,
    ).indices.to(torch.int32)


def main() -> None:
    torch.manual_seed(20261130)
    results = []

    rows = 4096
    hidden = 10240
    hc = 4
    hs = 2560
    x = torch.randn((rows, hidden), device="musa", dtype=torch.bfloat16)
    weight = torch.randn((hidden,), device="musa", dtype=torch.bfloat16) * 0.1
    candidate = lambda: grouped_gemma_rmsnorm(x, weight, 2560)
    reference = lambda: grouped_reference(x, weight, 2560)
    torch.testing.assert_close(candidate(), reference(), atol=2e-2, rtol=2e-2)
    candidate_ms = repeated(candidate)
    reference_ms = repeated(reference)
    results.append(
        {
            "operator": "grouped_gemma_rmsnorm",
            "rows": rows,
            "candidate_ms": candidate_ms,
            "reference_ms": reference_ms,
            "speedup": reference_ms / candidate_ms,
        }
    )

    down = torch.randn((320, hidden), device="musa", dtype=torch.bfloat16) * 0.02
    up = torch.randn((hidden, 320), device="musa", dtype=torch.bfloat16) * 0.02
    candidate = lambda: fused_hc_mix(x, down, up, hc, hs)
    reference = lambda: hc_mix_reference(x, down, up, hc, hs)
    torch.testing.assert_close(candidate(), reference(), atol=5e-3, rtol=1e-2)
    candidate_ms = repeated(candidate)
    reference_ms = repeated(reference)
    results.append(
        {
            "operator": "hc_mix",
            "rows": rows,
            "candidate_ms": candidate_ms,
            "reference_ms": reference_ms,
            "speedup": reference_ms / candidate_ms,
        }
    )

    block = torch.randn((rows, hs), device="musa", dtype=torch.bfloat16)
    residual = torch.randn((rows, hidden), device="musa", dtype=torch.bfloat16)
    normed = torch.randn((rows, hidden), device="musa", dtype=torch.bfloat16)
    combine_weight = (
        torch.randn((hc, hidden), device="musa", dtype=torch.bfloat16) * 0.02
    )
    candidate = lambda: hc_combine(block, residual, normed, combine_weight, hc, hs)
    reference = lambda: hc_combine_reference(
        block, residual, normed, combine_weight, hc, hs
    )
    torch.testing.assert_close(candidate(), reference(), atol=5e-3, rtol=1e-2)
    candidate_ms = repeated(candidate)
    reference_ms = repeated(reference)
    results.append(
        {
            "operator": "hc_combine",
            "rows": rows,
            "candidate_ms": candidate_ms,
            "reference_ms": reference_ms,
            "speedup": reference_ms / candidate_ms,
        }
    )

    scores = torch.randn((rows, 8192), device="musa", dtype=torch.float32)
    lengths = torch.randint(4096, 8193, (rows,), device="musa", dtype=torch.int32)
    candidate = lambda: fast_topk(scores, lengths, 512)
    reference = lambda: topk_reference(scores, lengths, 512)
    torch.testing.assert_close(
        torch.sort(candidate(), dim=1).values,
        torch.sort(reference(), dim=1).values,
        atol=0,
        rtol=0,
    )
    candidate_ms = repeated(candidate)
    reference_ms = repeated(reference)
    results.append(
        {
            "operator": "fast_topk_512",
            "rows": rows,
            "candidate_ms": candidate_ms,
            "reference_ms": reference_ms,
            "speedup": reference_ms / candidate_ms,
        }
    )

    for result in results:
        print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
