# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified SM120 NVFP4 SwiGLU MoE (ZenMoE)."""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.sm120_nvfp4_moe_zen import (
    is_sm120_nvfp4_moe_zen_available,
    nvfp4_moe_zen,
    try_zen_nvfp4_moe,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-small",
)

pytestmark = pytest.mark.skipif(
    not is_sm120_nvfp4_moe_zen_available(),
    reason="Requires SM120/SM121 CUDA GPU",
)

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 512

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _swizzle_blockscale_128x4(sf: torch.Tensor) -> torch.Tensor:
    """Swizzle [E, M, K_blk] uint8/fp8 scales into CUTLASS 128x4 MMA layout."""
    e, m, kb = sf.shape
    assert m % 128 == 0 and kb % 4 == 0
    return (
        sf.reshape(e, m // 128, 4, 32, kb // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, m, kb)
    )


def _quantize_nvfp4_weights(w_bf16: torch.Tensor):
    """Quantize [E, N, K] BF16 weights into canonical ModelOpt/CUTLASS NVFP4."""
    e, n, k = w_bf16.shape
    # Quantization is independent per expert; chunk to keep temporary FP32 peak
    # memory bounded on 16-24 GiB SM120 workstations.
    if e > 16:
        chunks = [_quantize_nvfp4_weights(part) for part in w_bf16.split(16)]
        return tuple(torch.cat([chunk[i] for chunk in chunks], dim=0) for i in range(3))
    assert k % 16 == 0
    wf = w_bf16.float()
    amax_e = wf.abs().amax(dim=(1, 2)).clamp(min=1e-6)
    s2 = amax_e / (448.0 * 6.0)
    w_blk = wf.reshape(e, n, k // 16, 16)
    amax_b = w_blk.abs().amax(dim=-1)
    sf_f = (amax_b / (6.0 * s2[:, None, None])).clamp(min=0.0, max=448.0)
    sf_fp8 = sf_f.to(torch.float8_e4m3fn)
    step = sf_fp8.float() * s2[:, None, None]
    inv_step = torch.where(step > 0, 1.0 / step, torch.zeros_like(step))
    s = (w_blk * inv_step.unsqueeze(-1)).clamp(-6.0, 6.0)
    a = s.abs()
    qstep = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0))
    q = torch.round(a / qstep) * qstep * torch.sign(s)
    qa = q.abs()
    mag = torch.where(
        qa < 2.0, qa * 2.0, torch.where(qa < 4.0, qa + 2.0, qa * 0.5 + 4.0)
    )
    nib = (mag.to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)).reshape(
        e, n, k // 2, 2
    )
    codes = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    return codes, sf_fp8.view(torch.uint8).contiguous(), s2.float().contiguous()


def _dequant_nvfp4_expert(codes: torch.Tensor, sf_u8: torch.Tensor, s2: torch.Tensor):
    lut = _E2M1_LUT.to(codes.device)
    lo = lut[(codes & 0x0F).long()]
    hi = lut[((codes >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(codes.shape[0], -1)
    sf = sf_u8.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return w * sf * s2.float()


@pytest.fixture(scope="module")
def nvfp4_weights():
    """Build one set of canonical NVFP4 MoE weights (reused across tests)."""
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(2026)
    # FlashInfer-CUTLASS layout stores [up (0..INTERMEDIATE_SIZE-1), gate (INTERMEDIATE_SIZE..2*INTERMEDIATE_SIZE-1)] in w13.
    w13_bf16 = (
        torch.randn(
            NUM_EXPERTS,
            2 * INTERMEDIATE_SIZE,
            HIDDEN_SIZE,
            dtype=torch.bfloat16,
            device=device,
            generator=g,
        )
        * 0.04
    )
    w2_bf16 = (
        torch.randn(
            NUM_EXPERTS,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            dtype=torch.bfloat16,
            device=device,
            generator=g,
        )
        * 0.04
    )
    w13_q, w13_sf_lin, w13_s2 = _quantize_nvfp4_weights(w13_bf16)
    w2_q, w2_sf_lin, w2_s2 = _quantize_nvfp4_weights(w2_bf16)
    w13_sf_swz = _swizzle_blockscale_128x4(w13_sf_lin)
    w2_sf_swz = _swizzle_blockscale_128x4(w2_sf_lin)

    gs1 = torch.tensor([500.0], dtype=torch.float32, device=device)
    gs2 = torch.tensor([200.0], dtype=torch.float32, device=device)
    # In SGLang's flashinfer_cutlass convention:
    #   g1_alpha[e] = w13_s2[e] / gs1, g2_alpha[e] = w2_s2[e] / gs2
    g1_alpha = w13_s2 / gs1
    g2_alpha = w2_s2 / gs2
    quant_scales = [
        gs1,
        w13_sf_swz.view(torch.int32),
        g1_alpha,
        gs2,
        w2_sf_swz.view(torch.int32),
        g2_alpha,
    ]
    return {
        "w13": w13_q,
        "w2": w2_q,
        "quant_scales": quant_scales,
        "w13_sf_lin": w13_sf_lin,
        "w2_sf_lin": w2_sf_lin,
        "w13_s2": w13_s2,
        "w2_s2": w2_s2,
    }


def _fp32_w4a16_reference(x, topk_ids, topk_weights, W):
    out = torch.zeros(x.shape[0], HIDDEN_SIZE, dtype=torch.float32, device=x.device)
    xf = x.float()
    active = [e for e in topk_ids.unique().tolist() if 0 <= e < NUM_EXPERTS]
    for e in active:
        t_idx, k_idx = torch.where(topk_ids == e)
        if t_idx.numel() == 0:
            continue
        w13 = _dequant_nvfp4_expert(W["w13"][e], W["w13_sf_lin"][e], W["w13_s2"][e])
        w2 = _dequant_nvfp4_expert(W["w2"][e], W["w2_sf_lin"][e], W["w2_s2"][e])
        # w13 rows: [up (0..INTERMEDIATE_SIZE-1), gate (INTERMEDIATE_SIZE..2*INTERMEDIATE_SIZE-1)]
        ug = xf[t_idx] @ w13.T
        act = F.silu(ug[:, INTERMEDIATE_SIZE:]) * ug[:, :INTERMEDIATE_SIZE]
        y2 = act @ w2.T
        out.index_add_(0, t_idx, y2 * topk_weights[t_idx, k_idx].unsqueeze(-1))
    return out


def _make_routing(T: int, seed: int, drop_routes: bool = False):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(
        T, NUM_EXPERTS, dtype=torch.float32, device=device, generator=g
    )
    vals, ids = torch.topk(logits, TOP_K, dim=-1)
    weights = F.softmax(vals, dim=-1).to(torch.float32)
    ids = ids.to(torch.int32)
    if drop_routes:
        ids[0, :3] = -1
        if T > 1:
            ids[-1, :] = -1  # all routes dropped for last token -> output must be 0
    return ids.contiguous(), weights.contiguous()


@pytest.mark.parametrize("T", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("drop_routes", [False, True])
def test_decode_exact_w4a16_parity_and_determinism(nvfp4_weights, T, drop_routes):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(100 + T)
    x = (
        torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    ids, weights = _make_routing(T, seed=200 + T, drop_routes=drop_routes)

    # Poison output buffer with NaNs to verify full overwrite (including dropped tokens).
    out1 = torch.full(
        (T, HIDDEN_SIZE), float("nan"), dtype=torch.bfloat16, device=device
    )
    nvfp4_moe_zen(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=1,
        out=out1,
    )
    out2 = nvfp4_moe_zen(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids.to(torch.int64),  # also test non-int32 conversion path
        weights.to(torch.bfloat16),
        mode=2,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out1).all()
    if drop_routes and T > 1:
        assert (out1[-1] == 0).all()

    ref = _fp32_w4a16_reference(x, ids, weights, nvfp4_weights)
    rel = (out1.float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    cos = F.cosine_similarity(out1.float().flatten(), ref.flatten(), dim=0).item()
    assert rel < 0.01, f"T={T} drop={drop_routes}: rel={rel:.5f}"
    assert cos > 0.9999, f"T={T} drop={drop_routes}: cos={cos:.6f}"

    # Decode path is deterministic with fixed-order top-k sum.
    out1_repeat = nvfp4_moe_zen(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=1,
    )
    assert torch.equal(out1, out1_repeat)
    rel_m2 = (out2.float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    assert rel_m2 < 0.015


@pytest.mark.parametrize(
    "T,mode,tol_rel,min_cos",
    [
        (17, 1, 0.22, 0.975),
        (64, 1, 0.22, 0.975),
        (512, 1, 0.22, 0.975),
        (4096, 1, 0.22, 0.975),  # exercises BM=128 path (T > 3072)
        (17, 2, 0.035, 0.999),
        (64, 2, 0.035, 0.999),
        (512, 2, 0.035, 0.999),
    ],
)
def test_prefill_parity(nvfp4_weights, T, mode, tol_rel, min_cos):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(300 + T + mode)
    x = (
        torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    ids, weights = _make_routing(T, seed=400 + T, drop_routes=(T <= 64))

    out = torch.full(
        (T, HIDDEN_SIZE), float("nan"), dtype=torch.bfloat16, device=device
    )
    nvfp4_moe_zen(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=mode,
        out=out,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    if T <= 64:
        assert (out[-1] == 0).all()

    # Check exact FP32 reference on full batch for T<=512 or a 64-token slice for T=4096.
    check_n = min(T, 64)
    ref = _fp32_w4a16_reference(
        x[:check_n], ids[:check_n], weights[:check_n], nvfp4_weights
    )
    rel = (out[:check_n].float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    cos = F.cosine_similarity(
        out[:check_n].float().flatten(), ref.flatten(), dim=0
    ).item()
    assert rel < tol_rel, f"T={T} mode={mode}: rel={rel:.4f} >= {tol_rel}"
    assert cos > min_cos, f"T={T} mode={mode}: cos={cos:.5f} <= {min_cos}"


def test_prefill_mode2_outlier_resilience(nvfp4_weights):
    """Verify ZenMargin W4A4-2L maintains ~1-2% rel L2 under 10x heavy-tail outliers."""
    device = torch.device("cuda")
    T = 64
    g = torch.Generator(device=device).manual_seed(777)
    x = (
        torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    mask = torch.rand(T, HIDDEN_SIZE, device=device, generator=g) < 0.02
    x = torch.where(mask, x * 10.0, x)
    ids, weights = _make_routing(T, seed=778)

    out_m1 = nvfp4_moe_zen(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=1,
    )
    out_m2 = nvfp4_moe_zen(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=2,
    )
    torch.cuda.synchronize()
    ref = _fp32_w4a16_reference(x, ids, weights, nvfp4_weights)
    rel1 = (out_m1.float() - ref).norm().item() / ref.norm().item()
    rel2 = (out_m2.float() - ref).norm().item() / ref.norm().item()
    assert rel2 < 0.035, f"ZenMargin 2L rel={rel2:.4f}"
    assert rel2 < rel1 * 0.35, f"Expected 2L ({rel2:.4f}) << 1L ({rel1:.4f})"


@pytest.mark.parametrize("T,mode", [(1, 1), (8, 1), (16, 1), (64, 1), (64, 2)])
def test_cuda_graph_capture_and_replay(nvfp4_weights, T, mode):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(900 + T + mode)
    x = (
        torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=g)
        * 0.5
    )
    ids, weights = _make_routing(T, seed=950 + T)
    out = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

    # Warmup outside capture (triggers JIT compilation & init once).
    eager = nvfp4_moe_zen(
        x,
        nvfp4_weights["w13"],
        nvfp4_weights["w2"],
        nvfp4_weights["quant_scales"],
        ids,
        weights,
        mode=mode,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        nvfp4_moe_zen(
            x,
            nvfp4_weights["w13"],
            nvfp4_weights["w2"],
            nvfp4_weights["quant_scales"],
            ids,
            weights,
            mode=mode,
            out=out,
        )
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    if T <= 16:
        assert torch.equal(out, eager)
    else:
        rel = (out.float() - eager.float()).norm().item() / max(
            eager.float().norm().item(), 1e-6
        )
        assert rel < 0.005


def test_try_zen_nvfp4_moe_guards(nvfp4_weights):
    device = torch.device("cuda")
    x = torch.randn(4, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    ids, weights = _make_routing(4, seed=11)

    # Mode 0 (disabled) -> returns None
    assert (
        try_zen_nvfp4_moe(
            x,
            nvfp4_weights["w13"],
            nvfp4_weights["w2"],
            nvfp4_weights["quant_scales"],
            ids,
            weights,
            output_dtype=torch.bfloat16,
            mode=0,
        )
        is None
    )
    # Wrong dtype -> returns None
    assert (
        try_zen_nvfp4_moe(
            x.to(torch.float16),
            nvfp4_weights["w13"],
            nvfp4_weights["w2"],
            nvfp4_weights["quant_scales"],
            ids,
            weights,
            output_dtype=torch.float16,
            mode=1,
        )
        is None
    )
    # Wrong hidden size -> returns None
    assert (
        try_zen_nvfp4_moe(
            x[:, :1024].contiguous(),
            nvfp4_weights["w13"],
            nvfp4_weights["w2"],
            nvfp4_weights["quant_scales"],
            ids,
            weights,
            output_dtype=torch.bfloat16,
            mode=1,
        )
        is None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
