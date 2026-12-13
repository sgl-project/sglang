# SPDX-License-Identifier: Apache-2.0
"""Correctness and HIP-graph tests for gfx1151 Triton MXFP4 W4A16 MoE kernels.

Run on a gfx115x host:
    python3 -m pytest test/manual/test_gfx1151_mxfp4_moe.py -v
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.mxfp4_w4a16_gfx1151 import (
    covered_layer,
    mxfp4_w4a16_moe_gfx1151,
)
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.utils import is_gfx115_supported

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx115_supported()),
    reason="requires an AMD RDNA3.5 (gfx115x) GPU",
)

_E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def _dequant_mxfp4_fp32(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Reference FP32 dequant of OCP MXFP4 [E, N, K//2] + UE8M0 [E, N, K//32]."""
    lut = _E2M1_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0xF).to(torch.int64)]
    hi = lut[((w_u8 >> 4) & 0xF).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_u8.shape[0], w_u8.shape[1], -1)
    s_u32 = s_u8.to(torch.int32)
    s_f32 = torch.where(
        s_u32 == 0,
        torch.full_like(s_u32, 5.877471754111438e-39, dtype=torch.float32),
        (s_u32 << 23).view(torch.float32),
    )
    scales = s_f32.repeat_interleave(32, dim=-1)
    return vals * scales


def _ref_mxfp4_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    topk_w: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13_b: torch.Tensor | None = None,
    w2_b: torch.Tensor | None = None,
    gate_up_interleaved: bool = False,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
    apply_router_weight_on_input: bool = False,
    routed_scaling_factor: float = 1.0,
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    w13_f = _dequant_mxfp4_fp32(w13, w13_s)
    w2_f = _dequant_mxfp4_fp32(w2, w2_s)
    x_f = x.float()
    M, H = x_f.shape
    I = w13.shape[1] // 2
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)

    for m in range(M):
        for k in range(topk_ids.shape[1]):
            eid = int(topk_ids[m, k].item())
            if eid >= 0 and expert_map is not None:
                eid = int(expert_map[eid].item())
            if eid < 0:
                continue
            tw = float(topk_w[m, k].item())
            h = x_f[m] * tw if apply_router_weight_on_input else x_f[m]
            g_u = w13_f[eid] @ h
            if w13_b is not None:
                g_u = g_u + w13_b[eid].float()
            if gate_up_interleaved:
                gate = g_u[0::2]
                up = g_u[1::2]
            else:
                gate = g_u[:I]
                up = g_u[I:]
            if gemm1_alpha is not None:
                beta = 1.0 if gemm1_beta is None else gemm1_beta
                lim = 7.0 if gemm1_clamp_limit is None else gemm1_clamp_limit
                g = gate.clamp(max=lim)
                u = up.clamp(min=-lim, max=lim)
                act = g * torch.sigmoid(g * gemm1_alpha) * (u + beta)
            elif gemm1_clamp_limit is not None:
                beta = 0.0 if gemm1_beta is None else gemm1_beta
                g = gate.clamp(max=gemm1_clamp_limit)
                u = up.clamp(min=-gemm1_clamp_limit, max=gemm1_clamp_limit)
                act = g * torch.sigmoid(g) * (u + beta)
            else:
                act = F.silu(gate) * up
            y = w2_f[eid] @ act
            if w2_b is not None:
                y = y + w2_b[eid].float()
            if not apply_router_weight_on_input:
                y = y * tw
            out[m] += y
    return (out * routed_scaling_factor).to(x.dtype)


def _make_problem(
    M: int,
    E: int,
    H: int,
    I: int,
    top_k: int,
    *,
    has_bias: bool = False,
    seed: int = 42,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w13 = torch.randint(
        0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    w2 = torch.randint(
        0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    w13_s = torch.randint(
        120, 127, (E, 2 * I, H // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    w2_s = torch.randint(
        120, 127, (E, H, I // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    w13_b = (
        torch.randn((E, 2 * I), dtype=torch.bfloat16, device="cuda", generator=g) * 0.1
        if has_bias
        else None
    )
    w2_b = (
        torch.randn((E, H), dtype=torch.bfloat16, device="cuda", generator=g) * 0.1
        if has_bias
        else None
    )
    logits = torch.randn((M, E), dtype=torch.float32, device="cuda", generator=g)
    topk_w, topk_ids = torch.topk(logits.softmax(-1), top_k, dim=-1)
    return x, w13, w2, w13_s, w2_s, w13_b, w2_b, topk_w, topk_ids.to(torch.int32)


def _assert_close_to_ref(
    out: torch.Tensor, ref: torch.Tensor, *, min_cos: float = 0.9995
):
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.isfinite(out).all()
    if ref.abs().max().item() == 0.0:
        assert torch.equal(out, ref)
        return
    cos = F.cosine_similarity(
        out.float().reshape(1, -1), ref.float().reshape(1, -1)
    ).item()
    assert cos >= min_cos, f"cosine similarity {cos:.6f} < {min_cos}"
    rel_l2 = (out.float() - ref.float()).norm().item() / (
        ref.float().norm().item() + 1e-8
    )
    assert rel_l2 < 2.5e-2, f"relative L2 {rel_l2:.5f} >= 2.5e-2"


@pytest.mark.parametrize("regime", [None, 1, 2, 3])
@pytest.mark.parametrize("M", [1, 4, 16, 64])
def test_gpt_oss_shape_all_regimes(regime: int | None, M: int):
    x, w13, w2, w13_s, w2_s, w13_b, w2_b, tw, tids = _make_problem(
        M, E=16, H=2880, I=1440, top_k=4, has_bias=True, seed=10 + M
    )
    ref = _ref_mxfp4_moe(
        x,
        w13,
        w2,
        w13_s,
        w2_s,
        tw,
        tids,
        w13_b=w13_b,
        w2_b=w2_b,
        gate_up_interleaved=True,
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
    )
    out = mxfp4_w4a16_moe_gfx1151(
        x,
        w13,
        w2,
        w13_s,
        w2_s,
        tw,
        tids,
        w13_bias=w13_b,
        w2_bias=w2_b,
        activation="silu",
        gate_up_interleaved=True,
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
        force_regime=regime,
    )
    _assert_close_to_ref(out, ref)


@pytest.mark.parametrize("regime", [None, 1, 2, 3])
@pytest.mark.parametrize("M", [1, 4, 16, 64])
def test_qwen35_shape_all_regimes(regime: int | None, M: int):
    x, w13, w2, w13_s, w2_s, _, _, tw, tids = _make_problem(
        M, E=64, H=2048, I=512, top_k=8, has_bias=False, seed=200 + M
    )
    ref = _ref_mxfp4_moe(
        x, w13, w2, w13_s, w2_s, tw, tids,
        gate_up_interleaved=False,
    )
    out = mxfp4_w4a16_moe_gfx1151(
        x, w13, w2, w13_s, w2_s, tw, tids,
        activation="silu", gate_up_interleaved=False,
        force_regime=regime,
    )
    _assert_close_to_ref(out, ref)


@pytest.mark.parametrize("regime", [1, 2, 3])
@pytest.mark.parametrize(
    "interleaved,alpha,beta,limit,mul_in,scale",
    [
        (False, 1.702, 1.0, 7.0, False, 1.0),
        (False, None, 0.0, 7.0, False, 1.0),
        (True, 1.702, 1.0, 7.0, True, 2.5),
        (False, None, None, None, True, 1.5),
    ],
)
def test_activation_variants_and_scaling(
    regime: int, interleaved: bool, alpha, beta, limit, mul_in: bool, scale: float
):
    x, w13, w2, w13_s, w2_s, w13_b, w2_b, tw, tids = _make_problem(
        M=8, E=12, H=288, I=288, top_k=4, has_bias=True, seed=77
    )
    ref = _ref_mxfp4_moe(
        x, w13, w2, w13_s, w2_s, tw, tids,
        w13_b=w13_b, w2_b=w2_b,
        gate_up_interleaved=interleaved,
        gemm1_alpha=alpha, gemm1_beta=beta, gemm1_clamp_limit=limit,
        apply_router_weight_on_input=mul_in, routed_scaling_factor=scale,
    )
    out = mxfp4_w4a16_moe_gfx1151(
        x, w13, w2, w13_s, w2_s, tw, tids,
        w13_bias=w13_b, w2_bias=w2_b,
        activation="silu", gate_up_interleaved=interleaved,
        gemm1_alpha=alpha, gemm1_beta=beta, gemm1_clamp_limit=limit,
        apply_router_weight_on_input=mul_in, routed_scaling_factor=scale,
        force_regime=regime,
    )
    _assert_close_to_ref(out, ref)


@pytest.mark.parametrize("regime", [1, 2, 3])
@pytest.mark.parametrize("all_remote", [False, True])
def test_ep_negative_one_ids_and_expert_map(regime: int, all_remote: bool):
    x, w13, w2, w13_s, w2_s, _, _, tw, tids = _make_problem(
        M=12, E=8, H=512, I=256, top_k=4, has_bias=False, seed=33
    )
    if all_remote:
        local_ids = torch.full_like(tids, -1)
    else:
        local_ids = torch.where(tids < 4, tids, torch.full_like(tids, -1))
    ref = _ref_mxfp4_moe(
        x, w13[:4], w2[:4], w13_s[:4], w2_s[:4], tw, local_ids,
        gate_up_interleaved=False,
    )
    out = mxfp4_w4a16_moe_gfx1151(
        x, w13[:4], w2[:4], w13_s[:4], w2_s[:4], tw, local_ids,
        activation="silu", gate_up_interleaved=False,
        force_regime=regime,
    )
    _assert_close_to_ref(out, ref)

    # Also verify global topk_ids + expert_map path
    if not all_remote:
        emap = torch.tensor(
            [0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32, device="cuda"
        )
        out_emap = mxfp4_w4a16_moe_gfx1151(
            x,
            w13[:4],
            w2[:4],
            w13_s[:4],
            w2_s[:4],
            tw,
            tids,
            activation="silu",
            gate_up_interleaved=False,
            expert_map=emap,
            force_regime=regime,
        )
        _assert_close_to_ref(out_emap, ref)


@pytest.mark.parametrize("M", [1, 4, 16])
def test_hip_graph_capture_and_replay(M: int):
    x, w13, w2, w13_s, w2_s, w13_b, w2_b, tw, tids = _make_problem(
        M, E=32, H=1024, I=512, top_k=4, has_bias=True, seed=99 + M
    )
    # Warmup outside capture
    eager = mxfp4_w4a16_moe_gfx1151(
        x, w13, w2, w13_s, w2_s, tw, tids,
        w13_bias=w13_b, w2_bias=w2_b,
        activation="silu", gate_up_interleaved=True,
        gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0,
    )
    out_buf = torch.empty_like(eager)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        mxfp4_w4a16_moe_gfx1151(
            x, w13, w2, w13_s, w2_s, tw, tids,
            w13_bias=w13_b, w2_bias=w2_b,
            activation="silu", gate_up_interleaved=True,
            gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0,
            output=out_buf,
        )
    out_buf.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, eager)


def test_empty_batch_and_covered_layer():
    x, w13, w2, w13_s, w2_s, _, _, tw, tids = _make_problem(
        0, E=8, H=256, I=128, top_k=2, has_bias=False, seed=1
    )
    out = mxfp4_w4a16_moe_gfx1151(x, w13, w2, w13_s, w2_s, tw, tids)
    assert out.shape == (0, 256)

    layer = torch.nn.Module()
    layer.register_parameter("w13_weight", torch.nn.Parameter(w13, requires_grad=False))
    layer.register_parameter("w2_weight", torch.nn.Parameter(w2, requires_grad=False))
    layer.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(w13_s, requires_grad=False)
    )
    layer.register_parameter(
        "w2_weight_scale", torch.nn.Parameter(w2_s, requires_grad=False)
    )
    assert covered_layer(layer, MoeRunnerConfig(activation="silu"))
    assert not covered_layer(layer, MoeRunnerConfig(activation="gelu"))
