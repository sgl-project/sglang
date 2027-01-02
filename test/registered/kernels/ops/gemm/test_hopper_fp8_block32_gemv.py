"""Tests for SM89/SM90 small-M W8A8 block-32 FP8 GEMV and K=5120 block-128 predicate."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import get_ci_test_range, is_hip_runtime
from sglang.kernels.ops.gemm.hopper_fp8_block32_gemv import (
    hopper_fp8_block32_gemv_bf16,
    hopper_fp8_block32_gemv_fp8,
    use_hopper_fp8_block32_gemv,
)
from sglang.kernels.ops.gemm.hopper_fp8_block_gemv import (
    hopper_fp8_block_gemv,
    use_hopper_fp8_block_gemv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.fixture
def cuda_sm90():
    if not torch.cuda.is_available() or is_hip_runtime():
        pytest.skip("CUDA required")
    if not current_arch().is_sm(9, 0):
        pytest.skip("SM90 required")


@pytest.fixture
def cuda_sm89_or_sm90():
    if not torch.cuda.is_available() or is_hip_runtime():
        pytest.skip("CUDA required")
    if not (current_arch().is_sm(8, 9) or current_arch().is_sm(9, 0)):
        pytest.skip("SM89 or SM90 required")


def _make_block32_weights(n: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    wq = (2.0 * torch.randn((n, k), device="cuda", generator=g)).to(torch.float8_e4m3fn)
    nb = (n + 31) // 32
    kb = k // 32
    w_exp = torch.randint(
        121, 127, (nb, kb), device="cuda", dtype=torch.int32, generator=g
    )
    ws = (w_exp << 23).view(torch.float32).contiguous()
    w_deq = wq.double() * ws.double().repeat_interleave(32, dim=0)[
        :n
    ].repeat_interleave(32, dim=1)
    return wq, ws, w_deq


def _make_fp8_case(m: int, n: int, k: int, seed: int):
    wq, ws, w_deq = _make_block32_weights(n, k, seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 10007)
    xq = (2.0 * torch.randn((m, k), device="cuda", generator=g)).to(torch.float8_e4m3fn)
    kb = k // 32
    x_exp = torch.randint(
        121, 127, (m, kb), device="cuda", dtype=torch.int32, generator=g
    )
    xs = (x_exp << 23).view(torch.float32).contiguous()
    x_deq = xq.double() * xs.double().repeat_interleave(32, dim=1)
    ref = (x_deq @ w_deq.T).bfloat16()
    return xq, xs, wq, ws, ref


@pytest.mark.usefixtures("cuda_sm89_or_sm90")
@pytest.mark.parametrize(
    "m", get_ci_test_range([1, 2, 5, 6, 8, 9, 12, 16], [1, 6, 8, 16])
)
@pytest.mark.parametrize(
    "n,k",
    [
        (16, 128),  # minimal shape
        (120, 384),  # non-16-multiple tail N, k_split=3, pair_unroll=1
        (1152, 5120),  # wide K, narrow N (row_tiles=1)
        (5120, 512),  # narrow K fused domain (row_tiles=2)
        (5120, 1280),  # mid K fused domain
        (2048, 5120),  # wide K, mid N
        (5120, 5120),  # wide K, wide N
    ],
)
def test_hopper_fp8_block32_gemv_fp8_parity(m, n, k):
    xq, xs, wq, ws, ref = _make_fp8_case(m, n, k, seed=m * 37 + n + k)
    out = torch.empty_like(ref)
    res = hopper_fp8_block32_gemv_fp8(xq, xs, wq, ws, out=out)
    assert res is out
    assert not torch.isnan(out).any().item()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.usefixtures("cuda_sm89_or_sm90")
@pytest.mark.parametrize("m", get_ci_test_range([1, 5, 8, 12, 16], [1, 6, 16]))
@pytest.mark.parametrize(
    "n,k",
    [
        (120, 384),
        (5120, 512),
        (5120, 1280),
        (1152, 5120),
    ],
)
def test_hopper_fp8_block32_gemv_bf16_parity(m, n, k):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    wq, ws, w_deq = _make_block32_weights(n, k, seed=m * 53 + n + k)
    g = torch.Generator(device="cuda").manual_seed(m * 97 + n + k)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g)
    if m >= 2:
        x[0].zero_()

    out_fused = hopper_fp8_block32_gemv_bf16(x, wq, ws)
    xq, xs = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
    out_split = hopper_fp8_block32_gemv_fp8(xq, xs, wq, ws)
    x_deq = xq.double() * xs.double().repeat_interleave(32, dim=1)
    ref = (x_deq @ w_deq.T).bfloat16()

    assert not torch.isnan(out_fused).any().item()
    if m >= 2:
        assert torch.count_nonzero(out_fused[0]).item() == 0
    torch.testing.assert_close(out_fused, out_split, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_fused, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.usefixtures("cuda_sm90")
@pytest.mark.parametrize("m,n,k", [(4, 5120, 1280), (12, 1792, 5120)])
def test_hopper_fp8_block32_gemv_dispatch_and_cuda_graph(monkeypatch, m, n, k):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.quantization import fp8_utils

    monkeypatch.setattr(fp8_utils, "_fp8_block_gemv_enabled", lambda: True)
    calls = {"bf16": 0, "fp8": 0}
    orig_bf16 = fp8_utils.hopper_fp8_block32_gemv_bf16
    orig_fp8 = fp8_utils.hopper_fp8_block32_gemv_fp8

    def _wrap_bf16(*args, **kwargs):
        calls["bf16"] += 1
        return orig_bf16(*args, **kwargs)

    def _wrap_fp8(*args, **kwargs):
        calls["fp8"] += 1
        return orig_fp8(*args, **kwargs)

    monkeypatch.setattr(fp8_utils, "hopper_fp8_block32_gemv_bf16", _wrap_bf16)
    monkeypatch.setattr(fp8_utils, "hopper_fp8_block32_gemv_fp8", _wrap_fp8)

    wq, ws, w_deq = _make_block32_weights(n, k, seed=m * 11 + n)
    g = torch.Generator(device="cuda").manual_seed(m * 13 + k)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1

    out_buf = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    res = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
        x,
        wq,
        [32, 32],
        ws,
        bias=bias,
        act_scale_ue8m0=True,
        output=out_buf,
    )
    assert res is out_buf
    expect_fused = k <= 1280
    assert calls["bf16"] == (1 if expect_fused else 0)
    assert calls["fp8"] == (0 if expect_fused else 1)

    xq, xs = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
    ref = ((xq.double() * xs.double().repeat_interleave(32, dim=1)) @ w_deq.T).float()
    ref = (ref + bias.float()).bfloat16()
    torch.testing.assert_close(res, ref, rtol=1e-2, atol=2e-2)

    # Pre-quantized FP8 input_scale dispatch path.
    out_preq = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    res_preq = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
        xq,
        wq,
        [32, 32],
        ws,
        input_scale=xs,
        bias=bias,
        act_scale_ue8m0=True,
        output=out_preq,
    )
    assert res_preq is out_preq
    assert calls["fp8"] == (1 if expect_fused else 2)
    torch.testing.assert_close(res_preq, ref, rtol=1e-2, atol=2e-2)

    # CUDA Graph capture + replay for both bf16 and fp8 entry points.
    g_out_bf16 = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    g_out_fp8 = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    hopper_fp8_block32_gemv_bf16(x, wq, ws, out=g_out_bf16)
    hopper_fp8_block32_gemv_fp8(xq, xs, wq, ws, out=g_out_fp8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hopper_fp8_block32_gemv_bf16(x, wq, ws, out=g_out_bf16)
        hopper_fp8_block32_gemv_fp8(xq, xs, wq, ws, out=g_out_fp8)

    x.normal_()
    xq_new, xs_new = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
    xq.copy_(xq_new)
    xs.copy_(xs_new)
    g_out_bf16.fill_(float("nan"))
    g_out_fp8.fill_(float("nan"))
    graph.replay()
    ref_new = (
        (xq.double() * xs.double().repeat_interleave(32, dim=1)) @ w_deq.T
    ).bfloat16()
    torch.testing.assert_close(g_out_bf16, ref_new, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(g_out_fp8, ref_new, rtol=1e-2, atol=1e-2)


@pytest.mark.usefixtures("cuda_sm89_or_sm90")
@pytest.mark.parametrize("m,n,k", [(4, 5120, 1280), (12, 1792, 5120)])
def test_hopper_fp8_block32_gemv_sm89_dispatch_and_fallbacks(monkeypatch, m, n, k):
    """Exercise SM89 block-32 GEMV dispatch and fallbacks on both SM89 and SM90 CI."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.quantization import fp8_utils

    fake_sm89 = SimpleNamespace(is_cuda=True, is_sm90=False, device_capability=(8, 9))
    monkeypatch.setattr(fp8_utils, "get_platform", lambda: fake_sm89)

    calls = {"bf16": 0, "fp8": 0}
    orig_bf16 = fp8_utils.hopper_fp8_block32_gemv_bf16
    orig_fp8 = fp8_utils.hopper_fp8_block32_gemv_fp8

    def _wrap_bf16(*args, **kwargs):
        calls["bf16"] += 1
        return orig_bf16(*args, **kwargs)

    def _wrap_fp8(*args, **kwargs):
        calls["fp8"] += 1
        return orig_fp8(*args, **kwargs)

    monkeypatch.setattr(fp8_utils, "hopper_fp8_block32_gemv_bf16", _wrap_bf16)
    monkeypatch.setattr(fp8_utils, "hopper_fp8_block32_gemv_fp8", _wrap_fp8)

    wq, ws, w_deq = _make_block32_weights(n, k, seed=m * 29 + n)
    g = torch.Generator(device="cuda").manual_seed(m * 31 + k)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1

    res = fp8_utils.triton_w8a8_block_fp8_linear(
        x, wq, [32, 32], ws, bias=bias, act_scale_ue8m0=True
    )
    expect_fused = k <= 1280
    assert calls["bf16"] == (1 if expect_fused else 0)
    assert calls["fp8"] == (0 if expect_fused else 1)

    xq, xs = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
    ref = ((xq.double() * xs.double().repeat_interleave(32, dim=1)) @ w_deq.T).float()
    ref = (ref + bias.float()).bfloat16()
    torch.testing.assert_close(res, ref, rtol=1e-2, atol=2e-2)

    # Pre-quantized FP8 input routes to hopper_fp8_block32_gemv_fp8.
    res_preq = fp8_utils.triton_w8a8_block_fp8_linear(
        xq, wq, [32, 32], ws, input_scale=xs, bias=bias, act_scale_ue8m0=True
    )
    assert calls["fp8"] == (1 if expect_fused else 2)
    torch.testing.assert_close(res_preq, ref, rtol=1e-2, atol=2e-2)

    # Non-contiguous weight_scale or input_scale must fall back cleanly to Triton.
    bf16_before, fp8_before = calls["bf16"], calls["fp8"]
    ws_noncontig = ws.t().contiguous().t()
    assert not ws_noncontig.is_contiguous()
    res_ws_fb = fp8_utils.triton_w8a8_block_fp8_linear(
        x, wq, [32, 32], ws_noncontig, bias=bias, act_scale_ue8m0=True
    )
    assert (calls["bf16"], calls["fp8"]) == (bf16_before, fp8_before)
    torch.testing.assert_close(res_ws_fb, ref, rtol=1e-2, atol=2e-2)

    xs_noncontig = xs.t().contiguous().t()
    assert not xs_noncontig.is_contiguous()
    res_xs_fb = fp8_utils.triton_w8a8_block_fp8_linear(
        xq, wq, [32, 32], ws, input_scale=xs_noncontig, bias=bias, act_scale_ue8m0=True
    )
    assert (calls["bf16"], calls["fp8"]) == (bf16_before, fp8_before)
    torch.testing.assert_close(res_xs_fb, ref, rtol=1e-2, atol=2e-2)

    # Explicit --fp8-gemm-backend triton must bypass the GEMV shortcuts.
    with monkeypatch.context() as mp:
        mp.setattr(
            fp8_utils,
            "get_fp8_gemm_runner_backend",
            lambda: SimpleNamespace(is_auto=lambda: False),
        )
        res_triton = fp8_utils.triton_w8a8_block_fp8_linear(
            x, wq, [32, 32], ws, bias=bias, act_scale_ue8m0=True
        )
    assert (calls["bf16"], calls["fp8"]) == (bf16_before, fp8_before)
    torch.testing.assert_close(res_triton, ref, rtol=1e-2, atol=2e-2)

    # Batch-invariant mode must skip GEMV shortcuts.
    from sglang.srt import batch_invariant_ops

    with monkeypatch.context() as mp:
        mp.setattr(batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: True)
        res_bi = fp8_utils.triton_w8a8_block_fp8_linear(
            x, wq, [32, 32], ws, bias=bias, act_scale_ue8m0=True
        )
    assert (calls["bf16"], calls["fp8"]) == (bf16_before, fp8_before)
    torch.testing.assert_close(res_bi, ref, rtol=1e-2, atol=2e-2)


def test_hopper_fp8_gemv_predicates(monkeypatch):
    from sglang.kernels.ops.gemm import hopper_fp8_block_gemv as block128_mod
    from sglang.kernels.ops.gemm import hopper_fp8_block32_gemv as block32_mod

    # Block-32 GEMV predicate boundaries.
    assert use_hopper_fp8_block32_gemv(1, 16, 128, [32, 32])
    assert use_hopper_fp8_block32_gemv(4, 4096, 1280, (32, 32))
    assert not use_hopper_fp8_block32_gemv(5, 4096, 1280, (32, 32))
    assert not use_hopper_fp8_block32_gemv(8, 8192, 1280, (32, 32))
    assert use_hopper_fp8_block32_gemv(8, 5120, 576, (32, 32))
    assert use_hopper_fp8_block32_gemv(8, 5120, 5120, (32, 32))
    assert use_hopper_fp8_block32_gemv(16, 1280, 5120, (32, 32))
    assert use_hopper_fp8_block32_gemv(16, 1792, 5120, (32, 32))
    assert not use_hopper_fp8_block32_gemv(9, 1152, 5120, (32, 32))
    assert not use_hopper_fp8_block32_gemv(9, 5120, 5120, (32, 32))
    assert not use_hopper_fp8_block32_gemv(9, 1792, 1280, (32, 32))
    assert not use_hopper_fp8_block32_gemv(0, 5120, 5120, [32, 32])
    assert not use_hopper_fp8_block32_gemv(17, 1792, 5120, [32, 32])
    assert not use_hopper_fp8_block32_gemv(8, 5120, 5120, [128, 128])
    assert not use_hopper_fp8_block32_gemv(8, 5120, 96, [32, 32])
    assert not use_hopper_fp8_block32_gemv(8, 5120, 6144, [32, 32])
    assert not use_hopper_fp8_block32_gemv(8, 8, 512, [32, 32])

    # HIP/ROCm must be excluded even when torch.cuda.is_available() is True.
    with monkeypatch.context() as mp:
        mp.setattr(torch.version, "hip", "6.3.0")
        assert not use_hopper_fp8_block32_gemv(1, 5120, 1280, [32, 32])

    # Per-device shared-memory opt-in guard for block-32 GEMV.
    fake_props = {
        0: SimpleNamespace(shared_memory_per_block_optin=64 * 1024),
        1: SimpleNamespace(shared_memory_per_block_optin=101376),
    }
    caches = (block128_mod._max_smem_per_block_optin, block32_mod._fits_smem_b32)
    for cache in caches:
        cache.cache_clear()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(
                torch.cuda,
                "get_device_properties",
                lambda idx: fake_props[idx],
            )
            # M=16, N=1792, K=5120 needs 100,864 B (> 64 KB on dev 0, <= 101,376 B on dev 1).
            assert not use_hopper_fp8_block32_gemv(
                16, 1792, 5120, [32, 32], device=torch.device("cuda:0")
            )
            assert use_hopper_fp8_block32_gemv(
                16, 1792, 5120, [32, 32], device=torch.device("cuda:1")
            )
    finally:
        for cache in caches:
            cache.cache_clear()

    # Block-128 GEMV K=5120 support (SM90 only, M<=8, N<=8192).
    with monkeypatch.context() as mp:
        if torch.cuda.is_available():
            mp.setattr(block128_mod, "_is_sm90", lambda _idx: True)
        assert use_hopper_fp8_block_gemv(1, 4096, 5120, [128, 128])
        assert use_hopper_fp8_block_gemv(8, 8192, 5120, [128, 128])
        assert not use_hopper_fp8_block_gemv(9, 4096, 5120, [128, 128])
        assert not use_hopper_fp8_block_gemv(4, 10240, 5120, [128, 128])

    # K=5120 stays off on non-SM90 (e.g. SM89 auto decode).
    if torch.cuda.is_available():
        monkeypatch.setattr(block128_mod, "_is_sm90", lambda _idx: False)
        assert not use_hopper_fp8_block_gemv(4, 7168, 5120, [128, 128])


def test_hopper_fp8_gemv_respects_deterministic_mode(monkeypatch):
    from sglang.srt.layers.quantization import fp8_utils, mxfp8_input

    monkeypatch.setattr(
        fp8_utils.envs.SGLANG_ENABLE_FP8_BLOCK_GEMV, "get", lambda: True
    )
    monkeypatch.setattr(
        fp8_utils, "get_platform", lambda: type("P", (), {"is_sm90": True})()
    )
    monkeypatch.setattr(mxfp8_input, "batch_invariant_or_deterministic", lambda: False)
    assert fp8_utils._fp8_block_gemv_enabled()

    monkeypatch.setattr(mxfp8_input, "batch_invariant_or_deterministic", lambda: True)
    assert not fp8_utils._fp8_block_gemv_enabled()


@pytest.mark.usefixtures("cuda_sm90")
@pytest.mark.parametrize("m", [1, 8])
@pytest.mark.parametrize("n", [2048, 5120])
def test_hopper_fp8_block128_gemv_k5120_parity(m, n):
    k = 5120
    g = torch.Generator(device="cuda").manual_seed(m * 71 + n)
    xq = (2.0 * torch.randn((m, k), device="cuda", generator=g)).to(torch.float8_e4m3fn)
    wq = (2.0 * torch.randn((n, k), device="cuda", generator=g)).to(torch.float8_e4m3fn)
    xs = (
        (
            torch.randint(
                121, 127, (m, k // 128), device="cuda", dtype=torch.int32, generator=g
            )
            << 23
        )
        .view(torch.float32)
        .contiguous()
    )
    ws = (
        (
            torch.randint(
                121,
                127,
                ((n + 127) // 128, k // 128),
                device="cuda",
                dtype=torch.int32,
                generator=g,
            )
            << 23
        )
        .view(torch.float32)
        .contiguous()
    )

    out = hopper_fp8_block_gemv(xq, xs, wq, ws)
    x_deq = xq.double() * xs.double().repeat_interleave(128, dim=1)
    w_deq = wq.double() * ws.double().repeat_interleave(128, dim=0)[
        :n
    ].repeat_interleave(128, dim=1)
    ref = (x_deq @ w_deq.T).bfloat16()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
