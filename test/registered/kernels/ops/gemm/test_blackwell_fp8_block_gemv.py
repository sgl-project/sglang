"""Tests for Blackwell (SM10x) W8A8 UE8M0 block-FP8 small-M GEMV and dense W8A16 dispatch."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import get_ci_test_range, is_hip_runtime
from sglang.kernels.ops.gemm.blackwell_fp8_block_gemv import (
    blackwell_fp8_block_gemv,
    use_blackwell_fp8_block_gemv,
)
from sglang.kernels.ops.gemm.dsv3_fused_a_gemm import dsv3_fused_a_gemm_fp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(est_time=45, stage="base-c", runner_config="4-gpu-gb300")


@pytest.fixture
def cuda_sm10x():
    if not torch.cuda.is_available() or is_hip_runtime():
        pytest.skip("CUDA required")
    if not current_arch().is_sm(10):
        pytest.skip("SM10x required")


def _pack_ue8m0(exponents: torch.Tensor, mn: int, col_major_pad4: bool = False):
    """Build packed UE8M0 int32 scales with 0xFF-poisoned unused K tail bytes."""
    k_blocks = exponents.shape[1]
    padded_k = (k_blocks + 3) // 4 * 4
    n_words = padded_k // 4
    padded = torch.full((mn, padded_k), 255, device="cuda", dtype=torch.uint8)
    if exponents.shape[0] == mn:
        padded[:, :k_blocks] = exponents.to(torch.uint8)
    else:
        padded[:, :k_blocks] = exponents.repeat_interleave(128, dim=0)[:mn].to(
            torch.uint8
        )
    packed = padded.view(torch.int32)
    col_stride = ((mn + 3) // 4) * 4 if col_major_pad4 else mn
    storage = torch.full((n_words, col_stride), -1, device="cuda", dtype=torch.int32)
    view = torch.as_strided(storage, (mn, n_words), (1, col_stride))
    view.copy_(packed)
    return view


def _make_w8a8_case(m: int, n: int, k: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    xq = (4.0 * torch.randn((m, k), device="cuda", generator=g)).to(torch.float8_e4m3fn)
    wq = (4.0 * torch.randn((n, k), device="cuda", generator=g)).to(torch.float8_e4m3fn)
    k_blocks = k // 128
    x_exp = torch.randint(
        120, 127, (m, k_blocks), device="cuda", dtype=torch.int32, generator=g
    )
    w_exp = torch.randint(
        120,
        127,
        ((n + 127) // 128, k_blocks),
        device="cuda",
        dtype=torch.int32,
        generator=g,
    )
    xs = _pack_ue8m0(x_exp, mn=m, col_major_pad4=True)
    ws = _pack_ue8m0(w_exp, mn=n, col_major_pad4=False)
    x_sf = (x_exp << 23).view(torch.float32).double().repeat_interleave(128, dim=1)
    w_sf = (
        (w_exp << 23)
        .view(torch.float32)
        .double()
        .repeat_interleave(128, dim=0)[:n]
        .repeat_interleave(128, dim=1)
    )
    ref = ((xq.double() * x_sf) @ (wq.double() * w_sf).T).bfloat16()
    return xq, xs, wq, ws, ref


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize("m", get_ci_test_range([1, 2, 4, 7, 8, 9, 13, 16], [1, 8, 16]))
@pytest.mark.parametrize(
    "n,k",
    [
        (16, 128),  # minimal shape + poisoned tail bytes
        (144, 640),  # non-128-multiple N + non-512-multiple K
        (1280, 5120),  # Qwen3-32B qkv_proj TP8 (cluster split-K)
        (1536, 4096),  # Qwen3-8B qkv_proj TP4
        (1792, 5120),  # Qwen3-14B qkv_proj TP4
        (2560, 5120),  # Qwen3-32B qkv_proj TP4
        (5120, 1024),  # Qwen3-32B o_proj TP8 (wide N, split=1)
        (5120, 2048),  # Qwen3-32B o_proj TP4
        (5120, 3200),  # Qwen3-32B down_proj TP8
        (5120, 6400),  # Qwen3-32B down_proj TP4
        (6400, 5120),  # Qwen3-32B gate_up_proj TP8
    ],
)
def test_blackwell_fp8_block_gemv_parity(m, n, k):
    xq, xs, wq, ws, ref = _make_w8a8_case(m, n, k, seed=m * 31 + n + k)
    out = torch.empty_like(ref)
    res = blackwell_fp8_block_gemv(xq, xs, wq, ws, out=out)
    assert res is out
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize("m", [3, 12])
def test_blackwell_fp8_block_gemv_16b_not_32b_aligned(m):
    """16-byte aligned (but not 32-byte aligned) pointers cleanly take the 128-bit fallback."""
    n, k = 1280, 5120
    xq, xs, wq, ws, ref = _make_w8a8_case(m, n, k, seed=7)
    xq_pad = torch.empty(xq.numel() + 16, device="cuda", dtype=torch.float8_e4m3fn)
    xq_16 = xq_pad[16:].view_as(xq)
    xq_16.copy_(xq)
    assert xq_16.data_ptr() % 16 == 0 and xq_16.data_ptr() % 32 != 0

    wq_pad = torch.empty(wq.numel() + 16, device="cuda", dtype=torch.float8_e4m3fn)
    wq_16 = wq_pad[16:].view_as(wq)
    wq_16.copy_(wq)
    assert wq_16.data_ptr() % 16 == 0 and wq_16.data_ptr() % 32 != 0

    out = blackwell_fp8_block_gemv(xq_16, xs, wq_16, ws)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.usefixtures("cuda_sm10x")
def test_blackwell_fp8_block_gemv_strided_scales_and_compile():
    m, n, k = 9, 144, 640
    xq, xs, wq, ws, ref = _make_w8a8_case(m, n, k, seed=19)
    xs_big = torch.empty(
        (xs.shape[0] * 2, xs.shape[1] * 3), device="cuda", dtype=torch.int32
    )
    xs_strided = xs_big[::2, ::3]
    xs_strided.copy_(xs)
    ws_big = torch.empty(
        (ws.shape[0] * 2, ws.shape[1] * 3), device="cuda", dtype=torch.int32
    )
    ws_strided = ws_big[::2, ::3]
    ws_strided.copy_(ws)

    compiled = torch.compile(blackwell_fp8_block_gemv, backend="eager", fullgraph=True)
    out = compiled(xq, xs_strided, wq, ws_strided)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.usefixtures("cuda_sm10x")
def test_blackwell_fp8_block_gemv_rejects_bad_inputs():
    xq, xs, wq, ws, _ = _make_w8a8_case(4, 128, 256, seed=3)
    with pytest.raises(RuntimeError, match="num_tokens"):
        blackwell_fp8_block_gemv(xq[:0], xs[:0], wq, ws)
    xq17, xs17, _, _, _ = _make_w8a8_case(17, 128, 256, seed=4)
    with pytest.raises(RuntimeError, match="num_tokens"):
        blackwell_fp8_block_gemv(xq17, xs17, wq, ws)
    with pytest.raises(RuntimeError, match="positive"):
        blackwell_fp8_block_gemv(xq, xs[:1].expand_as(xs), wq, ws)
    with pytest.raises(RuntimeError, match="positive"):
        blackwell_fp8_block_gemv(xq, xs, wq, ws[:1].expand_as(ws))


@triton.jit
def _late_quant_writer(
    src_q, dst_q, src_s, dst_s, n_q, n_s, one, zero, spin, BLOCK: tl.constexpr
):
    tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask_q = offs < n_q
    v = tl.load(src_q + offs, mask=mask_q, other=0.0).to(tl.float32)
    for _ in range(spin):
        v = v * one + zero
    tl.store(dst_q + offs, v.to(tl.float8e4nv), mask=mask_q)
    mask_s = offs < n_s
    sv = tl.load(src_s + offs, mask=mask_s, other=0)
    tl.store(dst_s + offs, sv, mask=mask_s)


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize("n,k", [(2560, 5120), (5120, 2048)])
def test_blackwell_fp8_block_gemv_waits_for_pdl_producer(n, k):
    """In a CUDA Graph behind a late-writing PDL producer, GEMV reads the fresh xq and xs."""
    m = 6
    src_q, src_s, wq, ws, _ = _make_w8a8_case(m, n, k, seed=101)
    act_q = torch.zeros_like(src_q)
    act_s_raw = torch.zeros(
        (src_s.shape[1], ((m + 3) // 4) * 4), device="cuda", dtype=torch.int32
    )
    act_s = torch.as_strided(act_s_raw, src_s.shape, (1, ((m + 3) // 4) * 4))
    src_s_flat = torch.zeros_like(act_s_raw)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    def step():
        grid = (triton.cdiv(max(act_q.numel(), act_s_raw.numel()), 1024),)
        _late_quant_writer[grid](
            src_q,
            act_q,
            src_s_flat,
            act_s_raw,
            act_q.numel(),
            act_s_raw.numel(),
            1.0,
            0.0,
            16384,
            BLOCK=1024,
            launch_pdl=True,
        )
        blackwell_fp8_block_gemv(act_q, act_s, wq, ws, out=out)

    src_s_flat[:, :m].copy_(src_s.T)
    step()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)

    for seed in range(4):
        new_q, new_s, _, _, _ = _make_w8a8_case(m, n, k, seed=200 + seed)
        src_q.copy_(new_q)
        src_s_flat[:, :m].copy_(new_s.T)
        graph.replay()
        torch.cuda.synchronize()
        ref = blackwell_fp8_block_gemv(act_q, act_s, wq, ws)
        torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)


@pytest.mark.usefixtures("cuda_sm10x")
def test_deepgemm_linear_dispatches_blackwell_gemv_and_respects_guards(monkeypatch):
    from sglang.kernels.ops.gemm import blackwell_fp8_block_gemv as gemv_mod
    from sglang.srt.layers.quantization import fp8_utils

    m, n, k = 4, 2560, 5120
    xq, xs, wq, ws, ref = _make_w8a8_case(m, n, k, seed=55)
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)

    # Auto dispatch is restricted to SM103 (B300); SM100 (B200) stays on DeepGEMM.
    monkeypatch.setattr(
        gemv_mod,
        "current_arch",
        lambda: SimpleNamespace(
            is_sm=lambda maj, minor=None: maj == 10 and minor in (None, 0)
        ),
    )
    assert not use_blackwell_fp8_block_gemv(m, n, k, [128, 128])
    monkeypatch.setattr(
        gemv_mod,
        "current_arch",
        lambda: SimpleNamespace(
            is_sm=lambda maj, minor=None: maj == 10 and minor in (None, 3)
        ),
    )

    called = {"count": 0}
    real_gemv = fp8_utils.blackwell_fp8_block_gemv

    def spy(*args, **kwargs):
        called["count"] += 1
        return real_gemv(*args, **kwargs)

    monkeypatch.setattr(fp8_utils, "blackwell_fp8_block_gemv", spy)
    monkeypatch.setattr(
        fp8_utils,
        "get_fp8_gemm_runner_backend",
        lambda: fp8_utils.Fp8GemmRunnerBackend.AUTO,
    )
    monkeypatch.setattr(fp8_utils, "_deterministic_inference_enabled", lambda: False)
    monkeypatch.setattr(fp8_utils, "is_batch_invariant_mode_enabled", lambda: False)

    # Kernel registry lookup must resolve to the JIT op.
    from sglang.kernels import KernelBackend, select_kernel

    spec = select_kernel("gemm.blackwell_fp8_block_gemv", backend=KernelBackend.JIT)
    assert spec.load() is real_gemv

    out_buf = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    res = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
        xq, wq, [128, 128], ws, input_scale=xs, bias=bias, output=out_buf
    )
    assert called["count"] == 1
    assert res is out_buf
    torch.testing.assert_close(
        res, (ref.float() + bias.float()).bfloat16(), rtol=1e-2, atol=2e-2
    )

    # Explicit --fp8-gemm-backend deep_gemm must bypass the GEMV.
    monkeypatch.setattr(
        fp8_utils,
        "get_fp8_gemm_runner_backend",
        lambda: fp8_utils.Fp8GemmRunnerBackend.DEEP_GEMM,
    )
    assert not fp8_utils._use_blackwell_fp8_block_gemv(m, wq, ws, [128, 128])

    # Deterministic and batch-invariant modes must bypass the GEMV.
    monkeypatch.setattr(
        fp8_utils,
        "get_fp8_gemm_runner_backend",
        lambda: fp8_utils.Fp8GemmRunnerBackend.AUTO,
    )
    monkeypatch.setattr(fp8_utils, "_deterministic_inference_enabled", lambda: True)
    assert not fp8_utils._use_blackwell_fp8_block_gemv(m, wq, ws, [128, 128])
    monkeypatch.setattr(fp8_utils, "_deterministic_inference_enabled", lambda: False)
    monkeypatch.setattr(fp8_utils, "is_batch_invariant_mode_enabled", lambda: True)
    assert not fp8_utils._use_blackwell_fp8_block_gemv(m, wq, ws, [128, 128])

    # Weight size envelope: 12800x5120 (65.5 MiB) excluded; 5120x6400 (32.8 MiB) included for M<=8 only.
    assert not use_blackwell_fp8_block_gemv(4, 12800, 5120, [128, 128])
    assert use_blackwell_fp8_block_gemv(8, 5120, 6400, [128, 128])
    assert not use_blackwell_fp8_block_gemv(9, 5120, 6400, [128, 128])
    assert use_blackwell_fp8_block_gemv(16, 2560, 5120, [128, 128])
    assert use_blackwell_fp8_block_gemv(16, 5120, 2048, [128, 128])


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize(
    "n,k,max_m",
    [
        (5120, 1024, 16),
        (5120, 1280, 16),
        (5120, 2048, 16),
        (4096, 1024, 16),
        (4096, 4096, 16),
        (8192, 2048, 16),
        (5120, 4096, 16),
        (5120, 8192, 8),
    ],
)
def test_sm103_dense_o_proj_w8a16_dispatch_and_parity(monkeypatch, n, k, max_m):
    from sglang.kernels.ops.gemm import fused_a_gemm as dispatch

    torch.manual_seed(n + k)
    x = torch.randn((max_m + 1, k), device="cuda", dtype=torch.bfloat16)
    w = (8.0 * torch.randn((n, k), device="cuda")).to(torch.float8_e4m3fn)
    w_exp = torch.randint(
        120, 126, ((n + 127) // 128, k // 128), device="cuda", dtype=torch.int32
    )
    ws = _pack_ue8m0(w_exp, mn=n, col_major_pad4=False)
    eff_w = w.double() * (w_exp << 23).view(torch.float32).double().repeat_interleave(
        128, dim=0
    )[:n].repeat_interleave(128, dim=1)
    # Test both sides of the tokens <= 8 vs > 8 config crossover (notably 5120x2048 & 5120x4096)
    # as well as the max_m upper bound.
    test_ms = (8, 9, max_m) if max_m > 8 else (1, 8)
    for m_cur in dict.fromkeys(test_ms):
        ref = (x[:m_cur].double() @ eff_w.T).bfloat16()
        out = dsv3_fused_a_gemm_fp8(x[:m_cur], w, ws)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)

    # Also validate wide dynamic-range finite FP16-safe activations (large magnitude, tiny
    # positive values, and an exact zero row at index 3) on the config-switching shapes.
    if (n, k) in ((5120, 2048), (5120, 4096)):
        x_edge = torch.zeros((9, k), device="cuda", dtype=torch.bfloat16)
        x_edge[0].fill_(128.0)
        x_edge[1].fill_(-128.0)
        x_edge[2].fill_(1e-3)
        # Keep row 3 strictly zero so both M=8 and M=9 verify exact zero-row preservation.
        x_edge[4:] = x[:5]
        for m_cur in (8, 9):
            ref_e = (x_edge[:m_cur].double() @ eff_w.T).bfloat16()
            out_e = dsv3_fused_a_gemm_fp8(x_edge[:m_cur], w, ws)
            assert torch.count_nonzero(out_e[3]).item() == 0
            torch.testing.assert_close(out_e, ref_e, rtol=2e-2, atol=2e-2)

    layer = SimpleNamespace(
        weight=w,
        weight_scale_inv=ws,
        bias=None,
        small_m_w8a16=True,
        small_m_w8a16_max_tokens=0,
    )
    from sglang.kernels.arch._cuda import CudaArch

    sm103 = CudaArch()
    sm103.props = SimpleNamespace(major=10, minor=3)
    monkeypatch.setattr(dispatch, "current_arch", lambda: sm103)
    layer.small_m_w8a16_max_tokens = dispatch.fp8_small_m_max_tokens(layer)
    assert layer.small_m_w8a16_max_tokens == max_m
    # Cached cutoff is reused without re-inspecting device arch or weight shape.
    sm0 = CudaArch()
    sm0.props = SimpleNamespace(major=0, minor=0)
    monkeypatch.setattr(dispatch, "current_arch", lambda: sm0)
    assert dispatch.fp8_small_m_max_tokens(layer) == max_m
    assert (
        dispatch.fp8_small_m_linear(
            x[:max_m], w, ws, max_tokens=layer.small_m_w8a16_max_tokens
        )
        is not None
    )
    assert (
        dispatch.fp8_small_m_linear(
            x[: max_m + 1], w, ws, max_tokens=layer.small_m_w8a16_max_tokens
        )
        is None
    )

    # Upstream BF16 preference must agree with the per-shape small-M token budget.
    from sglang.srt.layers.quantization import fp8_activation

    monkeypatch.setattr(
        fp8_activation, "get_forward", lambda: SimpleNamespace(sp_active=False)
    )
    assert fp8_activation.deepgemm_prefers_bf16_input(layer, max_m)
    assert not fp8_activation.deepgemm_prefers_bf16_input(layer, max_m + 1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
