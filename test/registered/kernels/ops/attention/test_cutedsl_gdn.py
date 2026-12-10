"""Tests for CuTe DSL fused sigmoid gating delta rule kernel (GDN)."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

try:
    import cutlass  # noqa: F401

    from sglang.kernels.ops.attention import cutedsl_gdn, cutedsl_kda

    CUTEDSL_AVAILABLE = True
except ImportError:
    CUTEDSL_AVAILABLE = False
    cutedsl_gdn = cutedsl_kda = None

try:
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def run_triton_kernel(
    A_log, dt_bias, q, k, v, a, b, initial_state, indices, scale, cu_seqlens=None
):
    return fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=b,
        initial_state_source=initial_state,
        initial_state_indices=indices,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
@pytest.mark.parametrize("pool_view", ["4d", "1d"])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize(("B", "V"), [(8, 64), (16, 128), (128, 128)])
def test_cutedsl_gdn_precision(B: int, V: int, varlen: bool, pool_view: str):
    """CuTe DSL decode must read and update the Triton [pool, HV, V, K] state pool."""
    torch.manual_seed(2025)
    T, H, K, HV = 1, 16, 128, 32
    scale = K**-0.5
    lead = (1, B) if varlen else (B, T)
    gate_shape = (B, HV) if varlen else (B, T, HV)

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device="cuda")
    pool_size = 2 * B + 1
    indices = torch.randperm(pool_size, device="cuda")[:B].to(torch.int32)
    indices[B // 2] = -1
    valid = indices >= 0
    cu_seqlens = (
        torch.arange(B + 1, dtype=torch.int32, device="cuda") if varlen else None
    )
    state_cutedsl = torch.randn(pool_size, HV, V, K, dtype=torch.float32, device="cuda")
    state_triton = state_cutedsl.clone()
    pool = state_cutedsl.view(-1) if pool_view == "1d" else state_cutedsl

    for _ in range(3):
        a = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
        q = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(*lead, HV, V, dtype=torch.bfloat16, device="cuda")

        out_cutedsl = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
            A_log, dt_bias, q, k, v, a, b, pool, indices, cu_seqlens, scale=scale
        )
        out_triton = run_triton_kernel(
            A_log, dt_bias, q, k, v, a, b, state_triton, indices, scale, cu_seqlens
        )

        torch.testing.assert_close(
            out_cutedsl.reshape(B, HV, V)[valid].float(),
            out_triton.reshape(B, HV, V)[valid].float(),
            atol=1e-3,
            rtol=1e-2,
        )
        torch.testing.assert_close(state_cutedsl, state_triton, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
@pytest.mark.parametrize("dt_bias_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("B", [16, 64])
def test_cutedsl_gdn_dt_bias_dtypes(B: int, varlen: bool, dt_bias_dtype: torch.dtype):
    """Support both BF16 and FP32 dt_bias without silent bit reinterpretation."""
    torch.manual_seed(2026)
    T, H, K, V, HV = 1, 16, 128, 128, 32
    scale = K**-0.5
    lead = (1, B) if varlen else (B, T)
    gate_shape = (B, HV) if varlen else (B, T, HV)

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=dt_bias_dtype, device="cuda")
    pool_size = 2 * B + 1
    indices = torch.randperm(pool_size, device="cuda")[:B].to(torch.int32)
    indices[B // 2] = -1
    valid = indices >= 0
    cu_seqlens = (
        torch.arange(B + 1, dtype=torch.int32, device="cuda") if varlen else None
    )
    state_cutedsl = torch.randn(pool_size, HV, V, K, dtype=torch.float32, device="cuda")
    state_triton = state_cutedsl.clone()
    untouched_mask = torch.ones(pool_size, dtype=torch.bool, device="cuda")
    untouched_mask[indices[valid].long()] = False
    untouched_ref = state_cutedsl[untouched_mask].clone()

    for _ in range(2):
        a = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
        q = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(*lead, HV, V, dtype=torch.bfloat16, device="cuda")

        out_cutedsl = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
            A_log,
            dt_bias,
            q,
            k,
            v,
            a,
            b,
            state_cutedsl,
            indices,
            cu_seqlens,
            scale=scale,
        )
        out_triton = run_triton_kernel(
            A_log, dt_bias, q, k, v, a, b, state_triton, indices, scale, cu_seqlens
        )

        assert torch.isfinite(out_cutedsl.reshape(B, HV, V)[valid]).all()
        assert torch.isfinite(state_cutedsl).all()
        # Untouched pool slots must remain bit-identical (guards against OOB writes).
        torch.testing.assert_close(
            state_cutedsl[untouched_mask], untouched_ref, atol=0, rtol=0
        )
        torch.testing.assert_close(
            out_cutedsl.reshape(B, HV, V)[valid].float(),
            out_triton.reshape(B, HV, V)[valid].float(),
            atol=1e-3,
            rtol=1e-2,
        )
        torch.testing.assert_close(state_cutedsl, state_triton, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dt_bias_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("B", [16, 64])
def test_cutedsl_gdn_state_and_dt_bias_dtypes(
    B: int, varlen: bool, dt_bias_dtype: torch.dtype, state_dtype: torch.dtype
):
    """Support BF16/FP16 state pools and FP32/BF16 dt_bias without silent corruption."""
    torch.manual_seed(2026)
    T, H, K, V, HV = 1, 16, 128, 128, 32
    scale = K**-0.5
    lead = (1, B) if varlen else (B, T)
    gate_shape = (B, HV) if varlen else (B, T, HV)

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=dt_bias_dtype, device="cuda")
    pool_size = 2 * B + 1
    indices = torch.randperm(pool_size, device="cuda")[:B].to(torch.int32)
    indices[B // 2] = -1
    valid = indices >= 0
    cu_seqlens = (
        torch.arange(B + 1, dtype=torch.int32, device="cuda") if varlen else None
    )
    state_cutedsl = torch.randn(pool_size, HV, V, K, dtype=state_dtype, device="cuda")
    state_triton = state_cutedsl.clone()
    untouched_mask = torch.ones(pool_size, dtype=torch.bool, device="cuda")
    untouched_mask[indices[valid].long()] = False
    untouched_ref = state_cutedsl[untouched_mask].clone()

    for _ in range(2):
        a = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
        q = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(*lead, HV, V, dtype=torch.bfloat16, device="cuda")

        out_cutedsl = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
            A_log,
            dt_bias,
            q,
            k,
            v,
            a,
            b,
            state_cutedsl,
            indices,
            cu_seqlens,
            scale=scale,
        )
        out_triton = run_triton_kernel(
            A_log, dt_bias, q, k, v, a, b, state_triton, indices, scale, cu_seqlens
        )

        assert torch.isfinite(out_cutedsl.reshape(B, HV, V)[valid]).all()
        assert torch.isfinite(state_cutedsl).all()
        # Untouched pool slots must remain bit-identical (guards against OOB writes).
        torch.testing.assert_close(
            state_cutedsl[untouched_mask], untouched_ref, atol=0, rtol=0
        )
        atol = 2e-2 if state_dtype == torch.bfloat16 else 5e-3
        rtol = 2e-2 if state_dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(
            out_cutedsl.reshape(B, HV, V)[valid].float(),
            out_triton.reshape(B, HV, V)[valid].float(),
            atol=atol,
            rtol=rtol,
        )
        torch.testing.assert_close(
            state_cutedsl.float(), state_triton.float(), atol=atol, rtol=rtol
        )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
@pytest.mark.parametrize(
    ("B", "state_dtype"), [(8, torch.float32), (64, torch.float32), (8, torch.bfloat16)]
)
def test_cutedsl_gdn_strided_pool_and_split_ab(B: int, state_dtype: torch.dtype):
    """Envelope-strided state pools and non-contiguous split a/b must match Triton."""
    torch.manual_seed(2027)
    H, K, V, HV = 16, 128, 128, 32
    scale = K**-0.5
    pool_size = B + 12
    extra_pad = 128  # extra elements per slot so stride(0) > HV * V * K

    raw_backing = torch.randn(
        pool_size, HV * V * K + extra_pad, dtype=state_dtype, device="cuda"
    )
    pad_ref = raw_backing[:, HV * V * K :].clone()
    state_cutedsl = raw_backing[:, : HV * V * K].view(pool_size, HV, V, K)
    assert state_cutedsl.stride(0) == HV * V * K + extra_pad
    state_triton = state_cutedsl.clone()

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    indices = torch.randperm(pool_size, device="cuda")[:B].to(torch.int32)
    cu_seqlens = torch.arange(B + 1, dtype=torch.int32, device="cuda")

    mixed_ba = torch.randn(B, 2 * HV, dtype=torch.bfloat16, device="cuda")
    b, a = mixed_ba.split([HV, HV], dim=-1)
    assert not a.is_contiguous() and not b.is_contiguous()
    q = torch.randn(1, B, H, K, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, B, H, K, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(1, B, HV, V, dtype=torch.bfloat16, device="cuda")

    out_cutedsl = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log, dt_bias, q, k, v, a, b, state_cutedsl, indices, cu_seqlens, scale=scale
    )
    out_triton = run_triton_kernel(
        A_log, dt_bias, q, k, v, a, b, state_triton, indices, scale, cu_seqlens
    )

    torch.testing.assert_close(raw_backing[:, HV * V * K :], pad_ref, atol=0, rtol=0)
    is_bf16 = state_dtype == torch.bfloat16
    torch.testing.assert_close(
        out_cutedsl.float(),
        out_triton.float(),
        atol=2e-2 if is_bf16 else 1e-3,
        rtol=2e-2 if is_bf16 else 1e-2,
    )
    state_tol = 2e-2 if is_bf16 else 1e-4
    torch.testing.assert_close(
        state_cutedsl, state_triton, atol=state_tol, rtol=state_tol
    )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cutedsl_gdn_fp16_inputs_and_cuda_graph(state_dtype: torch.dtype):
    """FP16 inputs/outputs and CUDA Graph capture/replay must match Triton (H=16, HV=48)."""
    torch.manual_seed(2028)
    B, H, K, V, HV = 16, 16, 128, 128, 48
    scale = K**-0.5
    pool_size = 2 * B + 2

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    indices = torch.randperm(pool_size, device="cuda")[:B].to(torch.int32)
    cu_seqlens = torch.arange(B + 1, dtype=torch.int32, device="cuda")

    q = torch.randn(1, B, H, K, dtype=torch.float16, device="cuda")
    k = torch.randn(1, B, H, K, dtype=torch.float16, device="cuda")
    v = torch.randn(1, B, HV, V, dtype=torch.float16, device="cuda")
    a = torch.randn(B, HV, dtype=torch.float16, device="cuda")
    b = torch.randn(B, HV, dtype=torch.float16, device="cuda")

    state_init = (
        torch.randn(pool_size, HV, V, K, dtype=state_dtype, device="cuda") * 0.2
    )
    state_cutedsl = state_init.clone()
    state_triton = state_init.clone()

    # Warmup compile before CUDA Graph capture.
    out_warmup = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log, dt_bias, q, k, v, a, b, state_cutedsl, indices, cu_seqlens, scale=scale
    )
    assert out_warmup.dtype == torch.float16
    state_cutedsl.copy_(state_init)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
            A_log,
            dt_bias,
            q,
            k,
            v,
            a,
            b,
            state_cutedsl,
            indices,
            cu_seqlens,
            scale=scale,
        )
    g.replay()
    torch.cuda.synchronize()

    out_triton = run_triton_kernel(
        A_log, dt_bias, q, k, v, a, b, state_triton, indices, scale, cu_seqlens
    )
    state_atol, state_rtol = {
        torch.float32: (1e-4, 1e-4),
        torch.bfloat16: (2e-2, 2e-2),
        torch.float16: (5e-3, 1e-2),
    }[state_dtype]
    torch.testing.assert_close(
        out_graph.float(),
        out_triton.float(),
        atol=max(1e-3, state_atol),
        rtol=max(1e-2, state_rtol),
    )
    torch.testing.assert_close(
        state_cutedsl, state_triton, atol=state_atol, rtol=state_rtol
    )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
@pytest.mark.parametrize("indices_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("B", [8, 64])
def test_cutedsl_gdn_indices_dtype(B: int, varlen: bool, indices_dtype: torch.dtype):
    """Both int32 and int64 initial_state_indices must update exact target slots."""
    torch.manual_seed(2029)
    H, K, V, HV = 16, 128, 128, 32
    scale = K**-0.5
    pool_size = 2 * B + 2

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    indices = torch.randperm(pool_size, device="cuda")[:B].to(indices_dtype)
    indices[B // 2] = -1
    valid = indices >= 0
    cu_seqlens = (
        torch.arange(B + 1, dtype=torch.int32, device="cuda") if varlen else None
    )
    lead = (1, B) if varlen else (B, 1)
    gate_shape = (B, HV) if varlen else (B, 1, HV)

    q = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(*lead, H, K, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(*lead, HV, V, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")

    state_cutedsl = torch.randn(pool_size, HV, V, K, dtype=torch.float32, device="cuda")
    state_triton = state_cutedsl.clone()
    untouched = torch.ones(pool_size, dtype=torch.bool, device="cuda")
    untouched[indices[valid].long()] = False
    untouched_ref = state_cutedsl[untouched].clone()

    out_cutedsl = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log, dt_bias, q, k, v, a, b, state_cutedsl, indices, cu_seqlens, scale=scale
    )
    out_triton = run_triton_kernel(
        A_log, dt_bias, q, k, v, a, b, state_triton, indices, scale, cu_seqlens
    )

    torch.testing.assert_close(state_cutedsl[untouched], untouched_ref, atol=0, rtol=0)
    torch.testing.assert_close(
        out_cutedsl.reshape(B, HV, V)[valid].float(),
        out_triton.reshape(B, HV, V)[valid].float(),
        atol=1e-3,
        rtol=1e-2,
    )
    torch.testing.assert_close(state_cutedsl, state_triton, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("B", [8, 64])
def test_cutedsl_gdn_output_store_precision(B: int, varlen: bool, dtype: torch.dtype):
    """The output store must avoid an intermediate BF16 rounding step."""
    H, HV, K, V = 1, 1, 128, 128
    lead = (1, B) if varlen else (B, 1)
    gate_shape = (B, HV) if varlen else (B, 1, HV)
    inputs = dict(dtype=dtype, device="cuda")
    value = 1.005859375  # Exact FP16; BF16 rounds to 1.0078125.
    # With k=0 and g=0.5, constant state and normalized q=1 yield value.
    state = torch.full((B, HV, V, K), 2 * value, device="cuda")
    out = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log=torch.zeros(HV, dtype=torch.float32, device="cuda"),
        dt_bias=torch.zeros(HV, **inputs),
        q=torch.ones(*lead, H, K, **inputs),
        k=torch.zeros(*lead, H, K, **inputs),
        v=torch.zeros(*lead, HV, V, **inputs),
        a=torch.zeros(*gate_shape, **inputs),
        b=torch.zeros(*gate_shape, **inputs),
        initial_state_source=state,
        initial_state_indices=torch.arange(B, dtype=torch.int32, device="cuda"),
        cu_seqlens=(
            torch.arange(B + 1, dtype=torch.int32, device="cuda") if varlen else None
        ),
    )
    assert out.dtype == dtype
    assert out.shape == (*lead, HV, V)
    # Allow FP32 math error, but not the 0.001953125 BF16 rounding error.
    torch.testing.assert_close(out, torch.full_like(out, value), atol=1e-5, rtol=0)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
def test_cutedsl_gdn_unaligned_contiguous_qk_views():
    """Contiguous Q/K views with a 2-byte offset must match aligned copies."""
    torch.manual_seed(2029)
    B, H, K, V, HV = 4, 16, 128, 128, 32
    fp16 = dict(dtype=torch.float16, device="cuda")

    q_buf = torch.randn(B * H * K + 1, **fp16)
    k_buf = torch.randn(B * H * K + 1, **fp16)
    q_unaligned = q_buf[1:].view(B, 1, H, K)
    k_unaligned = k_buf[1:].view(B, 1, H, K)
    assert q_unaligned.is_contiguous() and q_unaligned.data_ptr() % 16 != 0
    assert k_unaligned.is_contiguous() and k_unaligned.data_ptr() % 16 != 0

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    v = torch.randn(B, 1, HV, V, **fp16)
    a = torch.randn(B, 1, HV, **fp16)
    b = torch.randn(B, 1, HV, **fp16)
    indices = torch.arange(B, dtype=torch.int32, device="cuda")
    state_aligned = torch.randn(B, HV, V, K, **fp16)
    state_unaligned = state_aligned.clone()

    out_aligned = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log,
        dt_bias,
        q_unaligned.clone(),
        k_unaligned.clone(),
        v,
        a,
        b,
        state_aligned,
        indices,
    )
    out_unaligned = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log, dt_bias, q_unaligned, k_unaligned, v, a, b, state_unaligned, indices
    )
    torch.testing.assert_close(out_unaligned, out_aligned, atol=0, rtol=0)
    torch.testing.assert_close(state_unaligned, state_aligned, atol=0, rtol=0)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.parametrize(
    ("state_dtype", "pool_heads", "error"),
    [
        (torch.float64, 32, "initial_state_source dtypes"),
        (torch.float32, 16, "initial_state_source shape"),
    ],
)
def test_cutedsl_gdn_rejects_invalid_state_pool(state_dtype, pool_heads, error):
    B, H, K, V, HV = 2, 16, 128, 128, 32
    bf16 = dict(dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match=error):
        cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
            A_log=torch.zeros(HV, dtype=torch.float32, device="cuda"),
            dt_bias=torch.zeros(HV, **bf16),
            q=torch.zeros(B, 1, H, K, **bf16),
            k=torch.zeros(B, 1, H, K, **bf16),
            v=torch.zeros(B, 1, HV, V, **bf16),
            a=torch.zeros(B, 1, HV, **bf16),
            b=torch.zeros(B, 1, HV, **bf16),
            initial_state_source=torch.zeros(
                B, pool_heads, V, K, dtype=state_dtype, device="cuda"
            ),
            initial_state_indices=torch.arange(B, dtype=torch.int32, device="cuda"),
        )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.parametrize("kernel", ["gdn", "kda"])
@pytest.mark.parametrize(
    "override",
    [
        {"scale": 1.0},
        {"use_qk_l2norm_in_kernel": False},
        {"softplus_beta": 2.0},
        {"softplus_threshold": 10.0},
    ],
)
def test_cutedsl_decode_rejects_uncompiled_constants(kernel: str, override: dict):
    """The decode kernels are compiled with fixed numerics; another value must raise
    instead of being silently ignored."""
    B, H, K, V, HV = 2, 16, 128, 128, 32
    gate_dim = (HV, K) if kernel == "kda" else (HV,)
    update = (
        cutedsl_kda.cutedsl_fused_sigmoid_gating_kda_update
        if kernel == "kda"
        else cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update
    )
    bf16 = dict(dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="only supports"):
        update(
            A_log=torch.zeros(HV, dtype=torch.float32, device="cuda"),
            dt_bias=torch.zeros(*gate_dim, **bf16),
            q=torch.zeros(B, 1, H, K, **bf16),
            k=torch.zeros(B, 1, H, K, **bf16),
            v=torch.zeros(B, 1, HV, V, **bf16),
            a=torch.zeros(B, 1, *gate_dim, **bf16),
            b=torch.zeros(B, 1, HV, **bf16),
            initial_state_source=torch.zeros(B, HV, V, K, device="cuda"),
            initial_state_indices=torch.arange(B, dtype=torch.int32, device="cuda"),
            **override,
        )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.parametrize(
    ("N", "HV", "V", "state_dtype", "sm_major", "expected"),
    [
        (1, 32, 128, torch.float32, 9, 4),
        (1, 48, 128, torch.float32, 9, 8),
        (4, 32, 128, torch.float32, 9, 16),
        (8, 32, 128, torch.float32, 9, 16),
        (8, 32, 128, torch.float32, 10, 32),
        (1, 32, 128, torch.bfloat16, 9, 8),
        (4, 32, 128, torch.bfloat16, 9, 16),
        (8, 32, 128, torch.bfloat16, 9, 32),
        (16, 32, 128, torch.bfloat16, 9, 64),
        (8, 48, 128, torch.float16, 10, 64),
        (1, 32, 16, torch.float32, 10, 4),
        (1, 32, 16, torch.bfloat16, 10, 8),
    ],
)
def test_cutedsl_gdn_select_tile_v(N, HV, V, state_dtype, sm_major, expected):
    assert (
        cutedsl_gdn._select_tile_v(N, HV, V, state_dtype, sm_major=sm_major) == expected
    )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cutedsl_gdn_single_batch_parity(state_dtype: torch.dtype):
    """Exercise B=1, HV=32 decode tiles (tile_v=4 FP32, tile_v=8 16-bit) against Triton."""
    torch.manual_seed(2028)
    B, T, H, HV, K, V = 1, 1, 16, 32, 128, 128
    scale = K**-0.5

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(B, T, HV, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(B, T, HV, dtype=torch.bfloat16, device="cuda")

    state_cutedsl = torch.randn(4, HV, V, K, dtype=state_dtype, device="cuda")
    state_triton = state_cutedsl.clone()
    untouched_ref = state_cutedsl[1:].clone()
    indices = torch.tensor([0], dtype=torch.int32, device="cuda")

    out_cutedsl = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log, dt_bias, q, k, v, a, b, state_cutedsl, indices, scale=scale
    )
    out_triton = run_triton_kernel(
        A_log, dt_bias, q, k, v, a, b, state_triton, indices, scale
    )

    state_atol, state_rtol = {
        torch.float32: (1e-4, 1e-4),
        torch.bfloat16: (2e-2, 2e-2),
        torch.float16: (5e-3, 1e-2),
    }[state_dtype]
    torch.testing.assert_close(
        out_cutedsl.float(),
        out_triton.float(),
        atol=max(1e-3, state_atol),
        rtol=max(1e-2, state_rtol),
    )
    torch.testing.assert_close(
        state_cutedsl[0], state_triton[0], atol=state_atol, rtol=state_rtol
    )
    torch.testing.assert_close(state_cutedsl[1:], untouched_ref, atol=0, rtol=0)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton kernel not available")
def test_cutedsl_gdn_two_step_decode_matches_triton_verify():
    """Two single-step FP32 CuTe DSL decodes match one 2-step Triton target_verify."""
    torch.manual_seed(2029)
    B, T, H, HV, K, V = 2, 2, 16, 32, 128, 128
    scale = K**-0.5

    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    q = torch.randn(1, B * T, H, K, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, B * T, H, K, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(1, B * T, HV, V, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(B * T, HV, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(B * T, HV, dtype=torch.bfloat16, device="cuda")

    num_slots = B + 2
    init_state = torch.randn(num_slots, HV, V, K, dtype=torch.float32, device="cuda")
    indices = torch.arange(B, dtype=torch.int32, device="cuda")

    # Two single-step CuTe DSL decodes (token t of request i sits at row i * T + t).
    state_decode = init_state.clone()
    decode_cu_seqlens = torch.arange(B + 1, dtype=torch.int32, device="cuda")
    decode_outs = []
    for t in range(T):
        rows = [i * T + t for i in range(B)]
        decode_outs.append(
            cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
                A_log=A_log,
                dt_bias=dt_bias,
                q=q[:, rows].contiguous(),
                k=k[:, rows].contiguous(),
                v=v[:, rows].contiguous(),
                a=a[rows].contiguous(),
                b=b[rows].contiguous(),
                initial_state_source=state_decode,
                initial_state_indices=indices,
                cu_seqlens=decode_cu_seqlens,
                scale=scale,
                use_qk_l2norm_in_kernel=True,
                softplus_beta=1.0,
                softplus_threshold=20.0,
            )
        )

    # One two-step Triton target_verify over the same initial state.
    state_verify_pool = init_state.clone()
    intermediate_states = torch.zeros(
        num_slots, T, HV, V, K, dtype=torch.float32, device="cuda"
    )
    verify_cu_seqlens = torch.arange(0, B * T + 1, T, dtype=torch.int32, device="cuda")
    verify_out = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state_verify_pool,
        initial_state_indices=indices,
        cu_seqlens=verify_cu_seqlens,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=False,
        disable_state_update=True,
        intermediate_states_buffer=intermediate_states,
        intermediate_state_indices=indices,
        cache_steps=T,
        retrieve_parent_token=None,
    )

    step2_rows = [i * T + 1 for i in range(B)]
    torch.testing.assert_close(
        decode_outs[1].float(),
        verify_out[:, step2_rows].float(),
        atol=1e-3,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        state_decode[indices],
        intermediate_states[indices, 1],
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("B", "H", "HV", "V"),
    [
        (1, 16, 32, 128),
        (16, 16, 32, 128),
        (16, 16, 48, 128),
    ],
)
@pytest.mark.parametrize("layout", ["1_N", "N_1", "3d"])
def test_cutedsl_gdn_strided_packed_qkv(
    B: int, H: int, HV: int, V: int, state_dtype: torch.dtype, layout: str
):
    """Zero-copy strided Q/K/V slices from packed mixed_qkv match contiguous inputs."""
    torch.manual_seed(2030)
    K = 128
    scale = K**-0.5
    q_dim = H * K
    k_dim = H * K
    v_dim = HV * V
    qkv_dim = q_dim + k_dim + v_dim

    mixed_qkv = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(B, HV, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(B, HV, dtype=torch.bfloat16, device="cuda")
    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")

    pool_size = B + 4
    init_state = torch.randn(pool_size, HV, V, K, dtype=state_dtype, device="cuda")
    indices = torch.arange(B, dtype=torch.int32, device="cuda")
    if B > 1:
        indices[B // 2] = -1

    q_raw = mixed_qkv[:, :q_dim]
    k_raw = mixed_qkv[:, q_dim : q_dim + k_dim]
    v_raw = mixed_qkv[:, q_dim + k_dim :]
    if layout == "1_N":
        q_s = q_raw.view(1, B, H, K)
        k_s = k_raw.view(1, B, H, K)
        v_s = v_raw.view(1, B, HV, V)
        expected_out_shape = (1, B, HV, V)
    elif layout == "N_1":
        q_s = q_raw.view(B, 1, H, K)
        k_s = k_raw.view(B, 1, H, K)
        v_s = v_raw.view(B, 1, HV, V)
        expected_out_shape = (B, 1, HV, V)
    else:
        q_s = q_raw.view(B, H, K)
        k_s = k_raw.view(B, H, K)
        v_s = v_raw.view(B, HV, V)
        expected_out_shape = (B, HV, V)

    # Verify the helper stays zero-copy on aligned packed slices.
    q_view = cutedsl_gdn._as_strided_or_contiguous_3d(q_s, B, H, K)
    k_view = cutedsl_gdn._as_strided_or_contiguous_3d(k_s, B, H, K)
    v_view = cutedsl_gdn._as_strided_or_contiguous_3d(v_s, B, HV, V)
    assert q_view.data_ptr() == q_s.data_ptr()
    assert k_view.data_ptr() == k_s.data_ptr()
    assert v_view.data_ptr() == v_s.data_ptr()
    if B > 1:
        assert q_view.stride(0) == qkv_dim
        assert k_view.stride(0) == qkv_dim
        assert v_view.stride(0) == qkv_dim

    state_contig = init_state.clone()
    out_contig = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q_s.contiguous(),
        k=k_s.contiguous(),
        v=v_s.contiguous(),
        a=a,
        b=b,
        initial_state_source=state_contig,
        initial_state_indices=indices,
        cu_seqlens=None,
        scale=scale,
    )
    compiled_after_contig = len(cutedsl_gdn._compiled_kernels)

    state_strided = init_state.clone()
    out_strided = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q_s,
        k=k_s,
        v=v_s,
        a=a,
        b=b,
        initial_state_source=state_strided,
        initial_state_indices=indices,
        cu_seqlens=None,
        scale=scale,
    )

    # Static Q/K/V strides are part of the compile cache key so packed slices
    # keep static address arithmetic with zero register-pressure regression.
    assert len(cutedsl_gdn._compiled_kernels) >= compiled_after_contig
    assert tuple(out_strided.shape) == expected_out_shape
    valid = indices >= 0
    torch.testing.assert_close(
        out_strided.reshape(B, HV, V)[valid],
        out_contig.reshape(B, HV, V)[valid],
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(state_strided, state_contig, atol=0, rtol=0)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.parametrize("case", ["unaligned_stride", "unaligned_ptr", "broadcast"])
def test_cutedsl_gdn_unaligned_strided_fallback(case: str):
    """Unaligned or broadcast strided Q/K/V slices fall back safely and match contiguous."""
    torch.manual_seed(2031)
    B, H, HV, K, V = 4, 8, 16, 128, 128
    scale = K**-0.5
    q_dim = H * K
    k_dim = H * K
    v_dim = HV * V
    qkv_dim = q_dim + k_dim + v_dim

    if case == "unaligned_stride":
        # +1 bf16 element makes batch stride (qkv_dim + 1) * 2B not divisible by 16B.
        buf = torch.randn(B, qkv_dim + 1, dtype=torch.bfloat16, device="cuda")
        mixed = buf[:, :qkv_dim]
        q_s = mixed[:, :q_dim].view(1, B, H, K)
        k_s = mixed[:, q_dim : q_dim + k_dim].view(1, B, H, K)
        v_s = mixed[:, q_dim + k_dim :].view(1, B, HV, V)
    elif case == "unaligned_ptr":
        # Shift start by 1 bf16 element (2 bytes) so data_ptr() % 16 != 0.
        buf = torch.randn(B, qkv_dim + 8, dtype=torch.bfloat16, device="cuda")
        mixed = buf[:, 1 : 1 + qkv_dim]
        q_s = mixed[:, :q_dim].view(1, B, H, K)
        k_s = mixed[:, q_dim : q_dim + k_dim].view(1, B, H, K)
        v_s = mixed[:, q_dim + k_dim :].view(1, B, HV, V)
    else:
        # Broadcast batch dim (stride 0) must fall back to contiguous copy.
        q_s = torch.randn(1, 1, H, K, dtype=torch.bfloat16, device="cuda").expand(
            1, B, H, K
        )
        k_s = torch.randn(1, 1, H, K, dtype=torch.bfloat16, device="cuda").expand(
            1, B, H, K
        )
        v_s = torch.randn(1, 1, HV, V, dtype=torch.bfloat16, device="cuda").expand(
            1, B, HV, V
        )

    # Verify fallback allocates a 16B-aligned contiguous tensor.
    q_fb = cutedsl_gdn._as_strided_or_contiguous_3d(q_s, B, H, K)
    assert q_fb.is_contiguous()
    assert q_fb.data_ptr() % 16 == 0
    assert q_fb.data_ptr() != q_s.data_ptr()

    a = torch.randn(B, HV, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(B, HV, dtype=torch.bfloat16, device="cuda")
    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    init_state = torch.randn(B + 2, HV, V, K, dtype=torch.float32, device="cuda")
    indices = torch.arange(B, dtype=torch.int32, device="cuda")

    state_ref = init_state.clone()
    out_ref = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q_s.contiguous(),
        k=k_s.contiguous(),
        v=v_s.contiguous(),
        a=a,
        b=b,
        initial_state_source=state_ref,
        initial_state_indices=indices,
        cu_seqlens=None,
        scale=scale,
    )

    state_fb = init_state.clone()
    out_fb = cutedsl_gdn.cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q_s,
        k=k_s,
        v=v_s,
        a=a,
        b=b,
        initial_state_source=state_fb,
        initial_state_indices=indices,
        cu_seqlens=None,
        scale=scale,
    )

    torch.testing.assert_close(out_fb, out_ref, atol=0, rtol=0)
    torch.testing.assert_close(state_fb, state_ref, atol=0, rtol=0)


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("B", [1, 16])
@pytest.mark.parametrize("pool_view", ["4d", "1d"])
def test_cutedsl_gdn_kernel_packed_decode(
    B: int, state_dtype: torch.dtype, pool_view: str
):
    """CuteDSLGDNKernel.packed_decode matches decode() and Triton packed_decode()."""
    from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import CuteDSLGDNKernel

    torch.manual_seed(2032)
    H, HV, K, V = 16, 48, 128, 128
    scale = K**-0.5
    q_dim = H * K
    k_dim = H * K
    v_dim = HV * V
    qkv_dim = q_dim + k_dim + v_dim

    mixed_qkv = torch.randn(B, qkv_dim, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(B, HV, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(B, HV, dtype=torch.bfloat16, device="cuda")
    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")

    pool_size = B + 4
    init_state = torch.randn(pool_size, HV, V, K, dtype=state_dtype, device="cuda")
    indices = torch.arange(B, dtype=torch.int32, device="cuda")
    if B > 1:
        indices[B // 2] = -1
    valid = indices >= 0

    kernel = CuteDSLGDNKernel()
    assert kernel.supports_packed_decode is True

    state_packed = init_state.clone()
    pool_packed = state_packed.view(-1) if pool_view == "1d" else state_packed
    out_packed = kernel.packed_decode(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        ssm_states=pool_packed,
        cache_indices=indices,
        num_v_heads=HV,
        head_v_dim=V,
    )

    state_decode = init_state.clone()
    pool_decode = state_decode.view(-1) if pool_view == "1d" else state_decode
    q, k, v = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
    out_decode = kernel.decode(
        q=q.view(1, B, H, K),
        k=k.view(1, B, H, K),
        v=v.view(1, B, HV, V),
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        ssm_states=pool_decode,
        cache_indices=indices,
        query_start_loc=torch.arange(B + 1, dtype=torch.int32, device="cuda"),
    )

    assert tuple(out_packed.shape) == (1, B, HV, V)
    assert tuple(out_decode.shape) == (1, B, HV, V)
    torch.testing.assert_close(
        out_packed[0, valid], out_decode[0, valid], atol=0, rtol=0
    )
    torch.testing.assert_close(state_packed, state_decode, atol=0, rtol=0)

    if TRITON_AVAILABLE and pool_view == "4d":
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        state_triton = init_state.clone()
        out_triton = TritonGDNKernel().packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=state_triton,
            cache_indices=indices,
            num_v_heads=HV,
            head_v_dim=V,
        )
        # Triton packed_decode rounds beta = sigmoid(b) through b.dtype (BF16),
        # whereas CuTe DSL keeps beta in FP32 (matching decode() bit-for-bit).
        state_atol, state_rtol = {
            torch.float32: (1e-2, 1e-2),
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (1e-2, 1e-2),
        }[state_dtype]
        torch.testing.assert_close(
            out_packed[0, valid].float(),
            out_triton[0, valid].float(),
            atol=max(1e-3, state_atol),
            rtol=max(1e-2, state_rtol),
        )
        torch.testing.assert_close(
            state_packed, state_triton, atol=state_atol, rtol=state_rtol
        )


@pytest.mark.skipif(not CUTEDSL_AVAILABLE, reason="CuTe DSL not available")
def test_cutedsl_gdn_kernel_packed_decode_empty_batch():
    """CuteDSLGDNKernel.packed_decode handles B=0 cleanly with [1, 0, HV, V] output."""
    from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import CuteDSLGDNKernel

    H, HV, K, V = 16, 32, 128, 128
    qkv_dim = 2 * H * K + HV * V
    mixed_qkv = torch.empty(0, qkv_dim, dtype=torch.bfloat16, device="cuda")
    a = torch.empty(0, HV, dtype=torch.bfloat16, device="cuda")
    b = torch.empty(0, HV, dtype=torch.bfloat16, device="cuda")
    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda")
    ssm_states = torch.randn(2, HV, V, K, dtype=torch.float32, device="cuda")
    ref_states = ssm_states.clone()
    indices = torch.empty(0, dtype=torch.int32, device="cuda")

    out = CuteDSLGDNKernel().packed_decode(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=K**-0.5,
        ssm_states=ssm_states,
        cache_indices=indices,
        num_v_heads=HV,
        head_v_dim=V,
    )

    assert tuple(out.shape) == (1, 0, HV, V)
    assert out.dtype == mixed_qkv.dtype
    assert out.device == mixed_qkv.device
    torch.testing.assert_close(ssm_states, ref_states, atol=0, rtol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
