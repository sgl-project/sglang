"""Pointer offsets in all four FLA fused_recurrent kernels must remain 64-bit
across the 2^31-element boundary on wide strided packed-QKV views and large
non-varlen batches."""

import gc

import pytest
import torch

from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_fwd,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_recurrent_gated_delta_rule_update_fwd,
    fused_recurrent_kda_packed_decode,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")


def _require_vram(need_bytes: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < need_bytes:
        pytest.skip(f"Requires >= {need_bytes / 1e9:.1f} GB free VRAM")


def _make_nonvarlen_gdn_inputs(seed: int):
    B, T, H, HV, K, V = 8194, 32, 64, 64, 128, 128
    cross_b = 2**31 // (T * H * K)  # 8,192 -> 8192 * 32 * 64 * 128 == 2^31
    _require_vram(B * T * H * K * 2 * 5)

    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.zeros((B, T, H, K), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((B, T, H, K), device="cuda", dtype=torch.bfloat16)
    v = torch.zeros((B, T, HV, V), device="cuda", dtype=torch.bfloat16)
    g = torch.zeros((B, T, HV), device="cuda", dtype=torch.float32)
    beta = torch.zeros((B, T, HV), device="cuda", dtype=torch.float32)
    tail = B - cross_b
    q[cross_b:] = torch.randn(
        (tail, T, H, K), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    k[cross_b:] = torch.randn(
        (tail, T, H, K), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    v[cross_b:] = torch.randn(
        (tail, T, HV, V), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    g[cross_b:] = -torch.rand(
        (tail, T, HV), device="cuda", generator=gen, dtype=torch.float32
    )
    beta[cross_b:] = torch.rand(
        (tail, T, HV), device="cuda", generator=gen, dtype=torch.float32
    )
    return B, cross_b, HV, K, V, gen, q, k, v, g, beta


@torch.inference_mode()
def test_gdn_packed_decode_int64_strided_offsets():
    """Verify fused_recurrent_gated_delta_rule_packed_decode past 2^31 offsets."""
    H, HV, K, V = 2, 2, 128, 128
    stride_tok = 131072
    cross_b = 2**31 // stride_tok  # 16,384 -> 16384 * 131072 == 2^31
    tail = 16
    B = cross_b + tail
    _require_vram(B * stride_tok * 2 * 2)

    gen = torch.Generator(device="cuda").manual_seed(17)
    backing = torch.zeros((B, stride_tok), device="cuda", dtype=torch.bfloat16)
    backing[cross_b:] = torch.randn(
        (tail, stride_tok), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    mixed_qkv = backing[:, : 2 * H * K + HV * V]
    a = torch.zeros((B, HV), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((B, HV), device="cuda", dtype=torch.bfloat16)
    a[cross_b:] = torch.randn(
        (tail, HV), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    b[cross_b:] = torch.randn(
        (tail, HV), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    A_log = torch.randn((HV,), device="cuda", generator=gen, dtype=torch.float32) * 0.2
    dt_bias = (
        torch.randn((HV,), device="cuda", generator=gen, dtype=torch.float32) * 0.2
    )
    state = (
        torch.randn(
            (tail, HV, V, K), device="cuda", generator=gen, dtype=torch.bfloat16
        )
        * 0.1
    )
    state_ref = state.clone()
    out = torch.empty((B, 1, HV, V), device="cuda", dtype=torch.bfloat16)
    out_ref = torch.empty((tail, 1, HV, V), device="cuda", dtype=torch.bfloat16)
    sidx = torch.full((B,), -1, device="cuda", dtype=torch.int32)
    sidx[cross_b:] = torch.arange(0, tail, device="cuda", dtype=torch.int32)

    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        K**-0.5,
        state,
        out,
        sidx,
        use_qk_l2norm_in_kernel=True,
    )
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv[cross_b:].contiguous(),
        a[cross_b:].contiguous(),
        b[cross_b:].contiguous(),
        A_log,
        dt_bias,
        K**-0.5,
        state_ref,
        out_ref,
        sidx[cross_b:].contiguous(),
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(out[cross_b:], out_ref, atol=0, rtol=0)
    torch.testing.assert_close(state, state_ref, atol=0, rtol=0)


@torch.inference_mode()
def test_kda_packed_decode_int64_strided_offsets():
    """Verify fused_recurrent_kda_packed_decode past 2^31 offsets."""
    H, HV, K, V = 2, 2, 128, 128
    stride_tok = 131072
    cross_b = 2**31 // stride_tok
    tail = 16
    B = cross_b + tail
    _require_vram(B * stride_tok * 2 * 2)

    gen = torch.Generator(device="cuda").manual_seed(19)
    backing = torch.zeros((B, stride_tok), device="cuda", dtype=torch.bfloat16)
    backing[cross_b:] = torch.randn(
        (tail, stride_tok), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    mixed_qkv = backing[:, : 2 * H * K + HV * V]
    a = backing[:, : HV * K]
    b = torch.zeros((B, HV), device="cuda", dtype=torch.bfloat16)
    b[cross_b:] = torch.randn(
        (tail, HV), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    A_log = torch.randn((HV,), device="cuda", generator=gen, dtype=torch.float32) * 0.2
    dt_bias = (
        torch.randn((HV * K,), device="cuda", generator=gen, dtype=torch.float32) * 0.2
    )
    state = (
        torch.randn(
            (tail, HV, V, K), device="cuda", generator=gen, dtype=torch.bfloat16
        )
        * 0.1
    )
    state_ref = state.clone()
    out = torch.empty((B, 1, HV, V), device="cuda", dtype=torch.bfloat16)
    out_ref = torch.empty((tail, 1, HV, V), device="cuda", dtype=torch.bfloat16)
    sidx = torch.full((B,), -1, device="cuda", dtype=torch.int32)
    sidx[cross_b:] = torch.arange(0, tail, device="cuda", dtype=torch.int32)

    fused_recurrent_kda_packed_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        K**-0.5,
        state,
        out,
        sidx,
        use_qk_l2norm_in_kernel=False,
    )
    fused_recurrent_kda_packed_decode(
        mixed_qkv[cross_b:].contiguous(),
        a[cross_b:].contiguous(),
        b[cross_b:].contiguous(),
        A_log,
        dt_bias,
        K**-0.5,
        state_ref,
        out_ref,
        sidx[cross_b:].contiguous(),
        use_qk_l2norm_in_kernel=False,
    )
    torch.testing.assert_close(out[cross_b:], out_ref, atol=0, rtol=0)
    torch.testing.assert_close(state, state_ref, atol=0, rtol=0)


@torch.inference_mode()
def test_gdn_fwd_nonvarlen_int64_offsets():
    """Verify non-varlen fused_recurrent_gated_delta_rule_fwd past 2^31 elements."""
    _, cross_b, _, K, _, _, q, k, v, g, beta = _make_nonvarlen_gdn_inputs(23)
    o, _ = fused_recurrent_gated_delta_rule_fwd(
        q, k, v, g, beta, K**-0.5, None, False, use_qk_l2norm_in_kernel=True
    )
    o_ref, _ = fused_recurrent_gated_delta_rule_fwd(
        q[cross_b:].contiguous(),
        k[cross_b:].contiguous(),
        v[cross_b:].contiguous(),
        g[cross_b:].contiguous(),
        beta[cross_b:].contiguous(),
        K**-0.5,
        None,
        False,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(o[cross_b:], o_ref, atol=0, rtol=0)


@torch.inference_mode()
def test_gdn_update_fwd_nonvarlen_int64_offsets():
    """Verify non-varlen fused_recurrent_gated_delta_rule_update_fwd past 2^31 elements."""
    B, cross_b, HV, K, V, gen, q, k, v, g, beta = _make_nonvarlen_gdn_inputs(29)
    tail = B - cross_b
    state = (
        torch.randn(
            (tail, HV, V, K), device="cuda", generator=gen, dtype=torch.bfloat16
        )
        * 0.1
    )
    state_ref = state.clone()
    h0_idx = torch.full((B,), -1, device="cuda", dtype=torch.int32)
    h0_idx[cross_b:] = torch.arange(0, tail, device="cuda", dtype=torch.int32)

    o = fused_recurrent_gated_delta_rule_update_fwd(
        q, k, v, g, beta, K**-0.5, state, h0_idx, use_qk_l2norm_in_kernel=True
    )
    o_ref = fused_recurrent_gated_delta_rule_update_fwd(
        q[cross_b:].contiguous(),
        k[cross_b:].contiguous(),
        v[cross_b:].contiguous(),
        g[cross_b:].contiguous(),
        beta[cross_b:].contiguous(),
        K**-0.5,
        state_ref,
        h0_idx[cross_b:].contiguous(),
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(o[cross_b:], o_ref, atol=0, rtol=0)
    torch.testing.assert_close(state, state_ref, atol=0, rtol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
