"""A strided output gate (a column slice of a fused projection, as in Kimi-K3
KDA) must give the same gated RMSNorm as a contiguous one, without a copy."""

import pytest
import torch

from sglang.kernels.ops.attention.fla.fused_norm_gate import (
    FusedRMSNormGated,
    layer_norm_gated_fwd,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_HEADS, _HEAD_DIM, _PROJ_WIDTH = 12, 128, 6144


def _strided_gate(num_tokens):
    proj = torch.randn(num_tokens, _PROJ_WIDTH, device="cuda", dtype=torch.bfloat16)
    return proj[:, _PROJ_WIDTH - _HEADS * _HEAD_DIM :].unflatten(-1, (-1, _HEAD_DIM))


@pytest.mark.parametrize("activation", ["sigmoid", "swish"])
@pytest.mark.parametrize("num_tokens", [1, 2, 8, 33, 1000])
@torch.inference_mode()
def test_strided_gate_matches_contiguous(activation, num_tokens):
    torch.manual_seed(num_tokens)
    norm = FusedRMSNormGated(
        _HEAD_DIM, eps=1e-6, activation=activation, device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.normal_(norm.weight, 1.0, 0.1)
    gate = _strided_gate(num_tokens)
    x = torch.randn(
        1, num_tokens, _HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    torch.testing.assert_close(
        norm(x.clone(), gate), norm(x.clone(), gate.contiguous()), rtol=0, atol=0
    )


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
@torch.inference_mode()
def test_strided_gate_widths_and_dtypes(head_dim, dtype, activation):
    torch.manual_seed(0)
    tokens, heads = 11, 3
    proj = torch.randn(tokens, 4 * heads * head_dim, device="cuda", dtype=dtype)
    gate = proj[:, 3 * heads * head_dim :].unflatten(-1, (heads, head_dim))
    x = torch.randn(tokens, heads, head_dim, device="cuda", dtype=dtype)
    norm = FusedRMSNormGated(
        head_dim, activation=activation, device="cuda", dtype=dtype
    )
    torch.nn.init.normal_(norm.weight, 1.0, 0.1)
    torch.testing.assert_close(
        norm(x.clone(), gate), norm(x.clone(), gate.contiguous()), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "layout", ["2d", "inner_stride", "head_stride", "batch", "wide"]
)
@torch.inference_mode()
def test_unsupported_gate_layouts_fall_back(layout):
    torch.manual_seed(0)
    dim = 1024 if layout == "wide" else 128
    shape = (2, 3, 4, dim) if layout == "batch" else (3, 4, dim)
    if layout == "inner_stride":
        gate = torch.randn(*shape[:-1], 2 * dim, device="cuda", dtype=torch.bfloat16)[
            ..., ::2
        ]
    elif layout == "head_stride":
        gate = torch.randn(3, 8, dim, device="cuda", dtype=torch.bfloat16)[:, ::2, :]
    else:
        proj = torch.randn(
            *shape[:-2], 4 * shape[-2] * dim, device="cuda", dtype=torch.bfloat16
        )
        gate = proj[..., -shape[-2] * dim :].unflatten(-1, (shape[-2], dim))
        if layout == "2d":
            gate = gate[:, 0, :]
    x = torch.randn_like(gate)
    norm = FusedRMSNormGated(
        dim, activation="sigmoid", device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.ones_(norm.weight)
    torch.testing.assert_close(
        norm(x.clone(), gate), norm(x.clone(), gate.contiguous()), rtol=0, atol=0
    )


@pytest.mark.parametrize("with_residual", [False, True])
@torch.inference_mode()
def test_strided_gate_cuda_graph_and_prenorm(with_residual):
    norm = FusedRMSNormGated(
        _HEAD_DIM, activation="sigmoid", device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.ones_(norm.weight)
    gate = _strided_gate(8)
    x = torch.randn(1, 8, _HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x) if with_residual else None
    expected = norm(x.clone(), gate.contiguous(), residual=residual, prenorm=True)
    static_x = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        norm(static_x, gate, residual=residual, prenorm=True)
    torch.cuda.current_stream().wait_stream(stream)
    static_x.copy_(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = norm(static_x, gate, residual=residual, prenorm=True)
    static_x.copy_(x)
    graph.replay()
    torch.cuda.synchronize()
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@torch.inference_mode()
def test_strided_gate_launches_no_copy():
    norm = FusedRMSNormGated(
        _HEAD_DIM, eps=1e-6, activation="sigmoid", device="cuda", dtype=torch.bfloat16
    )
    gate = _strided_gate(8)
    x = torch.randn(1, 8, _HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    norm(x, gate)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        norm(x, gate)
        torch.cuda.synchronize()
    kernels = [
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert kernels and not any("copy" in k for k in kernels), kernels


@pytest.mark.parametrize("hidden_size", [128, 1024])
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
@torch.inference_mode()
def test_strided_x_matches_contiguous_and_preserves_siblings(hidden_size, activation):
    torch.manual_seed(hidden_size)
    tokens = 8
    parent = torch.randn(tokens, 2 * hidden_size, device="cuda", dtype=torch.bfloat16)
    sibling_before = parent[:, hidden_size:].clone()
    x_slice = parent[:, :hidden_size]
    assert not x_slice.is_contiguous()
    gate = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    norm = FusedRMSNormGated(
        hidden_size,
        eps=1e-6,
        activation=activation,
        device="cuda",
        dtype=torch.bfloat16,
    )
    torch.nn.init.normal_(norm.weight, 1.0, 0.1)

    expected = norm(x_slice.contiguous().clone(), gate.clone())
    actual = norm(x_slice, gate)
    torch.cuda.synchronize()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(parent[:, hidden_size:], sibling_before, rtol=0, atol=0)


@torch.inference_mode()
def test_strided_3d_x_with_strided_gate_preserves_siblings():
    torch.manual_seed(7)
    tokens = 8
    parent = torch.randn(
        1, tokens, _HEADS, 2 * _HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    sibling_before = parent[..., _HEAD_DIM:].clone()
    x_slice = parent[..., :_HEAD_DIM]
    assert not x_slice.is_contiguous()
    gate = _strided_gate(tokens)
    norm = FusedRMSNormGated(
        _HEAD_DIM, eps=1e-6, activation="sigmoid", device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.normal_(norm.weight, 1.0, 0.1)

    expected = norm(x_slice.contiguous().clone(), gate.contiguous())
    actual = norm(x_slice, gate)
    torch.cuda.synchronize()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(parent[..., _HEAD_DIM:], sibling_before, rtol=0, atol=0)


@pytest.mark.parametrize("hidden_size", [128, 1024])
@pytest.mark.parametrize("residual_in_fp32", [False, True])
@torch.inference_mode()
def test_strided_residual_matches_contiguous_and_preserves_siblings(
    hidden_size, residual_in_fp32
):
    torch.manual_seed(hidden_size + 1)
    tokens = 8
    x = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    res_parent = torch.randn(
        tokens, 2 * hidden_size, device="cuda", dtype=torch.bfloat16
    )
    sibling_before = res_parent[:, hidden_size:].clone()
    res_slice = res_parent[:, :hidden_size]
    assert not res_slice.is_contiguous()
    norm = FusedRMSNormGated(
        hidden_size, eps=1e-6, activation="swish", device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.normal_(norm.weight, 1.0, 0.1)

    expected_y, expected_res = norm(
        x.clone(),
        gate.clone(),
        residual=res_slice.contiguous().clone(),
        prenorm=True,
        residual_in_fp32=residual_in_fp32,
    )
    actual_y, actual_res = norm(
        x.clone(),
        gate.clone(),
        residual=res_slice,
        prenorm=True,
        residual_in_fp32=residual_in_fp32,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=0)
    torch.testing.assert_close(actual_res, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(
        res_parent[:, hidden_size:], sibling_before, rtol=0, atol=0
    )


@pytest.mark.parametrize("hidden_size", [128, 1024])
@torch.inference_mode()
def test_layer_norm_gated_fwd_direct_strided_inputs(hidden_size):
    torch.manual_seed(hidden_size + 2)
    tokens = 8
    x_parent = torch.randn(tokens, 2 * hidden_size, device="cuda", dtype=torch.bfloat16)
    x_sibling = x_parent[:, hidden_size:].clone()
    x_slice = x_parent[:, :hidden_size]
    g_parent = torch.randn(tokens, 2 * hidden_size, device="cuda", dtype=torch.bfloat16)
    g_slice = g_parent[:, :hidden_size]
    res_parent = torch.randn(
        tokens, 2 * hidden_size, device="cuda", dtype=torch.bfloat16
    )
    res_sibling = res_parent[:, hidden_size:].clone()
    res_slice = res_parent[:, :hidden_size]
    w_buf = torch.randn(2 * hidden_size, device="cuda", dtype=torch.bfloat16)
    b_buf = torch.randn(2 * hidden_size, device="cuda", dtype=torch.bfloat16)
    w_slice = w_buf[::2]
    b_slice = b_buf[::2]

    expected_y, _, _, expected_res = layer_norm_gated_fwd(
        x=x_slice.contiguous().clone(),
        g=g_slice.contiguous().clone(),
        weight=w_slice.contiguous(),
        bias=b_slice.contiguous(),
        activation="swish",
        eps=1e-6,
        residual=res_slice.contiguous().clone(),
        out_dtype=torch.float32,
        is_rms_norm=False,
    )
    actual_y, _, _, actual_res = layer_norm_gated_fwd(
        x=x_slice,
        g=g_slice,
        weight=w_slice,
        bias=b_slice,
        activation="swish",
        eps=1e-6,
        residual=res_slice,
        out_dtype=torch.float32,
        is_rms_norm=False,
    )
    torch.cuda.synchronize()

    assert actual_y.is_contiguous()
    torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=0)
    torch.testing.assert_close(actual_res, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(x_parent[:, hidden_size:], x_sibling, rtol=0, atol=0)
    torch.testing.assert_close(res_parent[:, hidden_size:], res_sibling, rtol=0, atol=0)

    if hidden_size > 512:
        proj = torch.randn(
            tokens, 4 * 2 * hidden_size, device="cuda", dtype=torch.bfloat16
        )
        g_3d = proj[:, 3 * 2 * hidden_size :].unflatten(-1, (2, hidden_size))
        x_2d = torch.randn(tokens * 2, hidden_size, device="cuda", dtype=torch.bfloat16)
        expected_wide, _, _, _ = layer_norm_gated_fwd(
            x=x_2d.clone(),
            g=g_3d.contiguous().reshape(-1, hidden_size),
            weight=w_slice.contiguous(),
            bias=None,
            activation="sigmoid",
            eps=1e-6,
            is_rms_norm=True,
        )
        actual_wide, _, _, _ = layer_norm_gated_fwd(
            x=x_2d.clone(),
            g=g_3d,
            weight=w_slice,
            bias=None,
            activation="sigmoid",
            eps=1e-6,
            is_rms_norm=True,
            g_strided=(2, g_3d.stride(0), g_3d.stride(1)),
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(actual_wide, expected_wide, rtol=0, atol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
