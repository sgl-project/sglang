"""A strided output gate (a column slice of a fused projection, as in Kimi-K3
KDA) must give the same gated RMSNorm as a contiguous one, without a copy."""

import pytest
import torch

from sglang.kernels.ops.attention.fla.fused_norm_gate import (
    FusedRMSNormGated,
    LayerNormGatedFunction,
    layer_norm_gated_fwd,
)
from sglang.kernels.ops.attention.fla.kda import rms_norm_gated as kda_rms_norm_gated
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


@pytest.mark.parametrize(
    ("head_dim", "strided_gate"),
    [(128, False), (128, True), (1024, False)],
)
@pytest.mark.parametrize("is_rms_norm", [True, False])
@pytest.mark.parametrize("activation", ["sigmoid", "swish"])
@torch.inference_mode()
def test_skipping_stats_keeps_output_and_requested_stats(
    head_dim, strided_gate, is_rms_norm, activation
):
    """return_stats=False must stay bit-exact while return_stats=True keeps mean/rstd."""
    torch.manual_seed(0)
    eps = 1e-6
    if strided_gate:
        tokens, heads = 16, 8
        rows = tokens * heads
        proj = torch.randn(
            tokens, 2 * heads * head_dim, device="cuda", dtype=torch.bfloat16
        )
        g = proj[:, heads * head_dim :].unflatten(-1, (heads, head_dim))
        g_strided = (g.shape[-2], g.stride(-3), g.stride(-2))
    else:
        rows = 128
        g = torch.randn(rows, head_dim, device="cuda", dtype=torch.bfloat16)
        g_strided = None
    x = torch.randn(rows, head_dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
    bias = (
        None
        if is_rms_norm
        else torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
    )

    out, mean, rstd, _ = layer_norm_gated_fwd(
        x.clone(),
        g,
        weight,
        bias,
        activation=activation,
        eps=eps,
        is_rms_norm=is_rms_norm,
        g_strided=g_strided,
    )
    lean_out, lean_mean, lean_rstd, _ = layer_norm_gated_fwd(
        x.clone(),
        g,
        weight,
        bias,
        activation=activation,
        eps=eps,
        is_rms_norm=is_rms_norm,
        g_strided=g_strided,
        return_stats=False,
    )

    torch.testing.assert_close(lean_out, out, rtol=0, atol=0)
    assert lean_mean is None
    assert lean_rstd is None

    xf = x.float()
    if is_rms_norm:
        assert mean is None
        ref_rstd = torch.rsqrt(xf.square().mean(dim=-1) + eps)
    else:
        ref_mean = xf.mean(dim=-1)
        torch.testing.assert_close(mean, ref_mean, rtol=1e-4, atol=1e-4)
        ref_rstd = torch.rsqrt((xf - ref_mean[:, None]).square().mean(dim=-1) + eps)
    torch.testing.assert_close(rstd, ref_rstd, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("caller", ["module_contiguous", "module_strided", "kda"])
@torch.inference_mode()
def test_fused_rmsnorm_gated_skips_stats_allocation(caller):
    """FusedRMSNormGated (contiguous/strided) and kda.rms_norm_gated allocate 0 extra bytes."""
    norm = FusedRMSNormGated(
        _HEAD_DIM, eps=1e-6, activation="sigmoid", device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.ones_(norm.weight)
    if caller == "module_strided":
        x = torch.randn(1, 1024, _HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        g = _strided_gate(1024)
    else:
        x = torch.randn(1024, 64, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        g = torch.randn(1024, 64, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)

    def run(inp):
        if caller == "kda":
            return kda_rms_norm_gated(
                inp, g, norm.weight, None, activation="sigmoid", eps=1e-6
            )
        return norm(inp, g)

    run(x.clone())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    run(x)
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - before
    assert peak_extra == 0, f"expected 0 extra bytes, allocated {peak_extra}"


def test_fused_rmsnorm_gated_bypasses_autograd_and_matches_legacy():
    """FusedRMSNormGated skips the inference-only autograd wrapper while keeping legacy compat."""
    torch.manual_seed(0)
    norm = FusedRMSNormGated(
        _HEAD_DIM, eps=1e-6, activation="sigmoid", device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.ones_(norm.weight)
    x = torch.randn(
        1,
        16,
        _HEADS,
        _HEAD_DIM,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    g = _strided_gate(16)
    out = norm(x.detach().clone().requires_grad_(True), g)
    assert type(out.grad_fn).__name__ != "LayerNormGatedFunctionBackward"
    with torch.inference_mode():
        ref = LayerNormGatedFunction.apply(
            x.detach().clone(),
            g,
            norm.weight,
            None,
            "sigmoid",
            None,
            1e-6,
            False,
            False,
            True,
        )
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
