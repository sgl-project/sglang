# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the SenseNova-U1 fused 3D QK-Norm + RoPE CUDA kernel."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import fused_sensenova_qknorm_3d_rope
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA GPU",
)


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.bfloat16:
        return 2e-2, 5e-2
    return 5e-3, 5e-3


def _make_cos_sin(
    batch: int,
    seq_len: int,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    angles = torch.randn(
        batch, seq_len, width, dtype=torch.float32, device=device, generator=generator
    )
    return angles.cos().to(dtype).contiguous(), angles.sin().to(dtype).contiguous()


def _fp32_reference_qknorm_3d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    eps: float,
    output_bnsd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _norm_rope(x: torch.Tensor, w_t: torch.Tensor, w_hw: torch.Tensor):
        x32 = x.float()
        xt, xhw = x32.chunk(2, dim=-1)
        rt = torch.rsqrt(xt.square().mean(dim=-1, keepdim=True) + eps)
        rhw = torch.rsqrt(xhw.square().mean(dim=-1, keepdim=True) + eps)
        xt = xt * rt * w_t.float()
        xhw = xhw * rhw * w_hw.float()
        xh, xw = xhw.chunk(2, dim=-1)

        def _rope(v: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
            c32 = c.float().unsqueeze(2)
            s32 = s.float().unsqueeze(2)
            v1, v2 = v.chunk(2, dim=-1)
            rot = torch.cat((-v2, v1), dim=-1)
            return v * c32 + rot * s32

        out = torch.cat(
            (
                _rope(xt, cos_t, sin_t),
                _rope(xh, cos_h, sin_h),
                _rope(xw, cos_w, sin_w),
            ),
            dim=-1,
        )
        if output_bnsd:
            out = out.transpose(1, 2).contiguous()
        return out.to(x.dtype)

    return _norm_rope(q, w_qt, w_qhw), _norm_rope(k, w_kt, w_khw)


def _make_inputs(
    batch: int,
    seq_len: int,
    hq: int,
    hkv: int,
    dtype: torch.dtype,
    *,
    cos_batch: int | None = None,
    seed: int = 0,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    bc = batch if cos_batch is None else cos_batch
    q = torch.randn(batch, seq_len, hq, 128, dtype=dtype, device=device, generator=gen)
    k = torch.randn(batch, seq_len, hkv, 128, dtype=dtype, device=device, generator=gen)
    weights = [
        (torch.randn(64, dtype=torch.float32, device=device, generator=gen) * 0.2 + 1.0)
        .to(dtype)
        .contiguous()
        for _ in range(4)
    ]
    cos_t, sin_t = _make_cos_sin(bc, seq_len, 64, dtype, device, gen)
    cos_h, sin_h = _make_cos_sin(bc, seq_len, 32, dtype, device, gen)
    cos_w, sin_w = _make_cos_sin(bc, seq_len, 32, dtype, device, gen)
    return (
        q,
        k,
        *weights,
        cos_t,
        sin_t,
        cos_h,
        sin_h,
        cos_w,
        sin_w,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("output_bnsd", [True, False])
@pytest.mark.parametrize(
    "batch,seq_len,hq,hkv",
    [
        (1, 1024, 32, 8),
        (1, 17, 4, 2),
        (2, 257, 5, 2),
        (1, 13, 1, 1),
    ],
)
@torch.no_grad()
def test_sensenova_qknorm_3d_rope_matches_fp32_oracle(
    dtype: torch.dtype,
    output_bnsd: bool,
    batch: int,
    seq_len: int,
    hq: int,
    hkv: int,
) -> None:
    inputs = _make_inputs(batch, seq_len, hq, hkv, dtype, seed=42)
    eps = 1e-6
    q_ref, k_ref = _fp32_reference_qknorm_3d_rope(*inputs, eps, output_bnsd=output_bnsd)
    q_out, k_out = fused_sensenova_qknorm_3d_rope(*inputs, eps, output_bnsd)

    rtol, atol = _tol(dtype)
    torch.testing.assert_close(q_out, q_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_out, k_ref, rtol=rtol, atol=atol)


@torch.no_grad()
def test_sensenova_qknorm_3d_rope_broadcast_cos_and_empty_seq() -> None:
    dtype = torch.bfloat16
    eps = 1e-6
    inputs = _make_inputs(2, 65, 5, 2, dtype, cos_batch=1, seed=7)
    q_ref, k_ref = _fp32_reference_qknorm_3d_rope(*inputs, eps, output_bnsd=True)
    q_out, k_out = fused_sensenova_qknorm_3d_rope(*inputs, eps, True)

    rtol, atol = _tol(dtype)
    torch.testing.assert_close(q_out, q_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_out, k_ref, rtol=rtol, atol=atol)

    empty_inputs = _make_inputs(2, 0, 4, 2, dtype, seed=8)
    eq, ek = fused_sensenova_qknorm_3d_rope(*empty_inputs, eps, True)
    assert eq.shape == (2, 4, 0, 128)
    assert ek.shape == (2, 2, 0, 128)


@pytest.mark.parametrize(
    "batch,seq_len,hq,hkv",
    [
        (1, 1024, 32, 8),
        (2, 257, 5, 2),
        (1, 65, 4, 2),
    ],
)
@torch.no_grad()
def test_sensenova_qknorm_3d_rope_cuda_graph_and_compile(
    batch: int, seq_len: int, hq: int, hkv: int
) -> None:
    dtype = torch.bfloat16
    eps = 1e-6
    inputs = _make_inputs(batch, seq_len, hq, hkv, dtype, seed=11)
    q_ref, k_ref = _fp32_reference_qknorm_3d_rope(*inputs, eps, output_bnsd=True)

    # Warm up JIT build outside capture.
    fused_sensenova_qknorm_3d_rope(*inputs, eps, True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_cap, k_cap = fused_sensenova_qknorm_3d_rope(*inputs, eps, True)
    graph.replay()
    torch.cuda.synchronize()

    rtol, atol = _tol(dtype)
    torch.testing.assert_close(q_cap, q_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_cap, k_ref, rtol=rtol, atol=atol)

    @torch.compile(fullgraph=True)
    def compiled_fn(*args):
        return fused_sensenova_qknorm_3d_rope(*args, eps, True)

    q_cmp, k_cmp = compiled_fn(*inputs)
    torch.testing.assert_close(q_cmp, q_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_cmp, k_ref, rtol=rtol, atol=atol)


@torch.no_grad()
def test_sensenova_qknorm_3d_rope_launcher_validates_contracts() -> None:
    inputs = list(_make_inputs(1, 16, 4, 2, torch.bfloat16, seed=19))
    # Non-contiguous q
    bad_q = inputs[0].transpose(1, 2)
    with pytest.raises(Exception):
        fused_sensenova_qknorm_3d_rope(bad_q, *inputs[1:], 1e-6, True)

    # Wrong head_dim
    bad_hd = torch.randn(1, 16, 4, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(Exception):
        fused_sensenova_qknorm_3d_rope(bad_hd, *inputs[1:], 1e-6, True)

    # Unsupported dtype
    fp32_inputs = [t.float() for t in inputs]
    with pytest.raises(ValueError):
        fused_sensenova_qknorm_3d_rope(*fp32_inputs, 1e-6, True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
