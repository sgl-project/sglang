"""Tests for SM100+ fused RMSNorm / GemmaRMSNorm / GatedRMSNorm + NVFP4 swizzled quant."""

import pytest
import torch
from flashinfer import fp4_quantize

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.kernels.ops.layernorm.rmsnorm_nvfp4_quant import (
    fused_gated_rmsnorm_nvfp4_quant,
    fused_rmsnorm_nvfp4_quant,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="cvt.e2m1x2 needs SM100+",
)


@pytest.mark.parametrize("hidden_size", [2048, 3584, 4096])
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 128, 129, 768])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("add_one", [False, True])
def test_fused_rmsnorm_nvfp4_quant_matches_flashinfer(
    hidden_size: int, num_tokens: int, has_residual: bool, add_one: bool
):
    torch.manual_seed(hidden_size + num_tokens)
    norm_cls = GemmaRMSNorm if add_one else RMSNorm
    norm = norm_cls(hidden_size, eps=1e-6).cuda().to(torch.bfloat16)
    norm.weight.data.uniform_(-0.2, 0.2)
    scale = torch.tensor([1.25], dtype=torch.float32, device="cuda")

    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    res = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        if has_residual
        else None
    )

    res_tst = res.clone() if res is not None else None
    (fp4_tst, sf_tst), normed_tst = fused_rmsnorm_nvfp4_quant(
        x,
        norm.weight,
        scale,
        1e-6,
        residual=res_tst,
        add_one=add_one,
        return_normed=True,
    )
    (fp4_only, sf_only), normed_none = fused_rmsnorm_nvfp4_quant(
        x,
        norm.weight,
        scale,
        1e-6,
        residual=res.clone() if res is not None else None,
        add_one=add_one,
        return_normed=False,
    )
    torch.cuda.synchronize()

    assert normed_none is None
    assert torch.equal(fp4_tst, fp4_only)
    assert torch.equal(sf_tst, sf_only)

    if num_tokens == 0:
        assert fp4_tst.shape == (0, hidden_size // 2)
        assert sf_tst.shape == (0, hidden_size // 16)
        return

    if has_residual:
        y_ref, res_ref = norm(x.clone(), res.clone())
        assert torch.equal(res_tst, res_ref)
    else:
        y_ref = norm(x.clone())

    torch.testing.assert_close(normed_tst, y_ref, atol=3.5e-2, rtol=1e-2)
    # Quantizing the exact BF16 normed output with FlashInfer must match byte for byte.
    fp4_ref, sf_ref = fp4_quantize(
        normed_tst, scale, sf_vec_size=16, is_sf_swizzled_layout=True, backend="cuda"
    )
    assert torch.equal(fp4_tst, fp4_ref)
    assert torch.equal(sf_tst, sf_ref)


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 129, 768])
@pytest.mark.parametrize("strided_z", [False, True])
def test_fused_gated_rmsnorm_nvfp4_quant_matches_flashinfer(
    num_tokens: int, strided_z: bool
):
    torch.manual_seed(13 + num_tokens)
    num_heads, head_dim = 32, 128
    hidden_size = num_heads * head_dim
    gnorm = RMSNormGated(
        head_dim,
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        dtype=torch.bfloat16,
    ).cuda()
    gnorm.weight.data.uniform_(0.5, 1.5)
    scale = torch.tensor([0.85], dtype=torch.float32, device="cuda")

    x = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    if strided_z and num_tokens > 0:
        packed = torch.randn(
            num_tokens, hidden_size * 3, dtype=torch.bfloat16, device="cuda"
        )
        z = packed[:, hidden_size : 2 * hidden_size].view(
            num_tokens, num_heads, head_dim
        )
    else:
        z = torch.randn(
            num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )

    fp4_tst, sf_tst = fused_gated_rmsnorm_nvfp4_quant(
        x.reshape(-1, head_dim),
        z if strided_z else z.reshape(-1, head_dim),
        gnorm.weight,
        scale,
        1e-6,
        num_heads=num_heads,
        head_dim=head_dim,
    )
    torch.cuda.synchronize()

    if num_tokens == 0:
        assert fp4_tst.shape == (0, hidden_size // 2)
        assert sf_tst.shape == (0, hidden_size // 16)
        return

    y_ref = gnorm(x.reshape(-1, head_dim), z.contiguous().reshape(-1, head_dim)).view(
        num_tokens, hidden_size
    )
    fp4_ref, sf_ref = fp4_quantize(
        y_ref, scale, sf_vec_size=16, is_sf_swizzled_layout=True, backend="cuda"
    )
    # Only +/-0.0 sign-bit or 1-ULP fastmath ties may differ; verify <0.1% diff.
    assert (fp4_tst != fp4_ref).float().mean().item() < 1e-3
    assert (sf_tst != sf_ref).float().mean().item() < 1e-3


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
