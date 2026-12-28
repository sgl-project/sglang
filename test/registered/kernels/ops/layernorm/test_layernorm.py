import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.layernorm import GemmaRMSNorm, LayerNorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires CUDA FlashInfer LayerNorm",
)
@torch.inference_mode()
def test_layernorm_strided_projection_slice(monkeypatch):
    """A fused projection's trailing gates must not enter the next key's norm."""
    flashinfer_norm = pytest.importorskip("flashinfer.norm")
    monkeypatch.setattr(flashinfer_norm, "_USE_CUDA_NORM", True)
    torch.manual_seed(0)
    projection = torch.randn(37, 160, device="cuda", dtype=torch.bfloat16)
    key = projection[:, :128]
    norm = LayerNorm(128).cuda()
    norm.weight.copy_(torch.randn_like(norm.weight))
    norm.bias.copy_(torch.randn_like(norm.bias))

    expected = F.layer_norm(
        key.float(),
        (128,),
        norm.weight,
        norm.bias,
        norm.variance_epsilon,
    ).to(key.dtype)
    torch.testing.assert_close(norm.forward_cuda(key), expected, rtol=2**-7, atol=1e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires CUDA GemmaRMSNorm",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gemma_rmsnorm_plain_cuda_norm_parity(dtype):
    """GemmaRMSNorm cached CuTe-DSL dispatch and plain_cuda_norm must match sgl_kernel bit-for-bit."""
    from sgl_kernel import gemma_fused_add_rmsnorm, gemma_rmsnorm

    torch.manual_seed(0)
    norm = GemmaRMSNorm(128).to(device="cuda", dtype=dtype)
    norm.weight.copy_(torch.randn_like(norm.weight))

    fast = norm.plain_cuda_norm()
    assert fast is not None

    x = torch.randn(37, 128, device="cuda", dtype=dtype)
    ref_out = gemma_rmsnorm(x, norm.weight.data, norm.variance_epsilon)
    assert torch.equal(fast(x), ref_out)
    assert torch.equal(norm.forward_cuda(x), ref_out)
    torch.testing.assert_close(fast(x), norm.forward_native(x), rtol=2**-7, atol=1e-2)

    x_fast = x.clone()
    r_fast = torch.randn_like(x)
    x_cuda = x_fast.clone()
    r_cuda = r_fast.clone()
    x_ref = x_fast.clone()
    r_ref = r_fast.clone()
    x_native = x_fast.clone()
    r_native = r_fast.clone()

    out_fast, res_fast = fast(x_fast, r_fast)
    out_cuda, res_cuda = norm.forward_cuda(x_cuda, r_cuda)
    gemma_fused_add_rmsnorm(x_ref, r_ref, norm.weight.data, norm.variance_epsilon)
    out_native, res_native = norm.forward_native(x_native, r_native)

    assert out_fast.data_ptr() == x_fast.data_ptr()
    assert res_fast.data_ptr() == r_fast.data_ptr()
    assert torch.equal(out_fast, x_ref)
    assert torch.equal(res_fast, r_ref)
    assert torch.equal(out_cuda, x_ref)
    assert torch.equal(res_cuda, r_ref)
    torch.testing.assert_close(out_fast, out_native, rtol=2**-7, atol=1e-2)
    torch.testing.assert_close(res_fast, res_native, rtol=0, atol=0)

    # Edge-case fallbacks: 3D, non-contiguous slice, and forward hooks.
    x3d = torch.randn(2, 5, 128, device="cuda", dtype=dtype)
    ref_3d = gemma_rmsnorm(
        x3d.reshape(-1, 128), norm.weight.data, norm.variance_epsilon
    ).reshape(x3d.shape)
    assert torch.equal(fast(x3d), ref_3d)

    strided = torch.randn(37, 160, device="cuda", dtype=dtype)[:, :128]
    ref_strided = gemma_rmsnorm(
        strided.contiguous(), norm.weight.data, norm.variance_epsilon
    )
    torch.testing.assert_close(fast(strided), ref_strided, rtol=2**-7, atol=1e-2)

    hook_hits = []
    handle = norm.register_forward_hook(lambda _m, _inp, out: hook_hits.append(out))
    try:
        fast(x)
    finally:
        handle.remove()
    assert len(hook_hits) == 1

    class _CustomGemmaRMSNorm(GemmaRMSNorm):
        pass

    assert (
        _CustomGemmaRMSNorm(128).to(device="cuda", dtype=dtype).plain_cuda_norm()
        is None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
