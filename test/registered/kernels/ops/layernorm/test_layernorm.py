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
def test_gemma_rmsnorm_plain_cuda_norm_parity(dtype, monkeypatch):
    """GemmaRMSNorm cached CuTe-DSL dispatch and plain_cuda_norm must match sgl_kernel bit-for-bit."""
    from sgl_kernel import gemma_fused_add_rmsnorm, gemma_rmsnorm

    import sglang.srt.layers.layernorm as ln_mod

    torch.manual_seed(0)
    norm = GemmaRMSNorm(128).to(device="cuda", dtype=dtype)
    norm.weight.copy_(torch.randn_like(norm.weight))

    fast = norm.plain_cuda_norm()
    assert fast is not None

    x = torch.randn(37, 128, device="cuda", dtype=dtype)

    # Verify CuTe-DSL path is actually exercised when FlashInfer CuTe-DSL is active,
    # and respects dynamic _USE_CUDA_NORM toggles without freezing on first call.
    cute_hits = {"norm": 0, "fused": 0}
    fi_norm = None
    try:
        import flashinfer.norm as fi_norm
        import flashinfer.norm.kernels.fused_add_rmsnorm as fi_fused
        import flashinfer.norm.kernels.rmsnorm as fi_rms

        orig_rms = fi_rms.rmsnorm_cute
        orig_fused = fi_fused.fused_add_rmsnorm_cute

        def _counted_rms(*args, **kwargs):
            cute_hits["norm"] += 1
            return orig_rms(*args, **kwargs)

        def _counted_fused(*args, **kwargs):
            cute_hits["fused"] += 1
            return orig_fused(*args, **kwargs)

        monkeypatch.setattr(fi_rms, "rmsnorm_cute", _counted_rms)
        monkeypatch.setattr(fi_fused, "fused_add_rmsnorm_cute", _counted_fused)
        monkeypatch.setattr(fi_norm, "_USE_CUDA_NORM", False, raising=False)
        ln_mod._fast_gemma_rmsnorm_by_device.clear()
        ln_mod._fast_gemma_fused_add_rmsnorm_by_device.clear()
    except (ImportError, AttributeError):
        fi_norm = None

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

    if fi_norm is not None and not fi_norm._use_cuda_norm(x.device):
        assert cute_hits["norm"] >= 2
        assert cute_hits["fused"] >= 2
        prev_norm_hits = cute_hits["norm"]
        prev_fused_hits = cute_hits["fused"]
        monkeypatch.setattr(fi_norm, "_USE_CUDA_NORM", True, raising=False)
        assert torch.equal(fast(x), ref_out)
        x_tog = x.clone()
        r_tog = r_ref.clone()
        fast(x_tog, r_tog)
        assert cute_hits["norm"] == prev_norm_hits
        assert cute_hits["fused"] == prev_fused_hits
        monkeypatch.setattr(fi_norm, "_USE_CUDA_NORM", False, raising=False)

    # Non-contiguous weight must bypass the cached CuTe-DSL launcher and delegate to sgl_kernel.
    strided_w = torch.randn(256, device="cuda", dtype=dtype)[::2]
    assert not strided_w.is_contiguous()
    prev_hits = cute_hits["norm"]
    try:
        out_sw = ln_mod._gemma_rmsnorm(x, strided_w, norm.variance_epsilon)
        assert torch.equal(out_sw, gemma_rmsnorm(x, strided_w, norm.variance_epsilon))
    except Exception as exc:
        with pytest.raises(type(exc)):
            gemma_rmsnorm(x, strided_w, norm.variance_epsilon)
    assert cute_hits["norm"] == prev_hits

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

    hook_inputs = []
    handle = norm.register_forward_hook(lambda _m, inp, _out: hook_inputs.append(inp))
    try:
        fast(x)
        fast(x.clone(), torch.randn_like(x))
        fast(x.clone(), torch.randn_like(x), None)
    finally:
        handle.remove()
    assert len(hook_inputs) == 3
    assert len(hook_inputs[0]) == 1
    assert len(hook_inputs[1]) == 2
    assert len(hook_inputs[2]) == 3 and hook_inputs[2][2] is None

    class _CustomGemmaRMSNorm(GemmaRMSNorm):
        pass

    assert (
        _CustomGemmaRMSNorm(128).to(device="cuda", dtype=dtype).plain_cuda_norm()
        is None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
