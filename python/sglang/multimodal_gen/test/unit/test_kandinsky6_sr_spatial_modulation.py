import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA GPU")
@pytest.mark.parametrize("channels,shape", [(16, (3, 11, 7)), (65, (2, 32, 33))])
def test_kandinsky6_spatial_affine(channels, shape):
    from sglang.kernels.arch import current_arch

    if not current_arch().is_sm(10, 0):
        pytest.skip("requires SM100")
    from sglang.kernels.ops.diffusion.modulate.k6_spatial_affine_triton import (
        spatial_affine_,
    )

    options = dict(device="cuda", dtype=torch.bfloat16)
    dims = (1, channels, *shape)
    x = torch.randn(dims, **options)
    scale = torch.randn(dims, **options).contiguous(
        memory_format=torch.channels_last_3d
    )
    shift = torch.randn_like(scale)
    base = x.clone()
    address = x.data_ptr()
    version = x._version
    with torch.inference_mode():
        spatial_affine_(x, scale, add=False)
        assert torch.equal(x.view(torch.int16), base.mul_(scale).view(torch.int16))
        spatial_affine_(x, shift, add=True)
        assert torch.equal(x.view(torch.int16), base.add_(shift).view(torch.int16))
        # Same-layout input takes the original operation.
        contiguous = shift.contiguous()
        spatial_affine_(x, contiguous, add=True)
        assert torch.equal(x.view(torch.int16), base.add_(contiguous).view(torch.int16))
    assert x._version == version + 3
    assert x.data_ptr() == address and x.is_contiguous()
