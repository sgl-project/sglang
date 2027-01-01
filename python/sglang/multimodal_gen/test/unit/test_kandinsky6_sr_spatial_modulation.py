import pytest
import torch


@pytest.fixture
def spatial_affine():
    if not torch.cuda.is_available():
        pytest.skip("requires an NVIDIA GPU")
    from sglang.kernels.arch import current_arch

    arch = current_arch()
    if not (arch.is_sm(10, 0) or arch.is_sm(10, 3)):
        pytest.skip("requires SM100 or SM103")
    from sglang.kernels.ops.diffusion.modulate.k6_spatial_affine_triton import (
        spatial_affine_,
    )

    return spatial_affine_


@pytest.mark.parametrize("channels,shape", [(16, (3, 11, 7)), (65, (2, 32, 33))])
def test_kandinsky6_spatial_affine(spatial_affine, channels, shape):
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
        spatial_affine(x, scale, add=False)
        assert torch.equal(x.view(torch.int16), base.mul_(scale).view(torch.int16))
        spatial_affine(x, shift, add=True)
        assert torch.equal(x.view(torch.int16), base.add_(shift).view(torch.int16))
        # Same-layout input takes the original operation.
        contiguous = shift.contiguous()
        spatial_affine(x, contiguous, add=True)
        assert torch.equal(x.view(torch.int16), base.add_(contiguous).view(torch.int16))
    assert x._version == version + 3
    assert x.data_ptr() == address and x.is_contiguous()


@pytest.mark.parametrize("add", [False, True])
def test_kandinsky6_spatial_affine_tensor_views(spatial_affine, add):
    shape = (1, 8, 2, 3, 4)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(shape, **opts)
    field = torch.randn(shape, **opts).contiguous(memory_format=torch.channels_last_3d)
    logical_field = torch._neg_view(field)
    expected = x.clone()
    if add:
        expected.add_(logical_field)
    else:
        expected.mul_(logical_field)
    spatial_affine(x, logical_field, add=add)
    assert torch.equal(x.view(torch.int16), expected.view(torch.int16))

    overlap = x.view(1, 2, 3, 4, 8).permute(0, 4, 1, 2, 3)
    with pytest.raises(RuntimeError, match="single memory location|overlap"):
        spatial_affine(x, overlap, add=add)
