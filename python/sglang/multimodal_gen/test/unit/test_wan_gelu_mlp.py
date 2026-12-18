import pytest
import torch

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    NVFP4_BIAS_GELU,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import _WanGELUMLP

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="requires a Blackwell CUDA GPU",
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_wan_gelu_mlp_quality_path_and_lossless_restore():
    torch.manual_seed(0)
    mlp = _WanGELUMLP(64, 256, prefix="", quant_config=None).to(
        device="cuda", dtype=torch.bfloat16
    )
    for parameter in mlp.parameters():
        parameter.normal_(mean=0.0, std=0.02)

    x = torch.randn(2, 129, 64, device="cuda", dtype=torch.bfloat16)
    reference = mlp(x)
    assert not FUSED_LINEAR_GELU.is_enabled(mlp)

    assert FUSED_LINEAR_GELU.mount(mlp)
    torch.testing.assert_close(mlp(x), reference, atol=2e-2, rtol=2e-2)

    FUSED_LINEAR_GELU.unmount(mlp)
    assert not FUSED_LINEAR_GELU.is_enabled(mlp)
    assert torch.equal(mlp(x), reference)


def _linear_gelu_reference(x, weight, bias):
    return torch.nn.functional.gelu(
        torch.nn.functional.linear(x, weight, bias), approximate="tanh"
    )


def _linear_gelu_operands(out_features, tokens=256):
    torch.manual_seed(0)
    # M and K clear the FlyDSL minimums, so gfx1250 reaches the TDM epilogue here.
    x = torch.randn(1, tokens, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(out_features, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    bias = torch.randn(out_features, device="cuda", dtype=torch.bfloat16) * 0.02
    return x, weight, bias


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_fused_linear_gelu_tanh_matches_the_unfused_reference():
    from sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site import (
        fused_linear_gelu_tanh,
    )

    x, weight, bias = _linear_gelu_operands(512)
    torch.testing.assert_close(
        fused_linear_gelu_tanh(x, weight, bias),
        _linear_gelu_reference(x, weight, bias),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_fused_linear_gelu_tanh_activates_the_partial_tile_tail():
    """Rows past the last whole M tile are activated too, not left as linear(x)."""
    from sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site import (
        fused_linear_gelu_tanh,
    )

    # 264 rows leave an 8-row tail over gfx1250's 128-row tiles. That tail runs as
    # its own non-interleaved launch, which is the one the epilogue cannot serve.
    x, weight, bias = _linear_gelu_operands(512, tokens=264)
    torch.testing.assert_close(
        fused_linear_gelu_tanh(x, weight, bias),
        _linear_gelu_reference(x, weight, bias),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_fused_linear_gelu_tanh_activates_operands_the_epilogue_rejects():
    """A width no GEMM epilogue accepts still returns gelu(linear(x)), not linear(x)."""
    from sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site import (
        fused_linear_gelu_tanh,
    )

    # 516 % 8 != 0: the gfx1250 TDM kernel turns this down, so the site takes the
    # separate-GELU branch instead of the epilogue.
    x, weight, bias = _linear_gelu_operands(516)
    torch.testing.assert_close(
        fused_linear_gelu_tanh(x, weight, bias),
        _linear_gelu_reference(x, weight, bias),
        atol=2e-2,
        rtol=2e-2,
    )


@requires_blackwell
def test_wan_nvfp4_mlp_defers_bias_for_gelu_fusion():
    quant_config = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
    )

    mlp = _WanGELUMLP(64, 256, prefix="", quant_config=quant_config)

    assert mlp.fuse_bias_gelu_tanh
    assert not mlp.fc_in.skip_bias_add
    assert not mlp.fc_out.skip_bias_add
    assert not NVFP4_BIAS_GELU.is_enabled(mlp)

    assert NVFP4_BIAS_GELU.mount(mlp)
    assert NVFP4_BIAS_GELU.is_enabled(mlp)
    assert mlp.fc_in.skip_bias_add
    NVFP4_BIAS_GELU.unmount(mlp)
    assert not NVFP4_BIAS_GELU.is_enabled(mlp)
    assert not mlp.fc_in.skip_bias_add


@requires_blackwell
def test_wan_nvfp4_mlp_does_not_mark_excluded_linear():
    quant_config = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        exclude_modules=["fc_in"],
    )

    mlp = _WanGELUMLP(64, 256, prefix="", quant_config=quant_config)

    assert not mlp.fuse_bias_gelu_tanh
    assert not mlp.fc_in.skip_bias_add
    assert not NVFP4_BIAS_GELU.mount(mlp)
