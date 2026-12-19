import pytest
import torch

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    NVFP4_BIAS_GELU,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.mxfp4 import Mxfp4Config
from sglang.multimodal_gen.runtime.models.dits.wanvideo import _WanGELUMLP

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="requires a Blackwell CUDA GPU",
)

requires_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="requires a gfx950 ROCm GPU",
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


@requires_gfx950
@torch.no_grad()
def test_wan_mxfp4_mlp_bias_gelu_fusion_is_bit_exact():
    torch.manual_seed(0)
    mlp = _WanGELUMLP(256, 1024, prefix="", quant_config=Mxfp4Config()).to(
        device="cuda", dtype=torch.bfloat16
    )
    for parameter in mlp.parameters():
        parameter.normal_(mean=0.0, std=0.02)
    for linear in (mlp.fc_in, mlp.fc_out):
        linear.quant_method.process_weights_after_loading(linear)
    x = torch.randn(2, 129, 256, device="cuda", dtype=torch.bfloat16)
    reference = mlp(x)

    assert mlp.fuse_bias_gelu_tanh
    assert NVFP4_BIAS_GELU.mount(mlp)
    assert mlp.fc_in.skip_bias_add
    assert torch.equal(mlp(x), reference)
    NVFP4_BIAS_GELU.unmount(mlp)
    assert not mlp.fc_in.skip_bias_add
