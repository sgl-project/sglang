import pytest
import torch

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    NVFP4_BIAS_GELU,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_sm120_fused_linear_gelu_shape_guard_and_arch_fallback(monkeypatch):
    from sglang.kernels.arch.base import DeviceArch
    from sglang.kernels.ops.diffusion import can_use_linear_gelu
    from sglang.kernels.ops.diffusion.sites import fused_linear_gelu_site as site_mod
    from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear

    class _FakeArch(DeviceArch):
        def __init__(self, sm_major: int, hip_arch: str | None = None):
            self._sm_major = sm_major
            self._hip_arch = hip_arch

        def is_sm_at_least(self, major: int, minor: int = 0) -> bool:
            return self._hip_arch is None and self._sm_major >= major

        @property
        def hip(self):
            if self._hip_arch is None:
                return None

            class _Hip:
                gcn_arch = self._hip_arch

            return _Hip()

    linear_ltx = ColumnParallelLinear(
        4096, 16384, bias=True, gather_output=False, params_dtype=torch.bfloat16
    ).to(device="cuda")
    linear_flux = ColumnParallelLinear(
        3072, 12288, bias=True, gather_output=False, params_dtype=torch.bfloat16
    ).to(device="cuda")

    x_large_ltx = torch.empty((2, 6144, 4096), device="cuda", dtype=torch.bfloat16)
    x_small_flux_txt = torch.empty((1, 512, 3072), device="cuda", dtype=torch.bfloat16)
    x_large_flux_img = torch.empty((1, 4096, 3072), device="cuda", dtype=torch.bfloat16)
    x_below_m = torch.empty((1, 1024, 3072), device="cuda", dtype=torch.bfloat16)

    # SM120: enabled for large-M/large-output DiT streams, disabled for small text streams.
    site_mod._VERDICTS.clear()
    monkeypatch.setattr(site_mod, "current_arch", lambda: _FakeArch(12))
    assert can_use_linear_gelu(linear_ltx, x_large_ltx)
    assert can_use_linear_gelu(linear_flux, x_large_flux_img)
    assert not can_use_linear_gelu(linear_flux, x_small_flux_txt)
    assert not can_use_linear_gelu(linear_flux, x_below_m)

    # Pre-SM120 (e.g. SM90): unchanged, enabled even for small-M shapes.
    site_mod._VERDICTS.clear()
    monkeypatch.setattr(site_mod, "current_arch", lambda: _FakeArch(9))
    assert can_use_linear_gelu(linear_flux, x_small_flux_txt)
    assert can_use_linear_gelu(linear_ltx, x_large_ltx)

    # AMD gfx12: remains disabled at every M.
    site_mod._VERDICTS.clear()
    monkeypatch.setattr(
        site_mod, "current_arch", lambda: _FakeArch(0, hip_arch="gfx1250")
    )
    assert not can_use_linear_gelu(linear_ltx, x_large_ltx)
    site_mod._VERDICTS.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_fused_linear_gelu_fp64_oracle_lossless_and_edge_cases(dtype):
    import torch.nn.functional as F

    from sglang.kernels.ops.diffusion import fused_linear_gelu_tanh

    torch.manual_seed(0)
    x = torch.randn(2, 128, 1024, device="cuda", dtype=dtype) * 0.1
    w = torch.randn(4096, 1024, device="cuda", dtype=dtype) * 0.02
    b = torch.randn(4096, device="cuda", dtype=dtype) * 0.05

    ref64 = F.gelu(x.double() @ w.t().double() + b.double(), approximate="tanh")
    y_fused = fused_linear_gelu_tanh(x, w, b).double()
    y_ref = F.gelu(F.linear(x, w, b), approximate="tanh").double()

    rms_fused = (y_fused - ref64).pow(2).mean().sqrt().item()
    rms_ref = (y_ref - ref64).pow(2).mean().sqrt().item()
    max_fused = (y_fused - ref64).abs().max().item()
    max_ref = (y_ref - ref64).abs().max().item()
    assert rms_fused <= 1.5 * rms_ref
    assert max_fused <= 1.5 * max_ref

    # Non-contiguous input parity
    x_nc = torch.randn(2, 1024, 128, device="cuda", dtype=dtype).transpose(1, 2) * 0.1
    assert not x_nc.is_contiguous()
    assert torch.equal(
        fused_linear_gelu_tanh(x_nc, w, b),
        fused_linear_gelu_tanh(x_nc.contiguous(), w, b),
    )

    # NaN / Inf / zero edge-case parity
    x_sp = torch.zeros(1, 4, 64, device="cuda", dtype=dtype)
    w_sp = torch.eye(64, device="cuda", dtype=dtype)
    b_sp = torch.zeros(64, device="cuda", dtype=dtype)
    x_sp[0, 0, 0] = float("nan")
    x_sp[0, 1, 0] = float("inf")
    x_sp[0, 2, 0] = float("-inf")
    x_sp[0, 3, 0] = 0.0
    yf_sp = fused_linear_gelu_tanh(x_sp, w_sp, b_sp)
    yr_sp = F.gelu(F.linear(x_sp, w_sp, b_sp), approximate="tanh")
    assert torch.isnan(yf_sp[0, 0, 0]) and torch.isnan(yr_sp[0, 0, 0])
    assert torch.isinf(yf_sp[0, 1, 0]) and torch.isinf(yr_sp[0, 1, 0])
    assert torch.isnan(yf_sp[0, 2, 0]) and torch.isnan(yr_sp[0, 2, 0])
    assert yf_sp[0, 3, 0].item() == 0.0
