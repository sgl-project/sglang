import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize("hidden_size", [256, 5120, 8192])
@pytest.mark.parametrize(
    ("weight_dtype", "input_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("with_post_residual", [False, True])
def test_srt_gemma_residual_reuses_precomputed_weight(
    hidden_size, weight_dtype, input_dtype, with_post_residual
):
    from sglang.srt.layers import layernorm as layernorm_module

    layer = layernorm_module.GemmaRMSNorm(hidden_size).to(weight_dtype)
    weight = torch.linspace(-0.5, 0.5, hidden_size, dtype=weight_dtype)
    layer.weight.weight_loader(layer.weight, weight)
    x = torch.randn(2, hidden_size, dtype=input_dtype)
    residual = torch.randn_like(x)
    post_residual = torch.randn_like(x) if with_post_residual else None
    output, residual_sum = torch.empty_like(x), torch.empty_like(x)
    fused_op = MagicMock(return_value=(output, None, residual_sum))

    with patch.object(
        layernorm_module,
        "npu_norm_ops",
        SimpleNamespace(add_rms_norm=fused_op),
        create=True,
    ):
        result = layer.forward_npu(x, residual, post_residual)

    assert result[0] is output
    assert result[1] is residual_sum
    fused_op.assert_called_once()
    actual_residual, actual_x, gamma, eps = fused_op.call_args.args
    assert actual_x is x
    assert eps == layer.variance_epsilon
    if with_post_residual:
        torch.testing.assert_close(actual_residual, residual + post_residual)
    else:
        assert actual_residual is residual
    assert gamma.dtype == input_dtype
    torch.testing.assert_close(gamma, (1.0 + weight).to(input_dtype))
    if weight_dtype == input_dtype:
        assert gamma is layer.gemma_weight


def test_srt_falls_back_to_torch_npu_on_wheels_without_the_provider():
    """The srt-layer provider import must stay guarded, with a torch_npu fallback.

    ``srt/layers/layernorm.py`` imports the provider at module scope under
    ``if _is_npu``, which CPU CI never executes -- hence a source-shape check.
    Turning it back into a hard import would break every NPU deployment running
    an sgl-kernel-npu wheel from before the staged Gemma provider, at
    ``import sglang.srt.layers.layernorm`` time and for all models, not just
    Gemma ones.
    """
    from sglang.srt.layers import layernorm as layernorm_module

    source = Path(layernorm_module.__file__).read_text(encoding="utf-8")
    guarded_import = re.search(
        r"try:\s*\n"
        r"\s*from sgl_kernel_npu\.operators\.norm import gemma_rmsnorm"
        r" as npu_gemma_rms_norm\s*\n"
        r"\s*except ModuleNotFoundError as exc:\s*\n"
        r"\s*if exc\.name != [\"']sgl_kernel_npu[\"']:\s*\n"
        r"\s*raise\s*\n"
        r"\s*npu_gemma_rms_norm = getattr\(torch_npu, [\"']"
        r"npu_gemma_rms_norm[\"'], None\)\s*\n"
        r"\s*except ImportError:\s*\n"
        r"(?:\s*#.*\n)*"
        r"\s*npu_gemma_rms_norm = torch_npu\.npu_gemma_rms_norm\s*\n",
        source,
    )

    assert guarded_import is not None


@pytest.mark.parametrize("has_gemma_op", [False, True])
def test_srt_missing_package_without_residual_uses_available_gemma_op(
    monkeypatch, has_gemma_op
):
    """The torch_npu Gemma op does not need the optional norm module."""
    from sglang.srt.layers import layernorm as layernorm_module

    layer = layernorm_module.GemmaRMSNorm(256)
    x = torch.randn(2, 256)
    output = torch.empty_like(x)
    gemma_op = MagicMock(return_value=(output, None))
    monkeypatch.setattr(layernorm_module, "npu_norm_ops", None, raising=False)
    monkeypatch.setattr(
        layernorm_module,
        "npu_gemma_rms_norm",
        gemma_op if has_gemma_op else None,
        raising=False,
    )

    actual = layer.forward_npu(x, residual=None)

    if has_gemma_op:
        assert actual is output
        gemma_op.assert_called_once_with(x, layer.weight, layer.variance_epsilon)
    else:
        torch.testing.assert_close(actual, layer.forward_native(x))


@pytest.mark.parametrize("with_post_residual", [False, True])
def test_srt_missing_package_fallback_keeps_post_residual(
    monkeypatch, with_post_residual
):
    """Without the package, forward_npu must match forward_native's residual math.

    The fallback used to drop post_residual_addition, so both the returned
    residual and the normalized output differed from the native path.
    """
    from sglang.srt.layers import layernorm as layernorm_module

    layer = layernorm_module.GemmaRMSNorm(256)
    x = torch.randn(2, 256)
    residual = torch.randn_like(x)
    post_residual = torch.randn_like(x) if with_post_residual else None

    expected_x, expected_residual = layer.forward_native(x, residual, post_residual)
    gemma_op = MagicMock()
    monkeypatch.setattr(layernorm_module, "npu_norm_ops", None, raising=False)
    monkeypatch.setattr(layernorm_module, "npu_gemma_rms_norm", gemma_op, raising=False)
    actual = layer.forward_npu(x, residual, post_residual)

    gemma_op.assert_not_called()
    torch.testing.assert_close(actual[0], expected_x)
    torch.testing.assert_close(actual[1], expected_residual)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
