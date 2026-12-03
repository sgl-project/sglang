"""SM103-only model fast paths split out of ``test_model_fast_paths.py``.

These run on the B300 lane; the other model wrappers there run on H100.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import try_flux2_token_cat_nvfp4
from sglang.test.ci.ci_register import register_cuda_ci

# Diffusion-only PRs use one B300. The full GPU suite also covers this path.
register_cuda_ci(est_time=10, stage="base-b-diffusion-unit", runner_config="1-gpu-b300")
register_cuda_ci(est_time=10, stage="base-c", runner_config="8-gpu-b300")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="These fast paths require Blackwell SM103",
)


@torch.no_grad()
def test_anima_gated_residual_norm_matches_eager_and_observes_hooks():
    from unittest.mock import patch

    import sglang.multimodal_gen.runtime.models.dits.anima as anima

    torch.manual_seed(41)
    hidden = 2048
    norm = anima.AnimaAdaLayerNorm(hidden, rank=16).cuda().bfloat16().eval()
    residual = torch.randn(1, 37, hidden, device="cuda", dtype=torch.bfloat16)
    update = torch.randn_like(residual)
    gate, shift, scale, next_gate = torch.randn(
        1, 1, 4 * hidden, device="cuda", dtype=residual.dtype
    ).chunk(4, dim=-1)
    values = (shift, scale, next_gate)
    expected_residual = residual + gate * update
    expected, _ = norm(expected_residual, None, None, values=values)
    args = (norm, residual, update, gate, None, None, values)
    with patch.object(
        anima, "flux2_gated_resnorm_raw", wraps=anima.flux2_gated_resnorm_raw
    ) as fused:
        actual, result, returned_gate = anima._residual_then_norm(*args)
        fused.assert_called_once()
        assert torch.equal(actual, expected)
        assert torch.equal(result, expected_residual)
        assert returned_gate is next_gate

        def zero_norm(_module, _args, out):
            return torch.zeros_like(out)

        with norm.norm.register_forward_hook(zero_norm):
            actual, _, _ = anima._residual_then_norm(*args)
            hooked, _ = norm(expected_residual, None, None, values=values)
            assert torch.equal(actual, hooked)
            fused.assert_called_once()


def test_flux2_token_cat_nvfp4_matches_flashinfer():
    import flashinfer

    torch.manual_seed(20260830)
    attention = torch.randn(1, 17, 6144, device="cuda", dtype=torch.bfloat16)
    mlp = torch.randn(1, 17, 18432, device="cuda", dtype=torch.bfloat16)
    global_scale = torch.tensor(0.625, device="cuda", dtype=torch.float32)

    expected_fp4, expected_scales = flashinfer.fp4_quantize(
        torch.cat([attention, mlp], dim=-1).view(-1, 24576), global_scale
    )
    actual = try_flux2_token_cat_nvfp4(attention, mlp, global_scale)

    assert actual is not None
    actual_fp4, actual_scales = actual
    assert torch.equal(actual_fp4, expected_fp4)
    assert torch.equal(
        actual_scales.view(torch.uint8), expected_scales.view(torch.uint8)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
