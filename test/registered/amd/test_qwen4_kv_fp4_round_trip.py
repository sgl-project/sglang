"""Qwen4's K/V FP4 round-trip on ROCm runs in one fused kernel and returns the same bits
as the PyTorch version, whose scale and rounding steps define the KV format."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-a", runner_config="1-gpu-small-amd")

pytestmark = pytest.mark.skipif(
    not (torch.version.hip and torch.cuda.is_available()), reason="needs an AMD GPU"
)

HEAD_DIM = 256


def _every_block_maximum(heads: int) -> torch.Tensor:
    """One block of 16 for every finite non-negative bf16 maximum, so every E4M3 scale
    and both of its clamps are reached; the other values spread down to zero."""
    bits = torch.arange(0x7F80, device="cuda", dtype=torch.int16)
    amax = bits.view(torch.bfloat16).float()
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.rand(amax.numel(), 16, device="cuda", generator=generator) * 2 - 1
    x[:, 0] = 1.0
    x = (x * amax[:, None]).to(torch.bfloat16)
    width = heads * HEAD_DIM
    pad = -x.numel() % width
    return torch.cat([x.flatten(), x.new_zeros(pad)]).view(-1, width)


@pytest.mark.parametrize("heads", [1, 2])
def test_fused_round_trip_matches_pytorch(heads: int):
    from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
    from sglang.srt.models import qwen4_exp
    from sglang.srt.utils import is_gfx95_supported, is_gfx942_supported

    x = _every_block_maximum(heads)
    if is_gfx942_supported() or is_gfx95_supported():
        assert qwen4_exp._fused_kv_fp4_supported(x, HEAD_DIM)
    for rows in (1, 4, x.shape[0]):
        out = qwen4_exp._kv_fp4_round_trip(x[-rows:], HEAD_DIM)
        want = fake_quant_compressed_kv(x[-rows:])
        assert out.dtype == torch.bfloat16
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
