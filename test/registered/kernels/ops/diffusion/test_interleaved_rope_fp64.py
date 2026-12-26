import sys

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.diffusion import (
    fused_interleaved_rope_fp64,
    fused_relu_interleaved_rope_fp64,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(
    est_time=10,
    stage="base-a-jit-kernel-unit",
    runner_config="amd",
    disabled="special-value cases added in #48442 fail on ROCm",
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def eager_interleaved_rope(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    output = torch.empty_like(hidden_states)
    output[..., 0::2] = x1 * cos[..., 0::2] - x2 * sin[..., 1::2]
    output[..., 1::2] = x1 * sin[..., 1::2] + x2 * cos[..., 0::2]
    return output


CASES = get_ci_test_range(
    [
        (1, 1, 1, 2),
        (1, 17, 3, 12),
        (2, 129, 5, 112),
        (2, 7800, 20, 112),
    ],
    [(1, 17, 3, 12), (2, 7800, 20, 112)],
)


@pytest.mark.parametrize("batch,seq_len,num_heads,head_dim", CASES)
def test_interleaved_rope_fp64_is_bit_exact(
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn(
        batch,
        seq_len,
        num_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    k = torch.randn_like(q)
    cos = torch.randn(
        1,
        seq_len,
        1,
        head_dim,
        dtype=torch.float64,
        device="cuda",
        generator=generator,
    )
    sin = torch.randn_like(cos)

    q_out, k_out = fused_interleaved_rope_fp64(q, k, cos, sin)

    assert torch.equal(q_out, eager_interleaved_rope(q, cos, sin))
    assert torch.equal(k_out, eager_interleaved_rope(k, cos, sin))
    assert q_out.data_ptr() not in (q.data_ptr(), k.data_ptr())
    assert k_out.data_ptr() not in (q.data_ptr(), k.data_ptr())


def _assert_rope_bits(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> None:
    for actual, source in zip(fused_interleaved_rope_fp64(q, k, cos, sin), (q, k)):
        expected = eager_interleaved_rope(source, cos, sin)
        assert torch.equal(actual.isnan(), expected.isnan())
        non_nan = ~expected.isnan()
        assert torch.equal(
            actual.view(torch.int16)[non_nan],
            expected.view(torch.int16)[non_nan],
        )


def _assert_positive_and_rotated_bits(q, k, cos, sin):
    q_before, k_before = q.clone(), k.clone()
    positive = (torch.relu(q), torch.relu(k))
    rotated = fused_interleaved_rope_fp64(*positive, cos, sin)
    result = fused_relu_interleaved_rope_fp64(q, k, cos, sin)
    for actual, expected in zip(result, (*positive, *rotated), strict=True):
        assert actual.stride() == expected.stride()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert len({x.data_ptr() for x in (q, k, *result)}) == 6
    for source, before in ((q, q_before), (k, k_before)):
        assert torch.equal(source.view(torch.int16), before.view(torch.int16))


@pytest.mark.parametrize("batch,seq_len,heads,dim", [(1, 17, 3, 12), (2, 129, 5, 112)])
def test_positive_qk_and_rotations(batch, seq_len, heads, dim):
    q = torch.randn(batch, seq_len, heads, dim, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    cos = torch.randn(1, seq_len, 1, dim, dtype=torch.float64, device="cuda")
    sin = torch.randn_like(cos)
    _assert_positive_and_rotated_bits(q, k, cos, sin)


def test_positive_qk_sana_video_tokens():
    q = torch.randn(1, 8193, 20, 112, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    cos = torch.randn(1, q.size(1), 1, q.size(3), dtype=torch.float64, device="cuda")
    sin = torch.randn_like(cos)
    _assert_positive_and_rotated_bits(q, k, cos, sin)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_relu_interleaved_rope_fp64(q, k, cos, sin)
    q.normal_()
    k.normal_()
    cos.normal_()
    sin.normal_()
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    q.view(torch.int16).flatten()[:65536].copy_(bits)
    k.view(torch.int16).flatten()[-65536:].copy_(bits.flip(0))
    graph.replay()
    pos = torch.relu(q), torch.relu(k)
    expected = (*pos, *fused_interleaved_rope_fp64(*pos, cos, sin))
    for actual, ref in zip(out, expected, strict=True):
        assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("scale", [1.0, 1e-300, 1e300])
def test_interleaved_rope_fp64_special_values(scale: float) -> None:
    # All BF16 encodings exercise subnormals, signed zeros and nonfinite inputs.
    q = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .reshape(1, 128, 1, 512)
    )
    k = q.flip(-1)
    generator = torch.Generator(device="cuda").manual_seed(42)
    angles = torch.randn(
        q.shape, device="cuda", dtype=torch.float64, generator=generator
    )
    cos, sin = angles.cos() * scale, angles.sin() * scale
    _assert_rope_bits(q, k, cos, sin)
    _assert_positive_and_rotated_bits(q, k, cos, sin)


def test_interleaved_rope_fp64_cancellation_and_zero_signs() -> None:
    values = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 2.0**-133, -(2.0**-133), 2.0**127],
        device="cuda",
        dtype=torch.bfloat16,
    )
    q = values[:, None].expand(-1, 2).reshape(1, 7, 1, 2).contiguous()
    k = q.neg()
    for coefficient in [0.0, -0.0, 0.7, -0.7, float("inf"), float("nan")]:
        table = torch.full(q.shape, coefficient, device="cuda", dtype=torch.float64)
        _assert_rope_bits(q, k, table, table)
        _assert_positive_and_rotated_bits(q, k, table, table)


def test_interleaved_rope_fp64_rounds_through_fp32_at_bf16_ties() -> None:
    midpoints = 1 + (torch.arange(128, device="cuda", dtype=torch.float64) + 0.5) / 128
    table = midpoints[:, None].expand(-1, 6).clone()
    table[:, :2] = torch.nextafter(
        table[:, :2], torch.full_like(table[:, :2], -torch.inf)
    )
    table[:, 4:] = torch.nextafter(
        table[:, 4:], torch.full_like(table[:, 4:], torch.inf)
    )
    cos = table.reshape(1, 128, 1, 6)
    sin = torch.zeros_like(cos)
    q = torch.ones(cos.shape, device="cuda", dtype=torch.bfloat16)
    k = q.neg()
    _assert_rope_bits(q, k, cos, sin)
    _assert_positive_and_rotated_bits(q, k, cos, sin)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
