# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.diffusion.layout.ulysses_qkv_triton import (
    can_use_pack_qkv_norm_rope,
    pack_qkv_destination_major,
    pack_qkv_norm_rope_destination_major,
)
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _eager_heads(x, weight, rope, eps):
    """Eager RMSNorm then interleaved RoPE, ``[rows, heads, 128]`` with ``[rows, 64]``."""
    variance = x.float().pow(2).mean(-1, keepdim=True)
    normed = (x.float() * torch.rsqrt(variance + eps)).to(x.dtype) * weight
    z = torch.view_as_complex(normed.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(z * rope[:, None]).flatten(-2).to(x.dtype)


def _fp64_heads(x, weight, rope, eps):
    x = x.double()
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.double()
    z = torch.view_as_complex(normed.unflatten(-1, (-1, 2)))
    return torch.view_as_real(z * rope.to(torch.complex128)[:, None]).flatten(-2)


def _projection_segment(rows, heads, activations):
    """Q/K/V as strided views of one fused projection, with this segment's weights."""
    qkv = torch.randn(rows, 3 * heads * 128, device="cuda", dtype=torch.bfloat16)
    if activations == "outliers":
        # DiT-style: a constant offset plus a few large outlier channels.
        qkv = qkv + 4.0
        qkv[:, torch.arange(8, device="cuda") * 47] *= 32
    q, k, v = qkv.unflatten(-1, (3, heads, 128)).unbind(1)
    q_weight = torch.rand(128, device="cuda", dtype=torch.bfloat16) + 0.5
    k_weight = torch.rand(128, device="cuda", dtype=torch.bfloat16) + 0.5
    return q, k, v, q_weight, k_weight


def _unpack(packed):
    """Destination-major ``[W, rows, h_local, 3 * 128]`` back to ``[rows, H, 128]`` x3."""
    world, rows, local_heads, _ = packed.shape
    return [
        packed[..., i * 128 : (i + 1) * 128]
        .permute(1, 0, 2, 3)
        .reshape(rows, world * local_heads, 128)
        for i in range(3)
    ]


@pytest.mark.parametrize(
    "segment_rows,heads,world",
    [((64, 864), 48, 8), ((928,), 48, 8), ((3, 5), 8, 2), ((7,), 4, 1)],
)
@pytest.mark.parametrize("activations", ["randn", "outliers"])
@pytest.mark.parametrize("round_norm_before_rope", [False, True])
def test_pack_matches_eager_norm_rope_then_pack(
    segment_rows, heads, world, activations, round_norm_before_rope
):
    torch.manual_seed(0)
    segments = [_projection_segment(rows, heads, activations) for rows in segment_rows]
    total = sum(segment_rows)
    angle = torch.rand(total, 64, device="cuda") * 6.28
    rope = torch.polar(torch.ones_like(angle), angle)
    eps = 1e-6
    assert all(not t.is_contiguous() for segment in segments for t in segment[:3])
    rope_real = torch.view_as_real(rope).contiguous()
    assert can_use_pack_qkv_norm_rope(segments, rope_real, world)

    actual = pack_qkv_norm_rope_destination_major(
        segments,
        rope_real,
        eps,
        world,
        round_norm_before_rope=round_norm_before_rope,
    )

    expected = {"eager": [[], [], []], "fp64": [[], []]}
    start = 0
    for (q, k, v, q_weight, k_weight), rows in zip(segments, segment_rows):
        table = rope[start : start + rows]
        for i, (x, weight) in enumerate(((q, q_weight), (k, k_weight))):
            expected["eager"][i].append(_eager_heads(x, weight, table, eps))
            expected["fp64"][i].append(_fp64_heads(x, weight, table, eps))
        expected["eager"][2].append(v)
        start += rows
    eager_q, eager_k, eager_v = (torch.cat(t) for t in expected["eager"])
    fp64_q, fp64_k = (torch.cat(t) for t in expected["fp64"])
    actual_q, actual_k, actual_v = _unpack(actual)

    # The packed layout is the one the unfused pack writes; V is only moved.
    assert torch.equal(
        actual, pack_qkv_destination_major(actual_q, actual_k, actual_v, world)
    )
    assert torch.equal(actual_v, eager_v)
    for name, fp64, eager, candidate in (
        ("q", fp64_q, eager_q, actual_q),
        ("k", fp64_k, eager_k, actual_k),
    ):
        assert_error_no_worse_than_reference(
            reference_fp64=fp64,
            baseline=eager,
            candidate=candidate,
            label=(
                f"{name} {segment_rows} {heads}x{world} {activations}"
                f" round={round_norm_before_rope}"
            ),
        )


@pytest.mark.parametrize("rows,heads,world", [(2160, 30, 8), (5, 3, 2)])
def test_pack_reads_cos_then_sin_table(rows, heads, world):
    torch.manual_seed(0)
    segments = [_projection_segment(rows, heads, "randn")]
    padded = heads + (-heads % world)
    angle = torch.rand(rows, 64, device="cuda") * 6.28
    interleaved = torch.view_as_real(
        torch.polar(torch.ones_like(angle), angle)
    ).contiguous()
    halves = torch.cat([interleaved[..., 0], interleaved[..., 1]], dim=-1)
    assert can_use_pack_qkv_norm_rope(segments, halves, world, padded)
    expected = pack_qkv_norm_rope_destination_major(
        segments, interleaved, 1e-6, world, padded_heads=padded
    )
    actual = pack_qkv_norm_rope_destination_major(
        segments, halves, 1e-6, world, padded_heads=padded
    )
    # The two table layouts compile to different contractions of the rotation,
    # so Q/K may differ by a rounding step.
    assert torch.equal(actual[..., 256:], expected[..., 256:])
    torch.testing.assert_close(
        actual[..., :256], expected[..., :256], atol=1.6e-2, rtol=1e-1
    )


@pytest.mark.parametrize("rows,heads,world", [(2048, 30, 8), (6, 3, 2)])
def test_pack_unrounded_norm_matches_fused_qknorm_rope(rows, heads, world):
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
        fused_inplace_qknorm_rope,
    )

    torch.manual_seed(0)
    q, k, v, q_weight, k_weight = _projection_segment(rows, heads, "randn")
    q_weight, k_weight = q_weight * 8, k_weight * 8
    padded = heads + (-heads % world)
    angle = torch.rand(rows, 64, device="cuda") * 6.28
    cos_sin = torch.cat([angle.cos(), angle.sin()], dim=-1)
    eps = 1e-5

    actual = pack_qkv_norm_rope_destination_major(
        [(q, k, v, q_weight, k_weight)],
        cos_sin,
        eps,
        world,
        padded_heads=padded,
        round_norm_before_rope=False,
    )

    ref_q, ref_k = q.contiguous(), k.contiguous()
    fused_inplace_qknorm_rope(
        ref_q,
        ref_k,
        q_weight,
        k_weight,
        cos_sin,
        torch.arange(rows, device="cuda"),
        is_neox=False,
        eps=eps,
    )

    def pad(x):
        return torch.cat([x, x.new_zeros(rows, padded - heads, 128)], dim=1)

    expected = pack_qkv_destination_major(
        pad(ref_q), pad(ref_k), pad(v.contiguous()), world
    )
    assert torch.equal(actual[..., 256:], expected[..., 256:])
    # Same rounding points; only the reduction order and rsqrt differ, so
    # few elements move, by one rounding step.
    diff = (actual[..., :256].float() - expected[..., :256].float()).abs()
    assert (diff > 0).float().mean() < 0.02
    torch.testing.assert_close(
        actual[..., :256], expected[..., :256], atol=0.25, rtol=1e-2
    )


@pytest.mark.parametrize("rows,heads,world", [(1080, 30, 8), (5, 3, 2)])
def test_pack_pads_heads_with_zeros(rows, heads, world):
    torch.manual_seed(0)
    q, k, v, q_weight, k_weight = _projection_segment(rows, heads, "randn")
    padded = heads + (-heads % world)
    angle = torch.rand(rows, 64, device="cuda") * 6.28
    rope = torch.polar(torch.ones_like(angle), angle)
    rope_real = torch.view_as_real(rope).contiguous()
    eps = 1e-6
    segments = [(q, k, v, q_weight, k_weight)]
    assert not can_use_pack_qkv_norm_rope(segments, rope_real, world)
    assert can_use_pack_qkv_norm_rope(segments, rope_real, world, padded)

    actual = pack_qkv_norm_rope_destination_major(
        segments, rope_real, eps, world, padded_heads=padded
    )

    def pad(x):
        return torch.cat([x, x.new_zeros(rows, padded - heads, 128)], dim=1)

    expected = pack_qkv_destination_major(
        pad(_eager_heads(q.contiguous(), q_weight, rope, eps)),
        pad(_eager_heads(k.contiguous(), k_weight, rope, eps)),
        pad(v.contiguous()),
        world,
    )
    assert torch.equal(actual[..., 256:], expected[..., 256:])
    torch.testing.assert_close(
        actual[..., :256], expected[..., :256], atol=3e-2, rtol=2e-2
    )
    # The padding heads are the last local heads of the last rank.
    local = padded // world
    pad_slots = actual[-1, :, local - (padded - heads) :]
    assert torch.count_nonzero(pad_slots) == 0


def test_pack_rejects_unsupported_inputs():
    torch.manual_seed(0)
    q, k, v, q_weight, k_weight = _projection_segment(6, 8, "randn")
    rope = torch.view_as_real(
        torch.ones(6, 64, device="cuda", dtype=torch.complex64)
    ).contiguous()
    assert can_use_pack_qkv_norm_rope([(q, k, v, q_weight, k_weight)], rope, 4)
    # heads must divide across ranks
    assert not can_use_pack_qkv_norm_rope([(q, k, v, q_weight, k_weight)], rope, 3)
    # the rotation table must cover every row
    assert not can_use_pack_qkv_norm_rope([(q, k, v, q_weight, k_weight)], rope[:5], 4)
    # heads must be 128 apart
    assert not can_use_pack_qkv_norm_rope(
        [(q.transpose(0, 1), k, v, q_weight, k_weight)], rope, 4
    )
    assert not can_use_pack_qkv_norm_rope(
        [(q.float(), k, v, q_weight, k_weight)], rope, 4
    )
    # padding cannot drop heads
    assert not can_use_pack_qkv_norm_rope([(q, k, v, q_weight, k_weight)], rope, 2, 6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
