# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.diffusion.layout.ulysses_qkv_triton import (
    can_use_pack_qkv_norm_rope,
    can_use_pack_qkv_rownorm_rope,
    pack_qkv_destination_major,
    pack_qkv_norm_rope_destination_major,
    pack_qkv_rownorm_rope_destination_major,
    rownorm_rope_qkv_planes,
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
def test_pack_matches_eager_norm_rope_then_pack(
    segment_rows, heads, world, activations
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

    actual = pack_qkv_norm_rope_destination_major(segments, rope_real, eps, world)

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
            label=f"{name} {segment_rows} {heads}x{world} {activations}",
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


def _rownorm_rope(x, weight, cos, sin, eps, dtype, round_norm):
    """RMSNorm over the whole row, then interleaved RoPE per head, in ``dtype``."""
    rows, heads, d = x.shape
    flat = x.reshape(rows, heads * d).to(dtype)
    normed = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + eps)
    normed = (normed * weight.to(dtype)).reshape(rows, heads, d)
    if round_norm:
        normed = normed.to(x.dtype).to(dtype)
    re, im = normed.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos.to(dtype)[:, None], sin.to(dtype)[:, None]
    return torch.stack([re * c - im * s, re * s + im * c], -1).flatten(-2)


@pytest.mark.parametrize("rows,heads,world", [(1890, 40, 8), (6, 4, 2)])
def test_rownorm_pack_matches_norm_across_heads_then_rope(rows, heads, world):
    torch.manual_seed(0)
    q, k, v, _, _ = _projection_segment(rows, heads, "randn")
    q_weight = torch.rand(heads * 128, device="cuda") + 0.5
    k_weight = torch.rand(heads * 128, device="cuda") + 0.5
    angle = torch.rand(rows, 64, device="cuda") * 6.28
    cos, sin = angle.cos(), angle.sin()
    eps = 1e-6
    assert can_use_pack_qkv_rownorm_rope(
        q, k, v, q_weight, k_weight, torch.cat([cos, sin], -1), world
    )

    actual = pack_qkv_rownorm_rope_destination_major(
        q, k, v, q_weight, k_weight, torch.cat([cos, sin], -1), eps, world
    )

    def pack(fn):
        packed_q, packed_k = fn(q, q_weight), fn(k, k_weight)
        return pack_qkv_destination_major(
            packed_q, packed_k, v.to(packed_q.dtype), world
        )

    # The ROCm path rounds after the norm and after the RoPE; the fused pack
    # rounds once.
    base = pack(
        lambda x, w: _rownorm_rope(x, w, cos, sin, eps, torch.float32, True).to(x.dtype)
    )
    ref = pack(lambda x, w: _rownorm_rope(x, w, cos, sin, eps, torch.float64, False))
    assert torch.equal(actual[..., 256:], base[..., 256:])
    assert_error_no_worse_than_reference(
        reference_fp64=ref[..., :256],
        baseline=base[..., :256],
        candidate=actual[..., :256],
    )


@pytest.mark.parametrize("rows,heads", [(1890, 40), (6, 4)])
def test_rownorm_planes_match_pack_and_add_biases_first(rows, heads):
    torch.manual_seed(0)
    q, k, v, _, _ = _projection_segment(rows, heads, "randn")
    q_weight = torch.rand(heads * 128, device="cuda") + 0.5
    k_weight = torch.rand(heads * 128, device="cuda") + 0.5
    angle = torch.rand(rows, 64, device="cuda") * 6.28
    rope = torch.cat([angle.cos(), angle.sin()], -1)
    eps = 1e-6
    packed = pack_qkv_rownorm_rope_destination_major(
        q, k, v, q_weight, k_weight, rope, eps, 1
    )
    planes = rownorm_rope_qkv_planes(q, k, v, q_weight, k_weight, rope, eps)
    assert torch.equal(planes, packed.view(rows, heads, 3, 128).permute(2, 0, 1, 3))

    biases = [torch.randn(heads * 128, device="cuda", dtype=q.dtype) for _ in range(3)]
    biased = [x + b.view(heads, 128) for x, b in zip((q, k, v), biases)]
    expected = rownorm_rope_qkv_planes(*biased, q_weight, k_weight, rope, eps)
    actual = rownorm_rope_qkv_planes(
        q,
        k,
        v,
        q_weight,
        k_weight,
        rope,
        eps,
        q_bias=biases[0],
        k_bias=biases[1],
        v_bias=biases[2],
    )
    # The kernel adds each bias in fp32 and rounds, as the eager bias add does.
    assert torch.equal(actual, expected)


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

    # The row-norm pack takes one weight over all heads and a cos-then-sin table.
    row_weight = torch.rand(8 * 128, device="cuda") + 0.5
    cos_sin = torch.cat([torch.ones(6, 64), torch.zeros(6, 64)], -1).cuda()
    assert can_use_pack_qkv_rownorm_rope(q, k, v, row_weight, row_weight, cos_sin, 4)
    # heads must divide across ranks
    assert not can_use_pack_qkv_rownorm_rope(
        q, k, v, row_weight, row_weight, cos_sin, 3
    )
    # the weight must span every head, not one head
    assert not can_use_pack_qkv_rownorm_rope(q, k, v, q_weight, row_weight, cos_sin, 4)
    assert not can_use_pack_qkv_rownorm_rope(q, k, v, row_weight, k_weight, cos_sin, 4)
    # the rotation table must cover every row
    assert not can_use_pack_qkv_rownorm_rope(
        q, k, v, row_weight, row_weight, cos_sin[:5], 4
    )
    # heads must be 128 apart
    wide = torch.randn(6, 8, 256, device="cuda", dtype=torch.bfloat16)[..., :128]
    for args in ((wide, k, v), (q, wide, v), (q, k, wide)):
        assert not can_use_pack_qkv_rownorm_rope(
            *args, row_weight, row_weight, cos_sin, 4
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
