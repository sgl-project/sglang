# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Vidu S3 fused norm+INT8-quantize kernels, condition KV cache, and StepKV BCG."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.attention.vidu_s3_rope import (
    RotaryPhases,
    temporal_rotary,
    video_rotary,
)
from sglang.kernels.ops.diffusion import (
    vidu_dense_norm_quantize,
    vidu_dense_residual_and_norm,
    vidu_dense_residual_norm_quantize,
    vidu_dense_rms_affine,
    vidu_refiner_norm_quantize,
    vidu_refiner_residual_and_norm,
    vidu_refiner_residual_norm_quantize,
)
from sglang.kernels.ops.gemm.vidu_s3_int8 import (
    int8_linear_from_quantized,
    quantize_rows,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
    GatedMLP,
    Int8Linear,
    prepare_int8_weights,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini import (
    KV,
    DenseBlock,
    EditingConditions,
    EditingPositions,
    StepKV,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import (
    FinalLayer as RefinerFinalLayer,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import (
    RefinerBlock,
    refiner_affine,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Vidu S3 Triton kernels require CUDA"
)


def _dequant(q: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    return q.float() * scales.repeat_interleave(group_size, dim=-1)


@pytest.mark.parametrize("hidden", [2048, 3072, 4096])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("scales_by_group", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.int8, torch.bfloat16])
def test_vidu_dense_norm_and_residual_quantize_parity(
    hidden: int, group_size: int, scales_by_group: bool, out_dtype: torch.dtype
):
    torch.manual_seed(0)
    m = 128
    x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
    s1 = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    s2 = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)

    y_ref = vidu_dense_rms_affine(x, s1)
    q_ref, sc_ref = quantize_rows(
        y_ref, group_size, dtype=out_dtype, scales_by_group=scales_by_group
    )
    q_new, sc_new = vidu_dense_norm_quantize(
        x,
        s1,
        group_size=group_size,
        scales_by_group=scales_by_group,
        out_dtype=out_dtype,
    )
    assert q_new.dtype == out_dtype
    assert sc_new.stride() == sc_ref.stride()
    torch.testing.assert_close(
        _dequant(q_new, sc_new, group_size),
        _dequant(q_ref, sc_ref, group_size),
        atol=5e-2,
        rtol=5e-2,
    )

    r_ref, n_ref = vidu_dense_residual_and_norm(upd, s1, x, s2)
    q_ref2, sc_ref2 = quantize_rows(
        n_ref, group_size, dtype=out_dtype, scales_by_group=scales_by_group
    )
    r_new, q_new2, sc_new2 = vidu_dense_residual_norm_quantize(
        upd,
        s1,
        x,
        s2,
        group_size=group_size,
        scales_by_group=scales_by_group,
        out_dtype=out_dtype,
    )
    assert q_new2.dtype == out_dtype
    assert sc_new2.stride() == sc_ref2.stride()
    torch.testing.assert_close(r_new.float(), r_ref.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(
        _dequant(q_new2, sc_new2, group_size),
        _dequant(q_ref2, sc_ref2, group_size),
        atol=1e-1,
        rtol=5e-2,
    )


@pytest.mark.parametrize("use_selector", [False, True])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("scales_by_group", [False, True])
def test_vidu_refiner_norm_and_residual_quantize_parity(
    use_selector: bool, group_size: int, scales_by_group: bool
):
    torch.manual_seed(1)
    t, c = 96, 3072
    x = torch.randn(1, t, c, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(1, t, c, device="cuda", dtype=torch.bfloat16)
    sel = (torch.arange(t, device="cuda") >= 24) if use_selector else None
    s1 = torch.randn(
        (2, c) if use_selector else (c,), device="cuda", dtype=torch.float32
    )
    s2 = torch.randn(
        (2, c) if use_selector else (c,), device="cuda", dtype=torch.float32
    )

    y_ref = refiner_affine(x, s1, selector=sel)
    q_ref, sc_ref = quantize_rows(
        y_ref.reshape(-1, c), group_size, scales_by_group=scales_by_group
    )
    q_new, sc_new = vidu_refiner_norm_quantize(
        x,
        s1,
        selector=sel,
        group_size=group_size,
        scales_by_group=scales_by_group,
    )
    assert sc_new.stride() == sc_ref.stride()
    torch.testing.assert_close(
        _dequant(q_new, sc_new, group_size),
        _dequant(q_ref, sc_ref, group_size),
        atol=5e-2,
        rtol=5e-2,
    )

    r_ref, n_ref = vidu_refiner_residual_and_norm(upd, s1, x, s2, selector=sel)
    q_ref2, sc_ref2 = quantize_rows(
        n_ref.reshape(-1, c), group_size, scales_by_group=scales_by_group
    )
    r_new, q_new2, sc_new2 = vidu_refiner_residual_norm_quantize(
        upd,
        s1,
        x,
        s2,
        selector=sel,
        group_size=group_size,
        scales_by_group=scales_by_group,
    )
    assert sc_new2.stride() == sc_ref2.stride()
    torch.testing.assert_close(r_new.float(), r_ref.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(
        _dequant(q_new2, sc_new2, group_size),
        _dequant(q_ref2, sc_ref2, group_size),
        atol=1e-1,
        rtol=5e-2,
    )


def test_int8_linear_and_gated_mlp_forward_quantized_exact():
    torch.manual_seed(2)
    device = torch.device("cuda")
    m, hidden, ffn = 64, 512, 256
    x = torch.randn(1, m, hidden, device=device, dtype=torch.bfloat16)

    lin = Int8Linear(hidden, hidden, group_size=64, bias=False).to(device)
    lin.weight.copy_(
        torch.randint(-120, 120, lin.weight.shape, device=device, dtype=torch.int8)
    )
    lin.weight_scale.copy_(
        torch.rand(lin.weight_scale.shape, device=device) * 0.02 + 1e-3
    )
    mlp = GatedMLP(hidden, ffn, quantized=True, dtype=torch.bfloat16).to(device)
    for layer in (mlp.linear_fc1, mlp.linear_fc2):
        layer.weight.copy_(
            torch.randint(
                -120, 120, layer.weight.shape, device=device, dtype=torch.int8
            )
        )
        layer.weight_scale.copy_(
            torch.rand(layer.weight_scale.shape, device=device) * 0.02 + 1e-3
        )
    container = torch.nn.ModuleList([lin, mlp])
    prepare_int8_weights(container, device)

    q_lin, s_lin = quantize_rows(
        x.reshape(-1, hidden),
        lin.group_size,
        dtype=lin.weight.dtype,
        scales_by_group=lin.scales_by_group,
    )
    assert torch.equal(lin(x), lin.forward_quantized(q_lin, s_lin, x.shape))

    fc1 = mlp.linear_fc1
    q_mlp, s_mlp = quantize_rows(
        x.reshape(-1, hidden),
        fc1.group_size,
        dtype=fc1.weight.dtype,
        scales_by_group=fc1.scales_by_group,
    )
    assert torch.equal(mlp(x), mlp.forward_quantized(q_mlp, s_mlp, x.shape))

    # Also test int8_linear_from_quantized directly with row-major scales
    out_from_q = int8_linear_from_quantized(
        q_lin, s_lin, lin.weight, lin.weight_scale, torch.bfloat16
    )
    assert torch.equal(out_from_q.view_as(x), lin(x))


def test_refiner_final_layer_and_cross_block_parity():
    with set_forward_context(0, None, None):
        _run_refiner_final_layer_and_cross_block_parity()


def _run_refiner_final_layer_and_cross_block_parity():
    torch.manual_seed(3)
    device = torch.device("cuda")
    hidden, heads, ffn, channels = 512, 4, 256, 48
    t, h, w = 2, 4, 4
    tokens = t * h * w
    blocks = torch.nn.ModuleList(
        [
            RefinerBlock(hidden, heads, ffn, avatar=False, quantized=True).to(device)
            for _ in range(2)
        ]
    )
    for m in blocks.modules():
        if isinstance(m, Int8Linear):
            m.weight.copy_(
                torch.randint(
                    -100, 100, m.weight.shape, device=device, dtype=torch.int8
                )
            )
            m.weight_scale.copy_(
                torch.rand(m.weight_scale.shape, device=device) * 0.01 + 1e-3
            )
    prepare_int8_weights(blocks, device)
    embeddings = (
        torch.randn(1, hidden, device=device, dtype=torch.bfloat16),
        torch.randn(1, hidden, device=device, dtype=torch.bfloat16),
    )
    for b in blocks:
        b.precompute_adaln(embeddings)
    final_layer = RefinerFinalLayer(hidden, channels).to(device)
    final_layer.precompute_adaln(embeddings)

    video = torch.randn(1, tokens, hidden, device=device, dtype=torch.bfloat16)
    sel = torch.arange(tokens, device=device) >= (h * w)
    rope = video_rotary(((t, h, w),), 0, hidden // heads, device, mode="exp")

    toggle_quality_fusions([blocks], "lossless")
    # Standard path (cross-block off)
    v_std = video
    for b in blocks:
        v_std, _ = b(v_std, None, sel, rope, None)
    out_std = final_layer(v_std, sel)

    # Cross-block prequantized path
    qkv0 = blocks[0].self_attention.x_qkv
    vq, vs = vidu_refiner_norm_quantize(
        video,
        blocks[0].x_modulation[:, 0],
        selector=sel,
        group_size=qkv0.group_size,
        scales_by_group=qkv0.scales_by_group,
        out_dtype=qkv0.weight.dtype,
    )
    qkv1 = blocks[1].self_attention.x_qkv
    v_cb, _, vq1 = blocks[0](
        video,
        None,
        sel,
        rope,
        None,
        video_q=(vq, vs, video.shape),
        next_video_scale=blocks[1].x_modulation[:, 0],
        next_video_q_spec=(qkv1.group_size, qkv1.scales_by_group, qkv1.weight.dtype),
    )
    v_cb, _, final_in = blocks[1](
        v_cb,
        None,
        sel,
        rope,
        None,
        video_q=vq1,
        next_video_scale=final_layer.scale,
    )
    out_cb = final_layer.linear(final_in)
    torch.testing.assert_close(out_cb.float(), out_std.float(), atol=5e-2, rtol=5e-2)


def test_mini_prepare_conditions_kv_cache_bit_exact():
    with set_forward_context(0, None, None):
        _run_mini_prepare_conditions_kv_cache_bit_exact()


def _run_mini_prepare_conditions_kv_cache_bit_exact():
    torch.manual_seed(4)
    device = torch.device("cuda")
    hidden, heads, ffn = 256, 4, 128
    blk = DenseBlock(
        hidden,
        heads,
        ffn,
        avatar=True,
        quantized=False,
        last=False,
        dtype=torch.bfloat16,
    ).to(device)
    embeddings = tuple(
        torch.randn(1, hidden, device=device, dtype=torch.bfloat16) for _ in range(4)
    )
    blk.precompute_adaln(embeddings)
    # Disable fused ops so prepare_conditions matches exact reference bit-for-bit.
    toggle_quality_fusions([blk], "exact")

    cap = torch.randn(9, hidden, device=device, dtype=torch.bfloat16)
    aud = torch.randn(12, hidden, device=device, dtype=torch.bfloat16)
    ref = torch.randn(16, hidden, device=device, dtype=torch.bfloat16)
    audio_rope = temporal_rotary(0, 12, hidden // heads // 4, device, mode="exp2")
    hist_rope = temporal_rotary(0, 0, hidden // heads // 4, device, mode="exp2")
    ref_rope = video_rotary(
        [(1, 4, 4)], 0, hidden // heads, device, mode="exp2", pinned=True
    )
    ref_ids = torch.ones(16, device=device, dtype=torch.long)

    _, aud_uncached, _, cond_uncached, raw_uncached = blk.prepare_conditions(
        cap, aud, ref, [], audio_rope, hist_rope, ref_rope, ref_ids, (9,)
    )
    _, aud_cached, _, cond_cached, raw_cached = blk.prepare_conditions(
        None,
        aud,
        None,
        [],
        audio_rope,
        hist_rope,
        ref_rope,
        ref_ids,
        (9,),
        cached_caption_kv=cond_uncached.caption,
        cached_ref_kv=cond_uncached.reference,
    )
    assert torch.equal(aud_cached, aud_uncached)
    assert torch.equal(cond_cached.audio.key, cond_uncached.audio.key)
    assert torch.equal(cond_cached.audio.value, cond_uncached.audio.value)
    assert torch.equal(raw_cached.key, raw_uncached.key)
    assert torch.equal(raw_cached.value, raw_uncached.value)
    assert cond_cached.caption is cond_uncached.caption
    assert cond_cached.reference is cond_uncached.reference


def test_editing_step_kv_buf_bit_exact():
    with set_forward_context(0, None, None):
        _run_editing_step_kv_buf_bit_exact()


def _run_editing_step_kv_buf_bit_exact():
    torch.manual_seed(5)
    device = torch.device("cuda")
    hidden, heads, ffn = 256, 4, 128
    head_dim = hidden // heads
    t_len, cap_len, ref_len = 16, 8, 16
    blk = DenseBlock(
        hidden,
        heads,
        ffn,
        avatar=False,
        quantized=False,
        last=False,
        dtype=torch.bfloat16,
    ).to(device)
    embeddings = tuple(
        torch.randn(1, hidden, device=device, dtype=torch.bfloat16) for _ in range(3)
    )
    blk.precompute_adaln(embeddings)
    target = torch.randn(t_len, hidden, device=device, dtype=torch.bfloat16)
    source = torch.randn(t_len, hidden, device=device, dtype=torch.bfloat16)
    sink = KV(
        torch.randn(t_len, heads, head_dim, device=device, dtype=torch.bfloat16),
        torch.randn(t_len, heads, head_dim, device=device, dtype=torch.bfloat16),
    )
    conds = EditingConditions(
        KV(
            torch.randn(ref_len, heads, head_dim, device=device, dtype=torch.bfloat16),
            torch.randn(ref_len, heads, head_dim, device=device, dtype=torch.bfloat16),
        ),
        KV(
            torch.randn(cap_len, heads, head_dim, device=device, dtype=torch.bfloat16),
            torch.randn(cap_len, heads, head_dim, device=device, dtype=torch.bfloat16),
        ),
    )
    v_rope = video_rotary([(1, 4, 4)], 1, head_dim, device, mode="pow")
    h_rope = video_rotary([(0, 4, 4)], 1, head_dim, device, mode="pow")
    seg_rope = RotaryPhases(
        torch.ones(1, head_dim // 2, device=device, dtype=torch.bfloat16),
        torch.zeros(1, head_dim // 2, device=device, dtype=torch.bfloat16),
        (head_dim,),
    )
    pos = EditingPositions(v_rope, h_rope, seg_rope, 1)

    t_ref, s_ref, _, src_kv_ref, sk_ref = blk.forward_editing(
        target,
        source,
        2,
        conds,
        [sink],
        pos,
        cache_sink=False,
        source_kv=None,
        step_kv=None,
        return_kv=False,
    )
    start = t_len + ref_len + cap_len
    end = start + t_len
    total = end + t_len
    buf = StepKV(
        torch.empty((total, heads, head_dim), device=device, dtype=torch.bfloat16),
        torch.empty((total, heads, head_dim), device=device, dtype=torch.bfloat16),
        start,
        end,
    )
    t_buf, s_buf, _, src_kv_buf, sk_buf = blk.forward_editing(
        target,
        source,
        2,
        conds,
        [sink],
        pos,
        cache_sink=False,
        source_kv=None,
        step_kv=None,
        return_kv=False,
        step_kv_buf=buf,
    )
    assert sk_buf is buf
    assert torch.equal(t_buf, t_ref)
    assert torch.equal(s_buf, s_ref)
    assert torch.equal(buf.key, sk_ref.key)
    assert torch.equal(buf.value, sk_ref.value)

    # Step 1 reusing buf vs reusing sk_ref must also be bit-identical
    target2 = torch.randn_like(target)
    t1_ref, _, kv1_ref, _, _ = blk.forward_editing(
        target2,
        None,
        1,
        None,
        [],
        pos,
        cache_sink=False,
        source_kv=src_kv_ref,
        step_kv=sk_ref,
        return_kv=True,
    )
    t1_buf, _, kv1_buf, _, _ = blk.forward_editing(
        target2,
        None,
        1,
        None,
        [],
        pos,
        cache_sink=False,
        source_kv=src_kv_buf,
        step_kv=buf,
        return_kv=True,
    )
    assert torch.equal(t1_buf, t1_ref)
    assert torch.equal(kv1_buf.key, kv1_ref.key)
    assert torch.equal(kv1_buf.value, kv1_ref.value)
