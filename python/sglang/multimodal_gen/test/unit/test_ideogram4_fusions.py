# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ideogram-4/4.6 bit-exact CUDA fusions and zero-copy varlen packing."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_ideogram_qkv_qknorm_rope,
    can_use_ideogram_rmsnorm_scale,
    can_use_ideogram_rmsnorm_tanh_residual,
    can_use_ideogram_rmsnorm_tanh_residual_rmsnorm_scale,
    fused_pack_qkv,
    ideogram_qkv_qknorm_rope_bitexact,
    ideogram_rmsnorm_scale_bitexact,
    ideogram_rmsnorm_tanh_residual_bitexact,
    ideogram_rmsnorm_tanh_residual_rmsnorm_scale_bitexact,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    _pack_qkv_for_varlen,
    build_varlen_mask_meta,
    build_varlen_mask_meta_from_ranges,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    qwen3_apply_rotary_pos_emb,
)
from sglang.multimodal_gen.runtime.models.dits.ideogram import (
    Ideogram4MLP,
    Ideogram4RMSNorm,
    _gate_residual,
    _gate_residual_norm_scale,
    _norm_scale,
)

requires_cuda_bf16 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not torch.cuda.is_bf16_supported(),
    reason="Requires NVIDIA CUDA with BF16 support",
)


@requires_cuda_bf16
@pytest.mark.parametrize("batch,seq,heads", [(1, 17, 18), (2, 33, 9), (1, 128, 18)])
@pytest.mark.parametrize("eps", [1e-5, 1e-6])
def test_ideogram_qkv_qknorm_rope_bitexact(
    batch: int, seq: int, heads: int, eps: float
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    head_dim = 256
    qkv = torch.randn(
        batch, seq, 3, heads, head_dim, device=device, dtype=torch.bfloat16
    )
    qw = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    kw = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    cos = torch.randn(batch, seq, 1, head_dim, device=device, dtype=torch.bfloat16)
    sin = torch.randn(batch, seq, 1, head_dim, device=device, dtype=torch.bfloat16)

    assert can_use_ideogram_qkv_qknorm_rope(qkv, qw, kw, cos, sin)
    fq, fk, fv = ideogram_qkv_qknorm_rope_bitexact(qkv, qw, kw, cos, sin, eps)

    q_ref, k_ref, v_ref = qkv.unbind(dim=2)
    q_ref = F.rms_norm(q_ref, (head_dim,), qw, eps)
    k_ref = F.rms_norm(k_ref, (head_dim,), kw, eps)
    q_ref, k_ref = qwen3_apply_rotary_pos_emb(q_ref, k_ref, cos, sin)
    v_ref = v_ref.contiguous()

    assert torch.equal(fq, q_ref)
    assert torch.equal(fk, k_ref)
    assert torch.equal(fv, v_ref)
    assert fq.is_contiguous() and fk.is_contiguous() and fv.is_contiguous()


@requires_cuda_bf16
def test_ideogram_qkv_qknorm_rope_guards():
    device = torch.device("cuda")
    qkv = torch.randn(1, 8, 3, 18, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(128, device=device, dtype=torch.bfloat16)
    c = torch.randn(1, 8, 1, 128, device=device, dtype=torch.bfloat16)
    assert not can_use_ideogram_qkv_qknorm_rope(qkv, w, w, c, c)

    qkv_fp32 = torch.randn(1, 8, 3, 18, 256, device=device, dtype=torch.float32)
    w256 = torch.randn(256, device=device, dtype=torch.bfloat16)
    c256 = torch.randn(1, 8, 1, 256, device=device, dtype=torch.bfloat16)
    assert not can_use_ideogram_qkv_qknorm_rope(qkv_fp32, w256, w256, c256, c256)


@requires_cuda_bf16
@pytest.mark.parametrize("batch,seq", [(1, 19), (2, 41)])
def test_ideogram_block_norm_fusions_bitexact(batch: int, seq: int):
    torch.manual_seed(1)
    device = torch.device("cuda")
    hidden = 4608
    eps = 1e-5
    x = torch.randn(batch, seq, hidden, device=device, dtype=torch.bfloat16)
    residual = torch.randn(batch, seq, hidden, device=device, dtype=torch.bfloat16)
    w1 = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    w2 = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    scale1 = torch.randn(batch, 1, hidden, device=device, dtype=torch.bfloat16)
    scale2 = torch.randn(batch, 1, hidden, device=device, dtype=torch.bfloat16)
    gate = torch.randn(batch, 1, hidden, device=device, dtype=torch.bfloat16)

    assert can_use_ideogram_rmsnorm_scale(x, w1, scale1)
    assert can_use_ideogram_rmsnorm_tanh_residual(x, gate, residual, w1)
    assert can_use_ideogram_rmsnorm_tanh_residual_rmsnorm_scale(
        x, gate, residual, w1, w2, scale2
    )

    ref_ns = F.rms_norm(x, (hidden,), w1, eps) * (1.0 + scale1)
    fus_ns = ideogram_rmsnorm_scale_bitexact(x, w1, scale1, eps)
    assert torch.equal(fus_ns, ref_ns)

    ref_gr = residual + torch.tanh(gate) * F.rms_norm(x, (hidden,), w1, eps)
    fus_gr = ideogram_rmsnorm_tanh_residual_bitexact(x, gate, residual, w1, eps)
    assert torch.equal(fus_gr, ref_gr)

    ref_next = F.rms_norm(ref_gr, (hidden,), w2, eps) * (1.0 + scale2)
    fus_x, fus_next = ideogram_rmsnorm_tanh_residual_rmsnorm_scale_bitexact(
        x, gate, residual, w1, w2, scale2, eps, eps
    )
    assert torch.equal(fus_x, ref_gr)
    assert torch.equal(fus_next, ref_next)


@requires_cuda_bf16
def test_ideogram_tanh_all_finite_bf16_bitexact():
    device = torch.device("cuda")
    hidden = 4608
    all_bf16 = (
        torch.arange(65536, device=device, dtype=torch.int32)
        .to(torch.uint16)
        .view(torch.bfloat16)
    )
    finite = all_bf16[torch.isfinite(all_bf16)]
    pad = (hidden - (finite.numel() % hidden)) % hidden
    gates = F.pad(finite, (0, pad)).view(-1, 1, hidden)
    ones = torch.ones(gates.shape[0], 1, hidden, device=device, dtype=torch.bfloat16)
    zeros = torch.zeros_like(ones)
    w = torch.ones(hidden, device=device, dtype=torch.bfloat16)

    ref = zeros + torch.tanh(gates) * F.rms_norm(ones, (hidden,), w, 1e-5)
    fus = ideogram_rmsnorm_tanh_residual_bitexact(ones, gates, zeros, w, 1e-5)
    assert torch.equal(fus, ref)


@requires_cuda_bf16
def test_ideogram_fusions_cuda_graph_capture_bitexact():
    torch.manual_seed(2)
    device = torch.device("cuda")
    hidden = 4608
    x = torch.randn(1, 32, hidden, device=device, dtype=torch.bfloat16)
    res = torch.randn(1, 32, hidden, device=device, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    norm1 = Ideogram4RMSNorm(hidden, eps=1e-5).to(device=device, dtype=torch.bfloat16)
    norm2 = Ideogram4RMSNorm(hidden, eps=1e-5).to(device=device, dtype=torch.bfloat16)

    # Warmup before capture
    _gate_residual_norm_scale(x, gate, res, norm1, norm2, scale, False)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gx, gn = _gate_residual_norm_scale(x, gate, res, norm1, norm2, scale, False)
        gs = _norm_scale(gx, scale, norm2, False)
        gr = _gate_residual(gx, gate, res, norm1, False)

    x.normal_()
    res.normal_()
    gate.normal_()
    scale.normal_()
    g.replay()
    torch.cuda.synchronize()

    ref_x = res + torch.tanh(gate) * F.rms_norm(x, (hidden,), norm1.weight, 1e-5)
    ref_n = F.rms_norm(ref_x, (hidden,), norm2.weight, 1e-5) * (1.0 + scale)
    ref_s = F.rms_norm(ref_x, (hidden,), norm2.weight, 1e-5) * (1.0 + scale)
    ref_r = res + torch.tanh(gate) * F.rms_norm(ref_x, (hidden,), norm1.weight, 1e-5)

    assert torch.equal(gx, ref_x)
    assert torch.equal(gn, ref_n)
    assert torch.equal(gs, ref_s)
    assert torch.equal(gr, ref_r)


@requires_cuda_bf16
def test_ideogram_mlp_shared_storage_w13_bitexact_and_live_update():
    torch.manual_seed(3)
    device = torch.device("cuda")
    mlp = Ideogram4MLP(
        dim=256,
        hidden_dim=512,
        quant_config=None,
        use_weight_only_fp8_linears=False,
    ).to(device=device, dtype=torch.bfloat16)

    x = torch.randn(1, 32, 256, device=device, dtype=torch.bfloat16)
    ref = F.linear(
        F.silu(F.linear(x, mlp.w1.weight)) * F.linear(x, mlp.w3.weight), mlp.w2.weight
    )
    out = mlp(x)
    assert torch.equal(out, ref)

    # Verify w1 and w3 share one backing buffer (zero extra weight VRAM).
    assert mlp._w13_packed is not None
    assert mlp.w1.weight.data_ptr() == mlp._w13_packed.data_ptr()
    assert mlp.w3.weight.data_ptr() == mlp._w13_packed.data_ptr() + mlp.w1.weight.nbytes

    # In-place live weight update must propagate immediately to packed w13.
    mlp.w1.weight.data.mul_(0.5)
    mlp.w3.weight.data.add_(0.25)
    ref2 = F.linear(
        F.silu(F.linear(x, mlp.w1.weight)) * F.linear(x, mlp.w3.weight), mlp.w2.weight
    )
    out2 = mlp(x)
    assert torch.equal(out2, ref2)


@requires_cuda_bf16
def test_varlen_contiguous_span_zero_copy_pack():
    torch.manual_seed(4)
    device = torch.device("cuda")
    seq, heads, dim = 64, 4, 32
    q = torch.randn(1, seq, heads, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, seq, heads, dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, seq, heads, dim, device=device, dtype=torch.bfloat16)

    # Prefix valid span [0, 50)
    mask_prefix = torch.zeros(1, seq, device=device, dtype=torch.bool)
    mask_prefix[0, :50] = True
    meta_prefix = build_varlen_mask_meta(mask_prefix)
    assert meta_prefix["contiguous_span"] == (0, 50)
    qp, kp, vp = _pack_qkv_for_varlen(q, k, v, meta_prefix, 1, seq)
    assert qp.data_ptr() == q.data_ptr()
    ref_q, ref_k, ref_v = fused_pack_qkv(q, k, v, meta_prefix["indices"])
    assert torch.equal(qp.view(-1, heads, dim), ref_q)
    assert torch.equal(kp.view(-1, heads, dim), ref_k)
    assert torch.equal(vp.view(-1, heads, dim), ref_v)

    # Offset contiguous span [7, 55)
    mask_off = torch.zeros(1, seq, device=device, dtype=torch.bool)
    mask_off[0, 7:55] = True
    meta_off = build_varlen_mask_meta(mask_off)
    assert meta_off["contiguous_span"] == (7, 55)
    qo, ko, vo = _pack_qkv_for_varlen(q, k, v, meta_off, 1, seq)
    assert qo.data_ptr() == q[:, 7:55].data_ptr()
    ref_q, ref_k, ref_v = fused_pack_qkv(q, k, v, meta_off["indices"])
    assert torch.equal(qo.view(-1, heads, dim), ref_q)
    assert torch.equal(ko.view(-1, heads, dim), ref_k)
    assert torch.equal(vo.view(-1, heads, dim), ref_v)

    # Gapped mask -> contiguous_span is None -> falls back to fused_pack_qkv
    mask_gap = torch.zeros(1, seq, device=device, dtype=torch.bool)
    mask_gap[0, :20] = True
    mask_gap[0, 30:50] = True
    meta_gap = build_varlen_mask_meta(mask_gap)
    assert meta_gap["contiguous_span"] is None
    qg, kg, vg = _pack_qkv_for_varlen(q, k, v, meta_gap, 1, seq)
    ref_q, ref_k, ref_v = fused_pack_qkv(q, k, v, meta_gap["indices"])
    assert torch.equal(qg, ref_q)
    assert torch.equal(kg, ref_k)
    assert torch.equal(vg, ref_v)

    # Host-range builder also populates contiguous_span without sync
    meta_range = build_varlen_mask_meta_from_ranges([[(3, 40)]], seq, device)
    assert meta_range["contiguous_span"] == (3, 40)
    meta_multi_range = build_varlen_mask_meta_from_ranges(
        [[(0, 10), (20, 40)]], seq, device
    )
    assert meta_multi_range["contiguous_span"] is None

    # Batch > 1 -> contiguous_span is None
    mask_b2 = torch.zeros(2, seq, device=device, dtype=torch.bool)
    mask_b2[:, :40] = True
    assert build_varlen_mask_meta(mask_b2)["contiguous_span"] is None
