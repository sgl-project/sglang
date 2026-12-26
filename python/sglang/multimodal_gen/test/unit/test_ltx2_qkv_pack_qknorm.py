import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    LTX2_QKNORM_SPLIT_ROPE,
    can_use_ltx2_qknorm_split_rope_cuda,
    ltx2_qknorm_split_rope_cuda,
)
from sglang.multimodal_gen.configs.models.dits.ltx_2 import (
    LTX2ArchConfig,
    LTX2Config,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits.ltx_2 import (
    LTX2Attention,
    LTX2VideoTransformer3DModel,
)
from sglang.multimodal_gen.runtime.server_args.server_args import (
    ServerArgs,
    set_global_server_args,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)
requires_sm90_plus = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 9,
    reason="requires SM90+ CUDA GPU",
)
requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper SM90 CUDA GPU",
)


def _fp64_qknorm_split_rope(x, cos, sin, w, eps, num_heads, head_dim):
    x64 = x.double()
    rstd = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (x64 * rstd * w.double()).view(x.shape[0], x.shape[1], num_heads, head_dim)
    xn = xn.transpose(1, 2)  # [B, H, S, D]
    half = head_dim // 2
    x0, x1 = xn[..., :half], xn[..., half:]
    c64, s64 = cos.double(), sin.double()
    y0 = x0 * c64 - x1 * s64
    y1 = x1 * c64 + x0 * s64
    return torch.cat([y0, y1], dim=-1).transpose(1, 2).reshape_as(x64)


@requires_sm90_plus
@pytest.mark.parametrize("num_heads,head_dim", [(32, 128), (32, 64)])
@pytest.mark.parametrize("batch", [1, 2])
@torch.no_grad()
def test_strided_qknorm_split_rope_fp64_oracle_and_contiguous_parity(
    num_heads: int, head_dim: int, batch: int
):
    torch.manual_seed(0)
    seq = 129
    hidden = num_heads * head_dim
    eps = 1e-6

    qkv = torch.randn(batch, seq, 3 * hidden, device="cuda", dtype=torch.bfloat16)
    q_strided, k_strided, _ = qkv.chunk(3, dim=-1)
    assert not q_strided.is_contiguous() and not k_strided.is_contiguous()
    q_contig = q_strided.contiguous()
    k_contig = k_strided.contiguous()

    cos = torch.randn(
        batch, num_heads, seq, head_dim // 2, device="cuda", dtype=torch.bfloat16
    )
    sin = torch.randn(
        batch, num_heads, seq, head_dim // 2, device="cuda", dtype=torch.bfloat16
    )
    qw = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)

    assert can_use_ltx2_qknorm_split_rope_cuda(
        q_strided,
        cos,
        sin,
        qw,
        k_strided,
        cos,
        sin,
        kw,
        num_heads=num_heads,
        head_dim=head_dim,
        allow_sm90=True,
    )
    qs_out, ks_out = ltx2_qknorm_split_rope_cuda(
        q_strided,
        cos,
        sin,
        qw,
        k_strided,
        cos,
        sin,
        kw,
        eps=eps,
        num_heads=num_heads,
        head_dim=head_dim,
        allow_sm90=True,
    )
    qc_out, kc_out = ltx2_qknorm_split_rope_cuda(
        q_contig,
        cos,
        sin,
        qw,
        k_contig,
        cos,
        sin,
        kw,
        eps=eps,
        num_heads=num_heads,
        head_dim=head_dim,
        allow_sm90=True,
    )
    assert qs_out.is_contiguous() and ks_out.is_contiguous()
    assert torch.equal(qs_out, qc_out)
    assert torch.equal(ks_out, kc_out)

    # fp64 oracle check against eager bf16 RMSNorm + split-RoPE reference
    ref64_q = _fp64_qknorm_split_rope(q_contig, cos, sin, qw, eps, num_heads, head_dim)
    q_normed = F.rms_norm(q_contig, (hidden,), qw, eps=eps)
    qh = q_normed.unflatten(-1, (num_heads, head_dim)).transpose(1, 2)
    q1, q2 = qh.reshape(*qh.shape[:-1], 2, head_dim // 2).unbind(-2)
    eager_q = (
        torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
        .transpose(1, 2)
        .flatten(2, 3)
    )
    rms_f = (qs_out.double() - ref64_q).pow(2).mean().sqrt().item()
    rms_e = (eager_q.double() - ref64_q).pow(2).mean().sqrt().item()
    max_f = (qs_out.double() - ref64_q).abs().max().item()
    assert rms_f <= max(rms_e * 1.15, 1e-3)
    assert rms_f < 2e-2
    assert max_f < 0.25


@requires_cuda
@torch.no_grad()
def test_ltx2_attention_packed_qkv_kv_and_lora_safety():
    set_global_server_args(ServerArgs(model_path="dummy"))
    torch.manual_seed(0)

    # 1. Self-attention packed QKV (production video dims: 32 x 128 = 4096)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        attn = LTX2Attention(query_dim=4096, heads=32, dim_head=128).eval()
        torch.set_default_dtype(torch.float32)
    for param in attn.parameters():
        param.normal_(0.0, 0.02)

    B, S = 2, 64
    x = torch.randn(B, S, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
    cos = torch.randn(B, 32, S, 64, device="cuda", dtype=torch.bfloat16) * 0.5
    sin = torch.randn(B, 32, S, 64, device="cuda", dtype=torch.bfloat16) * 0.5

    with set_forward_context(current_timestep=0, attn_metadata=None):
        ref_exact = attn(x, pe=(cos, sin))
        attn.fuse_projection_weights()
        assert attn._qkv_packed
        # Unmounted (quality="exact"): still bit-exact reference path
        assert torch.equal(attn(x, pe=(cos, sin)), ref_exact)

        # Mounted (quality="lossless"/"high"): uses packed QKV + strided QKNorm+RoPE
        assert LTX2_QKNORM_SPLIT_ROPE.mount(attn)
        try:
            packed_out = attn(x, pe=(cos, sin))
            torch.testing.assert_close(packed_out, ref_exact, atol=2e-2, rtol=2e-2)

            # Wrapping to_q with a dynamic LoRA adapter automatically disables packed QKV
            wrapper = wrap_with_lora_layer(attn.to_v, lora_rank=4, lora_alpha=4)
            wrapper.set_lora_weights(
                torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16) * 0.5,
                torch.randn(4096, 4, device="cuda", dtype=torch.bfloat16) * 0.5,
                merge_weights=False,
            )
            attn.to_v = wrapper
            assert (
                attn._fused_projections((attn.to_q, attn.to_k, attn.to_v), x.device)
                is None
            )
            lora_out = attn(x, pe=(cos, sin))
            assert not torch.allclose(lora_out, packed_out, atol=1e-3, rtol=1e-3)
        finally:
            LTX2_QKNORM_SPLIT_ROPE.unmount(attn)

    # 2. Cross-attention packed KV (v2a: query=2048, context=4096, inner=2048)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        xattn = LTX2Attention(
            query_dim=2048, context_dim=4096, heads=32, dim_head=64
        ).eval()
        torch.set_default_dtype(torch.float32)
    for param in xattn.parameters():
        param.normal_(0.0, 0.02)

    xq = torch.randn(B, 16, 2048, device="cuda", dtype=torch.bfloat16) * 0.1
    xc = torch.randn(B, 64, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
    q_cos = torch.randn(B, 32, 16, 32, device="cuda", dtype=torch.bfloat16) * 0.5
    q_sin = torch.randn(B, 32, 16, 32, device="cuda", dtype=torch.bfloat16) * 0.5
    k_cos = torch.randn(B, 32, 64, 32, device="cuda", dtype=torch.bfloat16) * 0.5
    k_sin = torch.randn(B, 32, 64, 32, device="cuda", dtype=torch.bfloat16) * 0.5

    with set_forward_context(current_timestep=0, attn_metadata=None):
        ref_x = xattn(xq, context=xc, pe=(q_cos, q_sin), k_pe=(k_cos, k_sin))
        xattn.fuse_projection_weights()
        assert xattn._kv_packed and not xattn._qkv_packed
        assert LTX2_QKNORM_SPLIT_ROPE.mount(xattn)
        try:
            packed_x = xattn(xq, context=xc, pe=(q_cos, q_sin), k_pe=(k_cos, k_sin))
            torch.testing.assert_close(packed_x, ref_x, atol=2e-2, rtol=2e-2)
        finally:
            LTX2_QKNORM_SPLIT_ROPE.unmount(xattn)


@requires_cuda
@torch.no_grad()
def test_ltx2_post_load_weights_packs_all_block_attentions():
    set_global_server_args(ServerArgs(model_path="dummy"))
    arch = LTX2ArchConfig(
        num_layers=1,
        num_attention_heads=32,
        attention_head_dim=128,
        audio_num_attention_heads=32,
        audio_attention_head_dim=64,
        cross_attention_dim=4096,
        audio_cross_attention_dim=2048,
        caption_channels=128,
        in_channels=128,
        out_channels=128,
        audio_in_channels=128,
        audio_out_channels=128,
        rope_type="split",
    )
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        model = LTX2VideoTransformer3DModel(
            LTX2Config(arch_config=arch), hf_config={}
        ).eval()
        torch.set_default_dtype(torch.float32)

    model.post_load_weights()
    b0 = model.transformer_blocks[0]
    assert b0.attn1._qkv_packed
    assert b0.audio_attn1._qkv_packed
    assert b0.attn2._kv_packed
    assert b0.audio_attn2._kv_packed
    assert b0.audio_to_video_attn._kv_packed
    assert b0.video_to_audio_attn._kv_packed


@requires_sm90
@torch.no_grad()
def test_sm90_dense_fa3_can_capture_and_cudagraph_replay_exact():
    from sglang.multimodal_gen.runtime.layers.attention.backends import (
        flash_attn as _fa_mod,
    )
    from sglang.multimodal_gen.runtime.layers.attention.layer import (
        LocalAttention,
        _can_capture_dense_attention,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    set_global_server_args(ServerArgs(model_path="dummy"))
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        attn = LocalAttention(
            num_heads=32,
            head_size=128,
            num_kv_heads=32,
            softmax_scale=None,
            causal=False,
            required_attention_backend=AttentionBackendEnum.FA,
            capture_dense_attention=True,
        )
    finally:
        torch.set_default_dtype(prev_dtype)
    assert attn.backend == AttentionBackendEnum.FA
    assert isinstance(attn.attn_impl, _fa_mod.FlashAttentionImpl)
    assert _fa_mod.fa_ver == 3

    q = torch.randn(2, 128, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 128, 32, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 128, 32, 128, device="cuda", dtype=torch.bfloat16)

    with set_forward_context(current_timestep=0, attn_metadata=None):
        # Dense unmasked opt-in captures on SM90 FA3
        assert _can_capture_dense_attention(attn, (q, k, v), {}) is True
        # Masked / varlen / opt-out must still break cleanly
        mask = torch.ones(2, 128, device="cuda", dtype=torch.bool)
        assert (
            _can_capture_dense_attention(attn, (q, k, v), {"attn_mask": mask}) is False
        )
        assert (
            _can_capture_dense_attention(attn, (q, k, v), {"seq_lens": [64, 128]})
            is False
        )
        attn.capture_dense_attention = False
        assert _can_capture_dense_attention(attn, (q, k, v), {}) is False
        attn.capture_dense_attention = True

        # Bit-exact CUDAGraph capture & replay for both self-attn and cross-attn shapes
        ref = attn.attn_impl.forward(q, k, v)
        q_buf, k_buf, v_buf = q.clone(), k.clone(), v.clone()
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            g_out = attn.attn_impl.forward(q_buf, k_buf, v_buf)
        q_buf.copy_(q)
        k_buf.copy_(k)
        v_buf.copy_(v)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_out, ref)
