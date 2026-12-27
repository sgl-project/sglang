# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.rope import qwen_qkv_epilogue_jit as epilogue_mod
from sglang.kernels.ops.diffusion.rope.qwen_qkv_epilogue_jit import (
    try_fused_qwen_qkv_epilogue,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.qwen_image import (
    pad_qwen_prompt_kwargs,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    QwenImageCrossAttention,
)


def _is_sm90_cuda() -> bool:
    return torch.cuda.is_available() and current_arch().is_sm(9, 0)


requires_sm90_cuda = pytest.mark.skipif(
    not _is_sm90_cuda(), reason="requires NVIDIA Hopper SM90 CUDA GPU"
)


@requires_sm90_cuda
@torch.no_grad()
def test_qwen_qkv_epilogue_img_first_and_cold_capture_guard(monkeypatch):
    torch.manual_seed(0)
    device = torch.device("cuda")
    s_img, s_txt, heads, hd = 256, 64, 24, 128
    img_qkv = torch.randn(1, s_img, 3 * heads * hd, device=device, dtype=torch.bfloat16)
    txt_qkv = torch.randn(1, s_txt, 3 * heads * hd, device=device, dtype=torch.bfloat16)
    iq, ik, iv = [t.view(1, s_img, heads, hd) for t in img_qkv.chunk(3, dim=-1)]
    tq, tk, tv = [t.view(1, s_txt, heads, hd) for t in txt_qkv.chunk(3, dim=-1)]
    w = [torch.randn(hd, device=device, dtype=torch.bfloat16) for _ in range(4)]
    ic = torch.randn(s_img, hd, device=device, dtype=torch.float32)
    tc = torch.randn(s_txt, hd, device=device, dtype=torch.float32)

    args = (iq, ik, iv, tq, tk, tv, *w, ic, tc, 1e-6, 1e-6)
    with monkeypatch.context() as context:
        context.setattr(epilogue_mod, "_WARMED", False)
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            cold = try_fused_qwen_qkv_epilogue(*args, img_first=True)
        assert cold is None

    text_first = try_fused_qwen_qkv_epilogue(*args, img_first=False)
    image_first = try_fused_qwen_qkv_epilogue(*args, img_first=True)
    assert len(text_first) == len(image_first) == 3
    for ref, actual in zip(text_first, image_first):
        assert torch.equal(actual[:, :s_img], ref[:, s_txt:])
        assert torch.equal(actual[:, s_img:], ref[:, :s_txt])


@requires_sm90_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@pytest.mark.parametrize("valid_txt", [1, 17, 47, 64])
@torch.no_grad()
def test_qwen_cross_attn_sm90_tail_parity_and_cudagraph_replay(valid_txt: int) -> None:
    torch.manual_seed(13)
    device = torch.device("cuda")
    dim, heads, hd = 3072, 24, 128
    s_img, bucket = 128, 64

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        attn = QwenImageCrossAttention(
            dim=dim,
            num_heads=heads,
            head_dim=hd,
            added_kv_proj_dim=dim,
            out_bias=True,
            qk_norm=True,
            eps=1e-6,
            context_pre_only=False,
            out_dim=dim,
            quant_config=None,
        ).to(device=device, dtype=torch.bfloat16)
    finally:
        torch.set_default_dtype(prev_dtype)
    for p in attn.parameters():
        p.normal_(mean=0.0, std=0.02)
    assert attn.can_use_sm90_tail_attn()

    x_img = torch.randn(1, s_img, dim, device=device, dtype=torch.bfloat16)
    x_txt = torch.randn(1, bucket, dim, device=device, dtype=torch.bfloat16)
    img_cs = torch.randn(s_img, hd, device=device, dtype=torch.float32)
    txt_cs = torch.randn(bucket, hd, device=device, dtype=torch.float32)
    txt_mask = torch.zeros(1, bucket, device=device, dtype=torch.bool)
    txt_mask[0, :valid_txt] = True
    joint_mask = torch.cat(
        [txt_mask, torch.ones(1, s_img, device=device, dtype=torch.bool)], dim=1
    )

    def attend(mask, **kwargs):
        return attn(
            x_img,
            x_txt,
            image_rotary_emb=(img_cs, txt_cs),
            encoder_hidden_states_mask=mask,
            **kwargs,
        )[:2]

    with set_forward_context(current_timestep=0, attn_metadata=None):
        ref_img, ref_txt = attend(txt_mask, attn_mask=joint_mask)
    cu = torch.tensor([0, s_img + valid_txt], device=device, dtype=torch.int32)
    fast_img, fast_txt = attend(txt_mask, sm90_tail_cu_seqlens=cu)

    assert torch.allclose(fast_img, ref_img, rtol=2e-2, atol=2e-2)
    assert torch.allclose(
        fast_txt[:, :valid_txt], ref_txt[:, :valid_txt], rtol=2e-2, atol=2e-2
    )
    assert torch.isfinite(fast_txt).all()

    cu_buf = torch.tensor([0, s_img + bucket], device=device, dtype=torch.int32)
    mask_buf = torch.ones(1, bucket, device=device, dtype=torch.bool)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        g_img, g_txt = attend(mask_buf, sm90_tail_cu_seqlens=cu_buf)

    cu_buf[1] = s_img + valid_txt
    mask_buf.copy_(txt_mask)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_img, fast_img)
    assert torch.equal(g_txt, fast_txt)


@pytest.mark.parametrize("explicit", [False, True])
def test_qwen_padder_marks_only_synthesized_prefix_masks(explicit):
    mask = torch.tensor([[True, False, True, False]]) if explicit else None
    length = 4 if explicit else 19
    inputs = {
        "encoder_hidden_states": [torch.zeros(1, length, 32)],
        "encoder_hidden_states_mask": mask,
        "txt_seq_lens": None if explicit else [length],
        "freqs_cis": (torch.zeros(16, 8), torch.ones(length, 8)),
    }
    padded = pad_qwen_prompt_kwargs(inputs, object(), (64,))
    flags = padded.get("attention_kwargs") or {}
    if explicit:
        assert "_prefix_text_mask" not in flags
        assert torch.equal(padded["encoder_hidden_states_mask"][:, :length], mask)
    else:
        assert flags["_prefix_text_mask"] is True
    assert not padded["encoder_hidden_states_mask"][:, length:].any()


@requires_sm90_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_qwen_precompute_timestep_modulations_parity_and_guards() -> None:
    from sglang.multimodal_gen.configs.models.dits.qwenimage import (
        QwenImageDitConfig,
    )
    from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
        QwenImageTransformer2DModel,
    )

    torch.manual_seed(7)
    device = torch.device("cuda")
    cfg = QwenImageDitConfig()
    cfg.arch_config.num_layers = 2
    cfg.arch_config.num_attention_heads = 4
    cfg.arch_config.attention_head_dim = 64
    cfg.arch_config.joint_attention_dim = 256
    cfg.arch_config.in_channels = 64
    cfg.arch_config.out_channels = 64
    cfg.arch_config.axes_dims_rope = (16, 24, 24)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = QwenImageTransformer2DModel(
            config=cfg, hf_config={}, quant_config=None
        ).to(device=device, dtype=torch.bfloat16)
    finally:
        torch.set_default_dtype(prev_dtype)
    model.eval()
    for p_param in model.parameters():
        p_param.normal_(mean=0.0, std=0.02)

    # Verify fixed per-step slice shape across warmup (T=1) and serving (T=6)
    ts_short = torch.tensor([999.0], device=device, dtype=torch.float32)
    ts_long = torch.linspace(1000.0, 20.0, 6, device=device, dtype=torch.float32)
    mods_short = model.precompute_timestep_modulations(ts_short, dtype=torch.bfloat16)
    mods_long = model.precompute_timestep_modulations(ts_long, dtype=torch.bfloat16)
    assert mods_short is not None and mods_long is not None
    assert mods_short[0].shape == mods_long[0].shape == (2, 2, 1, 6 * 256)

    # Parity vs per-step img_mod[1] / txt_mod[1]
    for step_idx in range(ts_long.numel()):
        t_step = (ts_long[step_idx : step_idx + 1] / 1000).to(torch.bfloat16)
        temb = model.time_text_embed(t_step, t_step)
        temb_silu = torch.nn.functional.silu(temb)
        for blk_idx, blk in enumerate(model.transformer_blocks):
            ref_img, _ = blk.img_mod[1](temb_silu)
            ref_txt, _ = blk.txt_mod[1](temb_silu)
            assert torch.allclose(
                mods_long[step_idx, blk_idx, 0], ref_img, rtol=1e-2, atol=1e-2
            )
            assert torch.allclose(
                mods_long[step_idx, blk_idx, 1], ref_txt, rtol=1e-2, atol=1e-2
            )

    model.transformer_blocks[0].img_mod[1].bias.add_(0.25)
    mods_after = model.precompute_timestep_modulations(ts_short, dtype=torch.bfloat16)
    assert mods_after is not None
    assert not torch.equal(mods_after[0, 0, 0], mods_short[0, 0, 0])

    h = (
        model.transformer_blocks[0]
        .img_mod[1]
        .register_forward_hook(lambda m, inp, out: out)
    )
    try:
        assert (
            model.precompute_timestep_modulations(ts_long, dtype=torch.bfloat16) is None
        )
    finally:
        h.remove()

    # Guard: zero_cond_t disables precompute
    model.zero_cond_t = True
    try:
        assert (
            model.precompute_timestep_modulations(ts_long, dtype=torch.bfloat16) is None
        )
    finally:
        model.zero_cond_t = False
