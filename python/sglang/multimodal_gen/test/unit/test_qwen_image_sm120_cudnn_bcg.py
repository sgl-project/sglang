# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 single-segment cuDNN FE tail-masked attention in
QwenImageTransformer2DModel."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.qwen_image import (
    pad_qwen_prompt_kwargs,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import qwen_image_sm120_cudnn_bcg as cmod
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    QwenImageCrossAttention,
    _project_into,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.usefixtures("single_process_model_parallel"),
]


def _has_sm120_cudnn() -> bool:
    return torch.cuda.is_available() and cmod.is_sm120_cudnn_1seg_supported(0)


def _init_weights(mod: nn.Module, std: float = 0.02) -> None:
    with torch.no_grad():
        for p in mod.parameters():
            nn.init.normal_(p, mean=0.0, std=std)


def test_pad_qwen_prompt_kwargs_marks_synthesized_prefix_mask():
    ehs = torch.randn(1, 35, 3584, device="cuda", dtype=torch.bfloat16)
    img_c = torch.randn(1024, 128, device="cuda", dtype=torch.float32)
    txt_c = torch.randn(35, 128, device="cuda", dtype=torch.float32)
    out = pad_qwen_prompt_kwargs(
        {
            "encoder_hidden_states": ehs,
            "freqs_cis": (img_c, txt_c),
            "txt_seq_lens": [35],
        },
        current_model=None,
        buckets=(64, 128),
    )
    assert out["attention_kwargs"]["_prefix_text_mask"] is True
    assert out["encoder_hidden_states_mask"].shape == (1, 64)
    assert int(out["encoder_hidden_states_mask"].sum().item()) == 35

    # Explicit caller mask must NOT be tagged as synthesized prefix mask
    explicit_mask = torch.ones(1, 35, device="cuda", dtype=torch.bool)
    explicit_mask[0, 5] = False
    out_explicit = pad_qwen_prompt_kwargs(
        {
            "encoder_hidden_states": ehs,
            "encoder_hidden_states_mask": explicit_mask,
            "freqs_cis": (img_c, txt_c),
            "txt_seq_lens": [35],
        },
        current_model=None,
        buckets=(64, 128),
    )
    assert not (out_explicit.get("attention_kwargs") or {}).get("_prefix_text_mask")


def test_prepare_guards_reject_exact_explicit_and_missing_freqs():
    h = torch.randn(1, 1024, 3072, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, 64, device="cuda", dtype=torch.bool)
    mask[0, 35:] = False
    freqs = (
        torch.randn(1024, 128, device="cuda", dtype=torch.float32),
        torch.randn(64, 128, device="cuda", dtype=torch.float32),
    )

    batch_exact = Req(prompt="t", quality="exact")
    with torch.no_grad(), set_forward_context(0, None, batch_exact):
        assert (
            cmod.maybe_prepare_sm120_cudnn_seq_len(
                hidden_states=h,
                encoder_hidden_states_mask=mask,
                freqs_cis=freqs,
                attention_kwargs={"_prefix_text_mask": True},
                sp_world_size=1,
            )
            is None
        )

    batch_lossless = Req(prompt="t", quality="lossless")
    with torch.no_grad(), set_forward_context(0, None, batch_lossless):
        # Missing _prefix_text_mask
        assert (
            cmod.maybe_prepare_sm120_cudnn_seq_len(
                hidden_states=h,
                encoder_hidden_states_mask=mask,
                freqs_cis=freqs,
                attention_kwargs={},
                sp_world_size=1,
            )
            is None
        )
        # Missing freqs_cis
        assert (
            cmod.maybe_prepare_sm120_cudnn_seq_len(
                hidden_states=h,
                encoder_hidden_states_mask=mask,
                freqs_cis=None,
                attention_kwargs={"_prefix_text_mask": True},
                sp_world_size=1,
            )
            is None
        )
        # SP > 1
        assert (
            cmod.maybe_prepare_sm120_cudnn_seq_len(
                hidden_states=h,
                encoder_hidden_states_mask=mask,
                freqs_cis=freqs,
                attention_kwargs={"_prefix_text_mask": True},
                sp_world_size=2,
            )
            is None
        )


@pytest.mark.skipif(not _has_sm120_cudnn(), reason="SM120 + cudnn frontend required")
def test_sm120_cudnn_tail_masked_attn_parity_and_single_graph_dynamic_replay():
    torch.manual_seed(123)
    S_img, S_txt, valid_1, valid_2 = 1024, 64, 37, 19
    attn = QwenImageCrossAttention(
        dim=3072,
        num_heads=24,
        head_dim=128,
        added_kv_proj_dim=3072,
        out_bias=True,
        qk_norm=True,
    ).to(device="cuda", dtype=torch.bfloat16)
    _init_weights(attn)

    h = torch.randn(1, S_img, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
    e = torch.randn(1, S_txt, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
    img_c = torch.randn(S_img, 128, device="cuda", dtype=torch.float32)
    txt_c = torch.randn(S_txt, 128, device="cuda", dtype=torch.float32)
    mask = torch.zeros(1, S_txt, device="cuda", dtype=torch.bool)
    mask[0, :valid_1] = True

    batch_exact = Req(prompt="t", quality="exact")
    batch_lossless = Req(prompt="t", quality="lossless")

    # 1. Parity vs unpadded exact reference for valid_1 tokens
    with torch.no_grad():
        with set_forward_context(0, None, batch_exact):
            ref_img, ref_txt, _, _ = attn(h, e[:, :valid_1], (img_c, txt_c[:valid_1]))
        with set_forward_context(0, None, batch_lossless):
            sq = cmod.maybe_prepare_sm120_cudnn_seq_len(
                hidden_states=h,
                encoder_hidden_states_mask=mask,
                freqs_cis=(img_c, txt_c),
                attention_kwargs={"_prefix_text_mask": True},
                sp_world_size=1,
            )
            assert sq is not None
            got_img, got_txt, _, _ = attn(
                h,
                e,
                (img_c, txt_c),
                encoder_hidden_states_mask=mask,
                _sm120_cudnn_seq_len=sq,
            )
    assert (got_img - ref_img).abs().max().item() <= 0.02
    assert (got_txt[:, :valid_1] - ref_txt).abs().max().item() <= 0.02

    # 2. Capture in a single CUDA graph and replay with mutated mask (valid_2)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), set_forward_context(0, None, batch_lossless):
        with torch.cuda.stream(s):
            sq_warm = cmod.maybe_prepare_sm120_cudnn_seq_len(
                hidden_states=h,
                encoder_hidden_states_mask=mask,
                freqs_cis=(img_c, txt_c),
                attention_kwargs={"_prefix_text_mask": True},
                sp_world_size=1,
            )
            attn(
                h,
                e,
                (img_c, txt_c),
                encoder_hidden_states_mask=mask,
                _sm120_cudnn_seq_len=sq_warm,
            )
        torch.cuda.current_stream().wait_stream(s)

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            sq_cap = cmod.maybe_prepare_sm120_cudnn_seq_len(
                hidden_states=h,
                encoder_hidden_states_mask=mask,
                freqs_cis=(img_c, txt_c),
                attention_kwargs={"_prefix_text_mask": True},
                sp_world_size=1,
            )
            out_img_g, out_txt_g, _, _ = attn(
                h,
                e,
                (img_c, txt_c),
                encoder_hidden_states_mask=mask,
                _sm120_cudnn_seq_len=sq_cap,
            )

        # Mutate mask to valid_2 tokens without recapturing
        mask.zero_()
        mask[0, :valid_2] = True
        cg.replay()
        torch.cuda.synchronize()

    with torch.no_grad(), set_forward_context(0, None, batch_exact):
        ref_img2, ref_txt2, _, _ = attn(h, e[:, :valid_2], (img_c, txt_c[:valid_2]))
    assert (out_img_g - ref_img2).abs().max().item() <= 0.02
    assert (out_txt_g[:, :valid_2] - ref_txt2).abs().max().item() <= 0.02


@pytest.mark.skipif(not _has_sm120_cudnn(), reason="SM120 + cudnn frontend required")
def test_cold_capture_guard_returns_none():
    attn = QwenImageCrossAttention(
        dim=3072,
        num_heads=24,
        head_dim=128,
        added_kv_proj_dim=3072,
        out_bias=True,
        qk_norm=True,
    ).to(device="cuda", dtype=torch.bfloat16)
    _init_weights(attn)
    S_img, S_txt = 256, 64
    h = torch.randn(1, S_img, 3072, device="cuda", dtype=torch.bfloat16)
    e = torch.randn(1, S_txt, 3072, device="cuda", dtype=torch.bfloat16)
    img_c = torch.randn(S_img, 128, device="cuda", dtype=torch.float32)
    txt_c = torch.randn(S_txt, 128, device="cuda", dtype=torch.float32)
    mask = torch.ones(1, S_txt, device="cuda", dtype=torch.bool)
    sq = torch.tensor([[[[S_img + S_txt]]]], device="cuda", dtype=torch.int32)

    key = (0, 24, S_img + S_txt, 128)
    cmod._CUDNN_PLANS.pop(key, None)

    batch_lossless = Req(prompt="t", quality="lossless")
    cg = torch.cuda.CUDAGraph()
    with torch.no_grad(), set_forward_context(0, None, batch_lossless):
        with torch.cuda.graph(cg):
            out = cmod.try_sm120_cudnn_tail_masked_qkv_attn(
                cross_attn=attn,
                hidden_states=h,
                encoder_hidden_states=e,
                image_rotary_emb=(img_c, txt_c),
                freqs_complex=None,
                encoder_hidden_states_mask=mask,
                sm120_seq_len=sq,
                sp_text_sharded=False,
                sp_txt_pad=0,
                project_into_fn=_project_into,
            )
    assert out is None
    assert key not in cmod._CUDNN_PLANS
