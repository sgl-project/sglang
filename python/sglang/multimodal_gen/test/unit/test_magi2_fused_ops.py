# SPDX-License-Identifier: Apache-2.0
"""End-to-end dispatch tests for MAGI-2 Preview block fusion and quality gating."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2PreviewArchConfig
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import magi2_preview as preview_mod
from sglang.multimodal_gen.runtime.models.dits.magi2_preview import Magi2PreviewBlock


class _StubAttn(nn.Module):
    def forward(self, q, k, v, *, cu_seqlens, max_seqlen):
        return (0.5 * q + 0.3 * k + 0.2 * v).to(q.dtype)


def _req(quality: str) -> SimpleNamespace:
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_magi2_preview_block_forward_end_to_end_and_quality_gate(monkeypatch):
    """Exercise Magi2PreviewBlock.forward + Magi2PreviewAttention.forward + Magi2DenseMLP._forward_pre_normed."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = Magi2PreviewArchConfig(
        num_layers=1,
        hidden_size=512,
        head_dim=128,
        num_attention_heads=4,
        num_stream=4,
        mm_layers=(0,),
        dense_intermediate_size=1024,
        num_modality=3,
    )

    blk = (
        Magi2PreviewBlock(cfg, layer_idx=0)
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    for name, param in blk.named_parameters():
        if "norm" in name:
            param.data.normal_(1.0, 0.1)
        elif "mhc_" in name:
            param.data = param.data.float()
            if "phi_fused" in name:
                param.data.normal_(0.0, 0.02)
        else:
            param.data.normal_(0.0, 0.02)
    blk.mhc_attn.float()
    blk.mhc_mlp.float()
    blk.attention.attn = _StubAttn()

    T = 128
    streams = torch.randn((T, 4, 512), dtype=torch.bfloat16, device=device)
    streams_orig = streams.clone()
    rope = torch.randn((T, 96), dtype=torch.float32, device=device)
    mod_ids = torch.cat(
        [
            torch.zeros(64, dtype=torch.long, device=device),
            torch.ones(32, dtype=torch.long, device=device),
            torch.full((32,), 2, dtype=torch.long, device=device),
        ]
    )
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)

    calls = {"mhc_prep": 0, "qkv_rope": 0}
    orig_prep = preview_mod.magi2_preview_mhc_prep
    orig_qkv = preview_mod.magi2_qkv_norm_rope_perm

    def _spy_prep(*args, **kwargs):
        calls["mhc_prep"] += 1
        return orig_prep(*args, **kwargs)

    def _spy_qkv(*args, **kwargs):
        calls["qkv_rope"] += 1
        return orig_qkv(*args, **kwargs)

    monkeypatch.setattr(preview_mod, "magi2_preview_mhc_prep", _spy_prep)
    monkeypatch.setattr(preview_mod, "magi2_qkv_norm_rope_perm", _spy_qkv)

    # 1. quality="exact" and quality="lossless" stay on the reference path (0 fused calls)
    with torch.inference_mode(), set_forward_context(0, None, _req("exact")):
        assert not request_allows("high")
        out_exact = blk(
            streams, rope=rope, modality_ids=mod_ids, cu_seqlens=cu, max_seqlen=T
        )
    assert calls == {"mhc_prep": 0, "qkv_rope": 0}

    # 2. quality="high" activates both fused mHC and shared magi2_qkv_norm_rope_perm!
    with torch.inference_mode(), set_forward_context(0, None, _req("high")):
        assert request_allows("high")
        out_high = blk(
            streams, rope=rope, modality_ids=mod_ids, cu_seqlens=cu, max_seqlen=T
        )
    assert calls == {"mhc_prep": 1, "qkv_rope": 1}
    assert torch.equal(streams, streams_orig)
    cos = torch.nn.functional.cosine_similarity(
        out_exact.float().reshape(-1), out_high.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.9999, f"Magi2PreviewBlock fused parity cos={cos:.6f}"
