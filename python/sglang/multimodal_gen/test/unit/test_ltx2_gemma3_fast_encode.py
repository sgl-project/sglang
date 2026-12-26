# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LTX-2 Gemma3 bit-exact CUDA kernels, compact packing, and quality-high gating."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.kernels.ops.diffusion.norm.gemma3_rmsnorm_rope_jit import (
    can_use_gemma3_post_norm_add_pre_norm_bitexact,
    can_use_gemma3_qk_rmsnorm_rope_256_bitexact,
    can_use_gemma3_rmsnorm_bitexact,
    gemma3_post_norm_add_pre_norm_bitexact,
    gemma3_qk_rmsnorm_rope_256_bitexact,
    gemma3_rmsnorm_bitexact,
)
from sglang.multimodal_gen.configs.models.encoders.base import BaseEncoderOutput
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import (
    LTX2PipelineConfig,
    _gemma_postprocess_func,
    pack_text_embeds,
    pack_text_embeds_v2,
)
from sglang.multimodal_gen.runtime.models.encoders.gemma_3 import (
    Gemma3RMSNorm,
    _compute_shared_left_pad_len,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)

_CUDA_NVIDIA = torch.cuda.is_available() and torch.version.hip is None


def _ref_gemma3_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = out * (1.0 + weight.float())
    return out.type_as(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@pytest.mark.skipif(not _CUDA_NVIDIA, reason="Requires NVIDIA CUDA GPU")
@pytest.mark.parametrize(
    "shape",
    [(1024, 3840), (1, 1024, 3840), (2, 50, 3840), (16, 256), (16384, 256)],
)
def test_gemma3_rmsnorm_bitexact(shape: tuple[int, ...]) -> None:
    torch.manual_seed(123)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 2.5
    w = torch.randn(shape[-1], device="cuda", dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        assert can_use_gemma3_rmsnorm_bitexact(x, w)
        ref = _ref_gemma3_rmsnorm(x, w, 1e-6)
        got = gemma3_rmsnorm_bitexact(x, w, 1e-6)
        assert torch.equal(ref, got)


@pytest.mark.skipif(not _CUDA_NVIDIA, reason="Requires NVIDIA CUDA GPU")
def test_gemma3_rmsnorm_guards() -> None:
    x = torch.randn((15, 3840), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((3840,), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        assert not can_use_gemma3_rmsnorm_bitexact(x, w)  # rows < 16
        x_bad_dim = torch.randn((32, 300), device="cuda", dtype=torch.bfloat16)
        w_bad_dim = torch.randn((300,), device="cuda", dtype=torch.bfloat16)
        assert not can_use_gemma3_rmsnorm_bitexact(x_bad_dim, w_bad_dim)
        x_fp16 = torch.randn((32, 256), device="cuda", dtype=torch.float16)
        w_fp16 = torch.randn((256,), device="cuda", dtype=torch.float16)
        assert not can_use_gemma3_rmsnorm_bitexact(x_fp16, w_fp16)
    # Grad enabled must fall back cleanly
    x_ok = torch.randn((32, 256), device="cuda", dtype=torch.bfloat16)
    w_ok = torch.randn((256,), device="cuda", dtype=torch.bfloat16)
    with torch.enable_grad():
        assert not can_use_gemma3_rmsnorm_bitexact(x_ok, w_ok)


@pytest.mark.skipif(not _CUDA_NVIDIA, reason="Requires NVIDIA CUDA GPU")
@pytest.mark.parametrize("shape", [(1, 1024, 3840), (2, 50, 3840), (1, 17, 3840)])
def test_gemma3_post_norm_add_pre_norm_bitexact(shape: tuple[int, ...]) -> None:
    torch.manual_seed(456)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 2.0
    res = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 2.0
    w_post = torch.randn(shape[-1], device="cuda", dtype=torch.bfloat16) * 0.5
    w_pre = torch.randn(shape[-1], device="cuda", dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        assert can_use_gemma3_post_norm_add_pre_norm_bitexact(x, res, w_post, w_pre)
        ref_res = res + _ref_gemma3_rmsnorm(x, w_post, 1e-6)
        ref_norm = _ref_gemma3_rmsnorm(ref_res, w_pre, 1e-6)
        got_res, got_norm = gemma3_post_norm_add_pre_norm_bitexact(
            x, res, w_post, w_pre, 1e-6
        )
        assert torch.equal(ref_res, got_res)
        assert torch.equal(ref_norm, got_norm)


@pytest.mark.skipif(not _CUDA_NVIDIA, reason="Requires NVIDIA CUDA GPU")
@pytest.mark.parametrize(
    "bsz,seq_len,cos_b",
    [(1, 1024, 1), (2, 1024, 1), (2, 64, 2), (1, 19, 1)],
)
def test_gemma3_qk_rmsnorm_rope_256_bitexact(
    bsz: int, seq_len: int, cos_b: int
) -> None:
    torch.manual_seed(789)
    hq, hk, dim = 16, 8, 256
    qkv = (
        torch.randn(
            (bsz, seq_len, (hq + 2 * hk) * dim), device="cuda", dtype=torch.bfloat16
        )
        * 2.0
    )
    qw = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.5
    kw = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.5
    cos = torch.randn((cos_b, seq_len, 1, dim), device="cuda", dtype=torch.bfloat16)
    sin = torch.randn((cos_b, seq_len, 1, dim), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        assert can_use_gemma3_qk_rmsnorm_rope_256_bitexact(
            qkv, qw, kw, cos, sin, hq, hk
        )
        q_lin, k_lin, _ = qkv.split([hq * dim, hk * dim, hk * dim], dim=-1)
        q_ref = _ref_gemma3_rmsnorm(q_lin.view(bsz, seq_len, hq, dim), qw, 1e-6)
        k_ref = _ref_gemma3_rmsnorm(k_lin.view(bsz, seq_len, hk, dim), kw, 1e-6)
        q_ref = q_ref * cos + _rotate_half(q_ref) * sin
        k_ref = k_ref * cos + _rotate_half(k_ref) * sin

        q_got, k_got = gemma3_qk_rmsnorm_rope_256_bitexact(
            qkv, qw, kw, cos, sin, hq, hk, 1e-6
        )
        assert torch.equal(q_ref, q_got)
        assert torch.equal(k_ref, k_got)


@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("pre_compacted", [False, True])
def test_gemma_postprocess_compact_packing_bitexact(
    use_v2: bool, pre_compacted: bool
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(321)
    bsz, seq_len, hidden_dim, num_layers = 2, 128, 64, 5
    hs_full = tuple(
        torch.randn((bsz, seq_len, hidden_dim), device=device, dtype=torch.bfloat16)
        for _ in range(num_layers)
    )
    mask = torch.zeros((bsz, seq_len), device=device, dtype=torch.long)
    mask[0, -25:] = 1
    mask[1, -13:] = 1
    pad_len = _compute_shared_left_pad_len(mask)
    assert pad_len == seq_len - 25

    stacked_full = torch.stack(hs_full, dim=-1)
    if use_v2:
        ref = pack_text_embeds_v2(stacked_full, mask)
    else:
        ref = pack_text_embeds(stacked_full, mask.sum(dim=-1), padding_side="left")

    cfg = SimpleNamespace(
        dit_config=SimpleNamespace(
            arch_config=SimpleNamespace(caption_proj_before_connector=use_v2)
        )
    )
    if pre_compacted:
        outputs = BaseEncoderOutput(
            last_hidden_state=hs_full[-1][:, pad_len:, :],
            hidden_states=tuple(h[:, pad_len:, :] for h in hs_full),
            left_pad_len=pad_len,
        )
    else:
        outputs = BaseEncoderOutput(
            last_hidden_state=hs_full[-1],
            hidden_states=hs_full,
        )
    got = _gemma_postprocess_func(outputs, {"attention_mask": mask}, cfg)
    assert torch.equal(ref, got)


def test_gemma3_rmsnorm_module_bitexact_on_cuda_and_cpu() -> None:
    torch.manual_seed(99)
    for device in ["cpu", "cuda"] if _CUDA_NVIDIA else ["cpu"]:
        mod = Gemma3RMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            mod.weight.copy_(
                torch.randn(256, device=device, dtype=torch.bfloat16) * 0.3
            )
            x = torch.randn((2, 32, 256), device=device, dtype=torch.bfloat16) * 2.0
            ref = _ref_gemma3_rmsnorm(x, mod.weight, 1e-6)
            got = mod(x)
            assert torch.equal(ref, got)


def test_text_encoding_stage_ltx2_quality_gating() -> None:
    fake_gemma = SimpleNamespace(supports_cfg_batch_encode=True)
    stage = TextEncodingStage(text_encoders=[fake_gemma], tokenizers=[MagicMock()])

    ltx2_cfg = LTX2PipelineConfig()
    sa = SimpleNamespace(
        disable_conditioning_cache=True,
        pipeline_config=ltx2_cfg,
    )

    def _make_batch(quality: str) -> SimpleNamespace:
        return SimpleNamespace(
            do_classifier_free_guidance=True,
            negative_prompt="blurry",
            max_sequence_length=None,
            sampling_params=SimpleNamespace(quality=quality),
        )

    assert not stage._can_batch_cfg_prompts(_make_batch("exact"), sa)
    assert stage._can_batch_cfg_prompts(_make_batch("lossless"), sa)
    assert stage._can_batch_cfg_prompts(_make_batch("high"), sa)

    sa_cached = SimpleNamespace(
        disable_conditioning_cache=False,
        pipeline_config=ltx2_cfg,
    )
    assert not stage._can_batch_cfg_prompts(_make_batch("high"), sa_cached)
