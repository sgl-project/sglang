"""sam_rel_pos_attention must be as accurate as SDPA with the materialized bias."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.sam_rel_pos_attention import (
    can_use_sam_rel_pos_attention,
    sam_rel_pos_attention,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.sam import sam_rel_pos_attention_reference

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HEADS = 12


def _inputs(
    batch=1, height=8, width=8, head_dim=64, dtype=torch.bfloat16, device="cuda"
):
    tokens = height * width
    # q, k and v are strided views of one qkv projection, as in the SAM block.
    qkv = torch.randn(batch, tokens, 3, HEADS, head_dim, dtype=dtype, device=device)
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
    # A large bias makes rounding errors in the bias term visible.
    rel_h = 4 * torch.randn(batch, HEADS, tokens, height, 1, dtype=dtype, device=device)
    rel_w = 4 * torch.randn(batch, HEADS, tokens, 1, width, dtype=dtype, device=device)
    return q, k, v, rel_h, rel_w


@pytest.mark.parametrize(
    "batch,height,width",
    # 1024 global view, 640 and 768 crops, a 2048 view, and partial tiles.
    [(1, 64, 64), (2, 40, 40), (6, 48, 48), (1, 128, 128), (3, 10, 13)],
)
def test_as_accurate_as_sdpa(batch: int, height: int, width: int):
    torch.manual_seed(20261206)
    inputs = _inputs(batch, height, width)
    assert can_use_sam_rel_pos_attention(*inputs)
    expected = sam_rel_pos_attention_reference(*inputs)
    sdpa = sam_rel_pos_attention_reference(*inputs, dtype=torch.bfloat16)
    fused = sam_rel_pos_attention(*inputs, scale=64**-0.5)
    error = (fused - expected).abs().max().item()
    sdpa_error = (sdpa - expected).abs().max().item()
    assert error <= 2 * sdpa_error, (error, sdpa_error)


@pytest.mark.parametrize(
    "make",
    [
        lambda: _inputs(dtype=torch.float16),
        lambda: _inputs(dtype=torch.float32),
        lambda: _inputs(device="cpu"),
        lambda: _inputs(head_dim=32),
        lambda: (*_inputs()[:4], _inputs()[4][..., :-1]),
    ],
    ids=["fp16", "fp32", "cpu", "head_dim_32", "rel_w_too_narrow"],
)
def test_unsupported_inputs_take_the_sdpa_path(make):
    assert not can_use_sam_rel_pos_attention(*make())


@pytest.mark.parametrize("batch,image_size", [(1, 1024), (2, 640)])
def test_sam_encoder_matches_the_sdpa_path(batch: int, image_size: int):
    from sglang.srt.models.deepseek_ocr import build_sam_vit_b, clear_sam_rel_pos_cache

    torch.manual_seed(20261206)
    sam = build_sam_vit_b().to("cuda", torch.bfloat16)
    for block in sam.blocks:
        block.attn.rel_pos_h.data.normal_()
        block.attn.rel_pos_w.data.normal_()
    clear_sam_rel_pos_cache()
    fused = [i for i, block in enumerate(sam.blocks) if block.attn.use_fused_rel_pos]
    assert fused == [2, 5, 8, 11]

    image = torch.randn(batch, 3, image_size, image_size, device="cuda").bfloat16()
    with torch.inference_mode():
        actual = sam(image)
        for i in fused:
            sam.blocks[i].attn.use_fused_rel_pos = False
        expected = sam(image)
    similarity = F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert similarity.item() > 0.999


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
