"""sam_rel_pos_attention must be as accurate as SDPA with the materialized bias."""

import sys
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.attention.sam_rel_pos_attention import (
    can_use_sam_rel_pos_attention,
    sam_rel_pos_attention,
)
from sglang.kernels.selector import select_kernel
from sglang.kernels.spec import PlatformInfo
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.sam import sam_rel_pos_attention_reference

register_cuda_ci(est_time=220, stage="base-b-kernel-unit", runner_config="1-gpu-small")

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
    [(1, 64, 64), (2, 40, 40), (6, 48, 48), (1, 128, 128), (3, 10, 13), (1, 5, 7)],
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
        lambda: _inputs(device="cpu"),
        lambda: _inputs(head_dim=32),
        lambda: (*_inputs()[:4], _inputs()[4][..., :-1]),
        lambda: _inputs(batch=2**16 // HEADS + 1, height=1, width=1),
    ],
    ids=["fp16", "cpu", "head_dim_32", "rel_w_too_narrow", "grid_too_large"],
)
def test_unsupported_inputs_are_rejected(make):
    assert not can_use_sam_rel_pos_attention(*make())


@pytest.mark.parametrize(
    "platform,available",
    [
        (PlatformInfo("cuda", 8, 0), True),
        (PlatformInfo("cuda", 7, 5), False),
        (PlatformInfo("hip", 9, 4), False),
        (PlatformInfo("cpu"), False),
    ],
    ids=["sm80", "sm75", "rocm", "cpu"],
)
def test_platform_gate(platform: PlatformInfo, available: bool):
    spec = select_kernel("attention.sam_rel_pos_attention")
    assert spec.is_available(platform) == available


@pytest.mark.parametrize("batch,image_size", [(1, 1024), (2, 640)])
def test_sam_encoder_as_accurate_as_the_sdpa_path(batch: int, image_size: int):
    from sglang.srt.models import deepseek_ocr

    torch.manual_seed(20261206)
    sam = deepseek_ocr.build_sam_vit_b().cuda()
    for block in sam.blocks:
        block.attn.rel_pos_h.data.normal_()
        block.attn.rel_pos_w.data.normal_()
    deepseek_ocr.clear_sam_rel_pos_cache()
    fused_blocks = [i for i, b in enumerate(sam.blocks) if b.attn.use_fused_rel_pos]
    assert fused_blocks == [2, 5, 8, 11]

    image = torch.randn(batch, 3, image_size, image_size, device="cuda")
    with torch.inference_mode():
        expected = sam(image)  # fp32 takes the SDPA path
    sam.bfloat16()
    spy = mock.patch.object(
        deepseek_ocr, "sam_rel_pos_attention", wraps=sam_rel_pos_attention
    )
    with torch.inference_mode(), spy as calls:
        fused = sam(image.bfloat16())
        for block in sam.blocks:
            block.attn.use_fused_rel_pos = False
        sdpa = sam(image.bfloat16())
    assert calls.call_count == len(fused_blocks)
    error = ((fused - expected).norm() / expected.norm()).item()
    sdpa_error = ((sdpa - expected).norm() / expected.norm()).item()
    assert error <= 2 * sdpa_error, (error, sdpa_error)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
