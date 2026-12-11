# SPDX-License-Identifier: Apache-2.0
"""Offline SD3 Medium regression with a local Diffusers-format checkpoint.

Set SGLANG_SD3_MODEL_PATH to enable. Set SGLANG_SD3_MAX_MEDIAN_LATENCY_MS
to enforce a warm-latency budget for the target accelerator.
"""

import math
import os

import pytest

from sglang.multimodal_gen.test.scripts.validate_sd3 import generate


@pytest.fixture
def model_path():
    path = os.environ.get("SGLANG_SD3_MODEL_PATH")
    if not path:
        pytest.skip("Set SGLANG_SD3_MODEL_PATH to a local SD3 Medium checkpoint")
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not current_platform.is_npu():
        pytest.skip("SD3 Ascend regression requires an available NPU")
    return path


def test_sd3_ascend_text_to_image(model_path, tmp_path):
    summary = generate(
        model_path, "npu", tmp_path, size=512, steps=4, warmup=0, repeats=1
    )
    assert (tmp_path / "image.png").is_file()
    assert len(summary["latency_ms"]) == 1


def test_sd3_ascend_warm_latency(model_path, tmp_path, record_property):
    summary = generate(model_path, "npu", tmp_path)
    latency = summary["median_latency_ms"]
    record_property("sd3_median_latency_ms", latency)
    assert len(summary["latency_ms"]) == 3
    assert all(math.isfinite(value) and value > 0 for value in summary["latency_ms"])
    if budget_ms := os.environ.get("SGLANG_SD3_MAX_MEDIAN_LATENCY_MS"):
        assert latency <= float(budget_ms), f"{latency:.2f} ms exceeds {budget_ms} ms"


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
@pytest.mark.parametrize("block_kind", ["joint", "context_pre_only", "dual"])
def test_sd3_ascend_layer_norm_autocast(precision, block_kind):
    import torch
    from diffusers.models.attention import JointTransformerBlock

    from sglang.multimodal_gen.runtime.models.dits.stablediffusion3 import (
        SD3AscendAttentionProcessor,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not current_platform.is_npu():
        pytest.skip("LayerNorm autocast regression requires an available NPU")

    torch.manual_seed(42)
    dtype = getattr(torch, precision)
    block = (
        JointTransformerBlock(
            dim=128,
            num_attention_heads=2,
            attention_head_dim=64,
            qk_norm="layer_norm",
            context_pre_only=block_kind == "context_pre_only",
            use_dual_attention=block_kind == "dual",
        )
        .eval()
        .to(device="npu", dtype=dtype)
    )
    inputs = {
        "hidden_states": torch.randn(2, 32, 128, device="npu", dtype=dtype),
        "encoder_hidden_states": torch.randn(2, 8, 128, device="npu", dtype=dtype),
        "temb": torch.randn(2, 128, device="npu", dtype=dtype),
    }
    with torch.no_grad(), torch.autocast("npu", dtype=dtype):
        expected = block(**inputs)
        block.attn.set_processor(SD3AscendAttentionProcessor(block.attn.processor))
        if block.attn2 is not None:
            block.attn2.set_processor(
                SD3AscendAttentionProcessor(block.attn2.processor)
            )
        actual = block(**inputs)

    torch.npu.synchronize()
    for output, reference in zip(actual, expected, strict=True):
        if reference is None:
            assert output is None
        else:
            assert torch.isfinite(output).all()
            torch.testing.assert_close(output, reference)
