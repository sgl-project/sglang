# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from diffusers.models import normalization
from diffusers.models.attention_processor import JointAttnProcessor2_0

from sglang.multimodal_gen.configs.models.dits.stablediffusion3 import (
    StableDiffusion3TransformerArchConfig,
    StableDiffusion3TransformerConfig,
)
from sglang.multimodal_gen.runtime.models.dits.stablediffusion3 import (
    SD3AscendAttentionProcessor,
    SD3Transformer2DModel,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


def _fused_attention_reference(
    query, key, value, *, input_layout, num_heads, num_key_value_heads, scale
):
    assert input_layout == "BSH"
    assert num_heads == num_key_value_heads == 2
    assert query.dtype == key.dtype == value.dtype
    assert query.dtype in (torch.float16, torch.bfloat16)
    with torch.autocast("cpu", enabled=False):
        output = F.scaled_dot_product_attention(
            query.unflatten(-1, (num_heads, -1)).transpose(1, 2),
            key.unflatten(-1, (num_heads, -1)).transpose(1, 2),
            value.unflatten(-1, (num_heads, -1)).transpose(1, 2),
            scale=scale,
        )
    return output.transpose(1, 2).flatten(-2), None


def _layer_norm_in_fp32(layer_norm, tensor):
    # Ascend autocast runs LayerNorm and returns its output in FP32.
    return F.layer_norm(
        tensor.float(),
        layer_norm.normalized_shape,
        layer_norm.weight.float(),
        layer_norm.bias.float(),
        layer_norm.eps,
    )


@pytest.mark.parametrize(
    "dtype,qk_norm,head_dim,masked,autocast_dtype,fused_dtype",
    [
        pytest.param(torch.float16, None, 8, False, None, torch.float16, id="fp16"),
        pytest.param(
            torch.bfloat16, "rms_norm", 16, False, None, torch.bfloat16, id="bf16"
        ),
        pytest.param(torch.float32, "rms_norm", 8, False, None, None, id="fp32"),
        pytest.param(torch.float16, None, 8, True, None, None, id="masked-fp16"),
        pytest.param(
            torch.float32, None, 8, False, torch.bfloat16, torch.bfloat16, id="autocast"
        ),
        pytest.param(
            torch.float16,
            "layer_norm",
            8,
            False,
            torch.float16,
            None,
            id="fp16-layer-norm-autocast",
        ),
        pytest.param(
            torch.bfloat16,
            "layer_norm",
            16,
            False,
            torch.bfloat16,
            None,
            id="bf16-layer-norm-autocast",
        ),
    ],
)
@torch.inference_mode()
def test_sd3_ascend_dispatch_matches_diffusers(
    monkeypatch, dtype, qk_norm, head_dim, masked, autocast_dtype, fused_dtype
):
    hidden_dim = 2 * head_dim
    monkeypatch.setattr(normalization, "is_torch_npu_available", lambda: False)
    if qk_norm == "layer_norm" and autocast_dtype is not None:
        monkeypatch.setattr(torch.nn.LayerNorm, "forward", _layer_norm_in_fp32)
    config = StableDiffusion3TransformerConfig(
        arch_config=StableDiffusion3TransformerArchConfig(
            sample_size=8,
            pos_embed_max_size=8,
            num_layers=2,
            num_attention_heads=2,
            attention_head_dim=head_dim,
            joint_attention_dim=hidden_dim,
            caption_projection_dim=hidden_dim,
            pooled_projection_dim=hidden_dim,
            dual_attention_layers=(0,),
            qk_norm=qk_norm,
        )
    )
    monkeypatch.setattr(current_platform, "is_npu", lambda: False)
    reference = SD3Transformer2DModel(config).to(dtype).eval()
    monkeypatch.setattr(current_platform, "is_npu", lambda: True)
    model = SD3Transformer2DModel(config).to(dtype).eval()
    model.load_state_dict(reference.state_dict())

    torch_npu = ModuleType("torch_npu")
    fused_attention = Mock(side_effect=_fused_attention_reference)
    torch_npu.npu_fused_infer_attention_score = fused_attention
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)

    rng = torch.Generator().manual_seed(42)
    image = torch.randn(2, 7, hidden_dim, generator=rng).to(dtype)
    text = torch.randn(2, 3, hidden_dim, generator=rng).to(dtype)
    attention_mask = torch.eye(10, dtype=torch.bool) if masked else None
    with torch.autocast(
        "cpu", dtype=autocast_dtype, enabled=autocast_dtype is not None
    ):
        for actual, expected in zip(
            model.transformer_blocks, reference.transformer_blocks
        ):
            assert isinstance(actual.attn.processor, SD3AscendAttentionProcessor)
            assert isinstance(expected.attn.processor, JointAttnProcessor2_0)
            torch.testing.assert_close(
                actual.attn(image, text, attention_mask=attention_mask),
                expected.attn(image, text, attention_mask=attention_mask),
            )

        dual_attention = model.transformer_blocks[0].attn2
        reference_dual_attention = reference.transformer_blocks[0].attn2
        assert isinstance(dual_attention.processor, SD3AscendAttentionProcessor)
        assert isinstance(reference_dual_attention.processor, JointAttnProcessor2_0)
        dual_mask = attention_mask[:7, :7] if masked else None
        torch.testing.assert_close(
            dual_attention(image, attention_mask=dual_mask),
            reference_dual_attention(image, attention_mask=dual_mask),
        )

    assert fused_attention.call_count == (3 if fused_dtype is not None else 0)
    for call, tokens in zip(fused_attention.call_args_list, (10, 10, 7)):
        assert len(call.args) == 3
        assert all(tensor.shape == (2, tokens, 32) for tensor in call.args)
        assert call.kwargs["scale"] == head_dim**-0.5
        assert all(tensor.dtype == fused_dtype for tensor in call.args)
