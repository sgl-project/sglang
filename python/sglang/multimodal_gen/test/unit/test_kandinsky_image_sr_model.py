"""Checkpoint and precision regressions for the native Kandinsky ImageSR DiT."""

import math

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.kandinsky_image_sr import (
    KandinskyImageSRDiTConfig,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    global_force_attn_backend_context_manager,
)
from sglang.multimodal_gen.runtime.loader.fsdp_load import (
    load_model_from_full_model_state_dict,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.kandinsky_image_sr import (
    KandinskyImageSRBakedTransformer3DModel,
)
from sglang.multimodal_gen.runtime.models.dits.kandinsky_image_sr_flash import (
    flash_rope,
    neighborhood_sdpa,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

_TABLE_PREFIX = "visual_transformer_blocks.0."
_TINY_CONFIG = {
    "in_visual_dim": 2,
    "out_visual_dim": 2,
    "time_dim": 8,
    "model_dim": 16,
    "ff_dim": 32,
    "num_visual_blocks": 1,
    "axes_dims": [2, 2, 4],
    "baked_latent_size": 4,
    "baked_timesteps": [0.1, 0.2],
}


@pytest.fixture
def checkpoint() -> dict[str, torch.Tensor]:
    """Encode the official checkpoint names without consulting the port's state_dict."""
    fp32_shapes = {
        "time_embed_table": (2, 8),
        f"{_TABLE_PREFIX}xattn_bias_table": (2, 16),
        "out_layer.modulation.out_layer.weight": (32, 8),
        "out_layer.modulation.out_layer.bias": (32,),
    }
    bf16_shapes = {
        "visual_embeddings.in_layer.weight": (16, 8),
        "visual_embeddings.in_layer.bias": (16,),
        "out_layer.out_layer.weight": (8, 16),
        "out_layer.out_layer.bias": (8,),
        f"{_TABLE_PREFIX}visual_modulation_table": (2, 96),
        f"{_TABLE_PREFIX}feed_forward.in_layer.weight": (32, 16),
        f"{_TABLE_PREFIX}feed_forward.out_layer.weight": (16, 32),
        f"{_TABLE_PREFIX}self_attention.query_norm.weight": (8,),
        f"{_TABLE_PREFIX}self_attention.key_norm.weight": (8,),
    }
    for name in ("to_query", "to_key", "to_value", "out_layer"):
        bf16_shapes[f"{_TABLE_PREFIX}self_attention.{name}.weight"] = (16, 16)
        bf16_shapes[f"{_TABLE_PREFIX}self_attention.{name}.bias"] = (16,)
    return {
        name: (torch.arange(math.prod(shape)).float() * 0.137)
        .sin()
        .reshape(shape)
        .mul(0.2)
        .to(dtype)
        for dtype, shapes in (
            (torch.float32, fp32_shapes),
            (torch.bfloat16, bf16_shapes),
        )
        for name, shape in shapes.items()
    }


def _load(
    checkpoint: dict[str, torch.Tensor],
) -> KandinskyImageSRBakedTransformer3DModel:
    config = KandinskyImageSRDiTConfig()
    config.update_model_arch(_TINY_CONFIG)
    with (
        torch.device("meta"),
        global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA),
    ):
        model = KandinskyImageSRBakedTransformer3DModel(config, _TINY_CONFIG)
    load_model_from_full_model_state_dict(
        model,
        model.preprocess_loaded_state_dict(checkpoint.items()),
        torch.device("cpu"),
        torch.bfloat16,
        param_names_mapping=get_param_names_mapping(model.param_names_mapping),
    )
    model.post_load_weights()
    return model.eval()


def test_baked_checkpoint_preserves_precision_and_changes_velocity_by_row(
    checkpoint: dict[str, torch.Tensor],
) -> None:
    model = _load(checkpoint).to(device="cpu", dtype=torch.bfloat16)
    buffers = dict(model.named_buffers())
    assert {name for name in buffers if name.endswith("_table")} == {
        "time_embed_table",
        f"{_TABLE_PREFIX}visual_modulation_table",
        f"{_TABLE_PREFIX}xattn_bias_table",
    }
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, checkpoint[name], rtol=0, atol=0)
    assert all(
        buffer.dtype == torch.float32
        for buffer in model.visual_rope_embeddings.buffers()
    )

    tile = torch.linspace(-0.7, 0.7, 32).reshape(1, 1, 4, 4, 2).bfloat16()
    positions = (torch.arange(1), torch.arange(2), torch.arange(2))
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16),
        set_forward_context(current_timestep=0, attn_metadata=None),
    ):
        outputs = [
            model(
                tile,
                positions,
                baked_timestep_indices=torch.tensor([row]),
            )
            for row in range(2)
        ]
    assert all(out.shape == tile.shape and out.dtype == tile.dtype for out in outputs)
    assert all(torch.isfinite(out).all() for out in outputs)
    assert not torch.equal(*outputs)


@pytest.mark.parametrize("corruption", ["missing", "wrong_dtype"])
def test_incompatible_baked_buffer_fails_before_materialization(
    checkpoint: dict[str, torch.Tensor], corruption: str
) -> None:
    """Fail before generic loading can round or fill any baked conditioning table."""
    name = f"{_TABLE_PREFIX}xattn_bias_table"
    if corruption == "missing":
        del checkpoint[name]
    else:
        checkpoint[name] = checkpoint[name].bfloat16()
    with pytest.raises(ValueError, match="xattn_bias_table"):
        _load(checkpoint)


def test_flash_variable_widths_and_bridge() -> None:
    config = KandinskyImageSRDiTConfig()
    layout = [[2, 32]] * 35 + [[1, 16]] * 12
    config.update_model_arch(
        {**_TINY_CONFIG, "num_visual_blocks": 47, "flash_layout": layout}
    )
    with torch.device("meta"):
        model = KandinskyImageSRBakedTransformer3DModel(config, {})
    state = model.state_dict()
    assert state["bridge.weight"].shape == (16, 16)
    assert state["bridge_bias"].dtype == torch.float32
    assert state["visual_transformer_blocks.34.self_attention.qkv.weight"].shape == (
        48,
        16,
    )
    assert state["visual_transformer_blocks.35.self_attention.qkv.weight"].shape == (
        24,
        16,
    )
    assert state["visual_transformer_blocks.35.feed_forward.in_layer.weight"].shape == (
        16,
        16,
    )
    with pytest.raises(ValueError, match="47"):
        config.update_model_arch({"flash_layout": layout[:-1]})


def test_flash_shifted_neighborhood_matches_full_mask() -> None:
    h, w = 17, 19
    positions = torch.arange(h * w)
    rows, cols = positions // w, positions % w
    mask = (rows - (rows[:, None].clamp(2, h - 3))).abs() <= 2
    mask &= (cols - (cols[:, None].clamp(2, w - 3))).abs() <= 2
    x = torch.arange(h * w * 8).reshape(1, h, w, 2, 4).float()
    inputs = (x.sin(), x.cos(), (x * 0.23).sin())
    expected = torch.nn.functional.scaled_dot_product_attention(
        *(t.flatten(1, 2).transpose(1, 2) for t in inputs), attn_mask=mask
    )
    actual = neighborhood_sdpa(*inputs, window=5)
    torch.testing.assert_close(actual.flatten(1, 2).transpose(1, 2), expected)
    rope = flash_rope(31, 129, (32, 48, 48), torch.device("cpu"))
    assert rope.shape == (1, 31 * 129, 1, 64, 2, 2)
    torch.testing.assert_close(rope[0, 128, 0, 40, 0, 0], torch.tensor(128.0).cos())
