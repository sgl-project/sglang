# SPDX-License-Identifier: Apache-2.0
"""Wan2.2-S2V loads AutoRound MXFP8 checkpoints: the DiT gives every linear its
module path as quant prefix, so the checkpoint's block list selects them."""

import tempfile
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization import auto_round_mxfp8 as arm
from sglang.multimodal_gen.runtime.layers.quantization.auto_round_mxfp8 import (
    AutoRoundMXFP8Config,
    _flatten_block_names,
)
from sglang.multimodal_gen.runtime.loader.fsdp_load import _maybe_dequantize_fp8
from sglang.multimodal_gen.runtime.models.dits import wan_s2v
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)

# Building the DiT constructs attention layers, which read the SP group size.
pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

# block_name_to_quantize of intel-ai/Wan2.2-S2V-14B-MXFP8-AutoRound.
_CHECKPOINT_BLOCKS = (
    "blocks,audio_injector.injector,audio_injector.injector_pre_norm_feat,"
    "audio_injector.injector_pre_norm_vec,audio_injector.injector_adain_layers"
)
_NUM_LAYERS = 2
_INJECT_LAYERS = (0, 1)


def _tiny_s2v_dit(quant_config):
    # Real S2V topology (adain, framepack, an injector per block) at widths
    # divisible by the MXFP8 group of 32.
    return wan_s2v.WanModelS2V(
        cond_dim=16,
        audio_dim=64,
        num_audio_token=4,
        enable_adain=True,
        adain_mode="attn_norm",
        audio_inject_layers=_INJECT_LAYERS,
        dim=64,
        ffn_dim=128,
        freq_dim=32,
        text_dim=64,
        num_heads=4,
        num_layers=_NUM_LAYERS,
        quant_config=quant_config,
    )


def _linear_bases(model):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LinearBase)
    }


def _in_quantized_block(name):
    return name.startswith(("blocks.", "audio_injector.injector."))


def test_checkpoint_block_list_quantizes_every_block_and_injector_linear():
    """A DiT that drops quant_config or names its linears by leaf ("to_q") loads
    the MXFP8 checkpoint into bf16 layers: no prefix matches the block list."""
    config = AutoRoundMXFP8Config(block_names=_flatten_block_names(_CHECKPOINT_BLOCKS))
    linears = _linear_bases(_tiny_s2v_dit(config))

    for name, module in linears.items():
        assert module.prefix == name
        if _in_quantized_block(name):
            assert isinstance(module.quant_method, CompressedTensorsLinearMethod), name
            assert module.weight.dtype == torch.float8_e4m3fn, name
            assert module.weight_scale.dtype == torch.uint8, name
        else:
            assert isinstance(module.quant_method, UnquantizedLinearMethod), name
    # Per block: q/k/v/o of self- and cross-attention + two FFN linears; q/k/v/o per injector.
    quantized = [name for name in linears if _in_quantized_block(name)]
    assert len(quantized) == _NUM_LAYERS * 10 + len(_INJECT_LAYERS) * 4


# quantization_config.json of intel-ai/Wan2.2-S2V-14B-MXFP8-AutoRound @ 5611babd97 (as published).
_PUBLISHED_CONFIG = {
    "bits": 8,
    "data_type": "mx_fp",
    "group_size": 32,
    "sym": True,
    "enable_quanted_input": False,
    "autoround_version": "0.13.0",
    "block_name_to_quantize": _CHECKPOINT_BLOCKS,
    "quant_method": "auto-round",
    "packing_format": "auto_round:llm_compressor",
}
# The same file with the five act_* keys the W8A8 override adds (exp6 quant_config.json).
_COMPLETED_CONFIG = {
    **_PUBLISHED_CONFIG,
    "act_bits": 8,
    "act_data_type": "mx_fp",
    "act_group_size": 32,
    "act_sym": True,
    "act_dynamic": True,
}


def test_completed_config_is_discovered_from_the_transformer_config():
    """The loader reads quantization_config from the transformer's own config.json
    (the overlay copy), so the completed dict must resolve to the MXFP8 config there."""
    from sglang.multimodal_gen.runtime.layers.quantization.auto_round_mxfp8 import (
        AutoRoundMXFP8Config,
    )
    from sglang.multimodal_gen.runtime.utils.quantization_utils import get_quant_config

    with (
        tempfile.TemporaryDirectory() as component_dir,
        patch.object(
            arm.current_platform,
            "is_xpu",
            return_value=True,
        ),
    ):
        cfg = get_quant_config(
            {"quantization_config": _COMPLETED_CONFIG}, component_dir
        )
    assert isinstance(cfg, AutoRoundMXFP8Config)
    assert cfg.block_names == (
        "blocks",
        "audio_injector.injector",
        "audio_injector.injector_pre_norm_feat",
        "audio_injector.injector_pre_norm_vec",
        "audio_injector.injector_adain_layers",
    )


def test_published_config_without_act_keys_is_refused():
    """Without the act_* keys AutoRound means weight-only (W8A16); the W8A8 loader must
    refuse it, so the completed config is the only way in (plan 2, the W8A8 override)."""
    from sglang.multimodal_gen.runtime.layers.quantization.auto_round_mxfp8 import (
        AutoRoundMXFP8Config,
    )

    with (
        patch.object(
            arm.current_platform,
            "is_xpu",
            return_value=True,
        ),
        pytest.raises(ValueError, match="act_bits"),
    ):
        AutoRoundMXFP8Config.from_config(dict(_PUBLISHED_CONFIG))


def test_fp8_scale_pair_dequantizes_block32_to_fp32():
    """The loader's fp8 + UE8M0 helper returns fp32 (the cast to bf16 is the
    loader's later step); the injector AdaLN linears are diffusers nn.Linear,
    so they never see a quant method and get this value."""
    config = AutoRoundMXFP8Config(block_names=_flatten_block_names(_CHECKPOINT_BLOCKS))
    model = _tiny_s2v_dit(config)
    plain_in_blocks = sorted(
        name
        for name, module in model.named_modules()
        if type(module) is nn.Linear
        and name.startswith(tuple(f"{b}." for b in config.block_names))
    )
    assert plain_in_blocks == [
        f"audio_injector.injector_adain_layers.{i}.linear"
        for i in range(len(_INJECT_LAYERS))
    ]

    out_f, in_f = model.audio_injector.injector_adain_layers[0].linear.weight.shape
    g = torch.Generator().manual_seed(0)
    weight = (torch.randn(out_f, in_f, generator=g) * 0.1).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 134, (out_f, in_f // 32), generator=g, dtype=torch.uint8)
    name = "audio_injector.injector_adain_layers.0.linear.weight"
    loaded = _maybe_dequantize_fp8(
        weight,
        torch.bfloat16,
        name,
        {name: weight, name.removesuffix("weight") + "weight_scale": scale},
    )
    ref = weight.float() * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
    assert torch.equal(loaded, ref)


def test_without_quant_config_every_linear_is_bf16():
    model = _tiny_s2v_dit(None)
    for name, module in _linear_bases(model).items():
        assert module.prefix == name
        assert isinstance(module.quant_method, UnquantizedLinearMethod), name
    assert not any(key.endswith("weight_scale") for key in model.state_dict())
    assert "quant_config" not in model.config
