"""Exercise the thinker's encoder construction with checkpoint exclusion lists."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.configs.qwen3_omni import Qwen3OmniMoeThinkerConfig
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeThinkerForConditionalGeneration
from sglang.srt.runtime_context import get_parallel, restore_context, snapshot_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.parallel_groups import publish

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")


def _encoder_config():
    config = Qwen3OmniMoeThinkerConfig(
        vision_config=dict(depth=1, deepstack_visual_indexes=[0], out_hidden_size=256),
        audio_config=dict(encoder_layers=0, d_model=128, output_dim=256),
    )
    config.encoder_only = True
    config.text_config.rope_scaling = {}
    return config


def _compressed(ignore, fp8):
    group = dict(targets=["Linear"])
    if fp8:
        group["weights"] = dict(num_bits=8, type="float", strategy="channel")
        group["input_activations"] = dict(
            num_bits=8, type="float", strategy="token", dynamic=True
        )
    else:
        group["weights"] = dict(
            num_bits=4, type="int", strategy="group", group_size=128
        )
    return CompressedTensorsConfig.from_config(
        dict(
            format="float-quantized" if fp8 else "pack-quantized",
            config_groups={"group_0": group},
            ignore=ignore,
        )
    )


@pytest.mark.parametrize("scheme", ["awq", "dynamic_fp8", "regex", "fp8"])
@torch.inference_mode()
def test_encoder_exclusions(scheme):
    ignore = [
        "thinker.visual.blocks.0.attn.qkv",
        "thinker.visual.blocks.0.attn.proj",
        "thinker.visual.blocks.0.mlp.linear_fc1",
        "thinker.visual.blocks.0.mlp.linear_fc2",
        "thinker.visual.merger.mlp.0",
        "thinker.visual.merger.mlp.2",
        "thinker.visual.merger_list.0.mlp.0",
        "thinker.visual.merger_list.0.mlp.2",
        "thinker.audio_tower.conv_out",
        "thinker.audio_tower.proj1",
        "thinker.audio_tower.proj2",
    ]
    if scheme == "regex":
        ignore = [r"re:^thinker\.visual\..*", r"re:^thinker\.audio_tower\..*"]
    context = snapshot_context()
    try:
        publish(ServerArgs(model_path="dummy"), role="test")
        pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
        with get_parallel().override(pp_group=pp_group), torch.device("cuda"):
            quant = (
                Fp8Config(
                    is_checkpoint_fp8_serialized=True, ignored_layers=ignore.copy()
                )
                if scheme == "fp8"
                else _compressed(ignore.copy(), scheme == "dynamic_fp8")
            )
            model = Qwen3OmniMoeThinkerForConditionalGeneration(
                _encoder_config(), quant
            )
        layers = [m for m in model.modules() if isinstance(m, LinearBase)]
        assert len(layers) == 11
        assert all(isinstance(m.quant_method, UnquantizedLinearMethod) for m in layers)
        if scheme == "fp8":
            assert quant.ignored_layers == ignore
        else:
            assert quant.ignore == ignore
            assert quant.checkpoint_layer_name is None
            assert (
                quant.get_scheme_dict(
                    layers[0], "model.language_model.layers.0.self_attn.qkv_proj"
                )
                is not None
            )
    finally:
        restore_context(context)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
