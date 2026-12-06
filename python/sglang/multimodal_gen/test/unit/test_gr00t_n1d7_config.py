# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 checkpoint config parsing and registry routing, without Hub access."""

import json
from types import SimpleNamespace

import pytest

from sglang.multimodal_gen import registry
from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.gr00t_n1d7 import Gr00tN1d7SamplingParams

# Trimmed from nvidia/GR00T-N1.7-3B config.json.
_MODEL_CONFIG = {
    "model_type": "Gr00tN1d7",
    "model_name": "nvidia/Cosmos-Reason2-2B",
    "action_horizon": 40,
    "backbone_embedding_dim": 2048,
    "hidden_size": 1024,
    "max_action_dim": 132,
    "max_state_dim": 132,
    "max_num_embodiments": 32,
    "max_seq_len": 1024,
    "num_inference_timesteps": 4,
    "num_timestep_buckets": 1000,
    "select_layer": 16,
    "use_alternate_vl_dit": True,
    "diffusion_model_cfg": {
        "attention_head_dim": 48,
        "interleave_self_attention": True,
        "norm_type": "ada_norm",
        "num_attention_heads": 32,
        "num_layers": 32,
        "output_dim": 1024,
        "positional_embeddings": None,
    },
    "vl_self_attention_cfg": {
        "attention_head_dim": 64,
        "num_attention_heads": 32,
        "num_layers": 4,
        "positional_embeddings": None,
    },
}

_DROID = "oxe_droid_relative_eef_relative_joint"
_G1 = "real_g1_relative_eef_relative_joints"


def _modalities(*, video_keys, video_delta, state_keys, action_configs, language_key):
    return {
        "video": {"delta_indices": video_delta, "modality_keys": video_keys},
        "state": {"delta_indices": [0], "modality_keys": state_keys},
        "action": {
            "delta_indices": list(range(40)),
            "modality_keys": [entry["state_key"] for entry in action_configs],
            "action_configs": action_configs,
        },
        "language": {"delta_indices": [0], "modality_keys": [language_key]},
    }


def _processor_config(tags=(_DROID, _G1)):
    modality_configs = {
        _DROID: _modalities(
            video_keys=["exterior_image_1_left", "wrist_image_left"],
            video_delta=[-15, 0],
            state_keys=["eef_9d", "gripper_position", "joint_position"],
            action_configs=[
                {
                    "rep": "RELATIVE",
                    "type": "EEF",
                    "format": "XYZ_ROT6D",
                    "state_key": "eef_9d",
                },
                {
                    "rep": "ABSOLUTE",
                    "type": "NON_EEF",
                    "format": "DEFAULT",
                    "state_key": "gripper_position",
                },
            ],
            language_key="annotation.language.language_instruction",
        ),
        _G1: _modalities(
            video_keys=["ego_view"],
            video_delta=[-20, 0],
            state_keys=["left_arm", "right_arm"],
            action_configs=[
                {
                    "rep": "RELATIVE",
                    "type": "NON_EEF",
                    "format": "DEFAULT",
                    "state_key": "left_arm",
                },
            ],
            language_key="annotation.human.task_description",
        ),
    }
    return {
        "processor_class": "Gr00tN1d7Processor",
        "processor_kwargs": {
            "modality_configs": {tag: modality_configs[tag] for tag in tags},
            "use_percentiles": True,
            "use_relative_action": True,
            "image_crop_size": [230, 230],
            "image_target_size": [256, 256],
            "shortest_image_edge": 256,
            "crop_fraction": 0.95,
            "formalize_language": True,
        },
    }


def _loaded_config(*, tags=(_DROID, _G1), embodiment_ids=None, **overrides):
    config = Gr00tN1d7PipelineConfig(**overrides)
    config.load_checkpoint_config(
        model_config=_MODEL_CONFIG,
        processor_config=_processor_config(tags),
        embodiment_ids={_DROID: 24, _G1: 25}
        if embodiment_ids is None
        else embodiment_ids,
    )
    return config


def test_checkpoint_config_sets_architecture_and_embodiments():
    config = _loaded_config()

    assert config.action_horizon == 40
    assert config.action_dim == 132
    assert config.select_layer == 16
    assert config.dit_num_layers == 32
    assert config.vl_self_attention_num_layers == 4
    assert config.default_num_inference_steps == 4
    assert config.image_target_size == (256, 256)

    droid = config.embodiments[_DROID]
    assert droid.projector_index == 24
    assert droid.video_keys == ("exterior_image_1_left", "wrist_image_left")
    assert droid.video_delta_indices == (-15, 0)
    assert droid.action_horizon == 40
    assert droid.language_key == "annotation.language.language_instruction"
    assert [(a.key, a.rep, a.format) for a in droid.action_keys] == [
        ("eef_9d", "RELATIVE", "XYZ_ROT6D"),
        ("gripper_position", "ABSOLUTE", "DEFAULT"),
    ]


def test_projector_index_falls_back_to_builtin_table():
    config = _loaded_config(embodiment_ids={})

    assert config.embodiments[_DROID].projector_index == 24
    assert config.embodiments[_G1].projector_index == 25


def test_rejects_non_gr00t_checkpoint():
    config = Gr00tN1d7PipelineConfig()
    with pytest.raises(ValueError, match="Gr00tN1d7"):
        config.load_checkpoint_config(
            model_config={**_MODEL_CONFIG, "model_type": "Gr00tN1d6"},
            processor_config=_processor_config(),
            embodiment_ids={},
        )


def test_rejects_projector_index_outside_embodiment_table():
    with pytest.raises(ValueError, match="projector index 32"):
        _loaded_config(embodiment_ids={_DROID: 32, _G1: 25})


def test_resolve_embodiment_requires_a_tag_when_ambiguous():
    config = _loaded_config()

    assert config.resolve_embodiment(_G1).tag == _G1
    with pytest.raises(ValueError, match="embodiment_tag is required"):
        config.resolve_embodiment(None)
    with pytest.raises(ValueError, match="Unknown embodiment_tag"):
        config.resolve_embodiment("libero_sim")


def test_resolve_embodiment_defaults():
    assert _loaded_config(tags=(_G1,)).resolve_embodiment(None).tag == _G1
    assert (
        _loaded_config(default_embodiment_tag=_DROID).resolve_embodiment(None).tag
        == _DROID
    )
    with pytest.raises(ValueError, match="Unknown embodiment_tag"):
        _loaded_config(default_embodiment_tag="libero_sim")


def test_load_checkpoint_dir_reads_the_three_files(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_MODEL_CONFIG))
    (tmp_path / "processor_config.json").write_text(json.dumps(_processor_config()))
    (tmp_path / "embodiment_id.json").write_text(json.dumps({_DROID: 3, _G1: 4}))

    config = Gr00tN1d7PipelineConfig()
    config.load_checkpoint_dir(tmp_path)

    assert config.embodiments[_DROID].projector_index == 3
    assert config.embodiments[_G1].projector_index == 4


def test_sampling_params_reject_unknown_embodiment_before_queueing():
    server_args = SimpleNamespace(
        pipeline_config=_loaded_config(), output_path=None, comfyui_mode=False
    )

    Gr00tN1d7SamplingParams(embodiment_tag=_G1)._adjust(server_args)
    with pytest.raises(ValueError, match="Unknown embodiment_tag"):
        Gr00tN1d7SamplingParams(embodiment_tag="libero_sim")._adjust(server_args)


@pytest.mark.parametrize(
    "model_path",
    [
        "nvidia/GR00T-N1.7-3B",
        "nvidia/GR00T-N1.7-LIBERO",
        "/models/gr00t_n1d7_finetune",
    ],
)
def test_registry_routes_gr00t_paths_to_the_gr00t_config(model_path):
    registry._get_config_info.cache_clear()

    info = registry._get_config_info(model_path)

    assert info.pipeline_config_cls is Gr00tN1d7PipelineConfig
    assert info.sampling_param_cls is Gr00tN1d7SamplingParams
