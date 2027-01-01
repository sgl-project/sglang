# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 action decoding and token routing, on tiny inputs without weights."""

import numpy as np
import torch

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n1d7_core import (
    Gr00tAlternateVLDiT,
)
from sglang.multimodal_gen.runtime.vla.gr00t_n1d7.processor import Gr00tN1d7Processor

_DROID = "oxe_droid_relative_eef_relative_joint"


def _stats(shape, *, bound=1.0, percentile=0.5):
    return {
        "min": np.full(shape, -bound).tolist(),
        "max": np.full(shape, bound).tolist(),
        "q01": np.full(shape, -percentile).tolist(),
        "q99": np.full(shape, percentile).tolist(),
        "mean": np.zeros(shape).tolist(),
        "std": np.ones(shape).tolist(),
    }


# The relative eef statistics span [-2, 2] raw and [-0.5, 0.5] in percentiles.
_STATISTICS = {
    _DROID: {
        "state": {"eef_9d": _stats(9), "gripper_position": _stats(1)},
        "action": {
            "eef_9d": _stats(9),
            "gripper_position": _stats(1, percentile=0.25),
        },
        "relative_action": {"eef_9d": _stats((40, 9), bound=2.0)},
    }
}


def _config() -> Gr00tN1d7PipelineConfig:
    keys = ["eef_9d", "gripper_position"]
    views = ["exterior_image_1_left", "wrist_image_left"]
    eef = {"rep": "RELATIVE", "type": "EEF", "format": "XYZ_ROT6D"}
    gripper = {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT"}
    modality = {
        "video": {"delta_indices": [-15, 0], "modality_keys": views},
        "state": {"delta_indices": [0], "modality_keys": keys},
        "action": {
            "delta_indices": list(range(40)),
            "modality_keys": keys,
            "action_configs": [
                {**config, "state_key": key}
                for key, config in zip(keys, (eef, gripper))
            ],
        },
        "language": {"delta_indices": [0], "modality_keys": ["instruction"]},
    }
    config = Gr00tN1d7PipelineConfig()
    config.load_checkpoint_config(
        model_config={"model_type": "Gr00tN1d7"},
        processor_config={"processor_kwargs": {"modality_configs": {_DROID: modality}}},
        embodiment_ids={_DROID: 24},
    )
    config.load_statistics(_STATISTICS)
    return config


def test_relative_eef_actions_are_anchored_on_the_state_pose():
    """Relative poses compose in the gripper's frame and use raw, not percentile, bounds."""
    config = _config()
    processor = Gr00tN1d7Processor(
        config=config, statistics=_STATISTICS, vlm_processor=None
    )
    # At (1, 2, 3), rotated +90 degrees about z (rot6d: the first two matrix rows).
    reference = np.array([1, 2, 3, 0, -1, 0, 1, 0, 0], dtype=np.float32)
    actions = np.zeros((40, 132), dtype=np.float32)
    # Normalized 0.5 on x is +1 with the raw bounds; the rotation is the identity.
    actions[:, [0, 3, 7]] = 0.5
    actions[:, 9] = 1.0

    decoded = processor.decode_actions(
        actions=actions,
        embodiment=config.embodiments[_DROID],
        raw_state={"eef_9d": reference[None], "gripper_position": np.zeros((1, 1))},
    )

    # One unit along the rotated x axis is +y in the base frame.
    np.testing.assert_allclose(decoded[0, :3], [1, 3, 3], atol=1e-6)
    np.testing.assert_allclose(decoded[0, 3:9], reference[3:], atol=1e-6)
    np.testing.assert_allclose(decoded[:, 9], 0.25, atol=1e-6)


def test_cross_attention_alternates_between_text_and_image_tokens():
    """Block 0 reads text tokens, block 2 image tokens, and none reads padding."""

    def changed_by(num_layers: int, tokens: slice) -> bool:
        torch.manual_seed(0)
        dit = Gr00tAlternateVLDiT(
            num_layers=num_layers,
            num_heads=2,
            head_dim=4,
            output_dim=8,
            cross_attention_dim=16,
            attend_text_every_n_blocks=2,
        ).eval()
        vl_tokens = torch.randn(1, 5, 16)
        inputs = {
            "hidden_states": torch.randn(1, 3, 8),
            "timestep": torch.tensor([250]),
            # [padding, image, image, text, text]
            "image_mask": torch.tensor([[False, True, True, False, False]]),
            "backbone_attention_mask": torch.tensor([[False, True, True, True, True]]),
        }
        baseline = dit(encoder_hidden_states=vl_tokens, **inputs)
        perturbed = vl_tokens.clone()
        perturbed[:, tokens] += 1.0
        return not torch.allclose(
            dit(encoder_hidden_states=perturbed, **inputs), baseline
        )

    padding, image, text = slice(0, 1), slice(1, 3), slice(3, 5)
    assert changed_by(2, text) and not changed_by(2, image)
    assert changed_by(4, image) and not changed_by(4, padding)
