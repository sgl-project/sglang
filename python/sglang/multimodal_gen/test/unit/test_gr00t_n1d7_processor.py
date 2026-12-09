# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 preprocessing, action decoding and request building, without weights."""

from types import SimpleNamespace

import numpy as np
import pytest

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.gr00t_n1d7 import Gr00tN1d7SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    build_action_sampling_params,
)
from sglang.multimodal_gen.runtime.vla.gr00t_n1d7_processor import (
    Gr00tN1d7Processor,
    eval_image_transform,
)
from sglang.multimodal_gen.test.unit.test_gr00t_n1d7_config import (
    _DROID,
    _MODEL_CONFIG,
    _processor_config,
)


def _stats(dim, *, low=-1.0, high=1.0, q=0.5, steps=None):
    shape = (dim,) if steps is None else (steps, dim)
    return {
        "min": np.full(shape, low).tolist(),
        "max": np.full(shape, high).tolist(),
        "q01": np.full(shape, -q).tolist(),
        "q99": np.full(shape, q).tolist(),
        "mean": np.zeros(shape).tolist(),
        "std": np.ones(shape).tolist(),
    }


# The relative eef statistics span [-2, 2] raw and [-0.5, 0.5] in percentiles.
_STATISTICS = {
    _DROID: {
        "state": {
            "eef_9d": _stats(9),
            "gripper_position": _stats(1),
            "joint_position": _stats(7),
        },
        "action": {"eef_9d": _stats(9), "gripper_position": _stats(1, q=0.25)},
        "relative_action": {"eef_9d": _stats(9, low=-2.0, high=2.0, steps=40)},
    }
}


def _config() -> Gr00tN1d7PipelineConfig:
    config = Gr00tN1d7PipelineConfig()
    config.load_checkpoint_config(
        model_config=_MODEL_CONFIG,
        processor_config=_processor_config((_DROID,)),
        embodiment_ids={_DROID: 24},
    )
    config.load_statistics(_STATISTICS)
    return config


def _server_args(config: Gr00tN1d7PipelineConfig) -> SimpleNamespace:
    return SimpleNamespace(
        model_path="nvidia/GR00T-N1.7-3B",
        backend=None,
        model_id=None,
        pipeline_class_name=None,
        pipeline_config=config,
        output_path=None,
        comfyui_mode=False,
    )


def _observation() -> dict:
    frames = [np.zeros((4, 6, 3), dtype=np.uint8)] * 2
    return {
        "video": {"exterior_image_1_left": frames, "wrist_image_left": frames},
        "state": {
            "eef_9d": [0.0] * 9,
            "gripper_position": [0.0],
            "joint_position": [0.0] * 7,
        },
    }


def test_eval_image_transform_keeps_the_reference_resize_crop_sizes():
    # 240x320 -> shortest edge 256 (256x341) -> 95% crop (243x323) -> 256x340.
    # Upstream rounds the resize and truncates the crop; other rounding gives 341.
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert tuple(eval_image_transform(frame, _config()).shape) == (3, 256, 340)


def test_decode_anchors_relative_eef_on_the_state_pose_and_uses_raw_bounds():
    config = _config()
    embodiment = config.embodiments[_DROID]
    processor = Gr00tN1d7Processor(
        config=config, statistics=_STATISTICS, vlm_processor=None
    )
    # Reference pose: at (1, 2, 3), rotated +90 degrees about z (rot6d holds
    # the first two matrix rows).
    reference = np.array([1, 2, 3, 0, -1, 0, 1, 0, 0], dtype=np.float32)
    actions = np.zeros((40, 132), dtype=np.float32)
    # Normalized 0.5 on x maps to +1 with the raw [-2, 2] bounds; rot6d decodes
    # to the identity rotation (rows 2*0.5, 0, 0 and 0, 2*0.5, 0).
    actions[:, 0] = 0.5
    actions[:, 3] = 0.5
    actions[:, 7] = 0.5
    actions[:, 9] = 1.0

    decoded = processor.decode_actions(
        actions=actions,
        embodiment=embodiment,
        raw_state={"eef_9d": reference[None], "gripper_position": np.zeros((1, 1))},
    )

    assert decoded.shape == (40, 10)
    assert processor.action_slices(_DROID) == {
        "eef_9d": (0, 9),
        "gripper_position": (9, 10),
    }
    # One unit along the rotated x axis is +y in the base frame.
    np.testing.assert_allclose(decoded[0, :3], [1, 3, 3], atol=1e-6)
    np.testing.assert_allclose(decoded[0, 3:9], reference[3:], atol=1e-6)
    # The absolute gripper key uses its q99 bound.
    np.testing.assert_allclose(decoded[:, 9], 0.25, atol=1e-6)


def test_observation_layout_is_rejected_before_queueing():
    server_args = _server_args(_config())

    def adjust(observation):
        Gr00tN1d7SamplingParams(embodiment_tag=_DROID, observation=observation)._adjust(
            server_args
        )

    adjust(_observation())
    one_frame = _observation()
    one_frame["video"]["wrist_image_left"] = one_frame["video"]["wrist_image_left"][:1]
    with pytest.raises(ValueError, match="needs 2 frames"):
        adjust(one_frame)
    short_state = _observation()
    short_state["state"]["eef_9d"] = [0.0] * 3
    with pytest.raises(ValueError, match="needs 9 values, got 3"):
        adjust(short_state)
    missing_view = _observation()
    del missing_view["video"]["wrist_image_left"]
    with pytest.raises(ValueError, match="observation.video is missing"):
        adjust(missing_view)


def test_action_request_builds_gr00t_sampling_params():
    observation = _observation()
    payload = {
        "input": {
            "task": "pick up the block",
            "observation": {
                "video": {
                    key: [frame.tolist() for frame in frames]
                    for key, frames in observation["video"].items()
                },
                "state": observation["state"],
            },
        },
        "parameters": {"embodiment_tag": _DROID, "seed": 7},
    }

    params = build_action_sampling_params(payload, _server_args(_config()))

    assert isinstance(params, Gr00tN1d7SamplingParams)
    assert (params.embodiment_tag, params.seed) == (_DROID, 7)
    assert params.prompt == "pick up the block"
    assert params.num_inference_steps == 4
    # Per-key state vectors must not be decoded as one tensor payload.
    assert set(params.observation["state"]) == set(observation["state"])
    frame = params.observation["video"]["wrist_image_left"][0]
    assert isinstance(frame, np.ndarray) and frame.dtype == np.uint8
