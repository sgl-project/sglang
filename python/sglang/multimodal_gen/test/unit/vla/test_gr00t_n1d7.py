# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 action decoding and token routing, on tiny inputs without weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.gr00t_n1d7 import Gr00tN1d7SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.action import protocol
from sglang.multimodal_gen.runtime.entrypoints.action.gr00t_n1d7 import (
    build_gr00t_n1d7_action_sampling_params,
)
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n1d7_core import (
    Gr00tAlternateVLDiT,
)
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n1d7_policy import (
    Gr00tN1d7PolicyModel,
)
from sglang.multimodal_gen.runtime.vla.cuda_graph import _CapturedTensorGraph
from sglang.multimodal_gen.runtime.vla.gr00t_n1d7.processor import Gr00tN1d7Processor
from sglang.srt.multimodal import media_budget

_DROID = "oxe_droid_relative_eef_relative_joint"
_XDOF = "xdof_relative_eef_relative_joint"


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


def _config(statistics=_STATISTICS) -> Gr00tN1d7PipelineConfig:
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
        processor_config={
            "processor_kwargs": {
                "modality_configs": dict.fromkeys(statistics, modality)
            }
        },
        embodiment_ids={_DROID: 24, _XDOF: 27},
    )
    config.load_statistics(statistics)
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


def test_embodiment_that_cannot_be_decoded_is_not_served():
    """nvidia/GR00T-N1.7-3B lists such an embodiment: its requests failed in the decoder."""
    zero_width = {**_STATISTICS[_DROID]["action"], "eef_9d": _stats(0)}
    config = _config(
        {**_STATISTICS, _XDOF: {**_STATISTICS[_DROID], "action": zero_width}}
    )

    assert config.resolve_embodiment(None).tag == _DROID
    with pytest.raises(ValueError, match="is not served"):
        config.resolve_embodiment(_XDOF)


_BLANK_VIEW = [np.zeros((4, 6, 3), dtype=np.uint8)] * 2
_IMAGE = {"b64_json": "image"}


def _server_args():
    return SimpleNamespace(
        pipeline_config=_config(), output_path=None, comfyui_mode=False
    )


def _build(video, parameters=None, **input_fields):
    """HTTP payload -> sampling params, as the action endpoint does."""
    state = {"eef_9d": [0, 0, 0, 1, 0, 0, 0, 1, 0], "gripper_position": [0.0]}
    observation = {"video": video, "state": state}
    payload = {
        "input": {"observation": observation, **input_fields},
        "parameters": parameters,
    }
    return build_gr00t_n1d7_action_sampling_params(payload, _server_args())


@pytest.mark.parametrize(
    "wrist_view, input_fields, message",
    [
        ([_IMAGE] * 3, {}, "frames"),
        ([[_IMAGE] * 3] * 2, {}, "frames"),
        (_BLANK_VIEW, {"images": {"wrist": _IMAGE}}, "in observation.video"),
    ],
    ids=["too-many-frames", "images-inside-a-frame", "flat-camera"],
)
def test_misplaced_images_are_refused_before_decoding(
    monkeypatch, wrist_view, input_fields, message
):
    """Only the frames an embodiment asks for are decoded."""
    decoded = []
    monkeypatch.setattr(protocol, "_decode_b64_image", decoded.append)
    video = {"exterior_image_1_left": _BLANK_VIEW, "wrist_image_left": wrist_view}

    with pytest.raises(ValueError, match=message):
        _build(video, **input_fields)
    assert not decoded


def test_frames_share_one_decode_budget(monkeypatch):
    """Images, arrays and pixel lists of every view count towards one limit."""
    monkeypatch.setattr(media_budget, "MAX_DECODED_BYTES", 4 * _BLANK_VIEW[0].nbytes)
    views = {"exterior_image_1_left": _BLANK_VIEW, "wrist_image_left": _BLANK_VIEW}
    _build(views)

    larger = np.zeros((4, 7, 3), dtype=np.uint8)
    for frame in (larger, larger.tolist()):
        with pytest.raises(media_budget.MediaBudgetExceeded):
            _build({**views, "wrist_image_left": [_BLANK_VIEW[0], frame]})


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"task": "x" * 2049}, "at most 2048 characters"),
        ({"parameters": {"num_inference_steps": 101}}, "at most 100"),
        ({"parameters": {"num_inference_steps": 2.9}}, "must be an integer"),
        ({"parameters": {"num_inference_steps": True}}, "must be an integer"),
        ({"parameters": {"seed": 2**64}}, "seed must be below"),
    ],
)
def test_value_out_of_range_is_rejected(fields, message):
    """Each of these must be a ValueError (HTTP 400), not rounded to a valid value."""
    views = dict.fromkeys(["exterior_image_1_left", "wrist_image_left"], _BLANK_VIEW)
    limits = {"num_inference_steps": 100, "seed": 2**64 - 1}
    _build(views, limits, task="x" * 2048)

    with pytest.raises(ValueError, match=message):
        _build(views, **fields)


@pytest.mark.parametrize(
    "video, state, noise, message",
    [
        ({"wrist_image_left": _BLANK_VIEW[:1]}, {}, None, "needs 2 frames"),
        ({"wrist_image_left": 7}, {}, None, "must be a list"),
        (
            {"wrist_image_left": [np.zeros((1, 21, 3), dtype=np.uint8)] * 2},
            {},
            None,
            "times as long as wide",
        ),
        ({"wrist_image_left": [[[[0, 0, "1"]]]] * 2}, {}, None, "uint8 values"),
        ({}, {"gripper_position": [float("nan")]}, None, "must be finite"),
        ({}, {"gripper_position": [10**400]}, None, "must be a numeric vector"),
        ({}, {"eef_9d": [0.0] * 9}, None, "zero rotation row"),
        ({}, {}, np.zeros((40, 7)), "noise must have shape"),
        ({}, {}, [[10**400]], "noise must be a numeric array"),
    ],
)
def test_malformed_observation_is_rejected_before_queueing(
    video, state, noise, message
):
    """A client error must fail in _adjust (HTTP 400), not inside the worker."""
    views = dict.fromkeys(["exterior_image_1_left", "wrist_image_left"], _BLANK_VIEW)
    pose = {"eef_9d": [0, 0, 0, 1, 0, 0, 0, 1, 0], "gripper_position": [0.0]}
    server_args = _server_args()

    def adjust(video, state, noise):
        observation = {"video": {**views, **video}, "state": {**pose, **state}}
        Gr00tN1d7SamplingParams(observation=observation, noise=noise)._adjust(
            server_args
        )

    adjust({}, {}, None)
    with pytest.raises(ValueError, match=message):
        adjust(video, state, noise)


def test_graph_replay_keeps_earlier_actions_and_step_counts_apart(monkeypatch):
    """A replay writes into one buffer, and each step count needs its own graph."""

    def sample_head(*, noise, num_inference_steps, **_kwargs):
        return noise * num_inference_steps

    def fake_capture(fn, inputs):
        static_inputs = tuple(t.clone() for t in inputs)
        (output,) = fn(*static_inputs)
        graph = SimpleNamespace(replay=lambda: output.copy_(fn(*static_inputs)[0]))
        return _CapturedTensorGraph(
            graph=graph, static_inputs=static_inputs, static_outputs=(output,)
        )

    tokens = torch.zeros(1, 1)
    state_encoder = SimpleNamespace(layer1=SimpleNamespace(W=tokens))
    policy = Gr00tN1d7PolicyModel(
        config=_config(),
        backbone=SimpleNamespace(config=SimpleNamespace(image_token_id=0)),
        action_head=SimpleNamespace(
            state_encoder=state_encoder, sample_actions=sample_head
        ),
        use_cuda_graph=True,
    )
    monkeypatch.setattr(policy._action_head_graph, "_device_types", ("cpu",))
    monkeypatch.setattr(policy._action_head_graph, "_capture", fake_capture)

    actions = [
        policy.sample_actions(
            inputs=SimpleNamespace(
                state=tokens, embodiment=SimpleNamespace(projector_index=0)
            ),
            backbone=SimpleNamespace(
                features=tokens, image_mask=tokens, attention_mask=tokens
            ),
            noise=torch.full((1, 1), value),
            num_inference_steps=steps,
        )
        for value, steps in [(1.0, 4), (2.0, 4), (3.0, 4), (5.0, 2), (6.0, 2)]
    ]

    assert [chunk.item() for chunk in actions] == [4.0, 8.0, 12.0, 10.0, 12.0]
    assert policy._action_head_graph.cache_info().captures == 2
