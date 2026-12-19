# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch


def test_robotwin_canonical_state_and_grouped_decode():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
        lingbot_vla_v2_preprocess as lingbot,
    )

    processor = lingbot.LingBotVLA2Processor(None, robotwin=True)
    slots = (0, 1, 2, 3, 4, 5, 28, 6, 7, 8, 9, 10, 11, 29)
    low = np.array(lingbot._STATE_Q01)
    span = np.array(lingbot._STATE_Q99) - low + 1e-6
    state = np.linspace(-3, 4, 14)
    # A float32 cast before normalization would lose the gripper offset.
    state[6] = 0.499900500001
    expected = np.zeros(55, dtype=np.float32)
    expected[list(slots)] = (state - low) / span * 2 - 1
    torch.testing.assert_close(
        processor._prepare_state(state.copy()),
        torch.from_numpy(expected),
        rtol=0,
        atol=0,
    )

    # The model-space affine step is float32. Only the calibration uses float64.
    canonical = np.linspace(-2, 2, 2 * 50 * 55, dtype=np.float32).reshape(2, 50, 55)
    low = np.array(lingbot._ACTION_Q01)
    span = np.array(lingbot._ACTION_Q99) - low + 1e-6
    fractions = (canonical[..., slots] + 1) / 2
    expected = torch.from_numpy((fractions * span + low).astype(np.float32))
    actions = torch.from_numpy(canonical.copy())
    torch.testing.assert_close(processor.decode(actions), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        processor.decode(actions[1]), expected[1], rtol=0, atol=0
    )
    np.testing.assert_array_equal(actions.numpy(), canonical)


def test_flux_span_threshold_and_missing_statistics():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_action import (
        denormalize,
        normalize,
    )
    from sglang.multimodal_gen.test.unit.host_sync_guard import forbid_host_syncs

    threshold = np.float32(1e-6)
    below = float(np.nextafter(threshold, np.float32(0)))
    above = float(np.nextafter(threshold, np.float32(1)))
    # The legacy fallback also covers a reversed interval.
    stats = {"q01": [2, 0, 0, 0, 5], "q99": [2, below, 1e-6, above, 2]}
    x = torch.tensor([2.25, 0.5, 0.75, above, 5.25])
    encoded = torch.tensor([-0.5, 0.0, 0.5, 1.0, -0.5])
    with forbid_host_syncs():
        normalized = normalize(x, stats, 2.0)
        decoded = denormalize(encoded, stats)
    torch.testing.assert_close(normalized, encoded, atol=0, rtol=0)
    torch.testing.assert_close(decoded, x, atol=0, rtol=0)
    assert normalize(x, None, 1.0) is x
    assert denormalize(x, None) is x


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("absolute", [[-1, 4, 0.875], [2, 2, 0.9375]]),
        ("joint_delta", [[9, 4, 0.125], [11, 2, 0.0625]]),
    ],
)
def test_flux_state_tokens_and_physical_commands(mode, expected):
    from sglang.multimodal_gen.configs.pipeline_configs.flux3_action import (
        Flux3ActionPipelineConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_action import (
        Flux3ActionObservationEncodingStage,
        targets_to_actions,
    )

    config = Flux3ActionPipelineConfig(
        action_parameterization=mode,
        absolute_action_dims=(1,),
        gripper_flip_dims=(-1,),
        action_scale=3.0,
        normalization_clip=1.5,
        state_normalization={"q01": [-1, 0, 0], "q99": [1, 2, 1]},
        action_normalization={"q01": [-2, 2, 0], "q99": [2, 6, 0.5]},
    )
    stage = Flux3ActionObservationEncodingStage(config, transformer=None, vae=None)
    state = torch.tensor([10.0, -4.0, 0.25])
    tokens, _ = stage._state_tokens(state, state.device)
    torch.testing.assert_close(
        tokens, torch.tensor([[[4.5, -4.5, 1.5]]]), rtol=0, atol=0
    )
    targets = torch.tensor([[-0.5, 0, -0.5], [1, -1, -0.75]])
    actions = targets_to_actions(targets, state, config)
    torch.testing.assert_close(actions, torch.tensor(expected), rtol=0, atol=0)
    assert state.tolist() == [10.0, -4.0, 0.25]
    assert targets.tolist() == [[-0.5, 0, -0.5], [1, -1, -0.75]]


class TestVLAProcessor:
    def test_robotwin_unclipped_roundtrip(self):
        from sglang.multimodal_gen.runtime.vla.normalization import QuantileStats
        from sglang.multimodal_gen.runtime.vla.processor import VLAProcessor

        low = np.array([-3.0, 4.0, 0.0, 0.0])
        high = np.array([7.0, 4.0, 5e-7, 1.0])
        stats = QuantileStats.robotwin(low.tolist(), high.tolist())
        processor = VLAProcessor(state=stats, actions=stats)
        raw = np.array([-3.0, 4.000002, 5e-7, 1.0])
        expected = (raw - low) / (high - low + 1e-6) * 2 - 1
        encoded = processor.normalize_state(torch.from_numpy(raw.copy()))
        torch.testing.assert_close(encoded, torch.from_numpy(expected), atol=0, rtol=0)
        torch.testing.assert_close(
            processor.denormalize_actions(encoded),
            torch.from_numpy(raw),
            atol=1e-15,
            rtol=0,
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_flux_separate_bounds_and_batched_actions(self, dtype, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        from sglang.multimodal_gen.runtime.vla.normalization import QuantileStats
        from sglang.multimodal_gen.runtime.vla.processor import VLAProcessor

        x = torch.tensor([[-2, 2, 8], [-8, 5, 20]], dtype=dtype, device=device)
        low, high = [-2, 0, 2], [6, 4, 8]
        processor = VLAProcessor(
            state=QuantileStats.flux(low, high, like=x, clip=1.25),
            actions=QuantileStats.flux([1, -3, 2], [5, 3, 2], like=x),
        )
        original = x.clone()
        encoded = processor.normalize_state(x)
        torch.testing.assert_close(
            encoded, x.new_tensor([[-1, 0, 1], [-1.25, 1.25, 1.25]]), atol=0, rtol=0
        )
        assert torch.equal(x, original)
        assert low == [-2, 0, 2] and high == [6, 4, 8]
        chunks = torch.stack([encoded, -encoded])
        expected = x.new_tensor(
            [
                [[1, 0, 3], [0.5, 3.75, 3.125]],
                [[5, 0, 2], [5.5, -3.75, 1.875]],
            ]
        )
        torch.testing.assert_close(
            processor.denormalize_actions(chunks), expected, rtol=0, atol=0
        )

    def test_flux_unclipped_roundtrip_uses_resolved_statistics(self):
        from sglang.multimodal_gen.runtime.vla.normalization import QuantileStats
        from sglang.multimodal_gen.runtime.vla.processor import VLAProcessor

        x = torch.tensor([-4.0, 8.0])
        low, high = [0, 2], [4, 6]
        stats = QuantileStats.flux(low, high, like=x)
        processor = VLAProcessor(state=stats, actions=stats)
        low[0], high[1] = 1, 10
        encoded = processor.normalize_state(x)
        torch.testing.assert_close(encoded, torch.tensor([-3.0, 2.0]), atol=0, rtol=0)
        torch.testing.assert_close(
            processor.denormalize_actions(encoded), x, atol=0, rtol=0
        )

    def test_absent_transforms_are_independent(self):
        from sglang.multimodal_gen.runtime.vla.normalization import QuantileStats
        from sglang.multimodal_gen.runtime.vla.processor import VLAProcessor

        values = torch.tensor([0.5])
        stats = QuantileStats.robotwin([0], [1])
        assert VLAProcessor(state=stats).denormalize_actions(values) is values
        assert VLAProcessor(actions=stats).normalize_state(values) is values
        processor = VLAProcessor()
        assert processor.normalize_state(values) is values
        assert processor.denormalize_actions(values) is values
        with pytest.raises(AttributeError):
            processor.state = stats

    @pytest.mark.parametrize(
        "low, high",
        [([], []), ([0, 1], [2]), ([2], [1]), ([np.nan], [1]), ([0], [np.inf])],
    )
    def test_invalid_robotwin_bounds(self, low, high):
        from sglang.multimodal_gen.runtime.vla.normalization import QuantileStats

        with pytest.raises(ValueError):
            QuantileStats.robotwin(low, high)
