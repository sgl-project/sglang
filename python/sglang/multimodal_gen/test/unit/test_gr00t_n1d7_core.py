# SPDX-License-Identifier: Apache-2.0
"""Structural properties of the GR00T N1.7 action head, on tiny random weights."""

import torch

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n1d7_core import (
    Gr00tActionHead,
    Gr00tAlternateVLDiT,
    Gr00tCategorySpecificLinear,
)

_VL_DIM = 16
_INNER_DIM = 8


def _randomize(module: torch.nn.Module) -> torch.nn.Module:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return module.eval()


def _dit(num_layers: int) -> Gr00tAlternateVLDiT:
    return _randomize(
        Gr00tAlternateVLDiT(
            num_layers=num_layers,
            num_heads=2,
            head_dim=4,
            output_dim=_INNER_DIM,
            cross_attention_dim=_VL_DIM,
            attend_text_every_n_blocks=2,
        )
    )


def _dit_inputs():
    generator = torch.Generator().manual_seed(1)
    # VL tokens: [padding, image, image, text, text].
    return {
        "hidden_states": torch.randn(1, 3, _INNER_DIM, generator=generator),
        "encoder_hidden_states": torch.randn(1, 5, _VL_DIM, generator=generator),
        "timestep": torch.tensor([250]),
        "image_mask": torch.tensor([[False, True, True, False, False]]),
        "backbone_attention_mask": torch.tensor([[False, True, True, True, True]]),
    }


def _perturbed(inputs: dict, token_slice: slice) -> dict:
    encoder_hidden_states = inputs["encoder_hidden_states"].clone()
    encoder_hidden_states[:, token_slice] += 1.0
    return {**inputs, "encoder_hidden_states": encoder_hidden_states}


def test_category_specific_linear_uses_each_samples_own_row():
    layer = _randomize(
        Gr00tCategorySpecificLinear(num_categories=3, input_dim=4, output_dim=5)
    )
    x = torch.randn(2, 6, 4, generator=torch.Generator().manual_seed(1))

    batched = layer(x, torch.tensor([0, 2]))

    torch.testing.assert_close(batched[0:1], layer(x[0:1], torch.tensor([0])))
    torch.testing.assert_close(batched[1:2], layer(x[1:2], torch.tensor([2])))
    assert not torch.allclose(batched[1:2], layer(x[1:2], torch.tensor([0])))


def test_first_cross_attention_block_reads_text_tokens_only():
    # Two layers: block 0 cross-attends (text turn), block 1 self-attends.
    dit = _dit(num_layers=2)
    inputs = _dit_inputs()

    baseline = dit(**inputs)

    torch.testing.assert_close(dit(**_perturbed(inputs, slice(1, 3))), baseline)
    assert not torch.allclose(dit(**_perturbed(inputs, slice(3, 5))), baseline)


def test_third_cross_attention_block_reads_image_tokens():
    # Four layers add block 2, whose cross-attention is an image turn.
    dit = _dit(num_layers=4)
    inputs = _dit_inputs()

    assert not torch.allclose(dit(**_perturbed(inputs, slice(1, 3))), dit(**inputs))


def test_dit_ignores_padded_vl_tokens():
    dit = _dit(num_layers=4)
    inputs = _dit_inputs()

    torch.testing.assert_close(dit(**_perturbed(inputs, slice(0, 1))), dit(**inputs))


def _head() -> Gr00tActionHead:
    config = Gr00tN1d7PipelineConfig(
        backbone_embedding_dim=_VL_DIM,
        hidden_size=_INNER_DIM,
        input_embedding_dim=_INNER_DIM,
        action_horizon=4,
        action_dim=3,
        state_dim=5,
        max_num_embodiments=3,
        max_seq_len=16,
        dit_num_layers=4,
        dit_num_attention_heads=2,
        dit_attention_head_dim=4,
        dit_output_dim=_INNER_DIM,
        vl_self_attention_num_layers=1,
        vl_self_attention_num_attention_heads=2,
        vl_self_attention_attention_head_dim=8,
    )
    return _randomize(Gr00tActionHead(config))


def _head_inputs():
    generator = torch.Generator().manual_seed(2)
    return {
        "noise": torch.randn(2, 4, 3, generator=generator),
        "backbone_features": torch.randn(2, 5, _VL_DIM, generator=generator),
        "state": torch.randn(2, 1, 5, generator=generator),
        "embodiment_id": torch.tensor([0, 2]),
        "image_mask": torch.tensor([[False, True, True, False, False]] * 2),
        "backbone_attention_mask": torch.ones(2, 5, dtype=torch.bool),
    }


def test_sampling_integrates_unit_time_over_discretized_timesteps(monkeypatch):
    head = _head()
    inputs = _head_inputs()
    seen_timesteps = []

    def constant_velocity(actions, *, timestep, **_kwargs):
        seen_timesteps.append(timestep.tolist())
        return torch.ones_like(actions)

    monkeypatch.setattr(head, "denoise_step", constant_velocity)

    actions = head.sample_actions(**inputs, num_inference_steps=4)

    torch.testing.assert_close(actions, inputs["noise"] + 1.0)
    assert seen_timesteps == [[0, 0], [250, 250], [500, 500], [750, 750]]


def test_velocity_has_action_chunk_shape_and_depends_on_embodiment():
    head = _head()
    inputs = _head_inputs()
    step_inputs = {
        "timestep": torch.tensor([250, 250]),
        "vl_features": head.encode_vl(inputs["backbone_features"]),
        "state_features": head.encode_state(inputs["state"], inputs["embodiment_id"]),
        "image_mask": inputs["image_mask"],
        "backbone_attention_mask": inputs["backbone_attention_mask"],
    }

    velocity = head.denoise_step(
        inputs["noise"], embodiment_id=inputs["embodiment_id"], **step_inputs
    )
    other_embodiment = head.denoise_step(
        inputs["noise"], embodiment_id=torch.tensor([1, 1]), **step_inputs
    )

    assert velocity.shape == (2, 4, 3)
    assert not torch.allclose(velocity, other_embodiment)
