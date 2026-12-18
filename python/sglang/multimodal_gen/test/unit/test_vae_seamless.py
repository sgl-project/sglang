# SPDX-License-Identifier: Apache-2.0
"""vae_seamless: wrap-around padding at the image's outer edges, around the VAE.

The reference is ComfyUI's SeamlessTilingVAE: pad 18 latent cells (or the same
extent in pixels) by modular indexing, run the VAE, crop the ring.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.vae_seamless import parse_vae_seamless
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.vaes.seamless import (
    SEAMLESS_PAD_CELLS,
    current_vae_seamless,
    seamless_crop,
    seamless_pad,
    use_vae_seamless,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    ImageVAEEncodingStage,
)

XY = (True, True)


def _grid(height: int, width: int) -> torch.Tensor:
    """[1, 1, 1, H, W] with every cell holding its own (row, column) id."""
    return torch.arange(height * width, dtype=torch.float32).reshape(
        1, 1, 1, height, width
    )


@pytest.mark.parametrize(
    ("value", "axes"),
    ((None, (False, False)), ("x", (False, True)), ("y", (True, False)), ("xy", XY)),
)
def test_request_value_names_the_edges_that_wrap(value, axes):
    assert parse_vae_seamless(value) == axes
    assert SamplingParams(vae_seamless=value).vae_seamless == value


@pytest.mark.parametrize("value", ("yx", "both", "", True))
def test_unknown_request_value_is_rejected(value):
    with pytest.raises(ValueError, match="vae_seamless"):
        SamplingParams(vae_seamless=value)


def test_pad_wraps_the_opposite_edge_around_and_crop_undoes_it():
    x = _grid(40, 50)

    padded = seamless_pad(x, XY, SEAMLESS_PAD_CELLS)

    assert padded.shape[-2:] == (40 + 36, 50 + 36)
    # the 18 columns left of the image are its last 18 columns, and vice versa
    assert torch.equal(padded[..., 18:-18, :18], x[..., :, -18:])
    assert torch.equal(padded[..., 18:-18, -18:], x[..., :, :18])
    assert torch.equal(padded[..., :18, 18:-18], x[..., -18:, :])
    assert torch.equal(seamless_crop(padded, XY, SEAMLESS_PAD_CELLS), x)


@pytest.mark.parametrize(
    ("axes", "padded_size"),
    (((False, True), (40, 50 + 36)), ((True, False), (40 + 36, 50))),
)
def test_each_axis_wraps_on_its_own(axes, padded_size):
    x = _grid(40, 50)

    padded = seamless_pad(x, axes, SEAMLESS_PAD_CELLS)

    assert padded.shape[-2:] == padded_size
    assert padded.shape[:3] == x.shape[:3]
    assert torch.equal(seamless_crop(padded, axes, SEAMLESS_PAD_CELLS), x)


def test_image_smaller_than_the_pad_wraps_more_than_once():
    x = _grid(4, 5)

    padded = seamless_pad(x, XY, SEAMLESS_PAD_CELLS)

    assert padded.shape[-2:] == (4 + 36, 5 + 36)
    rows = torch.arange(-18, 4 + 18) % 4
    cols = torch.arange(-18, 5 + 18) % 5
    assert torch.equal(padded[0, 0, 0], x[0, 0, 0][rows][:, cols])
    assert torch.equal(seamless_crop(padded, XY, SEAMLESS_PAD_CELLS), x)


def test_frames_and_channels_are_left_alone():
    video = torch.randn(2, 3, 5, 8, 8)

    padded = seamless_pad(video, XY, 2)

    assert padded.shape == (2, 3, 5, 12, 12)
    assert torch.equal(padded[..., 2:-2, 2:-2], video)


def test_18_latent_cells_line_up_with_144_pixels():
    # a decode that keeps positions: each latent cell becomes an 8x8 pixel block
    latents = _grid(24, 32)[:, :, 0]
    decode = lambda z: F.interpolate(z, scale_factor=8, mode="nearest")

    wrapped = seamless_crop(
        decode(seamless_pad(latents, XY, SEAMLESS_PAD_CELLS)), XY, 144
    )

    assert torch.equal(wrapped, decode(latents))


def test_zero_padded_convolution_becomes_circular():
    # The VAE keeps its own zero padding; with the ring wider than the receptive
    # field, the cropped result is what circular padding would give.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 24, 24)
    kernel = torch.randn(1, 1, 7, 7)
    zero_padded = lambda t: F.conv2d(t, kernel, padding=3)

    wrapped = seamless_crop(
        zero_padded(seamless_pad(x, XY, SEAMLESS_PAD_CELLS)), XY, SEAMLESS_PAD_CELLS
    )

    circular = F.conv2d(F.pad(x, (3, 3, 3, 3), mode="circular"), kernel)
    torch.testing.assert_close(wrapped, circular)
    assert not torch.allclose(zero_padded(x), circular)


def _decode_raw(latents, value, scale_h, scale_w):
    """DecodingStage.decode_raw with a VAE that turns each latent cell into a
    scale_h x scale_w pixel block, so every pixel keeps its cell's id."""

    def decode(z):
        return z.repeat_interleave(scale_h, dim=-2).repeat_interleave(scale_w, dim=-1)

    stage = DecodingStage(vae=torch.nn.Identity())
    server_args = SimpleNamespace(
        disable_autocast=True,
        num_gpus=1,
        pipeline_config=SimpleNamespace(
            vae_tiling=False, preprocess_decoding=lambda z, server_args, vae: z
        ),
    )
    with (
        mock.patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding."
            "get_local_torch_device",
            return_value=torch.device("cpu"),
        ),
        mock.patch.object(stage, "scale_and_shift", side_effect=lambda z, _: z),
        mock.patch.object(stage, "_get_vae_decode_fn", return_value=decode),
        use_vae_seamless(value),
    ):
        return stage.decode_raw(latents, server_args, vae_dtype=torch.float32)


@pytest.mark.parametrize("value", ("x", "y", "xy"))
def test_decode_crops_each_wrapped_edge_at_the_vae_scale(value):
    latents = _grid(12, 16)[:, :, 0]

    image = _decode_raw(latents, value, scale_h=8, scale_w=8)

    assert torch.equal(image, latents.repeat_interleave(8, -2).repeat_interleave(8, -1))


def test_decode_with_a_scale_that_differs_per_axis_is_rejected():
    latents = _grid(12, 16)[:, :, 0]

    # wrapping only the top/bottom edges must still check the height it crops
    with pytest.raises(ValueError, match="does not decode at a fixed scale"):
        _decode_raw(latents, "y", scale_h=8, scale_w=4)


def test_request_scope_sets_and_restores_the_edges():
    assert current_vae_seamless() == (False, False)
    with use_vae_seamless("x"):
        assert current_vae_seamless() == (False, True)
    assert current_vae_seamless() == (False, False)


class _OwnDecodeStage(DecodingStage):
    def decode_raw(self, latents, server_args, *, vae_dtype, on_frames=None):
        return latents


class _OwnEncodeStage(ImageVAEEncodingStage):
    def forward(self, batch, server_args):
        return batch


class _CustomVaeStage(PipelineStage):
    def forward(self, batch, server_args):
        return batch

    def component_uses(self, server_args, stage_name=None):
        return [ComponentUse("custom", "vae")]


class _DenoiserWithVaeStage(_CustomVaeStage):
    @property
    def role_affinity(self):
        return RoleType.DENOISER


class _NoVaeStage(PipelineStage):
    def forward(self, batch, server_args):
        return batch


@pytest.mark.parametrize(
    ("make_stage", "supported"),
    (
        (lambda: DecodingStage(vae=None), True),
        (lambda: ImageVAEEncodingStage(vae=None), True),
        (_NoVaeStage, True),
        (_DenoiserWithVaeStage, True),
        (lambda: _OwnDecodeStage(vae=None), False),
        (lambda: _OwnEncodeStage(vae=None), False),
        (_CustomVaeStage, False),
    ),
)
def test_only_the_shared_vae_paths_accept_a_seamless_request(make_stage, supported):
    stage = make_stage()
    batch = SimpleNamespace(sampling_params=SamplingParams(vae_seamless="xy"))

    if supported:
        with stage._vae_seamless_scope(batch, server_args=None):
            assert current_vae_seamless() == XY
    else:
        with pytest.raises(ValueError, match="does not support vae_seamless"):
            stage._vae_seamless_scope(batch, server_args=None)

    # a request without the option never fails, whatever the stage
    plain = SimpleNamespace(sampling_params=SamplingParams())
    with stage._vae_seamless_scope(plain, server_args=None):
        assert current_vae_seamless() == (False, False)
