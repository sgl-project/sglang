# SPDX-License-Identifier: Apache-2.0
"""`LTX2ImageEncodingStage._vae_encode(tiling=...)` (CPU only)."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding as ie
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    LTX2ImageEncodingStage,
)


class _FakeVAE(torch.nn.Module):
    def __init__(self, use_tiling, use_framewise_encoding=False):
        super().__init__()
        self.use_tiling = use_tiling
        self.use_framewise_encoding = use_framewise_encoding
        self.tiling_seen = []
        self.framewise_seen = []
        self.register_buffer("latents_mean", torch.zeros(2))
        self.register_buffer("latents_std", torch.ones(2))

    def enable_tiling(self):
        self.use_tiling = True

    def encode(self, x):
        self.tiling_seen.append(self.use_tiling)
        self.framewise_seen.append(self.use_framewise_encoding)
        latent = torch.ones(1, 2, 1, 1, 1)
        return SimpleNamespace(mode=lambda: latent)


def _server_args(vae_tiling):
    return SimpleNamespace(
        disable_autocast=True,
        pipeline_config=SimpleNamespace(
            vae_tiling=vae_tiling,
            vae_config=SimpleNamespace(encode_sample_mode=lambda: "argmax"),
        ),
    )


@contextmanager
def _module_dtype(module, dtype, enabled):
    yield module


def _encode(vae_tiling, vae_use_tiling, tiling, vae_framewise=False):
    stage = object.__new__(LTX2ImageEncodingStage)
    vae = _FakeVAE(vae_use_tiling, vae_framewise)
    stage.__dict__["vae"] = vae
    with (
        patch.object(ie, "resolve_precision", return_value=torch.float32),
        patch.object(ie, "autocast_enabled", return_value=False),
        patch.object(ie, "autocast_context", return_value=nullcontext()),
        patch.object(ie, "temporary_module_dtype", _module_dtype),
    ):
        kwargs = {} if tiling == "default" else {"tiling": tiling}
        stage._vae_encode(
            torch.zeros(1, 3, 1, 32, 32), _server_args(vae_tiling), None, **kwargs
        )
    return vae


@pytest.mark.parametrize("vae_tiling", [True, False])
def test_default_follows_pipeline_config(vae_tiling):
    vae = _encode(vae_tiling, vae_use_tiling=False, tiling="default")
    assert vae.tiling_seen == [vae_tiling]


def test_tiling_false_encodes_whole_frames_and_restores_state():
    # pipeline config asks for tiling and the VAE already has it on
    vae = _encode(vae_tiling=True, vae_use_tiling=True, tiling=False)
    assert vae.tiling_seen == [False]
    assert vae.use_tiling is True


def test_tiling_false_also_disables_framewise_encoding_and_restores_it():
    vae = _encode(
        vae_tiling=True, vae_use_tiling=True, tiling=False, vae_framewise=True
    )
    assert vae.tiling_seen == [False]
    assert vae.framewise_seen == [False]
    assert vae.use_tiling is True
    assert vae.use_framewise_encoding is True


def test_default_leaves_framewise_encoding_alone():
    vae = _encode(
        vae_tiling=True, vae_use_tiling=True, tiling="default", vae_framewise=True
    )
    assert vae.framewise_seen == [True]


def test_tiling_false_restores_state_when_encode_raises():
    stage = object.__new__(LTX2ImageEncodingStage)
    vae = _FakeVAE(True, use_framewise_encoding=True)
    vae.encode = lambda x: (_ for _ in ()).throw(RuntimeError("boom"))
    stage.__dict__["vae"] = vae
    with (
        patch.object(ie, "resolve_precision", return_value=torch.float32),
        patch.object(ie, "autocast_enabled", return_value=False),
        patch.object(ie, "autocast_context", return_value=nullcontext()),
        patch.object(ie, "temporary_module_dtype", _module_dtype),
        pytest.raises(RuntimeError),
    ):
        stage._vae_encode(
            torch.zeros(1, 3, 1, 32, 32), _server_args(True), None, tiling=False
        )
    assert vae.use_tiling is True
    assert vae.use_framewise_encoding is True
