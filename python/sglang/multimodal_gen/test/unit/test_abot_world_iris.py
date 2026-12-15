# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from torch.nn import functional as F

from sglang.multimodal_gen.configs.pipeline_configs.abot_world_iris import (
    IrisPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.abot_world_iris import IrisSamplingParams
from sglang.multimodal_gen.registry import get_model_info
from sglang.multimodal_gen.runtime.models.dits.abot_world_iris import (
    REF_TOKENS,
    IrisActionAdapter,
    IrisLayerCache,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    WanResample,
    forward_context,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


@pytest.fixture
def iris_model_path(tmp_path):
    # The published model has no diffusers model_index.json.
    path = tmp_path / "ABot-World-0-5-5B-Iris"
    path.mkdir()
    return str(path)


def test_native_iris_registry(iris_model_path):
    info = get_model_info(iris_model_path)
    assert info.pipeline_cls.pipeline_name == "ABotWorldIrisPipeline"
    assert info.pipeline_config_cls is IrisPipelineConfig
    assert info.sampling_param_cls is IrisSamplingParams


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"tp_size": 2}, "--tp-size"),
        ({"sp_degree": 2}, "--sp-degree"),
        ({"enable_cfg_parallel": True}, "does not support CFG parallelism"),
        ({"cfg_parallel_degree": 2}, "does not support CFG parallelism"),
    ],
)
def test_iris_rejects_parallelism_before_worker_startup(
    cuda_platform, iris_model_path, kwargs, error
):
    with pytest.raises(ValueError, match=error):
        ServerArgs.from_kwargs(model_path=iris_model_path, num_gpus=2, **kwargs)


def test_held_action_matches_pixel_unshuffle():
    adapter = IrisActionAdapter(3)
    with torch.no_grad():
        # W and L are separated by six keys in the checkpoint's channel order.
        keys = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        pixels = keys.repeat_interleave(4).view(1, 32, 1, 1).expand(1, 32, 64, 96)
        reference = adapter.residual_blocks(adapter.conv(F.pixel_unshuffle(pixels, 16)))
        torch.testing.assert_close(adapter("WL", 4, 6).squeeze(2), reference)


def test_iris_temporal_upsampling_caches_the_initial_frame():
    up = WanResample(2, "upsample3d", upsample_out_dim=2)
    up.resample = torch.nn.Identity()
    x = torch.randn(1, 2, 2, 3, 4)
    with forward_context(feat_cache_arg=[None], feat_idx_arg=0):
        torch.testing.assert_close(up(x[:, :, :1]), x[:, :, :1])

    up.upsample_first_frame = True
    cache = [None]
    chunks = []
    for t in range(2):
        with forward_context(feat_cache_arg=cache, feat_idx_arg=0):
            chunks.append(up(x[:, :, t : t + 1]))
    # Interleave both temporal outputs from the convolution, dropping only
    # the leading sample. The second chunk must see the first chunk's input.
    even, odd = up.time_conv(x).chunk(2, dim=1)
    expected = torch.stack((even, odd), dim=3).flatten(2, 3)[:, :, 1:]
    torch.testing.assert_close(torch.cat(chunks, dim=2), expected)


def test_cache_eviction_keeps_reference_slots_and_only_commits_clean_blocks():
    cache = IrisLayerCache()
    refs = torch.full((1, REF_TOKENS, 1), -1.0)

    def frames(values):
        return torch.tensor(values, dtype=torch.float32).view(1, -1, 1)

    initial = torch.cat((refs, frames([0, 1, 2, 3])), dim=1)
    cache.visible_kv(initial, -initial, REF_TOKENS + 4, commit=True)
    for commit, values in ((False, [41, 51, 61]), (True, [4, 5, 6])):
        new = frames(values)
        k, v = cache.visible_kv(new, -new, REF_TOKENS + 6, commit)
        torch.testing.assert_close(k[:, :REF_TOKENS], refs)
        torch.testing.assert_close(k[:, REF_TOKENS:], frames([1, 2, 3, *values]))
        torch.testing.assert_close(v, -k)
        torch.testing.assert_close(cache.keys, k if commit else initial)


@pytest.mark.parametrize("actions", [[], "W", ["left"], [1]])
def test_rejects_invalid_actions(actions):
    params = IrisSamplingParams(action_sequence=actions)
    with pytest.raises(ValueError, match="action_sequence|WASD"):
        params._adjust_visual_fields(None, None)
