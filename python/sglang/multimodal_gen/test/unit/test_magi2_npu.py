# SPDX-License-Identifier: Apache-2.0
"""Device-independent contracts of the MAGI-2 Ascend port."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from sglang.multimodal_gen.configs.models.vaes.magi2 import Magi2TurboVAEConfig
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import Magi2TurboVAE
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_decoding import (
    _decode_npu_frames,
)


class _RepeatDecoder(nn.Module):
    """Expand each latent frame to four pixel frames, or fail on one value."""

    def __init__(self, bad=None):
        super().__init__()
        self.bad = bad

    def forward(self, z, *, is_first_chunk):
        if self.bad is not None and (z == self.bad).any():
            raise ValueError("decoder failed")
        out = z[:, :3].repeat_interleave(4, dim=2)
        return out[:, :, 3:] if is_first_chunk else out


def _inputs(bad=None, frames=23):
    with torch.device("meta"):
        vae = Magi2TurboVAE(Magi2TurboVAEConfig())
    vae.decoder = _RepeatDecoder(bad)
    ramp = torch.linspace(-1, 1, frames).view(1, 1, -1, 1, 1)
    return vae, ramp.expand(1, 48, -1, 2, 2).contiguous()


def _decode(group, bad=None):
    return _decode_npu_frames(*_inputs(bad), group)


def _failing_write(_window):
    raise MemoryError("host copy failed")


def _expected(frames=23):
    ramp = torch.linspace(-1, 1, frames).repeat_interleave(4)[3:]
    return ramp.mul(0.5).add(0.5).mul(255).to(torch.uint8)


def _worker(rank, world, path, bad):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=30),
    )
    pg = dist.group.WORLD
    group = SimpleNamespace(
        rank_in_group=rank,
        world_size=world,
        ranks=list(range(world)),
        cpu_group=pg,
        device_group=pg,
        send=lambda tensor, dst: dist.send(tensor, dst),
    )
    try:
        if bad is None:
            out = _decode(group)
            assert (out is None) == (rank != 0)
            if rank == 0:
                assert torch.equal(out[:, 0, 0, 0], _expected())
        else:
            with pytest.raises((ValueError, MemoryError, RuntimeError), match="failed"):
                if bad == "write":
                    vae, z = _inputs()
                    vae.decode_npu_windows(z, group, _failing_write)
                else:
                    _decode(group, bad)
            # The group is still in step, so a later request can run.
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_npu_decode_covers_every_frame_once():
    out = _decode(None)
    assert out.shape == (89, 2, 2, 3)
    assert torch.equal(out[:, 0, 0, 0], _expected())


@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("bad_frame", [None, 0, 12, 22, "write"])
def test_npu_parallel_decode_agrees_on_failure(tmp_path, world, bad_frame):
    bad = bad_frame
    if isinstance(bad_frame, int):
        bad = torch.linspace(-1, 1, 23)[bad_frame].item()
    mp.spawn(_worker, args=(world, tmp_path / "store", bad), nprocs=world, join=True)


@pytest.mark.parametrize("rank", [0, 1])
def test_text_partition_loads_only_local_layers(tmp_path, rank):
    transformers = pytest.importorskip("transformers")
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
        _decoder_range,
        _partition_model,
    )

    config = transformers.Qwen3_5Config(
        text_config=dict(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=16,
            num_hidden_layers=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=16,
            num_heads=2,
            out_hidden_size=16,
        ),
    )
    source = transformers.Qwen3_5Model(config)
    source.save_pretrained(tmp_path)
    model, info = _partition_model(transformers.Qwen3_5Model, rank, 2).from_pretrained(
        tmp_path, output_loading_info=True, local_files_only=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    first, end = _decoder_range(rank, 2)
    layers = model.language_model.layers
    assert [
        i for i, layer in enumerate(layers) if not isinstance(layer, nn.Identity)
    ] == list(range(first, end))
    expected = source.language_model.layers[first].state_dict()
    for name, value in layers[first].state_dict().items():
        torch.testing.assert_close(value, expected[name].to(value.dtype))
    assert (model.visual is None) == bool(rank)


@pytest.mark.parametrize("is_npu", [False, True])
def test_ascend_request_options_are_rejected_elsewhere(monkeypatch, is_npu):
    from contextlib import nullcontext

    from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
    from sglang.multimodal_gen.runtime.cache.cache_dit_integration import (
        resolve_cache_dit_request_overrides,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    monkeypatch.setattr(type(current_platform), "is_npu", lambda *args: is_npu)

    def expected():
        if is_npu:
            return nullcontext()
        return pytest.raises(ValueError, match="only supported on Ascend")

    with expected():
        Magi2BaseSamplingParams(magi2_chunk_count=2, quality="high")
    adaptive = {"enable_adaptive_rdt": True}
    for raw in (adaptive, {"secondary": adaptive}):
        with expected():
            resolve_cache_dit_request_overrides(raw)
    Magi2BaseSamplingParams(magi2_chunk_count=1)
    resolve_cache_dit_request_overrides({"enable_adaptive_rdt": False})
