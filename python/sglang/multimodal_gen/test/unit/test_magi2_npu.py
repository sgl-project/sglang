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


def test_try_mhmoe_prepacked_matches_unpacked_arguments(monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits import magi2_npu

    seen = []

    def fake_check(*args):
        return True

    def fake_execute(*args):
        seen.append(args)
        return args[0], None

    monkeypatch.setattr(magi2_npu, "_mh_ops", lambda kind: (fake_check, fake_execute))
    tokens = torch.randn(4, 512, dtype=torch.bfloat16)
    ids = torch.zeros(4, 8, dtype=torch.int32)
    probs = torch.ones(4, 8, dtype=torch.float32) / 8.0
    w13 = torch.randint(0, 127, (2, 256, 2048, 4), dtype=torch.uint8)
    w13_s = torch.randint(0, 127, (2, 256, 2048, 2, 2), dtype=torch.uint8)
    w2 = torch.randint(0, 127, (256, 8, 4), dtype=torch.uint8)
    w2_s = torch.randint(0, 127, (256, 8, 2, 2), dtype=torch.uint8)

    out_unpacked = magi2_npu.try_mhmoe(tokens, ids, probs, w13, w2, (w13_s, w2_s))
    w13_scales_pre = w13_s.flatten(-2).unbind(0)
    w2_pre = w2.transpose(1, 2).contiguous().view(torch.uint8)
    w2_s_pre = w2_s.transpose(1, 2).flatten(-2).contiguous().view(torch.uint8)
    out_prepacked = magi2_npu.try_mhmoe(
        tokens, ids, probs, w13, w2_pre, (w13_scales_pre, w2_s_pre), prepacked=True
    )
    assert out_unpacked is not None and out_prepacked is not None
    assert len(seen) == 2
    for a, b in zip(seen[0][4:], seen[1][4:]):
        assert torch.equal(a, b)


def test_modality_linear_forward_prequant_npu_mxfp8_slices_runs():
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        Magi2ModalityLinear,
    )

    layer = Magi2ModalityLinear(in_features=64, out_features=16, num_modality=3)
    calls = []

    class _RecordLinear(nn.Module):
        def __init__(self, mod_idx: int):
            super().__init__()
            self.mod_idx = mod_idx

        def forward(self, pair):
            qx, xs = pair
            calls.append((self.mod_idx, qx.shape, xs.shape))
            return torch.full(
                (qx.shape[0], 16), float(self.mod_idx + 1), dtype=torch.bfloat16
            )

    layer._npu_quant_scheme = "mxfp8"
    layer._npu_quant_linears.extend(_RecordLinear(i) for i in range(3))

    qx = torch.zeros(5, 64, dtype=torch.uint8)
    xs = torch.zeros(5, 2, dtype=torch.uint8)
    ids = torch.tensor([0, 0, 2, 2, 1], dtype=torch.int64)
    out = layer.forward_prequant_npu_mxfp8(qx, xs, ids)
    assert out.shape == (5, 16)
    assert calls == [
        (0, (2, 64), (2, 1, 2)),
        (2, (2, 64), (2, 1, 2)),
        (1, (1, 64), (1, 1, 2)),
    ]
    assert torch.equal(out[:2], torch.full((2, 16), 1.0, dtype=torch.bfloat16))
    assert torch.equal(out[2:4], torch.full((2, 16), 3.0, dtype=torch.bfloat16))
    assert torch.equal(out[4:], torch.full((1, 16), 2.0, dtype=torch.bfloat16))


def test_modality_linear_with_lora_forwards_npu_mxfp8():
    from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        Magi2ModalityLinear,
    )

    layer = Magi2ModalityLinear(in_features=64, out_features=16, num_modality=3)

    class _ConstLinear(nn.Module):
        def __init__(self, value: float):
            super().__init__()
            self.value = value

        def forward(self, pair):
            qx, _ = pair
            return torch.full((qx.shape[0], 16), self.value, dtype=torch.bfloat16)

    layer._npu_quant_scheme = "mxfp8"
    layer._npu_quant_linears.extend(_ConstLinear(float(i + 1)) for i in range(3))

    wrapped = wrap_with_lora_layer(layer, lora_rank=4, lora_alpha=4)
    x = torch.ones((5, 64), dtype=torch.bfloat16)
    qx = torch.zeros((5, 64), dtype=torch.uint8)
    xs = torch.zeros((5, 2), dtype=torch.uint8)
    ids = torch.tensor([0, 0, 2, 2, 1], dtype=torch.int64)

    assert wrapped._can_run_npu_mxfp8(x) is False
    base_out = layer.forward_prequant_npu_mxfp8(qx, xs, ids)
    assert torch.equal(wrapped.forward_prequant_npu_mxfp8(qx, xs, ids), base_out)

    lora_a = torch.full((4, 64), 0.25, dtype=torch.bfloat16)
    lora_b = torch.full((3 * 16, 4), 0.5, dtype=torch.bfloat16)
    wrapped.set_lora_weights(lora_a, lora_b, merge_weights=False, clear_existing=True)
    with pytest.raises(RuntimeError, match="requires x_bf16"):
        wrapped.forward_prequant_npu_mxfp8(qx, xs, ids)

    lora_out = wrapped.forward_prequant_npu_mxfp8(qx, xs, ids, x_bf16=x)
    # Each output element gets x (64*1) @ A^T (4*0.25=16) @ B^T (4*0.5=2) = 32.0
    assert torch.allclose(lora_out, base_out + 32.0)
