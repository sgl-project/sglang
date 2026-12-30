# SPDX-License-Identifier: Apache-2.0
"""Single-stage MAGI-2 checkpoint, EP layout and packed forward contracts."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.magi2 import (
    Magi2BaseArchConfig,
    Magi2BaseConfig,
)
from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningCache
from sglang.multimodal_gen.runtime.loader.component_loaders import (
    magi2_loader as loader,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.magi2_base import Magi2BaseDiT
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
    base_encoding as encoding,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
    base_media as media,
)


def _tiny(
    *,
    num_layers: int = 2,
    mm_layers: tuple[int, ...] = (0,),
    moe_layers: tuple[int, ...] = (1,),
):
    return Magi2BaseConfig(
        arch_config=Magi2BaseArchConfig(
            num_layers=num_layers,
            hidden_size=64,
            num_attention_heads=4,
            num_query_groups=2,
            head_dim=32,
            num_channels_latents=4,
            audio_in_channels=8,
            text_in_channels=12,
            time_channel_dim=8,
            mm_layers=mm_layers,
            moe_layers=moe_layers,
            dense_intermediate_size=32,
            split_merge_intermediate_size=96,
            moe_num_heads=2,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_intermediate_size=32,
            moe_shared_expert_intermediate_size=16,
            moe_modality_expert_intermediate_size=16,
        )
    )


def _weights(config):
    with torch.device("meta"):
        model = Magi2BaseDiT(config)
    gen = torch.Generator().manual_seed(372)
    return {
        loader._base_checkpoint_key(k): torch.randn(
            t.shape, generator=gen, dtype=t.dtype
        )
        * 0.05
        for k, t in model.state_dict().items()
    }


def _save_shards(path, weights):
    path.mkdir()
    index = {}
    for i in range(2):
        name = f"model-{i}.safetensors"
        keys = list(weights)[i::2]
        save_file({k: weights[k] for k in keys}, str(path / name))
        index.update(dict.fromkeys(keys, name))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )


def test_nvfp4_gate_up_scale_alignment():
    """An expert's 64-row gate/up permutation must move its tiled scales too."""
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_packed import (
        _decode_dense,
        _repack,
    )

    gen = torch.Generator().manual_seed(43)
    q = torch.randint(256, (2, 512, 64), dtype=torch.uint8, generator=gen)
    sf = torch.randint(1, 120, (2, 512, 8), dtype=torch.uint8, generator=gen)
    packed, tiled = _repack(q, sf.view(torch.float8_e4m3fn), gate_up=True)
    # Independently index the 128 x 4 scale tiles for every logical row.
    row = torch.arange(512)[:, None]
    col = torch.arange(8)
    offset = (
        ((row // 128) * 2 + col // 4) * 512
        + (row % 32) * 16
        + (row % 128 // 32) * 4
        + col % 4
    )
    order = (1 - row[:, 0] // 64 % 2) * 256 + row[:, 0] // 128 * 64 + row[:, 0] % 64
    gold = q[:, order]
    assert torch.equal(packed & 15, gold >> 4)
    assert torch.equal(packed >> 4, gold & 15)
    expected = sf.flatten(1)[:, offset]
    assert torch.equal(tiled.reshape(2, -1)[:, offset], expected[:, order])

    dest = torch.empty(512, 128, dtype=torch.bfloat16)
    _decode_dense(dest, torch.full_like(q[0], 0xA3), sf[0], torch.tensor(0.5))
    scale = expected[0].view(torch.float8_e4m3fn).float().repeat_interleave(8, dim=1)
    assert torch.equal(dest[:, ::2], (-scale * 0.5).bfloat16())
    assert torch.equal(dest[:, 1::2], (scale * 0.75).bfloat16())


def test_base_meta_contract():
    with torch.device("meta"):
        model = Magi2BaseDiT(Magi2BaseConfig())
    state = model.state_dict()
    assert len(state) == 856
    assert sum(t.nbytes for t in state.values()) == 965086119424
    assert state["blocks.2.attention.linear_qkv.weight"].shape == (10240, 6144)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("parallel", [False, True])
def test_base_sharded_load(tmp_path, rank, parallel, monkeypatch):
    if parallel and not hasattr(os, "preadv"):
        pytest.skip("CPU parallel load requires preadv")
    monkeypatch.setenv("SGLANG_MAGI2_CPU_PARALLEL_LOAD", str(int(parallel)))
    # Exercise multiple chunks even with the tiny experts.
    monkeypatch.setattr(loader, "_BASE_READ_CHUNK_BYTES", 1024)
    cfg = _tiny()
    w = _weights(cfg)
    _save_shards(tmp_path / "base", w)
    with (
        patch.object(
            loader, "_load_cpu_read_plan", wraps=loader._load_cpu_read_plan
        ) as cpu_read,
        patch.object(torch.distributed, "get_world_size", return_value=2),
        patch.object(torch.distributed, "get_rank", return_value=rank),
    ):
        model = loader.load_magi2_base_dit(
            component_path=str(tmp_path),
            config=cfg,
            ep_group=object(),
            device=torch.device("cpu"),
        )
    assert cpu_read.called == parallel
    m = model.blocks[1].mlp.moe_mlp
    rows = slice(rank * 4, (rank + 1) * 4)
    key = "block.layers.1.mlp.moe_mlp."
    pair = w[key + "W_gate_up"][rows]
    assert torch.equal(m.experts.w13_weight[:, ::2], pair[:, :32])
    assert torch.equal(m.experts.w13_weight[:, 1::2], pair[:, 32:])
    assert torch.equal(m.experts.w2, w[key + "W_down"][rows])
    assert torch.equal(m.router.gate, w[key + "router.weight"][rows])
    assert torch.equal(m.router.expert_bias, w[key + "router.expert_bias"][rows])


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] not in (9, 10),
    reason="FA3/FA4 and CUDA fused experts",
)
@torch.inference_mode()
def test_packed_gpu_forward(tmp_path, srt_runtime):
    """Exercise real GQA, mixed modalities, 512-wide heads, and top-8 in one pass."""
    cfg = _tiny()
    arch = cfg.arch_config
    arch.head_dim = 128
    arch.split_merge_intermediate_size = 1024
    arch.moe_num_experts = 16
    arch.moe_top_k = 8
    arch.moe_expert_intermediate_size = 256
    save_file(_weights(cfg), str(tmp_path / "model.safetensors"))
    model = loader.load_magi2_base_dit(
        component_path=str(tmp_path), config=cfg, device=torch.device("cuda")
    )
    packed = loader.load_magi2_base_dit(
        component_path=str(tmp_path),
        config=cfg,
        device=torch.device("cpu"),
        pack_experts=True,
    )
    assert not any("w13_weight" == n.rsplit(".")[-1] for n in packed.state_dict())
    packed = packed.blocks[1].mlp.moe_mlp.experts.cuda()
    for head in range(packed.num_heads):
        plain = model.blocks[1].mlp.moe_mlp.experts.head_weights(head)
        for got, ref in zip(packed.head_weights(head), plain):
            assert torch.equal(got, ref)
    ids = torch.tensor([0, 0, 1, 2, 1, 0, 2, 2], device="cuda")
    coords = torch.ones(8, 10, device="cuda")
    coords[:, 0] = torch.arange(8, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(8, 8, device="cuda", generator=gen)
    text = torch.randn(3, 12, device="cuda", generator=gen)
    time = torch.randn(8, 8, device="cuda", generator=gen)
    out = model(x, text, coords, ids, time, 6)
    assert out.shape == (8, 8) and out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert not out[ids == 2].count_nonzero()
    assert not out[ids == 0, 4:].count_nonzero()
    for tag in (0, 1):
        assert out[ids == tag].count_nonzero()
    experts = model.blocks[1].mlp.moe_mlp.experts
    for quality, method in (("lossless", "_unfused"), ("high", "_run_heads")):
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(quality=quality), extra={}
        )
        with (
            set_forward_context(0, None, forward_batch=batch, quality=quality),
            patch.object(experts, method, wraps=getattr(experts, method)) as kernel,
        ):
            result = model(x, text, coords, ids, time, 6)
            kernel.assert_called_once()
        tol = 0 if (quality == "lossless" and torch.version.cuda is not None) else 1e-2
        torch.testing.assert_close(result, out, rtol=tol, atol=tol)
    text[1:].fill_(1000)
    time[6:].fill_(-100)
    torch.testing.assert_close(
        out, model(x, text, coords, ids, time, 6), rtol=0, atol=0
    )


@pytest.mark.parametrize("issue", ["missing", "unexpected", "shape", "dtype"])
def test_bad_checkpoint_fails_on_meta(tmp_path, issue):
    cfg = _tiny()
    w = _weights(cfg)
    name = "block.layers.1.mlp.moe_mlp.router.expert_bias"
    if issue == "missing":
        del w[name]
    elif issue == "unexpected":
        w[name + "_ema"] = w[name].clone()
    elif issue == "shape":
        w[name] = w[name][:-1]
    else:
        w[name] = w[name].bfloat16()
    save_file(w, str(tmp_path / "model.safetensors"))
    with (
        patch.object(
            Magi2BaseDiT, "to_empty", side_effect=AssertionError("allocated early")
        ),
        pytest.raises(
            ValueError,
            match=issue if issue in ("missing", "unexpected") else "expert_bias",
        ),
    ):
        loader.load_magi2_base_dit(
            component_path=str(tmp_path),
            config=cfg,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize(
    "value",
    [
        "{}",
        [{}],
        ["x"],
        [{"image_path": "a", "audio_path": "b"}],
        [{"image_path": 1}],
        [{"not_media": "x"}],
    ],
)
def test_invalid_group(value):
    with pytest.raises(ValueError):
        media.parse_groups(value)


def test_group_order_and_limits(tmp_path, monkeypatch):
    paths = [tmp_path / f for f in ("a.png", "v.mp4", "s.wav")]
    for path in paths:
        path.touch()
    picture, video, sound = map(str, paths)
    monkeypatch.setattr(media, "video_has_audio", lambda p: False)
    monkeypatch.setattr(media, "media_seconds", lambda p: 3.0)
    pair = {"video_path": video, "audio_path": video}
    source = [
        pair,
        {"image_path": picture},
        {"audio_path": sound},
        {"video_path": video, "audio_path": sound},
    ]
    groups = media.parse_groups(source)
    assert media.split_groups(groups) == ([picture], [video] * 2, [sound] * 2, [-1, 1])
    assert "audio_path" in pair
    monkeypatch.setattr(media, "video_has_audio", lambda p: True)
    assert media.parse_groups([pair]) == [pair]
    with pytest.raises(ValueError, match="at most 50"):
        media.parse_groups([{"image_path": picture}] * 51)
    monkeypatch.setattr(media, "media_seconds", lambda p: 1.0)
    with pytest.raises(ValueError, match="2-30"):
        media.parse_groups([{"audio_path": sound}])
    monkeypatch.setattr(media, "media_seconds", lambda p: 25.0)
    with pytest.raises(ValueError, match="60 s"):
        media.parse_groups([pair] * 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("heads", [(4, 4), (2, 3, 3), (1, 2, 3, 2)])
@pytest.mark.parametrize("own", [False, True])
def test_unmerge_groups(heads, own):
    from sglang.kernels.ops.diffusion.rope.magi2_unmerge_gate_triton import (
        magi2_unmerge_perm_head_gate_from_sdma,
    )

    x = torch.randn(4, 113, 8, 128, device="cuda", dtype=torch.bfloat16)
    gate = torch.rand(113, 32, device="cuda")
    perm = torch.randperm(113, device="cuda")
    expected = x.transpose(0, 1).reshape(113, 32, 128)[perm].float()
    expected = (expected * gate[..., None]).bfloat16().flatten(1)
    groups = x.split(heads, dim=2)
    local = None
    if own:
        local = [g[1].clone() for g in groups]
        x[1].fill_(float("nan"))
    actual = magi2_unmerge_perm_head_gate_from_sdma(
        groups, gate, perm, own_groups=local, local_rank=1 if own else -1
    )
    assert torch.equal(actual, expected)


def test_video_frame_grid_and_audio_alignment(monkeypatch):
    monkeypatch.setattr(media, "video_size", lambda path: (64, 32))
    data = np.arange(6 * 32 * 64 * 3, dtype=np.uint8).tobytes()
    run = Mock(return_value=SimpleNamespace(stdout=data))
    monkeypatch.setattr(media.subprocess, "run", run)
    frames = media.prepare_reference_video("a.mp4")
    assert frames.shape == (9, 32, 64, 3)
    assert np.all(frames[6:] == frames[5])
    assert "fps=12.5:start_time=0" in " ".join(run.call_args.args[0])
    run.return_value.stdout = np.ones((2048, 2), dtype="<f4").tobytes()
    wave = media.load_reference_audio("a.mp4", own_track=True)
    assert wave.shape == (2, 2048)
    assert "aresample=async=1:first_pts=0" in run.call_args.args[0]
    assert np.allclose(wave, 10 ** (-31 / 20))


def test_joint_prompt(monkeypatch):
    monkeypatch.setattr(media, "load_image", lambda path: path)
    monkeypatch.setattr(
        encoding, "_qwen_video_frames", lambda *_: (["frame"], "metadata")
    )
    groups = [
        {"image_path": "a"},
        {"video_path": "v", "audio_path": "v"},
        {"audio_path": "b"},
    ]
    processor = Mock()
    tokens = {"User Prompt:": [6, 7, 8], "\n": [9], "water!  ": [10, 11, 12]}
    processor.tokenizer.encode.side_effect = lambda text, **kwargs: tokens[text]
    processor.tokenizer.convert_tokens_to_ids.return_value = 13
    # The template merges the newline with the prompt and drops trailing spaces.
    processor.apply_chat_template.return_value = {
        "input_ids": torch.tensor([[1, 2, 6, 7, 8, 99, 13, 9]]),
        "attention_mask": torch.ones(1, 8),
        "mm_token_type_ids": torch.tensor([[1, 2, 0, 0, 0, 0, 0, 0]]),
    }
    inputs, start = encoding._prompt_inputs(processor, "water!  ", groups)
    assert start == 6
    assert inputs["input_ids"].tolist() == [[1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 9]]
    assert inputs["mm_token_type_ids"].tolist() == [[1, 2] + [0] * 9]
    content = processor.apply_chat_template.call_args.args[0][0]["content"]
    assert [part["text"] for part in content[1:-1:3]] == [
        "ref_1 / figure_1: ",
        "ref_2 / video_1: ",
        "ref_3 / audio_1: ",
    ]
    assert content[8]["text"] == "[\u97f3\u9891\u7d20\u6750]"


def test_qwen_cache_uses_processed_references(monkeypatch):
    inputs = {"input_ids": torch.ones(1, 3), "pixel_values": torch.ones(1)}
    monkeypatch.setattr(encoding, "_prompt_inputs", lambda *_: (inputs, 1))
    encoder = torch.nn.Module().eval()
    encoder.forward = Mock(side_effect=lambda **kw: kw["pixel_values"].expand(1, 3, 4))
    stage = encoding.Magi2BaseTextEncodingStage(encoder, None)
    acquire = Mock(wraps=stage.use_declared_component)
    monkeypatch.setattr(stage, "use_declared_component", acquire)
    device = torch.device("cpu")
    cache = ConditioningCache(1024)
    with cache.scope():
        stage._encode("prompt", device).zero_()
        assert stage._encode("prompt", device).eq(1).all()
        assert acquire.call_count == 1
        inputs["pixel_values"].fill_(2)
        assert stage._encode("prompt", device).eq(2).all()
    assert acquire.call_count == encoder.forward.call_count == 2
    assert cache.bytes == 2 * 2 * 4 * 2


@pytest.mark.parametrize("n", [1, 678144, 1356288])
def test_gfx950_workspace_chunks(n):
    from sglang.kernels.ops.diffusion.gemm import magi2_moe_workspace as moe

    # At top-8 routing the 30s workload fits one FP8 chunk, but needs
    # multiple A8W4 chunks under its smaller scratch budget.
    fp8 = moe._chunk_size("fp8", n, 8)
    a8w4 = moe._chunk_size("a8w4", n, 8)
    assert 0 < a8w4 <= fp8 <= n
    assert fp8 * 8 * moe._FP8_BYTES_PER_SLOT <= moe._HIP_GFX950_WORKSPACE_MAX_BYTES
    if n == 678144:
        assert a8w4 < fp8 == n
    with pytest.raises(ValueError, match="exceeds chunk budget"):
        moe._hip_gfx950_chunk_tokens(n, 8, moe._FP8_BYTES_PER_SLOT, max_bytes=1024)


def test_moe_scratch_shrinks_after_long_request():
    from sglang.kernels.ops.diffusion.gemm.magi2_moe_workspace import _hip_scratch

    workspace = {}

    def allocate(n, cap=None):
        return _hip_scratch(
            workspace,
            "buf",
            (n,),
            torch.bfloat16,
            torch.device("cpu"),
            max_storage_bytes=cap,
        ).untyped_storage()

    big = allocate(4096)
    assert allocate(256).data_ptr() == big.data_ptr()
    small = allocate(256, 4096)
    assert small.nbytes() == 512 and small.data_ptr() != big.data_ptr()


def test_asym_cache_request_boundaries():
    from sglang.multimodal_gen.runtime.cache.magi2_cache import (
        _Magi2AsymCacheController,
    )

    cache = _Magi2AsymCacheController(num_steps=3, steps_computation_policy="static")
    for mask in ([1, 0, 1], [1] * 12 + [0] * 4, [1, 1, 1]):
        cache.reset(num_inference_steps=len(mask), steps_computation_mask=mask)
        assert not cache._kv_by_block
        captures = [cache.should_capture_kv_on_step(i) for i in range(len(mask))]
        assert captures == [not step for step in mask[1:]] + [False]
        cache._kv_by_block[0] = (torch.zeros(1), torch.zeros(1))
        assert cache.is_past_last_cache_step(len(mask) - 1)


@pytest.mark.parametrize(
    "status, message", [(-1, "timed out"), (-2, "negative completion")]
)
def test_sdma_failure_disables_reuse(status, message):
    from sglang.multimodal_gen.runtime.distributed.device_communicators import sdma_a2a

    state = sdma_a2a.SdmaA2AState()
    state.lib = Mock()
    state.lib.sd_wait_timeout.return_value = status
    with pytest.raises(sdma_a2a.IpcPeerTimeoutError, match=message):
        state._wait_signal(1, timeout_ms=5)
    assert state.failed


def test_modality_extrapolation_resets_on_shape_and_request_changes():
    from sglang.multimodal_gen.runtime.cache.magi2_cache import _ModalitySliceCalibrator

    tracker = _ModalitySliceCalibrator("time_o1", num_steps=5, schedule_shift=1.0)
    for step, value in enumerate((99.0, 2.0, 4.0)):
        tracker.update(torch.tensor([value]), step)
    torch.testing.assert_close(
        tracker.approximate(torch.float32, 3), torch.tensor([6.0])
    )
    tracker.update(torch.ones(2), 3)
    assert torch.equal(tracker.approximate(torch.float32, 4), torch.ones(2))
    tracker.reset(num_steps=2)
    assert not tracker._snaps
    tracker.update(torch.zeros(2), 0)
    assert torch.equal(tracker.approximate(torch.float32, 1), torch.zeros(2))


def test_sol_protects_anchor_boundaries_and_partial_audio_block():
    """Image anchors and audio must stay dense together, including a padded tail."""
    from sglang.multimodal_gen.runtime.layers.attention.backends.magi2_sol_attn import (
        build_magi2_sol_exact_block_mask,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        MAGI2_MODALITY_AUDIO,
        MAGI2_MODALITY_VIDEO,
    )

    modality = torch.full((300,), MAGI2_MODALITY_VIDEO)
    modality[-1] = MAGI2_MODALITY_AUDIO
    mask = build_magi2_sol_exact_block_mask(
        300, modality_valid=modality, force_dense_video_ranges=((0, 64), (191, 193))
    )
    assert mask.tolist() == [True, False, True, True, True]


def test_stage1_parallel_assignment_balances_videos_images_and_audio(monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
        base_references,
    )

    monkeypatch.setattr(media, "media_seconds", lambda p: 10.0)
    work_items = [
        ("first_frame", [-1], None),
        ("ref_image", [0], "i0.jpg"),
        ("ref_image", [1], "i1.jpg"),
        ("ref_image", [2], "i2.jpg"),
        ("ref_image", [3], "i3.jpg"),
        ("ref_video", [0], "v0.mp4"),
        ("ref_video", [1], "v1.mp4"),
    ]
    assignments, audio_owner = base_references._assign_parallel_work(
        work_items,
        world=4,
        has_audio_misses=True,
        audio_capable_ranks=(0, 1, 2, 3),
    )
    # first_frame must stay on rank 0.
    assert 0 in assignments[0]
    # The two heavy videos must land on distinct ranks with no extra images piled on.
    vid_ranks = [
        r for r, idxs in enumerate(assignments) if any(i in (5, 6) for i in idxs)
    ]
    assert len(vid_ranks) == 2
    assert all(len(assignments[r]) == 1 for r in vid_ranks)
    # Audio must land on a non-video rank so EAR-VAE overlaps with Wan2.2 video VAE.
    assert audio_owner not in vid_ranks
    # Every work item is assigned exactly once.
    flat = [i for idxs in assignments for i in idxs]
    assert sorted(flat) == list(range(len(work_items)))


def test_file_content_digest_tracks_file_changes(tmp_path):
    p = tmp_path / "ref.bin"
    p.write_bytes(b"version-1")
    d1 = media.file_content_digest(p)
    assert media.file_content_digest(p) == d1
    p.write_bytes(b"version-2-longer")
    d2 = media.file_content_digest(p)
    assert d2 != d1


def test_vision_feature_cache_lru_pin_and_epoch_invalidation():
    from sglang.multimodal_gen.runtime.cache.conditioning import (
        invalidate_conditioning_caches,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
        base_vision_cache as vc,
    )

    # Each entry: 4*8*2=64B feature + 3*8=24B grid = 88B; budget fits 2 entries.
    cache = vc.Magi2VisionFeatureCache(max_bytes=200)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
    f1 = torch.ones(4, 8, dtype=torch.bfloat16)
    f2 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
    f3 = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
    cache.put(("k1",), f1, grid)
    cache.put(("k2",), f2, grid)
    # Pin k1 so inserting k3 must evict k2 instead of k1.
    with cache.pin_keys([("k1",)]):
        cache.put(("k3",), f3, grid)
    assert cache.get(("k1",)) is not None
    assert cache.get(("k2",)) is None
    assert cache.get(("k3",)) is not None
    invalidate_conditioning_caches()
    cache.sync_epoch()
    assert len(cache) == 0


def test_embed_text_tokens_only_matches_full_embedding():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
        base_vision_cache as vc,
    )

    emb = torch.nn.Embedding(32, 8)
    model = SimpleNamespace(get_input_embeddings=lambda: emb)
    ids = torch.tensor([[1, 2, 9, 9, 9, 3, 10, 10, 4]])
    media_pos = torch.tensor([2, 3, 4, 6, 7], dtype=torch.long)
    full = emb(ids)
    partial = vc.embed_text_tokens_only(model, ids, media_pos)
    text_pos = torch.tensor([0, 1, 5, 8], dtype=torch.long)
    assert torch.equal(partial[:, text_pos], full[:, text_pos])


def test_magi2_base_http_remote_reference_groups_and_strict_fields(tmp_path):
    """Remote HTTP clients must pass reference_groups via data:/upload:// without shared storage,
    while disallowed local paths and undeclared fields like num_outputs fail with 400."""
    import asyncio
    import base64
    import io
    from contextlib import ExitStack
    from pathlib import Path
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
    from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.srt.multimodal.media_io import configure_media_url_security

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(12, 34, 56)).save(buf, format="PNG")
    png = buf.getvalue()
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode()
    secret_local = tmp_path / "secret.png"
    secret_local.write_bytes(png)

    configure_media_url_security(allow_local_files=False)
    app = FastAPI()
    app.include_router(video_api.router)
    args = SimpleNamespace(
        model_path="synthetic",
        served_model_name="sand-ai/MAGI-2",
        output_path=None,
        input_save_path=None,
        disagg_mode=False,
        stage_deployment=None,
        pipeline_config=Mock(),
    )

    def build_params(**kwargs):
        allowed = {
            f.name
            for f in Magi2BaseSamplingParams.__dataclass_fields__.values()
            if f.init
        }
        return Magi2BaseSamplingParams(
            **{k: v for k, v in kwargs.items() if k in allowed}
        )

    def prepare(**kwargs):
        return Req(sampling_params=kwargs["sampling_params"])

    try:
        with ExitStack() as stack:
            for target, kw in (
                (
                    "resolve_sampling_params_cls",
                    {"return_value": Magi2BaseSamplingParams},
                ),
                ("get_global_server_args", {"return_value": args}),
                ("generate_request_id", {"return_value": "magi2-job"}),
                ("maybe_enhance_prompt", {"new": AsyncMock(return_value="test")}),
                ("prepare_request", {"side_effect": prepare}),
                ("_video_job_from_sampling", {"return_value": {"id": "magi2-job"}}),
                ("VIDEO_STORE", {"new": AsyncMock()}),
                ("VIDEO_PROGRESS", {}),
                ("_start_video_job", {}),
            ):
                stack.enter_context(patch.object(video_api, target, **kw))
            handoff = stack.enter_context(
                patch.object(video_api, "_dispatch_job_async", new=Mock())
            )
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
                    return_value=args,
                )
            )
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.SamplingParams.from_user_sampling_params_args",
                    side_effect=build_params,
                )
            )
            client = stack.enter_context(TestClient(app))

            # 1. Multipart upload:// + inline data: URI works with allow_local_files=False.
            refs = [
                {"image_path": "upload://actor.png"},
                {"image_path": "upload://extra_ref"},
                {"image_path": data_uri},
            ]
            ok = client.post(
                "/v1/videos",
                data={"prompt": "test", "reference_groups": json.dumps(refs)},
                files=[
                    ("media_files", ("actor.png", png, "image/png")),
                    ("extra_ref", ("extra.png", png, "image/png")),
                ],
            )
            assert ok.status_code == 200, ok.text
            batch = handoff.call_args.args[1]
            localized_paths = [Path(g["image_path"]) for g in batch.reference_groups]
            try:
                assert len(localized_paths) == 3
                for p in localized_paths:
                    assert p.is_file()
                    assert p.read_bytes() == png
                assert len(media.parse_groups(batch.reference_groups)) == 3
            finally:
                asyncio.run(handoff.call_args.kwargs["resources"].aclose())
            assert all(not p.exists() for p in localized_paths)

            # 2. Disallowed local path rejected both as JSON list and JSON string.
            for bad_refs in (
                [{"image_path": str(secret_local)}],
                json.dumps([{"image_path": str(secret_local)}]),
            ):
                bad = client.post(
                    "/v1/videos",
                    json={"prompt": "test", "reference_groups": bad_refs},
                )
                assert bad.status_code == 400, bad.text

            # 3. Undeclared num_outputs=2 rejected with 400 (JSON & multipart).
            for req_kw in (
                {"json": {"prompt": "test", "num_outputs": 2}},
                {"files": {"prompt": (None, "test"), "num_outputs": (None, "2")}},
            ):
                bad = client.post("/v1/videos", **req_kw)
                assert bad.status_code == 400, bad.text
                assert "num_outputs" in bad.text
    finally:
        configure_media_url_security()


def test_magi2_base_multi_output_expansion_over_http():
    """n / num_outputs_per_prompt > 1 expands into per-seed B=1 requests sharing localized media."""
    import asyncio
    import base64
    import io
    from contextlib import ExitStack
    from pathlib import Path
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
    from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.srt.multimodal.media_io import configure_media_url_security

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(90, 80, 70)).save(buf, format="PNG")
    png = buf.getvalue()
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode()

    configure_media_url_security(allow_local_files=False)
    app = FastAPI()
    app.include_router(video_api.router)
    args = SimpleNamespace(
        model_path="synthetic",
        served_model_name="sand-ai/MAGI-2",
        output_path=None,
        input_save_path=None,
        disagg_mode=False,
        stage_deployment=None,
        pipeline_config=Mock(),
    )

    def build_params(**kwargs):
        allowed = {
            f.name
            for f in Magi2BaseSamplingParams.__dataclass_fields__.values()
            if f.init
        }
        return Magi2BaseSamplingParams(
            **{k: v for k, v in kwargs.items() if k in allowed}
        )

    def prepare(**kwargs):
        return Req(sampling_params=kwargs["sampling_params"])

    try:
        with ExitStack() as stack:
            for target, kw in (
                (
                    "resolve_sampling_params_cls",
                    {"return_value": Magi2BaseSamplingParams},
                ),
                ("get_global_server_args", {"return_value": args}),
                ("generate_request_id", {"return_value": "magi2-multi"}),
                ("maybe_enhance_prompt", {"new": AsyncMock(return_value="test")}),
                ("prepare_request", {"side_effect": prepare}),
                ("_video_job_from_sampling", {"return_value": {"id": "magi2-multi"}}),
                ("VIDEO_STORE", {"new": AsyncMock()}),
                ("VIDEO_PROGRESS", {}),
                ("_start_video_job", {}),
            ):
                stack.enter_context(patch.object(video_api, target, **kw))
            handoff = stack.enter_context(
                patch.object(video_api, "_dispatch_job_async", new=Mock())
            )
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
                    return_value=args,
                )
            )
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.SamplingParams.from_user_sampling_params_args",
                    side_effect=build_params,
                )
            )
            client = stack.enter_context(TestClient(app))

            # Scalar seed with n=2 expands into sequential seeds [42, 43].
            resp = client.post(
                "/v1/videos",
                json={
                    "prompt": "test",
                    "n": 2,
                    "seed": 42,
                    "reference_groups": [{"image_path": data_uri}],
                },
            )
            assert resp.status_code == 200, resp.text
            expanded = handoff.call_args.kwargs["scheduler_batches"]
            assert len(expanded) == 2
            assert [r.seed for r in expanded] == [42, 43]
            assert [r.num_outputs_per_prompt for r in expanded] == [1, 1]
            assert [r.request_id for r in expanded] == [
                "magi2-multi:0",
                "magi2-multi:1",
            ]
            assert expanded[0].output_file_name != expanded[1].output_file_name
            shared_ref = Path(expanded[0].reference_groups[0]["image_path"])
            assert shared_ref == Path(expanded[1].reference_groups[0]["image_path"])
            try:
                assert shared_ref.is_file() and shared_ref.read_bytes() == png
            finally:
                asyncio.run(handoff.call_args.kwargs["resources"].aclose())
            assert not shared_ref.exists()

            # Explicit seed list with num_outputs_per_prompt=2 preserves exact seeds.
            resp2 = client.post(
                "/v1/videos",
                json={"prompt": "test", "num_outputs_per_prompt": 2, "seed": [7, 99]},
            )
            assert resp2.status_code == 200, resp2.text
            expanded2 = handoff.call_args.kwargs["scheduler_batches"]
            assert [r.seed for r in expanded2] == [7, 99]
            asyncio.run(handoff.call_args.kwargs["resources"].aclose())

            # Mismatched seed list length fails fast with HTTP 400.
            bad = client.post(
                "/v1/videos",
                json={"prompt": "test", "n": 2, "seed": [1, 2, 3]},
            )
            assert bad.status_code == 400, bad.text
    finally:
        configure_media_url_security()


def _tiny_qwen35_config(num_layers: int = 4):
    from transformers import Qwen3_5Config

    return Qwen3_5Config(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_value_head_dim": 8,
            "vocab_size": 128,
            "layer_types": [
                "linear_attention" if i % 4 != 3 else "full_attention"
                for i in range(num_layers)
            ],
            "attn_output_gate": True,
            "attention_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 0],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
        },
        image_token_id=10,
        video_token_id=11,
    )


def test_qwen_tp_size_resolution_and_encoder_parallel_gate():
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.models.encoders.magi2_qwen_tp import (
        _WARNED_UNSUPPORTED_TP_WORLDS,
        is_qwen_tp_enabled,
        resolve_qwen_tp_size,
    )

    assert resolve_qwen_tp_size(1) == 1
    assert resolve_qwen_tp_size(2) == 2
    assert resolve_qwen_tp_size(4) == 4
    assert resolve_qwen_tp_size(8) == 8
    assert resolve_qwen_tp_size(6) == 2
    assert resolve_qwen_tp_size(3) == 1

    _WARNED_UNSUPPORTED_TP_WORLDS.clear()
    for policy in ("auto", "dp", "replicate"):
        assert not is_qwen_tp_enabled(SimpleNamespace(world_size=4), policy)
    assert is_qwen_tp_enabled(SimpleNamespace(world_size=2), "fold")
    assert is_qwen_tp_enabled(SimpleNamespace(world_size=4), "fold")
    assert is_qwen_tp_enabled(SimpleNamespace(world_size=8), "fold")
    assert not is_qwen_tp_enabled(SimpleNamespace(world_size=3), "fold")
    assert not is_qwen_tp_enabled(SimpleNamespace(world_size=1), "fold")


@pytest.mark.parametrize("tp_size", [2, 4])
def test_qwen_tp_sharding_and_sliced_load_match_single_gpu(tmp_path, tp_size):
    import copy
    import json
    import threading

    from safetensors.torch import save_file
    from transformers import Qwen3_5Model

    from sglang.multimodal_gen.runtime.models.encoders.magi2_qwen_tp import (
        load_qwen_tp_sharded_model,
        shard_qwen_text_layers,
    )

    torch.manual_seed(0)
    cfg = _tiny_qwen35_config(num_layers=6)
    cfg.text_config._attn_implementation = "sdpa"
    full = Qwen3_5Model(cfg).to(torch.float32).eval().requires_grad_(False)

    # Save checkpoint and verify sliced safetensors loader matches in-place sharding.
    cfg.save_pretrained(tmp_path)
    sd = {f"model.{k}": v.contiguous() for k, v in full.state_dict().items()}
    shard_path = tmp_path / "model-00001-of-00001.safetensors"
    save_file(sd, str(shard_path))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_path.name for k in sd}})
    )

    ref_4l = copy.deepcopy(full)
    ref_4l.language_model.layers = ref_4l.language_model.layers[:4]
    ref_4l.language_model.norm = torch.nn.Identity()

    input_ids = torch.randint(0, 100, (1, 12), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        embeds = ref_4l.language_model.embed_tokens(input_ids)
        ref_out = ref_4l.language_model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

    barrier = threading.Barrier(tp_size)
    bufs: list[torch.Tensor | None] = [None] * tp_size
    outs: list[torch.Tensor | None] = [None] * tp_size

    def _run_rank(rank: int) -> None:
        def _all_reduce(x: torch.Tensor) -> torch.Tensor:
            bufs[rank] = x.clone()
            barrier.wait()
            total = sum(b for b in bufs if b is not None)
            barrier.wait()
            return total

        loaded = load_qwen_tp_sharded_model(
            tmp_path,
            tp_rank=rank,
            tp_size=tp_size,
            all_reduce_fn=_all_reduce,
            dtype=torch.float32,
            fp32_all_reduce=True,
            used_layers=4,
        )
        # Verify sliced safetensors weights are bit-identical to in-place sharding.
        ref_sharded = copy.deepcopy(ref_4l)
        shard_qwen_text_layers(
            ref_sharded, tp_rank=rank, tp_size=tp_size, all_reduce_fn=lambda x: x
        )
        ref_sd = ref_sharded.state_dict()
        for key, val in loaded.state_dict().items():
            assert torch.equal(val, ref_sd[key]), f"rank={rank} key={key}"

        with torch.no_grad():
            outs[rank] = loaded.language_model(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20.0)
        assert not t.is_alive()

    for r in range(tp_size):
        assert outs[r] is not None
        assert torch.allclose(outs[r], ref_out, atol=1e-4, rtol=1e-4)


def test_qwen_tp_stage_forward_cache_and_error_sync(monkeypatch):
    import threading
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningCache
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
        _Magi2BaseTextEncoder,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
        base_encoding as encoding,
    )

    world = 4
    barrier = threading.Barrier(world)
    shared: dict[str, object] = {}
    tls = threading.local()
    lm_calls = [0] * world

    class _FakeGroup:
        def __init__(self, r: int):
            self.rank_in_group = r
            self.world_size = world
            self.cpu_group = None
            self.device_group = None

        def broadcast_tensor_dict(self, data=None, src: int = 0):
            if self.rank_in_group == src:
                shared["msg"] = data
            barrier.wait()
            msg = shared["msg"]
            barrier.wait()
            return msg

    class _FakeTPEncoder(_Magi2BaseTextEncoder):
        def __init__(self, rank: int):
            torch.nn.Module.__init__(self)
            self.tp_rank = rank
            self.tp_size = world
            self.vision_peer = None
            self._visual_offloaded = False
            self._visual_cpu_params = []
            self._visual_cpu_buffers = []
            emb = torch.nn.Embedding(32, 8)
            torch.nn.init.ones_(emb.weight)
            self.model = SimpleNamespace(
                visual=None,
                get_input_embeddings=lambda: emb,
            )

        def forward(self, input_ids=None, attention_mask=None, **inputs):
            lm_calls[self.tp_rank] += 1
            hidden = inputs["inputs_embeds"]
            return hidden * 2.0

    monkeypatch.setattr(encoding, "get_tp_sp_group", lambda: tls.group)
    monkeypatch.setattr(encoding, "get_local_torch_device", lambda: torch.device("cpu"))

    def _fake_prompt_inputs(_tok, prompt, _groups=(), **_kw):
        if prompt == "BAD":
            raise ValueError("bad prompt")
        return (
            {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
            },
            1,
        )

    monkeypatch.setattr(encoding, "_prompt_inputs", _fake_prompt_inputs)

    cache = ConditioningCache(8 * 1024 * 1024)
    stages = [
        encoding.Magi2BaseTextEncodingStage(_FakeTPEncoder(r).eval(), tokenizer=None)
        for r in range(world)
    ]
    for st in stages:
        st._vision_capable_ranks = ()

    def _run_batch(prompt: str):
        results: list[object] = [None] * world
        errors: list[BaseException | None] = [None] * world

        def _worker(r: int):
            tls.group = _FakeGroup(r)
            req = SimpleNamespace(prompt=prompt, extra={}, sampling_params=None)
            try:
                with cache.scope():
                    results[r] = stages[r].forward(req, server_args=SimpleNamespace())
            except BaseException as exc:  # noqa: BLE001
                errors[r] = exc

        ts = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
            assert not t.is_alive()
        return results, errors

    # 1) Cold miss runs TP LM across all 4 ranks.
    res1, err1 = _run_batch("hello")
    assert all(e is None for e in err1)
    assert lm_calls == [1, 1, 1, 1]
    for r in range(world):
        assert res1[r].prompt_embeds[0].shape == (3, 8)
        assert torch.allclose(res1[r].prompt_embeds[0].float(), torch.full((3, 8), 2.0))

    # 2) Exact repeat hits CondCache on rank 0 without invoking TP LM.
    res2, err2 = _run_batch("hello")
    assert all(e is None for e in err2)
    assert lm_calls == [1, 1, 1, 1]
    for r in range(world):
        assert torch.equal(res2[r].prompt_embeds[0], res1[0].prompt_embeds[0])

    # 3) Rank-0 error propagates cleanly to all peers without hanging.
    _, err3 = _run_batch("BAD")
    assert isinstance(err3[0], ValueError)
    assert all(isinstance(err3[r], RuntimeError) for r in range(1, world))


def test_quantized_tier_requires_high_quality(monkeypatch):
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )
    from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams

    config = Magi2BasePipelineConfig()

    def check(**kwargs):
        Magi2BaseSamplingParams(**kwargs)._validate_with_pipeline_config(config)

    monkeypatch.delenv("SGLANG_MAGI2_BASE_TIER", raising=False)
    check()
    monkeypatch.setenv("SGLANG_MAGI2_BASE_TIER", "fp8_experts_sm90")
    for kwargs in ({}, {"quality": "exact"}):
        with pytest.raises(ValueError, match="quality='high'"):
            check(**kwargs)
    check(quality="high")

    warmup = Magi2BaseSamplingParams()
    req = SimpleNamespace(
        fps=25, num_frames=50, reference_groups=None, sampling_params=warmup
    )
    warmup.prepare_synthetic_warmup_request_for_queue(
        req, SimpleNamespace(warmup_num_frames=None)
    )
    warmup._validate_with_pipeline_config(config)


@pytest.mark.parametrize("grow", ["recv", "send"])
def test_sdma_fault_is_not_hidden_by_buffer_growth(monkeypatch, grow):
    from sglang.multimodal_gen.runtime.distributed.device_communicators import sdma_a2a

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    state = sdma_a2a.SdmaA2AState()
    state.inited = True
    state.armed = [False] * sdma_a2a._RING
    state.fault_flag = torch.ones(1, dtype=torch.int32)
    state._send_scratch = torch.empty(8, dtype=torch.uint8)
    with pytest.raises(sdma_a2a.SdmaTransferError, match="peer wait timed out"):
        if grow == "recv":
            state._reserve(state.capacity + 64)
        else:
            state._ensure_send_scratch(64, torch.device("cpu"))


def test_public_repo_ids_resolve_to_their_pipelines():
    from sglang.multimodal_gen.registry import get_non_diffusers_pipeline_name

    assert get_non_diffusers_pipeline_name("sand-ai/MAGI-2") == "Magi2BasePipeline"
    assert get_non_diffusers_pipeline_name("sand-ai/MAGI-2-preview") == "Magi2Pipeline"


def test_slice_modality_ids_and_dense_chunking_parity():
    """Chunked _Dense with fused pre-norm handoff and cached modality runs must match unchunked output."""
    from sglang.multimodal_gen.runtime.models.dits import magi2_base as mb
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        modality_runs,
        register_modality_runs,
        slice_modality_ids,
    )

    ids = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    register_modality_runs(ids, [(0, 3, 0), (3, 2, 1), (5, 4, 2)])
    mid = slice_modality_ids(ids, 2, 7)
    assert modality_runs(mid) == [(0, 1, 0), (1, 2, 1), (3, 2, 2)]
    assert slice_modality_ids(torch.tensor([1]), 0, 1).tolist() == [1]

    cfg = _tiny().arch_config
    dense = mb._Dense(cfg, modalities=3).eval()
    gen = torch.Generator().manual_seed(29)
    for p in dense.parameters():
        p.data.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
    x = torch.randn((9, cfg.hidden_size), generator=gen, dtype=torch.bfloat16)

    with torch.inference_mode():
        ref = dense(x, ids)
        dense.chunk_rows = 4
        got = dense(x, ids)
        assert torch.equal(got, ref)

        # Guard the fused pre-norm handoff: chunking must not double-apply pre_norm.
        x_normed = dense.pre_norm(x, ids)
        tok = mb._FUSED_PRE_NORM.set((dense.pre_norm, x_normed))
        try:
            got_fused = dense(x_normed, ids)
        finally:
            mb._FUSED_PRE_NORM.reset(tok)
        assert torch.equal(got_fused, ref)

        streams = torch.randn(
            (9, cfg.num_stream, cfg.hidden_size), generator=gen, dtype=torch.bfloat16
        )
        mhc = mb._HyperConnection(cfg, modalities=3).eval()
        for p in mhc.parameters():
            p.data.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
        ref_proj = mb._chunked_rms_proj(streams, mhc.proj, mhc.bias, ids, chunk_rows=64)
        got_proj = mb._chunked_rms_proj(streams, mhc.proj, mhc.bias, ids, chunk_rows=4)
        torch.testing.assert_close(got_proj, ref_proj, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability()[0] not in (9, 10, 12),
    reason="requires CUDA SM90/SM10x/SM120",
)
@torch.inference_mode()
def test_bf16_safe_linear_direct_out_cuda_bitexact():
    """SM90/SM10x/SM120 direct-out BF16 linear must be bit-identical to F.linear + copy."""
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import _bf16_safe_linear

    gen = torch.Generator(device="cuda").manual_seed(31)
    for m, n, k in ((1, 64, 64), (17, 128, 64), (431, 256, 128)):
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=gen)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
        ref = torch.nn.functional.linear(x, w)
        dst = torch.empty_like(ref)
        got = _bf16_safe_linear(x, w, out=dst)
        assert got.data_ptr() == dst.data_ptr()
        assert torch.equal(got, ref)


def _build_inline_magi2_base_pipeline(
    tmp_path,
    *,
    num_layers: int = 2,
    mm_layers: tuple[int, ...] = (0,),
    moe_layers: tuple[int, ...] = (1,),
    lora_merge_mode: str = "auto",
    device: torch.device | None = None,
    subdir: str = "ckpt",
):
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines.magi2_base import Magi2BasePipeline
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    class _InlineMagi2BasePipeline(Magi2BasePipeline):
        def create_pipeline_stages(self, server_args):
            return None

    cfg = _tiny(num_layers=num_layers, mm_layers=mm_layers, moe_layers=moe_layers)
    ckpt_dir = tmp_path / subdir
    ckpt_dir.mkdir(exist_ok=True)
    save_file(_weights(cfg), str(ckpt_dir / "model.safetensors"))
    target_device = device or torch.device("cpu")
    model = loader.load_magi2_base_dit(
        component_path=str(ckpt_dir), config=cfg, device=target_device
    )
    pipeline_cfg = Magi2BasePipelineConfig(dit_config=cfg)
    server_args = ServerArgs(
        model_path=str(ckpt_dir),
        pipeline_config=pipeline_cfg,
        num_gpus=1,
        lora_merge_mode=lora_merge_mode,
        dit_layerwise_offload=True,
        dit_offload_prefetch_size=1,
        dit_layerwise_resident_layers=0.0,
        pin_cpu_memory=False,
    )
    pipeline = _InlineMagi2BasePipeline(
        model_path=str(ckpt_dir),
        server_args=server_args,
        required_config_modules=["transformer"],
        loaded_modules={"transformer": model},
    )
    pipeline.device = target_device
    return pipeline, model, cfg, server_args


def _make_layer_lora_tensors(
    key: str,
    layer,
    gen: torch.Generator,
    *,
    rank: int = 4,
    scale: float = 0.2,
) -> dict[str, torch.Tensor]:
    out_f = layer.out_features * getattr(layer, "num_modality", 1)
    return {
        f"{key}.lora_A.weight": torch.randn(
            (rank, layer.in_features), generator=gen, dtype=torch.float32
        )
        * scale,
        f"{key}.lora_B.weight": torch.randn(
            (out_f, rank), generator=gen, dtype=torch.float32
        )
        * scale,
    }


def _save_single_layer_lora(
    path,
    key: str,
    layer,
    gen: torch.Generator,
    *,
    rank: int = 4,
    scale: float = 0.2,
) -> str:
    save_file(
        _make_layer_lora_tensors(key, layer, gen, rank=rank, scale=scale),
        str(path),
    )
    return str(path)


def _configure_layerwise_offload_for_test(
    monkeypatch, model, server_args, *, pin_budget=None, component_name=None
):
    """Enable layerwise offload on real CUDA/ROCm, or CPU fake-device when CPU-only."""
    if not torch.cuda.is_available():
        from contextlib import nullcontext

        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
            manager as lw_manager,
        )

        class _FakeStream:
            def wait_stream(self, _stream) -> None:
                return None

            def wait_event(self, _event) -> None:
                return None

        class _FakeEvent:
            def record(self, _stream) -> None:
                return None

            def synchronize(self) -> None:
                return None

        class _FakeDeviceModule:
            Stream = _FakeStream
            Event = _FakeEvent

            @staticmethod
            def synchronize() -> None:
                return None

            @staticmethod
            def empty_cache() -> None:
                return None

            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def current_device() -> int:
                return 0

            @staticmethod
            def current_stream() -> _FakeStream:
                return _FakeStream()

            @staticmethod
            def stream(_stream):
                return nullcontext()

        monkeypatch.setattr(
            lw_manager.torch, "get_device_module", lambda: _FakeDeviceModule
        )
        monkeypatch.setattr(lw_manager.current_platform, "device_type", "cpu")
    model.configure_layerwise_offload(
        server_args, pin_budget=pin_budget, component_name=component_name
    )
    return model.layerwise_offload_managers[0]


def test_magi2_base_non_expert_lora_merged_vs_dynamic_and_expert_rejection(tmp_path):
    """Non-expert MAGI-2 LoRA must match between merge and dynamic modes and reject MoE experts."""
    from sglang.multimodal_gen.runtime.layers.lora.magi2_modality import (
        Magi2ModalityLinearWithLoRA,
    )
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    pipeline, model, cfg, _ = _build_inline_magi2_base_pipeline(tmp_path)
    pipeline.convert_to_lora_layers()

    # Every non-expert linear is wrapped; MoE router/experts are strictly excluded.
    wrapped = set(pipeline.lora_layers)
    assert not any(".moe_mlp." in name for name in wrapped)
    expected_targets = {
        "blocks.0.attention.linear_qkv",
        "blocks.0.attention.linear_g",
        "blocks.0.attention.linear_proj",
        "blocks.0.mhc_attn.proj",
        "blocks.0.mlp.gate_up_proj",
        "blocks.0.mlp.down_proj",
        "blocks.1.attention.linear_qkv",
        "blocks.1.mlp.split_linear",
        "blocks.1.mlp.merge_linear",
        "blocks.1.mlp.shared_gate_up_proj",
        "blocks.1.mlp.shared_down_proj",
        "blocks.1.mlp.modality_gate_up_proj",
        "blocks.1.mlp.modality_down_proj",
        "pre_adapter.video_embedder",
        "post_adapter.final_linear_video",
    }
    assert expected_targets <= wrapped
    assert isinstance(
        pipeline.lora_layers["blocks.0.attention.linear_qkv"],
        Magi2ModalityLinearWithLoRA,
    )

    gen = torch.Generator().manual_seed(77)
    rank = 4
    alpha = 8
    raw_lora: dict[str, torch.Tensor] = {}
    for target in sorted(expected_targets):
        layer = pipeline.lora_layers[target]
        in_f = layer.in_features
        out_f = layer.out_features * getattr(layer, "num_modality", 1)
        src_key = target.replace("blocks.", "block.layers.", 1)
        raw_lora[f"base_model.model.{src_key}.lora_A.default.weight"] = (
            torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * 0.1
        )
        raw_lora[f"base_model.model.{src_key}.lora_B.default.weight"] = (
            torch.randn((out_f, rank), generator=gen, dtype=torch.float32) * 0.1
        )
        raw_lora[f"base_model.model.{src_key}.alpha"] = torch.tensor(float(alpha))
    adapter_path = tmp_path / "magi2_non_expert_lora.safetensors"
    save_file(raw_lora, str(adapter_path))

    arch = cfg.arch_config
    ids = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    x_bf16 = torch.randn((6, arch.hidden_size), generator=gen, dtype=torch.bfloat16)
    x_q_out = torch.randn(
        (6, arch.num_attention_heads * arch.head_dim),
        generator=gen,
        dtype=torch.bfloat16,
    )
    streams = torch.randn(
        (6, arch.num_stream, arch.hidden_size), generator=gen, dtype=torch.bfloat16
    )
    x_vid = torch.randn(
        (6, arch.num_channels_latents), generator=gen, dtype=torch.float32
    )
    x_post = torch.randn(
        (6, arch.num_stream * arch.hidden_size), generator=gen, dtype=torch.float32
    )

    def _run_probe(runtime_scale: float = 1.0) -> dict[str, torch.Tensor]:
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(quality="lossless"),
            runtime_lora_scale=runtime_scale,
            extra={},
        )
        with (
            torch.inference_mode(),
            set_forward_context(0, None, forward_batch=batch, quality="lossless"),
        ):
            b0, b1 = model.blocks[0], model.blocks[1]
            return {
                "b0_qkv": b0.attention.linear_qkv(x_bf16, ids),
                "b0_g": b0.attention._eval_gate(x_bf16, ids, apply_sigmoid=True),
                "b0_proj": b0.attention.linear_proj(x_q_out, ids),
                "b0_hc": b0.mhc_attn(streams, ids, lambda h, _ids: h),
                "b0_dense": b0.mlp(x_bf16, ids),
                "b1_qkv": b1.attention.linear_qkv(x_bf16, ids),
                "b1_moe": b1.mlp(x_bf16, ids),
                "pre_vid": model.pre_adapter.video_embedder(x_vid),
                "post_vid": model.post_adapter.final_linear_video(x_post),
            }

    base_out = _run_probe()

    pipeline.set_lora(
        "test",
        str(adapter_path),
        strength=0.75,
        merge_mode="merge",
        cache_merged=False,
    )
    merged_out = _run_probe()

    pipeline.set_lora(
        "test",
        str(adapter_path),
        strength=0.75,
        merge_mode="dynamic",
        cache_merged=False,
    )
    dynamic_out = _run_probe()
    zero_scale_out = _run_probe(runtime_scale=0.0)

    for key in base_out:
        assert not torch.allclose(
            merged_out[key], base_out[key], atol=1e-4, rtol=1e-4
        ), key
        torch.testing.assert_close(
            dynamic_out[key].float(),
            merged_out[key].float(),
            rtol=2e-2,
            atol=2e-2,
            msg=f"merged vs dynamic mismatch on {key}",
        )
        torch.testing.assert_close(zero_scale_out[key], base_out[key], rtol=0, atol=0)

    pipeline.set_lora(
        "test",
        str(adapter_path),
        strength=0.75,
        merge_mode="merge",
        cache_merged=False,
    )
    pipeline.unmerge_lora_weights()
    restored_out = _run_probe()
    for key in base_out:
        torch.testing.assert_close(restored_out[key], base_out[key], rtol=0, atol=0)

    # Expert and router LoRA targets must be rejected loudly in both serving and RL IPC.
    bad_path = tmp_path / "bad_expert_lora.safetensors"
    save_file(
        {
            "block.layers.1.mlp.moe_mlp.experts.lora_A.weight": torch.zeros((2, 32)),
            "block.layers.1.mlp.moe_mlp.experts.lora_B.weight": torch.zeros((32, 2)),
        },
        str(bad_path),
    )
    with pytest.raises(ValueError, match="non-expert layers only"):
        pipeline.set_lora(
            "bad", str(bad_path), merge_mode="dynamic", cache_merged=False
        )

    # Post-training IPC LoRA update accepts official block.layers.* non-expert keys
    # and rejects expert targets before mutating weights.
    updater = WeightsUpdater(pipeline)
    ok_bad, msg_bad = updater._update_lora_from_tensor(
        named_tensors=[
            ("block.layers.1.mlp.moe_mlp.router.lora_A.weight", torch.zeros((2, 48))),
            ("block.layers.1.mlp.moe_mlp.router.lora_B.weight", torch.zeros((4, 2))),
        ],
        load_format=None,
        target_modules=["transformer"],
        lora_alpha=4,
        lora_rank=2,
    )
    assert not ok_bad and "non-expert layers only" in msg_bad

    ok_ipc, _ = updater._update_lora_from_tensor(
        named_tensors=[
            (
                "block.layers.1.mlp.split_linear.lora_A.weight",
                raw_lora[
                    "base_model.model.block.layers.1.mlp.split_linear.lora_A.default.weight"
                ],
            ),
            (
                "block.layers.1.mlp.split_linear.lora_B.weight",
                raw_lora[
                    "base_model.model.block.layers.1.mlp.split_linear.lora_B.default.weight"
                ],
            ),
        ],
        load_format=None,
        target_modules=["transformer"],
        lora_alpha=alpha,
        lora_rank=rank,
    )
    assert ok_ipc
    ipc_out = _run_probe()
    assert not torch.allclose(
        ipc_out["b1_moe"], base_out["b1_moe"], atol=1e-4, rtol=1e-4
    )


def test_magi2_modality_lora_tp_sharding_and_quantized_guards():
    """TP-sharded Magi2ModalityLinearWithLoRA matches unsharded output; FP8 stays dynamic-only."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        Magi2ModalityLinear,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
        Magi2BaseDenoisingStage,
    )

    gen = torch.Generator().manual_seed(101)
    num_mod, in_f, rank, tp_size = 3, 16, 4, 2
    parts = (8, 4, 4)  # local Q, K, V widths -> full per-modality out = 32
    local_out = sum(parts)
    full_out = tp_size * local_out
    ids = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
    x = torch.randn((5, in_f), generator=gen, dtype=torch.float32)

    full_w = torch.randn((num_mod * full_out, in_f), generator=gen, dtype=torch.float32)
    ref_lin = Magi2ModalityLinear(in_f, full_out, num_modality=num_mod)
    ref_lin.weight.data.copy_(full_w)
    ref_lora = wrap_with_lora_layer(ref_lin, lora_rank=rank, lora_alpha=rank * 2)

    sharded_loras = []
    full_w_3d = full_w.view(num_mod, full_out, in_f)
    for tp_rank in range(tp_size):
        lin = Magi2ModalityLinear(in_f, local_out, num_modality=num_mod)
        lin._tp_shard_spec = (tp_size, tp_rank, parts)
        chunks = [
            s.chunk(tp_size, dim=1)[tp_rank]
            for s in full_w_3d.split([tp_size * p for p in parts], dim=1)
        ]
        lin.weight.data.copy_(torch.cat(chunks, dim=1).reshape(-1, in_f))
        sharded_loras.append(
            wrap_with_lora_layer(lin, lora_rank=rank, lora_alpha=rank * 2)
        )

    # Verify both 2-D PEFT and 3-D per-modality LoRA in merged and dynamic modes.
    for lora_a, lora_b in (
        (
            torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * 0.2,
            torch.randn((num_mod * full_out, rank), generator=gen, dtype=torch.float32)
            * 0.2,
        ),
        (
            torch.randn((num_mod, rank, in_f), generator=gen, dtype=torch.float32)
            * 0.2,
            torch.randn((num_mod, full_out, rank), generator=gen, dtype=torch.float32)
            * 0.2,
        ),
    ):
        for merge in (True, False):
            ref_lora.set_lora_weights(
                lora_a, lora_b, strength=0.6, clear_existing=True, merge_weights=merge
            )
            ref_y = ref_lora(x, ids)
            rank_ys = []
            for sh in sharded_loras:
                sh.set_lora_weights(
                    lora_a,
                    lora_b,
                    strength=0.6,
                    clear_existing=True,
                    merge_weights=merge,
                )
                rank_ys.append(sh(x, ids))
            # Reassemble Q, K, V sections across TP ranks to match unsharded layout.
            reassembled = torch.cat(
                [
                    torch.cat([ry.split(parts, dim=-1)[sec] for ry in rank_ys], dim=-1)
                    for sec in range(len(parts))
                ],
                dim=-1,
            )
            torch.testing.assert_close(reassembled, ref_y, rtol=1e-5, atol=1e-5)

    # Row-parallel linear_proj / down_proj TP=2 parity.
    full_row_in = 16
    local_row_in = full_row_in // tp_size
    row_out = 12
    x_row = torch.randn((5, full_row_in), generator=gen, dtype=torch.float32)
    row_w = torch.randn(
        (num_mod * row_out, full_row_in), generator=gen, dtype=torch.float32
    )
    row_a = torch.randn((rank, full_row_in), generator=gen, dtype=torch.float32) * 0.2
    row_b = (
        torch.randn((num_mod * row_out, rank), generator=gen, dtype=torch.float32) * 0.2
    )
    row_off = (
        torch.randn((num_mod * row_out,), generator=gen, dtype=torch.float32) * 0.1
    )
    ref_row = wrap_with_lora_layer(
        Magi2ModalityLinear(full_row_in, row_out, num_modality=num_mod),
        lora_rank=rank,
        lora_alpha=rank,
    )
    ref_row.base_layer.weight.data.copy_(row_w)
    row_shards = []
    for tp_rank in range(tp_size):
        lin = Magi2ModalityLinear(local_row_in, row_out, num_modality=num_mod)
        lin._tp_shard_spec = (tp_size, tp_rank, ())
        lin.weight.data.copy_(row_w.chunk(tp_size, dim=1)[tp_rank])
        row_shards.append(wrap_with_lora_layer(lin, lora_rank=rank, lora_alpha=rank))
    for merge in (True, False):
        ref_row.set_lora_weights(
            row_a,
            row_b,
            output_offset=row_off,
            clear_existing=True,
            merge_weights=merge,
        )
        ref_y = ref_row(x_row, ids)
        partial_sum = sum(
            sh(x_row.chunk(tp_size, dim=-1)[r], ids)
            for r, sh in enumerate(row_shards)
            if (
                sh.set_lora_weights(
                    row_a,
                    row_b,
                    output_offset=row_off,
                    clear_existing=True,
                    merge_weights=merge,
                )
                or True
            )
        )
        torch.testing.assert_close(partial_sum, ref_y, rtol=1e-5, atol=1e-5)

    # Multi-LoRA stacked dynamic vs merged parity on multi-modality layer.
    a_m1 = torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * 0.1
    b_m1 = (
        torch.randn((num_mod * full_out, rank), generator=gen, dtype=torch.float32)
        * 0.1
    )
    a_m2 = torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * 0.1
    b_m2 = (
        torch.randn((num_mod * full_out, rank), generator=gen, dtype=torch.float32)
        * 0.1
    )
    ref_lora.set_lora_weights(
        a_m1, b_m1, strength=0.7, clear_existing=True, merge_weights=False
    )
    ref_lora.set_lora_weights(
        a_m2, b_m2, strength=0.4, clear_existing=False, merge_weights=False
    )
    multi_dyn = ref_lora(x, ids)
    ref_lora.merge_lora_weights()
    multi_merged = ref_lora(x, ids)
    torch.testing.assert_close(multi_dyn, multi_merged, rtol=1e-5, atol=1e-5)
    ref_lora.unmerge_lora_weights()

    # Pre-mutation callback (QKV subgroup unpermute) + FP8 dynamic-only + BCG guard.
    mutate_calls = 0

    def _on_mutate():
        nonlocal mutate_calls
        mutate_calls += 1

    plain = Magi2ModalityLinear(16, 16, num_modality=1)
    plain.weight.data.normal_()
    plain._pre_weight_mutate = _on_mutate
    wrapped = wrap_with_lora_layer(plain, lora_rank=2, lora_alpha=2)
    a2 = torch.randn((2, 16))
    b2 = torch.randn((16, 2))
    wrapped.set_lora_weights(a2, b2, merge_weights=True, clear_existing=True)
    assert mutate_calls >= 1
    assert Magi2BaseDenoisingStage._can_use_bcg(
        wrapped,
        step_plan=object(),
        enable_breakable_cuda_graph=True,
        rollout=False,
        quality="lossless",
        cache_dit_enabled=False,
        device=torch.device("cpu"),
    )
    wrapped.set_lora_weights(a2, b2, merge_weights=False, clear_existing=True)
    assert not Magi2BaseDenoisingStage._can_use_bcg(
        wrapped,
        step_plan=object(),
        enable_breakable_cuda_graph=True,
        rollout=False,
        quality="lossless",
        cache_dit_enabled=False,
        device=torch.device("cpu"),
    )

    # Simulate an FP8-quantized Magi2ModalityLinear: merge must fail, dynamic works,
    # and col-slice delegates only when no dynamic LoRA is active.
    fp8_lin = Magi2ModalityLinear(16, 16, num_modality=1)
    fp8_lin._w_fp8 = (torch.empty((1, 16, 16)), torch.ones((1, 1, 16)))
    fp8_lora = wrap_with_lora_layer(fp8_lin, lora_rank=2, lora_alpha=2)
    assert fp8_lora.can_merge_base_weight is False
    assert fp8_lora.merge_rounding_norms() is None
    with pytest.raises(ValueError, match="dynamic mode"):
        fp8_lora.set_lora_weights(a2, b2, merge_weights=True, clear_existing=True)
    with patch.object(
        fp8_lin, "forward_prequant_fp8_col_slice", return_value=torch.zeros((2, 4))
    ) as col_slice_mock:
        out_inactive = fp8_lora.forward_prequant_fp8_col_slice(
            torch.zeros((2, 16)), torch.ones((2, 1)), 0, 4
        )
        assert out_inactive.shape == (2, 4) and col_slice_mock.call_count == 1
    fp8_lora.set_lora_weights(a2, b2, merge_weights=False, clear_existing=True)
    assert fp8_lora.lora_active and not fp8_lora.merged
    with pytest.raises(RuntimeError, match="has_active_lora_delta"):
        fp8_lora.forward_prequant_fp8_col_slice(
            torch.zeros((2, 16)), torch.ones((2, 1)), 0, 4
        )

    # Shared (num_modality=1) projections delegate dynamic LoRA to BaseLayerWithLoRA:
    # verify 2-D, 3-D [1, ...], multi-LoRA, and TP column/row slicing parity.
    shared_w = torch.randn((full_out, in_f), generator=gen, dtype=torch.float32)
    shared_ref = wrap_with_lora_layer(
        Magi2ModalityLinear(in_f, full_out, num_modality=1),
        lora_rank=rank,
        lora_alpha=rank * 2,
    )
    shared_ref.base_layer.weight.data.copy_(shared_w)
    shared_shards = []
    for tp_rank in range(tp_size):
        lin = Magi2ModalityLinear(in_f, local_out, num_modality=1)
        lin._tp_shard_spec = (tp_size, tp_rank, parts)
        chunks = [
            s.chunk(tp_size, dim=0)[tp_rank]
            for s in shared_w.split([tp_size * p for p in parts], dim=0)
        ]
        lin.weight.data.copy_(torch.cat(chunks, dim=0))
        shared_shards.append(
            wrap_with_lora_layer(lin, lora_rank=rank, lora_alpha=rank * 2)
        )
    a_sh_2d = torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * 0.2
    b_sh_2d = torch.randn((full_out, rank), generator=gen, dtype=torch.float32) * 0.2
    for lora_a, lora_b in (
        (a_sh_2d, b_sh_2d),
        (a_sh_2d.unsqueeze(0), b_sh_2d.unsqueeze(0)),
    ):
        shared_ref.set_lora_weights(
            lora_a, lora_b, strength=0.7, clear_existing=True, merge_weights=True
        )
        ref_merged = shared_ref(x)
        shared_ref.set_lora_weights(
            lora_a, lora_b, strength=0.7, clear_existing=True, merge_weights=False
        )
        torch.testing.assert_close(shared_ref(x), ref_merged, rtol=1e-5, atol=1e-5)
        rank_ys = []
        for sh in shared_shards:
            sh.set_lora_weights(
                lora_a, lora_b, strength=0.7, clear_existing=True, merge_weights=False
            )
            rank_ys.append(sh(x))
        reassembled = torch.cat(
            [
                torch.cat([ry.split(parts, dim=-1)[sec] for ry in rank_ys], dim=-1)
                for sec in range(len(parts))
            ],
            dim=-1,
        )
        torch.testing.assert_close(reassembled, ref_merged, rtol=1e-5, atol=1e-5)


def test_magi2_two_stage_lora_resolves_compatible_stage(tmp_path):
    """Two-stage Magi2Pipeline resolves stages by shape, clears omitted stages on target='all',
    routes disjoint mixed adapters without dropping pairs, and rejects conflicting/ambiguous files."""
    from sglang.multimodal_gen.configs.models.dits.magi2 import (
        Magi2PreviewArchConfig,
        Magi2PreviewConfig,
        Magi2RefinerArchConfig,
        Magi2RefinerConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2PipelineConfig,
    )
    from sglang.multimodal_gen.runtime.layers.lora.magi2_modality import (
        resolve_magi2_lora_target_modules,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
        Magi2PreviewDiT,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_refiner import (
        Magi2BlockGridAttention,
        Magi2RefinerDiT,
    )
    from sglang.multimodal_gen.runtime.pipelines.magi2 import Magi2Pipeline
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    class _InlineMagi2Pipeline(Magi2Pipeline):
        def create_pipeline_stages(self, server_args):
            return None

    # Preview has 3 layers (blocks 1..2 MoE) and Refiner has 2 dense layers, matching
    # the real Preview (40 layers, MoE at block 2) vs Refiner (30 layers, dense at block 2).
    preview_cfg = Magi2PreviewConfig(
        arch_config=Magi2PreviewArchConfig(
            num_layers=3,
            hidden_size=32,
            head_dim=16,
            num_attention_heads=2,
            num_channels_latents=4,
            num_stream=2,
            mm_layers=(0,),
            dense_intermediate_size=32,
            moe_num_heads=2,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_intermediate_size=16,
            moe_shared_expert_intermediate_size=16,
            moe_modality_expert_intermediate_size=16,
            sink_token_num=1,
            rope_bands=2,
            rotary_dim=12,
            time_channel_dim=8,
            video_in_channels=4,
            audio_in_channels=8,
            text_in_channels=12,
        )
    )
    refiner_cfg = Magi2RefinerConfig(
        arch_config=Magi2RefinerArchConfig(
            num_layers=2,
            hidden_size=48,
            head_dim=16,
            num_attention_heads=3,
            num_query_groups=1,
            num_channels_latents=4,
            mm_layers=(0,),
            ffn_hidden_size=32,
            rope_bands=2,
            rotary_dim=12,
            video_in_channels=4,
            audio_in_channels=8,
            text_in_channels=12,
        )
    )
    gen = torch.Generator().manual_seed(202)
    preview = Magi2PreviewDiT(preview_cfg).to(dtype=torch.bfloat16)
    refiner = Magi2RefinerDiT(
        refiner_cfg,
        attention=Magi2BlockGridAttention(
            num_heads=3, head_dim=16, num_kv_heads=1, dense_fallback=True
        ),
    ).to(dtype=torch.bfloat16)
    for model in (preview, refiner):
        for p in model.parameters():
            p.data.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)

    pipeline_cfg = Magi2PipelineConfig(
        dit_config=preview_cfg, refiner_dit_config=refiner_cfg, enable_refiner=True
    )
    server_args = ServerArgs(
        model_path=str(tmp_path),
        pipeline_config=pipeline_cfg,
        num_gpus=1,
        attention_backend="fa",
        lora_merge_mode="auto",
    )
    pipeline = _InlineMagi2Pipeline(
        model_path=str(tmp_path),
        server_args=server_args,
        required_config_modules=["transformer", "transformer_2"],
        loaded_modules={"transformer": preview, "transformer_2": refiner},
    )
    pipeline.device = torch.device("cpu")
    pipeline.convert_to_lora_layers()

    # Same layer name (blocks.0.attention.linear_qkv) exists on both stages with
    # incompatible widths (32 vs 48), mirroring real MAGI-2 Preview (3072) vs Refiner (4096).
    prev_qkv = preview.blocks[0].attention.linear_qkv
    prev_b1_split = preview.blocks[1].mlp.split_linear
    prev_b2_qkv = preview.blocks[2].attention.linear_qkv
    ref_qkv = refiner.blocks[0].attention.linear_qkv
    ref_b1_up = refiner.blocks[1].mlp.up_gate_proj
    prev_path = _save_single_layer_lora(
        tmp_path / "preview_qkv_lora.safetensors",
        "block.layers.0.attention.linear_qkv",
        prev_qkv,
        gen,
    )
    ref_path = _save_single_layer_lora(
        tmp_path / "refiner_qkv_lora.safetensors",
        "block.layers.0.attention.linear_qkv",
        ref_qkv,
        gen,
    )

    ids = torch.tensor([0, 1, 2], dtype=torch.long)
    x_prev = torch.randn((3, 32), generator=gen, dtype=torch.bfloat16)
    x_ref = torch.randn((3, 48), generator=gen, dtype=torch.bfloat16)
    with torch.inference_mode():
        prev_base = prev_qkv(x_prev, ids)
        prev_b2_base = prev_b2_qkv(x_prev)
        ref_base = ref_qkv(x_ref, ids)
        ref_b1_up_base = ref_b1_up(x_ref)

    # Default target="all" + auto mode routes Preview adapter to transformer only.
    pipeline.set_lora("prev", str(prev_path), merge_mode="auto", cache_merged=False)
    assert pipeline.is_lora_set("transformer")
    assert not pipeline.is_lora_set("transformer_2")
    with torch.inference_mode():
        assert not torch.allclose(prev_qkv(x_prev, ids), prev_base, atol=1e-4)
        torch.testing.assert_close(ref_qkv(x_ref, ids), ref_base, rtol=0, atol=0)

    # Explicit mismatched stage fails before mutating either transformer or caches.
    with pytest.raises(
        ValueError, match="incompatible with MAGI-2 target 'transformer_2'"
    ):
        pipeline.set_lora(
            "bad_ref",
            str(prev_path),
            target="transformer_2",
            merge_mode="auto",
            cache_merged=False,
        )
    assert "bad_ref" not in pipeline.lora_adapters
    assert not pipeline.is_lora_set("transformer_2")

    # Switching from Preview to Refiner with default target="all" must clear Preview
    # back to exact base output in both merged ("auto") and dynamic modes.
    for mode in ("auto", "dynamic"):
        pipeline.set_lora("prev", str(prev_path), merge_mode=mode, cache_merged=False)
        pipeline.set_lora("ref", str(ref_path), merge_mode=mode, cache_merged=False)
        assert not pipeline.is_lora_set("transformer")
        assert not pipeline.is_lora_effective("transformer")
        assert pipeline.is_lora_set("transformer_2")
        with torch.inference_mode():
            torch.testing.assert_close(prev_qkv(x_prev, ids), prev_base, rtol=0, atol=0)
            assert not torch.allclose(ref_qkv(x_ref, ids), ref_base, atol=1e-4)

    # Explicit single-stage target preserves the other stage's active adapter.
    pipeline.set_lora(
        "prev", str(prev_path), target="transformer", merge_mode="dynamic"
    )
    pipeline.set_lora(
        "ref", str(ref_path), target="transformer_2", merge_mode="dynamic"
    )
    assert pipeline.is_lora_set("transformer") and pipeline.is_lora_set("transformer_2")
    with torch.inference_mode():
        assert not torch.allclose(prev_qkv(x_prev, ids), prev_base, atol=1e-4)
        assert not torch.allclose(ref_qkv(x_ref, ids), ref_base, atol=1e-4)

    # Disjoint mixed-stage file (2 Preview-only pairs + 1 Refiner-only pair) must route
    # both stages instead of picking Preview 2-to-1 and silently dropping Refiner.
    disjoint_path = tmp_path / "disjoint_mixed_lora.safetensors"
    save_file(
        {
            **_make_layer_lora_tensors(
                "block.layers.1.mlp.split_linear", prev_b1_split, gen, scale=0.25
            ),
            **_make_layer_lora_tensors(
                "block.layers.2.attention.linear_qkv", prev_b2_qkv, gen, scale=0.25
            ),
            **_make_layer_lora_tensors(
                "block.layers.1.mlp.up_gate_proj", ref_b1_up, gen, scale=0.25
            ),
        },
        str(disjoint_path),
    )
    pipeline.set_lora(
        "mixed_disjoint",
        str(disjoint_path),
        target="all",
        merge_mode="dynamic",
        cache_merged=False,
    )
    assert pipeline.cur_adapter_name["transformer"] == "mixed_disjoint"
    assert pipeline.cur_adapter_name["transformer_2"] == "mixed_disjoint"
    with torch.inference_mode():
        assert not torch.allclose(prev_b2_qkv(x_prev), prev_b2_base, atol=1e-4)
        assert not torch.allclose(ref_b1_up(x_ref), ref_b1_up_base, atol=1e-4)

    # Conflicting mixed-stage file (Preview blocks.0 QKV + Refiner-only up_gate_proj)
    # must be rejected before mutating either stage.
    conflict_path = tmp_path / "conflict_mixed_lora.safetensors"
    save_file(
        {
            **_make_layer_lora_tensors(
                "block.layers.0.attention.linear_qkv", prev_qkv, gen, scale=0.25
            ),
            **_make_layer_lora_tensors(
                "block.layers.1.mlp.up_gate_proj", ref_b1_up, gen, scale=0.25
            ),
        },
        str(conflict_path),
    )
    with pytest.raises(ValueError, match="conflicting shapes"):
        pipeline.set_lora(
            "mixed_conflict",
            str(conflict_path),
            target="all",
            merge_mode="dynamic",
            cache_merged=False,
        )
    assert "mixed_conflict" not in pipeline.lora_adapters

    # Overlapping pair matching both stages must fail explicitly even if one stage has
    # more matched pairs (no count tie-breaking).
    shared_a = torch.ones((2, 16), dtype=torch.float32)
    shared_b = torch.ones((16, 2), dtype=torch.float32)
    from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer

    s1_layers = {
        "shared": wrap_with_lora_layer(torch.nn.Linear(16, 16, bias=False)),
        "only_s1": wrap_with_lora_layer(torch.nn.Linear(16, 16, bias=False)),
    }
    s2_layers = {
        "shared": wrap_with_lora_layer(torch.nn.Linear(16, 16, bias=False)),
    }
    with pytest.raises(ValueError, match="overlapping layer"):
        resolve_magi2_lora_target_modules(
            {
                "shared.lora_A": shared_a,
                "shared.lora_B": shared_b,
                "only_s1.lora_A": shared_a,
                "only_s1.lora_B": shared_b,
            },
            "ambig",
            "all",
            [("transformer", s1_layers), ("transformer_2", s2_layers)],
        )

    # Multi-adapter target="all" routes both adapters to their respective stages.
    pipeline.set_lora(
        ["prev", "ref"],
        [str(prev_path), str(ref_path)],
        target="all",
        merge_mode="dynamic",
        cache_merged=False,
    )
    assert pipeline.cur_adapter_name["transformer"] == "prev"
    assert pipeline.cur_adapter_name["transformer_2"] == "ref"

    # Refiner retains IPC expert-layer validation.
    with pytest.raises(ValueError, match="non-expert layers only"):
        refiner.validate_lora_layers(["blocks.1.mlp.moe_mlp.router"])


def test_magi2_ipc_dynamic_lora_takes_ownership_of_borrowed_storage(tmp_path):
    """Mutating trainer IPC tensors after dynamic update must not change worker outputs."""
    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        SharedCudaWeight,
    )
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        LORA_MERGE_WEIGHT_UPDATE_MODE,
        WeightsUpdater,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline, model, cfg, _ = _build_inline_magi2_base_pipeline(
        tmp_path, lora_merge_mode="dynamic", device=device
    )
    gen = torch.Generator().manual_seed(303)
    arch = cfg.arch_config
    in_f = arch.hidden_size
    out_f = arch.split_merge_intermediate_size
    src_a = (torch.randn((4, in_f), generator=gen, dtype=torch.bfloat16) * 0.2).to(
        device
    )
    src_b = (torch.randn((out_f, 4), generator=gen, dtype=torch.bfloat16) * 0.2).to(
        device
    )
    x = torch.randn((4, in_f), generator=gen, dtype=torch.bfloat16).to(device)

    updater = WeightsUpdater(pipeline)
    ok, msg = updater.update_weights_from_tensor(
        named_tensors=[
            ("block.layers.1.mlp.split_linear.lora_A.weight", src_a),
            ("block.layers.1.mlp.split_linear.lora_B.weight", src_b),
        ],
        target_modules=["transformer"],
        weight_update_mode=LORA_MERGE_WEIGHT_UPDATE_MODE,
        lora_alpha=4,
        lora_rank=4,
    )
    assert ok, msg
    layer = pipeline.lora_layers["blocks.1.mlp.split_linear"]
    assert not layer.merged and layer.lora_active
    assert layer.lora_A.data_ptr() != src_a.data_ptr()
    assert layer.lora_B.data_ptr() != src_b.data_ptr()

    with torch.inference_mode():
        before = layer(x).clone()
    src_a.fill_(99.0)
    src_b.fill_(99.0)
    with torch.inference_mode():
        after = layer(x)
    torch.testing.assert_close(after, before, rtol=0, atol=0)

    # Also guard rank-0 SharedCudaWeight whose materialize() returns the same-device handle.
    src_a2 = (torch.randn((4, in_f), generator=gen, dtype=torch.bfloat16) * 0.2).to(
        device
    )
    src_b2 = (torch.randn((out_f, 4), generator=gen, dtype=torch.bfloat16) * 0.2).to(
        device
    )

    class _Rank0Group:
        world_size = 1
        rank_in_group = 0
        cpu_group = None

        def broadcast(self, _tensor):
            return None

    group = _Rank0Group()
    current_dev_patch = (
        patch.object(torch.cuda, "current_device", lambda: None)
        if not torch.cuda.is_available()
        else patch.object(torch.cuda, "current_device", torch.cuda.current_device)
    )
    with (
        current_dev_patch,
        patch(
            "sglang.multimodal_gen.runtime.post_training.weight_wire._check_workers",
            lambda *_a, **_kw: None,
        ),
    ):
        ok2, msg2 = updater.update_weights_from_tensor(
            named_tensors=[
                (
                    "block.layers.1.mlp.split_linear.lora_A.weight",
                    SharedCudaWeight(
                        group, list(src_a2.shape), src_a2.dtype, src_a2, 0
                    ),
                ),
                (
                    "block.layers.1.mlp.split_linear.lora_B.weight",
                    SharedCudaWeight(
                        group, list(src_b2.shape), src_b2.dtype, src_b2, 1
                    ),
                ),
            ],
            target_modules=["transformer"],
            weight_update_mode=LORA_MERGE_WEIGHT_UPDATE_MODE,
            lora_alpha=4,
            lora_rank=4,
            shared_group=group,
        )
    assert ok2, msg2
    assert layer.lora_A.data_ptr() != src_a2.data_ptr()
    assert layer.lora_B.data_ptr() != src_b2.data_ptr()
    with torch.inference_mode():
        before2 = layer(x).clone()
    src_a2.fill_(-77.0)
    src_b2.fill_(-77.0)
    with torch.inference_mode():
        after2 = layer(x)
    torch.testing.assert_close(after2, before2, rtol=0, atol=0)


def test_magi2_startup_merged_lora_unmerge_and_switch_after_layerwise_release(
    tmp_path, monkeypatch
):
    """Startup --lora-path wrappers bound during layerwise configure must unmerge and switch after release."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline, model, cfg, server_args = _build_inline_magi2_base_pipeline(
        tmp_path, lora_merge_mode="merge", device=torch.device("cpu")
    )
    gen = torch.Generator().manual_seed(404)
    arch = cfg.arch_config
    x_cpu = torch.randn((4, arch.hidden_size), generator=gen, dtype=torch.bfloat16)
    ids_cpu = torch.tensor([0, 0, 1, 2], dtype=torch.long)

    # Save two distinct adapters targeting block 1 (which will be released by offload).
    pipeline.convert_to_lora_layers()
    qkv = pipeline.lora_layers["blocks.1.attention.linear_qkv"]
    path_a = _save_single_layer_lora(
        tmp_path / "startup_a.safetensors",
        "block.layers.1.attention.linear_qkv",
        qkv,
        torch.Generator().manual_seed(11),
        scale=0.25,
    )
    path_b = _save_single_layer_lora(
        tmp_path / "switch_b.safetensors",
        "block.layers.1.attention.linear_qkv",
        qkv,
        torch.Generator().manual_seed(22),
        scale=0.25,
    )

    with torch.inference_mode():
        base_out_cpu = qkv(x_cpu, ids_cpu).clone()

    # Compute reference output of adapter B merged directly onto original base weights.
    pipeline.set_lora("ref_b", path_b, merge_mode="merge", cache_merged=False)
    with torch.inference_mode():
        expected_b_cpu = qkv(x_cpu, ids_cpu).clone()
    pipeline.unmerge_lora_weights()

    # Simulate startup --lora-path: merge adapter A BEFORE layerwise offload is configured.
    pipeline.set_lora("startup_a", path_a, merge_mode="merge", cache_merged=False)
    assert qkv.merged

    # Now worker configures layerwise offload and releases all blocks to (1,) placeholders.
    manager = _configure_layerwise_offload_for_test(monkeypatch, model, server_args)
    pipeline.device = device
    manager.release_all()
    assert qkv.base_layer.weight.numel() == 1
    assert qkv.can_merge_base_weight is True

    # Layerwise writeback must handle switch + unmerge without disabling offload.
    monkeypatch.setattr(
        model,
        "disable_offload",
        lambda: pytest.fail("layerwise LoRA must not call disable_offload()"),
    )

    x_dev = x_cpu.to(device)
    ids_dev = ids_cpu.to(device)

    # Direct adapter switch after release must restore original base before merging B.
    pipeline.set_lora("switch_b", path_b, merge_mode="merge", cache_merged=False)
    manager.prefetch_layer(1, non_blocking=False)
    with torch.inference_mode():
        got_b = qkv(x_dev, ids_dev).cpu()
    torch.testing.assert_close(got_b, expected_b_cpu, rtol=2e-2, atol=2e-2)

    # Release again, then unmerge back to original base weights.
    manager.release_all()
    assert qkv.base_layer.weight.numel() == 1
    pipeline.unmerge_lora_weights()
    manager.prefetch_layer(1, non_blocking=False)
    with torch.inference_mode():
        restored = qkv(x_dev, ids_dev).cpu()
    torch.testing.assert_close(restored, base_out_cpu, rtol=1e-2, atol=1e-2)


def test_magi2_ipc_lora_update_stays_layerwise_without_materializing_all_blocks(
    tmp_path, monkeypatch
):
    """A 1-layer IPC LoRA update on an offloaded MAGI-2 DiT must not materialize all blocks."""
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        LORA_MERGE_WEIGHT_UPDATE_MODE,
        WeightsUpdater,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline, model, cfg, server_args = _build_inline_magi2_base_pipeline(
        tmp_path,
        num_layers=4,
        mm_layers=(0,),
        moe_layers=(1, 2, 3),
        lora_merge_mode="merge",
        device=torch.device("cpu"),
    )
    arch = cfg.arch_config
    gen = torch.Generator().manual_seed(505)
    x = torch.randn((4, arch.hidden_size), generator=gen, dtype=torch.bfloat16)
    with torch.inference_mode():
        base_out = model.blocks[3].mlp.split_linear(x).clone()

    # Configure layerwise offload BEFORE LoRA conversion (lora_initialized is False).
    assert not pipeline.lora_initialized
    manager = _configure_layerwise_offload_for_test(monkeypatch, model, server_args)
    pipeline.device = device
    assert len(manager._gpu_layers) <= 1
    assert model.blocks[3].mlp.split_linear.weight.numel() == 1

    monkeypatch.setattr(
        model,
        "disable_offload",
        lambda: pytest.fail("IPC LoRA update must not disable layerwise offload"),
    )
    monkeypatch.setattr(
        manager,
        "load_all_layers",
        lambda: pytest.fail("IPC LoRA update must not materialize all blocks"),
    )

    lora_a = (
        torch.randn((4, arch.hidden_size), generator=gen, dtype=torch.bfloat16) * 0.25
    ).to(device)
    lora_b = (
        torch.randn(
            (arch.split_merge_intermediate_size, 4),
            generator=gen,
            dtype=torch.bfloat16,
        )
        * 0.25
    ).to(device)

    updater = WeightsUpdater(pipeline)
    for mode in ("merge", "dynamic"):
        pipeline.server_args.lora_merge_mode = mode
        ok, msg = updater.update_weights_from_tensor(
            named_tensors=[
                ("block.layers.3.mlp.split_linear.lora_A.weight", lora_a),
                ("block.layers.3.mlp.split_linear.lora_B.weight", lora_b),
            ],
            target_modules=["transformer"],
            weight_update_mode=LORA_MERGE_WEIGHT_UPDATE_MODE,
            lora_alpha=4,
            lora_rank=4,
        )
        assert ok, msg
        assert len(manager._gpu_layers) <= 1
        assert model.blocks[1].mlp.split_linear.base_layer.weight.numel() == 1
        assert model.blocks[2].mlp.split_linear.base_layer.weight.numel() == 1
        manager.prefetch_layer(3, non_blocking=False)
        with torch.inference_mode():
            adapted = model.blocks[3].mlp.split_linear(x.to(device)).cpu()
        assert not torch.allclose(adapted, base_out, atol=1e-4, rtol=1e-4)
        manager.release_layer(3, force=True)


def test_magi2_startup_lora_layerwise_repack_and_removal(tmp_path, monkeypatch):
    """Layerwise LoRA bindings must not register parent child cycles or retain repacked host stores."""
    import gc

    from torch.multiprocessing.reductions import StorageWeakRef

    from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
        MIN_HOST_RESERVE_BYTES,
        HostPinBudget,
    )
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
        has_offload_cpu_view,
    )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    pipeline, model, cfg, server_args = _build_inline_magi2_base_pipeline(
        tmp_path, lora_merge_mode="merge", device=torch.device("cpu")
    )
    server_args.pin_cpu_memory = use_cuda
    gen = torch.Generator().manual_seed(606)
    arch = cfg.arch_config
    x_cpu = torch.randn((4, arch.hidden_size), generator=gen, dtype=torch.bfloat16)
    ids_cpu = torch.tensor([0, 0, 1, 2], dtype=torch.long)

    pipeline.convert_to_lora_layers()
    qkv = pipeline.lora_layers["blocks.1.attention.linear_qkv"]
    path_a = _save_single_layer_lora(
        tmp_path / "repack_a.safetensors",
        "block.layers.1.attention.linear_qkv",
        qkv,
        torch.Generator().manual_seed(61),
        scale=0.25,
    )
    with torch.inference_mode():
        base_out_cpu = qkv(x_cpu, ids_cpu).clone()

    # Startup --lora-path merges before layerwise offload is configured.
    pipeline.set_lora("startup_a", path_a, merge_mode="merge", cache_merged=False)
    assert qkv.merged

    budget = HostPinBudget(available_bytes=MIN_HOST_RESERVE_BYTES + 128 * 1024 * 1024)
    manager = _configure_layerwise_offload_for_test(
        monkeypatch, model, server_args, pin_budget=budget, component_name="transformer"
    )
    pipeline.device = device
    manager.release_all()

    # Non-registered parent reference: base_layer must never register the DiT as a child.
    assert "_offload_root" not in qkv.base_layer._modules
    assert list(qkv.base_layer.children()) == []
    assert "_packed_weight_cpu" not in vars(qkv.base_layer)
    assert has_offload_cpu_view(qkv.base_layer)

    # Repacking a layer's host store (pinned -> pageable) must drop the old buffer
    # immediately and return its pin allowance for reuse by another component.
    old_storage = StorageWeakRef(
        manager._consolidated_cpu_weights[1][torch.bfloat16].untyped_storage()
    )
    if use_cuda:
        pinned_before = budget.committed_bytes
        assert pinned_before > 0
        model.set_layerwise_pinned_layers(((),))
        gc.collect()
        assert old_storage.expired()
        assert budget.committed_bytes == 0
        assert budget.request(component_name="other", weight_bytes=pinned_before)
        budget.release(pinned_before)
        model.set_layerwise_pinned_layers(((1,),))
        assert budget.committed_bytes > 0
    else:
        manager._repack_layer_host_store(1, pinned=False)
        gc.collect()
        assert old_storage.expired()

    # Unmerge after repacking resolves the live manager view on demand.
    manager.release_all()
    pipeline.unmerge_lora_weights()
    manager.prefetch_layer(1, non_blocking=False)
    with torch.inference_mode():
        restored = qkv(x_cpu.to(device), ids_cpu.to(device)).cpu()
    torch.testing.assert_close(restored, base_out_cpu, rtol=1e-2, atol=1e-2)

    # Removing layerwise offload to CPU (component-offload transition / rollback)
    # must not recurse via child modules and must clear every offload binding.
    model.remove_layerwise_offload(to_cpu=True)
    assert "_offload_root" not in vars(qkv.base_layer)
    assert "_offload_root" not in qkv.base_layer._modules
    assert "_offload_param_prefix" not in vars(qkv.base_layer)
    assert not has_offload_cpu_view(qkv.base_layer)
    assert qkv.base_layer.weight.device.type == "cpu"
    with torch.inference_mode():
        torch.testing.assert_close(
            qkv(x_cpu, ids_cpu), base_out_cpu, rtol=1e-2, atol=1e-2
        )

    # Re-configuring layerwise offload after rollback rebinds cleanly.
    pipeline.set_lora("startup_a", path_a, merge_mode="merge", cache_merged=False)
    manager2 = _configure_layerwise_offload_for_test(
        monkeypatch, model, server_args, pin_budget=budget, component_name="transformer"
    )
    manager2.release_all()
    pipeline.unmerge_lora_weights()
    model.remove_layerwise_offload(to_cpu=True)
    assert "_offload_root" not in vars(qkv.base_layer)


def test_magi2_ipc_first_conversion_restores_live_weight_snapshot(
    tmp_path, monkeypatch
):
    """First IPC LoRA conversion must restore a live pre-conversion weight snapshot without KeyError."""
    from sglang.multimodal_gen.runtime.managers.memory_managers import (
        weight_snapshot as ws_mod,
    )
    from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
        capture_weight_snapshot,
        weight_snapshot,
    )
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        LORA_MERGE_WEIGHT_UPDATE_MODE,
        WeightsUpdater,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            ws_mod.torch,
            "get_device_module",
            lambda: SimpleNamespace(synchronize=lambda: None),
        )

    pipeline, model, cfg, _ = _build_inline_magi2_base_pipeline(
        tmp_path, lora_merge_mode="merge", device=torch.device("cpu")
    )
    assert not pipeline.lora_initialized
    arch = cfg.arch_config
    gen = torch.Generator().manual_seed(707)
    x = torch.randn((4, arch.hidden_size), generator=gen, dtype=torch.bfloat16)
    with torch.inference_mode():
        base_out = model.blocks[1].mlp.split_linear(x).clone()

    # Simulate a snapshot-offloaded DiT retained on device after warmup.
    capture_weight_snapshot(model)
    model.to(device)
    pipeline.device = device
    assert weight_snapshot(model) is not None
    assert "blocks.1.mlp.split_linear.weight" in weight_snapshot(model)

    lora_a = (
        torch.randn((4, arch.hidden_size), generator=gen, dtype=torch.bfloat16) * 0.25
    ).to(device)
    lora_b = (
        torch.randn(
            (arch.split_merge_intermediate_size, 4),
            generator=gen,
            dtype=torch.bfloat16,
        )
        * 0.25
    ).to(device)

    updater = WeightsUpdater(pipeline)
    ok, msg = updater.update_weights_from_tensor(
        named_tensors=[
            ("block.layers.1.mlp.split_linear.lora_A.weight", lora_a),
            ("block.layers.1.mlp.split_linear.lora_B.weight", lora_b),
        ],
        target_modules=["transformer"],
        weight_update_mode=LORA_MERGE_WEIGHT_UPDATE_MODE,
        lora_alpha=4,
        lora_rank=4,
    )
    assert ok, msg
    assert pipeline.lora_initialized
    assert weight_snapshot(model) is None
    with torch.inference_mode():
        adapted = model.blocks[1].mlp.split_linear(x).cpu()
    assert not torch.allclose(adapted, base_out, atol=1e-4, rtol=1e-4)

    # Subsequent snapshot captured after wrap uses base_layer.weight and also restores cleanly.
    capture_weight_snapshot(model)
    model.to(device)
    assert "blocks.1.mlp.split_linear.base_layer.weight" in weight_snapshot(model)
    ok2, msg2 = updater.update_weights_from_tensor(
        named_tensors=[
            ("block.layers.1.mlp.split_linear.lora_A.weight", lora_a * 2.0),
            ("block.layers.1.mlp.split_linear.lora_B.weight", lora_b),
        ],
        target_modules=["transformer"],
        weight_update_mode=LORA_MERGE_WEIGHT_UPDATE_MODE,
        lora_alpha=4,
        lora_rank=4,
    )
    assert ok2, msg2
    assert weight_snapshot(model) is None
