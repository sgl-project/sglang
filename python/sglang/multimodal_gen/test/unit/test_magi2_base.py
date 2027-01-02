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
        # The simulated EP ranks do not belong to the suite's live process group.
        patch.object(torch.distributed, "is_initialized", return_value=False),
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


def test_rocm_sol_plan_enforces_quality_step_layer_seq_and_video_ref_gates():
    """ROCm Sol-Attn plan must fall back on non-high quality, dense steps/layers,
    short sequences, and video references while recording each reason."""
    from sglang.multimodal_gen.runtime.layers.attention.backends import magi2_sol_attn

    def _batch(quality: str):
        return SimpleNamespace(
            sampling_params=SimpleNamespace(quality=quality), extra={}
        )

    args = SimpleNamespace(
        attention_backend="sol_attn",
        component_attention_backends={},
        attention_backend_config={
            "version": 2,
            "beta": 0.8,
            "dense_steps": 3,
            "dense_layers": "0,1",
            "min_seq_len": 65536,
        },
    )
    with patch.object(magi2_sol_attn.current_platform, "is_rocm", return_value=True):
        stats = magi2_sol_attn.Magi2SolRuntimeStats()
        assert stats.last_backend == "aiter"

        with set_forward_context(
            5, None, forward_batch=_batch("lossless"), quality="lossless"
        ):
            assert (
                magi2_sol_attn.resolve_magi2_rocm_sol_plan(
                    layer_idx=5, valid=227280, stats=stats, server_args=args
                )
                is None
            )
            assert stats.fallback_reasons == {"quality_not_high": 1}

        with set_forward_context(2, None, forward_batch=_batch("high"), quality="high"):
            assert (
                magi2_sol_attn.resolve_magi2_rocm_sol_plan(
                    layer_idx=5, valid=227280, stats=stats, server_args=args
                )
                is None
            )
            assert stats.fallback_reasons["dense_step"] == 1

        with set_forward_context(5, None, forward_batch=_batch("high"), quality="high"):
            assert (
                magi2_sol_attn.resolve_magi2_rocm_sol_plan(
                    layer_idx=1, valid=227280, stats=stats, server_args=args
                )
                is None
            )
            assert stats.fallback_reasons["dense_layer"] == 1

            assert (
                magi2_sol_attn.resolve_magi2_rocm_sol_plan(
                    layer_idx=5, valid=4096, stats=stats, server_args=args
                )
                is None
            )
            assert stats.fallback_reasons["short_seq"] == 1

            assert (
                magi2_sol_attn.resolve_magi2_rocm_sol_plan(
                    layer_idx=5,
                    valid=227280,
                    has_video_ref=True,
                    stats=stats,
                    server_args=args,
                )
                is None
            )
            assert stats.fallback_reasons["video_ref_fallback"] == 1

            plan = magi2_sol_attn.resolve_magi2_rocm_sol_plan(
                layer_idx=5, valid=227280, stats=stats, server_args=args
            )
            assert plan is not None
            assert plan[:3] == ("f6f4", 0.8, None)

            args.attention_backend_config = {
                "version": 1,
                "dense_steps": 3,
                "block_tile": "64x64",
            }
            plan_v1 = magi2_sol_attn.resolve_magi2_rocm_sol_plan(
                layer_idx=5, valid=227280, stats=stats, server_args=args
            )
            assert plan_v1 is not None
            assert plan_v1[:3] == ("mxfp8", 1.35, (64, 64))


def test_magi2_sol_attn_rocm_startup_and_component_override_contract():
    """MAGI-2 exposes projected head_dim=128, validates ROCm gfx950 sol_attn,
    and claims deferred transformer=sol_attn component overrides during init."""
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )
    from sglang.multimodal_gen.runtime.layers.attention.selector import (
        component_attn_backend_context_manager,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    # DenoisingStage reads dit_config.attention_head_dim; must be 128, not 6144 // 64 = 96.
    assert Magi2BaseConfig().attention_head_dim == 128

    cfg_pipe = Magi2BasePipelineConfig()
    sa = SimpleNamespace(
        attention_backend="sol_attn",
        component_attention_backends={},
        enable_cfg_parallel=False,
        dp_size=1,
        num_gpus=8,
        tp_size=1,
        ring_degree=1,
        nnodes=1,
        ulysses_degree=8,
        component_residency={},
        layerwise_offload_components=None,
        dit_layerwise_offload=False,
        text_encoder_cpu_offload=False,
        dit_cpu_offload=False,
        explicit_residency_mode=lambda _: None,
    )
    with (
        patch(
            "sglang.multimodal_gen.configs.pipeline_configs.base.PipelineConfig.validate_server_args"
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_npu",
            return_value=False,
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_rocm",
            return_value=True,
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_cuda",
            return_value=False,
        ),
    ):
        with patch("sglang.srt.utils.is_gfx95_supported", return_value=True):
            cfg_pipe.validate_server_args(sa)
        with (
            patch("sglang.srt.utils.is_gfx95_supported", return_value=False),
            pytest.raises(ValueError, match="ROCm gfx950"),
        ):
            cfg_pipe.validate_server_args(sa)

    # Component override transformer=sol_attn must be claimed cleanly without error.
    cfg = _tiny()
    cfg.arch_config.head_dim = 128
    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.magi2_base.current_platform.is_rocm",
            return_value=False,
        ),
        component_attn_backend_context_manager(
            AttentionBackendEnum.SOL_ATTN,
            component_name="transformer",
            require_backend_selection=True,
        ),
        torch.device("meta"),
    ):
        Magi2BaseDiT(cfg)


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


def _ring_server_args(
    pipeline_config,
    num_gpus: int,
    ulysses: int,
    ring: int,
    *,
    nnodes: int = 1,
    tp: int = 1,
    dp: int = 1,
    pp: int = 1,
    attention_backend: str | None = None,
):
    return SimpleNamespace(
        num_gpus=num_gpus,
        nnodes=nnodes,
        ulysses_degree=ulysses,
        ring_degree=ring,
        sp_degree=ulysses * ring,
        dp_size=dp,
        tp_size=tp,
        pp_size=pp,
        component_paths={},
        enable_cfg_parallel=False,
        attention_backend=attention_backend,
        component_attention_backends=None,
        component_residency=None,
        layerwise_offload_components=None,
        explicit_residency_mode=lambda _name: None,
        pipeline_config=pipeline_config,
    )


def test_ring_ulysses_cross_node_validation_layout_and_attention_parity(monkeypatch):
    """Cross-node Ulysses x Ring validation, peer access, Qwen TP, MoE layout, and LSE parity."""
    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2BaseArchConfig
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )
    from sglang.multimodal_gen.runtime.entrypoints.launch_server import (
        _ulysses_peer_devices,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
        merge_two_lse,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_base import (
        Magi2BaseDiT,
        _Attention,
    )
    from sglang.multimodal_gen.runtime.models.encoders.magi2_qwen_tp import (
        is_qwen_tp_enabled,
        qwen_tp_world_size,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.platforms.interface import DeviceCapability

    cfg = Magi2BasePipelineConfig()

    def _args(num_gpus: int, ulysses: int, ring: int, **kwargs):
        return _ring_server_args(cfg, num_gpus, ulysses, ring, **kwargs)

    # Valid intra-node EP + cross-node Ring shapes (1x8 U4xR2, 2x4 GB300 U4xR2,
    # 2x8 MI355X/H200 U8xR2 & U4xR4, 4x4 U4xR4).
    cfg.validate_server_args(_args(8, 4, 2, nnodes=1))
    cfg.validate_server_args(_args(8, 4, 2, nnodes=2))
    cfg.validate_server_args(_args(16, 8, 2, nnodes=2))
    cfg.validate_server_args(_args(16, 4, 4, nnodes=2))
    cfg.validate_server_args(_args(16, 4, 4, nnodes=4))

    # Invalid combos: product mismatch, Ulysses > KV heads, TP>1 with Ring>1,
    # and layouts that would place EP / Qwen TP across hosts (e.g. 4x4 U8xR2, 2x4 U8xR1).
    for bad in (
        _args(16, 4, 2, nnodes=2),
        _args(16, 16, 1, nnodes=2),
        _args(8, 4, 2, nnodes=2, tp=2),
        _args(16, 8, 2, nnodes=4),
        _args(8, 8, 1, nnodes=2),
    ):
        with pytest.raises(ValueError):
            cfg.validate_server_args(bad)

    # Real Magi2BasePipelineConfig declares CUDA IPC peer setup matching plain_exchange_ready.
    devices_4 = [0, 1, 2, 3]
    devices_8 = list(range(8))
    expected_4gpu = {
        0: (1, 2, 3),
        1: (0, 2, 3),
        2: (0, 1, 3),
        3: (0, 1, 2),
    }
    monkeypatch.setattr(envs, "SGLANG_DIFFUSION_IPC_A2A_MULTI", None)
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(
            current_platform,
            "get_device_capability",
            return_value=DeviceCapability(10, 3),
        ),
    ):
        assert _ulysses_peer_devices(_args(8, 4, 2, nnodes=2), devices_4) == (
            expected_4gpu
        )
        assert _ulysses_peer_devices(_args(8, 4, 2, nnodes=2, dp=2), devices_4) == {}
        assert _ulysses_peer_devices(_args(16, 8, 2, nnodes=2), devices_8) == {}
        monkeypatch.setattr(envs, "SGLANG_DIFFUSION_IPC_A2A_MULTI", True)
        assert len(_ulysses_peer_devices(_args(16, 8, 2, nnodes=2), devices_8)) == 8
        monkeypatch.setattr(envs, "SGLANG_DIFFUSION_IPC_A2A_MULTI", False)
        assert _ulysses_peer_devices(_args(8, 4, 2, nnodes=2), devices_4) == {}
    monkeypatch.setattr(envs, "SGLANG_DIFFUSION_IPC_A2A_MULTI", None)
    with patch.object(current_platform, "is_cuda", return_value=False):
        assert _ulysses_peer_devices(_args(8, 4, 2, nnodes=2), devices_4) == {}

    # Intra-node Qwen3.5 TP selects ulysses_world_size when ring_world_size > 1.
    g_u4r2 = SimpleNamespace(world_size=8, ulysses_world_size=4, ring_world_size=2)
    g_u8r2 = SimpleNamespace(world_size=16, ulysses_world_size=8, ring_world_size=2)
    g_u1r2 = SimpleNamespace(world_size=2, ulysses_world_size=1, ring_world_size=2)
    assert qwen_tp_world_size(g_u4r2) == 4 and is_qwen_tp_enabled(g_u4r2, "fold")
    assert qwen_tp_world_size(g_u8r2) == 8 and is_qwen_tp_enabled(g_u8r2, "fold")
    assert qwen_tp_world_size(g_u1r2) == 1 and not is_qwen_tp_enabled(g_u1r2, "fold")
    assert not is_qwen_tp_enabled(g_u4r2, "auto")

    # Per-Ring-node MoE non-video slicing for U=2, R=2 (total=16, valid=14,
    # video=10, audio=2, text=2, pad=2): node 0 [0:8] is 100% video; node 1 [8:16]
    # has local video prefix 2 (= 10 - 8).
    tiny = _tiny()
    coords = torch.zeros(16, 10)
    modality = torch.tensor([0] * 10 + [1] * 2 + [2] * 4, dtype=torch.long)
    text = torch.zeros(4, tiny.arch_config.text_in_channels)
    for ring_rank, exp_moe_vlen, exp_moe_spans in ((0, 0, None), (1, 2, None)):
        ep_g, ring_g, sp_g = object(), object(), object()
        ws = {ep_g: 2, ring_g: 2, sp_g: 4}
        rk = {ep_g: 0, ring_g: ring_rank, sp_g: ring_rank * 2}
        with (
            patch.object(torch.distributed, "get_world_size", side_effect=ws.get),
            patch.object(torch.distributed, "get_rank", side_effect=rk.get),
        ):
            model = Magi2BaseDiT(tiny, ep_group=ep_g, ring_group=ring_g, sp_group=sp_g)
            fake_sp = SimpleNamespace(ulysses_group=ep_g, ring_group=ring_g)
            with (
                patch(
                    "sglang.multimodal_gen.runtime.distributed.parallel_state.model_parallel_is_initialized",
                    return_value=True,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_group",
                    return_value=fake_sp,
                ),
            ):
                layout = model._packed_layout(text, coords, modality, valid=14)
        assert layout.video_prefix_len == 10
        assert layout.moe_video_prefix_len == exp_moe_vlen
        assert layout.moe_nonvideo_spans == exp_moe_spans

    # Ring chunked online-softmax + single sink matches exact full attention
    # including a padded tail across R=2 chunks.
    torch.manual_seed(11)
    arch = Magi2BaseArchConfig(
        hidden_size=128, num_attention_heads=8, num_query_groups=2, head_dim=16
    )
    attn = _Attention(arch, 1, 1, 0, layer_idx=2)
    q = torch.randn(1, 16, 8, 16, dtype=torch.float32)
    k = torch.randn(1, 16, 2, 16, dtype=torch.float32)
    v = torch.randn(1, 16, 2, 16, dtype=torch.float32)
    sink = torch.randn(8, dtype=torch.float32)
    valid = 13
    o_full, lse_full = attn._attend_bf16_lse(q[:, :valid], k[:, :valid], v[:, :valid])
    expected = attn._finish_with_sink(o_full, lse_full, q[:, :valid], sink, 16)

    chunks_out = []
    for r in range(2):
        q_r = q[:, r * 8 : (r + 1) * 8]
        vq = max(0, min(valid - r * 8, 8))
        o0, l0 = attn._attend_bf16_lse(q_r[:, :vq], k[:, :8], v[:, :8])
        o1, l1 = attn._attend_bf16_lse(q_r[:, :vq], k[:, 8:valid], v[:, 8:valid])
        chunks_out.append(merge_two_lse(o0, l0, o1, l1, sinks=sink, total_seqlen=8))
    got = torch.cat(chunks_out, dim=1)
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(got[:, valid:], torch.zeros_like(got[:, valid:]))

    # Staging-buffer data_ptr() reuse across distinct KV head groups (kv_tag)
    # must never alias cached per-chunk quantized KV entries.
    from sglang.multimodal_gen.runtime.models.dits.magi2_base import _get_cached_kv

    kv_cache: dict = {}
    shared_k = torch.randn(1, 16, 1, 16)
    shared_v = torch.randn(1, 16, 1, 16)
    builds = []
    for kv_tag in ((0, 1), (0, 1), (1, 1)):
        entry = _get_cached_kv(
            kv_cache,
            ("ring_dense_vid", kv_tag, 1),
            shared_k,
            shared_v,
            "mxfp8",
            build=lambda t=kv_tag: builds.append(t) or t,
        )
        assert entry == kv_tag
    assert builds == [(0, 1), (1, 1)]


def test_ring_ulysses_review_invariants_and_failure_guards(monkeypatch):
    """Ring x Ulysses rejects NPU/exact/audio_never_skip/unsupported formats,
    preserves FP32 intermediate merges, propagates TP peer OOM, and syncs SDMA fallbacks."""
    import threading

    from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2BaseArchConfig
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )
    from sglang.multimodal_gen.runtime.cache import magi2_cache
    from sglang.multimodal_gen.runtime.cache.cache_dit_integration import CacheDitConfig
    from sglang.multimodal_gen.runtime.distributed.device_communicators import sdma_a2a
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
        _Magi2BaseTextEncoder,
        _Magi2BaseVisionPeer,
    )
    from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_mod
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import magi2_base as magi2_base_mod
    from sglang.multimodal_gen.runtime.models.dits.magi2_base import (
        Magi2BaseDiT,
        _Attention,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
        base_denoising,
        base_encoding,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.utils.device_errors import (
        UnsynchronizedDistributedForwardError,
    )

    # 1) Ring on Ascend NPU is rejected at config validation, DiT init, and _attend_bf16_lse.
    cfg = Magi2BasePipelineConfig()
    npu_args = _ring_server_args(cfg, 16, 8, 2, nnodes=2, attention_backend="fa")
    with patch.object(current_platform, "is_npu", return_value=True):
        with pytest.raises(ValueError, match="Ascend NPU"):
            cfg.validate_server_args(npu_args)
        ep_g, ring_g, sp_g = object(), object(), object()
        ws = {ep_g: 2, ring_g: 2, sp_g: 4}
        rk = {ep_g: 0, ring_g: 0, sp_g: 0}
        with (
            patch.object(torch.distributed, "get_world_size", side_effect=ws.get),
            patch.object(torch.distributed, "get_rank", side_effect=rk.get),
            pytest.raises(ValueError, match="Ascend NPU"),
        ):
            Magi2BaseDiT(_tiny(), ep_group=ep_g, ring_group=ring_g, sp_group=sp_g)

    arch = Magi2BaseArchConfig(
        hidden_size=128, num_attention_heads=8, num_query_groups=2, head_dim=16
    )
    attn = _Attention(arch, 1, 1, 0, layer_idx=0, ring_group=object(), ring_size=2)
    with pytest.raises(RuntimeError, match="device type 'meta'"):
        attn._attend_bf16_lse(
            torch.empty(1, 4, 8, 16, device="meta"),
            torch.empty(1, 4, 2, 16, device="meta"),
            torch.empty(1, 4, 2, 16, device="meta"),
        )

    # 2) quality="exact" is rejected with ring_degree > 1 at the Magi2BaseDiT.forward boundary.
    ep_g, ring_g, sp_g = object(), object(), object()
    ws = {ep_g: 2, ring_g: 2, sp_g: 4}
    rk = {ep_g: 0, ring_g: 0, sp_g: 0}
    with (
        patch.object(torch.distributed, "get_world_size", side_effect=ws.get),
        patch.object(torch.distributed, "get_rank", side_effect=rk.get),
    ):
        ring_model = Magi2BaseDiT(
            _tiny(), ep_group=ep_g, ring_group=ring_g, sp_group=sp_g
        )
    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    with (
        set_forward_context(0, None, forward_batch=exact_batch, quality="exact"),
        pytest.raises(ValueError, match="quality='exact'"),
    ):
        ring_model(torch.zeros(4, 16))

    # 3) R=4 BF16 intermediate merges stay in FP32 and only the final sink merge casts to BF16.
    torch.manual_seed(7)
    ring4 = 4
    s_chunk = 4
    q_all = torch.randn(1, ring4 * s_chunk, 8, 16, dtype=torch.bfloat16)
    k_all = torch.randn(1, ring4 * s_chunk, 2, 16, dtype=torch.bfloat16)
    v_all = torch.randn(1, ring4 * s_chunk, 2, 16, dtype=torch.bfloat16)
    sink4 = torch.randn(8, dtype=torch.float32)
    merge_dtypes: list[tuple[bool, torch.dtype | None]] = []
    real_merge = magi2_base_mod.merge_two_lse

    def _spy_merge(*args, **kwargs):
        merge_dtypes.append((kwargs.get("sinks") is not None, kwargs.get("out_dtype")))
        return real_merge(*args, **kwargs)

    # Use pre-populated cached_remote to exercise _attend_ring's 4-step accumulation loop directly.
    ring_attn = _Attention(
        arch, 1, 1, 0, layer_idx=0, ring_group=object(), ring_size=ring4, ring_rank=0
    )
    remote_chunks = {
        r: (
            k_all[:, r * s_chunk : (r + 1) * s_chunk],
            v_all[:, r * s_chunk : (r + 1) * s_chunk],
        )
        for r in range(1, ring4)
    }
    ring_kv_cache = {("ring_remote_kv", 0, 2): remote_chunks}
    with patch.object(magi2_base_mod, "merge_two_lse", side_effect=_spy_merge):
        out_r4 = ring_attn._attend_ring(
            q_all[:, :s_chunk],
            k_all[:, :s_chunk],
            v_all[:, :s_chunk],
            valid=ring4 * s_chunk,
            sink=sink4,
            heads=slice(0, 8),
            kv_cache=ring_kv_cache,
        )
    assert out_r4.dtype == torch.bfloat16
    assert merge_dtypes == [
        (False, torch.float32),
        (False, torch.float32),
        (True, torch.bfloat16),
    ]

    # 4) audio_never_skip with ring_degree > 1 is rejected rather than silently inactive.
    ring_dit = SimpleNamespace(
        ring_size=2,
        sp_size=4,
        size=2,
        group=object(),
        sp_group=object(),
        modules=lambda: (),
    )
    with pytest.raises(ValueError, match="audio_never_skip"):
        magi2_cache.prepare(ring_dit, CacheDitConfig(audio_never_skip=True), None)
    with pytest.raises(ValueError, match="audio_never_skip"):
        magi2_cache.prepare(
            ring_dit, CacheDitConfig(modality_audio_calibrator="never_skip"), None
        )

    stage = base_denoising.Magi2BaseDenoisingStage(transformer=ring_dit)
    stage.server_args = SimpleNamespace(
        ring_degree=2, pipeline_config=SimpleNamespace(audio_shift=3.0)
    )
    stage._cache_dit_request_overrides = {}
    monkeypatch.delenv("SGLANG_CACHE_DIT_AUDIO_NEVER_SKIP", raising=False)
    default_cfg = stage._build_cache_dit_config(16, [1] * 8 + [0, 1] * 4, "static")
    assert default_cfg.audio_never_skip is False
    stage._cache_dit_request_overrides = {"audio_never_skip": True}
    with pytest.raises(ValueError, match="audio_never_skip"):
        stage._build_cache_dit_config(16, [1] * 8 + [0, 1] * 4, "static")

    # 5) bf16_v3 disables MHA v4 through the chunk call and unsupported Ring formats fail fast.
    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )
    high_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="high"))

    class _FakeCudaTensor:
        is_cuda = True

        def size(self, dim: int) -> int:
            return (1, 16, 8, 16)[dim]

    with torch.no_grad(), patch.object(current_platform, "is_rocm", return_value=True):
        ring_attn.attn_quant_format = "bf16"
        with set_forward_context(
            0, None, forward_batch=lossless_batch, quality="lossless"
        ):
            fmt, use_v4, use_sq, _ = ring_attn._resolve_ring_attn_mode(
                _FakeCudaTensor(),
                valid=16,
                video_prefix_len=0,
                has_nonvideo=False,
                nonvideo_span=None,
            )
        assert (fmt, use_v4, use_sq) == ("bf16", True, False)

        ring_attn.attn_quant_format = "bf16_v3"
        with set_forward_context(
            0, None, forward_batch=lossless_batch, quality="lossless"
        ):
            fmt, use_v4, use_sq, _ = ring_attn._resolve_ring_attn_mode(
                _FakeCudaTensor(),
                valid=16,
                video_prefix_len=0,
                has_nonvideo=False,
                nonvideo_span=None,
            )
        assert (fmt, use_v4, use_sq) == ("bf16", False, False)

        ring_attn.attn_quant_format = "mxfp8"
        with set_forward_context(0, None, forward_batch=high_batch, quality="high"):
            fmt, use_v4, use_sq, _ = ring_attn._resolve_ring_attn_mode(
                _FakeCudaTensor(),
                valid=16,
                video_prefix_len=0,
                has_nonvideo=False,
                nonvideo_span=None,
            )
        assert (fmt, use_v4, use_sq) == ("mxfp8", True, True)

        ring_attn.attn_quant_format = "fp8"
        with (
            set_forward_context(0, None, forward_batch=high_batch, quality="high"),
            pytest.raises(ValueError, match="only supports attention formats"),
        ):
            ring_attn._resolve_ring_attn_mode(
                _FakeCudaTensor(),
                valid=16,
                video_prefix_len=0,
                has_nonvideo=False,
                nonvideo_span=None,
            )

    # 6) U2xR2 Qwen TP post-dispatch OOM and non-OOM failures abort the replica cleanly
    # instead of hanging idle Ring ranks or re-entering SP broadcast.
    sp_bcast_calls = [0, 0]

    class _PeerFailGroup:
        world_size = 4
        ulysses_world_size = 2
        ring_world_size = 2
        ulysses_group = object()

        def __init__(self, r: int):
            self.rank_in_group = r

        def broadcast_tensor_dict(self, payload, src=0):
            sp_bcast_calls[self.rank_in_group] += 1
            if self.rank_in_group == 0:
                if sp_bcast_calls[0] == 1:
                    assert payload == {"mode": "tp_lm_ulysses"}
                    return payload
                raise AssertionError(
                    "Rank 0 must not re-enter SP broadcast after TP dispatch error"
                )
            if sp_bcast_calls[1] == 1:
                return {"mode": "tp_lm_ulysses"}
            raise AssertionError("Peer must not re-enter SP broadcast after TP error")

    class _FailTPEncoder(_Magi2BaseTextEncoder):
        def __init__(self, rank: int, error: Exception, emb_dtype=torch.bfloat16):
            torch.nn.Module.__init__(self)
            self.tp_rank = rank
            self.tp_size = 2
            self.vision_peer = None
            self._visual_offloaded = False
            self._visual_cpu_params = []
            self._visual_cpu_buffers = []
            emb = torch.nn.Embedding(16, 8, dtype=emb_dtype)
            self.model = SimpleNamespace(
                visual=None,
                get_input_embeddings=lambda: emb,
            )
            self._error = error

        def forward(self, **inputs):
            raise self._error

    oom_peer_stage = base_encoding.Magi2BaseTextEncodingStage(
        _FailTPEncoder(1, torch.OutOfMemoryError("peer OOM before all_reduce")).eval(),
        tokenizer=None,
    )
    oom_peer_stage._vision_capable_ranks = ()
    idle_stage = base_encoding.Magi2BaseTextEncodingStage(
        _Magi2BaseVisionPeer(None), tokenizer=None
    )
    assert oom_peer_stage._is_tp_active(_PeerFailGroup(1))
    assert not idle_stage._is_tp_active(_PeerFailGroup(2))
    dummy_bcast_tensors = (
        torch.ones(1, 4, dtype=torch.long),
        torch.zeros(1, 4, 8, dtype=torch.bfloat16),
        None,
    )
    with (
        patch.object(base_encoding, "get_tp_sp_group", return_value=_PeerFailGroup(1)),
        patch.object(
            base_encoding, "get_local_torch_device", return_value=torch.device("cpu")
        ),
        patch.object(
            base_encoding.Magi2BaseTextEncodingStage,
            "_broadcast_tp_lm_tensors",
            return_value=dummy_bcast_tensors,
        ),
        pytest.raises(torch.OutOfMemoryError, match="peer OOM before all_reduce"),
    ):
        oom_peer_stage.forward(
            SimpleNamespace(prompt="hi", extra={}, sampling_params=None),
            server_args=SimpleNamespace(),
        )
    assert sp_bcast_calls[1] == 1

    # Non-OOM post-dispatch failure (e.g. Triton GDN kernel compile error) on rank 0
    # and active TP peer wraps into UnsynchronizedDistributedForwardError so GPUWorker
    # aborts the replica rather than returning a request error while Ring rank 1 waits.
    compile_err = RuntimeError("Triton GDN kernel failed to compile")
    rank0_stage = base_encoding.Magi2BaseTextEncodingStage(
        _FailTPEncoder(0, compile_err).eval(), tokenizer=None
    )
    rank0_stage._vision_capable_ranks = ()
    peer_compile_stage = base_encoding.Magi2BaseTextEncodingStage(
        _FailTPEncoder(1, compile_err).eval(), tokenizer=None
    )
    peer_compile_stage._vision_capable_ranks = ()
    sp_bcast_calls[:] = [0, 0]
    with (
        patch.object(base_encoding, "get_tp_sp_group", return_value=_PeerFailGroup(0)),
        patch.object(
            base_encoding, "get_local_torch_device", return_value=torch.device("cpu")
        ),
        patch.object(
            base_encoding,
            "_prompt_inputs",
            return_value=(
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                    "attention_mask": torch.ones((1, 4), dtype=torch.long),
                },
                1,
            ),
        ),
        patch.object(
            base_encoding.Magi2BaseTextEncodingStage,
            "_broadcast_tp_lm_tensors",
            return_value=dummy_bcast_tensors,
        ),
        pytest.raises(
            UnsynchronizedDistributedForwardError,
            match="Triton GDN kernel failed to compile",
        ) as rank0_exc,
    ):
        rank0_stage.forward(
            SimpleNamespace(prompt="compile-fail", extra={}, sampling_params=None),
            server_args=SimpleNamespace(),
        )
    assert sp_bcast_calls[0] == 1
    assert rank0_exc.value.__cause__ is compile_err

    with (
        patch.object(base_encoding, "get_tp_sp_group", return_value=_PeerFailGroup(1)),
        patch.object(
            base_encoding, "get_local_torch_device", return_value=torch.device("cpu")
        ),
        patch.object(
            base_encoding.Magi2BaseTextEncodingStage,
            "_broadcast_tp_lm_tensors",
            return_value=dummy_bcast_tensors,
        ),
        pytest.raises(
            UnsynchronizedDistributedForwardError,
            match="Triton GDN kernel failed to compile",
        ) as peer_exc,
    ):
        peer_compile_stage.forward(
            SimpleNamespace(prompt="compile-fail", extra={}, sampling_params=None),
            server_args=SimpleNamespace(),
        )
    assert sp_bcast_calls[1] == 1
    assert peer_exc.value.__cause__ is compile_err

    # Shared cycle-safe exception-chain predicate backs both fatal distributed error types.
    for exc_cls in (UnsynchronizedDistributedForwardError, sdma_a2a.SdmaTransferError):
        leaf = exc_cls("fatal")
        assert exc_cls.caused(leaf)
        try:
            raise RuntimeError("explicit wrap") from leaf
        except RuntimeError as explicit_wrap:
            assert exc_cls.caused(explicit_wrap)
        try:
            try:
                raise leaf
            except exc_cls:
                raise RuntimeError("implicit wrap")
        except RuntimeError as implicit_wrap:
            assert exc_cls.caused(implicit_wrap)
        cyc_a, cyc_b = RuntimeError("a"), RuntimeError("b")
        cyc_a.__cause__ = cyc_b
        cyc_b.__cause__ = cyc_a
        assert not exc_cls.caused(cyc_a)

    # Fatal distributed forward handling runs through GPUWorker.execute_forward:
    # multi-rank replicas exit (_FatalDistributedForward), single-rank returns OutputBatch.
    def _run_worker_raising(err: Exception, replica_world_size: int):
        worker = gpu_worker_mod.GPUWorker.__new__(gpu_worker_mod.GPUWorker)
        worker.pipeline = object()
        worker.is_output_rank = True
        worker.server_args = SimpleNamespace(
            pipeline_config=SimpleNamespace(supports_auto_residency=False)
        )
        worker._realtime_sessions = SimpleNamespace(attach=lambda _req: None)
        worker._release_warmup_pool = lambda _req: None
        worker._record_output_peak_memory = lambda *args, **kwargs: None

        def _raise_forward(_req):
            raise err

        worker.forward_request = _raise_forward
        req = SimpleNamespace(
            request_id="req",
            is_warmup=False,
            extra={},
            metrics=None,
            trace_ctx=SimpleNamespace(
                trace_slice_start=lambda *args, **kwargs: None,
                trace_slice_end=lambda *args, **kwargs: None,
            ),
            log=lambda **kwargs: None,
        )
        with (
            patch.object(
                gpu_worker_mod,
                "current_platform",
                SimpleNamespace(
                    is_cpu=lambda: True, is_mps=lambda: False, is_cuda=lambda: False
                ),
            ),
            patch.object(
                gpu_worker_mod,
                "get_replica_group",
                return_value=SimpleNamespace(world_size=replica_world_size),
            ),
        ):
            return worker.execute_forward([req])

    wrapped_rank0 = RuntimeError("outer")
    wrapped_rank0.__cause__ = rank0_exc.value
    for err in (rank0_exc.value, peer_exc.value, wrapped_rank0):
        with pytest.raises(
            gpu_worker_mod._FatalDistributedForward, match="mid-collective"
        ) as fatal_exc:
            _run_worker_raising(err, replica_world_size=4)
        assert fatal_exc.value.__cause__ is err

    single_rank_out = _run_worker_raising(rank0_exc.value, replica_world_size=1)
    assert (
        single_rank_out.error
        and "Triton GDN kernel failed to compile" in single_rank_out.error
    )

    # Pre-dispatch validation error (unsupported embed dtype) still broadcasts to all
    # SP ranks (including idle Ring peers) instead of aborting the replica.
    sp_msgs: list[dict] = []

    class _PreDispatchGroup:
        world_size = 4
        ulysses_world_size = 2
        ring_world_size = 2
        ulysses_group = object()
        rank_in_group = 0

        def broadcast_tensor_dict(self, payload, src=0):
            sp_msgs.append(payload)
            return payload

    bad_dtype_stage = base_encoding.Magi2BaseTextEncodingStage(
        _FailTPEncoder(0, RuntimeError("unreachable"), emb_dtype=torch.float64).eval(),
        tokenizer=None,
    )
    bad_dtype_stage._vision_capable_ranks = ()
    with (
        patch.object(
            base_encoding, "get_tp_sp_group", return_value=_PreDispatchGroup()
        ),
        patch.object(
            base_encoding, "get_local_torch_device", return_value=torch.device("cpu")
        ),
        patch.object(
            base_encoding,
            "_prompt_inputs",
            return_value=(
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                    "attention_mask": torch.ones((1, 4), dtype=torch.long),
                },
                1,
            ),
        ),
        pytest.raises(ValueError, match="Unsupported Qwen TP inputs_embeds dtype"),
    ):
        bad_dtype_stage.forward(
            SimpleNamespace(prompt="bad-dtype", extra={}, sampling_params=None),
            server_args=SimpleNamespace(),
        )
    assert len(sp_msgs) == 1 and "error" in sp_msgs[0]

    # 7) Ring SDMA agrees once on buffers/verification, skips steady-state votes,
    # leaves Ring=1 zero-overhead, and coordinates OOM / mismatch fallbacks.
    ring_barrier = threading.Barrier(2)
    ring_votes: list[torch.Tensor | None] = [None, None]
    vote_calls = [0, 0]
    tls_node = threading.local()

    def _ring_min_all_reduce(tensor: torch.Tensor, op=None, group=None):
        idx = tls_node.idx
        vote_calls[idx] += 1
        ring_votes[idx] = tensor.clone()
        ring_barrier.wait(timeout=5.0)
        merged = torch.minimum(ring_votes[0], ring_votes[1])
        ring_barrier.wait(timeout=5.0)
        tensor.copy_(merged)

    shared_ring_group = object()
    node_attns = [
        _Attention(
            arch,
            1,
            2,
            0,
            layer_idx=0,
            ring_group=shared_ring_group,
            ring_size=2,
            ring_rank=r,
        )
        for r in range(2)
    ]
    plan = sdma_a2a._PipelinePlan(
        batch=1,
        s_local=8,
        heads=(8, 2, 2),
        head_dim=16,
        replicated=(0, 0, 0),
        replicated_first=True,
        world=2,
        groups=2,
        group_sizes=(2, 2),
    )
    check_key = (("sdma_fused_gqa", plan, torch.bfloat16), ("sig",))
    check_ok = (("sdma_fused_gqa", plan, torch.bfloat16), ("sig_ok",))

    def _run_two_nodes(fn):
        out: list[object] = [None, None]
        errs: list[BaseException | None] = [None, None]

        def _worker(idx: int):
            tls_node.idx = idx
            try:
                out[idx] = fn(idx)
            except BaseException as exc:
                errs[idx] = exc

        ts = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
            assert not t.is_alive()
        for exc in errs:
            if exc is not None:
                raise exc
        return out

    fake_states = [sdma_a2a.SdmaA2AState(), sdma_a2a.SdmaA2AState()]
    for st in fake_states:
        st.inited = True
        st.group = object()

    def _make_allocators(st: sdma_a2a.SdmaA2AState, *, fail_send: bool = False):
        def _alloc_send(nbytes: int, device: torch.device) -> bool:
            if fail_send:
                return False
            if st._send_scratch is None or st._send_scratch.numel() < nbytes:
                st._send_scratch = torch.empty(nbytes, dtype=torch.uint8, device=device)
            return True

        def _alloc_recv(nbytes: int) -> bool:
            if st.recv is None or st.capacity < nbytes:
                st.recv = torch.empty(nbytes, dtype=torch.uint8)
                st.capacity = nbytes
            return True

        st._ensure_send_scratch = _alloc_send
        st._reserve = _alloc_recv

    _make_allocators(fake_states[0], fail_send=False)
    _make_allocators(fake_states[1], fail_send=True)  # Node 1 scratch OOM

    class _PerThreadSDMA:
        def __getattr__(self, name):
            return getattr(fake_states[tls_node.idx], name)

        def __setattr__(self, name, value):
            setattr(fake_states[tls_node.idx], name, value)

    with (
        patch.object(torch.distributed, "all_reduce", side_effect=_ring_min_all_reduce),
        patch.object(sdma_a2a, "SDMA_A2A", _PerThreadSDMA()),
    ):
        # Node 1 scratch OOM forces both nodes to fall back together without poisoning mismatched.
        res_oom = _run_two_nodes(
            lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                plan=plan,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
                check=check_key,
                buffers_ready=False,
            )
        )
        assert res_oom == [(False, True), (False, True)]
        assert check_key not in fake_states[0].mismatched
        assert check_key not in fake_states[1].mismatched

        # Asymmetric first-sight mismatch reconciles both nodes; subsequent calls skip voting.
        fake_states[0].verified.add(check_key)
        fake_states[1].mismatched.add(check_key)
        res_mm = _run_two_nodes(
            lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                plan=plan,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
                check=check_key,
                buffers_ready=True,
            )
        )
        assert res_mm == [(False, True), (False, True)]
        assert check_key not in fake_states[0].verified
        assert check_key in fake_states[0].mismatched
        assert check_key in fake_states[1].mismatched

        votes_before_cached_mm = list(vote_calls)
        res_mm_cached = _run_two_nodes(
            lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                plan=plan,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
                check=check_key,
                buffers_ready=True,
            )
        )
        assert res_mm_cached == [(False, True), (False, True)]
        assert vote_calls == votes_before_cached_mm

        # Steady-state reuse: once buffers & check are agreed, later layers do zero Ring votes.
        _make_allocators(fake_states[1], fail_send=False)
        res_first = _run_two_nodes(
            lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                plan=plan,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
                check=check_ok,
                buffers_ready=False,
            )
        )
        assert res_first == [(True, False), (True, False)]
        for st in fake_states:
            st.verified.add(check_ok)
        _run_two_nodes(
            lambda idx: node_attns[idx]._sync_ring_sdma_check(
                check_ok, torch.device("cpu")
            )
        )
        votes_after_first = list(vote_calls)
        for _ in range(3):
            res_steady = _run_two_nodes(
                lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                    plan=plan,
                    dtype=torch.bfloat16,
                    device=torch.device("cpu"),
                    check=check_ok,
                    buffers_ready=False,
                )
            )
            assert res_steady == [(True, True), (True, True)]
        assert vote_calls == votes_after_first

        # Verified and unverified fused callers with buffers_ready=True never rebuild _sdma_layout.
        check_fused = (("sdma_fused_gqa", plan, torch.bfloat16), ("sig_fused",))
        with patch.object(
            _Attention,
            "_sdma_layout",
            side_effect=AssertionError(
                "_sdma_layout must be skipped when buffers_ready=True"
            ),
        ):
            assert _run_two_nodes(
                lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                    plan=plan,
                    dtype=torch.bfloat16,
                    device=torch.device("cpu"),
                    check=check_ok,
                    buffers_ready=True,
                )
            ) == [(True, True), (True, True)]
            assert vote_calls == votes_after_first
            assert _run_two_nodes(
                lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                    plan=plan,
                    dtype=torch.bfloat16,
                    device=torch.device("cpu"),
                    check=check_fused,
                    buffers_ready=True,
                )
            ) == [(True, False), (True, False)]
        votes_after_first = list(vote_calls)

        # Dropping _send_scratch (as _release_denoising_workspaces does) re-triggers agreement.
        for st in fake_states:
            st._send_scratch = None
        res_after_drop = _run_two_nodes(
            lambda idx: node_attns[idx]._agree_ring_sdma_attempt(
                plan=plan,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
                check=check_ok,
                buffers_ready=False,
            )
        )
        assert res_after_drop == [(True, True), (True, True)]
        assert vote_calls == [v + 1 for v in votes_after_first]

        # _can_sdma_pipeline agrees once on Layer 0 and skips votes on steady-state layers.
        class _FakeCudaInput:
            is_cuda = True
            dtype = torch.bfloat16
            device = torch.device("cpu")

        for st in fake_states:
            st._send_scratch = None
            st._ring_agreements.clear()
        per_node_groups = [2, 2]
        per_node_sdma = [True, True]
        ready_calls = [0, 0]
        ready_results = [True, True]

        def _fake_sdma_ready(_group, *, opt_in: bool = False) -> bool:
            idx = tls_node.idx
            ready_calls[idx] += 1
            if not ready_results[idx]:
                fake_states[idx].failed = True
                return False
            return True

        def _run_can_case(
            *,
            groups: list[int],
            sdma_env: list[bool | None],
            ready: list[bool],
            expected: list[bool],
            tokens: int = 8,
        ) -> None:
            for st in fake_states:
                st.failed = False
                st._send_scratch = None
                st._ring_agreements.clear()
            per_node_groups[:] = groups
            per_node_sdma[:] = sdma_env
            ready_calls[:] = [0, 0]
            ready_results[:] = ready
            votes_before = list(vote_calls)
            assert (
                _run_two_nodes(
                    lambda idx: node_attns[idx]._can_sdma_pipeline(
                        _FakeCudaInput(), tokens
                    )
                )
                == expected
            )
            assert vote_calls == [v + 1 for v in votes_before]
            for _ in range(3):
                assert (
                    _run_two_nodes(
                        lambda idx: node_attns[idx]._can_sdma_pipeline(
                            _FakeCudaInput(), tokens
                        )
                    )
                    == expected
                )
            assert vote_calls == [v + 1 for v in votes_before]

        with (
            patch.object(current_platform, "is_rocm", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.dict(
                magi2_base_mod.envs.environment_variables,
                {
                    "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS": lambda: per_node_groups[
                        tls_node.idx
                    ],
                    "SGLANG_DIFFUSION_SDMA_A2A": lambda: per_node_sdma[tls_node.idx],
                },
            ),
            patch.object(sdma_a2a, "sdma_a2a_ready", side_effect=_fake_sdma_ready),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_group",
                return_value=SimpleNamespace(ulysses_group=object()),
            ),
            patch.object(_Attention, "_sdma_pipeline_plan", return_value=plan),
        ):
            _run_can_case(
                groups=[2, 2],
                sdma_env=[True, True],
                ready=[True, True],
                expected=[True, True],
            )

            # Asymmetric node-local SDMA opt-out (0 on node 0, default None on node 1)
            # agrees in one Ring vote without hanging, keeps node 1's SDMA healthy,
            # and caches the opt-out with zero steady-state votes.
            _run_can_case(
                groups=[2, 2],
                sdma_env=[False, None],
                ready=[True, True],
                expected=[False, False],
            )
            assert ready_calls[0] == 0
            assert not fake_states[0].failed and not fake_states[1].failed

            # Asymmetric pipeline group settings also agree once without hanging.
            _run_can_case(
                groups=[-1, 2],
                sdma_env=[None, None],
                ready=[True, True],
                expected=[False, False],
            )
            assert not fake_states[0].failed and not fake_states[1].failed

            # Remote SDMA init failure disables Ring attention on both nodes without
            # marking the healthy node's shared SDMA_A2A transport failed (so its local
            # MoE exchanges continue using SDMA).
            _run_can_case(
                groups=[2, 2],
                sdma_env=[None, None],
                ready=[True, False],
                expected=[False, False],
            )
            assert not fake_states[0].failed
            assert fake_states[1].failed

    # Ring=1 _try_sdma_pipeline skips all Ring agreement and stride bookkeeping.
    single_ring_attn = _Attention(arch, 1, 2, 0, layer_idx=0, ring_size=1)
    q1 = torch.zeros(1, 4, 8, 16)
    k1 = torch.zeros(1, 4, 2, 16)
    v1 = torch.zeros(1, 4, 2, 16)
    with (
        patch.object(
            single_ring_attn,
            "_agree_ring_sdma_attempt",
            side_effect=AssertionError(
                "Ring agreement must not run when ring_size == 1"
            ),
        ),
        patch.object(sdma_a2a.SDMA_A2A, "pipelined_attention", return_value=q1),
    ):
        assert (
            single_ring_attn._try_sdma_pipeline(q1, k1, v1, 8, sequential=lambda: q1)
            is q1
        )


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


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires CUDA",
)
@pytest.mark.parametrize("use_perm", [False, True])
@pytest.mark.parametrize("strided_lse", [False, True])
@pytest.mark.parametrize("valid_total", [(64, 64), (53, 64), (0, 16)])
@torch.inference_mode()
def test_magi2_sink_perm_head_gate_bitexact(use_perm, strided_lse, valid_total):
    """Fused single-rank sink + pad + perm + head gate must match the 2-kernel chain bit-for-bit."""
    from sglang.kernels.ops.diffusion import (
        magi2_sink_perm_head_gate,
        magi2_unmerge_perm_head_gate,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
        apply_attention_sink_and_pad,
    )

    valid, total = valid_total
    heads, head_dim = 64, 128
    gen = torch.Generator(device="cuda").manual_seed(17)
    out = torch.randn(
        (1, valid, heads, head_dim), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    if strided_lse:
        lse = torch.randn(
            (1, valid, heads), device="cuda", dtype=torch.float32, generator=gen
        ).transpose(1, 2)
    else:
        lse = torch.randn(
            (1, heads, valid), device="cuda", dtype=torch.float32, generator=gen
        )
    sinks = torch.randn((heads,), device="cuda", dtype=torch.float32, generator=gen)
    gate = torch.randn(
        (total, heads), device="cuda", dtype=torch.float32, generator=gen
    )
    perm = torch.randperm(total, device="cuda", generator=gen) if use_perm else None

    got = magi2_sink_perm_head_gate(out, lse, sinks, gate, perm, total_seqlen=total)
    if valid == 0:
        assert torch.equal(
            got, torch.zeros((total, heads * head_dim), device="cuda", dtype=out.dtype)
        )
        return
    ref = magi2_unmerge_perm_head_gate(
        apply_attention_sink_and_pad(out, lse, sinks, total),
        gate,
        perm,
        apply_sigmoid=True,
    )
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

        def _noop(*_a, **_kw):
            return None

        def _fake_stream():
            return SimpleNamespace(wait_stream=_noop, wait_event=_noop)

        def _fake_event():
            return SimpleNamespace(record=_noop, synchronize=_noop)

        fake_dev = SimpleNamespace(
            Stream=_fake_stream,
            Event=_fake_event,
            synchronize=_noop,
            empty_cache=_noop,
            is_available=lambda: True,
            current_device=lambda: 0,
            current_stream=_fake_stream,
            stream=lambda _s: nullcontext(),
        )
        monkeypatch.setattr(lw_manager.torch, "get_device_module", lambda: fake_dev)
        monkeypatch.setattr(lw_manager.current_platform, "device_type", "cpu")
    model.configure_layerwise_offload(
        server_args, pin_budget=pin_budget, component_name=component_name
    )
    return model.layerwise_offload_managers[0]


def _rand_split_lora_ab(arch, gen, device, *, rank: int = 4, scale: float = 0.25):
    lora_a = torch.randn((rank, arch.hidden_size), generator=gen, dtype=torch.bfloat16)
    lora_b = torch.randn(
        (arch.split_merge_intermediate_size, rank), generator=gen, dtype=torch.bfloat16
    )
    return (lora_a * scale).to(device), (lora_b * scale).to(device)


def _ipc_split_lora(
    updater, block_idx: int, lora_a, lora_b, *, rank: int = 4, shared_group=None
):
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        LORA_MERGE_WEIGHT_UPDATE_MODE,
    )

    key = f"block.layers.{block_idx}.mlp.split_linear"
    kwargs = {"shared_group": shared_group} if shared_group is not None else {}
    return updater.update_weights_from_tensor(
        named_tensors=[
            (f"{key}.lora_A.weight", lora_a),
            (f"{key}.lora_B.weight", lora_b),
        ],
        target_modules=["transformer"],
        weight_update_mode=LORA_MERGE_WEIGHT_UPDATE_MODE,
        lora_alpha=rank,
        lora_rank=rank,
        **kwargs,
    )


def _setup_startup_layerwise_lora(tmp_path, *, seed: int, pin_cpu_memory: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline, model, cfg, server_args = _build_inline_magi2_base_pipeline(
        tmp_path, lora_merge_mode="merge", device=torch.device("cpu")
    )
    server_args.pin_cpu_memory = pin_cpu_memory
    gen = torch.Generator().manual_seed(seed)
    x_cpu = torch.randn(
        (4, cfg.arch_config.hidden_size), generator=gen, dtype=torch.bfloat16
    )
    ids_cpu = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    pipeline.convert_to_lora_layers()
    qkv = pipeline.lora_layers["blocks.1.attention.linear_qkv"]
    path_a = _save_single_layer_lora(
        tmp_path / "startup_a.safetensors",
        "block.layers.1.attention.linear_qkv",
        qkv,
        torch.Generator().manual_seed(seed + 1),
        scale=0.25,
    )
    with torch.inference_mode():
        base_out_cpu = qkv(x_cpu, ids_cpu).clone()
    return (
        device,
        pipeline,
        model,
        server_args,
        qkv,
        path_a,
        x_cpu,
        ids_cpu,
        base_out_cpu,
    )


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
    in_f, rank, tp_size = 16, 4, 2
    parts = (8, 4, 4)  # local Q, K, V widths -> full per-modality out = 32
    local_out, full_out = sum(parts), tp_size * sum(parts)
    ids = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
    x = torch.randn((5, in_f), generator=gen, dtype=torch.float32)

    # Column-parallel TP=2 parity for both multi-modality (3) and shared (1) projections,
    # covering 2-D PEFT and 3-D per-modality LoRA in merged and dynamic modes.
    ref_lora = None
    for num_mod in (3, 1):
        full_w = torch.randn(
            (num_mod * full_out, in_f), generator=gen, dtype=torch.float32
        )
        ref_lin = Magi2ModalityLinear(in_f, full_out, num_modality=num_mod)
        ref_lin.weight.data.copy_(full_w)
        cur_ref = wrap_with_lora_layer(ref_lin, lora_rank=rank, lora_alpha=rank * 2)
        if num_mod == 3:
            ref_lora = cur_ref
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
        a_2d = torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * 0.2
        b_2d = (
            torch.randn((num_mod * full_out, rank), generator=gen, dtype=torch.float32)
            * 0.2
        )
        a_3d = (
            a_2d.unsqueeze(0)
            if num_mod == 1
            else torch.randn((num_mod, rank, in_f), generator=gen, dtype=torch.float32)
            * 0.2
        )
        b_3d = (
            b_2d.unsqueeze(0)
            if num_mod == 1
            else torch.randn(
                (num_mod, full_out, rank), generator=gen, dtype=torch.float32
            )
            * 0.2
        )
        mod_arg = ids if num_mod > 1 else None
        for lora_a, lora_b in ((a_2d, b_2d), (a_3d, b_3d)):
            for merge in (True, False):
                cur_ref.set_lora_weights(
                    lora_a,
                    lora_b,
                    strength=0.6,
                    clear_existing=True,
                    merge_weights=merge,
                )
                ref_y = cur_ref(x, mod_arg)
                rank_ys = []
                for sh in sharded_loras:
                    sh.set_lora_weights(
                        lora_a,
                        lora_b,
                        strength=0.6,
                        clear_existing=True,
                        merge_weights=merge,
                    )
                    rank_ys.append(sh(x, mod_arg))
                reassembled = torch.cat(
                    [
                        torch.cat(
                            [ry.split(parts, dim=-1)[sec] for ry in rank_ys], dim=-1
                        )
                        for sec in range(len(parts))
                    ],
                    dim=-1,
                )
                torch.testing.assert_close(reassembled, ref_y, rtol=1e-5, atol=1e-5)

    # Row-parallel linear_proj / down_proj TP=2 parity with output_offset.
    num_mod, full_row_in, row_out = 3, 16, 12
    local_row_in = full_row_in // tp_size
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
        partials = []
        for r, sh in enumerate(row_shards):
            sh.set_lora_weights(
                row_a,
                row_b,
                output_offset=row_off,
                clear_existing=True,
                merge_weights=merge,
            )
            partials.append(sh(x_row.chunk(tp_size, dim=-1)[r], ids))
        torch.testing.assert_close(sum(partials), ref_y, rtol=1e-5, atol=1e-5)

    # Multi-LoRA stacked dynamic vs merged parity on multi-modality layer.
    for idx, strength in enumerate((0.7, 0.4)):
        ref_lora.set_lora_weights(
            torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * 0.1,
            torch.randn((num_mod * full_out, rank), generator=gen, dtype=torch.float32)
            * 0.1,
            strength=strength,
            clear_existing=idx == 0,
            merge_weights=False,
        )
    multi_dyn = ref_lora(x, ids)
    ref_lora.merge_lora_weights()
    torch.testing.assert_close(multi_dyn, ref_lora(x, ids), rtol=1e-5, atol=1e-5)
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
    a2, b2 = torch.randn((2, 16)), torch.randn((16, 2))

    def _can_bcg(m):
        return Magi2BaseDenoisingStage._can_use_bcg(
            m,
            step_plan=object(),
            enable_breakable_cuda_graph=True,
            rollout=False,
            quality="lossless",
            cache_dit_enabled=False,
            device=torch.device("cpu"),
        )

    wrapped.set_lora_weights(a2, b2, merge_weights=True, clear_existing=True)
    assert mutate_calls >= 1 and _can_bcg(wrapped)
    wrapped.set_lora_weights(a2, b2, merge_weights=False, clear_existing=True)
    assert not _can_bcg(wrapped)

    fp8_lin = Magi2ModalityLinear(16, 16, num_modality=1)
    fp8_lin._w_fp8 = (torch.empty((1, 16, 16)), torch.ones((1, 1, 16)))
    fp8_lora = wrap_with_lora_layer(fp8_lin, lora_rank=2, lora_alpha=2)
    assert (
        fp8_lora.can_merge_base_weight is False
        and fp8_lora.merge_rounding_norms() is None
    )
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
    from sglang.multimodal_gen.runtime.post_training.weight_wire import SharedCudaWeight
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline, _, cfg, _ = _build_inline_magi2_base_pipeline(
        tmp_path, lora_merge_mode="dynamic", device=device
    )
    gen = torch.Generator().manual_seed(303)
    arch = cfg.arch_config
    src_a, src_b = _rand_split_lora_ab(arch, gen, device, scale=0.2)
    x = torch.randn((4, arch.hidden_size), generator=gen, dtype=torch.bfloat16).to(
        device
    )
    updater = WeightsUpdater(pipeline)

    ok, msg = _ipc_split_lora(updater, 1, src_a, src_b)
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
        torch.testing.assert_close(layer(x), before, rtol=0, atol=0)

    # Also guard rank-0 SharedCudaWeight whose materialize() returns the same-device handle.
    src_a2, src_b2 = _rand_split_lora_ab(arch, gen, device, scale=0.2)
    group = SimpleNamespace(
        world_size=1, rank_in_group=0, cpu_group=None, broadcast=lambda _t: None
    )
    current_dev_patch = patch.object(
        torch.cuda,
        "current_device",
        torch.cuda.current_device if torch.cuda.is_available() else (lambda: None),
    )
    with (
        current_dev_patch,
        patch(
            "sglang.multimodal_gen.runtime.post_training.weight_wire._check_workers",
            lambda *_a, **_kw: None,
        ),
    ):
        ok2, msg2 = _ipc_split_lora(
            updater,
            1,
            SharedCudaWeight(group, list(src_a2.shape), src_a2.dtype, src_a2, 0),
            SharedCudaWeight(group, list(src_b2.shape), src_b2.dtype, src_b2, 1),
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
        torch.testing.assert_close(layer(x), before2, rtol=0, atol=0)


def test_magi2_startup_merged_lora_unmerge_and_switch_after_layerwise_release(
    tmp_path, monkeypatch
):
    """Startup --lora-path wrappers bound during layerwise configure must unmerge and switch after release."""
    device, pipeline, model, server_args, qkv, path_a, x_cpu, ids_cpu, base_out_cpu = (
        _setup_startup_layerwise_lora(tmp_path, seed=404)
    )
    path_b = _save_single_layer_lora(
        tmp_path / "switch_b.safetensors",
        "block.layers.1.attention.linear_qkv",
        qkv,
        torch.Generator().manual_seed(22),
        scale=0.25,
    )
    pipeline.set_lora("ref_b", path_b, merge_mode="merge", cache_merged=False)
    with torch.inference_mode():
        expected_b_cpu = qkv(x_cpu, ids_cpu).clone()
    pipeline.unmerge_lora_weights()

    pipeline.set_lora("startup_a", path_a, merge_mode="merge", cache_merged=False)
    assert qkv.merged
    manager = _configure_layerwise_offload_for_test(monkeypatch, model, server_args)
    pipeline.device = device
    manager.release_all()
    assert qkv.base_layer.weight.numel() == 1 and qkv.can_merge_base_weight is True
    monkeypatch.setattr(
        model,
        "disable_offload",
        lambda: pytest.fail("layerwise LoRA must not call disable_offload()"),
    )

    x_dev, ids_dev = x_cpu.to(device), ids_cpu.to(device)
    pipeline.set_lora("switch_b", path_b, merge_mode="merge", cache_merged=False)
    manager.prefetch_layer(1, non_blocking=False)
    with torch.inference_mode():
        torch.testing.assert_close(
            qkv(x_dev, ids_dev).cpu(), expected_b_cpu, rtol=2e-2, atol=2e-2
        )

    manager.release_all()
    assert qkv.base_layer.weight.numel() == 1
    pipeline.unmerge_lora_weights()
    manager.prefetch_layer(1, non_blocking=False)
    with torch.inference_mode():
        torch.testing.assert_close(
            qkv(x_dev, ids_dev).cpu(), base_out_cpu, rtol=1e-2, atol=1e-2
        )


def test_magi2_ipc_lora_update_stays_layerwise_without_materializing_all_blocks(
    tmp_path, monkeypatch
):
    """A 1-layer IPC LoRA update on an offloaded MAGI-2 DiT must not materialize all blocks."""
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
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

    assert not pipeline.lora_initialized
    manager = _configure_layerwise_offload_for_test(monkeypatch, model, server_args)
    pipeline.device = device
    assert (
        len(manager._gpu_layers) <= 1
        and model.blocks[3].mlp.split_linear.weight.numel() == 1
    )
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

    lora_a, lora_b = _rand_split_lora_ab(arch, gen, device)
    updater = WeightsUpdater(pipeline)
    for mode in ("merge", "dynamic"):
        pipeline.server_args.lora_merge_mode = mode
        ok, msg = _ipc_split_lora(updater, 3, lora_a, lora_b)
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
    device, pipeline, model, server_args, qkv, path_a, x_cpu, ids_cpu, base_out_cpu = (
        _setup_startup_layerwise_lora(tmp_path, seed=606, pin_cpu_memory=use_cuda)
    )
    pipeline.set_lora("startup_a", path_a, merge_mode="merge", cache_merged=False)
    assert qkv.merged

    budget = HostPinBudget(available_bytes=MIN_HOST_RESERVE_BYTES + 128 * 1024 * 1024)
    manager = _configure_layerwise_offload_for_test(
        monkeypatch, model, server_args, pin_budget=budget, component_name="transformer"
    )
    pipeline.device = device
    manager.release_all()

    assert "_offload_root" not in qkv.base_layer._modules
    assert model not in qkv.base_layer.modules()
    assert "_packed_weight_cpu" not in vars(qkv.base_layer)
    assert has_offload_cpu_view(qkv.base_layer)

    old_storage = StorageWeakRef(
        manager._consolidated_cpu_weights[1][torch.bfloat16].untyped_storage()
    )
    if use_cuda:
        pinned_before = budget.committed_bytes
        assert pinned_before > 0
        model.set_layerwise_pinned_layers(((),))
        gc.collect()
        assert old_storage.expired() and budget.committed_bytes == 0
        assert budget.request(component_name="other", weight_bytes=pinned_before)
        budget.release(pinned_before)
        model.set_layerwise_pinned_layers(((1,),))
        assert budget.committed_bytes > 0
    else:
        manager._repack_layer_host_store(1, pinned=False)
        gc.collect()
        assert old_storage.expired()

    manager.release_all()
    pipeline.unmerge_lora_weights()
    manager.prefetch_layer(1, non_blocking=False)
    with torch.inference_mode():
        torch.testing.assert_close(
            qkv(x_cpu.to(device), ids_cpu.to(device)).cpu(),
            base_out_cpu,
            rtol=1e-2,
            atol=1e-2,
        )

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

    capture_weight_snapshot(model)
    model.to(device)
    pipeline.device = device
    assert "blocks.1.mlp.split_linear.weight" in (weight_snapshot(model) or {})

    lora_a, lora_b = _rand_split_lora_ab(arch, gen, device)
    updater = WeightsUpdater(pipeline)
    ok, msg = _ipc_split_lora(updater, 1, lora_a, lora_b)
    assert ok, msg
    assert pipeline.lora_initialized and weight_snapshot(model) is None
    with torch.inference_mode():
        adapted = model.blocks[1].mlp.split_linear(x).cpu()
    assert not torch.allclose(adapted, base_out, atol=1e-4, rtol=1e-4)

    # Subsequent snapshot captured after wrap uses base_layer.weight and also restores cleanly.
    capture_weight_snapshot(model)
    model.to(device)
    assert "blocks.1.mlp.split_linear.base_layer.weight" in (
        weight_snapshot(model) or {}
    )
    ok2, msg2 = _ipc_split_lora(updater, 1, lora_a * 2.0, lora_b)
    assert ok2, msg2
    assert weight_snapshot(model) is None


def _write_magi2_index(
    directory, weight_key: str, shard_name: str = "model-0.safetensors"
):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / shard_name).write_bytes(b"")
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {weight_key: shard_name}}), encoding="utf-8"
    )


def test_magi2_base_registry_detection_for_hf_repos_and_local_layouts(tmp_path):
    """Official HF repos and all three local layouts must resolve to Magi2BasePipeline."""
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )
    from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
    from sglang.multimodal_gen.registry import (
        get_model_info,
        get_non_diffusers_pipeline_name,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.server_args import prepare_server_args
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    get_model_info.cache_clear()
    for repo_id in (
        "sand-ai/MAGI-2",
        "RadixArk/MAGI-2-INT4",
        "mesmertech/MAGI-2-NVFP4",
    ):
        assert get_non_diffusers_pipeline_name(repo_id) == "Magi2BasePipeline"
        info = get_model_info(repo_id)
        assert info is not None
        assert info.pipeline_cls.pipeline_name == "Magi2BasePipeline"
        assert info.pipeline_config_cls is Magi2BasePipelineConfig
        assert info.sampling_param_cls is Magi2BaseSamplingParams

    assert get_non_diffusers_pipeline_name("sand-ai/MAGI-2-preview") == "Magi2Pipeline"

    # All three local layouts (assembled, INT4 snapshot even with -gptq dir name, flat NVFP4).
    assembled = tmp_path / "assembled"
    _write_magi2_index(assembled / "base", "block.layers.2.mlp.moe_mlp.W_gate_up")
    int4_root = tmp_path / "magi2-gptq"
    _write_magi2_index(
        int4_root / "v1" / "MAGI-2-int4" / "base",
        "block.layers.2.mlp.moe_mlp.experts.w13_q",
    )
    flat_nvfp4 = tmp_path / "flat-nvfp4"
    _write_magi2_index(flat_nvfp4, "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant")
    non_magi2 = tmp_path / "other-model"
    _write_magi2_index(non_magi2, "model.layers.0.mlp.gate_proj.weight")
    preview_like = tmp_path / "preview-like"
    _write_magi2_index(preview_like / "base", "block.layers.2.mlp.moe_mlp.W_gate")

    for layout in (assembled, int4_root, flat_nvfp4):
        assert get_non_diffusers_pipeline_name(str(layout)) == "Magi2BasePipeline"
        info = get_model_info(str(layout))
        assert info is not None and info.pipeline_config_cls is Magi2BasePipelineConfig
    assert get_non_diffusers_pipeline_name(str(non_magi2)) is None
    assert get_non_diffusers_pipeline_name(str(preview_like)) is None

    # CLI ServerArgs construction must work directly on all three official HF repo IDs.
    with (
        mock_cuda_platform(memory_gb=80),
        patch.object(
            current_platform, "get_device_name", return_value="NVIDIA H100 80GB HBM3"
        ),
        patch.object(current_platform, "device_shares_host_memory", return_value=False),
    ):
        for repo_id in (
            "sand-ai/MAGI-2",
            "RadixArk/MAGI-2-INT4",
            "mesmertech/MAGI-2-NVFP4",
        ):
            args = prepare_server_args(["--model-path", repo_id])
            assert isinstance(args.pipeline_config, Magi2BasePipelineConfig)
            assert args.model_path == repo_id


def test_magi2_base_root_download_and_component_resolution_priority(
    tmp_path, monkeypatch
):
    """Direct HF downloads narrow patterns; overrides beat local subdirs which beat HF companions."""
    from sglang.multimodal_gen.runtime.loader.checkpoints import magi2_base as ckpt
    from sglang.multimodal_gen.runtime.loader.weights import hub as hub_utils
    from sglang.multimodal_gen.runtime.server_args import prepare_server_args

    calls: list[tuple[str, list[str] | None, str | None]] = []

    def fake_download(repo_id, revision=None, allow_patterns=None, **_kwargs):
        calls.append((repo_id, allow_patterns, revision))
        snap = tmp_path / "hf_cache" / repo_id.replace("/", "--")
        snap.mkdir(parents=True, exist_ok=True)
        if repo_id == "RadixArk/MAGI-2-INT4":
            _write_magi2_index(
                snap / "v1" / "MAGI-2-int4" / "base",
                "block.layers.2.mlp.moe_mlp.experts.w13_q",
            )
        elif repo_id in ("sand-ai/MAGI-2", "mesmertech/MAGI-2-NVFP4"):
            _write_magi2_index(snap, "block.layers.2.mlp.moe_mlp.W_gate_up")
        elif repo_id == "Qwen/Qwen3.5-27B":
            _write_magi2_index(snap, "language_model.layers.0.mlp.gate_proj.weight")
            (snap / "config.json").write_text("{}", encoding="utf-8")
        elif repo_id == "sand-ai/MAGI-2-TurboVAED":
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"")
        elif repo_id == "custom-org/interrupted-magi2":
            if allow_patterns == ["model-missing.safetensors"]:
                (snap / "model-missing.safetensors").write_bytes(b"")
            else:
                (snap / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {
                            "weight_map": {
                                "block.layers.2.mlp.moe_mlp.W_gate_up": "model-missing.safetensors"
                            }
                        }
                    ),
                    encoding="utf-8",
                )
        return str(snap)

    monkeypatch.setattr(hub_utils, "maybe_download_model", fake_download)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.server_args.auto_tune.checkpoint_component_sizes",
        lambda *_a, **_kw: None,
    )

    # Local existing path never hits the network.
    local_root = tmp_path / "local_assembled"
    _write_magi2_index(local_root / "base", "block.layers.2.mlp.moe_mlp.W_gate_up")
    for subdir in ("text_encoder", "vae", "turbo_vae", "ear_vae"):
        (local_root / subdir).mkdir()
    assert ckpt.download_magi2_base_root(str(local_root)) == str(local_root)
    assert calls == []

    # Remote repo root allow_patterns skip samples/examples and require index files.
    int4_snap = ckpt.download_magi2_base_root("RadixArk/MAGI-2-INT4", revision="rev1")
    assert calls[-1][0] == "RadixArk/MAGI-2-INT4"
    assert calls[-1][2] == "rev1"
    assert "v1/MAGI-2-int4/base/*" in calls[-1][1]
    assert "v1/MAGI-2-int4/base/model.safetensors.index.json" in calls[-1][1]
    assert not any("samples" in p for p in calls[-1][1])

    ckpt.download_magi2_base_root("mesmertech/MAGI-2-NVFP4")
    assert calls[-1][0] == "mesmertech/MAGI-2-NVFP4"
    assert "SHA256SUMS" in calls[-1][1]
    assert "model.safetensors.index.json" in calls[-1][1]
    assert not any("examples" in p for p in calls[-1][1])

    ckpt.download_magi2_base_root("sand-ai/MAGI-2")
    assert calls[-1][0] == "sand-ai/MAGI-2"
    assert "model.safetensors.index.json" in calls[-1][1]

    # Interrupted snapshot with a missing indexed shard fetches only the missing shard.
    calls.clear()
    interrupted = ckpt.download_magi2_base_root("custom-org/interrupted-magi2")
    assert [c[:2] for c in calls] == [
        ("custom-org/interrupted-magi2", None),
        ("custom-org/interrupted-magi2", ["model-missing.safetensors"]),
    ]
    assert (
        tmp_path
        / "hf_cache"
        / "custom-org--interrupted-magi2"
        / "model-missing.safetensors"
    ).is_file()
    assert interrupted.endswith("custom-org--interrupted-magi2")

    # Priority 2: local assembled subdirs win over companion HF downloads (zero network).
    calls.clear()
    base_args = prepare_server_args(["--model-path", str(local_root)])
    for module_name, expected in (
        ("transformer", local_root / "base"),
        ("text_encoder", local_root / "text_encoder"),
        ("tokenizer", local_root / "text_encoder"),
        ("vae", local_root / "vae"),
        ("turbo_vae", local_root / "turbo_vae"),
        ("audio_vae", local_root / "ear_vae"),
    ):
        assert ckpt.resolve_magi2_base_component_path(
            str(local_root), base_args, module_name
        ) == str(expected)
    assert calls == []

    # Priority 3: HF snapshot without companion subdirs downloads narrow official companion repos.
    int4_args = prepare_server_args(["--model-path", "RadixArk/MAGI-2-INT4"])
    assert ckpt.resolve_magi2_base_component_path(
        int4_snap, int4_args, "transformer"
    ) == str(
        tmp_path / "hf_cache" / "RadixArk--MAGI-2-INT4" / "v1" / "MAGI-2-int4" / "base"
    )
    assert calls == []
    assert ckpt.resolve_magi2_base_component_path(
        int4_snap, int4_args, "text_encoder"
    ).endswith("Qwen--Qwen3.5-27B")
    assert calls[-1][0] == "Qwen/Qwen3.5-27B"
    assert "model.safetensors.index.json" in calls[-1][1]
    assert "config.json" in calls[-1][1]
    assert ckpt.resolve_magi2_base_component_path(
        int4_snap, int4_args, "tokenizer"
    ).endswith("Qwen--Qwen3.5-27B")
    assert ckpt.resolve_magi2_base_component_path(
        int4_snap, int4_args, "turbo_vae"
    ).endswith("sand-ai--MAGI-2-TurboVAED")
    assert calls[-1][:2] == (
        "sand-ai/MAGI-2-TurboVAED",
        ["config.json", "model.safetensors"],
    )
    assert ckpt.resolve_magi2_base_component_path(int4_snap, int4_args, "vae").endswith(
        "Wan-AI--Wan2.2-TI2V-5B"
    )
    assert calls[-1][:2] == ("Wan-AI/Wan2.2-TI2V-5B", ["Wan2.2_VAE.pth"])
    assert ckpt.resolve_magi2_base_component_path(
        int4_snap, int4_args, "audio_vae"
    ).endswith("earlab--EAR_VAE")
    assert calls[-1][:2] == ("earlab/EAR_VAE", ["pretrained_weight/ear_vae_44k.pyt"])

    # Priority 1: --component-paths overrides beat local subdirs; tokenizer inherits text_encoder.
    calls.clear()
    custom_te = tmp_path / "custom_qwen"
    custom_te.mkdir()
    custom_tok = tmp_path / "custom_tok"
    custom_tok.mkdir()
    override_args = prepare_server_args(
        [
            "--model-path",
            str(local_root),
            "--component-paths.text_encoder",
            str(custom_te),
        ]
    )
    assert ckpt.resolve_magi2_base_component_path(
        str(local_root), override_args, "text_encoder"
    ) == str(custom_te)
    assert ckpt.resolve_magi2_base_component_path(
        str(local_root), override_args, "tokenizer"
    ) == str(custom_te)
    assert calls == []

    explicit_tok_args = prepare_server_args(
        [
            "--model-path",
            str(local_root),
            "--component-paths.text_encoder",
            str(custom_te),
            "--component-paths.tokenizer",
            str(custom_tok),
        ]
    )
    assert ckpt.resolve_magi2_base_component_path(
        str(local_root), explicit_tok_args, "tokenizer"
    ) == str(custom_tok)


def test_magi2_base_modelslim_root_skip_and_wan_loader_overrides(tmp_path, monkeypatch):
    """Transformer overrides skip root downloads and preserve ModelSlim roots; Wan .pth & decoder-only local paths load cleanly."""
    from torch import nn

    from sglang.multimodal_gen.runtime.loader.checkpoints import magi2_base as ckpt
    from sglang.multimodal_gen.runtime.loader.component_loaders import (
        magi2_base_vae as vae_mod,
    )
    from sglang.multimodal_gen.runtime.loader.weights import hub as hub_utils
    from sglang.multimodal_gen.runtime.pipelines.magi2_base import Magi2BasePipeline
    from sglang.multimodal_gen.runtime.server_args import prepare_server_args
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    hub_calls: list[str] = []
    monkeypatch.setattr(
        hub_utils,
        "maybe_download_model",
        lambda repo_id, **_kw: hub_calls.append(repo_id) or str(tmp_path),
    )
    monkeypatch.setattr(
        vae_mod.Magi2BaseWanLoader,
        "target_device",
        staticmethod(lambda _cpu: torch.device("cpu")),
    )

    # 1. Explicit --component-paths.transformer skips unused root repo download and keeps
    # root-level ModelSlim quant_description.json intact for load_magi2_base_dit.
    modelslim_root = tmp_path / "modelslim_export"
    _write_magi2_index(modelslim_root / "base", "block.layers.2.mlp.moe_mlp.W_gate_up")
    (modelslim_root / "quant_description.json").write_text("{}", encoding="utf-8")
    with mock_cuda_platform(memory_gb=80):
        tx_override_args = prepare_server_args(
            [
                "--model-path",
                "RadixArk/MAGI-2-INT4",
                "--component-paths.transformer",
                str(modelslim_root),
            ]
        )
        pipe = Magi2BasePipeline(
            "RadixArk/MAGI-2-INT4",
            tx_override_args,
            loaded_modules={
                k: nn.Identity() for k in Magi2BasePipeline.component_loaders
            },
        )
        modelslim_direct_args = prepare_server_args(
            ["--model-path", str(modelslim_root)]
        )
    assert pipe.model_path == "RadixArk/MAGI-2-INT4"
    assert hub_calls == []
    assert ckpt.resolve_magi2_base_component_path(
        pipe.model_path, tx_override_args, "transformer"
    ) == str(modelslim_root)
    assert ckpt.resolve_magi2_base_component_path(
        str(modelslim_root), modelslim_direct_args, "transformer"
    ) == str(modelslim_root)
    assert ckpt.resolve_magi2_base_transformer_dir(modelslim_root) == (
        modelslim_root / "base"
    )

    # 2. Decoder-only assembled local checkpoint (no vae/) stays offline and returns _MissingWanEncoder.
    decoder_only = tmp_path / "decoder_only_local"
    _write_magi2_index(decoder_only / "base", "block.layers.2.mlp.moe_mlp.W_gate_up")
    for subdir in ("text_encoder", "turbo_vae", "ear_vae"):
        (decoder_only / subdir).mkdir()
    with mock_cuda_platform(memory_gb=80):
        decoder_only_args = prepare_server_args(["--model-path", str(decoder_only)])
        resolved_missing_vae = ckpt.resolve_magi2_base_component_path(
            str(decoder_only), decoder_only_args, "vae"
        )
        missing_vae, _ = vae_mod.Magi2BaseWanLoader().load(
            resolved_missing_vae, decoder_only_args, "vae", "diffusers"
        )
    assert resolved_missing_vae == str(decoder_only / "vae")
    assert hub_calls == []
    assert isinstance(missing_vae, vae_mod._MissingWanEncoder)

    # 3. Direct --component-paths.vae *.pth loads end-to-end through Magi2BaseWanLoader.load().
    class _TinyWanEncoder(nn.Module):
        def __init__(self, _config):
            super().__init__()
            self.quant_conv = nn.Linear(2, 2, bias=False)

    custom_vae_file = tmp_path / "custom_wan.pth"
    expected_weight = torch.full((2, 2), 3.0, dtype=torch.float32)
    torch.save(
        {"conv1.weight": expected_weight, "decoder.ignored": torch.zeros(1)},
        custom_vae_file,
    )
    with (
        mock_cuda_platform(memory_gb=80),
        patch.object(vae_mod, "Magi2WanEncoder", _TinyWanEncoder),
        patch.object(
            vae_mod.Magi2BaseWanLoader, "_post_load_optimize", lambda *_: None
        ),
    ):
        pth_args = prepare_server_args(
            [
                "--model-path",
                str(decoder_only),
                "--component-paths.vae",
                str(custom_vae_file),
            ]
        )
        resolved_vae_file = ckpt.resolve_magi2_base_component_path(
            str(decoder_only), pth_args, "vae"
        )
        loaded_vae, _ = vae_mod.Magi2BaseWanLoader().load(
            resolved_vae_file, pth_args, "vae", "diffusers"
        )
    assert resolved_vae_file == str(custom_vae_file)
    assert hub_calls == []
    assert isinstance(loaded_vae, _TinyWanEncoder)
    assert torch.equal(loaded_vae.quant_conv.weight.cpu(), expected_weight)

    # 4. Nonexistent explicit .pth override raises FileNotFoundError instead of _MissingWanEncoder.
    missing_pth = tmp_path / "does_not_exist.pth"
    with mock_cuda_platform(memory_gb=80):
        bad_override_args = prepare_server_args(
            [
                "--model-path",
                str(decoder_only),
                "--component-paths.vae",
                str(missing_pth),
            ]
        )
        resolved_bad_vae = ckpt.resolve_magi2_base_component_path(
            str(decoder_only), bad_override_args, "vae"
        )
        with pytest.raises(FileNotFoundError, match="does_not_exist.pth"):
            vae_mod.Magi2BaseWanLoader().load(
                resolved_bad_vae, bad_override_args, "vae", "diffusers"
            )
    assert hub_calls == []


def test_magi2_base_hub_cache_completeness_and_remote_subfolder_repair(
    tmp_path, monkeypatch
):
    """Real Hub cache checks must reject metadata-only companions and repair partial dense subfolders."""
    from pathlib import Path

    from huggingface_hub.utils import filter_repo_objects

    from sglang.multimodal_gen.runtime.loader.checkpoints import magi2_base as ckpt
    from sglang.multimodal_gen.runtime.loader.weights import hub as hub_utils
    from sglang.multimodal_gen.runtime.server_args import prepare_server_args

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.server_args.auto_tune.checkpoint_component_sizes",
        lambda *_a, **_kw: None,
    )

    remote_repos: dict[str, dict[str, bytes]] = {
        "Qwen/Qwen3.5-27B": {
            "config.json": b"{}",
            "tokenizer.json": b"{}",
            "tokenizer_config.json": b"{}",
            "preprocessor_config.json": b"{}",
            "model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "language_model.layers.0.mlp.gate_proj.weight": "model-00001.safetensors",
                        "language_model.layers.1.mlp.gate_proj.weight": "model-00002.safetensors",
                    }
                }
            ).encode("utf-8"),
            "model-00001.safetensors": b"q1",
            "model-00002.safetensors": b"q2",
        },
        "sand-ai/MAGI-2-TurboVAED": {
            "config.json": b"{}",
            "model.safetensors": b"turbo",
        },
        "RadixArk/MAGI-2-INT4": {
            "samples/demo.mp4": b"demo",
            "v1/MAGI-2-int4/base/model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "block.layers.2.mlp.moe_mlp.experts.w13_q": "model-00001.safetensors",
                        "block.layers.3.mlp.moe_mlp.experts.w13_q": "model-00002.safetensors",
                    }
                }
            ).encode("utf-8"),
            "v1/MAGI-2-int4/base/model-00001.safetensors": b"d1",
            "v1/MAGI-2-int4/base/model-00002.safetensors": b"d2",
        },
    }
    # Simulate an interrupted first online download omitting shard 2 for Qwen and INT4 dense.
    drop_on_first_online = {
        "Qwen/Qwen3.5-27B": {"model-00002.safetensors"},
        "RadixArk/MAGI-2-INT4": {"v1/MAGI-2-int4/base/model-00002.safetensors"},
    }
    online_seen: set[str] = set()
    snapshot_calls: list[tuple[str, bool, list[str] | None, str | None]] = []

    def snap_root(repo_id: str) -> Path:
        return tmp_path / "hub" / repo_id.replace("/", "--") / "snapshots" / "rev0"

    # Pre-seed partial caches:
    # 1. Qwen has only processor/config metadata (no weight index or shards).
    qwen_snap = snap_root("Qwen/Qwen3.5-27B")
    qwen_snap.mkdir(parents=True)
    for meta_file in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
    ):
        (qwen_snap / meta_file).write_bytes(b"{}")

    # 2. TurboVAED has only config.json (interrupted before model.safetensors).
    turbo_snap = snap_root("sand-ai/MAGI-2-TurboVAED")
    turbo_snap.mkdir(parents=True)
    (turbo_snap / "config.json").write_bytes(b"{}")

    # 3. RadixArk/MAGI-2-INT4 cache has only samples/demo.mp4 (missing dense subfolder).
    int4_snap = snap_root("RadixArk/MAGI-2-INT4")
    (int4_snap / "samples").mkdir(parents=True)
    (int4_snap / "samples" / "demo.mp4").write_bytes(b"demo")

    def fake_snapshot_download(
        repo_id,
        *,
        allow_patterns=None,
        local_files_only=False,
        revision=None,
        **_kwargs,
    ):
        snapshot_calls.append((repo_id, local_files_only, allow_patterns, revision))
        dest = snap_root(repo_id)
        if local_files_only:
            return str(dest)
        repo_files = remote_repos[repo_id]
        matched = list(
            filter_repo_objects(repo_files.keys(), allow_patterns=allow_patterns)
        )
        skipped = (
            drop_on_first_online.get(repo_id, set())
            if repo_id not in online_seen
            else set()
        )
        online_seen.add(repo_id)
        for rel in matched:
            if rel in skipped:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(repo_files[rel])
        return str(dest)

    monkeypatch.setattr(hub_utils, "snapshot_download", fake_snapshot_download)

    args = prepare_server_args(["--model-path", "RadixArk/MAGI-2-INT4"])

    # Metadata-only Qwen cache is rejected, weights downloaded, and missing shard 2 repaired.
    qwen_dir = Path(
        ckpt.resolve_magi2_base_component_path(str(int4_snap), args, "text_encoder")
    )
    assert (qwen_dir / "model.safetensors.index.json").is_file()
    assert (qwen_dir / "model-00001.safetensors").is_file()
    assert (qwen_dir / "model-00002.safetensors").is_file()
    assert any(
        repo == "Qwen/Qwen3.5-27B"
        and not local_only
        and pats == ["model-00002.safetensors"]
        and rev == "rev0"
        for repo, local_only, pats, rev in snapshot_calls
    )

    # Config-only TurboVAED cache is rejected and model.safetensors downloaded.
    turbo_dir = Path(
        ckpt.resolve_magi2_base_component_path(str(int4_snap), args, "turbo_vae")
    )
    assert (turbo_dir / "config.json").is_file()
    assert (turbo_dir / "model.safetensors").is_file()
    assert any(
        repo == "sand-ai/MAGI-2-TurboVAED" and not local_only
        for repo, local_only, _, _ in snapshot_calls
    )

    # Remote dense subfolder rejects partial RadixArk cache, fetches subfolder, and repairs shard 2.
    dense_dir = Path(
        ckpt.resolve_magi2_base_dense_dir("RadixArk/MAGI-2-INT4/v1/MAGI-2-int4/base")
    )
    assert dense_dir == int4_snap / "v1" / "MAGI-2-int4" / "base"
    assert (dense_dir / "model.safetensors.index.json").is_file()
    assert (dense_dir / "model-00001.safetensors").is_file()
    assert (dense_dir / "model-00002.safetensors").is_file()
    assert any(
        repo == "RadixArk/MAGI-2-INT4"
        and not local_only
        and pats == ["v1/MAGI-2-int4/base/model-00002.safetensors"]
        and rev == "rev0"
        for repo, local_only, pats, rev in snapshot_calls
    )


def test_magi2_base_audio_stats_vae_files_and_dense_dir_resolution(
    tmp_path, monkeypatch
):
    """audio_latent_stats, direct VAE weight files, and local dense_dir must resolve across all layouts."""
    from sglang.multimodal_gen.runtime.loader.checkpoints import magi2_base as ckpt
    from sglang.multimodal_gen.runtime.loader.weights import hub as hub_utils
    from sglang.multimodal_gen.runtime.server_args import prepare_server_args

    downloads: list[tuple[str, list[str] | None]] = []

    def fake_download(repo_id, revision=None, allow_patterns=None, **_kwargs):
        del revision
        downloads.append((repo_id, allow_patterns))
        snap = tmp_path / "dl" / repo_id.replace("/", "--")
        snap.mkdir(parents=True, exist_ok=True)
        if allow_patterns == ["audio_latent_stats.safetensors"]:
            (snap / "audio_latent_stats.safetensors").write_bytes(b"stats")
        return str(snap)

    monkeypatch.setattr(hub_utils, "maybe_download_model", fake_download)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.server_args.auto_tune.checkpoint_component_sizes",
        lambda *_a, **_kw: None,
    )

    # Classic assembled dir: <root>/ear_vae + <root>/base/audio_latent_stats.safetensors.
    assembled = tmp_path / "assembled"
    _write_magi2_index(assembled / "base", "block.layers.2.mlp.moe_mlp.W_gate_up")
    classic_stats = assembled / "base" / "audio_latent_stats.safetensors"
    classic_stats.write_bytes(b"classic")
    ear_classic = assembled / "ear_vae"
    (ear_classic / "pretrained_weight").mkdir(parents=True)
    ear_file = ear_classic / "pretrained_weight" / "ear_vae_44k.pyt"
    ear_file.write_bytes(b"ear")
    assert ckpt.resolve_magi2_base_audio_stats_path(ear_classic) == classic_stats
    assert ckpt.resolve_magi2_base_audio_stats_path(ear_file) == classic_stats
    assert ckpt.resolve_magi2_base_ear_vae_file(ear_classic) == ear_file
    assert ckpt.resolve_magi2_base_ear_vae_file(ear_file) == ear_file
    assert (
        ckpt.resolve_magi2_base_ear_vae_file(ear_classic / "pretrained_weight")
        == ear_file
    )
    assert downloads == []

    # Separate audio_vae dir + flat transformer root (e.g. sand-ai/MAGI-2 or mesmertech/MAGI-2-NVFP4).
    separate_ear = tmp_path / "standalone_ear"
    separate_ear.mkdir()
    flat_root = tmp_path / "flat_nvfp4"
    _write_magi2_index(flat_root, "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant")
    flat_stats = flat_root / "audio_latent_stats.safetensors"
    flat_stats.write_bytes(b"flat")
    flat_args = prepare_server_args(
        [
            "--model-path",
            str(flat_root),
            "--component-paths.audio_vae",
            str(separate_ear),
        ]
    )
    assert (
        ckpt.resolve_magi2_base_audio_stats_path(separate_ear, server_args=flat_args)
        == flat_stats
    )
    assert downloads == []

    # Cached remote HF repo (e.g. mesmertech/MAGI-2-NVFP4) finds its own stats without hitting sand-ai/MAGI-2.
    cached_nvfp4_stats = tmp_path / "cached_nvfp4_audio_stats.safetensors"
    cached_nvfp4_stats.write_bytes(b"nvfp4")
    monkeypatch.setattr(
        "huggingface_hub.try_to_load_from_cache",
        lambda repo_id, filename, revision=None: (
            str(cached_nvfp4_stats)
            if repo_id == "mesmertech/MAGI-2-NVFP4"
            and filename == "audio_latent_stats.safetensors"
            else None
        ),
    )
    remote_nvfp4_args = prepare_server_args(["--model-path", "mesmertech/MAGI-2-NVFP4"])
    assert (
        ckpt.resolve_magi2_base_audio_stats_path(
            separate_ear, server_args=remote_nvfp4_args
        )
        == cached_nvfp4_stats
    )
    assert downloads == []

    # Colocated stats inside ear_vae dir wins over HF fallback when transformer omits stats.
    int4_root = tmp_path / "int4_local"
    _write_magi2_index(
        int4_root / "v1" / "MAGI-2-int4" / "base",
        "block.layers.2.mlp.moe_mlp.experts.w13_q",
    )
    int4_args = prepare_server_args(["--model-path", str(int4_root)])
    colocated_ear = tmp_path / "colocated_ear"
    colocated_ear.mkdir()
    colocated_stats = colocated_ear / "audio_latent_stats.safetensors"
    colocated_stats.write_bytes(b"colocated")
    assert (
        ckpt.resolve_magi2_base_audio_stats_path(colocated_ear, server_args=int4_args)
        == colocated_stats
    )
    assert downloads == []

    # INT4 without stats anywhere downloads ONLY audio_latent_stats.safetensors from sand-ai/MAGI-2.
    empty_ear = tmp_path / "empty_ear"
    empty_ear.mkdir()
    fallback_stats = ckpt.resolve_magi2_base_audio_stats_path(
        empty_ear, server_args=int4_args
    )
    assert fallback_stats.is_file()
    assert fallback_stats.name == "audio_latent_stats.safetensors"
    assert downloads == [("sand-ai/MAGI-2", ["audio_latent_stats.safetensors"])]

    # Local dense_dir resolution handles nested INT4 root directly without hitting the Hub.
    assert ckpt.resolve_magi2_base_dense_dir(str(int4_root)) == str(
        int4_root / "v1" / "MAGI-2-int4" / "base"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
def test_direct_ep_kernel_bit_exact_ep2_ep4_ep8():
    """Verify 0-ULP bit-exact _put_u64 gather & scatter across EP2/EP4/EP8 and odd T."""
    from sglang.kernels.ops.diffusion.layout.magi2_ep8_triton import (
        _put_u64,
        _select_put_tile,
    )

    dev = torch.device("cuda")
    for ep_size in (2, 4, 8):
        local_heads = 16 // ep_size
        head_dim = 512
        w_loc = local_heads * head_dim
        w_loc_u64 = w_loc // 4
        rb, cb, nw = _select_put_tile(w_loc_u64)
        for rows in (1, 2, 3, 5, 73, 1025):
            xs = [
                torch.randint(
                    -32768, 32768, (rows, 8192), dtype=torch.int16, device=dev
                ).view(torch.bfloat16)
                for _ in range(ep_size)
            ]
            bufs = [
                torch.zeros((rows, 8192), dtype=torch.bfloat16, device=dev)
                for _ in range(ep_size)
            ]
            peers = torch.tensor(
                [b.data_ptr() for b in bufs], dtype=torch.int64, device=dev
            )
            n_row_tiles = (rows + rb - 1) // rb
            grid = (min(256, n_row_tiles * (w_loc_u64 // cb) * ep_size),)
            for r in range(ep_size):
                _put_u64[grid](
                    xs[r],
                    peers,
                    r,
                    rows,
                    ep_size,
                    w_loc_u64,
                    False,
                    rb,
                    cb,
                    num_warps=nw,
                )
            torch.cuda.synchronize()
            packed = [
                x.view(rows, ep_size, local_heads, head_dim)
                .transpose(0, 1)
                .contiguous()
                for x in xs
            ]
            for p in range(ep_size):
                ref_owned = torch.stack(
                    [packed[r][p] for r in range(ep_size)], dim=0
                ).view(rows * ep_size, local_heads, head_dim)
                got_owned = bufs[p].view(rows * ep_size, local_heads, head_dim)
                assert torch.equal(
                    got_owned.view(torch.int16), ref_owned.view(torch.int16)
                ), f"EP{ep_size} gather mismatch rows={rows} peer={p}"

            owned_in = [
                b.clone().view(rows * ep_size, local_heads, head_dim) for b in bufs
            ]
            bufs_out = [
                torch.zeros((rows, 8192), dtype=torch.bfloat16, device=dev)
                for _ in range(ep_size)
            ]
            peers_out = torch.tensor(
                [b.data_ptr() for b in bufs_out], dtype=torch.int64, device=dev
            )
            for r in range(ep_size):
                _put_u64[grid](
                    owned_in[r],
                    peers_out,
                    r,
                    rows,
                    ep_size,
                    w_loc_u64,
                    True,
                    rb,
                    cb,
                    num_warps=nw,
                )
            torch.cuda.synchronize()
            for r in range(ep_size):
                assert torch.equal(
                    bufs_out[r].view(torch.int16), xs[r].view(torch.int16)
                ), f"EP{ep_size} scatter mismatch rows={rows} rank={r}"


def test_direct_ep_exchange_guards_and_mounting():
    """Verify EP2/EP4/EP8 validation, shared mounting on Magi2BaseDiT, and exact SM allowlist."""
    from sglang.kernels.ops.diffusion import Magi2DirectEPExchange, Magi2EP8Exchange
    from sglang.kernels.ops.diffusion.common import platform as diff_platform
    from sglang.multimodal_gen.runtime.models.dits import magi2_moe

    fake_group = object()
    for bad_size in (1, 3, 6):
        with (
            patch("torch.distributed.get_world_size", return_value=bad_size),
            patch("torch.distributed.get_rank", return_value=0),
            pytest.raises(ValueError),
        ):
            Magi2DirectEPExchange(fake_group)

    with (
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        pytest.raises(ValueError),
    ):
        Magi2EP8Exchange(fake_group)

    cfg = _tiny()
    cfg.arch_config.num_layers = 4
    cfg.arch_config.mm_layers = (0, 3)
    cfg.arch_config.moe_layers = (1, 2)
    cfg.arch_config.moe_num_heads = 4
    cfg.arch_config.split_merge_intermediate_size = 256
    with (
        patch.object(torch.version, "cuda", "12.8"),
        patch.object(torch.version, "hip", None),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        model = Magi2BaseDiT(cfg, ep_group=fake_group)
    ex1 = model.blocks[1].mlp.moe_mlp.direct_ep
    ex2 = model.blocks[2].mlp.moe_mlp.direct_ep
    assert isinstance(ex1, Magi2DirectEPExchange)
    assert ex1 is ex2

    moe = model.blocks[1].mlp.moe_mlp
    x_ten = torch.empty((16, 256), dtype=torch.bfloat16)
    with (
        torch.no_grad(),
        patch.object(torch.version, "hip", None),
        patch(
            "torch.distributed.get_backend",
            return_value=torch.distributed.Backend.NCCL,
        ),
        patch("torch.distributed.all_reduce"),
        patch.object(magi2_moe, "_exchange_group_is_nvlink", return_value=True),
    ):
        for cap, expected in (
            ((9, 0), True),
            ((10, 0), True),
            ((10, 3), True),
            ((8, 0), False),
            ((8, 9), False),
            ((12, 0), False),
        ):
            magi2_moe._direct_ep_supported.cache_clear()
            with patch.object(
                diff_platform, "cuda_device_capability", return_value=cap
            ):
                assert moe._can_direct_ep(x_ten) is expected

        magi2_moe._direct_ep_supported.cache_clear()
        with (
            patch.object(torch.version, "hip", "6.3.0"),
            patch.object(diff_platform, "cuda_device_capability", return_value=(9, 0)),
        ):
            assert not moe._can_direct_ep(x_ten)
    magi2_moe._direct_ep_supported.cache_clear()


def test_direct_ep_asymmetric_rank_alloc_failure_coordinates_fallback():
    """Asymmetric rank-local failure must coordinate via MIN all_reduce before rendezvous."""
    import sys

    from sglang.kernels.ops.diffusion import Magi2DirectEPExchange

    fake_group = object()
    with (
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", side_effect=[0, 1]),
    ):
        exch_r0 = Magi2DirectEPExchange(fake_group, num_heads=4, head_dim=64)
        exch_r1 = Magi2DirectEPExchange(fake_group, num_heads=4, head_dim=64)

    rendezvous_calls = 0

    def _fake_empty(shape, *, dtype, device):
        # Rank 0 allocates locally, rank 1 hits local OOM.
        if current_rank[0] == 1:
            raise RuntimeError("simulated rank-1 symmetric OOM")
        return torch.empty(shape, dtype=dtype, device=device)

    def _fake_rendezvous(buf, group):
        nonlocal rendezvous_calls
        rendezvous_calls += 1
        raise AssertionError("rendezvous must not run when any rank failed allocation")

    fake_sym = SimpleNamespace(empty=_fake_empty, rendezvous=_fake_rendezvous)
    votes: list[int] = []
    current_rank = [0]

    def _collect_vote(tensor, *, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        assert group is fake_group
        votes.append(int(tensor.item()))
        tensor.fill_(0)  # MIN across rank 0 (1) and rank 1 (0) is 0.

    with (
        patch.dict(sys.modules, {"torch.distributed._symmetric_memory": fake_sym}),
        patch.object(torch.distributed, "_symmetric_memory", fake_sym, create=True),
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace()),
        patch.object(
            torch.cuda,
            "Stream",
            return_value=SimpleNamespace(device=torch.device("cpu")),
        ),
        patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=132),
        ),
        patch("torch.distributed.all_reduce", side_effect=_collect_vote),
    ):
        current_rank[0] = 0
        ok0 = exch_r0.ensure_reserved(16, torch.device("cpu"))
        current_rank[0] = 1
        ok1 = exch_r1.ensure_reserved(16, torch.device("cpu"))

    assert votes == [1, 0]
    assert rendezvous_calls == 0
    assert not ok0 and not ok1
    assert exch_r0._unavailable and exch_r1._unavailable
    assert exch_r0.buffer is None and exch_r1.buffer is None


def test_direct_ep_pinned_graph_allocations_released_on_eviction():
    """Growing sequence lengths release old symmetric buffers as soon as captured graphs evict."""
    import gc
    import sys
    import weakref

    from sglang.kernels.ops.diffusion import Magi2DirectEPExchange

    class _FakeGraphOwner:
        def __init__(self):
            self._segments = [object()]

        def reset(self):
            self._segments.clear()

    class _FakeHandle:
        def __init__(self, buf):
            self._buf = buf
            self.barriers = 0

        def barrier(self, channel: int = 0):
            self.barriers += 1

        def get_buffer(self, peer: int, shape, dtype):
            return self._buf

    fake_group = object()
    with (
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        exch = Magi2DirectEPExchange(fake_group, num_heads=4, head_dim=64)

    fake_sym = SimpleNamespace(
        empty=lambda shape, *, dtype, device: torch.empty(
            shape, dtype=dtype, device=device
        ),
        rendezvous=lambda buf, group: _FakeHandle(buf),
    )
    fake_stream = SimpleNamespace(
        device=torch.device("cpu"),
        synchronize=lambda: None,
        wait_stream=lambda other: None,
    )

    with (
        patch.dict(sys.modules, {"torch.distributed._symmetric_memory": fake_sym}),
        patch.object(torch.distributed, "_symmetric_memory", fake_sym, create=True),
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        patch.object(torch.cuda, "Stream", return_value=fake_stream),
        patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=132),
        ),
        patch("torch.distributed.all_reduce"),
    ):
        # 1. Eager growth without graph capture never retains old buffers.
        assert exch.ensure_reserved(8, torch.device("cpu"))
        ref_r8 = weakref.ref(exch.buffer)
        assert exch.ensure_reserved(16, torch.device("cpu"))
        gc.collect()
        assert ref_r8() is None
        assert len(exch._pinned_graph_allocations) == 0

        # 2. Capture graph G1 on rows=16, then grow to rows=32 while G1 is live.
        g1 = _FakeGraphOwner()
        exch._record_graph_capture(g1)
        ref_r16 = weakref.ref(exch.buffer)
        assert exch.ensure_reserved(32, torch.device("cpu"))
        assert len(exch._pinned_graph_allocations) == 1
        assert ref_r16() is not None  # Safe: G1 still references rows=16 buffer.

        # 3. Capture graph G2 on rows=32, grow to rows=64, then evict G1 (GC) & reset G2.
        g2 = _FakeGraphOwner()
        exch._record_graph_capture(g2)
        ref_r32 = weakref.ref(exch.buffer)
        assert exch.ensure_reserved(64, torch.device("cpu"))
        assert len(exch._pinned_graph_allocations) == 2

        # Evicting G1 immediately releases rows=16 buffer via weakref callback, keeping G2's.
        del g1
        gc.collect()
        assert len(exch._pinned_graph_allocations) == 1
        assert ref_r16() is None
        assert ref_r32() is not None

        # Resetting G2's segments (like BCG _drop_entry / BreakableCUDAGraph.reset) releases rows=32.
        g2.reset()
        assert exch.prune_graph_allocations() == 1
        gc.collect()
        assert len(exch._pinned_graph_allocations) == 0
        assert ref_r32() is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
def test_cuda_moe_workspace_reuse_and_clear():
    """Verify per-(device, stream) CUDA MoE workspace reuse and release."""
    from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
        _MOE_WORKSPACES,
        _get_moe_workspace,
        clear_moe_workspace,
    )

    dev = torch.device("cuda")
    clear_moe_workspace()
    try:
        ws1 = _get_moe_workspace(dev)
        ws1["probe"] = torch.empty((16,), dtype=torch.int32, device=dev)
        ws2 = _get_moe_workspace(dev)
        assert ws1 is ws2 and "probe" in ws2
        clear_moe_workspace()
        assert len(_MOE_WORKSPACES) == 0
    finally:
        clear_moe_workspace()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("seq_len", [1, 64, 384, 777])
@torch.inference_mode()
def test_magi2_asym_triton_merge_and_partial_rope_bitexact(seq_len):
    """Verify 0-ULP Triton merge_two_lse_with_sink, apply_partial_rope, and Split-KV selector."""
    from sglang.multimodal_gen.runtime.models.dits.magi2_base import (
        _SPLIT_KV_CUDA_CAPS,
        _auto_split_kv_num_splits,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        apply_partial_rope,
        magi2_merge_two_lse_with_sink,
    )

    gen = torch.Generator(device="cuda").manual_seed(43 + seq_len)
    heads, head_dim = 16, 128
    o_a = torch.randn(
        (1, seq_len, heads, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    o_b = torch.randn(
        (1, seq_len, heads, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    lse_a = torch.randn(
        (1, heads, seq_len), device="cuda", dtype=torch.float32, generator=gen
    )
    lse_b = torch.randn(
        (1, heads, seq_len), device="cuda", dtype=torch.float32, generator=gen
    )
    lse_a[0, 0, 0] = float("-inf")
    lse_b[0, 0, 0] = float("-inf")
    sink = torch.randn((heads,), device="cuda", dtype=torch.float32, generator=gen)

    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )
    with set_forward_context(0, None, forward_batch=exact_batch, quality="exact"):
        ref_merge = magi2_merge_two_lse_with_sink(o_a, lse_a, o_b, lse_b, sink)
    with set_forward_context(0, None, forward_batch=lossless_batch, quality="lossless"):
        got_merge = magi2_merge_two_lse_with_sink(o_a, lse_a, o_b, lse_b, sink)
    assert torch.equal(got_merge, ref_merge)

    x_rope = torch.randn(
        (seq_len, heads, head_dim), device="cuda", dtype=torch.float32, generator=gen
    )
    angles = torch.randn(
        (seq_len, 48), device="cuda", dtype=torch.float32, generator=gen
    )
    cos, sin = angles.cos(), angles.sin()
    with set_forward_context(0, None, forward_batch=exact_batch, quality="exact"):
        ref_rope = apply_partial_rope(x_rope, cos, sin, out_dtype=torch.bfloat16)
    with set_forward_context(0, None, forward_batch=lossless_batch, quality="lossless"):
        got_rope = apply_partial_rope(x_rope, cos, sin, out_dtype=torch.bfloat16)
    assert torch.equal(got_rope, ref_rope)

    # Split-KV selector: short query against long KV splits on exact SM90/SM10x/SM110, never on short KV.
    q_short = torch.empty((1, 256, 16, 128), device="cuda", dtype=torch.bfloat16)
    k_long = torch.empty((1, 65536, 2, 128), device="cuda", dtype=torch.bfloat16)
    k_short = torch.empty((1, 1024, 2, 128), device="cuda", dtype=torch.bfloat16)
    assert _auto_split_kv_num_splits(q_short, k_short) == 1
    cap = tuple(int(v) for v in torch.cuda.get_device_capability())
    if cap in _SPLIT_KV_CUDA_CAPS:
        assert _auto_split_kv_num_splits(q_short, k_long) > 1
    else:
        assert _auto_split_kv_num_splits(q_short, k_long) == 1


def test_should_warmup_magi2_vae_on_load_isolates_rocm_env(monkeypatch):
    """NVIDIA CUDA VAE load warmup must not consult SGLANG_MAGI2_ROCM_VAE_WARMUP."""
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import (
        should_warmup_magi2_vae_on_load,
    )

    assert not should_warmup_magi2_vae_on_load(torch.device("cpu"))
    with patch.object(torch.cuda, "is_available", return_value=True):
        monkeypatch.setenv("SGLANG_MAGI2_ROCM_VAE_WARMUP", "0")
        with patch.object(torch.version, "hip", None):
            assert should_warmup_magi2_vae_on_load(torch.device("cuda", 0))
        with patch.object(torch.version, "hip", "6.3.0"):
            assert not should_warmup_magi2_vae_on_load(torch.device("cuda", 0))
        monkeypatch.setenv("SGLANG_MAGI2_ROCM_VAE_WARMUP", "1")
        with patch.object(torch.version, "hip", "6.3.0"):
            assert should_warmup_magi2_vae_on_load(torch.device("cuda", 0))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@torch.inference_mode()
def test_magi2_refiner_sm90_plus_and_turbo_upsample_cuda_fold():
    """Verify SM90+ refiner unlock and CUDA folded TurboVAE upsample parity + exact gate."""
    from sglang.kernels.ops.diffusion.common.magi2_cuda import (
        REFINER_CUDA_CAPS,
        can_use_magi2_refiner_cuda,
    )
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        VaeFastPathGate,
        register_vae_fast_path_gate,
        use_vae_decode_quality,
    )
    from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import (
        Magi2TurboUpsample,
    )

    x_ref = torch.empty((16, 4096), device="cuda", dtype=torch.bfloat16)
    assert can_use_magi2_refiner_cuda(x_ref) is (
        torch.cuda.get_device_capability() in REFINER_CUDA_CAPS
    )

    gen = torch.Generator(device="cuda").manual_seed(67)
    up = (
        Magi2TurboUpsample(dim=128, temporal=False)
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    up.resample[1].weight.copy_(
        torch.randn(
            up.resample[1].weight.shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        * 0.05
    )
    up.resample[1].bias.copy_(
        torch.randn(
            up.resample[1].bias.shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        * 0.1
    )
    x = torch.randn(
        (1, 128, 2, 16, 16), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    ref = up(x, is_first_chunk=True)

    gate = VaeFastPathGate()
    gate.enabled = True
    gate.high = True
    up._gpu_fast_gate = gate
    register_vae_fast_path_gate(up, gate)
    up.resample[1].weight.data = up.resample[1].weight.data.to(
        memory_format=torch.channels_last
    )
    x_ndhwc = x.permute(0, 2, 3, 4, 1).contiguous().permute(0, 4, 1, 2, 3)

    got = up(x_ndhwc, is_first_chunk=True)
    assert up._sgl_folded is not None
    mse = (got.float() - ref.float()).pow(2).mean().item()
    assert mse < 1e-4

    # _apply clears cached folded weights cleanly.
    up.to(dtype=torch.bfloat16)
    assert up._sgl_folded is None

    # quality="exact" bypasses NHWC folded fast path without populating _sgl_folded.
    with use_vae_decode_quality(up, "exact"):
        got_exact = up(x_ndhwc, is_first_chunk=True)
    assert up._sgl_folded is None
    assert (got_exact.float() - ref.float()).abs().max().item() < 1e-2
