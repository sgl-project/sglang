# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 video default-on online AdaLN and its 5 safety guards."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs import minimax_h3 as video_config
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    DEFAULT_ONLINE_ADALN_HOST_CACHE_GB,
    FastH3OmniPipelineConfig,
    FastH3PipelineConfig,
    MiniMaxH3PipelineConfig,
    PiH3PipelineConfig,
    PikaH3FlexPipelineConfig,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
    _check_minimax_h3_online_adaln_compat,
)
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    _validate_gguf_runtime_support,
)
from sglang.multimodal_gen.runtime.models.dits import minimax_h3_adaln_cache
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    MiniMaxH3AdalnCache,
    has_native_adaln_weights,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_SIGMAS_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    minimax_h3_denoise_loop,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.timestep_preparation import (
    MiniMaxH3TimestepPreparationStage,
)
from sglang.multimodal_gen.runtime.platforms.interface import Platform, PlatformEnum
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.server_args import server_args as args_module
from sglang.multimodal_gen.test.unit.test_minimax_h3_denoise_loop import (
    _branch as _video_branch,
)
from sglang.multimodal_gen.test.unit.test_minimax_h3_image_server_args import (
    SimulatedCUDA,
    SimulatedROCm,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")

_ARCH = MiniMaxH3DiTArchConfig(
    num_layers=4,
    hidden_size=4,
    time_embed_dim=3,
)
_BLOCK_WIDTH = 6 * MINIMAX_H3_ADALN_MODALITY_NUM * _ARCH.hidden_size
_FINAL_WIDTH = 2 * _ARCH.hidden_size
_PAGE_BYTES = (_ARCH.num_layers * _BLOCK_WIDTH + _FINAL_WIDTH) * 2


class _SimulatedCPU(Platform):
    _enum = PlatformEnum.CPU
    device_name = "CPU-test-simulated-CPU"
    device_type = "cpu"


def _weights_fill(*shape: int, scale: float = 1.0) -> torch.Tensor:
    values = torch.arange(int(torch.tensor(shape).prod()), dtype=torch.float32)
    return (((values % 13) - 6) * 0.01 * scale).reshape(shape).bfloat16()


def _write_native_weights(path: Path, *, num_layers: int = _ARCH.num_layers) -> None:
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        prefix = f"blocks.{layer}.adaln_proj.linear"
        tensors[f"{prefix}.weight"] = _weights_fill(
            _BLOCK_WIDTH, _ARCH.time_embed_dim, scale=1.0 + 0.1 * layer
        )
        tensors[f"{prefix}.bias"] = _weights_fill(_BLOCK_WIDTH, scale=1.0 + 0.1 * layer)
    prefix = "final_layer.adaln_proj.linear"
    tensors[f"{prefix}.weight"] = _weights_fill(
        _FINAL_WIDTH, _ARCH.time_embed_dim, scale=2.0
    )
    tensors[f"{prefix}.bias"] = _weights_fill(_FINAL_WIDTH, scale=2.0)
    save_file(tensors, path)


def _embed(timesteps: torch.Tensor) -> torch.Tensor:
    return timesteps[:, None].expand(-1, _ARCH.time_embed_dim).bfloat16()


@pytest.fixture
def make_video_server(monkeypatch, tmp_path):
    from sglang.multimodal_gen.runtime.layers.attention import selector as attn_selector

    def make(
        memory_gib: float = 140,
        *,
        config=None,
        platform_cls=SimulatedCUDA,
        **kwargs,
    ):
        platform = (
            platform_cls(memory_gib)
            if platform_cls is not _SimulatedCPU
            else _SimulatedCPU()
        )
        for module in (args_module, auto_tune_module, video_config):
            monkeypatch.setattr(module, "current_platform", platform)
        if platform_cls is SimulatedROCm:
            monkeypatch.setattr(
                attn_selector, "get_attn_backend", lambda *a, **kw: object()
            )
        return ServerArgs(
            model_path=str(tmp_path / "not-a-model-no-weights"),
            pipeline_config=MiniMaxH3PipelineConfig() if config is None else config,
            log_level="error",
            output_path=str(tmp_path / "outputs"),
            input_save_path=str(tmp_path / "inputs"),
            **kwargs,
        )

    return make


@pytest.mark.parametrize("platform_cls", [SimulatedCUDA, SimulatedROCm])
@pytest.mark.parametrize("performance_mode", ["auto", "speed"])
def test_video_default_enables_online_adaln_and_caps_host_tier(
    make_video_server, platform_cls, performance_mode
):
    args = make_video_server(
        140, platform_cls=platform_cls, performance_mode=performance_mode
    )
    assert args.minimax_h3_adaln_online is True
    assert args.minimax_h3_adaln_online_auto is True
    assert args.minimax_h3_adaln_host_cache_gb == DEFAULT_ONLINE_ADALN_HOST_CACHE_GB

    disabled = make_video_server(
        140,
        platform_cls=platform_cls,
        performance_mode=performance_mode,
        minimax_h3_adaln_online=False,
    )
    assert disabled.minimax_h3_adaln_online is False
    assert disabled.minimax_h3_adaln_online_auto is False

    explicit = make_video_server(
        140,
        platform_cls=platform_cls,
        performance_mode=performance_mode,
        minimax_h3_adaln_online=True,
    )
    assert explicit.minimax_h3_adaln_online is True
    assert explicit.minimax_h3_adaln_online_auto is False


def test_dual_dit_splits_default_host_tier_to_keep_8gb_per_rank_cap(make_video_server):
    # Both resident (268 GiB) and component-offloaded (140 GiB) dual-DiT
    # servers enable online AdaLN and split the 8 GB/rank default to 4 GB each.
    for memory_gib in (268, 140):
        args = make_video_server(memory_gib, model_variant="fl2va+ref2va", num_gpus=2)
        assert args.minimax_h3_adaln_online is True
        assert args.minimax_h3_adaln_host_cache_gb == pytest.approx(
            DEFAULT_ONLINE_ADALN_HOST_CACHE_GB / 2
        )

    # Explicit user host budget still wins.
    custom = make_video_server(
        268,
        model_variant="fl2va+ref2va",
        num_gpus=2,
        minimax_h3_adaln_host_cache_gb=2.5,
    )
    assert custom.minimax_h3_adaln_host_cache_gb == pytest.approx(2.5)


@pytest.mark.parametrize(
    "config_cls,expected",
    [
        (FastH3PipelineConfig, True),
        (FastH3OmniPipelineConfig, True),
        (PikaH3FlexPipelineConfig, False),
        (PiH3PipelineConfig, False),
    ],
)
def test_subclasses_opt_in_or_out_of_auto_online_adaln(
    make_video_server, config_cls, expected
):
    args = make_video_server(140, config=config_cls())
    assert args.minimax_h3_adaln_online is expected
    assert args.minimax_h3_adaln_online_auto is expected


@pytest.mark.parametrize(
    "memory_gib,kwargs",
    [
        # Layerwise offload on smaller GPUs only keeps 1 layer (~0.48 GiB) on
        # GPU; auto-enabling the 2.30 GiB slab would increase peak VRAM.
        (80, {}),
        (140, {"component_residency": "transformer=layerwise-offload"}),
        (140, {"performance_mode": "manual"}),
        (140, {"minimax_h3_adaln_cache_path": "/tmp/adaln.safetensors"}),
        (140, {"lora_path": "/tmp/adapter.safetensors"}),
        (140, {"allow_request_lora_paths": True}),
        (140, {"use_fsdp_inference": True, "num_gpus": 2}),
        (140, {"comfyui_mode": True}),
        (140, {"quantization": "int8"}),
        (140, {"transformer_weights_path": "/tmp/model.gguf"}),
    ],
)
def test_incompatible_or_layerwise_configs_do_not_auto_enable(
    make_video_server, memory_gib, kwargs
):
    args = make_video_server(memory_gib, **kwargs)
    assert args.minimax_h3_adaln_online is False
    assert args.minimax_h3_adaln_online_auto is False


def test_cpu_platform_does_not_auto_enable(make_video_server):
    args = make_video_server(platform_cls=_SimulatedCPU)
    assert args.minimax_h3_adaln_online is False


def test_gguf_validation_falls_back_when_auto_but_rejects_explicit(make_video_server):
    auto_args = make_video_server(140)
    assert auto_args.minimax_h3_adaln_online is True
    assert auto_args.minimax_h3_adaln_online_auto is True
    _validate_gguf_runtime_support(auto_args, component_name="transformer")
    assert auto_args.minimax_h3_adaln_online is False
    assert auto_args.minimax_h3_adaln_online_auto is False

    explicit_args = make_video_server(140, minimax_h3_adaln_online=True)
    with pytest.raises(ValueError, match="GGUF transformer"):
        _validate_gguf_runtime_support(explicit_args, component_name="transformer")


def test_checkpoint_compat_checks_all_incompatible_variants(tmp_path):
    native_file = tmp_path / "native.safetensors"
    _write_native_weights(native_file)
    other_file = tmp_path / "other.safetensors"
    save_file({"unrelated.weight": torch.zeros(1)}, other_file)

    assert has_native_adaln_weights([str(native_file)]) is True
    assert has_native_adaln_weights([str(other_file)]) is False

    good_arch = MiniMaxH3DiTArchConfig()
    good_quant = SimpleNamespace(gguf_file=None, runtime_quant_config=None)
    assert _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=True,
        arch_config=good_arch,
        quant_spec=good_quant,
        safetensors_list=[str(native_file)],
    ) == (None, "")

    # Diffusers layout
    diffusers_arch = MiniMaxH3DiTArchConfig(checkpoint_uses_diffusers_layout=True)
    reason, err = _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=True,
        arch_config=diffusers_arch,
        quant_spec=good_quant,
        safetensors_list=[str(native_file)],
    )
    assert reason == "Diffusers-layout checkpoint" and "Diffusers-layout" in err

    # Pruned AdaLN curve
    pruned_arch = MiniMaxH3DiTArchConfig(adaln_curve_grid=64)
    reason, err = _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=True,
        arch_config=pruned_arch,
        quant_spec=good_quant,
        safetensors_list=[str(native_file)],
    )
    assert reason == "pruned AdaLN curve checkpoint" and "pruned curve" in err

    # Serialized quantization
    serialized_fp8 = SimpleNamespace(
        get_name=lambda: "fp8", is_checkpoint_fp8_serialized=True
    )
    reason, err = _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=True,
        arch_config=good_arch,
        quant_spec=SimpleNamespace(gguf_file=None, runtime_quant_config=serialized_fp8),
        safetensors_list=[str(native_file)],
    )
    assert reason is not None and "online" in err

    # Online FP8 remains compatible
    online_fp8 = SimpleNamespace(
        get_name=lambda: "fp8", is_checkpoint_fp8_serialized=False
    )
    assert _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=True,
        arch_config=good_arch,
        quant_spec=SimpleNamespace(gguf_file=None, runtime_quant_config=online_fp8),
        safetensors_list=[str(native_file)],
    ) == (None, "")

    # Missing native adaln_proj tensors
    reason, err = _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=True,
        arch_config=good_arch,
        quant_spec=good_quant,
        safetensors_list=[str(other_file)],
    )
    assert reason is not None and "native adaln_proj" in err


@pytest.mark.parametrize("sp_size", [2, 4, 6])
def test_sp_layer_sharding_matches_single_rank_bit_exactly(
    tmp_path, monkeypatch, sp_size
):
    weight_path = tmp_path / "model.safetensors"
    _write_native_weights(weight_path)
    plans = [torch.tensor([0.125, 0.5]), torch.tensor([0.75, 0.999])]

    ref = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(weight_path)], max_plans=4, max_plan_width=2
    )
    ref.load(torch.device("cpu"))
    ref.build(plans, embed=_embed)

    # Simulate sp_size independent rank caches sharing one synchronous broadcast
    # medium, verifying each rank reads ONLY its sharded layers and finishes
    # bit-identical to the sp_size=1 reference.
    caches = []
    for _ in range(sp_size):
        cache = MiniMaxH3AdalnCache(
            _ARCH, weight_files=[str(weight_path)], max_plans=4, max_plan_width=2
        )
        cache.load(torch.device("cpu"))
        caches.append(cache)

    reads_by_rank: list[list[str]] = [[] for _ in range(sp_size)]
    real_safe_open = minimax_h3_adaln_cache.safe_open

    class _TrackingHandle:
        def __init__(self, inner, rank: int):
            self._inner = inner
            self._rank = rank

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def keys(self):
            return self._inner.keys()

        def get_tensor(self, name: str):
            reads_by_rank[self._rank].append(name)
            return self._inner.get_tensor(name)

    # Phase 1: run each rank's projection and record its owned broadcasts
    layer_payloads: dict[int, torch.Tensor] = {}
    final_payload: list[torch.Tensor] = []

    class _TwoPassSPGroup:
        def __init__(self, rank: int):
            self._rank = rank
            self._call = 0

        def broadcast(self, tensor: torch.Tensor, src: int = 0):
            call = self._call
            self._call += 1
            if call < _ARCH.num_layers:
                if self._rank == src:
                    layer_payloads[call] = tensor.clone()
            else:
                if self._rank == src:
                    final_payload.append(tensor.clone())
            return tensor

    for rank in range(sp_size):
        monkeypatch.setattr(
            minimax_h3_adaln_cache,
            "_get_sp_shard_context",
            lambda r=rank: (sp_size, r, _TwoPassSPGroup(r)),
        )
        monkeypatch.setattr(
            minimax_h3_adaln_cache,
            "safe_open",
            lambda f, framework="pt", device="cpu", r=rank: _TrackingHandle(
                real_safe_open(f, framework=framework, device=device), r
            ),
        )
        caches[rank].build(plans, embed=_embed)

    # Verify strict layer sharding: no weight tensor was read by two ranks.
    all_reads = [name for rank_reads in reads_by_rank for name in rank_reads]
    assert len(all_reads) == len(set(all_reads))
    for rank in range(sp_size):
        expected_layers = set(range(rank, _ARCH.num_layers, sp_size))
        for name in reads_by_rank[rank]:
            if name.startswith("blocks."):
                layer_idx = int(name.split(".")[1])
                assert layer_idx in expected_layers
            else:
                assert rank == 0 and name.startswith("final_layer.")

    # Replay the captured broadcasts into fresh caches to verify end-to-end
    # bit-exactness across all ranks.
    class _ReplaySPGroup:
        def __init__(self, rank: int):
            self._rank = rank
            self._call = 0

        def broadcast(self, tensor: torch.Tensor, src: int = 0):
            call = self._call
            self._call += 1
            if call < _ARCH.num_layers:
                if self._rank != src:
                    tensor.copy_(layer_payloads[call])
            else:
                if self._rank != src:
                    tensor.copy_(final_payload[0])
            return tensor

    for rank in range(sp_size):
        cache = MiniMaxH3AdalnCache(
            _ARCH, weight_files=[str(weight_path)], max_plans=4, max_plan_width=2
        )
        cache.load(torch.device("cpu"))
        monkeypatch.setattr(
            minimax_h3_adaln_cache,
            "_get_sp_shard_context",
            lambda r=rank: (sp_size, r, _ReplaySPGroup(r)),
        )
        monkeypatch.setattr(minimax_h3_adaln_cache, "safe_open", real_safe_open)
        cache.build(plans, embed=_embed)
        ref_slots = ref.resolve_slots(plans)
        got_slots = cache.resolve_slots(plans)
        assert torch.equal(cache.block_params[got_slots], ref.block_params[ref_slots])
        assert torch.equal(cache.final_params[got_slots], ref.final_params[ref_slots])


def test_chunked_denoise_loop_supports_steps_above_max_plans_and_hits_host_tier(
    tmp_path,
):
    weight_path = tmp_path / "model.safetensors"
    _write_native_weights(weight_path)
    branch = _video_branch("t2va")

    class _CacheModel:
        def __init__(self, cache: MiniMaxH3AdalnCache):
            self.adaln_cache = cache
            self.seen_block_params: list[torch.Tensor] = []

        def prepare_adaln_plans(self, step_timesteps):
            self.adaln_cache.build(step_timesteps, embed=_embed)
            return self.adaln_cache.resolve_slots(step_timesteps)

        def __call__(self, **kwargs):
            slot = kwargs["adaln_cache_slot"]
            length = kwargs["unique_timesteps"].numel()
            # Snapshot actual AdaLN params read at this step so we prove exact
            # bit parity across chunked vs unchunked execution.
            self.seen_block_params.append(
                self.adaln_cache.block_params[int(slot), :length].clone()
            )
            return (
                torch.zeros(int(branch.update_mask.sum()), 96),
                torch.zeros(branch.audio_pos.numel(), 32),
            )

    sigmas_v = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]  # 5 steps > max_plans=2
    sigmas_a = [1.0, 0.75, 0.5, 0.3, 0.1, 0.0]

    # Reference: single unchunked pass with max_plans=8
    ref_cache = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(weight_path)], max_plans=8, max_plan_width=2
    )
    ref_cache.load(torch.device("cpu"))
    ref_model = _CacheModel(ref_cache)
    minimax_h3_denoise_loop(
        model=ref_model,
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=sigmas_v,
        sigmas_audio=sigmas_a,
        device=torch.device("cpu"),
    )

    # Chunked: max_plans=2 (3 chunks: 2 + 2 + 1) + pinned host tier
    chunk_cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(weight_path)],
        max_plans=2,
        max_plan_width=2,
        host_cache_bytes=64 * _PAGE_BYTES,
    )
    chunk_cache.load(torch.device("cpu"))
    chunk_model = _CacheModel(chunk_cache)
    minimax_h3_denoise_loop(
        model=chunk_model,
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=sigmas_v,
        sigmas_audio=sigmas_a,
        device=torch.device("cpu"),
    )
    assert len(chunk_model.seen_block_params) == 5
    for got, want in zip(chunk_model.seen_block_params, ref_model.seen_block_params):
        assert torch.equal(got, want)
    rebuilds_after_first = chunk_cache.rebuilds
    assert rebuilds_after_first == 3

    # Second identical 5-step request swaps every chunk from the host tier with
    # zero additional checkpoint rebuild passes.
    chunk_model.seen_block_params.clear()
    minimax_h3_denoise_loop(
        model=chunk_model,
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=sigmas_v,
        sigmas_audio=sigmas_a,
        device=torch.device("cpu"),
    )
    assert chunk_cache.rebuilds == rebuilds_after_first
    assert chunk_cache.stats.host_hit_plans >= 4
    for got, want in zip(chunk_model.seen_block_params, ref_model.seen_block_params):
        assert torch.equal(got, want)


def test_video_warmup_prewarms_full_serving_schedule_in_one_pass(tmp_path):
    weight_path = tmp_path / "model.safetensors"
    _write_native_weights(weight_path)
    branch = _video_branch("t2va")

    stage = MiniMaxH3TimestepPreparationStage(
        sigma_shift_scales={"video": 12.0, "audio": 3.0}
    )
    plan = SimpleNamespace(
        output_modality="video",
        task="t2va",
        flow_shift=None,
        audio_flow_shift=None,
        default_flow_shift=12.0,
        default_audio_flow_shift=3.0,
    )
    warmup_batch = SimpleNamespace(
        num_inference_steps=1,
        is_warmup=True,
        extra={},
        sigmas=None,
        timesteps=None,
    )
    stage._generate_sigmas_from_plan(warmup_batch, plan)
    sigmas = warmup_batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]
    assert len(sigmas["video"]) == 2
    assert len(sigmas["full_video"]) == 51
    assert len(sigmas["full_audio"]) == 51

    cache = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(weight_path)], max_plans=64, max_plan_width=2
    )
    cache.load(torch.device("cpu"))
    forward_calls = 0

    class _Model:
        adaln_cache = cache

        def prepare_adaln_plans(self, step_timesteps):
            cache.build(step_timesteps, embed=_embed)
            return cache.resolve_slots(step_timesteps)

        def __call__(self, **_kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return (
                torch.zeros(int(branch.update_mask.sum()), 96),
                torch.zeros(branch.audio_pos.numel(), 32),
            )

    # Warmup runs only 1 DiT forward while filling all 50 default serving plans
    # in one checkpoint rebuild pass.
    minimax_h3_denoise_loop(
        model=_Model(),
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=sigmas["video"],
        sigmas_audio=sigmas["audio"],
        adaln_prewarm_sigmas_video=sigmas["full_video"],
        adaln_prewarm_sigmas_audio=sigmas["full_audio"],
        device=torch.device("cpu"),
    )
    assert forward_calls == 1
    assert cache.rebuilds == 1

    # First real 50-step request hits 50/50 GPU slab plans with ZERO checkpoint reads!
    forward_calls = 0
    minimax_h3_denoise_loop(
        model=_Model(),
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=sigmas["full_video"],
        sigmas_audio=sigmas["full_audio"],
        device=torch.device("cpu"),
    )
    assert forward_calls == 50
    assert cache.rebuilds == 1
    assert cache.stats.gpu_hit_plans == 50
