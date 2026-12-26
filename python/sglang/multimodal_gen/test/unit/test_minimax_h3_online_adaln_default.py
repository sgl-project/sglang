# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 video default-on online AdaLN and its safety guards."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs import minimax_h3 as video_config
from sglang.multimodal_gen.configs.pipeline_configs import minimax_h3_vdn as vdn_config
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    DEFAULT_ONLINE_ADALN_HOST_CACHE_GB,
    FastH3OmniPipelineConfig,
    FastH3PipelineConfig,
    MiniMaxH3PipelineConfig,
    PiH3PipelineConfig,
    PikaH3FlexPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_vdn import (
    VDNH3PipelineConfig,
)
from sglang.multimodal_gen.runtime.cache.conditioning import (
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.distributed import (
    group_coordinator,
    parallel_state,
)
from sglang.multimodal_gen.runtime.loader import transformer_load_utils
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
    validate_native_adaln_weights,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY,
    MINIMAX_H3_SIGMAS_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    minimax_h3_denoise_loop,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.timestep_preparation import (
    MiniMaxH3TimestepPreparationStage,
)
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    Platform,
    PlatformEnum,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.server_args import server_args as args_module
from sglang.multimodal_gen.test.unit.test_minimax_h3_adaln_cache import (
    _ARCH,
    _BLOCK_WIDTH,
    _FINAL_WIDTH,
    _PAGE_BYTES,
    _cache_mode_model,
    _embed,
    _weights_fill,
    _write_online_weights,
)
from sglang.multimodal_gen.test.unit.test_minimax_h3_denoise_loop import (
    _branch as _video_branch,
)
from sglang.multimodal_gen.test.unit.test_minimax_h3_image_server_args import (
    SimulatedCUDA,
    SimulatedROCm,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


class _SimulatedCPU(Platform):
    _enum = PlatformEnum.CPU
    device_name = "CPU-test-simulated-CPU"
    device_type = "cpu"


class _SimulatedBlackwell(SimulatedCUDA):
    device_name = "CPU-test-simulated-Blackwell"

    def is_blackwell(self) -> bool:
        return True


def _write_bf16_weights(
    path: Path, *, num_layers: int = _ARCH.num_layers, omit: str | None = None
) -> None:
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        prefix = f"blocks.{layer}.adaln_proj.linear"
        scale = 1.0 + 0.1 * layer
        tensors[f"{prefix}.weight"] = _weights_fill(
            _BLOCK_WIDTH, _ARCH.time_embed_dim, scale=scale
        ).bfloat16()
        tensors[f"{prefix}.bias"] = _weights_fill(_BLOCK_WIDTH, scale=scale).bfloat16()
    prefix = "final_layer.adaln_proj.linear"
    tensors[f"{prefix}.weight"] = _weights_fill(
        _FINAL_WIDTH, _ARCH.time_embed_dim, scale=2.0
    ).bfloat16()
    tensors[f"{prefix}.bias"] = _weights_fill(_FINAL_WIDTH, scale=2.0).bfloat16()
    if omit is not None:
        tensors.pop(omit)
    save_file(tensors, path)


def _embed_bf16(timesteps: torch.Tensor) -> torch.Tensor:
    return _embed(timesteps).bfloat16()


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
        for module in (
            args_module,
            auto_tune_module,
            video_config,
            vdn_config,
            transformer_load_utils,
        ):
            monkeypatch.setattr(module, "current_platform", platform)
        # Simulated-platform tests should never hit the host platform's
        # attention backend registry (e.g. ROCm rejects HYBRID_WINDOW_ATTN_H3
        # when testing _SimulatedBlackwell).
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
        # Servers exposing admin weight-mutation routes preserve resident mode
        # by default so /update_weights_from_tensor and adaln_proj LoRAs work.
        (140, {"admin_api_key": "test-admin-key"}),
        (140, {"lora_path": "/tmp/adapter.safetensors"}),
        (140, {"allow_request_lora_paths": True}),
        (140, {"use_fsdp_inference": True, "num_gpus": 2}),
        (140, {"comfyui_mode": True}),
        # Any quantization keeps resident AdaLN quantization by default.
        (140, {"quantization": "int8"}),
        (140, {"quantization": "fp8"}),
        (140, {"quantization": "mxfp8"}),
        (140, {"component_quantizations": {"transformer": "fp8"}}),
        (
            140,
            {
                "quantization": "fp8",
                "quantization_overrides": ["blocks.0.*=convrot_int8"],
            },
        ),
        (140, {"transformer_weights_path": "/tmp/model.gguf"}),
    ],
)
def test_incompatible_or_layerwise_configs_do_not_auto_enable(
    make_video_server, memory_gib, kwargs
):
    args = make_video_server(memory_gib, **kwargs)
    assert args.minimax_h3_adaln_online is False
    assert args.minimax_h3_adaln_online_auto is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantization": "fp8"},
        {"admin_api_key": "test-admin-key"},
    ],
)
def test_explicit_online_adaln_still_honors_user_opt_in(make_video_server, kwargs):
    args = make_video_server(140, minimax_h3_adaln_online=True, **kwargs)
    assert args.minimax_h3_adaln_online is True
    assert args.minimax_h3_adaln_online_auto is False


def test_vdn_h3_blackwell_default_mxfp8_does_not_auto_enable(
    make_video_server, monkeypatch
):
    # Resolve hybrid_window_attn_h3 without requiring CUDA backend registration.
    monkeypatch.setattr(
        VDNH3PipelineConfig,
        "resolve_transformer_attention_backend",
        lambda self, sa: AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3,
    )
    args = make_video_server(
        268,
        config=VDNH3PipelineConfig(),
        platform_cls=_SimulatedBlackwell,
    )
    assert args.quantization == "mxfp8"
    assert args.minimax_h3_adaln_online is False
    assert args.minimax_h3_adaln_online_auto is False

    # Opting out of MXFP8 (bf16) leaves VDN-H3 unquantized so auto-enable applies.
    bf16_args = make_video_server(
        268,
        config=VDNH3PipelineConfig(),
        platform_cls=_SimulatedBlackwell,
        quantization="bf16",
    )
    assert bf16_args.quantization is None
    assert bf16_args.minimax_h3_adaln_online is True
    assert bf16_args.minimax_h3_adaln_online_auto is True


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


def test_checkpoint_compat_validates_layout_quant_and_full_adaln_headers(tmp_path):
    native_file = tmp_path / "native.safetensors"
    _write_bf16_weights(native_file)
    fp32_file = tmp_path / "fp32.safetensors"
    _write_online_weights(fp32_file, scale=1.0)
    other_file = tmp_path / "other.safetensors"
    save_file({"unrelated.weight": torch.zeros(1)}, other_file)

    assert has_native_adaln_weights([str(native_file)]) is True
    assert has_native_adaln_weights([str(other_file)]) is False

    good_quant = SimpleNamespace(gguf_file=None, runtime_quant_config=None)
    for weight_file in (native_file, fp32_file):
        assert _check_minimax_h3_online_adaln_compat(
            is_minimax_h3=True,
            adaln_cache_path=None,
            lora_path=None,
            adaln_online_auto=True,
            arch_config=_ARCH,
            quant_spec=good_quant,
            safetensors_list=[str(weight_file)],
        ) == (None, "")

    # Diffusers layout
    diffusers_arch = MiniMaxH3DiTArchConfig(
        num_layers=_ARCH.num_layers,
        hidden_size=_ARCH.hidden_size,
        time_embed_dim=_ARCH.time_embed_dim,
        checkpoint_uses_diffusers_layout=True,
    )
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
    pruned_arch = MiniMaxH3DiTArchConfig(
        num_layers=_ARCH.num_layers,
        hidden_size=_ARCH.hidden_size,
        time_embed_dim=_ARCH.time_embed_dim,
        adaln_curve_grid=64,
    )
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
        arch_config=_ARCH,
        quant_spec=SimpleNamespace(gguf_file=None, runtime_quant_config=serialized_fp8),
        safetensors_list=[str(native_file)],
    )
    assert reason is not None and "online" in err

    # Explicit online FP8 remains compatible with native BF16 checkpoint
    online_fp8 = SimpleNamespace(
        get_name=lambda: "fp8", is_checkpoint_fp8_serialized=False
    )
    assert _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=False,
        arch_config=_ARCH,
        quant_spec=SimpleNamespace(gguf_file=None, runtime_quant_config=online_fp8),
        safetensors_list=[str(native_file)],
    ) == (None, "")

    # Missing final bias (block-0 probe alone would miss this!)
    missing_bias = tmp_path / "missing_final_bias.safetensors"
    _write_bf16_weights(missing_bias, omit="final_layer.adaln_proj.linear.bias")
    err_msg = validate_native_adaln_weights(
        [str(missing_bias)],
        num_layers=_ARCH.num_layers,
        hidden_size=_ARCH.hidden_size,
        time_embed_dim=_ARCH.time_embed_dim,
    )
    assert err_msg is not None and "final_layer.adaln_proj.linear.bias" in err_msg

    # Wrong tensor shape
    bad_shape = tmp_path / "bad_shape.safetensors"
    bad_shape_tensors = {}
    for layer in range(_ARCH.num_layers):
        prefix = f"blocks.{layer}.adaln_proj.linear"
        bad_shape_tensors[f"{prefix}.weight"] = torch.zeros(
            _BLOCK_WIDTH, _ARCH.time_embed_dim, dtype=torch.bfloat16
        )
        bad_shape_tensors[f"{prefix}.bias"] = torch.zeros(
            _BLOCK_WIDTH, dtype=torch.bfloat16
        )
    bad_shape_tensors["blocks.1.adaln_proj.linear.weight"] = torch.zeros(
        _BLOCK_WIDTH - 1, _ARCH.time_embed_dim, dtype=torch.bfloat16
    )
    bad_shape_tensors["final_layer.adaln_proj.linear.weight"] = torch.zeros(
        _FINAL_WIDTH, _ARCH.time_embed_dim, dtype=torch.bfloat16
    )
    bad_shape_tensors["final_layer.adaln_proj.linear.bias"] = torch.zeros(
        _FINAL_WIDTH, dtype=torch.bfloat16
    )
    save_file(bad_shape_tensors, bad_shape)
    err_msg = validate_native_adaln_weights(
        [str(bad_shape)],
        num_layers=_ARCH.num_layers,
        hidden_size=_ARCH.hidden_size,
        time_embed_dim=_ARCH.time_embed_dim,
    )
    assert err_msg is not None and "unexpected shape" in err_msg

    # Quantized integer dtype in an unquantized-claimed checkpoint
    bad_dtype = tmp_path / "bad_dtype.safetensors"
    bad_shape_tensors["blocks.1.adaln_proj.linear.weight"] = torch.zeros(
        _BLOCK_WIDTH, _ARCH.time_embed_dim, dtype=torch.int8
    )
    save_file(bad_shape_tensors, bad_dtype)
    err_msg = validate_native_adaln_weights(
        [str(bad_dtype)],
        num_layers=_ARCH.num_layers,
        hidden_size=_ARCH.hidden_size,
        time_embed_dim=_ARCH.time_embed_dim,
    )
    assert err_msg is not None and "unsupported dtype" in err_msg

    # Completely missing native adaln_proj tensors
    reason, err = _check_minimax_h3_online_adaln_compat(
        is_minimax_h3=True,
        adaln_cache_path=None,
        lora_path=None,
        adaln_online_auto=True,
        arch_config=_ARCH,
        quant_spec=good_quant,
        safetensors_list=[str(other_file)],
    )
    assert reason is not None and "native adaln_proj" in err


def test_match_mode_casts_fp32_native_weights_to_bf16_embedding_dtype(tmp_path):
    """Native FP32 weight overrides must cast to match BF16 embeddings just like
    resident parameter loading, rather than failing in F.linear."""
    fp32_file = tmp_path / "fp32.safetensors"
    _write_online_weights(fp32_file, scale=1.5)
    plan = torch.tensor([0.25, 0.75])

    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(fp32_file)],
        max_plans=2,
        max_plan_width=2,
        precision="match",
    )
    cache.load(torch.device("cpu"))
    cache.build([plan], embed=_embed_bf16)

    slot = int(cache.resolve_slots([plan])[0])
    embed_val = _embed_bf16(plan)
    expected_w0 = _weights_fill(
        _BLOCK_WIDTH, _ARCH.time_embed_dim, scale=1.5
    ).bfloat16()
    expected_b0 = _weights_fill(_BLOCK_WIDTH, scale=1.5).bfloat16()
    expected_block0 = nn.functional.linear(embed_val, expected_w0, expected_b0)
    assert torch.equal(cache.block_params[slot, :2, 0], expected_block0)


def test_online_cache_invalidates_both_tiers_on_conditioning_epoch_change(tmp_path):
    """Runtime /v1/set_lora updates targeting time_embedder advance the
    conditioning weights epoch and must drop both GPU and host cache tiers."""
    weight_path = tmp_path / "model.safetensors"
    _write_bf16_weights(weight_path)
    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(weight_path)],
        max_plans=2,
        max_plan_width=1,
        host_cache_bytes=16 * _PAGE_BYTES,
    )
    cache.load(torch.device("cpu"))
    model = _cache_mode_model(cache)

    class _TimeEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(1, _ARCH.time_embed_dim, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(
                    torch.arange(
                        1, _ARCH.time_embed_dim + 1, dtype=torch.float32
                    ).unsqueeze(1)
                    * 0.25
                )

        def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
            return self.proj(timesteps[:, None])

    model.time_embedder = _TimeEmbedder()
    orig_weight = model.time_embedder.proj.weight.detach().clone()

    plan_a = torch.tensor([0.25])
    plan_b = torch.tensor([0.5])
    plan_c = torch.tensor([0.75])
    plan_d = torch.tensor([0.9])

    # Warm [plan_a, plan_b] on GPU, then push them into the host tier with [c, d].
    slots_ab = model.prepare_adaln_plans([plan_a, plan_b])
    before_a = cache.block_params[int(slots_ab[0]), :1].clone()
    before_b = cache.block_params[int(slots_ab[1]), :1].clone()
    assert cache.rebuilds == 1

    model.prepare_adaln_plans([plan_c, plan_d])
    assert cache.rebuilds == 2

    # Simulate runtime LoRA activation on time_embedder: both GPU ([c, d]) and
    # host ([a, b]) entries must be dropped before recomputing.
    with torch.no_grad():
        model.time_embedder.proj.weight.mul_(3.0)
    invalidate_conditioning_caches([model.time_embedder])

    slots_after = model.prepare_adaln_plans([plan_a, plan_b])
    after_a = cache.block_params[int(slots_after[0]), :1].clone()
    after_b = cache.block_params[int(slots_after[1]), :1].clone()
    assert cache.rebuilds == 3
    assert cache.stats.host_hit_plans == 0
    assert not torch.equal(after_a, before_a)
    assert not torch.equal(after_b, before_b)

    # Repeating the same schedule under the active LoRA hits the GPU slab.
    model.prepare_adaln_plans([plan_a, plan_b])
    assert cache.rebuilds == 3

    # Simulate LoRA deactivation: restoring time_embedder weights + advancing
    # the epoch recomputes outputs bit-exact with the original pre-LoRA plans.
    with torch.no_grad():
        model.time_embedder.proj.weight.copy_(orig_weight)
    invalidate_conditioning_caches([model.time_embedder])

    slots_restored = model.prepare_adaln_plans([plan_a, plan_b])
    assert cache.rebuilds == 4
    assert torch.equal(cache.block_params[int(slots_restored[0]), :1], before_a)
    assert torch.equal(cache.block_params[int(slots_restored[1]), :1], before_b)


def _sp2_distributed_worker(
    rank: int,
    init_method: str,
    full_path_str: str,
    single_layer_path_str: str,
    missing_bias_path_str: str,
    ref_tensors_path_str: str,
) -> None:
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        parallel_state.init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=0,
            distributed_init_method=init_method,
            backend="gloo",
            timeout=30,
        )
        parallel_state.initialize_model_parallel(
            sequence_parallel_degree=2,
            ulysses_degree=2,
            backend="gloo",
        )
    try:
        plans = [torch.tensor([0.125, 0.5]), torch.tensor([0.75, 0.999])]
        refs = torch.load(ref_tensors_path_str, weights_only=True)

        # 1. CPU-starting component-offloaded DiT with host tier enabled:
        # _all_ranks_min() must reduce over cpu_group without failing.
        cache = MiniMaxH3AdalnCache(
            _ARCH,
            weight_files=[full_path_str],
            max_plans=4,
            max_plan_width=2,
            host_cache_bytes=16 * _PAGE_BYTES,
        )
        cache.load(torch.device("cpu"))
        assert cache._host_tier is not None and cache._host_tier.num_pages == 16

        # 2. SP=2 happy path: strict disjoint layer ownership + bit-exact parity.
        reads: list[str] = []
        real_safe_open = minimax_h3_adaln_cache.safe_open

        class _TrackingHandle:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def keys(self):
                return self._inner.keys()

            def get_tensor(self, name: str):
                reads.append(name)
                return self._inner.get_tensor(name)

        with patch.object(
            minimax_h3_adaln_cache,
            "safe_open",
            side_effect=lambda f, framework="pt", device="cpu": _TrackingHandle(
                real_safe_open(f, framework=framework, device=device)
            ),
        ):
            cache.build(plans, embed=_embed_bf16)

        if rank == 0:
            assert set(reads) == {
                "blocks.0.adaln_proj.linear.weight",
                "blocks.0.adaln_proj.linear.bias",
                "final_layer.adaln_proj.linear.weight",
                "final_layer.adaln_proj.linear.bias",
            }
        else:
            assert set(reads) == {
                "blocks.1.adaln_proj.linear.weight",
                "blocks.1.adaln_proj.linear.bias",
            }
        got_slots = cache.resolve_slots(plans)
        assert torch.equal(cache.block_params[got_slots], refs["block_2l"])
        assert torch.equal(cache.final_params[got_slots], refs["final_2l"])

        # 3. sp_size > num_layers (num_layers=1): rank 1 reads zero tensors yet
        # receives bit-exact params through the real SP broadcasts.
        single_arch = MiniMaxH3DiTArchConfig(
            num_layers=1,
            hidden_size=_ARCH.hidden_size,
            time_embed_dim=_ARCH.time_embed_dim,
        )
        single_cache = MiniMaxH3AdalnCache(
            single_arch,
            weight_files=[single_layer_path_str],
            max_plans=4,
            max_plan_width=2,
        )
        single_cache.load(torch.device("cpu"))
        reads.clear()
        with patch.object(
            minimax_h3_adaln_cache,
            "safe_open",
            side_effect=lambda f, framework="pt", device="cpu": _TrackingHandle(
                real_safe_open(f, framework=framework, device=device)
            ),
        ):
            single_cache.build(plans, embed=_embed_bf16)
        if rank == 1:
            assert reads == []
        single_slots = single_cache.resolve_slots(plans)
        assert torch.equal(single_cache.block_params[single_slots], refs["block_1l"])
        assert torch.equal(single_cache.final_params[single_slots], refs["final_1l"])

        # 4. Owner-only Phase-1 failure: missing final_layer bias fails ONLY on
        # rank 0. Both ranks must abort symmetrically before broadcasts, restore
        # free slots, and succeed on retry once the checkpoint is complete.
        retry_cache = MiniMaxH3AdalnCache(
            _ARCH,
            weight_files=[missing_bias_path_str],
            max_plans=4,
            max_plan_width=2,
        )
        retry_cache.load(torch.device("cpu"))
        if rank == 0:
            with pytest.raises(KeyError, match="final_layer.adaln_proj.linear.bias"):
                retry_cache.build(plans, embed=_embed_bf16)
        else:
            with pytest.raises(RuntimeError, match="peer rank failed"):
                retry_cache.build(plans, embed=_embed_bf16)
        assert len(retry_cache._free_slots) == retry_cache.max_plans
        assert retry_cache._slots == {}

        # Restore complete weights on rank 0, sync, and verify clean retry.
        sp_cpu_group = parallel_state.get_sp_group().cpu_group
        dist.barrier(group=sp_cpu_group)
        if rank == 0:
            _write_bf16_weights(Path(missing_bias_path_str))
        dist.barrier(group=sp_cpu_group)

        retry_cache.build(plans, embed=_embed_bf16)
        retry_slots = retry_cache.resolve_slots(plans)
        assert torch.equal(retry_cache.block_params[retry_slots], refs["block_2l"])
        assert torch.equal(retry_cache.final_params[retry_slots], refs["final_2l"])
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


def test_sp2_distributed_cpu_load_sharding_and_owner_failure_propagation(tmp_path):
    """Real two-process Gloo regression covering CPU-starting host-tier init,
    SP=2 disjoint layer projection/broadcasts, and symmetric failure abort."""
    full_path = tmp_path / "full.safetensors"
    _write_bf16_weights(full_path)
    single_layer_path = tmp_path / "single_layer.safetensors"
    _write_bf16_weights(single_layer_path, num_layers=1)
    missing_bias_path = tmp_path / "missing_bias.safetensors"
    _write_bf16_weights(missing_bias_path, omit="final_layer.adaln_proj.linear.bias")

    plans = [torch.tensor([0.125, 0.5]), torch.tensor([0.75, 0.999])]

    ref_2l = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(full_path)], max_plans=4, max_plan_width=2
    )
    ref_2l.load(torch.device("cpu"))
    ref_2l.build(plans, embed=_embed_bf16)
    ref_2l_slots = ref_2l.resolve_slots(plans)

    single_arch = MiniMaxH3DiTArchConfig(
        num_layers=1,
        hidden_size=_ARCH.hidden_size,
        time_embed_dim=_ARCH.time_embed_dim,
    )
    ref_1l = MiniMaxH3AdalnCache(
        single_arch,
        weight_files=[str(single_layer_path)],
        max_plans=4,
        max_plan_width=2,
    )
    ref_1l.load(torch.device("cpu"))
    ref_1l.build(plans, embed=_embed_bf16)
    ref_1l_slots = ref_1l.resolve_slots(plans)

    ref_tensors_path = tmp_path / "refs.pt"
    torch.save(
        {
            "block_2l": ref_2l.block_params[ref_2l_slots].clone(),
            "final_2l": ref_2l.final_params[ref_2l_slots].clone(),
            "block_1l": ref_1l.block_params[ref_1l_slots].clone(),
            "final_1l": ref_1l.final_params[ref_1l_slots].clone(),
        },
        ref_tensors_path,
    )

    mp.spawn(
        _sp2_distributed_worker,
        args=(
            f"file://{tmp_path / 'rendezvous'}",
            str(full_path),
            str(single_layer_path),
            str(missing_bias_path),
            str(ref_tensors_path),
        ),
        nprocs=2,
        join=True,
    )


def test_chunked_denoise_loop_supports_steps_above_max_plans_and_hits_host_tier(
    tmp_path,
):
    weight_path = tmp_path / "model.safetensors"
    _write_bf16_weights(weight_path)
    branch = _video_branch("t2va")

    class _CacheModel:
        def __init__(self, cache: MiniMaxH3AdalnCache):
            self.adaln_cache = cache
            self.seen_block_params: list[torch.Tensor] = []

        def prepare_adaln_plans(self, step_timesteps):
            self.adaln_cache.build(step_timesteps, embed=_embed_bf16)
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
    _write_bf16_weights(weight_path)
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
    prewarm = warmup_batch.extra[MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY]
    assert set(sigmas.keys()) == {"video", "audio"}
    assert len(sigmas["video"]) == 2
    assert len(prewarm["video"]) == 51
    assert len(prewarm["audio"]) == 51

    cache = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(weight_path)], max_plans=64, max_plan_width=2
    )
    cache.load(torch.device("cpu"))
    forward_calls = 0

    class _Model:
        adaln_cache = cache

        def prepare_adaln_plans(self, step_timesteps):
            cache.build(step_timesteps, embed=_embed_bf16)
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
        adaln_prewarm_sigmas_video=prewarm["video"],
        adaln_prewarm_sigmas_audio=prewarm["audio"],
        device=torch.device("cpu"),
    )
    assert forward_calls == 1
    assert cache.rebuilds == 1

    # First real 50-step request hits 50/50 GPU slab plans with ZERO checkpoint reads.
    forward_calls = 0
    minimax_h3_denoise_loop(
        model=_Model(),
        positive=branch,
        initial_video_rows=torch.zeros(branch.img_pos.numel(), 96),
        initial_audio_rows=torch.zeros(branch.audio_pos.numel(), 32),
        keyframe_cond_rows=None,
        sigmas_video=prewarm["video"],
        sigmas_audio=prewarm["audio"],
        device=torch.device("cpu"),
    )
    assert forward_calls == 50
    assert cache.rebuilds == 1
    assert cache.stats.gpu_hit_plans == 50


def test_disk_weight_update_rejects_quantized_adaln_checkpoint_before_mutating(
    tmp_path,
):
    """/update_weights_from_disk must run full header validation (not just the
    block-0 probe) so an INT8 non-block-0 adaln_proj checkpoint is rejected
    before mutating model weights, weight_files, or cached AdaLN plans."""
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    orig_dir = tmp_path / "orig"
    (orig_dir / "transformer").mkdir(parents=True)
    orig_weights = orig_dir / "transformer" / "model.safetensors"
    _write_bf16_weights(orig_weights)

    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(orig_weights)],
        max_plans=2,
        max_plan_width=1,
        host_cache_bytes=16 * _PAGE_BYTES,
    )
    cache.load(torch.device("cpu"))
    model = _cache_mode_model(cache)
    model.register_parameter("probe", nn.Parameter(torch.zeros(2)))

    plan_a = torch.tensor([0.25])
    cache.build([plan_a], embed=_embed_bf16)
    before_a = cache.block_params[int(cache.lookup(plan_a)), :1].clone()

    # Build a checkpoint whose block-0 adaln_proj is valid BF16 (passing a
    # naive block-0 probe) while block-1 adaln_proj is INT8 quantized.
    bad_dir = tmp_path / "bad_int8"
    (bad_dir / "transformer").mkdir(parents=True)
    bad_tensors: dict[str, torch.Tensor] = {"probe": torch.ones(2)}
    for layer in range(_ARCH.num_layers):
        prefix = f"blocks.{layer}.adaln_proj.linear"
        dtype = torch.int8 if layer == 1 else torch.bfloat16
        bad_tensors[f"{prefix}.weight"] = torch.zeros(
            _BLOCK_WIDTH, _ARCH.time_embed_dim, dtype=dtype
        )
        bad_tensors[f"{prefix}.bias"] = torch.zeros(_BLOCK_WIDTH, dtype=torch.bfloat16)
    bad_tensors["final_layer.adaln_proj.linear.weight"] = torch.zeros(
        _FINAL_WIDTH, _ARCH.time_embed_dim, dtype=torch.bfloat16
    )
    bad_tensors["final_layer.adaln_proj.linear.bias"] = torch.zeros(
        _FINAL_WIDTH, dtype=torch.bfloat16
    )
    save_file(bad_tensors, bad_dir / "transformer" / "model.safetensors")

    pipeline = SimpleNamespace(modules={"transformer": model}, model_path=str(orig_dir))
    updater = WeightsUpdater(pipeline)

    ok, message = updater.update_weights_from_disk(str(bad_dir))
    assert not ok
    assert "unsupported dtype" in message
    assert "blocks.1.adaln_proj.linear.weight" in message
    # Live weights, pipeline path, rebuild source, and cached plans stay intact.
    assert torch.equal(model.probe, torch.zeros(2))
    assert pipeline.model_path == str(orig_dir)
    assert cache.weight_files == [str(orig_weights)]
    assert torch.equal(cache.block_params[int(cache.lookup(plan_a)), :1], before_a)


def test_attention_only_lora_switches_preserve_adaln_tiers_while_time_embedder_invalidates(
    tmp_path,
):
    """Alternating two attention-only request LoRAs must keep both GPU and host
    AdaLN tiers warm, whereas applying or removing a time_embedder LoRA must
    invalidate both tiers."""
    from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
    from sglang.multimodal_gen.runtime.layers.lora.linear import (
        ColumnParallelLinearWithLoRA,
    )

    weight_path = tmp_path / "model.safetensors"
    _write_bf16_weights(weight_path)
    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(weight_path)],
        max_plans=2,
        max_plan_width=1,
        host_cache_bytes=16 * _PAGE_BYTES,
    )
    cache.load(torch.device("cpu"))
    model = _cache_mode_model(cache)

    class _LoRATimeEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            base = ColumnParallelLinear(
                1,
                _ARCH.time_embed_dim,
                bias=False,
                gather_output=False,
                params_dtype=torch.float32,
            )
            with torch.no_grad():
                base.weight.copy_(
                    torch.arange(
                        1, _ARCH.time_embed_dim + 1, dtype=torch.float32
                    ).unsqueeze(1)
                    * 0.25
                )
            self.proj_in = ColumnParallelLinearWithLoRA(base)
            self.proj_in.disable_lora = True

        def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
            out, _ = self.proj_in(timesteps[:, None])
            return out

    model.time_embedder = _LoRATimeEmbedder()
    attn_base = ColumnParallelLinear(
        4, 4, bias=False, gather_output=False, params_dtype=torch.float32
    )
    model.attn_proj = ColumnParallelLinearWithLoRA(attn_base)
    model.attn_proj.disable_lora = True

    plan_a, plan_b = torch.tensor([0.25]), torch.tensor([0.5])
    plan_c, plan_d = torch.tensor([0.75]), torch.tensor([0.9])

    # Warm [a, b] on GPU, then push [a, b] into host tier with [c, d].
    slots_ab = model.prepare_adaln_plans([plan_a, plan_b])
    base_a = cache.block_params[int(slots_ab[0]), :1].clone()
    base_b = cache.block_params[int(slots_ab[1]), :1].clone()
    assert cache.rebuilds == 1

    model.prepare_adaln_plans([plan_c, plan_d])
    assert cache.rebuilds == 2

    def _switch_attn_lora(scale: float) -> None:
        # Mirror LoRAPipeline._switch_lora_layers: global epoch bumps, attn
        # gets new dynamic LoRA weights, time_embedder remains disabled/cleared.
        invalidate_conditioning_caches([model])
        model.attn_proj.set_lora_weights(
            torch.full((2, 4), scale),
            torch.full((4, 2), scale),
            lora_path=f"attn_{scale}",
            strength=1.0,
            merge_weights=False,
            clear_existing=True,
        )
        model.time_embedder.proj_in.clear_lora_weights()
        model.time_embedder.proj_in.disable_lora = True

    # Alternating two attention-only LoRAs must keep GPU ([c, d]) and host
    # ([a, b]) tiers intact with ZERO checkpoint rebuilds.
    _switch_attn_lora(0.5)
    model.prepare_adaln_plans([plan_c, plan_d])
    assert cache.rebuilds == 2

    _switch_attn_lora(1.5)
    slots_host = model.prepare_adaln_plans([plan_a, plan_b])
    assert cache.rebuilds == 2
    assert cache.stats.host_hit_plans == 2
    assert torch.equal(cache.block_params[int(slots_host[0]), :1], base_a)
    assert torch.equal(cache.block_params[int(slots_host[1]), :1], base_b)

    # Switching to a dynamic LoRA targeting time_embedder invalidates both tiers.
    invalidate_conditioning_caches([model])
    model.time_embedder.proj_in.lora_rank = 1
    model.time_embedder.proj_in.lora_alpha = 1
    model.time_embedder.proj_in.set_lora_weights(
        torch.ones((1, 1)),
        torch.full((_ARCH.time_embed_dim, 1), 2.0),
        lora_path="time_lora",
        strength=1.0,
        merge_weights=False,
        clear_existing=True,
    )
    host_hits_before = cache.stats.host_hit_plans
    slots_time = model.prepare_adaln_plans([plan_c, plan_d])
    assert cache.rebuilds == 3
    assert cache.stats.host_hit_plans == host_hits_before
    # [a, b] was also dropped from the host tier and recomputes with the LoRA.
    slots_time_ab = model.prepare_adaln_plans([plan_a, plan_b])
    assert cache.rebuilds == 4
    assert cache.stats.host_hit_plans == host_hits_before
    assert not torch.equal(cache.block_params[int(slots_time_ab[0]), :1], base_a)
    assert not torch.equal(cache.block_params[int(slots_time_ab[1]), :1], base_b)
    _ = slots_time

    # Switching AWAY from the time_embedder LoRA back to an attention-only LoRA
    # MUST invalidate both tiers and restore exact pre-LoRA AdaLN outputs.
    _switch_attn_lora(0.5)
    slots_restored = model.prepare_adaln_plans([plan_a, plan_b])
    assert cache.rebuilds == 5
    assert cache.stats.host_hit_plans == host_hits_before
    assert torch.equal(cache.block_params[int(slots_restored[0]), :1], base_a)
    assert torch.equal(cache.block_params[int(slots_restored[1]), :1], base_b)

    # Merged then unmerged time_embedder LoRA must also invalidate both times.
    invalidate_conditioning_caches([model])
    model.time_embedder.proj_in.lora_rank = 1
    model.time_embedder.proj_in.lora_alpha = 1
    model.time_embedder.proj_in.set_lora_weights(
        torch.ones((1, 1)),
        torch.full((_ARCH.time_embed_dim, 1), 2.0),
        lora_path="time_lora_merged",
        strength=1.0,
        merge_weights=True,
        clear_existing=True,
    )
    slots_merged = model.prepare_adaln_plans([plan_a, plan_b])
    assert cache.rebuilds == 6
    assert not torch.equal(cache.block_params[int(slots_merged[0]), :1], base_a)

    invalidate_conditioning_caches([model])
    model.time_embedder.proj_in.unmerge_lora_weights()
    model.time_embedder.proj_in.disable_lora = True
    slots_unmerged = model.prepare_adaln_plans([plan_a, plan_b])
    assert cache.rebuilds == 7
    assert torch.equal(cache.block_params[int(slots_unmerged[0]), :1], base_a)
    assert torch.equal(cache.block_params[int(slots_unmerged[1]), :1], base_b)


def _tp2_sp2_distributed_worker(
    rank: int,
    init_method: str,
    fp32_path_str: str,
    ref_tensors_path_str: str,
) -> None:
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        parallel_state.init_distributed_environment(
            world_size=4,
            rank=rank,
            local_rank=0,
            distributed_init_method=init_method,
            backend="gloo",
            timeout=30,
        )
        parallel_state.initialize_model_parallel(
            tensor_parallel_degree=2,
            sequence_parallel_degree=2,
            ulysses_degree=2,
            backend="gloo",
        )
    try:
        plans = [torch.tensor([0.125, 0.5]), torch.tensor([0.75, 0.999])]
        refs = torch.load(ref_tensors_path_str, weights_only=True)
        tp_rank = parallel_state.get_tp_rank()
        sp_rank = parallel_state.get_sp_parallel_rank()

        cache = MiniMaxH3AdalnCache(
            _ARCH,
            weight_files=[fp32_path_str],
            max_plans=4,
            max_plan_width=2,
            precision="match",
        )
        cache.load(torch.device("cpu"))

        # 1. Inject an OOM on ONE rank only (sp=0, tp=0) when casting its FP32
        # shard to BF16. Its TP peer (sp=0, tp=1) must NOT enter
        # all_gather_single, SP peers must NOT enter broadcasts, and every rank
        # must abort cleanly with _free_slots restored.
        gather_calls = 0
        real_all_gather = minimax_h3_adaln_cache.all_gather_single

        def _counting_all_gather(output_tensor, input_tensor, group=None):
            nonlocal gather_calls
            gather_calls += 1
            return real_all_gather(output_tensor, input_tensor, group=group)

        real_safe_open = minimax_h3_adaln_cache.safe_open

        class _FailingSlice:
            def __init__(self, inner, fail: bool):
                self._inner = inner
                self._fail = fail

            def __getitem__(self, item):
                tensor = self._inner[item]
                if self._fail:
                    raise RuntimeError("injected FP32 shard cast OOM")
                return tensor

        class _FaultInjectingHandle:
            def __init__(self, inner, fail_on_read: bool):
                self._inner = inner
                self._fail_on_read = fail_on_read

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def keys(self):
                return self._inner.keys()

            def get_slice(self, name: str):
                return _FailingSlice(
                    self._inner.get_slice(name),
                    fail=self._fail_on_read
                    and name == "blocks.0.adaln_proj.linear.weight",
                )

        def _assert_rank0_failure_aborts_peers(fault_patch, expected_msg: str) -> None:
            nonlocal gather_calls
            gather_calls = 0
            with (
                patch.object(
                    minimax_h3_adaln_cache,
                    "all_gather_single",
                    side_effect=_counting_all_gather,
                ),
                fault_patch,
            ):
                if sp_rank == 0 and tp_rank == 0:
                    with pytest.raises(RuntimeError, match=expected_msg):
                        cache.build(plans, embed=_embed_bf16)
                else:
                    with pytest.raises(RuntimeError, match="peer rank failed"):
                        cache.build(plans, embed=_embed_bf16)
            assert gather_calls == 0
            assert len(cache._free_slots) == cache.max_plans
            assert cache._slots == {}

        _assert_rank0_failure_aborts_peers(
            patch.object(
                minimax_h3_adaln_cache,
                "safe_open",
                side_effect=lambda f, framework="pt", device="cpu": (
                    _FaultInjectingHandle(
                        real_safe_open(f, framework=framework, device=device),
                        fail_on_read=(sp_rank == 0 and tp_rank == 0),
                    )
                ),
            ),
            "injected FP32 shard cast OOM",
        )

        # 2. Inject an OOM on ONE rank while preallocating the Phase-1 TP
        # gather receive buffer: Phase-2 error coordination must still abort
        # all peers before any rank enters all_gather_single.
        real_alloc_scratch = cache._allocate_collective_scratch

        def _failing_alloc_scratch(**kwargs):
            if sp_rank == 0 and tp_rank == 0:
                raise RuntimeError("injected TP recv buffer OOM")
            return real_alloc_scratch(**kwargs)

        _assert_rank0_failure_aborts_peers(
            patch.object(
                cache,
                "_allocate_collective_scratch",
                side_effect=_failing_alloc_scratch,
            ),
            "injected TP recv buffer OOM",
        )

        # 3. Happy path under TP=2, SP=2: Phase 3 gathers directly into the
        # preallocated scratch storage with zero extra tensor allocations and
        # matches the single-rank reference bit-exactly.
        phase3_allocs: list[str] = []
        gather_ptrs: list[int] = []
        expected_ptrs: set[int] = set()
        real_gather_tp = cache._gather_tp_shards

        class _NoAllocGuard(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = str(func)
                if "empty" in name or "clone" in name:
                    phase3_allocs.append(name)
                return func(*args, **(kwargs or {}))

        def _recording_all_gather(output_tensor, input_tensor, group=None):
            gather_ptrs.append(output_tensor.untyped_storage().data_ptr())
            return real_all_gather(output_tensor, input_tensor, group=group)

        def _guarded_gather_tp(*args, **kwargs):
            scratch = kwargs["scratch"]
            for buf in (scratch.block_full, scratch.final_full):
                if buf is not None:
                    expected_ptrs.add(buf.untyped_storage().data_ptr())
            with _NoAllocGuard():
                return real_gather_tp(*args, **kwargs)

        with (
            patch.object(
                minimax_h3_adaln_cache,
                "all_gather_single",
                side_effect=_recording_all_gather,
            ),
            patch.object(cache, "_gather_tp_shards", side_effect=_guarded_gather_tp),
        ):
            cache.build(plans, embed=_embed_bf16)

        assert phase3_allocs == []
        assert gather_ptrs and set(gather_ptrs).issubset(expected_ptrs)
        slots = cache.resolve_slots(plans)
        assert torch.equal(cache.block_params[slots], refs["block_fp32"])
        assert torch.equal(cache.final_params[slots], refs["final_fp32"])
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


def test_tp2_sp2_distributed_sharding_and_tp_peer_failure_before_gather(tmp_path):
    """Real four-process Gloo regression (TP=2, SP=2): local shard read and
    TP receive-buffer OOMs abort peers before any TP gather starts, and Phase 3
    gathers directly into preallocated buffers with zero extra allocations."""
    fp32_path = tmp_path / "fp32.safetensors"
    _write_online_weights(fp32_path, scale=1.25)
    plans = [torch.tensor([0.125, 0.5]), torch.tensor([0.75, 0.999])]

    ref = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(fp32_path)],
        max_plans=4,
        max_plan_width=2,
        precision="match",
    )
    ref.load(torch.device("cpu"))
    ref.build(plans, embed=_embed_bf16)
    ref_slots = ref.resolve_slots(plans)

    ref_path = tmp_path / "refs_tp2_sp2.pt"
    torch.save(
        {
            "block_fp32": ref.block_params[ref_slots].clone(),
            "final_fp32": ref.final_params[ref_slots].clone(),
        },
        ref_path,
    )

    mp.spawn(
        _tp2_sp2_distributed_worker,
        args=(
            f"file://{tmp_path / 'rendezvous_tp2_sp2'}",
            str(fp32_path),
            str(ref_path),
        ),
        nprocs=4,
        join=True,
    )


def test_equal_sum_row_swapped_fp32_lora_a_invalidates_both_adaln_tiers(tmp_path):
    """Swapping equal-sum rows 0 and 4 of an FP32 [8, 256] time_embedder LoRA A
    factor (with B and lora_path=None fixed) must invalidate GPU and host tiers."""
    from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
    from sglang.multimodal_gen.runtime.layers.lora.linear import (
        ColumnParallelLinearWithLoRA,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _time_embedder_signature,
    )

    weight_path = tmp_path / "model.safetensors"
    _write_bf16_weights(weight_path)
    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(weight_path)],
        max_plans=2,
        max_plan_width=1,
        host_cache_bytes=16 * _PAGE_BYTES,
    )
    cache.load(torch.device("cpu"))
    model = _cache_mode_model(cache)

    class _FP32LoRATimeEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            base = ColumnParallelLinear(
                256,
                _ARCH.time_embed_dim,
                bias=False,
                gather_output=False,
                params_dtype=torch.float32,
            )
            with torch.no_grad():
                base.weight.zero_()
            self.proj_in = ColumnParallelLinearWithLoRA(base)
            self.proj_in.lora_rank = 8
            self.proj_in.lora_alpha = 8

        def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
            # Asymmetric 256-wide sinusoidal-like input so row-0 vs row-4
            # contributions differ after multiplying by fixed lora_B.
            cols = torch.arange(1, 257, dtype=torch.float32, device=timesteps.device)
            x = torch.sin(timesteps[:, None] * cols[None] * 0.1)
            out, _ = self.proj_in(x)
            return out

    model.time_embedder = _FP32LoRATimeEmbedder()

    # Rows 0 and 4 have identical row sums (0.0) and identical odd-column sums
    # (0.0), and sit in the same columns when reshaped as (2, 1024) int32 words.
    lora_a_v1 = torch.zeros((8, 256), dtype=torch.float32)
    lora_a_v1[0, :4] = torch.tensor([1.0, 2.0, -1.0, -2.0])
    lora_a_v1[4, :4] = torch.tensor([-1.0, -2.0, 1.0, 2.0])
    lora_a_v2 = lora_a_v1.clone()
    lora_a_v2[0], lora_a_v2[4] = lora_a_v1[4].clone(), lora_a_v1[0].clone()

    lora_b = torch.zeros((_ARCH.time_embed_dim, 8), dtype=torch.float32)
    lora_b[:, 0] = 1.5
    lora_b[:, 4] = -0.5

    def _apply_ipc_lora(lora_a: torch.Tensor) -> None:
        invalidate_conditioning_caches([model])
        model.time_embedder.proj_in.set_lora_weights(
            lora_a,
            lora_b,
            lora_path=None,
            strength=1.0,
            merge_weights=False,
            clear_existing=True,
        )

    plan_a, plan_b = torch.tensor([0.25]), torch.tensor([0.5])
    plan_c, plan_d = torch.tensor([0.75]), torch.tensor([0.9])

    _apply_ipc_lora(lora_a_v1)
    sig_v1 = _time_embedder_signature(model.time_embedder)
    slots_ab_v1 = model.prepare_adaln_plans([plan_a, plan_b])
    params_a_v1 = cache.block_params[int(slots_ab_v1[0]), :1].clone()
    # Push [plan_a, plan_b] into the host tier.
    model.prepare_adaln_plans([plan_c, plan_d])
    assert cache.rebuilds == 2

    # Swap equal-sum rows 0 and 4 with lora_B and metadata unchanged.
    _apply_ipc_lora(lora_a_v2)
    sig_v2 = _time_embedder_signature(model.time_embedder)
    assert sig_v2 != sig_v1

    # Both GPU and host tiers must be dropped; [plan_a, plan_b] must rebuild
    # rather than hitting the stale host tier from lora_a_v1.
    slots_ab_v2 = model.prepare_adaln_plans([plan_a, plan_b])
    params_a_v2 = cache.block_params[int(slots_ab_v2[0]), :1].clone()
    assert cache.rebuilds == 3
    assert cache.stats.host_hit_plans == 0
    assert not torch.equal(params_a_v2, params_a_v1)


def test_indexed_bf16_disk_update_ignores_unindexed_int8_and_rejects_duplicates(
    tmp_path,
):
    """Disk weight updates must reject duplicate native adaln_proj keys before
    applying weights or triggering rollback, and honor model.safetensors.index.json
    for both validation and rebuild when an older unindexed INT8 file sorts first."""
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    # Simulate a startup transformer override whose live probe/AdaLN weights
    # differ from the base model_path checkpoint so an accidental rollback
    # would visibly overwrite model.probe with base weights.
    base_dir = tmp_path / "base"
    (base_dir / "transformer").mkdir(parents=True)
    save_file(
        {"probe": torch.full((2,), -1.0)},
        base_dir / "transformer" / "model.safetensors",
    )
    override_weights = tmp_path / "override.safetensors"
    _write_bf16_weights(override_weights)

    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(override_weights)],
        max_plans=2,
        max_plan_width=1,
    )
    cache.load(torch.device("cpu"))
    model = _cache_mode_model(cache)
    override_probe = torch.full((2,), 5.0)
    model.register_parameter("probe", nn.Parameter(override_probe.clone()))

    plan_a = torch.tensor([0.25])
    cache.build([plan_a], embed=_embed_bf16)
    before_a = cache.block_params[int(cache.lookup(plan_a)), :1].clone()

    # Build a checkpoint directory containing a lexicographically earlier INT8
    # export alongside two BF16 shards.
    update_dir = tmp_path / "update_ckpt"
    t_dir = update_dir / "transformer"
    t_dir.mkdir(parents=True)

    stale_int8 = t_dir / "000_stale_int8.safetensors"
    save_file(
        {
            "blocks.0.adaln_proj.linear.weight": torch.zeros(
                _BLOCK_WIDTH, _ARCH.time_embed_dim, dtype=torch.int8
            ),
            "blocks.1.adaln_proj.linear.weight": torch.zeros(
                _BLOCK_WIDTH, _ARCH.time_embed_dim, dtype=torch.int8
            ),
        },
        stale_int8,
    )

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"
    shard1_tensors = {
        "probe": torch.full((2,), 7.0),
        "blocks.0.adaln_proj.linear.weight": _weights_fill(
            _BLOCK_WIDTH, _ARCH.time_embed_dim, scale=3.0
        ).bfloat16(),
        "blocks.0.adaln_proj.linear.bias": _weights_fill(
            _BLOCK_WIDTH, scale=3.0
        ).bfloat16(),
    }
    shard2_tensors = {
        "blocks.1.adaln_proj.linear.weight": _weights_fill(
            _BLOCK_WIDTH, _ARCH.time_embed_dim, scale=3.5
        ).bfloat16(),
        "blocks.1.adaln_proj.linear.bias": _weights_fill(
            _BLOCK_WIDTH, scale=3.5
        ).bfloat16(),
        "final_layer.adaln_proj.linear.weight": _weights_fill(
            _FINAL_WIDTH, _ARCH.time_embed_dim, scale=4.0
        ).bfloat16(),
        "final_layer.adaln_proj.linear.bias": _weights_fill(
            _FINAL_WIDTH, scale=4.0
        ).bfloat16(),
    }
    shard1_path = t_dir / shard1_name
    shard2_path = t_dir / shard2_name
    save_file(shard1_tensors, shard1_path)
    save_file(shard2_tensors, shard2_path)

    pipeline = SimpleNamespace(modules={"transformer": model}, model_path=str(base_dir))
    updater = WeightsUpdater(pipeline)

    # 1. Without an index file, all three shards are selected (INT8 copy first,
    # BF16 copy last). Validation must reject the duplicate key BEFORE
    # _apply_weights or rollback runs so the live override and AdaLN stay intact.
    with patch.object(
        updater, "_apply_weights", wraps=updater._apply_weights
    ) as apply_spy:
        ok, message = updater.update_weights_from_disk(str(update_dir))
    assert not ok
    assert "duplicate native tensor" in message
    assert apply_spy.call_count == 0
    assert torch.equal(model.probe, override_probe)
    assert pipeline.model_path == str(base_dir)
    assert cache.weight_files == [str(override_weights)]
    assert torch.equal(cache.block_params[int(cache.lookup(plan_a)), :1], before_a)

    # Duplicate rejection holds regardless of shard ordering, in both header
    # validation and direct rebuild.
    for dup_files in (
        [str(stale_int8), str(shard1_path), str(shard2_path)],
        [str(shard1_path), str(shard2_path), str(stale_int8)],
    ):
        err = validate_native_adaln_weights(
            dup_files,
            num_layers=_ARCH.num_layers,
            hidden_size=_ARCH.hidden_size,
            time_embed_dim=_ARCH.time_embed_dim,
        )
        assert err is not None and "duplicate native tensor" in err

    dup_cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(stale_int8), str(shard1_path), str(shard2_path)],
        max_plans=2,
        max_plan_width=1,
    )
    dup_cache.load(torch.device("cpu"))
    with pytest.raises(ValueError, match="duplicate tensor"):
        dup_cache.build([plan_a], embed=_embed_bf16)

    # 2. Adding model.safetensors.index.json selects only the BF16 shards
    # (ignoring 000_stale_int8.safetensors), so the disk update succeeds and
    # rebuilds from the indexed BF16 shards.
    weight_map = {
        **dict.fromkeys(shard1_tensors, shard1_name),
        **dict.fromkeys(shard2_tensors, shard2_name),
    }
    (t_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    ok, message = updater.update_weights_from_disk(str(update_dir))
    assert ok, message
    assert torch.equal(model.probe, torch.full((2,), 7.0))
    assert cache.weight_files == [str(shard1_path), str(shard2_path)]

    cache.build([plan_a], embed=_embed_bf16)
    slot = int(cache.lookup(plan_a))
    after_a = cache.block_params[slot, :1].clone()
    assert not torch.equal(after_a, before_a)
    expected_block0 = nn.functional.linear(
        _embed_bf16(plan_a),
        shard1_tensors["blocks.0.adaln_proj.linear.weight"],
        shard1_tensors["blocks.0.adaln_proj.linear.bias"],
    )
    assert torch.equal(cache.block_params[slot, :1, 0], expected_block0)
