# SPDX-License-Identifier: Apache-2.0
"""Black-box invariants for zero-flag residency derivation and planner calibration.

Guards two contracts across single-card, multi-GPU, and datacenter GPU tiers
without passing any explicit offload or residency CLI flags:

1. ``ServerArgsAutoTuner`` (via ``ServerArgs.from_dict``) keeps sharded and
   high-VRAM DiTs resident, keeps small VAEs resident while offloading large
   VAEs, preserves activation headroom in ``speed`` mode, scales dual-expert
   runtime headroom with parallelism, falls back to layerwise offload instead
   of OOM/crashing on tight cards, and preserves online AdaLN when eligible.
2. ``plan_auto_residency`` + ``estimate_candidate_latency_savings_ns`` +
   ``HostPinBudget`` promote components whose measured weights and activations
   fit inside ``budget - reserve`` without saturating at the request latency
   cap, respect node-wide ``HostPin`` capacity, and demote over-placed
   components when recovering from a warmup OOM.
"""

from __future__ import annotations

import os
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import msgspec
import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import LTX2PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_image import (
    MiniMaxH3ImagePipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImagePipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image21 import (
    QwenImage21PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import (
    ViduS3PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    Wan2_2_T2V_A14B_Config,
    Wan2_2_TI2V_5B_Config,
)
from sglang.multimodal_gen.configs.pipeline_configs.zimage import (
    ZImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    has_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    _vram_reserve_bytes,
    plan_auto_residency,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    DEFAULT_H2D_BANDWIDTH,
    GIB_BYTES,
    RankResidencyReport,
    ResidencyTarget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    estimate_candidate_latency_savings_ns,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args.auto_tune import (
    auto_residency_args_skip_reason,
)


class _DeviceCap(msgspec.Struct, frozen=True):
    major: int
    minor: int

    def to_int(self) -> int:
        return self.major * 10 + self.minor

    def as_version_str(self) -> str:
        return f"{self.major}.{self.minor}"


class _HwProfile(msgspec.Struct, frozen=True):
    device_name: str
    vram_gib: float
    avail_vram_gib: float
    avail_host_gib: float
    num_gpus: int = 1
    unified_memory: bool = False
    has_p2p: bool = False
    capability: tuple[int, int] = (9, 0)


class _CompProfile(msgspec.Struct, frozen=True):
    name: str
    weight_gib: float
    dtype_bytes: int
    num_layers: int
    unmanaged_gib: float
    prefetch_layers: int = 1
    is_dit: bool = False
    is_encoder: bool = False
    is_vae: bool = False


class _ModelProfile(msgspec.Struct, frozen=True):
    model_path: str
    config_cls: Any
    components: tuple[_CompProfile, ...]
    num_steps: int
    stage_ms: tuple[tuple[str, float], ...]
    encode_act_gib: float
    denoise_act_gib: float
    decode_act_gib: float
    cuda_overhead_gib: float
    dual_expert: bool = False
    model_variant: str | None = None

    def checkpoint_sizes(self) -> dict[str, tuple[int, int]]:
        return {
            c.name: (
                max(1, int(round(c.weight_gib * GIB_BYTES)) // c.dtype_bytes),
                int(round(c.weight_gib * GIB_BYTES)),
            )
            for c in self.components
        }

    def dit_params(self) -> int:
        dit = next(c for c in self.components if c.name == "transformer")
        return int(round(dit.weight_gib * GIB_BYTES)) // dit.dtype_bytes


# ---- Hardware presets -------------------------------------------------------

HW_4090_1 = _HwProfile(
    "NVIDIA GeForce RTX 4090", 24.0, 23.2, 56.0, 1, False, False, (8, 9)
)
HW_5090_1 = _HwProfile(
    "NVIDIA GeForce RTX 5090", 32.0, 31.2, 96.0, 1, False, False, (12, 0)
)
HW_5090_1_256H = _HwProfile(
    "NVIDIA GeForce RTX 5090", 32.0, 31.2, 240.0, 1, False, False, (12, 0)
)
HW_5090_2 = _HwProfile(
    "NVIDIA GeForce RTX 5090", 32.0, 31.2, 96.0, 2, False, False, (12, 0)
)
HW_4090_8 = _HwProfile(
    "NVIDIA GeForce RTX 4090", 24.0, 23.2, 236.0, 8, False, False, (8, 9)
)
HW_5090_8 = _HwProfile(
    "NVIDIA GeForce RTX 5090", 32.0, 31.2, 480.0, 8, False, False, (12, 0)
)
HW_PRO6000_1 = _HwProfile(
    "NVIDIA RTX PRO 6000 Blackwell", 96.0, 94.5, 240.0, 1, False, False, (12, 0)
)
HW_PRO6000_4 = _HwProfile(
    "NVIDIA RTX PRO 6000 Blackwell", 96.0, 94.5, 480.0, 4, False, False, (12, 0)
)
HW_GB10_1 = _HwProfile("NVIDIA GB10", 128.0, 114.0, 114.0, 1, True, False, (12, 1))
HW_H100_1 = _HwProfile(
    "NVIDIA H100 80GB HBM3", 80.0, 78.5, 240.0, 1, False, True, (9, 0)
)
HW_H100_2 = _HwProfile(
    "NVIDIA H100 80GB HBM3", 80.0, 78.5, 480.0, 2, False, True, (9, 0)
)
HW_H100_4 = _HwProfile(
    "NVIDIA H100 80GB HBM3", 80.0, 78.5, 960.0, 4, False, True, (9, 0)
)
HW_H100_8 = _HwProfile(
    "NVIDIA H100 80GB HBM3", 80.0, 78.5, 1440.0, 8, False, True, (9, 0)
)
HW_H200_1 = _HwProfile("NVIDIA H200", 141.0, 139.0, 240.0, 1, False, True, (9, 0))
HW_B200_1 = _HwProfile("NVIDIA B200", 180.0, 178.0, 240.0, 1, False, True, (10, 0))
HW_B300_1 = _HwProfile("NVIDIA B300", 288.0, 285.0, 480.0, 1, False, True, (10, 3))

# ---- Model presets ----------------------------------------------------------

MODEL_H3 = _ModelProfile(
    model_path="MiniMaxAI/MiniMax-H3",
    config_cls=MiniMaxH3PipelineConfig,
    components=(
        _CompProfile("transformer", 61.73, 2, 50, 2.2, 2, is_dit=True),
        _CompProfile("text_encoder", 48.0, 2, 50, 1.8, 1, is_encoder=True),
        _CompProfile("video_vae", 1.5, 4, 8, 0.3, 1, is_vae=True),
    ),
    num_steps=50,
    stage_ms=(("encode", 800.0), ("denoise", 45_000.0), ("decode", 4_000.0)),
    encode_act_gib=3.5,
    denoise_act_gib=10.5,
    decode_act_gib=5.0,
    cuda_overhead_gib=2.2,
    model_variant="fl2va",
)
MODEL_H3_IMAGE = _ModelProfile(
    model_path="MiniMaxAI/MiniMax-H3-Image",
    config_cls=MiniMaxH3ImagePipelineConfig,
    components=(
        _CompProfile("transformer", 61.73, 2, 50, 2.2, 2, is_dit=True),
        _CompProfile("text_encoder", 48.0, 2, 50, 1.8, 1, is_encoder=True),
        _CompProfile("video_vae", 1.5, 4, 8, 0.3, 1, is_vae=True),
    ),
    num_steps=6,
    stage_ms=(("encode", 600.0), ("denoise", 5_000.0), ("decode", 1_500.0)),
    encode_act_gib=3.0,
    denoise_act_gib=5.5,
    decode_act_gib=3.5,
    cuda_overhead_gib=2.0,
)
MODEL_WAN22_A14B = _ModelProfile(
    model_path="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    config_cls=Wan2_2_T2V_A14B_Config,
    components=(
        _CompProfile("transformer", 28.0, 2, 40, 0.8, 2, is_dit=True),
        _CompProfile("transformer_2", 28.0, 2, 40, 0.8, 2, is_dit=True),
        _CompProfile("text_encoder", 11.4, 2, 24, 2.0, 1, is_encoder=True),
        _CompProfile("vae", 0.5, 4, 6, 0.1, 1, is_vae=True),
    ),
    num_steps=40,
    stage_ms=(("encode", 350.0), ("denoise", 35_000.0), ("decode", 2_500.0)),
    encode_act_gib=2.0,
    denoise_act_gib=15.5,
    decode_act_gib=4.0,
    cuda_overhead_gib=3.5,
    dual_expert=True,
)
MODEL_WAN22_5B = _ModelProfile(
    model_path="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    config_cls=Wan2_2_TI2V_5B_Config,
    components=(
        _CompProfile("transformer", 10.0, 2, 30, 0.5, 1, is_dit=True),
        _CompProfile("text_encoder", 11.4, 2, 24, 2.0, 1, is_encoder=True),
        _CompProfile("vae", 0.5, 4, 6, 0.1, 1, is_vae=True),
    ),
    num_steps=50,
    stage_ms=(("encode", 350.0), ("denoise", 22_000.0), ("decode", 3_000.0)),
    encode_act_gib=2.0,
    denoise_act_gib=6.5,
    decode_act_gib=4.5,
    cuda_overhead_gib=2.0,
)
MODEL_QWEN_IMAGE = _ModelProfile(
    model_path="Qwen/Qwen-Image",
    config_cls=QwenImagePipelineConfig,
    components=(
        _CompProfile("transformer", 38.1, 2, 60, 1.2, 1, is_dit=True),
        _CompProfile("text_encoder", 15.5, 2, 28, 1.5, 1, is_encoder=True),
        _CompProfile("vae", 0.25, 2, 4, 0.05, 1, is_vae=True),
    ),
    num_steps=50,
    stage_ms=(("encode", 300.0), ("denoise", 14_000.0), ("decode", 400.0)),
    encode_act_gib=2.0,
    denoise_act_gib=3.5,
    decode_act_gib=1.5,
    cuda_overhead_gib=1.8,
)
MODEL_QWEN_IMAGE_21 = _ModelProfile(
    model_path="Qwen/Qwen-Image-2.1",
    config_cls=QwenImage21PipelineConfig,
    components=(
        _CompProfile("transformer", 14.3, 2, 32, 0.6, 1, is_dit=True),
        _CompProfile("text_encoder", 16.5, 2, 36, 1.5, 1, is_encoder=True),
        _CompProfile("vae", 0.5, 2, 6, 0.1, 1, is_vae=True),
    ),
    num_steps=40,
    stage_ms=(("encode", 350.0), ("denoise", 8_000.0), ("decode", 500.0)),
    encode_act_gib=2.2,
    denoise_act_gib=5.5,
    decode_act_gib=2.0,
    cuda_overhead_gib=1.6,
)
MODEL_ZIMAGE_TURBO = _ModelProfile(
    model_path="Tongyi-MAI/Z-Image-Turbo",
    config_cls=ZImagePipelineConfig,
    components=(
        _CompProfile("transformer", 12.3, 2, 30, 0.5, 1, is_dit=True),
        _CompProfile("text_encoder", 8.0, 2, 36, 1.0, 1, is_encoder=True),
        _CompProfile("vae", 0.16, 2, 4, 0.04, 1, is_vae=True),
    ),
    num_steps=9,
    stage_ms=(("encode", 200.0), ("denoise", 2_200.0), ("decode", 300.0)),
    encode_act_gib=1.5,
    denoise_act_gib=2.5,
    decode_act_gib=1.2,
    cuda_overhead_gib=1.5,
)
MODEL_LTX2 = _ModelProfile(
    model_path="Lightricks/LTX-2",
    config_cls=LTX2PipelineConfig,
    components=(
        _CompProfile("transformer", 38.0, 2, 48, 1.2, 1, is_dit=True),
        _CompProfile("text_encoder", 24.0, 2, 48, 1.8, 1, is_encoder=True),
        _CompProfile("vae", 2.0, 2, 8, 0.3, 1, is_vae=True),
    ),
    num_steps=40,
    stage_ms=(("encode", 500.0), ("denoise", 18_000.0), ("decode", 2_500.0)),
    encode_act_gib=2.5,
    denoise_act_gib=7.5,
    decode_act_gib=4.0,
    cuda_overhead_gib=2.2,
)
MODEL_H3_LARGE_FP32_VAE = _ModelProfile(
    model_path="MiniMaxAI/MiniMax-H3",
    config_cls=MiniMaxH3PipelineConfig,
    components=(
        _CompProfile("transformer", 61.73, 2, 50, 2.2, 2, is_dit=True),
        _CompProfile("text_encoder", 48.0, 2, 50, 1.8, 1, is_encoder=True),
        _CompProfile("video_vae", 9.8, 4, 8, 0.8, 1, is_vae=True),
    ),
    num_steps=50,
    stage_ms=(("encode", 800.0), ("denoise", 45_000.0), ("decode", 4_000.0)),
    encode_act_gib=3.5,
    denoise_act_gib=10.5,
    decode_act_gib=5.0,
    cuda_overhead_gib=2.2,
    model_variant="fl2va",
)
MODEL_VIDU_S3_MINI = _ModelProfile(
    model_path="GensPI/Vidu-S3",
    config_cls=ViduS3PipelineConfig,
    components=(
        _CompProfile("transformer", 15.6, 1, 32, 0.6, 1, is_dit=True),
        _CompProfile("transformer_2", 15.6, 1, 32, 0.6, 1, is_dit=True),
        _CompProfile("text_encoder", 17.2, 2, 42, 1.71, 1, is_encoder=True),
        _CompProfile("vae", 0.5, 2, 6, 0.1, 1, is_vae=True),
    ),
    num_steps=20,
    stage_ms=(("encode", 400.0), ("denoise", 4_500.0), ("decode", 1_000.0)),
    encode_act_gib=2.0,
    denoise_act_gib=8.5,
    decode_act_gib=3.0,
    cuda_overhead_gib=1.9,
    dual_expert=True,
    model_variant="editing-mini",
)


def _derive_zero_flag_server_args(
    model: _ModelProfile,
    hw: _HwProfile,
    *,
    performance_mode: str,
    tp_size: int = 1,
    ulysses_degree: int = 1,
    cfg_parallel_degree: int = 1,
) -> tuple[ServerArgs, dict[str, str]]:
    """Construct a real ``ServerArgs`` through ``ServerArgsAutoTuner`` with no residency flags."""
    pipeline_config = model.config_cls()
    kwargs: dict[str, Any] = {
        "model_path": model.model_path,
        "performance_mode": performance_mode,
        "warmup_mode": "server",
        "num_gpus": hw.num_gpus,
        "log_level": "error",
    }
    if tp_size > 1:
        kwargs["tp_size"] = tp_size
    if ulysses_degree > 1:
        kwargs["ulysses_degree"] = ulysses_degree
    if cfg_parallel_degree > 1:
        kwargs["cfg_parallel_degree"] = cfg_parallel_degree
    if model.model_variant is not None:
        kwargs["model_variant"] = model.model_variant

    cap = _DeviceCap(*hw.capability)
    saved_env = os.environ.copy()
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(PipelineConfig, "from_kwargs", return_value=pipeline_config)
        )
        stack.enter_context(
            patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune.checkpoint_component_sizes",
                return_value=model.checkpoint_sizes(),
            )
        )
        stack.enter_context(
            patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune.dit_parameter_count",
                return_value=model.dit_params(),
            )
        )
        stack.enter_context(
            patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune._device_capacity_gb",
                return_value=hw.vram_gib,
            )
        )
        stack.enter_context(
            patch(
                "sglang.multimodal_gen.runtime.models.encoders.base.group_has_measured_topology",
                return_value=hw.has_p2p,
            )
        )
        stack.enter_context(
            patch.object(current_platform, "is_cpu", return_value=False)
        )
        stack.enter_context(
            patch.object(current_platform, "is_mps", return_value=False)
        )
        stack.enter_context(
            patch.object(current_platform, "is_rocm", return_value=False)
        )
        stack.enter_context(
            patch.object(current_platform, "is_xpu", return_value=False)
        )
        stack.enter_context(
            patch.object(current_platform, "is_npu", return_value=False)
        )
        stack.enter_context(
            patch.object(current_platform, "is_cuda", return_value=True)
        )
        stack.enter_context(
            patch.object(current_platform, "is_cuda_alike", return_value=True)
        )
        stack.enter_context(
            patch.object(
                current_platform,
                "enable_dit_layerwise_offload_by_default",
                return_value=True,
            )
        )
        stack.enter_context(
            patch.object(
                current_platform,
                "device_shares_host_memory",
                return_value=hw.unified_memory,
            )
        )
        stack.enter_context(
            patch.object(
                current_platform, "get_device_name", return_value=hw.device_name
            )
        )
        stack.enter_context(
            patch.object(torch.cuda, "get_device_name", return_value=hw.device_name)
        )
        stack.enter_context(
            patch.object(current_platform, "get_device_capability", return_value=cap)
        )
        stack.enter_context(
            patch.object(
                current_platform,
                "has_device_capability",
                side_effect=lambda req, **_kw: cap.to_int() >= req,
            )
        )
        stack.enter_context(
            patch.object(
                current_platform,
                "get_device_total_memory",
                return_value=int(round(hw.vram_gib * GIB_BYTES)),
            )
        )
        stack.enter_context(
            patch.object(
                current_platform,
                "get_available_gpu_memory",
                return_value=hw.avail_vram_gib,
            )
        )
        stack.enter_context(
            patch.object(
                current_platform,
                "get_available_gpu_memory_without_context",
                return_value=hw.avail_vram_gib,
            )
        )
        stack.enter_context(
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend",
                return_value=None,
            )
        )
        stack.enter_context(
            patch.object(ServerArgs, "_adjust_network_ports", return_value=None)
        )
        try:
            args = ServerArgs.from_dict(kwargs)
            modes = {c.name: args.residency_mode(c.name) for c in model.components}
            return args, modes
        finally:
            os.environ.clear()
            os.environ.update(saved_env)


def _sharded_weight_gib(
    comp: _CompProfile, hw: _HwProfile, *, tp_size: int
) -> tuple[float, float]:
    if comp.is_dit:
        div = max(1, tp_size)
    elif comp.is_encoder:
        div = hw.num_gpus if (hw.num_gpus > tp_size and hw.has_p2p) else max(1, tp_size)
    else:
        div = 1
    w = comp.weight_gib / div
    unmanaged = min(w * 0.5, comp.unmanaged_gib / div)
    return w, unmanaged


def _phase_activations_gib(
    model: _ModelProfile, *, tp_size: int, ulysses_degree: int
) -> tuple[float, float, float]:
    sp = max(1, ulysses_degree)
    tp_scale = 1.0 / (tp_size**0.45)
    enc = model.encode_act_gib / max(1.0, tp_size**0.35) + model.cuda_overhead_gib
    den = (model.denoise_act_gib / sp) * tp_scale + model.cuda_overhead_gib
    dec = model.decode_act_gib / min(sp, 2) + model.cuda_overhead_gib
    return enc, den, dec


def _run_calibrated_planner(
    model: _ModelProfile,
    hw: _HwProfile,
    init_modes: dict[str, str],
    *,
    tp_size: int = 1,
    ulysses_degree: int = 1,
) -> tuple[dict[str, str], dict[str, int], float, int, int]:
    """Run real ``plan_auto_residency`` from ``init_modes`` and return placed state."""
    enc_act, den_act, dec_act = _phase_activations_gib(
        model, tp_size=tp_size, ulysses_degree=ulysses_degree
    )
    weights_b: dict[str, int] = {}
    unmanaged_b: dict[str, int] = {}
    for c in model.components:
        w_g, u_g = _sharded_weight_gib(c, hw, tp_size=tp_size)
        weights_b[c.name] = int(round(w_g * GIB_BYTES))
        unmanaged_b[c.name] = int(round(u_g * GIB_BYTES))

    if hw.unified_memory:
        host_pin_cap = 0
        host_trans = int(round(hw.avail_host_gib * 0.25 * GIB_BYTES))
    else:
        pin_budget = HostPinBudget(
            available_bytes=int(round(hw.avail_host_gib * GIB_BYTES)),
            node_local_ranks=hw.num_gpus,
        )
        host_pin_cap = pin_budget.planning_capacity_bytes
        host_trans = max(
            0,
            int(round(hw.avail_host_gib * GIB_BYTES)) // hw.num_gpus - 4 * GIB_BYTES,
        )

    rem_pin = host_pin_cap
    init_pinned: dict[str, int] = {}
    for c in model.components:
        managed = max(0, weights_b[c.name] - unmanaged_b[c.name])
        if init_modes[c.name] == LAYERWISE_OFFLOAD and managed > 0:
            per_l = managed // c.num_layers
            n_pin = min(c.num_layers, rem_pin // max(1, per_l))
            init_pinned[c.name] = n_pin * per_l
            rem_pin -= init_pinned[c.name]
        else:
            init_pinned[c.name] = 0

    def _peak_gib(modes: dict[str, str], layers: dict[str, int]) -> dict[str, float]:
        perm = 0.0
        extra: dict[str, float] = {}
        for c in model.components:
            w = weights_b[c.name] / GIB_BYTES
            u = unmanaged_b[c.name] / GIB_BYTES
            m = modes[c.name]
            if m == RESIDENT:
                perm += w
                extra[c.name] = 0.0
            elif m in (COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD):
                extra[c.name] = w
            else:
                k = layers.get(c.name, 0)
                per_l = max(0.0, w - u) / c.num_layers
                win = min(c.prefetch_layers, max(0, c.num_layers - k))
                extra[c.name] = u + (k + win) * per_l
        vae_name = next(c.name for c in model.components if c.is_vae)
        out = {
            "encode": perm + extra["text_encoder"] + enc_act,
            "decode": perm + extra[vae_name] + dec_act,
        }
        if model.dual_expert:
            out["denoise_1"] = perm + extra["transformer"] + den_act
            out["denoise_2"] = perm + extra["transformer_2"] + den_act
        else:
            out["denoise"] = perm + extra["transformer"] + den_act
        return out

    init_layers = {c.name: 0 for c in model.components}
    init_peaks = _peak_gib(init_modes, init_layers)
    init_peak_gib = max(init_peaks.values())
    budget_b = int(round(hw.avail_vram_gib * GIB_BYTES))
    warmup_oom = init_peak_gib > hw.avail_vram_gib

    pageable_mult = DEFAULT_H2D_BANDWIDTH.pageable_cost_multiplier()
    candidates: list[ResidencyTarget] = []
    cur_dev: dict[str, int] = {}
    cur_act: dict[str, int] = {}
    for c in model.components:
        w = weights_b[c.name]
        u = unmanaged_b[c.name]
        managed = max(0, w - u)
        per_l = managed // c.num_layers
        uses = (
            max(1, model.num_steps // 2 if model.dual_expert else model.num_steps)
            if c.is_dit
            else 1
        )
        cur_mode = init_modes[c.name]
        cur_perm = cur_mode == RESIDENT
        cur_inactive = w if cur_perm else 0
        cur_active = (
            u + min(c.prefetch_layers, c.num_layers) * per_l
            if cur_mode == LAYERWISE_OFFLOAD
            else w
        )
        cur_dev[c.name] = cur_inactive
        cur_act[c.name] = cur_active
        max_transfer = max(
            round(pageable_mult * managed * uses), round(pageable_mult * w)
        )
        coarse_transfer = round(pageable_mult * w)
        cur_pin = init_pinned[c.name]

        candidates.append(
            ResidencyTarget(
                component_name=c.name,
                residency_mode=cur_mode,
                target_residency_mode=COMPONENT_OFFLOAD,
                target_resident_weight_bytes=0,
                h2d_bytes_per_request=max(0, max_transfer - coarse_transfer),
                pinned_host_delta_bytes=-cur_pin,
                host_unpin_scratch_bytes=cur_pin,
                device_transition_delta_bytes=-cur_inactive,
                active_device_delta_bytes=w - cur_active,
                present_device_delta_bytes=w - cur_active,
                inactive_device_delta_bytes=-cur_inactive,
                current_placement=(cur_mode == COMPONENT_OFFLOAD),
                target_device_weight_bytes=0,
                target_pinned_host_bytes=0,
            )
        )
        candidates.append(
            ResidencyTarget(
                component_name=c.name,
                residency_mode=cur_mode,
                target_residency_mode=RESIDENT,
                target_resident_weight_bytes=w,
                h2d_bytes_per_request=max_transfer,
                pinned_host_delta_bytes=-cur_pin,
                host_unpin_scratch_bytes=cur_pin,
                device_transition_delta_bytes=w - cur_inactive,
                permanent_residency=True,
                active_device_delta_bytes=w - cur_active,
                present_device_delta_bytes=w - cur_inactive,
                inactive_device_delta_bytes=w - cur_inactive,
                current_placement=cur_perm,
                target_device_weight_bytes=w,
                target_pinned_host_bytes=0,
            )
        )
        k_values = list(range(c.num_layers)) if uses > 1 else [0]
        for k in k_values:
            streamed = c.num_layers - k
            win = min(c.prefetch_layers, streamed)
            peak_dev = u + (k + win) * per_l
            pin_choices = {0}
            if not hw.unified_memory:
                pin_choices.update({managed, streamed * per_l})
            if cur_mode == LAYERWISE_OFFLOAD and k == 0:
                pin_choices.add(cur_pin)
            for p_bytes in sorted(pin_choices):
                p_l = min(c.num_layers, p_bytes // max(1, per_l))
                p_str = min(streamed, p_l)
                pg_str = streamed - p_str
                p_res = min(k, p_l - p_str)
                pg_res = k - p_res
                t_work = (p_str * uses + p_res) * per_l + round(
                    pageable_mult * (pg_str * uses + pg_res) * per_l
                )
                candidates.append(
                    ResidencyTarget(
                        component_name=c.name,
                        residency_mode=cur_mode,
                        target_residency_mode=LAYERWISE_OFFLOAD,
                        target_resident_weight_bytes=k * per_l,
                        h2d_bytes_per_request=max(0, max_transfer - t_work),
                        target_layerwise_resident_layers=(k,),
                        target_layerwise_pinned_layers=(tuple(range(p_l)),),
                        pinned_host_delta_bytes=p_bytes - cur_pin,
                        host_unpin_scratch_bytes=max(0, cur_pin - p_bytes),
                        host_pin_scratch_bytes=max(0, p_bytes - cur_pin),
                        device_transition_delta_bytes=-cur_inactive,
                        active_device_delta_bytes=peak_dev - cur_active,
                        present_device_delta_bytes=-cur_inactive,
                        inactive_device_delta_bytes=-cur_inactive,
                        current_placement=(
                            cur_mode == LAYERWISE_OFFLOAD
                            and k == 0
                            and p_bytes == cur_pin
                        ),
                        target_device_weight_bytes=u + k * per_l,
                        target_pinned_host_bytes=p_bytes,
                    )
                )

    stage_ns = {k: int(v * 1_000_000) for k, v in model.stage_ms}
    req_ns = sum(stage_ns.values())
    vae_name = next(c.name for c in model.components if c.is_vae)
    comp_stages = {
        "text_encoder": ("encode",),
        vae_name: ("decode",),
        **{c.name: ("denoise",) for c in model.components if c.is_dit},
    }
    savings = estimate_candidate_latency_savings_ns(
        candidates=candidates,
        request_duration_ns=req_ns,
        stage_duration_ns=stage_ns,
        component_stages=comp_stages,
        h2d_bandwidth=DEFAULT_H2D_BANDWIDTH,
    )

    perm_names = tuple(
        c.name for c in model.components if init_modes[c.name] == RESIDENT
    )
    phase_peaks_b: dict[str, int] = {}
    phase_active: dict[str, tuple[str, ...]] = {}
    phase_used: dict[str, tuple[str, ...]] = {}

    def _add(pname: str, used: tuple[str, ...], peak_g: float) -> None:
        phase_peaks_b[pname] = int(round(peak_g * GIB_BYTES))
        phase_active[pname] = tuple(sorted(set(perm_names) | set(used)))
        phase_used[pname] = used

    _add("0:encode:use:text_encoder", ("text_encoder",), init_peaks["encode"])
    if model.dual_expert:
        _add("1:denoise:use:transformer", ("transformer",), init_peaks["denoise_1"])
        _add("2:denoise:use:transformer_2", ("transformer_2",), init_peaks["denoise_2"])
    else:
        _add("1:denoise:use:transformer", ("transformer",), init_peaks["denoise"])
    _add(f"3:decode:use:{vae_name}", (vae_name,), init_peaks["decode"])

    reports = [
        RankResidencyReport(
            rank=r,
            node_rank=0,
            budget_bytes=budget_b,
            estimated_peak_bytes=int(round(init_peak_gib * GIB_BYTES)),
            target_workload_measured=not warmup_oom,
            estimated_peak_bytes_by_phase=phase_peaks_b,
            active_components_by_phase=phase_active,
            used_components_by_phase=phase_used,
            current_device_weight_bytes_by_component=cur_dev,
            current_active_weight_bytes_by_component=cur_act,
            pinned_host_bytes=sum(init_pinned.values()),
            host_pin_capacity_bytes=host_pin_cap,
            host_transition_headroom_bytes=host_trans,
            device_transition_allocated_bytes=sum(cur_dev.values()),
            estimated_request_duration_ns=req_ns,
            candidate_latency_savings_ns=savings,
            candidates=candidates,
            warmup_oom=warmup_oom,
            require_feasible_placement=warmup_oom,
        )
        for r in range(hw.num_gpus)
    ]

    plan = plan_auto_residency(reports=reports)
    assert plan.skip_reason is None, f"unexpected planner skip: {plan.skip_reason}"
    final_modes = dict(init_modes)
    final_layers = dict(init_layers)
    for change in plan.changes:
        final_modes[change.component_name] = change.target_mode()
        final_layers[change.component_name] = (
            change.target_layerwise_resident_layers[0]
            if change.target_layerwise_resident_layers is not None
            else 0
        )
    final_peak_gib = max(_peak_gib(final_modes, final_layers).values())
    node_pinned = sum(plan.host_pin_target_bytes_by_rank.values())
    node_pin_cap = host_pin_cap * hw.num_gpus
    return final_modes, final_layers, final_peak_gib, node_pinned, node_pin_cap


# ============================================================================
# 1. Passing Zero-Flag Regression Guards (active on origin/main today)
# ============================================================================


@pytest.mark.parametrize(
    "model, hw, tp, ulysses, cfg, expect_adaln",
    [
        (MODEL_H3, HW_4090_8, 8, 1, 1, True),
        (MODEL_H3, HW_5090_8, 8, 1, 1, True),
        (MODEL_H3, HW_PRO6000_4, 2, 2, 1, True),
        (MODEL_H3, HW_H100_2, 2, 1, 1, True),
        (MODEL_H3, HW_H100_4, 2, 2, 1, True),
        (MODEL_H3, HW_H200_1, 1, 1, 1, True),
        (MODEL_H3, HW_B300_1, 1, 1, 1, True),
        (MODEL_WAN22_A14B, HW_5090_8, 4, 1, 2, False),
        (MODEL_WAN22_A14B, HW_PRO6000_4, 1, 2, 2, False),
        (MODEL_WAN22_A14B, HW_B200_1, 1, 1, 1, False),
    ],
    ids=[
        "8x4090-h3-tp8",
        "8x5090-h3-tp8",
        "4xpro6000-h3-tp2-u2",
        "2xh100-h3-tp2",
        "4xh100-h3-tp2-u2",
        "1xh200-h3",
        "1xb300-h3",
        "8x5090-wan22-tp4-cfg2",
        "4xpro6000-wan22-cfg2-u2",
        "1xb200-wan22",
    ],
)
def test_zero_flag_speed_keeps_sharded_dit_and_vae_resident(
    model, hw, tp, ulysses, cfg, expect_adaln
):
    """Sharded multi-GPU and high-VRAM speed launches keep DiT + VAE resident."""
    args, modes = _derive_zero_flag_server_args(
        model,
        hw,
        performance_mode="speed",
        tp_size=tp,
        ulysses_degree=ulysses,
        cfg_parallel_degree=cfg,
    )
    vae_name = next(c.name for c in model.components if c.is_vae)
    assert modes["transformer"] == RESIDENT
    if model.dual_expert:
        assert modes["transformer_2"] == RESIDENT
    assert modes[vae_name] == RESIDENT
    assert bool(args.minimax_h3_adaln_online) is expect_adaln


def test_zero_flag_speed_dual_expert_uses_snapshot_offload_on_80g_h100():
    """Tight 80 GiB H100 uses zero-D2H snapshot-offload for Wan2.2 dual experts."""
    _args_h100, modes_h100 = _derive_zero_flag_server_args(
        MODEL_WAN22_A14B, HW_H100_1, performance_mode="speed"
    )
    assert modes_h100["transformer"] == SNAPSHOT_OFFLOAD
    assert modes_h100["transformer_2"] == SNAPSHOT_OFFLOAD
    assert modes_h100["text_encoder"] == RESIDENT
    assert modes_h100["vae"] == RESIDENT

    _args_pro, modes_pro = _derive_zero_flag_server_args(
        MODEL_WAN22_A14B, HW_PRO6000_1, performance_mode="speed"
    )
    assert modes_pro["transformer"] == RESIDENT
    assert modes_pro["transformer_2"] == RESIDENT
    assert modes_pro["text_encoder"] == RESIDENT


@pytest.mark.parametrize(
    "model, hw, expect_adaln",
    [
        (MODEL_H3, HW_H200_1, True),
        (MODEL_H3, HW_B300_1, True),
        (MODEL_WAN22_A14B, HW_B200_1, False),
        (MODEL_H3_IMAGE, HW_GB10_1, True),
    ],
    ids=["1xh200-h3", "1xb300-h3", "1xb200-wan22", "1xgb10-h3-image"],
)
def test_zero_flag_auto_high_vram_keeps_all_components_resident(
    model, hw, expect_adaln
):
    """High-VRAM and GB10 H3-Image auto launches keep every component resident."""
    args, modes = _derive_zero_flag_server_args(model, hw, performance_mode="auto")
    for comp in model.components:
        assert modes[comp.name] == RESIDENT
    assert bool(args.minimax_h3_adaln_online) is expect_adaln


@pytest.mark.parametrize(
    "model, hw, tp, ulysses, cfg, expected_dit, expected_te, expected_vae",
    [
        (MODEL_ZIMAGE_TURBO, HW_4090_1, 1, 1, 1, RESIDENT, LAYERWISE_OFFLOAD, RESIDENT),
        (MODEL_ZIMAGE_TURBO, HW_5090_1, 1, 1, 1, RESIDENT, RESIDENT, RESIDENT),
        (MODEL_WAN22_5B, HW_5090_1, 1, 1, 1, RESIDENT, LAYERWISE_OFFLOAD, RESIDENT),
        (
            MODEL_QWEN_IMAGE_21,
            HW_5090_1,
            1,
            1,
            1,
            RESIDENT,
            LAYERWISE_OFFLOAD,
            RESIDENT,
        ),
        (MODEL_QWEN_IMAGE, HW_5090_2, 2, 1, 1, RESIDENT, LAYERWISE_OFFLOAD, RESIDENT),
        (MODEL_WAN22_A14B, HW_4090_8, 8, 1, 1, RESIDENT, RESIDENT, RESIDENT),
        (MODEL_WAN22_A14B, HW_5090_8, 4, 1, 2, RESIDENT, LAYERWISE_OFFLOAD, RESIDENT),
        (MODEL_WAN22_A14B, HW_PRO6000_1, 1, 1, 1, RESIDENT, RESIDENT, RESIDENT),
        (MODEL_WAN22_A14B, HW_PRO6000_4, 1, 2, 2, RESIDENT, RESIDENT, RESIDENT),
        (MODEL_QWEN_IMAGE, HW_H100_1, 1, 1, 1, RESIDENT, RESIDENT, RESIDENT),
        (MODEL_LTX2, HW_H100_1, 1, 1, 1, RESIDENT, RESIDENT, RESIDENT),
        (MODEL_WAN22_A14B, HW_H100_8, 1, 4, 2, RESIDENT, RESIDENT, RESIDENT),
    ],
    ids=[
        "4090-zimage-turbo",
        "5090-zimage-turbo",
        "5090-wan22-5b",
        "5090-qwen21",
        "2x5090-tp2-qwen-image",
        "8x4090-tp8-wan22",
        "8x5090-tp4cfg2-wan22",
        "1xpro6000-wan22",
        "4xpro6000-cfg2u2-wan22",
        "1xh100-qwen-image",
        "1xh100-ltx2",
        "8xh100-cfg2u4-wan22",
    ],
)
def test_calibrated_planner_promotes_within_vram_and_hostpin_limits(
    model, hw, tp, ulysses, cfg, expected_dit, expected_te, expected_vae
):
    """Calibrated planner promotes eligible components without violating VRAM or HostPin caps."""
    _args, init_modes = _derive_zero_flag_server_args(
        model,
        hw,
        performance_mode="auto",
        tp_size=tp,
        ulysses_degree=ulysses,
        cfg_parallel_degree=cfg,
    )
    modes, _layers, peak_gib, node_pinned, node_pin_cap = _run_calibrated_planner(
        model, hw, init_modes, tp_size=tp, ulysses_degree=ulysses
    )
    vae_name = next(c.name for c in model.components if c.is_vae)
    assert modes["transformer"] == expected_dit
    if model.dual_expert:
        assert modes["transformer_2"] == expected_dit
    assert modes["text_encoder"] == expected_te
    assert modes[vae_name] == expected_vae

    reserve_gib = (
        _vram_reserve_bytes(
            int(round(hw.avail_vram_gib * GIB_BYTES)), target_workload_measured=True
        )
        / GIB_BYTES
    )
    assert peak_gib <= hw.avail_vram_gib - reserve_gib + 0.05
    assert node_pinned <= node_pin_cap


def test_calibrated_planner_promotes_partial_dit_layers_on_5090_ltx2():
    """On 32 GiB, static auto keeps the 2 GiB VAE resident and planner maximizes DiT layers."""
    _args, init_modes = _derive_zero_flag_server_args(
        MODEL_LTX2, HW_5090_1_256H, performance_mode="auto"
    )
    assert init_modes["vae"] == RESIDENT
    modes, layers, peak_gib, node_pinned, node_pin_cap = _run_calibrated_planner(
        MODEL_LTX2, HW_5090_1_256H, init_modes
    )
    assert modes["transformer"] == LAYERWISE_OFFLOAD
    assert 18 <= layers["transformer"] <= 24
    assert modes["text_encoder"] == LAYERWISE_OFFLOAD
    assert peak_gib <= HW_5090_1_256H.avail_vram_gib - 3.0
    assert node_pinned <= node_pin_cap


def test_calibrated_planner_respects_tight_64g_host_pin_cap_on_4090_h3():
    """On a 64 GiB host, planner stays within HostPinBudget while promoting the 1.5 GiB VAE."""
    _args, init_modes = _derive_zero_flag_server_args(
        MODEL_H3, HW_4090_1, performance_mode="auto"
    )
    modes, _layers, peak_gib, node_pinned, node_pin_cap = _run_calibrated_planner(
        MODEL_H3, HW_4090_1, init_modes
    )
    assert modes["video_vae"] == RESIDENT
    assert modes["transformer"] == LAYERWISE_OFFLOAD
    assert modes["text_encoder"] == LAYERWISE_OFFLOAD
    assert node_pinned <= node_pin_cap
    assert peak_gib <= HW_4090_1.avail_vram_gib


def test_calibrated_planner_recovers_from_warmup_oom_by_demoting_encoder():
    """An over-placed all-resident start on 32 GiB recovers by demoting only text_encoder."""
    all_resident = {c.name: RESIDENT for c in MODEL_QWEN_IMAGE_21.components}
    modes, _layers, peak_gib, _pinned, _cap = _run_calibrated_planner(
        MODEL_QWEN_IMAGE_21, HW_5090_1, all_resident
    )
    assert modes["transformer"] == RESIDENT
    assert modes["vae"] == RESIDENT
    assert modes["text_encoder"] != RESIDENT
    assert peak_gib <= HW_5090_1.avail_vram_gib - 3.0


# ============================================================================
# 2. Zero-Flag Residency Derivation & Planner Regression Guards
# ============================================================================


@pytest.mark.parametrize(
    "model, hw, tp, ulysses, cfg",
    [
        (MODEL_H3, HW_4090_8, 8, 1, 1),
        (MODEL_H3, HW_5090_8, 8, 1, 1),
        (MODEL_H3, HW_H100_4, 2, 2, 1),
        (MODEL_WAN22_A14B, HW_4090_8, 8, 1, 1),
        (MODEL_WAN22_A14B, HW_5090_8, 4, 1, 2),
    ],
    ids=[
        "8x4090-h3-tp8",
        "8x5090-h3-tp8",
        "4xh100-h3-tp2-u2",
        "8x4090-wan22-tp8",
        "8x5090-wan22-tp4-cfg2",
    ],
)
def test_auto_sharded_multi_gpu_keeps_fitting_dit_out_of_layerwise(
    model, hw, tp, ulysses, cfg
):
    """Sharded multi-GPU auto launches keep a fitting DiT out of layerwise offload."""
    args, modes = _derive_zero_flag_server_args(
        model,
        hw,
        performance_mode="auto",
        tp_size=tp,
        ulysses_degree=ulysses,
        cfg_parallel_degree=cfg,
    )
    assert modes["transformer"] != LAYERWISE_OFFLOAD
    if model is MODEL_H3:
        assert args.minimax_h3_adaln_online is True


@pytest.mark.parametrize(
    "model, hw, expected_vae_mode",
    [
        (MODEL_H3, HW_4090_1, RESIDENT),
        (MODEL_WAN22_5B, HW_5090_1, RESIDENT),
        (MODEL_LTX2, HW_H100_1, RESIDENT),
        (MODEL_H3_LARGE_FP32_VAE, HW_4090_1, LAYERWISE_OFFLOAD),
        (MODEL_H3_LARGE_FP32_VAE, HW_5090_1, LAYERWISE_OFFLOAD),
        (MODEL_H3_LARGE_FP32_VAE, HW_H100_1, RESIDENT),
    ],
    ids=[
        "4090-h3-small-vae",
        "5090-wan22-5b-vae",
        "1xh100-ltx2-vae",
        "4090-h3-9.8g-fp32-vae",
        "5090-h3-9.8g-fp32-vae",
        "1xh100-h3-9.8g-fp32-vae",
    ],
)
def test_auto_vae_residency_follows_sized_vram_share(model, hw, expected_vae_mode):
    """Small VAEs stay resident while large fp32 VAEs still stream on tight cards."""
    _args, modes = _derive_zero_flag_server_args(model, hw, performance_mode="auto")
    vae_name = next(c.name for c in model.components if c.is_vae)
    assert modes[vae_name] == expected_vae_mode


@pytest.mark.parametrize(
    "hw, tp, ulysses",
    [
        (HW_H100_2, 2, 1),
        (HW_H100_4, 2, 2),
        (HW_PRO6000_4, 2, 2),
    ],
    ids=["2xh100-h3-tp2", "4xh100-h3-tp2-u2", "4xpro6000-h3-tp2-u2"],
)
def test_planner_promotes_layerwise_dit_to_resident_when_it_fits_with_headroom(
    hw, tp, ulysses
):
    """Planner promotes a layerwise DiT to RESIDENT whenever full DiT fits inside budget."""
    init_modes = {
        "transformer": LAYERWISE_OFFLOAD,
        "text_encoder": LAYERWISE_OFFLOAD,
        "video_vae": LAYERWISE_OFFLOAD,
    }
    modes, _layers, _peak, _pinned, _cap = _run_calibrated_planner(
        MODEL_H3, hw, init_modes, tp_size=tp, ulysses_degree=ulysses
    )
    assert modes["transformer"] == RESIDENT


def test_minimax_h3_image_on_24g_card_streams_overflowing_dit_and_encoder_layerwise():
    """A 61.7 GiB DiT and 48 GiB encoder on a 24 GiB GPU stream layerwise instead of OOMing."""
    args, modes = _derive_zero_flag_server_args(
        MODEL_H3_IMAGE, HW_4090_1, performance_mode="auto"
    )
    assert modes["transformer"] == LAYERWISE_OFFLOAD
    assert modes["text_encoder"] == LAYERWISE_OFFLOAD
    assert modes["video_vae"] == RESIDENT
    assert args.pipeline_config.supports_auto_residency is True
    with patch.object(current_platform, "is_cuda", return_value=True):
        assert (
            auto_residency_args_skip_reason(args) == "residency planner not available"
        )


def test_minimax_h3_image_speed_mode_on_gb10_enables_online_adaln():
    """GB10 speed mode for MiniMax-H3-Image auto-enables online AdaLN instead of crashing."""
    args, modes = _derive_zero_flag_server_args(
        MODEL_H3_IMAGE, HW_GB10_1, performance_mode="speed"
    )
    assert args.minimax_h3_adaln_online is True
    assert modes["transformer"] == RESIDENT


def test_vidu_s3_24g_falls_back_to_layerwise_and_editing_is_not_realtime():
    """Vidu-S3 editing-mini streams DiTs below 28 GiB and stays eligible for offline warmup."""
    args, modes = _derive_zero_flag_server_args(
        MODEL_VIDU_S3_MINI, HW_4090_1, performance_mode="auto"
    )
    assert modes["transformer"] == LAYERWISE_OFFLOAD
    assert modes["transformer_2"] == LAYERWISE_OFFLOAD
    assert modes["vae"] == RESIDENT
    assert modes["text_encoder"] != LAYERWISE_OFFLOAD
    assert not has_realtime_model_adapter(args)
    with patch.object(current_platform, "is_cuda", return_value=True):
        assert (
            auto_residency_args_skip_reason(args) == "residency planner not available"
        )

    avatar_model = msgspec.structs.replace(
        MODEL_VIDU_S3_MINI, model_variant="avatar-mini"
    )
    avatar_args, _avatar_modes = _derive_zero_flag_server_args(
        avatar_model, HW_5090_1, performance_mode="auto"
    )
    assert has_realtime_model_adapter(avatar_args)
    with patch.object(current_platform, "is_cuda", return_value=True):
        assert (
            auto_residency_args_skip_reason(avatar_args)
            == "realtime serving has no representative synthetic warmup"
        )


@pytest.mark.parametrize(
    "model, hw, tp, ulysses, cfg, forbidden_all_resident",
    [
        (MODEL_ZIMAGE_TURBO, HW_4090_1, 1, 1, 1, True),
        (MODEL_WAN22_5B, HW_5090_1, 1, 1, 1, True),
        (MODEL_QWEN_IMAGE_21, HW_5090_1, 1, 1, 1, True),
        (MODEL_QWEN_IMAGE, HW_5090_2, 2, 1, 1, True),
        (MODEL_H3, HW_PRO6000_4, 1, 4, 1, True),
        (MODEL_WAN22_A14B, HW_4090_8, 4, 1, 2, False),
    ],
    ids=[
        "4090-zimage-speed-oom",
        "5090-wan22-5b-speed-oom",
        "5090-qwen21-speed-oom",
        "2x5090-tp2-qwen-image-speed-oom",
        "4xpro6000-u4-h3-no-p2p-speed-oom",
        "8x4090-tp4cfg2-wan22-speed-oom",
    ],
)
def test_speed_mode_does_not_overplace_beyond_activation_headroom(
    model, hw, tp, ulysses, cfg, forbidden_all_resident
):
    """Speed mode leaves activation headroom and uses sharded dual-expert snapshot offload."""
    _args, modes = _derive_zero_flag_server_args(
        model,
        hw,
        performance_mode="speed",
        tp_size=tp,
        ulysses_degree=ulysses,
        cfg_parallel_degree=cfg,
    )
    if forbidden_all_resident:
        assert not all(modes[c.name] == RESIDENT for c in model.components)
    else:
        assert modes["transformer"] == SNAPSHOT_OFFLOAD
        assert modes["transformer_2"] == SNAPSHOT_OFFLOAD
        assert modes["text_encoder"] == SNAPSHOT_OFFLOAD


@pytest.mark.parametrize(
    "hw, tp, ulysses, cfg",
    [
        (HW_4090_8, 8, 1, 1),
        (HW_H100_8, 1, 4, 2),
    ],
    ids=["8x4090-tp8-wan22", "8xh100-cfg2u4-wan22"],
)
def test_speed_mode_sharded_dual_expert_headroom_keeps_fitting_components_resident(
    hw, tp, ulysses, cfg
):
    """Sharded dual-expert speed deployments avoid unnecessary offload when headroom fits."""
    _args, modes = _derive_zero_flag_server_args(
        MODEL_WAN22_A14B,
        hw,
        performance_mode="speed",
        tp_size=tp,
        ulysses_degree=ulysses,
        cfg_parallel_degree=cfg,
    )
    for comp in MODEL_WAN22_A14B.components:
        assert modes[comp.name] == RESIDENT
