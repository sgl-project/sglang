# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
"""ERNIE 5.5 low-latency construction and weight-loading binding."""

from __future__ import annotations

from sglang.srt.kernel_plugins.nvidia.settings import megakernel_enabled

LOW_LATENCY_GEMM_PLAN_ATTR = "_low_latency_gemm_plan"


def register_linear_hooks() -> None:
    from sgl_nvidia_mega.ernie55.low_latency_gemm import Ernie5_5LowLatencyGemm

    Ernie5_5LowLatencyGemm.register_hooks()


def has_low_latency_gemm_plan(linear) -> bool:
    return getattr(linear, LOW_LATENCY_GEMM_PLAN_ATTR, None) is not None


def low_latency_moe_enabled(quant_config) -> bool:
    if not megakernel_enabled():
        return False
    from sgl_nvidia_mega.ernie55.low_latency_moe import Ernie5_5LowLatencyMoE

    return Ernie5_5LowLatencyMoE.enabled(quant_config)


def bind_low_latency_moe(moe):
    if not moe._shared_sharded:
        return None
    register_linear_hooks()
    from sgl_nvidia_mega.ernie55.low_latency_moe import Ernie5_5LowLatencyMoE

    runtime = Ernie5_5LowLatencyMoE(moe)
    for key, owner in runtime.weight_owners.items():
        method = owner.quant_method
        original = method.process_weights_after_loading

        def process(layer, *args, _key=key, _original=original, **kwargs):
            runtime.process_weights(_key, _original, layer, *args, **kwargs)

        method.process_weights_after_loading = process
    moe.experts.quant_method.apply = runtime._apply_experts
    moe.shared_experts.gate_up_proj.quant_method.apply = runtime._apply_shared_up
    return runtime


def after_weight_load(linear, callback) -> None:
    method = linear.quant_method
    original = method.process_weights_after_loading

    def process(layer, *args, **kwargs):
        original(layer, *args, **kwargs)
        callback()

    method.process_weights_after_loading = process


def build_low_latency_attention(config, layer_id, quant_config, prefix, alt_streams):
    from sgl_nvidia_mega.ernie55.low_latency_attention import (
        Ernie5_5LowLatencyHcaAttention,
        Ernie5_5LowLatencyMlaAttention,
    )

    cls = (
        Ernie5_5LowLatencyMlaAttention
        if layer_id in config.mla_layer_ids
        else Ernie5_5LowLatencyHcaAttention
    )
    return cls(config, layer_id, quant_config, prefix, alt_streams)


def bind_low_latency_mhc(layers, layer_ids, *, draft=False):
    layer_ids = list(layer_ids)
    if not layer_ids:
        return None
    register_linear_hooks()
    from sgl_nvidia_mega.ernie55.low_latency_mhc import Ernie5_5LowLatencyMhcChain

    if Ernie5_5LowLatencyMhcChain.supported():
        return Ernie5_5LowLatencyMhcChain(layers, layer_ids, draft=draft)
    return None
