"""Which XPU optimizations a process turns on: the DeepSeek-V4.1 ones only.

The XPU optimizations written for DeepSeek-V4.1 partly live on shared paths
(the sgl-kernel-xpu MXFP4 MoE, ``sgl_kernel.ccl.reduce_scatter``, the
MXFP8 linear helpers, the prefill-CP runner). They are on by default for
DeepSeek-V4.1 on XPU and off for every other model, which keeps its current
behavior: ``configure`` runs when a DeepseekV4ForCausalLM is built, before its
layers, and the gated code asks ``enabled()`` / ``cp_enabled()``.

Each path also needs its sgl-kernel-xpu kernel (``flash_mla_features()``,
``fused_experts_features()``, ``mxfp8_linear_supported``,
``ccl.push_reduce_scatter_supported``) and falls back without it. The replicated
shared expert under CP follows ``cp_enabled()`` through the MoE shared-expert
configuration helper. Runtime reset clears this state and the mirrored kernel
switches before the next engine in the process.
"""

from __future__ import annotations

import logging

from sglang.srt.environ import envs
from sglang.srt.runtime_context import XpuFlags, get_context
from sglang.srt.utils import is_xpu

logger = logging.getLogger(__name__)


def _flags() -> XpuFlags:
    return get_context().flags.xpu


def is_dsv41_xpu_model(hf_config) -> bool:
    return is_xpu() and hf_config.model_type == "deepseek_v41"


def enabled() -> bool:
    """DeepSeek-V4.1 on XPU: the model-specific XPU paths are on."""
    return _flags().dsv41


def cp_enabled() -> bool:
    """DeepSeek-V4.1 on XPU with prefill CP: the CP-only XPU paths are on."""
    return _flags().dsv41_prefill_cp


def moe_mxfp4_input_enabled() -> bool:
    """DeepSeek-V4.1 on XPU with an sgl-kernel-xpu whose ``fused_experts`` takes
    MXFP4 activations quantized ahead of it: the fused MoE quant, the Triton
    combine and the CP MXFP4 gather are on."""
    return _flags().dsv41_moe_mxfp4_input


def cp_fp8_comm_enabled() -> bool:
    """The FP8 CP MoE combine + reduce-scatter (e4m3 blocks, ~2% relative error),
    wherever the push reduce-scatter runs (``ccl.fp8_reduce_scatter_enabled``)."""
    return cp_enabled()


def mxfp8_prepacked_linear_enabled() -> bool:
    """MXFP8 dense linears keep a prepacked weight copy (~5 GB per rank) for
    ``sgl_kernel.mxfp8_linear`` where ``mxfp8_linear_supported`` says so."""
    return enabled()


def indexer_tp_shard_enabled() -> bool:
    """SGLANG_OPT_DSV4_INDEXER_TP_SHARD; unset means on for DeepSeek-V4.1 on XPU."""
    value = envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.get()
    return enabled() if value is None else bool(value)


def fp8_direct_prefill_enabled() -> bool:
    """Sparse prefill reads the MXFP8 paged caches directly where
    ``flash_mla_features().fp8_paged_prefill`` says so."""
    return enabled()


def configure(hf_config, enable_prefill_cp: bool) -> None:
    """Set this process's DeepSeek-V4.1 XPU paths for the DeepseekV4ForCausalLM
    being built: on for DeepSeek-V4.1 on XPU (the CP-only ones under prefill CP),
    off otherwise. An MTP draft shares the target's config; the DSpark draft
    never calls this."""
    flags = _flags()
    on = is_dsv41_xpu_model(hf_config)
    cp_on = on and bool(enable_prefill_cp)
    if (on, cp_on) == (flags.dsv41, flags.dsv41_prefill_cp):
        return
    flags.dsv41, flags.dsv41_prefill_cp = on, cp_on
    if on:
        logger.info("DeepSeek-V4.1 XPU optimizations on (prefill CP: %s)", cp_on)
    _apply_kernel_switches(flags)


def turn_off_kernel_switches() -> None:
    """Turn off sgl-kernel-xpu's process-wide switches before runtime reset."""
    flags = _flags()
    flags.dsv41 = False
    flags.dsv41_prefill_cp = False
    _apply_kernel_switches(flags)


def _apply_kernel_switches(flags: XpuFlags) -> None:
    """Mirror the state into sgl-kernel-xpu's switches, which are off by default."""
    flags.dsv41_moe_mxfp4_input = False
    flags.dsv41_kernel_switches_on = False
    if not is_xpu():
        return
    on, cp_on = flags.dsv41, flags.dsv41_prefill_cp
    try:
        from sgl_kernel import (
            ccl,
            fused_experts_features,
            moe_combine_triton,
            mxfp4_act_quant,
        )
    except ImportError as exc:  # an sgl-kernel-xpu without these modules
        if on:
            logger.warning("DeepSeek-V4.1 XPU MoE / comm paths unavailable: %s", exc)
        return
    # Without MXFP4 activation input, fused_experts never combines through the
    # Triton kernel, so its FP8 target would stay unwritten.
    moe_mxfp4_input = on and fused_experts_features().mxfp4_act_input
    flags.dsv41_moe_mxfp4_input = moe_mxfp4_input
    mxfp4_act_quant.set_moe_fused_quant(moe_mxfp4_input)
    moe_combine_triton.set_triton_combine(moe_mxfp4_input)
    mxfp4_act_quant.set_moe_no_host_sync(cp_on and moe_mxfp4_input)
    reduce_scatter = cp_on and ccl.push_reduce_scatter_supported()
    ccl.set_push_reduce_scatter(
        reduce_scatter, fp8=reduce_scatter and cp_fp8_comm_enabled()
    )
    flags.dsv41_kernel_switches_on = on
    if reduce_scatter:
        logger.info(
            "DeepSeek-V4.1 prefill CP: push reduce-scatter (fp8: %s)",
            cp_fp8_comm_enabled(),
        )
    elif cp_on:
        logger.warning(
            "DeepSeek-V4.1 prefill CP: push reduce-scatter unavailable (see "
            "sgl_kernel.ccl.push_reduce_scatter_supported; it needs a container "
            "with SYS_PTRACE); the MoE reduce-scatter "
            "uses oneCCL, which is slower, and the FP8 combine is off."
        )
