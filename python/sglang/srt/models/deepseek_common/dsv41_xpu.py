"""Which XPU optimizations a process turns on: the DeepSeek-V4.1 ones only.

The XPU optimizations written for DeepSeek-V4.1 partly live on shared paths
(the sgl-kernel-xpu MXFP4 MoE, ``sgl_kernel.ccl.reduce_scatter``, the
MXFP8 linear helpers, the prefill-CP runner). They are on by default for
DeepSeek-V4.1 on XPU and off for every other model, which keeps its current
behavior: ``configure`` runs when a DeepseekV4ForCausalLM is built, before its
layers, and the gated code asks ``enabled()`` / ``cp_enabled()``.

Environment defaults that the worker processes must inherit (KV layout, the
replicated shared expert under CP, ``CCL_SYCL_COPY_ENGINE``) are set by
``arg_groups/deepseek_v4_hook.py`` instead.
"""

from __future__ import annotations

import logging

from sglang.srt.environ import envs
from sglang.srt.utils import is_xpu

logger = logging.getLogger(__name__)

_enabled = False
_cp_enabled = False
_moe_mxfp4_input = False


def is_dsv41_xpu_model(hf_config) -> bool:
    return is_xpu() and getattr(hf_config, "model_type", None) == "deepseek_v41"


def enabled() -> bool:
    """DeepSeek-V4.1 on XPU: the model-specific XPU paths are on."""
    return _enabled


def cp_enabled() -> bool:
    """DeepSeek-V4.1 on XPU with prefill CP: the CP-only XPU paths are on."""
    return _cp_enabled


def moe_mxfp4_input_enabled() -> bool:
    """DeepSeek-V4.1 on XPU with an sgl-kernel-xpu whose ``fused_experts`` takes
    MXFP4 activations quantized ahead of it: the fused MoE quant, the Triton
    combine and the CP MXFP4 gather are on."""
    return _moe_mxfp4_input


def cp_fp8_comm_enabled() -> bool:
    """The lossy FP8 CP MoE combine + reduce-scatter (SGLANG_OPT_DSV41_XPU_CP_FP8_COMM)."""
    return _cp_enabled and envs.SGLANG_OPT_DSV41_XPU_CP_FP8_COMM.get()


def _default_on(flag) -> bool:
    """An optimization with a cost keeps its flag: an explicit setting wins,
    unset means on for DeepSeek-V4.1 on XPU and off elsewhere."""
    value = flag.get()
    return _enabled if value is None else bool(value)


def mxfp8_prepacked_linear_enabled() -> bool:
    return _default_on(envs.SGLANG_OPT_XPU_MXFP8_PREPACKED_LINEAR)


def indexer_tp_shard_enabled() -> bool:
    return _default_on(envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD)


def fp8_direct_prefill_enabled() -> bool:
    return _default_on(envs.SGLANG_OPT_DSV41_XPU_FP8_DIRECT_PREFILL) and not _cp_enabled


def configure(hf_config, enable_prefill_cp: bool) -> None:
    """Set this process's DeepSeek-V4.1 XPU paths for the DeepseekV4ForCausalLM
    being built: on for DeepSeek-V4.1 on XPU (the CP-only ones under prefill CP),
    off otherwise, so a later engine in the same process does not inherit them.
    An MTP draft shares the target's config; the DSpark draft never calls this."""
    global _enabled, _cp_enabled
    enabled = is_dsv41_xpu_model(hf_config)
    cp_enabled = enabled and bool(enable_prefill_cp)
    if (enabled, cp_enabled) == (_enabled, _cp_enabled):
        return
    _enabled, _cp_enabled = enabled, cp_enabled
    if enabled:
        logger.info("DeepSeek-V4.1 XPU optimizations on (prefill CP: %s)", cp_enabled)
    _apply_kernel_switches()


def _apply_kernel_switches() -> None:
    """Mirror the state into sgl-kernel-xpu's switches, which are off by default."""
    global _moe_mxfp4_input
    _moe_mxfp4_input = False
    if not is_xpu():
        return
    try:
        from sgl_kernel import (
            ccl,
            fused_experts_features,
            moe_combine_triton,
            mxfp4_act_quant,
        )
    except ImportError as exc:  # an sgl-kernel-xpu without these modules
        if _enabled:
            logger.warning("DeepSeek-V4.1 XPU MoE / comm paths unavailable: %s", exc)
        return
    # Without MXFP4 activation input, fused_experts never combines through the
    # Triton kernel, so its FP8 target would stay unwritten.
    _moe_mxfp4_input = _enabled and fused_experts_features().mxfp4_act_input
    mxfp4_act_quant.set_moe_fused_quant(_moe_mxfp4_input)
    moe_combine_triton.set_triton_combine(_moe_mxfp4_input)
    mxfp4_act_quant.set_moe_no_host_sync(_cp_enabled and _moe_mxfp4_input)
    reduce_scatter = _cp_enabled and ccl.push_reduce_scatter_supported()
    ccl.set_push_reduce_scatter(
        reduce_scatter, fp8=reduce_scatter and cp_fp8_comm_enabled()
    )
    if reduce_scatter:
        logger.info(
            "DeepSeek-V4.1 prefill CP: push reduce-scatter (fp8: %s)",
            cp_fp8_comm_enabled(),
        )
    elif _cp_enabled:
        logger.warning(
            "DeepSeek-V4.1 prefill CP: push reduce-scatter unavailable (see "
            "sgl_kernel.ccl.push_reduce_scatter_supported; it needs a container "
            "with SYS_PTRACE); the MoE reduce-scatter "
            "uses oneCCL, which is slower, and the FP8 combine is off."
        )
