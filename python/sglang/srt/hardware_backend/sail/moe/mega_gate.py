"""SAIL MegaGate coverage and fallback reporting; shared routing stays unchanged."""

import functools

from sglang.srt.environ import envs
from sglang.srt.utils import get_device_sm
from sglang.srt.utils.log_utils import print_info_once

_device_sm = get_device_sm()
_FALLBACK_MSG = "MegaGate fallback: the regular router keeps routing"
# DeepGEMM bf16_mega_gate scores one token block per launch.
_MEGA_GATE_MAX_ROWS = 2048


@functools.lru_cache(maxsize=1)
def is_available() -> bool:
    # The checked PPU kernels dispatch architecture major 8; other SAIL devices
    # retain the regular router until their library exposes a verified path.
    if _device_sm < 89 or _device_sm // 10 != 8:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    fn = getattr(deep_gemm, "bf16_mega_gate", None)
    if not callable(fn):
        return False
    # The target facade always forwards its physical-routing and output kwargs,
    # even when their values are None. Older same-name PPU APIs reject them.
    import inspect
    import re

    required = {
        "use_shared_as_routed",
        "num_shared_experts",
        "routed_scaling_factor",
        "ep_rank",
        "scoring_func",
        "mask",
        "bias",
        "image_bias",
        "image_token_mask",
        "fix_routing_mask",
        "unmapped_topk_idx",
        "to_physical_map",
        "logical_count",
        "out",
    }
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        doc = fn.__doc__ or ""
        return all(re.search(r"\b" + name + r"\b", doc) for name in required)
    return required <= params.keys() or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def batch_supported(moe, hidden_states, mode) -> bool:
    from sglang.srt.layers.moe.mega_gate import _mega_gate_batch_supported

    max_rows = min(
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
        _MEGA_GATE_MAX_ROWS,
    )
    return (mode.is_decode() or mode.is_target_verify()) and _mega_gate_batch_supported(
        moe, hidden_states, max_rows
    )


def try_mega_gate(moe, hidden_states, forward_batch, input_ids_global):
    """Report both admission and routing fallbacks at the SAIL call site."""
    from sglang.srt.layers.moe.mega_gate import run_mega_gate, should_use_mega_gate

    if not envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get() or (
        forward_batch is not None and forward_batch.forward_mode.is_idle()
    ):
        return None
    if should_use_mega_gate(moe, hidden_states, forward_batch):
        import deep_gemm

        from sglang.srt.hardware_backend.sail.moe.mega_moe import (
            _configure_mega_moe_deep_gemm_num_sms,
        )

        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
            routing = run_mega_gate(
                moe, hidden_states, input_ids_global, forward_batch=forward_batch
            )
        if routing is not None:
            return routing
    print_info_once(_FALLBACK_MSG)
    return None
