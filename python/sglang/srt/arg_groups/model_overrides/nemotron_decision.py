from typing import Any, Optional

from sglang.srt.arg_groups.model_override_base import (
    register_model_override,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import get_device_memory_capacity

_UNSET = object()


def apply_nemotron_decision_prefill_defaults(
    server_args: Any, model_config: Any, *, gpu_mem: Any = _UNSET
) -> None:
    from sglang.srt.configs.nemotron_decision import is_nemotron_decision

    if not is_nemotron_decision(model_config.hf_config):
        return
    if any(
        source == "nemotron_decision_prefill_defaults"
        for source, _ in vars(server_args).get("_resolved_overrides") or ()
    ):
        return

    from sglang.srt.arg_groups.overrides import declare_resolution

    # Bidirectional attention needs the whole prompt at once, so reserve
    # activation memory for a full read before sizing the KV pool.
    updates = {"chunked_prefill_size": -1}
    if server_args.max_prefill_tokens is None:
        # Only automatic memory sizing reserves room for a 128K read.
        if server_args.mem_fraction_static is None:
            if gpu_mem is _UNSET:
                gpu_mem = get_device_memory_capacity(resolving_view(server_args).device)
            budget = 131072 if gpu_mem is not None and gpu_mem >= 60 * 1024 else 16384
        else:
            budget = 16384
        updates["max_prefill_tokens"] = min(
            budget,
            model_config.context_len,
            model_config.nemotron_decision_config["max_input_tokens"],
        )
    declare_resolution(server_args, "nemotron_decision_prefill_defaults", **updates)


def nemotron_decision_activation_reserve_mb(
    model_config: Any, activation_tokens: int, gpu_mem: Optional[float]
) -> Optional[float]:
    from sglang.srt.configs.nemotron_decision import is_nemotron_decision

    if not is_nemotron_decision(model_config.hf_config) or gpu_mem is None:
        return None

    config = model_config.hf_config
    # Full reads need room for MLP intermediates, residuals and attention buffers.
    elements_per_token = 4 * config.intermediate_size + 12 * config.hidden_size
    model_reserve = (
        activation_tokens * elements_per_token * model_config.dtype.itemsize / 1024**2
    )
    if gpu_mem < 60 * 1024:
        return max(model_reserve, min(activation_tokens, 4096) * 1.5)
    return model_reserve


@register_model_override("NemotronForDecision")
def _nemotron_decision_overrides(server_args: Any, hf_config: Any) -> dict:
    from sglang.srt.configs.nemotron_decision import (
        PACKED_ATTENTION_LAYOUT,
        PACKED_DECISION_CUDA_ERROR,
        nemotron_decision_attention_layout,
        supports_packed_decision_device,
    )

    cfg = resolving_view(server_args)
    layout = nemotron_decision_attention_layout(hf_config)
    if get_platform().is_hip:
        # The default ROCm backend ignores encoder-only attention.
        raise ValueError("Nemotron Decision is not supported on ROCm.")
    if layout == PACKED_ATTENTION_LAYOUT and not supports_packed_decision_device(
        cfg.device
    ):
        raise ValueError(PACKED_DECISION_CUDA_ERROR)
    if hf_config.is_causal or hf_config.sliding_window is not None:
        raise ValueError("Nemotron Decision requires full bidirectional attention")
    if cfg.dllm_algorithm is not None or cfg.speculative_algorithm is not None:
        raise ValueError(
            "Nemotron Decision scores each question in one bidirectional read; "
            "diffusion generation and speculative decoding are not supported"
        )
    if cfg.attn_cp_size > 1 or cfg.dcp_size > 1:
        raise ValueError(
            "Nemotron Decision does not support context parallelism or "
            "decode context parallelism (attn_cp_size > 1 or dcp_size > 1) "
            "because it requires full bidirectional attention with KV heads "
            "sharded across total TP size"
        )
    return {}
