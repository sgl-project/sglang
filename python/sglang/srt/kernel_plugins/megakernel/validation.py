# SPDX-License-Identifier: Apache-2.0
"""Validation shared by native and out-of-tree megakernel bindings."""

from typing import Any, Optional

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSpec
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend

MAX_DEADLINE_S, MIN_DEADLINE_S = 60.0, 5.0


def deadline_s(watchdog_timeout: Optional[float]) -> float:
    """The deadline of every cross-device wait: half the watchdog, at most MAX_DEADLINE_S."""
    if not watchdog_timeout or watchdog_timeout <= 0:
        return MAX_DEADLINE_S
    return min(MAX_DEADLINE_S, 0.5 * float(watchdog_timeout))


# Reject active launch options unless the provider overrides that argument.
# Predicates preserve the launcher's unset and disabled values.
_DEFAULT_LAUNCH_REJECTIONS = {
    "pp_size": lambda value: value > 1,
    "nnodes": lambda value: value > 1,
    "attn_dp_size": lambda value: (value or 1) > 1,
    "ep_size": lambda value: (value or 1) > 1,
    "enable_eplb": bool,
    "attn_cp_size": lambda value: (value or 1) > 1,
    "dcp_size": lambda value: (value or 1) > 1,
    "enable_prefill_cp": bool,
    "speculative_algorithm": lambda value: value is not None,
    "enable_two_batch_overlap": bool,
    "enable_single_batch_overlap": bool,
    "enable_lora": bool,
    "lora_paths": bool,
    "disaggregation_mode": lambda value: (value or "null") != "null",
    "enable_return_routed_experts": bool,
    "enable_return_indexer_topk": bool,
    "enable_hierarchical_cache": bool,
    "disaggregation_decode_enable_offload_kvcache": bool,
    "enable_lmcache": bool,
    "enable_flexkv": bool,
    "enable_hisparse": bool,
    "enable_memory_saver": bool,
    "enable_weights_cpu_backup": bool,
    "cpu_offload_gb": lambda value: (value or 0) > 0,
    "offload_group_size": lambda value: (value or 0) > 0,
    "enable_torch_compile": bool,
    "enable_deterministic_inference": bool,
    "rl_on_policy_target": bool,
}


def _launch_arg_value(cfg: Any, arg: str) -> Any:
    value = getattr(cfg, arg)
    if arg == "enable_lora" and value is None and cfg.lora_paths:
        # Match the implicit enablement in check_lora_server_args.
        return True
    return value


def megakernel_launch_disable_reasons(cfg: Any, spec: MegakernelSpec) -> list[str]:
    """Check shared megakernel admission against the resolving config."""
    requires = spec.requires
    reasons = [
        f"{arg}={value!r} is in use and {spec.name} does not accept it"
        for arg, rejects in _DEFAULT_LAUNCH_REJECTIONS.items()
        if arg not in requires.server_args
        and rejects(value := _launch_arg_value(cfg, arg))
    ]
    if cfg.speculative_algorithm is not None and requires.ragged_verify_modes:
        mode = envs.SGLANG_RAGGED_VERIFY_MODE.get().lower()
        if mode not in requires.ragged_verify_modes:
            reasons.append(
                f"SGLANG_RAGGED_VERIFY_MODE={mode!r} is not one of "
                f"{sorted(requires.ragged_verify_modes)}"
            )
    return reasons


def megakernel_config_disable_reasons(
    *, spec: MegakernelSpec, cfg: Any, hf_config: Any, model_config: Any = None
) -> list[str]:
    """Validate a resolved provider configuration without querying the device."""
    req = spec.requires
    reasons = megakernel_launch_disable_reasons(cfg, spec)
    reasons += requirement_reasons(
        spec=spec, hf_config=hf_config, tp_size=cfg.tp_size, graph=cfg.cuda_graph_config
    )
    for arg, allowed in req.server_args.items():
        value = _launch_arg_value(cfg, arg)
        if allowed and value not in allowed:
            reasons.append(f"{arg} {value!r} is not one of {sorted(map(str, allowed))}")
    watchdog = cfg.watchdog_timeout
    if watchdog and deadline_s(watchdog) < MIN_DEADLINE_S:
        reasons.append(
            f"--watchdog-timeout {watchdog:g} s leaves the waits a deadline under "
            f"{MIN_DEADLINE_S:g} s"
        )
    if spec.config_disable_reasons is not None:
        reasons += spec.config_disable_reasons(cfg, hf_config)
    if model_config is not None:
        reasons += dtype_reasons(spec, model_config)
    return reasons


def dtype_reasons(spec: Optional[MegakernelSpec], model_config: Any) -> list[str]:
    # the resolved dtype, which the HF config alone does not give
    dtype = str(model_config.dtype).replace("torch.", "")
    if spec is None or not spec.requires.dtypes or dtype in spec.requires.dtypes:
        return []
    return [f"dtype {dtype!r} is not one of {sorted(spec.requires.dtypes)}"]


def requirement_reasons(
    *, spec: MegakernelSpec, hf_config: Any, tp_size: int, graph: Any
) -> list[str]:
    """Compare the provider's requirements to launch or live worker values."""
    req = spec.requires
    backend = Backend.DISABLED if graph is None else graph.decode.backend
    reasons = [
        f"{what} {value!r} is not one of {sorted(allowed)}"
        for what, value, allowed in (
            ("tp_size", tp_size, req.tp_sizes),
            ("decode CUDA graphs", backend, req.decode_graph_backends),
        )
        if allowed and value not in allowed
    ]
    exactly = [
        (f"config.{key}", getattr(hf_config, key, None), want)
        for key, want in req.hf_config.items()
    ] + [(name, getattr(envs, name).get(), want) for name, want in req.env.items()]
    reasons += [
        f"{what} {value!r} is not {want!r}"
        for what, value, want in exactly
        if value != want
    ]
    return reasons
