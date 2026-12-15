"""SGLang general-plugin entry point for the generic NUMA fallback."""

from __future__ import annotations

import inspect
import logging
import os
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from sglang.srt.plugins.kpaffinity.config import (
    CpuPolicy,
    PluginMode,
    load_plugin_config,
    load_plugin_mode,
)
from sglang.srt.plugins.kpaffinity.core.errors import (
    AffinityIntegrationError,
    DeviceMappingError,
    NativeContractError,
    PluginConfigError,
)
from sglang.srt.plugins.kpaffinity.core.models import NativeOutcome, NativeStatus

logger = logging.getLogger(__name__)
_HOOK_MARKER = "__kpaffinity_sglang_hook__"
_HOOK_TARGET = "sglang.srt.utils.numa_utils.get_numa_node_if_available"
_REQUIRED_HOOK_PARAMETERS = {"server_args", "gpu_id"}
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_SGLANG_PROVIDERS = frozenset({"auto", "sglang-runtime-pci", "ascend-sysfs-pci"})


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in _TRUE_VALUES


def _sglang_version() -> str:
    try:
        return version("sglang")
    except PackageNotFoundError:
        return "unknown"


def _validate_hook_signature(target: Any) -> None:
    if not callable(target):
        raise AffinityIntegrationError(
            "SGLang NUMA query target is not callable",
            code="HOOK_SIGNATURE_MISMATCH",
        )
    parameters = set(inspect.signature(target).parameters)
    missing = _REQUIRED_HOOK_PARAMETERS - parameters
    if missing:
        raise AffinityIntegrationError(
            "Unsupported SGLang NUMA query signature; missing parameters: "
            + ", ".join(sorted(missing)),
            code="HOOK_SIGNATURE_MISMATCH",
        )


def _unsupported_generic_call_site(server_args: Any) -> str | None:
    if bool(getattr(server_args, "use_ray", False)):
        return "SGLang Ray NUMA fallback is not validated"
    dp_size = getattr(server_args, "dp_size", 1)
    if isinstance(dp_size, int) and not isinstance(dp_size, bool) and dp_size > 1:
        return (
            f"SGLang data-parallel NUMA fallback is not validated (dp_size={dp_size})"
        )
    if _env_bool("SGLANG_SET_CPU_AFFINITY", default=False):
        return "SGLANG_SET_CPU_AFFINITY would overwrite the NUMA-derived CPU affinity"
    return None


def _generic_node(gpu_id: int, provider: str) -> int:
    # Resolve one visible SGLang GPU through the shared runtime and Linux path.
    _check_generic_binding_prerequisites()
    from sglang.srt.plugins.kpaffinity.adapters.sglang_generic import (
        resolve_sglang_numa_node,
    )

    return resolve_sglang_numa_node(gpu_id, provider=provider)


def _check_generic_binding_prerequisites() -> None:
    """Check only Linux binding capabilities before using generic topology."""
    node_root = Path("/sys") / "devices/system/node"
    numa_nodes = tuple(path for path in node_root.glob("node[0-9]*") if path.is_dir())
    if len(numa_nodes) < 2:
        raise DeviceMappingError(
            "generic SGLang NUMA binding requires multiple NUMA nodes",
            code="NUMA_NOT_AVAILABLE",
        )
    if _env_bool("SGLANG_NUMA_BIND_V2") and shutil.which("numactl") is None:
        raise DeviceMappingError(
            "numactl is not available on PATH",
            code="BIND_EXECUTOR_MISSING",
        )
    try:
        from sglang.srt.utils import numa_utils
    except ImportError as exc:
        raise DeviceMappingError(
            "SGLang NUMA utility module is unavailable",
            code="BIND_EXECUTOR_MISSING",
        ) from exc
    can_set_mempolicy = getattr(numa_utils, "_can_set_mempolicy", None)
    if not callable(can_set_mempolicy) or not can_set_mempolicy():
        raise DeviceMappingError(
            "NUMA memory policy is unavailable in the current process",
            code="MEMPOLICY_UNAVAILABLE",
        )


def _classify_native_node(value: Any) -> NativeOutcome:
    """Classify SGLang's single-node native query before generic fallback."""
    if value is None:
        return NativeOutcome(
            status=NativeStatus.PRESERVE_NATIVE,
            failure_code="NATIVE_RESULT_EMPTY",
        )
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return NativeOutcome(
            status=NativeStatus.INVALID,
            failure_code="NATIVE_RESULT_INVALID",
        )
    return NativeOutcome(status=NativeStatus.VALID, nodes=(value,))


def _around_numa_query(
    original: Any, server_args: Any, gpu_id: int, *, mode: PluginMode, provider: str
) -> int | None:
    """Keep explicit/native SGLang results and add only a fallback."""
    # Preserve an explicit node list and SGLang's own disabled behavior.
    if getattr(server_args, "numa_node", None) is not None:
        logger.warning(
            "[kpaffinity] decision=delegate source=explicit "
            "generic_attempted=false gpu=%s node=%s",
            gpu_id,
            server_args.numa_node,
        )
        return original(server_args, gpu_id)
    if not _env_bool("SGLANG_AUTO_NUMA_BIND"):
        return original(server_args, gpu_id)

    # Let the framework-native query decide before using the generic fallback.
    native = _classify_native_node(original(server_args, gpu_id))
    if native.status is NativeStatus.VALID:
        logger.warning(
            "[kpaffinity] decision=delegate source=native "
            "generic_attempted=false gpu=%s node=%s",
            gpu_id,
            native.nodes[0],
        )
        return native.nodes[0]
    if native.status is NativeStatus.INVALID:
        logger.error(
            "[kpaffinity] decision=fail source=native "
            "generic_attempted=false fallback=none gpu=%s code=%s",
            gpu_id,
            native.failure_code or "NATIVE_RESULT_INVALID",
        )
        raise NativeContractError(
            "SGLang native NUMA query violates its return contract",
            code=native.failure_code or "NATIVE_RESULT_INVALID",
        )
    unsupported = _unsupported_generic_call_site(server_args)
    if unsupported is not None:
        error = DeviceMappingError(unsupported, code="CALL_SITE_UNSUPPORTED")
        if mode is PluginMode.STRICT:
            logger.error(
                "[kpaffinity] decision=fail source=generic "
                "generic_attempted=false fallback=none gpu=%s code=%s: %s",
                gpu_id,
                error.code,
                error,
            )
            raise error
        logger.warning(
            "[kpaffinity] decision=skip source=generic "
            "generic_attempted=false fallback=framework_native gpu=%s code=%s: %s",
            gpu_id,
            error.code,
            error,
        )
        return None
    try:
        # A complete candidate result also proves that the configured Runtime
        # Provider covers this process. Only then is native None fallback-safe.
        node = _generic_node(gpu_id, provider)
    except DeviceMappingError as exc:
        if mode is PluginMode.STRICT:
            logger.error(
                "[kpaffinity] decision=fail source=generic "
                "generic_attempted=true fallback=none gpu=%s code=%s: %s",
                gpu_id,
                exc.code,
                exc,
            )
            raise
        logger.warning(
            "[kpaffinity] decision=fallback source=generic "
            "generic_attempted=true fallback=framework_native gpu=%s code=%s: %s",
            gpu_id,
            exc.code,
            exc,
        )
        return None
    logger.warning(
        "[kpaffinity] SGLang generic NUMA fallback selected node=%s gpu=%s",
        node,
        gpu_id,
    )
    return node


def register() -> None:
    """Register the SGLang NUMA-query fallback through its plugin SPI."""
    # Read policy before installing a hook; off mode has no framework side effects.
    mode = load_plugin_mode()
    if mode is PluginMode.OFF:
        return
    config = load_plugin_config()
    if config.cpu_policy is CpuPolicy.EXACT:
        raise PluginConfigError(
            "SGLang NUMA query cannot express exact CPU policy",
            code="CPU_POLICY_UNSUPPORTED",
        )
    if config.provider not in _SGLANG_PROVIDERS:
        raise PluginConfigError(
            f"provider {config.provider!r} is not registered for SGLang",
            code="PROVIDER_NOT_FOUND",
        )
    detected_version = _sglang_version()

    from sglang.srt.plugins import HookRegistry
    from sglang.srt.plugins.hook_registry import HookType
    from sglang.srt.utils import numa_utils

    if getattr(register, _HOOK_MARKER, False):
        return
    try:
        _validate_hook_signature(numa_utils.get_numa_node_if_available)
    except AffinityIntegrationError as exc:
        if mode is PluginMode.STRICT:
            raise
        logger.warning("[kpaffinity] %s; plugin Hook not registered", exc)
        return

    def hook(original: Any, server_args: Any, gpu_id: int) -> int | None:
        return _around_numa_query(
            original,
            server_args,
            gpu_id,
            mode=mode,
            provider=config.provider,
        )

    # The hook changes only NUMA-node selection; SGLang keeps process launching
    # and the actual numactl operation in its original implementation.
    HookRegistry.register(_HOOK_TARGET, hook, HookType.AROUND)
    setattr(register, _HOOK_MARKER, True)
    logger.warning(
        "[kpaffinity] registered SGLang NUMA query hook version=%s "
        "mode=%s provider=%s; "
        "SGLang confirms application with its Applied hook log",
        detected_version,
        mode.value,
        config.provider,
    )
