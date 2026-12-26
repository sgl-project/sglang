"""SGLang runtime adapter for the documented Ascend sysfs topology path."""

from __future__ import annotations

import os
from pathlib import Path

from sglang.srt.plugins.kpaffinity.core.errors import DeviceMappingError
from sglang.srt.plugins.kpaffinity.core.models import DeviceContext
from sglang.srt.plugins.kpaffinity.policy import GenericAffinityProvider
from sglang.srt.plugins.kpaffinity.providers.ascend_sysfs import (
    ASCEND_VISIBLE_DEVICES,
    AscendSysfsProvider,
    parse_visible_device_ids,
)


class SglangRuntimeProvider(AscendSysfsProvider):
    """SGLang-facing name for the documented Ascend sysfs provider."""

    name = "sglang-runtime-pci"


def resolve_sglang_numa_node(
    gpu_id: int,
    *,
    sysfs_root: Path | str = Path("/sys"),
    provider: str = "auto",
) -> int:
    """Resolve one visible SGLang GPU after validating the complete batch."""
    # Reuse the batch resolver so mapping validation and topology rules live in
    # one place instead of being duplicated per adapter.
    environ = os.environ
    visible_ids = parse_visible_device_ids(environ.get(ASCEND_VISIBLE_DEVICES))
    if gpu_id < 0 or gpu_id >= len(visible_ids):
        raise DeviceMappingError(
            f"SGLang GPU id {gpu_id} is outside visible range 0..{len(visible_ids) - 1}",
            code="DEVICE_INDEX_INVALID",
        )
    contexts = tuple(
        DeviceContext(framework="sglang", logical_device_id=device_id)
        for device_id in range(len(visible_ids))
    )
    provider_type = (
        AscendSysfsProvider if provider == "ascend-sysfs-pci" else SglangRuntimeProvider
    )
    resolver = GenericAffinityProvider(
        provider_type(sysfs_root=sysfs_root, environ=environ),
        sysfs_root=sysfs_root,
    )
    batch = resolver.resolve_all(contexts)
    if not batch.committable:
        reason = (
            "; ".join(batch.failure_summary) or "topology result is not committable"
        )
        raise DeviceMappingError(reason, code="BATCH_NOT_COMMITTABLE")
    # Re-sample the same complete batch immediately before returning the node.
    current = resolver.resolve_all(contexts)
    if (
        not current.committable
        or current.visibility_fingerprint != batch.visibility_fingerprint
        or tuple(item.affinity.numa_node for item in current.ordered_results)
        != tuple(item.affinity.numa_node for item in batch.ordered_results)
    ):
        raise DeviceMappingError(
            "SGLang device visibility or NUMA topology changed during resolution",
            code="SNAPSHOT_CHANGED",
        )
    node = batch.ordered_results[gpu_id].affinity.numa_node
    if node is None:
        raise DeviceMappingError(
            f"NUMA node is unproven for SGLang GPU {gpu_id}",
            code="NUMA_UNKNOWN",
        )
    return node
