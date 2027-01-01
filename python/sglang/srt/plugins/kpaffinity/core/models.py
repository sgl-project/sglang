# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Stable, framework-neutral models used by providers and adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from sglang.srt.plugins.kpaffinity.core.errors import PluginContractError
from sglang.srt.plugins.kpaffinity.topology.models import AffinityResult


class NativeStatus(str, Enum):
    """Classification of a framework-native NUMA query."""

    VALID = "valid"
    FALLBACK_ALLOWED = "fallback_allowed"
    PRESERVE_NATIVE = "preserve_native"
    INVALID = "invalid"
    ERROR = "error"


@dataclass(frozen=True)
class NativeOutcome:
    """Immutable native-query result used by framework adapters."""

    status: NativeStatus
    nodes: tuple[int, ...] = ()
    failure_code: str | None = None
    original_error: Exception | None = None
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "evidence", tuple(self.evidence))


class ProbeStatus(str, Enum):
    """Provider capability result used by deterministic selection."""

    MATCH = "match"
    NO_MATCH = "no_match"
    INVALID_CONTEXT = "invalid_context"


class BatchStatus(str, Enum):
    """Terminal status of one complete generic-affinity resolution."""

    COMMITTABLE = "committable"
    UNSUPPORTED_PROVIDER = "unsupported_provider"
    AMBIGUOUS_PROVIDER = "ambiguous_provider"
    PROVIDER_PROBE_FAILED = "provider_probe_failed"
    MAPPING_FAILED = "mapping_failed"
    TOPOLOGY_FAILED = "topology_failed"
    CPUSET_FAILED = "cpuset_failed"


@dataclass(frozen=True)
class DeviceContext:
    """Identity and process context for one framework-visible device."""

    framework: str
    logical_device_id: int
    runtime_device_id: str | int | None = None
    device_node: str | None = None
    explicit_bdf: str | None = None
    process_kind: str = "worker"
    local_rank: int | None = None
    dp_local_rank: int | None = None
    allowed_cpus: frozenset[int] = field(default_factory=frozenset)
    visibility_fingerprint: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_cpus", frozenset(self.allowed_cpus))


@dataclass(frozen=True)
class DeviceMapping:
    """A provider-proven mapping from one logical device to one PCI function."""

    logical_device_id: int
    pci_bdf: str
    source: str
    physical_device_id: str | int | None = None
    evidence: tuple[str, ...] = ()
    instance_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", tuple(self.evidence))


@dataclass(frozen=True)
class ProbeResult:
    """Read-only provider capability probe result."""

    provider: str
    supported: bool | None = None
    reason: str | None = None
    status: ProbeStatus | None = None

    def __post_init__(self) -> None:
        status = self.status
        if status is None:
            status = ProbeStatus.MATCH if self.supported else ProbeStatus.NO_MATCH
            object.__setattr__(self, "status", status)
        expected = status is ProbeStatus.MATCH
        if self.supported is None:
            object.__setattr__(self, "supported", expected)
        elif bool(self.supported) != expected:
            raise PluginContractError(
                "ProbeResult supported flag conflicts with status",
                code="PROBE_RESULT_INVALID",
            )


@dataclass(frozen=True)
class DeviceResolution:
    """The complete result for one input context."""

    context: DeviceContext
    mapping: DeviceMapping
    affinity: AffinityResult

    @property
    def bindable(self) -> bool:
        return self.affinity.bindable


@dataclass(frozen=True)
class BatchAffinityResult:
    """Ordered multi-device result with an explicit commit decision."""

    ordered_results: tuple[DeviceResolution, ...]
    expected_device_count: int
    visibility_fingerprint: str | None
    committable: bool
    status: BatchStatus = BatchStatus.COMMITTABLE
    snapshot_json: str | None = None
    failure_summary: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "ordered_results", tuple(self.ordered_results))
        object.__setattr__(self, "failure_summary", tuple(self.failure_summary))
        if len(self.ordered_results) > self.expected_device_count:
            raise PluginContractError(
                "BatchAffinityResult contains more results than expected devices",
                code="BATCH_RESULT_INVALID",
            )
        status_committable = self.status is BatchStatus.COMMITTABLE
        if self.committable != status_committable:
            raise PluginContractError(
                "BatchAffinityResult committable flag conflicts with status",
                code="BATCH_RESULT_INVALID",
            )
        if self.committable and len(self.ordered_results) != self.expected_device_count:
            raise PluginContractError(
                "committable BatchAffinityResult must contain every device result",
                code="BATCH_RESULT_INVALID",
            )

    @property
    def bindable(self) -> bool:
        return self.committable

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_device_count": self.expected_device_count,
            "visibility_fingerprint": self.visibility_fingerprint,
            "committable": self.committable,
            "status": self.status.value,
            "snapshot_json": self.snapshot_json,
            "failure_summary": list(self.failure_summary),
            "ordered_results": [
                {
                    "logical_device_id": item.context.logical_device_id,
                    "mapping": {
                        "pci_bdf": item.mapping.pci_bdf,
                        "source": item.mapping.source,
                        "physical_device_id": item.mapping.physical_device_id,
                        "instance_id": item.mapping.instance_id,
                    },
                    "affinity": item.affinity.to_dict(),
                }
                for item in self.ordered_results
            ],
        }
