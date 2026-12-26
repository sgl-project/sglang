# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Framework-independent affinity domain models and errors."""

from sglang.srt.plugins.kpaffinity.core.identity import (
    affinity_snapshot_fingerprint,
    affinity_snapshot_json,
    mapping_fingerprint,
    serialized_snapshot_fingerprint,
)
from sglang.srt.plugins.kpaffinity.core.models import (
    BatchAffinityResult,
    BatchStatus,
    DeviceContext,
    DeviceMapping,
    DeviceResolution,
    NativeOutcome,
    NativeStatus,
    ProbeResult,
    ProbeStatus,
)

__all__ = [
    "BatchAffinityResult",
    "BatchStatus",
    "DeviceContext",
    "DeviceMapping",
    "DeviceResolution",
    "NativeOutcome",
    "NativeStatus",
    "ProbeResult",
    "ProbeStatus",
    "affinity_snapshot_fingerprint",
    "affinity_snapshot_json",
    "mapping_fingerprint",
    "serialized_snapshot_fingerprint",
]
