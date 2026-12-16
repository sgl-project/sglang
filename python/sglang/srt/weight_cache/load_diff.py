# SPDX-License-Identifier: Apache-2.0
"""Load-diff: what loading produced on an owner, and installing exactly that.

It shares nothing with the validator but the schema.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest


def record_construction(model: nn.Module) -> Any:
    """Owner: what ``model`` holds right after construction, before weights load."""
    raise NotImplementedError("load-diff lands with sgl-project/sglang#50943 D1")


def export(
    *, model: nn.Module, constructed: Any, spec: LoadSpec
) -> tuple[dict[str, torch.Tensor], bytes]:
    """Owner: every storage the loaded model holds, and the manifest's ``load_diff``.

    ``spec`` is the load being published. Its role decides what this export may
    carry: a draft's load_diff never describes the target's expert map.

    A process-local field (load_diff_format.process_local_fields) contributes
    no storage: for each such tensor, its dtype, shape, device kind and every
    place that holds it. Install allocates one zeroed tensor per reader for it and binds it
    to all those places, so they still alias each other and no other reader.
    Export and check_install refuse a field they cannot describe that way.
    """
    raise NotImplementedError("load-diff lands with sgl-project/sglang#50943 D1")


def check_install(
    *, skeleton: nn.Module, manifest: SnapshotManifest, spec: LoadSpec
) -> None:
    """Check whether this manifest installs on the skeleton without moving bytes.

    The install refuses a ``load_diff`` whose format it does not read.
    """
    storages = {
        name: torch.empty(meta.nbytes, dtype=torch.uint8, device="meta")
        for name, meta in manifest.storages.items()
    }
    with torch.device("meta"):
        install(
            skeleton=skeleton,
            manifest=manifest,
            storages=storages,
            spec=spec,
            dry_run=True,
        )


def install(
    *,
    skeleton: nn.Module,
    manifest: SnapshotManifest,
    storages: dict[str, torch.Tensor],
    spec: LoadSpec,
    dry_run: bool = False,
) -> nn.Module:
    """Reader: attach ``storages`` to the meta-built ``skeleton`` and set the values
    loading changed on the owner. Never post-processes.

    For a dry run, use the supplied meta storages to check every installation
    step while leaving the skeleton and process state untouched. Compare shapes
    and byte ranges against the meta stand-ins; validate actual storage devices
    and stream readiness only on the real load.
    """
    raise NotImplementedError("load-diff lands with sgl-project/sglang#50943 D1")
