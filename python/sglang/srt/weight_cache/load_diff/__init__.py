# SPDX-License-Identifier: Apache-2.0
"""Export and install the post-processed state of one model rank.

The owner calls record_construction before loading weights, then export.
The reader calls check_install before fetching any storage, then install.
The manifest format and generic model walk live in load_diff.format.
"""

from __future__ import annotations

import torch
from torch import nn

from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest

from .construction import Baseline, record_construction
from .exporter import export
from .format import SnapshotError
from .installer import _install as _install
from .installer import install, owner_expert_map_digest
from .verify import _verify_install as _verify_install

__all__ = [
    "Baseline",
    "SnapshotError",
    "check_install",
    "export",
    "install",
    "owner_expert_map_digest",
    "record_construction",
]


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
