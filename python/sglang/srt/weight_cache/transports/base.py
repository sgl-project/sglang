# SPDX-License-Identifier: Apache-2.0
"""Rank-local snapshot transport contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from ..schema import SnapshotManifest, StorageMeta

if TYPE_CHECKING:
    from .ipc import VmmWeightStorage


class WeightTransport(ABC):
    """Moves one rank's storages from an owner to a reader, and withdraws them.

    It knows nothing about models or other ranks. A reader's transport is made by
    the loader's lookup for one load, so it may hold that load's session, such as
    the daemon connection that vmm_fd sends its file descriptors over.
    """

    @abstractmethod
    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        storages_meta: Dict[str, StorageMeta],
    ) -> Dict[str, Any]:
        """Owner: make ``storages`` readable; returns the manifest's ``source``.

        ``storages_meta`` describes each storage (including ``sharing``:
        ``"shared_ro"`` vs ``"private"``) so zero-copy transports can pack
        read-only shared allocations separately from private ones. It may
        consume ``storages`` (vmm_fd repacks them), so nothing reads them after.
        """

    @abstractmethod
    def fetch(
        self,
        *,
        manifest: SnapshotManifest,
        device: torch.device,
        storage: VmmWeightStorage,
    ) -> dict[str, torch.Tensor]:
        """Reader: every storage of ``manifest`` as uint8 bytes, all or nothing.

        The caller supplies fresh ``storage`` and keeps it alive for the lifetime
        of any mapped tensors. The caller closes it on fetch failure or when
        the result has no mappings. Transport cleanup leaves mappings intact.

        Returns once the bytes are visible on the current stream; raises otherwise,
        leaving no mapped tensors exposed and the transport safe to close. Maps a
        storage only if it is "shared_ro" and on this GPU (``device_uuid``), and
        then read-only; copies the rest.
        """

    def drain(self) -> bool:
        """Owner: wait for in-flight readers to finish after retraction and
        before withdrawing or closing exported memory.

        Returns True only when no reader can still touch exported or staged
        memory. Defaults conservatively to False so every transport must
        explicitly confirm drain before post-commit rollback withdraws data.
        """
        return False

    @abstractmethod
    def close(self) -> None:
        """Release exports and session resources owned by the transport. Idempotent."""

    @property
    @abstractmethod
    def zero_copy(self) -> bool:
        """Reader, after fetch: whether any storage maps memory another process holds.

        Such weights must not be written in place.
        """

    @property
    def owner_shares(self) -> bool:
        """Owner, after publish: whether readers may map this owner's live
        memory directly. Defaults conservatively to True; copy-out transports
        (e.g. object stores) override this to False."""
        return True

    @property
    def preloaded_weights_bytes(self) -> Optional[int]:
        """Reader, after fetch: rank-local device weight memory already
        resident before load_model (e.g. mapped from a co-resident daemon).

        Return an exact byte count (such as VMM allocation bytes), or None to
        let WeightSnapshotLoader estimate it from the manifest's mapped storages.
        Ignored when ``zero_copy`` is False.
        """
        return None
