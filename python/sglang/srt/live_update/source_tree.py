"""The engine-owned copy of the sglang source tree.

With ``--enable-live-update`` the engine imports from its own copy, never from
the files being edited: an edit reaches the engine only through a transaction,
and a warm restart starts the ranks from the tree the engine committed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional


class SourceTree:
    def __init__(self, root: str):
        # The engine's copy of the sglang package directory.
        self.root = root

    @classmethod
    def copy_from(cls, package_root: str | Path, dest_root: str | Path) -> SourceTree:
        """Populate an independent ``dest_root`` copy from ``package_root`` without
        hardlinking the developer checkout, dereferencing in-repo symlinks."""
        raise NotImplementedError

    def digest(self) -> str:
        """Content digest of the tree; a commit names the digest it is based on."""
        raise NotImplementedError

    def weight_digest(self) -> str:
        """Code-identity digest of the weight-production boundary (Part 2.3 / #50943).

        Paired alongside ``srt.weight_cache.schema.LoadSpec`` (#53081, which covers
        checkpoint, quantization, parallel, and env fields) — either checked by the
        coordinator to drive ``reload_weights`` or stamped into producer/reader
        provenance (``SnapshotManifest.attestation``) so edited loader/quantization
        code never reuses stale cached weights.
        """
        raise NotImplementedError

    def forward_digest(self) -> str:
        """Digest of the forward and kernel boundary (Foundry archive key, Part 2.4)."""
        raise NotImplementedError

    def read(self, path: str) -> Optional[str]:
        """The exact UTF-8 text of ``path`` (preserving CRLF), or None if absent."""
        raise NotImplementedError

    def read_bytes(self, path: str) -> Optional[bytes]:
        """The raw bytes of ``path`` (including binary artifacts), or None if absent."""
        raise NotImplementedError

    def stage(
        self, files: Mapping[str, Optional[str]], *, base_digest: str
    ) -> SourceTree:
        """Apply UTF-8 ``files`` into a scratch copy without mutating ``self``.

        Refuses a ``base_digest`` other than ``digest()`` and any path outside ``root``.
        """
        raise NotImplementedError

    def stage_bytes(
        self, files: Mapping[str, Optional[bytes]], *, base_digest: str
    ) -> SourceTree:
        """Apply raw-byte ``files`` into a scratch copy without mutating ``self``."""
        raise NotImplementedError

    def write(
        self,
        files: Mapping[str, Optional[str]],
        *,
        base_digest: Optional[str] = None,
    ) -> dict[str, Optional[str]]:
        """Write UTF-8 ``files`` atomically, None deleting a file, and return what they
        replaced: writing that back restores the tree.

        Refuses a path outside ``root``, non-UTF-8 replaced files before mutating disk,
        and, when given, a mismatched ``base_digest``.
        """
        raise NotImplementedError

    def write_bytes(
        self,
        files: Mapping[str, Optional[bytes]],
        *,
        base_digest: Optional[str] = None,
    ) -> dict[str, Optional[bytes]]:
        """Write raw-byte ``files`` atomically and return exact raw undo bytes."""
        raise NotImplementedError
