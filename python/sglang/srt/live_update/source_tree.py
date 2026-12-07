"""The engine-owned copy of the sglang source tree.

With ``--enable-live-update`` the engine imports from its own copy, never from
the files being edited: an edit reaches the engine only through a transaction,
and a warm restart starts the ranks from the tree the engine committed.
"""

from __future__ import annotations

from typing import Mapping, Optional


class SourceTree:
    def __init__(self, root: str):
        # The engine's copy of the sglang package directory.
        self.root = root

    def digest(self) -> str:
        """Content digest of the tree; a commit names the digest it is based on."""
        raise NotImplementedError

    def read(self, path: str) -> Optional[str]:
        """The text of ``path``, relative to ``root``, or None if it is absent."""
        raise NotImplementedError

    def write(self, files: Mapping[str, Optional[str]]) -> dict[str, Optional[str]]:
        """Write ``files`` atomically, None deleting a file, and return what they
        replaced: writing that back restores the tree.

        A path outside ``root`` is refused.
        """
        raise NotImplementedError
