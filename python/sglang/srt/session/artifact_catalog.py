"""Identity and immutable storage for rebuildable boundary state."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

from sglang.srt.session.durable_types import (
    ArtifactRef,
    CheckpointQuotaExceeded,
    canonical_json,
)

_DIGEST = re.compile(r"[a-f0-9]{64}")
_SHARD = re.compile(r"[a-f0-9]{2}")


def prefix_identity(
    *, tenant_id: str, model_identity: str, tokens, checkpoint_boundary: int
) -> str:
    """Identity for the tokenized append API's zero-based contiguous positions."""
    if not 0 < checkpoint_boundary <= len(tokens):
        raise ValueError("Checkpoint must cover a nonempty prefix of committed tokens")
    material = [
        "durable-text-prefix-v1",
        tenant_id,
        model_identity,
        tuple(tokens[:checkpoint_boundary]),
    ]
    return hashlib.sha256(canonical_json(material).encode()).hexdigest()


class FileBoundaryArtifacts:
    """Optional state bytes in a namespaced local or shared File store.

    Publication links a complete temporary object into its immutable name.
    Presence is rebuildable cache visibility. The ledger owns turn durability.
    """

    VERSION = "session-boundary-state-v1"

    def __init__(self, root: str | Path):
        self.root = Path(root) / self.VERSION

    @contextmanager
    def _lease(self, name: str, mode: int):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / name).open("a") as lease:
            try:
                fcntl.flock(lease, mode)
            except BlockingIOError:
                yield False
            else:
                yield True

    @contextmanager
    def publication(self):
        """Hold across optional object writes and the ledger publication ack."""
        with self._lease(".publisher", fcntl.LOCK_EX):
            with self._lease(".readers", fcntl.LOCK_SH):
                yield

    def read_lease(self):
        return self._lease(".readers", fcntl.LOCK_SH | fcntl.LOCK_NB)

    def maintenance(self):
        return self._lease(".readers", fcntl.LOCK_EX | fcntl.LOCK_NB)

    @contextmanager
    def own_catalog(self, database: str | Path):
        """Bind a managed directory to one ledger before enabling physical GC."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".managed-ledger").open("a+") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner.seek(0)
            previous = owner.read()
            identity = str(Path(database).resolve())
            if previous and previous != identity:
                raise ValueError("Checkpoint directory belongs to another ledger")
            if not previous:
                owner.write(identity)
                owner.flush()
                os.fsync(owner.fileno())
            yield

    def reference(
        self, prefix: str, layout: str, component: str, payload: bytes
    ) -> ArtifactRef:
        if not payload:
            raise ValueError("Boundary state component cannot be empty")
        return self._reference(
            prefix, layout, component, len(payload), hashlib.sha256(payload).hexdigest()
        )

    def _reference(
        self, prefix: str, layout: str, component: str, size: int, sha256: str
    ) -> ArtifactRef:
        if any(not _DIGEST.fullmatch(value) for value in (prefix, layout, sha256)):
            raise ValueError("Boundary state requires SHA256 identities")
        object_id = hashlib.sha256(
            canonical_json(
                [self.VERSION, prefix, layout, component, size, sha256]
            ).encode()
        ).hexdigest()
        return ArtifactRef(
            component=component,
            object_id=object_id,
            generation=sha256,
            locator=f"{object_id[:2]}/{object_id}.bin",
            size_bytes=size,
            sha256=sha256,
            durability_class="rebuildable",
        )

    def put(self, prefix: str, layout: str, component: str, payload: bytes):
        ref = self.reference(prefix, layout, component, payload)
        with self.publication():
            self.write(prefix, layout, ref, payload)
        return ref

    def write(self, prefix: str, layout: str, ref: ArtifactRef, payload: bytes):
        """Write an already described payload under the caller's publication lease."""
        target = self.root / ref.locator
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and self.read(prefix, layout, ref) is not None:
            # The staged upload may re-associate a previously swept reference.
            target.with_name(f".orphan-{ref.object_id}").unlink(missing_ok=True)
            return
        fd, name = tempfile.mkstemp(dir=target.parent, prefix=".state-")
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(payload)
            try:
                os.link(name, target)
            except FileExistsError:
                if self.read(prefix, layout, ref) is None:
                    raise OSError("Existing immutable boundary state is corrupt")
        finally:
            os.unlink(name)
        target.with_name(f".orphan-{ref.object_id}").unlink(missing_ok=True)

    def read(self, prefix: str, layout: str, ref: ArtifactRef) -> bytes | None:
        expected = self._reference(
            prefix, layout, ref.component, ref.size_bytes, ref.sha256
        )
        if expected != ref or ref.size_bytes <= 0:
            return None
        try:
            with (self.root / ref.locator).open("rb") as source:
                if os.fstat(source.fileno()).st_size != ref.size_bytes:
                    return None
                result = source.read(ref.size_bytes)
        except OSError:
            return None
        if (
            len(result) != ref.size_bytes
            or hashlib.sha256(result).hexdigest() != ref.sha256
        ):
            return None
        return result

    def contains(self, prefix: str, layout: str, ref: ArtifactRef) -> bool:
        """Check that a staged File object still exists before association."""
        expected = self._reference(
            prefix, layout, ref.component, ref.size_bytes, ref.sha256
        )
        if expected != ref:
            return False
        try:
            info = (self.root / ref.locator).lstat()
        except FileNotFoundError:
            return False
        return stat.S_ISREG(info.st_mode) and info.st_size == ref.size_bytes

    def _files(self):
        with os.scandir(self.root) as shards:
            for shard in shards:
                if not _SHARD.fullmatch(shard.name) or not shard.is_dir(
                    follow_symlinks=False
                ):
                    continue
                with os.scandir(shard.path) as entries:
                    for entry in entries:
                        try:
                            info = entry.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            continue
                        if stat.S_ISREG(info.st_mode):
                            yield shard.name, entry, info

    @staticmethod
    def _object_name(shard: str, name: str) -> bool:
        return (
            name.endswith(".bin")
            and name[:2] == shard
            and _DIGEST.fullmatch(name[:-4]) is not None
        )

    def check_upload_budget(self, refs: tuple[ArtifactRef, ...], capacity: int):
        """Charge unpublished and staging files under the publication lease."""
        pending = {ref.locator: ref.size_bytes for ref in refs}
        used = 0
        for shard, entry, info in self._files():
            if self._object_name(shard, entry.name) or entry.name.startswith(".state-"):
                used += info.st_size
                if pending:
                    pending.pop(f"{shard}/{entry.name}", None)
        if used + sum(pending.values()) > capacity:
            raise CheckpointQuotaExceeded(
                "Private checkpoint file bytes quota exceeded"
            )

    def sweep_candidates(self, live: set[str]) -> list[Path]:
        """Find possible sweep work without taking the maintenance lease."""
        return [
            Path(entry.path)
            for shard, entry, _ in self._files()
            if entry.name.startswith((".state-", ".orphan-"))
            or (
                self._object_name(shard, entry.name)
                and f"{shard}/{entry.name}" not in live
            )
        ]

    def sweep(
        self, candidates: list[Path], live: set[str], *, now: float, grace: float
    ) -> dict[str, int]:
        """Recheck and sweep the planned files under the maintenance lease."""
        usage = {"orphan_bytes": 0, "staging_bytes": 0}
        for path in candidates:
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            if path.name.startswith(".state-"):
                if info.st_mtime <= now - grace:
                    path.unlink()
                else:
                    usage["staging_bytes"] += info.st_size
                continue
            if path.name.startswith(".orphan-"):
                target = path.with_name(path.name.removeprefix(".orphan-") + ".bin")
                if self._object_name(target.parent.name, target.name) and (
                    str(target.relative_to(self.root)) in live or not target.exists()
                ):
                    path.unlink(missing_ok=True)
                continue
            if not self._object_name(path.parent.name, path.name):
                continue
            marker = path.with_name(f".orphan-{path.stem}")
            if str(path.relative_to(self.root)) in live:
                marker.unlink(missing_ok=True)
                continue
            try:
                first_seen = marker.stat().st_mtime
            except FileNotFoundError:
                marker.touch(exist_ok=False)
                os.utime(marker, (now, now))
                first_seen = now
            if max(first_seen, info.st_mtime) <= now - grace:
                path.unlink()
                marker.unlink()
            else:
                usage["orphan_bytes"] += info.st_size
        return usage
