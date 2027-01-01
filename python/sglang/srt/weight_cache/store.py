# SPDX-License-Identifier: Apache-2.0
"""A snapshot store on a file system: one content-addressed object per storage.

Under the store's root, for each snapshot policy (snapshots of another policy are
kept apart, so that a reader never meets one):

    <policy>/objects/blake3/<hh>/<hex>          a storage's bytes, named by their
                                                digest; written once, and shared by
                                                every manifest that names it
    <policy>/versions/<version>/<tag>           one rank's SnapshotManifest
    <policy>/groups/<group tag>/commits/<n>     a version every rank published, with
                                                the digest of each rank's manifest;
                                                readers load the latest one that
                                                is not revoked
    <policy>/groups/<group tag>/revoked/<v>     a version that is never loaded again
    <policy>/groups/<group tag>/publishing/<o>  an owner that is loading and will
                                                publish (until the time it holds)

Tags and versions are SHA-256 hex strings; nothing else is opened or listed.

A file appears whole or not at all: it is written beside its name, synced, and
then linked or renamed into place, and its directory is synced. Commits are
numbered and each is created exclusively, so one of two owners that publish at
once wins and the other publishes nothing; nothing a reader may be following is
ever rewritten.

Trust: whoever can write the store's directory can publish. A commit names the
digest of every rank's manifest, so a reader refuses a manifest that was
replaced, moved or left over; it does not protect against a writer that
replaces the commit as well. Keep the directory writable only by the accounts
that run the engines.

FsStore is the only part that knows the file system; S3Store, GcsStore,
AzureStore and RedisStore give the same few operations on an S3 bucket (or a
store that speaks S3), a GCS bucket, an Azure Blob container and a Redis
server, where an object appears whole when its upload completes and an
exclusive write is conditional. open_store picks one by the location:
s3://, gs://, az:// (or the container's https URL), redis://, or a directory.
"""

from __future__ import annotations

import concurrent.futures
import errno
import hashlib
import logging
import os
import re
import socket
import stat
import time
import uuid
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Union
from urllib.parse import urlparse

import msgspec
import torch

from .schema import SnapshotManifest, StorageMeta
from .transport import WeightTransport

logger = logging.getLogger(__name__)

_CHUNK = 64 << 20  # bytes moved between a file and a tensor at once
_DIGEST_ALGORITHM = "blake3"
SOURCE_KIND = "store"
SOURCE_FORMAT = 1
MAX_MANIFEST_BYTES = 2 << 30  # an attestation alone may take 1 GiB
MAX_COMMIT_BYTES = 64 << 20

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_NUMBER = re.compile(r"[0-9]{8}\Z")
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def _hex64(value: str, what: str) -> str:
    if not isinstance(value, str) or not _HEX64.match(value):
        raise ValueError(f"not a {what}: {value!r}")
    return value


class FsStore:
    """Whole-file reads and atomic, durable writes under one directory. It
    follows no symbolic link below its root."""

    def __init__(self, root: str):
        self.root = os.path.realpath(root)

    def _path(self, key: str) -> str:
        parts = key.split("/")
        if not key or not all(_PART.match(part) for part in parts):
            raise ValueError(f"not a store key: {key!r}")
        path = os.path.join(self.root, *parts)
        parent = os.path.dirname(path)
        # A symbolic link among the directories would lead out of the store.
        if os.path.exists(parent) and os.path.realpath(parent) != parent:
            raise ValueError(f"store key {key!r} passes through a symbolic link")
        return path

    def _open(self, key: str) -> int:
        """A descriptor of the regular file at ``key``; never through a link."""
        fd = os.open(self._path(key), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError(f"store key {key!r} is not a regular file")
        return fd

    def read(self, key: str, *, limit: int) -> Optional[bytes]:
        """The bytes at ``key``, or None if it is absent; raises if there are
        more than ``limit``."""
        try:
            fd = self._open(key)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if size > limit:
                raise ValueError(f"store key {key!r} has {size} bytes, over {limit}")
            # No more than the file holds is asked for: a read reserves what it
            # is asked for, and the limits are large.
            data = f.read(size + 1)
            if len(data) > limit:
                raise ValueError(f"store key {key!r} grew over {limit} bytes")
            return data

    def size(self, key: str) -> Optional[int]:
        """The size of the regular file at ``key``, or None if it is absent."""
        try:
            status = os.lstat(self._path(key))
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(status.st_mode):
            raise ValueError(f"store key {key!r} is not a regular file")
        return status.st_size

    def age(self, key: str) -> Optional[float]:
        """Seconds since ``key`` was written or reused, or None if it is absent."""
        try:
            return time.time() - os.lstat(self._path(key)).st_mtime
        except FileNotFoundError:
            return None

    def touch(self, key: str) -> None:
        """Mark ``key`` as in use now: garbage collection spares young files."""
        os.utime(self._path(key), follow_symlinks=False)

    def list(self, prefix: str, *, directories: bool = False) -> List[str]:
        """The regular files (or the directories) directly under ``prefix``;
        symbolic links and files being written are not listed."""
        return sorted(
            entry.name
            for entry in self._entries(prefix)
            if ".tmp." not in entry.name
            and (
                entry.is_dir(follow_symlinks=False)
                if directories
                else entry.is_file(follow_symlinks=False)
            )
        )

    def _entries(self, prefix: str) -> List[os.DirEntry]:
        try:
            return list(os.scandir(self._path(prefix) if prefix else self.root))
        except (FileNotFoundError, NotADirectoryError):
            return []

    def reap_temporaries(
        self, prefix: str, *, older_than_s: float, dry_run: bool
    ) -> int:
        """Remove the files that writers which died left under ``prefix``."""
        reaped = 0
        for entry in self._entries(prefix):
            if ".tmp." not in entry.name or not entry.is_file(follow_symlinks=False):
                continue
            if time.time() - entry.stat(follow_symlinks=False).st_mtime > older_than_s:
                reaped += 1
                if not dry_run:
                    os.unlink(entry.path)
        return reaped

    def delete(self, key: str) -> None:
        path = self._path(key)
        try:
            os.unlink(path)
        except FileNotFoundError:
            return

    def write(self, key: str, data: bytes, *, exclusive: bool = False) -> bool:
        """Put ``data`` at ``key``, whole. ``exclusive``: only if nothing is
        there, and return whether this call put it."""
        return self.write_stream(key, [data], exclusive=exclusive)

    def write_stream(
        self, key: str, chunks: Iterable[Any], *, exclusive: bool = False
    ) -> bool:
        path = self._path(key)
        directory = os.path.dirname(path)
        self._make_directories(directory)
        tmp = f"{path}.tmp.{uuid.uuid4().hex}"
        try:
            with open(tmp, "xb") as f:
                for chunk in chunks:
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            if exclusive:
                try:
                    os.link(tmp, path)  # fails if the name exists, on NFS too
                except FileExistsError:
                    # A link whose answer was lost (a server that restarted)
                    # may have been ours after all.
                    if not os.path.samefile(tmp, path):
                        return False
            else:
                os.replace(tmp, path)
            self._sync_directory(directory)
            return True
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass

    def _make_directories(self, directory: str) -> None:
        """Create ``directory``, each new level durably. A store starts as a
        directory that need not exist yet: its root, and what is missing above
        it, are levels like any other."""
        missing = []
        current = directory
        while not os.path.isdir(current):
            missing.append(current)
            current = os.path.dirname(current)
        for level in reversed(missing):
            try:
                os.mkdir(level)
            except FileExistsError:
                continue
            self._sync_directory(os.path.dirname(level))

    @staticmethod
    def _sync_directory(directory: str) -> None:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError as e:
            # A file system that cannot sync a directory; a real error is raised.
            if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EROFS):
                raise
        finally:
            os.close(fd)

    def read_into(self, key: str, nbytes: int) -> Iterator[memoryview]:
        """The ``nbytes`` bytes of ``key``, a piece at a time; raises if the
        object has another size."""
        buffer = bytearray(min(_CHUNK, max(nbytes, 1)))
        view = memoryview(buffer)
        with os.fdopen(self._open(key), "rb", buffering=0) as f:
            size = os.fstat(f.fileno()).st_size
            if size != nbytes:
                raise RuntimeError(
                    f"store object {key} has {size} bytes, expected {nbytes}"
                )
            left = nbytes
            while left:
                got = f.readinto(view[: min(len(buffer), left)])
                if not got:
                    raise RuntimeError(f"store object {key} ended early")
                left -= got
                yield view[:got]


from .store_backends import (  # noqa: E402
    AzureStore,
    GcsStore,
    RedisStore,
    S3Store,
    _is_azure,
)

Store = Union[FsStore, S3Store, AzureStore, RedisStore, GcsStore]


def open_store(location: str) -> Store:
    """The store at ``location``: s3://bucket/prefix, gs://bucket/prefix,
    az://account/container/prefix (or the container's https URL),
    redis://host:port[/db]/prefix, or a directory."""
    location = str(location)
    if location.startswith("s3://"):
        return S3Store(location)
    if _is_azure(location):
        return AzureStore(location)
    if location.startswith(("redis://", "rediss://")):
        return RedisStore(location)
    if location.startswith("gs://"):
        return GcsStore(location)
    if "://" in location:  # a typo: not a directory on each node
        raise ValueError(
            f"a snapshot store location is a directory, s3://, gs://, az://, "
            f"https:// (Azure Blob), redis:// or rediss://, not "
            f"{urlparse(location).scheme}://"
        )
    return FsStore(location)


def store_location(root: str, part: str) -> str:
    """``part`` under the store location ``root``."""
    root = str(root)
    if "://" in root:
        return f"{root.rstrip('/')}/{part}"
    return os.path.join(root, part)


def object_key(digest: str) -> str:
    """Where the object with this content digest ("blake3:<hex>") lives."""
    algorithm, _, value = str(digest).partition(":")
    if algorithm != _DIGEST_ALGORITHM or not _HEX64.match(value):
        raise ValueError(f"not a storage digest a store keeps: {digest!r}")
    return f"objects/{algorithm}/{value[:2]}/{value}"


def _file_digest(store: FsStore, key: str, nbytes: int) -> str:
    import blake3

    hasher = blake3.blake3()
    for piece in store.read_into(key, nbytes):
        hasher.update(piece)
    return f"{_DIGEST_ALGORITHM}:{hasher.hexdigest()}"


class StoreTransport(WeightTransport):
    """Copies storages into a store and out of it (#50943 A4).

    Owner: publish writes each storage as the object named by its content
    digest; an object that is already there, and still has those bytes, is not
    written again. The owner's memory is not read after that, so its weights
    stay its own. Reader: fetch checks that every object is there with its
    size before it allocates anything, reads this rank's objects onto its
    device and checks their digests; nothing is mapped.
    """

    def __init__(
        self,
        store: FsStore,
        *,
        threads: int = 8,
        extra_source: Optional[Callable[[], Dict[str, Any]]] = None,
    ):
        self._store = store
        self._threads = max(1, threads)
        # Owner: more fields of the manifest's source, computed at publish, so
        # that a failure there is one the owner's ranks vote on.
        self._extra_source = extra_source

    @property
    def zero_copy(self) -> bool:
        return False

    @property
    def owner_shares(self) -> bool:
        return False

    def close(self) -> None:
        pass  # objects are immutable; unreferenced ones are collected (collect_garbage)

    # ------------------------------------------------------------------ owner
    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        storages_meta: Optional[Dict[str, StorageMeta]] = None,
    ) -> Dict[str, Any]:
        digests = {
            name: d
            for name, meta in (storages_meta or {}).items()
            if (d := getattr(meta, "digest", None)) is not None
        }
        missing = [name for name in storages if name not in digests]
        if missing:
            from .load_diff_format import storage_digests

            found = storage_digests([storages[name] for name in missing])
            for name, digest in zip(missing, found):
                digests[name] = f"{_DIGEST_ALGORITHM}:{digest.hex()}"
        tic = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(self._threads) as pool:
            written = list(
                pool.map(
                    lambda name: self._write(storages[name], digests[name]),
                    list(storages),
                )
            )
        logger.info(
            "[weight_cache] store: published %d storages (%d bytes, %d new objects) "
            "in %.1fs",
            len(storages),
            sum(t.numel() for t in storages.values()),
            sum(written),
            time.perf_counter() - tic,
        )
        return {
            "kind": SOURCE_KIND,
            "format": SOURCE_FORMAT,
            "objects": {name: digests[name] for name in storages},
            **(self._extra_source() if self._extra_source is not None else {}),
        }

    def _write(self, storage: torch.Tensor, digest: str) -> bool:
        key = object_key(digest)
        nbytes = storage.numel()

        def chunks():
            for start in range(0, nbytes, _CHUNK):
                yield storage[start : start + _CHUNK].cpu().numpy().data

        size = self._store.size(key)
        if size is None:
            # Written once: a publisher that put it meanwhile (another rank,
            # another engine) put the same bytes, the ones its name digests,
            # and a reader that already reads it is not cut off.
            written = self._store.write_stream(key, chunks(), exclusive=True)
            if not written and self._store.size(key) != nbytes:
                raise RuntimeError(
                    f"store object {key} is not there with its {nbytes} bytes "
                    f"after a conflicting write"
                )
            return written
        if size == nbytes:
            # In use from now on, before anything else: garbage collection
            # spares young files. Then its bytes must still be the name's.
            self._store.touch(key)
            try:
                if _file_digest(self._store, key, nbytes) == digest:
                    return False
            except RuntimeError:  # a part of it is gone (a cache evicted it)
                pass
        logger.warning("[weight_cache] store: rewriting damaged object %s", key)
        self._store.write_stream(key, chunks())
        return True

    # ----------------------------------------------------------------- reader
    def fetch(
        self, *, manifest: SnapshotManifest, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        source = manifest.source
        if source.get("kind") != SOURCE_KIND or source.get("format") != SOURCE_FORMAT:
            raise RuntimeError(
                f"not a snapshot this store transport reads: kind "
                f"{source.get('kind')!r}, format {source.get('format')!r}"
            )
        objects = source.get("objects")
        if not isinstance(objects, dict) or set(objects) != set(manifest.storages):
            raise RuntimeError("the store's objects are not the manifest's storages")
        # Everything is checked against the files before a byte is allocated: a
        # manifest that asks for more than the store holds must not take the
        # device's memory first.
        keys = {}
        for name, meta in manifest.storages.items():
            meta_digest = getattr(meta, "digest", None)
            if meta_digest is not None and meta_digest != objects[name]:
                raise RuntimeError(
                    f"storage {name}: the store names another object than the "
                    f"manifest's digest"
                )
            keys[name] = object_key(objects[name])
            size = self._store.size(keys[name])
            if size != meta.nbytes or meta.nbytes <= 0:
                raise RuntimeError(
                    f"storage {name}: the store's object has {size} bytes, the "
                    f"manifest says {meta.nbytes}"
                )
        # The rank's device, and its allocations, belong to the calling thread
        # (its current CUDA device, its memory-saver region): the workers only
        # read into what is allocated here.
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        tic = time.perf_counter()
        out = {
            name: torch.empty(
                meta.nbytes,
                dtype=torch.uint8,
                device=target if meta.device != "cpu" else torch.device("cpu"),
            )
            for name, meta in manifest.storages.items()
        }
        with concurrent.futures.ThreadPoolExecutor(self._threads) as pool:
            list(pool.map(lambda name: self._read(keys[name], out[name]), list(out)))
        self._check(out, objects)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        logger.info(
            "[weight_cache] store: fetched %d storages (%d bytes) in %.1fs",
            len(out),
            sum(t.numel() for t in out.values()),
            time.perf_counter() - tic,
        )
        return out

    def _read(self, key: str, out: torch.Tensor) -> None:
        offset = 0
        for piece in self._store.read_into(key, out.numel()):
            chunk = torch.frombuffer(piece, dtype=torch.uint8)
            out[offset : offset + len(piece)].copy_(chunk)
            offset += len(piece)

    @staticmethod
    def _check(tensors: Dict[str, torch.Tensor], objects: Dict[str, str]) -> None:
        from .load_diff_format import storage_digests

        names = list(tensors)
        found = storage_digests([tensors[name] for name in names])
        wrong = [
            name
            for name, digest in zip(names, found)
            if objects[name] != f"{_DIGEST_ALGORITHM}:{digest.hex()}"
        ]
        if wrong:
            raise RuntimeError(
                f"store objects whose bytes are not what their names say: {wrong[:5]}"
            )


# ---------------------------------------------------------------------------
# The parts of a store that a loader reads and writes besides the objects.
# ---------------------------------------------------------------------------


class Commit(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """What a group's ranks published together: the version, and the SHA-256 of
    each rank's manifest file, by the rank's tag."""

    version: str
    manifests: Dict[str, str]


def manifest_key(version: str, tag: str) -> str:
    return f"versions/{_hex64(version, 'version')}/{_hex64(tag, 'tag')}"


def revoked_key(group_tag: str, version: str) -> str:
    return (
        f"groups/{_hex64(group_tag, 'group tag')}/revoked/{_hex64(version, 'version')}"
    )


def publishing_prefix(group_tag: str) -> str:
    return f"groups/{_hex64(group_tag, 'group tag')}/publishing"


def owner_name() -> str:
    host = re.sub(r"[^A-Za-z0-9]", "-", socket.gethostname())[:40] or "host"
    return f"{host}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def write_manifest(store: FsStore, tag: str, manifest: SnapshotManifest) -> None:
    store.write(manifest_key(manifest.version, tag), msgspec.msgpack.encode(manifest))


def read_manifest(store: FsStore, commit: Commit, tag: str) -> SnapshotManifest:
    """This rank's manifest of ``commit``; raises unless it is the file the
    commit names."""
    want = commit.manifests.get(tag)
    if want is None:
        raise RuntimeError(
            f"The store's version {commit.version} was not published for this "
            f"rank ({tag[:12]})"
        )
    data = store.read(manifest_key(commit.version, tag), limit=MAX_MANIFEST_BYTES)
    if data is None or hashlib.sha256(data).hexdigest() != want:
        raise RuntimeError(
            f"The store's manifest of version {commit.version} for this rank is "
            f"{'missing' if data is None else 'not the one that was committed'}"
        )
    manifest = msgspec.msgpack.decode(data, type=SnapshotManifest)
    if manifest.version != commit.version or manifest.spec_digest != tag:
        raise RuntimeError("The store's manifest names another version or rank")
    return manifest


def _commits(store: FsStore, group_tag: str) -> List[tuple[int, Commit]]:
    """(number, commit) of every commit under ``group_tag``, latest first."""
    prefix = f"groups/{_hex64(group_tag, 'group tag')}/commits"
    out = []
    for name in store.list(prefix):
        if not _NUMBER.match(name):
            continue
        data = store.read(f"{prefix}/{name}", limit=MAX_COMMIT_BYTES)
        if data is None:
            continue
        commit = msgspec.msgpack.decode(data, type=Commit)
        _hex64(commit.version, "version")
        for tag, digest in commit.manifests.items():
            _hex64(tag, "tag"), _hex64(digest, "manifest digest")
        out.append((int(name), commit))
    return sorted(out, key=lambda item: item[0], reverse=True)


def _visible(
    store: FsStore, group_tag: str, commits: List[tuple[int, Commit]]
) -> Optional[Commit]:
    for _, commit in commits:
        if store.size(revoked_key(group_tag, commit.version)) is None:
            return commit
    return None


def committed(store: FsStore, group_tag: str) -> Optional[Commit]:
    """What readers load: the latest commit that is not revoked."""
    return _visible(store, group_tag, _commits(store, group_tag))


def commit_version(store: FsStore, group_tag: str, version: str, ranks: int) -> None:
    """Make ``version`` the one readers load, with the manifests its ``ranks``
    ranks staged. Raises if it was revoked, if a rank's manifest is missing, or
    if another version is committed: the first owner to commit wins."""
    if store.size(revoked_key(group_tag, version)) is not None:
        raise RuntimeError(f"Snapshot version {version} was revoked")
    tags = [t for t in store.list(f"versions/{_hex64(version, 'version')}")]
    if len(tags) != ranks or not all(_HEX64.match(tag) for tag in tags):
        raise RuntimeError(
            f"Snapshot version {version} has {len(tags)} staged manifest(s), "
            f"expected {ranks}"
        )
    manifests = {}
    for tag in tags:
        data = store.read(manifest_key(version, tag), limit=MAX_MANIFEST_BYTES)
        if data is None:
            raise RuntimeError(f"Snapshot version {version} lost a staged manifest")
        manifests[tag] = hashlib.sha256(data).hexdigest()
    record = msgspec.msgpack.encode(Commit(version=version, manifests=manifests))
    # One listing decides both whether a version is committed and which number
    # comes next: an owner whose listing is stale asks for a number that is
    # taken, and loses.
    commits = _commits(store, group_tag)
    current = _visible(store, group_tag, commits)
    if current is None:
        number = commits[0][0] + 1 if commits else 1
        if store.write(
            f"groups/{group_tag}/commits/{number:08d}", record, exclusive=True
        ):
            # A revocation that raced this commit keeps it invisible; say so.
            if store.size(revoked_key(group_tag, version)) is not None:
                raise RuntimeError(f"Snapshot version {version} was revoked")
            return
        current = committed(store, group_tag)
    if current is None or current.version != version:
        raise RuntimeError(
            f"Another owner committed version "
            f"{None if current is None else current.version} to the store first"
        )


def revoke(store: FsStore, group_tag: str, version: str) -> None:
    """Readers never load ``version`` again. Idempotent."""
    store.write(revoked_key(group_tag, version), b"")


def publishing_until(store: FsStore, group_tag: str) -> Optional[float]:
    """The latest time an owner that announced itself under ``group_tag`` holds
    its place, or None if none does now."""
    latest = None
    prefix = publishing_prefix(group_tag)
    for name in store.list(prefix):
        try:
            data = store.read(f"{prefix}/{name}", limit=64)
        except Exception:  # advisory marker may be deleted as its owner finishes
            continue
        try:
            until = float(data) if data is not None else 0.0
        except ValueError:
            continue
        if until > time.time():
            latest = until if latest is None else max(latest, until)
    return latest


# ---------------------------------------------------------------------------
# Garbage collection, offline: python -m sglang.srt.weight_cache.store gc ...
# ---------------------------------------------------------------------------


def collect_garbage(
    root: str, *, grace_s: float = 24 * 3600.0, dry_run: bool = False
) -> Dict[str, int]:
    """Remove what no committed version needs and that is older than ``grace_s``:
    manifests of versions that are not committed, objects that no remaining
    manifest names, files left by writers that died, and places held by owners
    that are gone.

    Run it while no engine publishes. An owner marks every object it reuses as
    young before it stages its manifest, and an object's age is asked again
    right before it is removed, so a collection that does run beside a
    publication (with ``grace_s`` longer than a publication takes) loses an
    object only if the owner reuses it in that last instant; nothing here
    excludes that. It walks only the store's own layout and follows no
    symbolic link."""
    removed = {"manifests": 0, "objects": 0, "publishing": 0, "temporary": 0}

    def remove(store: FsStore, key: str, kind: str) -> None:
        if (store.age(key) or 0) <= grace_s:  # asked again right before removal
            return
        removed[kind] += 1
        if not dry_run:
            store.delete(key)

    if "://" in str(root):  # an object store
        policies = open_store(root).list("", directories=True)
    else:
        root = os.path.realpath(root)
        policies = (
            FsStore(root).list("", directories=True) if os.path.isdir(root) else []
        )
    for policy in policies:
        if not re.fullmatch(r"[0-9a-f]{16}", policy):
            continue  # not a policy's namespace: what else lives under the root is not ours
        store = open_store(store_location(root, policy))
        live: Dict[
            str, Dict[str, str]
        ] = {}  # version -> the manifests its commits name
        for group_tag in store.list("groups", directories=True):
            if not _HEX64.match(group_tag):
                continue
            for _, commit in _commits(store, group_tag):
                if store.size(revoked_key(group_tag, commit.version)) is None:
                    live.setdefault(commit.version, {}).update(commit.manifests)
            prefix = publishing_prefix(group_tag)
            for name in store.list(prefix):
                remove(store, f"{prefix}/{name}", "publishing")
        referenced, intact = set(), {}
        for version in store.list("versions", directories=True):
            if not _HEX64.match(version):
                continue
            for tag in store.list(f"versions/{version}"):
                if not _HEX64.match(tag):
                    continue
                key = manifest_key(version, tag)
                if version not in live and (store.age(key) or 0) > grace_s:
                    remove(store, key, "manifests")
                    continue
                data = store.read(key, limit=MAX_MANIFEST_BYTES)
                if data is None:
                    continue
                intact[(version, tag)] = hashlib.sha256(data).hexdigest()
                manifest = msgspec.msgpack.decode(data, type=SnapshotManifest)
                referenced.update(manifest.source.get("objects", {}).values())
        unread = [
            (version, tag)
            for version, manifests in live.items()
            for tag, digest in manifests.items()
            if intact.get((version, tag)) != digest
        ]
        if unread:
            # What it names is not known: none of this policy's objects goes.
            logger.warning(
                "[weight_cache] store gc: %d manifest(s) of committed versions "
                "could not be read in %s; its objects are kept",
                len(unread),
                store.root,
            )
            continue
        keep = {object_key(digest) for digest in referenced}
        for shard in store.list(f"objects/{_DIGEST_ALGORITHM}", directories=True):
            folder = f"objects/{_DIGEST_ALGORITHM}/{shard}"
            if not re.match(r"[0-9a-f]{2}\Z", shard):
                continue
            for name in store.list(folder):
                if _HEX64.match(name) and f"{folder}/{name}" not in keep:
                    remove(store, f"{folder}/{name}", "objects")
            if isinstance(store, FsStore):
                removed["temporary"] += store.reap_temporaries(
                    folder, older_than_s=grace_s, dry_run=dry_run
                )
        if not isinstance(store, FsStore):
            # An object store lists no folder that holds only unfinished
            # uploads: they are looked for under the whole policy.
            removed["temporary"] += store.reap_temporaries(
                "", older_than_s=grace_s, dry_run=dry_run
            )
    return removed


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m sglang.srt.weight_cache.store")
    commands = parser.add_subparsers(dest="command", required=True)
    gc = commands.add_parser("gc", help="remove what no committed snapshot needs")
    gc.add_argument("--root", required=True, help="a directory, or s3://bucket/prefix")
    gc.add_argument("--grace-hours", type=float, default=24.0)
    gc.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    removed = collect_garbage(
        args.root, grace_s=args.grace_hours * 3600.0, dry_run=args.dry_run
    )
    print(("would remove" if args.dry_run else "removed"), removed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
