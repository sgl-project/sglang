"""The snapshot store's files and its transport (#50943 A4)."""

import errno
import hashlib
import os
import tempfile
import time
import types
import unittest
from unittest import mock

import msgspec
import torch

from sglang.srt.weight_cache import store as store_mod
from sglang.srt.weight_cache import store_backends
from sglang.srt.weight_cache.load_diff_format import storage_digests
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.store import (
    Commit,
    FsStore,
    StoreTransport,
    collect_garbage,
    commit_version,
    committed,
    manifest_key,
    object_key,
    publishing_prefix,
    publishing_until,
    read_manifest,
    revoke,
    write_manifest,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_CPU = torch.device("cpu")
_G, _H, _K = "a" * 64, "b" * 64, "c" * 64  # group tags
_T, _T1 = "d" * 64, "e" * 64  # rank tags
_V1, _V2, _V3 = "1" * 64, "2" * 64, "3" * 64  # versions


def _digest(tensor):
    return "blake3:" + storage_digests([tensor])[0].hex()


def _storages():
    return {
        "0": torch.arange(200, dtype=torch.uint8),
        "1": torch.full((64,), 7, dtype=torch.uint8),
    }


def _manifest(storages, source, *, digests=True, version=_V1, tag=_T, nbytes=None):
    return SnapshotManifest(
        version=version,
        spec_digest=tag,
        storages={
            name: StorageMeta(
                nbytes=t.numel() if nbytes is None else nbytes,
                device="cpu",
            )
            for name, t in storages.items()
        },
        load_diff=b"",
        attestation=b"",
        source=source,
    )


class _Case(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = os.path.realpath(directory.name)
        self.store = FsStore(self.root)

    def _files(self):
        return sorted(
            os.path.relpath(os.path.join(folder, name), self.root)
            for folder, _, names in os.walk(self.root)
            for name in names
        )

    def _stage(self, version, *tags, storages=None, store=None):
        store = self.store if store is None else store
        storages = _storages() if storages is None else storages
        metas = _manifest(storages, {}).storages
        source = StoreTransport(store).publish(
            storages=dict(storages), storages_meta=metas
        )
        for tag in tags:
            write_manifest(
                store, tag, _manifest(storages, source, version=version, tag=tag)
            )
        return source


class TestFsStore(_Case):
    def test_a_file_is_there_whole_or_not_at_all(self):
        self.assertIsNone(self.store.read("a/b", limit=10))
        self.assertTrue(self.store.write("a/b", b"one"))
        self.assertEqual(self.store.read("a/b", limit=10), b"one")
        self.assertEqual(self.store.size("a/b"), 3)
        self.assertTrue(self.store.write("a/b", b"two!"))  # replaced whole
        self.assertEqual(self.store.read("a/b", limit=10), b"two!")
        self.assertEqual(self._files(), ["a/b"])  # nothing left beside it
        with self.assertRaisesRegex(ValueError, "over 3"):
            self.store.read("a/b", limit=3)
        # A read asks for what the file holds, however large its limit is.
        self.assertEqual(self.store.read("a/b", limit=1 << 60), b"two!")

    def test_a_store_starts_as_a_directory_that_need_not_exist(self):
        store = FsStore(os.path.join(self.root, "not", "there", "yet"))
        self.assertIsNone(store.read("a/b", limit=10))
        self.assertEqual(store.list("a"), [])
        self.assertEqual(os.listdir(self.root), [])  # a reader creates nothing
        self.assertTrue(store.write("a/b", b"one"))
        self.assertEqual(store.read("a/b", limit=10), b"one")

    def test_an_exclusive_write_is_won_once(self):
        self.assertTrue(self.store.write("marker", b"first", exclusive=True))
        self.assertFalse(self.store.write("marker", b"second", exclusive=True))
        self.assertEqual(self.store.read("marker", limit=10), b"first")
        self.assertEqual(self._files(), ["marker"])

    def test_a_link_whose_answer_was_lost_still_counts(self):
        real = os.link

        def link_then_lose_the_answer(src, dst):
            real(src, dst)
            raise FileExistsError(errno.EEXIST, "retried by the client")

        with mock.patch.object(os, "link", link_then_lose_the_answer):
            self.assertTrue(self.store.write("marker", b"mine", exclusive=True))

    def test_a_write_that_fails_leaves_nothing(self):
        def chunks():
            yield b"partial"
            raise OSError("disk full")

        with self.assertRaisesRegex(OSError, "disk full"):
            self.store.write_stream("objects/x", chunks())
        self.assertIsNone(self.store.read("objects/x", limit=10))
        self.assertEqual(self._files(), [])

    def test_a_directory_that_cannot_be_synced_fails_the_write(self):
        with mock.patch.object(
            os, "fsync", side_effect=[None, OSError(errno.EIO, "io")]
        ):
            with self.assertRaises(OSError):
                self.store.write("marker", b"x", exclusive=True)

    def test_a_key_stays_inside_the_store(self):
        for key in ("", "../x", "a//b", "a/./b", "/etc/passwd", "a/..", "a b"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.store.read(key, limit=10)
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        with open(os.path.join(outside.name, "secret"), "w") as f:
            f.write("s")
        os.symlink(outside.name, os.path.join(self.root, "link"))
        for use in (
            lambda: self.store.read("link/secret", limit=10),
            lambda: self.store.write("link/new", b"x"),
            lambda: self.store.delete("link/secret"),
        ):
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                use()
        self.assertEqual(os.listdir(outside.name), ["secret"])
        os.symlink(
            os.path.join(outside.name, "secret"), os.path.join(self.root, "leaf")
        )
        with self.assertRaises(OSError):
            self.store.read("leaf", limit=10)
        self.assertEqual(self.store.list(""), [])  # links are not listed

    def test_delete_is_idempotent_and_list_names_what_is_there(self):
        self.store.write("g/one", b"")
        self.store.write("g/two", b"")
        self.assertEqual(self.store.list("g"), ["one", "two"])
        self.assertEqual(self.store.list("", directories=True), ["g"])
        self.store.delete("g/one")
        self.store.delete("g/one")
        self.assertEqual(self.store.list("g"), ["two"])
        self.assertEqual(self.store.list("absent"), [])


class TestCommits(_Case):
    def test_a_commit_names_every_ranks_manifest(self):
        self.assertIsNone(committed(self.store, _G))
        self._stage(_V1, _T, _T1)
        with self.assertRaisesRegex(RuntimeError, "2 staged manifest.s., expected 3"):
            commit_version(self.store, _G, _V1, 3)
        commit_version(self.store, _G, _V1, 2)
        commit = committed(self.store, _G)
        self.assertEqual(commit.version, _V1)
        self.assertEqual(sorted(commit.manifests), [_T, _T1])
        for tag in (_T, _T1):
            manifest = read_manifest(self.store, commit, tag)
            self.assertEqual((manifest.version, manifest.spec_digest), (_V1, tag))
        with self.assertRaisesRegex(RuntimeError, "not published for this rank"):
            read_manifest(self.store, commit, "f" * 64)
        self.assertIsNone(committed(self.store, _H))

    def test_a_manifest_that_was_replaced_is_refused(self):
        """Another checkpoint's manifest, with the version and the rank made to
        fit, is not the file that was committed."""
        self._stage(_V1, _T)
        commit_version(self.store, _G, _V1, 1)
        other = {"0": torch.arange(9, dtype=torch.uint8)}
        source = StoreTransport(self.store).publish(storages=dict(other))
        forged = _manifest(other, source, version=_V1, tag=_T)
        self.store.write(manifest_key(_V1, _T), msgspec.msgpack.encode(forged))
        with self.assertRaisesRegex(RuntimeError, "not the one that was committed"):
            read_manifest(self.store, committed(self.store, _G), _T)
        self.store.delete(manifest_key(_V1, _T))
        with self.assertRaisesRegex(RuntimeError, "missing"):
            read_manifest(self.store, committed(self.store, _G), _T)

    def test_the_first_owner_to_commit_wins(self):
        self._stage(_V1, _T)
        self._stage(_V2, _T)
        commit_version(self.store, _G, _V1, 1)
        commit_version(self.store, _G, _V1, 1)  # asked again: the same answer
        with self.assertRaisesRegex(RuntimeError, f"{_V1} to the store first"):
            commit_version(self.store, _G, _V2, 1)
        self.assertEqual(committed(self.store, _G).version, _V1)

    def test_two_owners_at_once_cannot_both_commit(self):
        self._stage(_V1, _T)
        self._stage(_V2, _T)
        commit_version(self.store, _G, _V1, 1)
        # The other owner listed the commits before the first one was there.
        real, stale = store_mod._commits, [[]]

        def listing(store, group_tag):
            return stale.pop() if stale else real(store, group_tag)

        with mock.patch.object(store_mod, "_commits", listing):
            with self.assertRaisesRegex(RuntimeError, f"{_V1} to the store first"):
                commit_version(self.store, _G, _V2, 1)
        self.assertEqual(committed(self.store, _G).version, _V1)
        self.assertEqual(self.store.list(f"groups/{_G}/commits"), ["00000001"])

    def test_a_revoked_version_is_never_loaded_or_committed_again(self):
        self._stage(_V1, _T)
        self._stage(_V2, _T)
        commit_version(self.store, _G, _V1, 1)
        revoke(self.store, _G, _V1)
        revoke(self.store, _G, _V1)  # every rank revokes
        self.assertIsNone(committed(self.store, _G))
        with self.assertRaisesRegex(RuntimeError, "revoked"):
            commit_version(self.store, _G, _V1, 1)
        # The place is free for another publication; nothing was rewritten.
        commit_version(self.store, _G, _V2, 1)
        self.assertEqual(committed(self.store, _G).version, _V2)
        self.assertEqual(
            self.store.list(f"groups/{_G}/commits"), ["00000001", "00000002"]
        )

    def test_a_revocation_that_races_a_commit_fails_it(self):
        self._stage(_V1, _T)
        real = self.store.write

        def write(key, data, *, exclusive=False):
            done = real(key, data, exclusive=exclusive)
            if exclusive:
                revoke(self.store, _G, _V1)
            return done

        with mock.patch.object(self.store, "write", write):
            with self.assertRaisesRegex(RuntimeError, "revoked"):
                commit_version(self.store, _G, _V1, 1)
        self.assertIsNone(committed(self.store, _G))

    def test_only_what_the_layout_names_is_read(self):
        self._stage(_V1, _T)
        commit_version(self.store, _G, _V1, 1)
        commits = os.path.join(self.root, "groups", _G, "commits")
        os.mkfifo(os.path.join(commits, "pipe"))  # opening it would block
        with open(os.path.join(commits, "notes.txt"), "w") as f:
            f.write("x")
        self.assertEqual(committed(self.store, _G).version, _V1)
        for bad in ("g", "../x", "A" * 64, _G + "/x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                committed(self.store, bad)
        forged = msgspec.msgpack.encode(Commit(version="../../etc", manifests={}))
        self.store.write(f"groups/{_H}/commits/00000001", forged)
        with self.assertRaises(ValueError):
            committed(self.store, _H)

    def test_an_owner_holds_its_place_until_a_time(self):
        prefix = publishing_prefix(_G)
        self.assertIsNone(publishing_until(self.store, _G))
        self.store.write(f"{prefix}/gone", str(time.time() - 1).encode())
        self.assertIsNone(publishing_until(self.store, _G))  # a crashed owner
        until = time.time() + 100
        self.store.write(f"{prefix}/here", str(until).encode())
        self.assertEqual(publishing_until(self.store, _G), until)


class TestStoreTransport(_Case):
    def _publish(self, storages=None, *, digests=True, **kwargs):
        storages = _storages() if storages is None else storages
        metas = _manifest(storages, {}, digests=digests).storages
        transport = StoreTransport(self.store, **kwargs)
        source = transport.publish(storages=dict(storages), storages_meta=metas)
        return storages, source

    def _fetch(self, storages, source, **kwargs):
        return StoreTransport(self.store, threads=2).fetch(
            manifest=_manifest(storages, source, **kwargs), device=_CPU
        )

    def test_a_storage_is_the_object_named_by_its_digest(self):
        storages, source = self._publish()
        self.assertEqual(
            source["objects"], {name: _digest(t) for name, t in storages.items()}
        )
        self.assertEqual((source["kind"], source["format"]), ("store", 1))
        for name, tensor in storages.items():
            key = object_key(_digest(tensor))
            self.assertEqual(self.store.read(key, limit=1000), bytes(tensor.tolist()))
        self.assertFalse(StoreTransport(self.store).owner_shares)
        self.assertFalse(StoreTransport(self.store).zero_copy)

    def test_the_same_bytes_are_stored_once(self):
        same = torch.arange(100, dtype=torch.uint8)
        self._publish({"0": same, "1": same.clone()})
        self.assertEqual(len(self._files()), 1)
        path = os.path.join(self.root, self._files()[0])
        os.utime(path, (1, 1))  # an old object
        with mock.patch.object(FsStore, "write_stream") as write:
            self._publish({"7": same.clone()})  # another rank, another version
        write.assert_not_called()
        # Reused, so in use: garbage collection must see it as young.
        self.assertGreater(os.stat(path).st_mtime, time.time() - 60)

    def test_a_damaged_object_is_written_again_not_reused(self):
        storages, source = self._publish()
        path = os.path.join(self.root, *object_key(source["objects"]["1"]).split("/"))
        with open(path, "r+b") as f:
            f.write(b"\x00")  # same size, other bytes
        with self.assertLogs(store_mod.logger, "WARNING"):
            self._publish()
        self.assertTrue(torch.equal(self._fetch(storages, source)["1"], storages["1"]))

    def test_a_reader_gets_its_own_bytes_back(self):
        storages, source = self._publish()
        fetched = self._fetch(storages, source)
        self.assertEqual(sorted(fetched), sorted(storages))
        for name, tensor in storages.items():
            got = fetched[name]
            self.assertTrue(torch.equal(got, tensor))
            self.assertEqual(
                (got.dtype, got.dim(), got.numel()), (torch.uint8, 1, tensor.numel())
            )
            self.assertEqual(got.storage_offset(), 0)
            self.assertEqual(got.untyped_storage().nbytes(), tensor.numel())

    def test_destinations_are_allocated_by_the_caller_on_its_device(self):
        """The rank's CUDA device and memory-saver region are the calling
        thread's: no worker allocates."""
        import threading

        storages, source = self._publish()
        caller, allocators = threading.get_ident(), []
        real = torch.empty

        def empty(*args, **kwargs):
            allocators.append(threading.get_ident())
            return real(*args, **kwargs)

        with mock.patch.object(torch, "empty", empty):
            self._fetch(storages, source)
        self.assertEqual(set(allocators), {caller})
        self.assertEqual(len(allocators), len(storages))

    def test_digests_are_computed_if_the_export_gave_none(self):
        storages, source = self._publish(digests=False)
        self.assertEqual(
            source["objects"], {name: _digest(t) for name, t in storages.items()}
        )
        fetched = self._fetch(storages, source, digests=False)
        self.assertTrue(torch.equal(fetched["0"], storages["0"]))

    def test_changed_bytes_in_the_store_are_refused(self):
        storages, source = self._publish()
        path = os.path.join(self.root, *object_key(source["objects"]["1"]).split("/"))
        with open(path, "r+b") as f:
            f.write(b"\x00")
        with self.assertRaisesRegex(RuntimeError, r"not what their names say: \['1'\]"):
            self._fetch(storages, source)

    def test_nothing_is_allocated_for_a_manifest_the_store_does_not_back(self):
        storages, source = self._publish()
        with mock.patch.object(torch, "empty") as empty:
            # A manifest that asks for a terabyte the store does not hold.
            with self.assertRaisesRegex(RuntimeError, "the manifest says"):
                self._fetch(storages, source, digests=False, nbytes=1 << 40)
            path = os.path.join(
                self.root, *object_key(source["objects"]["0"]).split("/")
            )
            os.unlink(path)
            with self.assertRaisesRegex(RuntimeError, "None bytes"):
                self._fetch(storages, source)
            os.symlink("/dev/zero", path)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                self._fetch(storages, source)
        empty.assert_not_called()

    def test_a_manifest_and_a_source_that_disagree_are_refused(self):
        storages, source = self._publish()
        swapped = dict(
            source, objects={"0": source["objects"]["1"], "1": source["objects"]["0"]}
        )
        missing = dict(source, objects={"0": source["objects"]["0"]})
        other_kind = dict(source, kind="memory")
        not_a_digest = dict(source, objects={"0": "../../x", "1": "blake3:zz"})
        for bad in (swapped, missing, other_kind):
            with self.subTest(bad=sorted(bad)), self.assertRaises(RuntimeError):
                self._fetch(storages, bad)
        with self.assertRaises(ValueError):
            self._fetch(storages, not_a_digest, digests=False)

    def test_more_source_fields_are_computed_at_publish(self):
        _, source = self._publish(extra_source=lambda: {"packings": {"w": "p"}})
        self.assertEqual(source["packings"], {"w": "p"})

        def fails():
            raise RuntimeError("no packing")

        with self.assertRaisesRegex(RuntimeError, "no packing"):
            self._publish(extra_source=fails)


class TestGarbage(_Case):
    def _policy(self):
        return FsStore(os.path.join(self.root, "0123456789abcdef"))

    def test_only_what_no_committed_version_needs_is_removed(self):
        store = self._policy()
        kept = {"0": torch.arange(50, dtype=torch.uint8)}
        dropped = {"0": torch.arange(60, dtype=torch.uint8)}
        revoked = {"0": torch.arange(70, dtype=torch.uint8)}
        self._stage(_V1, _T, storages=kept, store=store)
        commit_version(store, _G, _V1, 1)
        self._stage(_V2, _T, storages=dropped, store=store)  # never committed
        self._stage(_V3, _T, storages=revoked, store=store)
        commit_version(store, _K, _V3, 1)
        revoke(store, _K, _V3)
        leftover = os.path.join(store.root, "objects", "blake3", "00")
        os.makedirs(leftover)
        with open(os.path.join(leftover, "x.tmp.dead"), "w") as f:
            f.write("partial")

        nothing = {"manifests": 0, "objects": 0, "publishing": 0, "temporary": 0}
        # Young files may belong to a publication in progress.
        self.assertEqual(collect_garbage(self.root, grace_s=3600), nothing)
        gone = {"manifests": 2, "objects": 2, "publishing": 0, "temporary": 1}
        self.assertEqual(collect_garbage(self.root, grace_s=-1, dry_run=True), gone)
        self.assertEqual(collect_garbage(self.root, grace_s=-1), gone)
        self.assertEqual(store.list(f"versions/{_V1}"), [_T])
        self.assertEqual(store.list(f"versions/{_V2}"), [])
        self.assertIsNotNone(store.size(object_key(_digest(kept["0"]))))
        self.assertIsNone(store.size(object_key(_digest(dropped["0"]))))
        self.assertIsNone(store.size(object_key(_digest(revoked["0"]))))
        self.assertEqual(committed(store, _G).version, _V1)
        self.assertEqual(os.listdir(leftover), [])

    def test_an_object_a_publication_reuses_is_not_collected(self):
        """Between a collection's mark and its sweep, an owner may commit a
        version that reuses an old object: reusing it makes it young."""
        store = self._policy()
        storages = {"0": torch.arange(80, dtype=torch.uint8)}
        self._stage(_V1, _T, storages=storages, store=store)  # never committed
        key = object_key(_digest(storages["0"]))
        os.utime(os.path.join(store.root, *key.split("/")), (1, 1))
        real = FsStore.delete
        raced = []

        def delete_after_a_publication(self_, key_):
            if not raced and key_.startswith("versions/"):
                raced.append(key_)
                self._stage(_V2, _T1, storages=storages, store=store)
                commit_version(store, _H, _V2, 1)
            return real(self_, key_)

        os.utime(os.path.join(store.root, *manifest_key(_V1, _T).split("/")), (1, 1))
        with mock.patch.object(FsStore, "delete", delete_after_a_publication):
            removed = collect_garbage(self.root, grace_s=3600)
        self.assertTrue(raced)
        self.assertEqual(removed["objects"], 0)
        self.assertIsNotNone(store.size(key))

    def test_collection_stays_inside_the_store(self):
        store = self._policy()
        self._stage(_V1, _T, store=store)
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        victim = os.path.join(outside.name, "f" * 64)
        with open(victim, "w") as f:
            f.write("not the store's")
        os.utime(victim, (1, 1))
        os.symlink(outside.name, os.path.join(store.root, "objects", "blake3", "ff"))
        os.symlink(outside.name, os.path.join(self.root, "linked-policy"))
        collect_garbage(self.root, grace_s=-1)
        self.assertTrue(os.path.exists(victim))


class TestDigestsOfFiles(_Case):
    def test_a_file_digest_is_the_storage_digest(self):
        tensor = torch.arange(300, dtype=torch.uint8) % 251
        self.store.write("objects/x", bytes(tensor.tolist()))
        self.assertEqual(
            store_mod._file_digest(self.store, "objects/x", 300), _digest(tensor)
        )
        self.assertEqual(
            hashlib.sha256(b"").hexdigest(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )


class _S3Error(Exception):
    """A botocore ClientError as S3Store reads it: by its error code."""

    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _Body:
    def __init__(self, data):
        self._data, self._at, self.closed = data, 0, False

    def read(self, n=-1):
        if n is None or n < 0:
            n = len(self._data) - self._at
        chunk = self._data[self._at : self._at + n]
        self._at += len(chunk)
        return chunk

    def close(self):
        self.closed = True


class _FakeS3:
    """The calls S3Store makes, on dicts: objects and uploads, with a clock.
    Listings come in two pages."""

    def __init__(self):
        self.objects = {}  # (bucket, key) -> (bytes, datetime)
        self.uploads = {}  # id -> (bucket, key, {part: bytes}, datetime)
        self.clock = time.time() - 7200  # two hours ago; tests move it
        self.calls = []

    def _now(self):
        import datetime

        return datetime.datetime.fromtimestamp(self.clock, tz=datetime.timezone.utc)

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise _S3Error("404")
        data, when = self.objects[(Bucket, Key)]
        return {"ContentLength": len(data), "LastModified": when}

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise _S3Error("NoSuchKey")
        data, when = self.objects[(Bucket, Key)]
        return {"ContentLength": len(data), "LastModified": when, "Body": _Body(data)}

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
        self.calls.append("put")
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _S3Error("PreconditionFailed")
        self.objects[(Bucket, Key)] = (bytes(Body), self._now())
        return {}

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)
        return {}

    def create_multipart_upload(self, Bucket, Key):
        self.calls.append("create")
        upload = f"upload{len(self.calls)}"
        self.uploads[upload] = (Bucket, Key, {}, self._now())
        return {"UploadId": upload}

    def upload_part(self, Bucket, Key, UploadId, PartNumber, Body):
        self.calls.append("part")
        self.uploads[UploadId][2][PartNumber] = bytes(Body)
        return {"ETag": f"etag{PartNumber}"}

    def complete_multipart_upload(
        self, Bucket, Key, UploadId, MultipartUpload, IfNoneMatch=None
    ):
        self.calls.append("complete")
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _S3Error("PreconditionFailed")
        _, _, parts, _ = self.uploads.pop(UploadId)
        data = b"".join(parts[p["PartNumber"]] for p in MultipartUpload["Parts"])
        self.objects[(Bucket, Key)] = (data, self._now())
        return {}

    def abort_multipart_upload(self, Bucket, Key, UploadId):
        self.calls.append("abort")
        if UploadId not in self.uploads:
            raise _S3Error("NoSuchUpload")
        del self.uploads[UploadId]
        return {}

    def get_paginator(self, name):
        fake = self

        class Paginator:
            def paginate(self, Bucket, Prefix, Delimiter=None):
                if name == "list_multipart_uploads":
                    uploads = [
                        {"Key": key, "UploadId": upload, "Initiated": when}
                        for upload, (bucket, key, _, when) in fake.uploads.items()
                        if bucket == Bucket and key.startswith(Prefix)
                    ]
                    yield {"Uploads": uploads[:1]}
                    yield {"Uploads": uploads[1:]}
                    return
                contents, folders = [], set()
                for bucket, key in sorted(fake.objects):
                    if bucket != Bucket or not key.startswith(Prefix):
                        continue
                    rest = key[len(Prefix) :]
                    if Delimiter and Delimiter in rest:
                        folders.add(Prefix + rest.split(Delimiter)[0] + Delimiter)
                    else:
                        contents.append({"Key": key})
                folders = [{"Prefix": p} for p in sorted(folders)]
                yield {"Contents": contents[:1], "CommonPrefixes": folders[:1]}
                yield {"Contents": contents[1:], "CommonPrefixes": folders[1:]}

        return Paginator()


class TestS3Store(CustomTestCase):
    """#50943 A4 on S3: the store's operations on a bucket, then a snapshot
    published, committed, read and collected through it."""

    def setUp(self):
        self.s3 = _FakeS3()
        patcher = mock.patch.object(store_backends, "_s3_client", lambda: self.s3)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = store_mod.open_store("s3://bucket/snapshots/0123456789abcdef")

    def test_a_location_names_a_bucket_and_a_prefix(self):
        self.assertIsInstance(self.store, store_mod.S3Store)
        self.assertEqual(self.store.root, "s3://bucket/snapshots/0123456789abcdef")
        self.assertIsInstance(store_mod.open_store("/shared/x"), FsStore)
        self.assertEqual(
            store_mod.store_location("s3://bucket/a/", "p"), "s3://bucket/a/p"
        )
        for bad in ("s3://", "s3://bucket/../x", "gs://bucket/x"):
            with self.assertRaises(ValueError, msg=bad):
                store_mod.S3Store(bad, client=self.s3)
        with self.assertRaises(ValueError):
            self.store.read("../x", limit=1)

    def test_an_object_is_there_whole_or_not_at_all(self):
        self.assertIsNone(self.store.read("a/b", limit=10))
        self.assertIsNone(self.store.size("a/b"))
        self.assertTrue(self.store.write("a/b", b"hello"))
        self.assertEqual(self.store.read("a/b", limit=10), b"hello")
        self.assertEqual(self.store.size("a/b"), 5)
        with self.assertRaisesRegex(ValueError, "over 4"):
            self.store.read("a/b", limit=4)
        # Of two owners that commit at once, one wins.
        self.assertTrue(self.store.write("c/1", b"first", exclusive=True))
        self.assertFalse(self.store.write("c/1", b"second", exclusive=True))
        self.assertEqual(self.store.read("c/1", limit=10), b"first")
        self.assertIn(("bucket", "snapshots/0123456789abcdef/c/1"), self.s3.objects)

    def test_a_large_object_goes_up_in_parts_and_a_failed_one_leaves_nothing(self):
        data = bytes(range(50))
        with mock.patch.object(store_backends, "_S3_PART_BYTES", 16):
            self.assertTrue(
                self.store.write_stream("o", [data[:7], data[7:40], data[40:]])
            )
            self.assertEqual(self.s3.calls.count("part"), 4)  # 16+16+16+2

            def broken():
                yield data[:20]
                raise RuntimeError("the tensor went away")

            with self.assertRaisesRegex(RuntimeError, "went away"):
                self.store.write_stream("p", broken())
            # Taken by another owner first: nothing of this upload stays.
            self.assertFalse(self.store.write_stream("o", [data], exclusive=True))
        self.assertEqual(self.store.read("o", limit=100), data)
        self.assertIsNone(self.store.size("p"))
        self.assertEqual(self.s3.uploads, {})
        self.assertEqual(b"".join(self.store.read_into("o", 50)), data)
        with self.assertRaisesRegex(RuntimeError, "expected 49"):
            list(self.store.read_into("o", 49))

    def test_reuse_is_marked_beside_an_object_and_spares_it(self):
        self.store.write("objects/x", b"bytes")  # two hours ago
        self.assertGreater(self.store.age("objects/x"), 7000)
        self.s3.clock = time.time()
        self.store.touch("objects/x")  # reused now
        self.assertLess(self.store.age("objects/x"), 60)
        self.assertEqual(self.store.list("objects"), ["x"])  # no mark listed
        self.store.delete("objects/x")
        self.assertEqual(
            [k for _, k in self.s3.objects if "objects/x" in k], []
        )  # nor left behind
        self.assertIsNone(self.store.age("objects/x"))

    def test_a_listing_has_the_objects_or_the_folders_directly_under_it(self):
        for key in ("a/x", "a/y", "a/b/z", "a/x.tmp.1", "top"):
            self.store.write(key, b"")
        self.assertEqual(self.store.list("a"), ["x", "y"])
        self.assertEqual(self.store.list("a", directories=True), ["b"])
        self.assertEqual(self.store.list("", directories=True), ["a"])
        self.assertEqual(self.store.list(""), ["top"])
        self.assertEqual(self.store.list("nothing"), [])

    def test_uploads_that_dead_writers_left_are_aborted(self):
        old = self.s3.create_multipart_upload(
            Bucket="bucket",
            Key="snapshots/0123456789abcdef/objects/blake3/00/" + "a" * 64,
        )["UploadId"]
        self.s3.clock = time.time() - 10
        self.s3.create_multipart_upload(
            Bucket="bucket",
            Key="snapshots/0123456789abcdef/objects/blake3/00/" + "b" * 64,
        )
        self.assertEqual(
            self.store.reap_temporaries("objects", older_than_s=60, dry_run=True), 1
        )
        self.assertEqual(len(self.s3.uploads), 2)
        self.assertEqual(
            self.store.reap_temporaries("objects", older_than_s=60, dry_run=False), 1
        )
        self.assertNotIn(old, self.s3.uploads)
        self.assertEqual(len(self.s3.uploads), 1)

    def test_a_snapshot_is_published_committed_read_and_collected_on_s3(self):
        storages = _storages()
        metas = _manifest(storages, {}).storages
        source = StoreTransport(self.store).publish(
            storages=dict(storages), storages_meta=metas
        )
        write_manifest(self.store, _T, _manifest(storages, source))
        commit_version(self.store, _G, _V1, 1)
        commit = committed(self.store, _G)
        self.assertEqual(commit.version, _V1)
        manifest = read_manifest(self.store, commit, _T)
        out = StoreTransport(self.store, threads=2).fetch(
            manifest=manifest, device=_CPU
        )
        for name, expected in storages.items():
            self.assertTrue(torch.equal(out[name], expected), name)
        # A second publication of the same bytes writes no object again.
        puts = self.s3.calls.count("put")
        StoreTransport(self.store).publish(storages=dict(storages), storages_meta=metas)
        self.assertEqual(
            self.s3.calls.count("put") - puts, len(storages)
        )  # the marks of reuse only
        # Another version, never committed, is collected; the committed one stays.
        other = {"0": torch.arange(90, dtype=torch.uint8)}
        source2 = StoreTransport(self.store).publish(
            storages=dict(other), storages_meta=_manifest(other, {}).storages
        )
        write_manifest(self.store, _T, _manifest(other, source2, version=_V2))
        removed = collect_garbage("s3://bucket/snapshots", grace_s=-1)
        self.assertEqual((removed["manifests"], removed["objects"]), (1, 1))
        self.assertEqual(self.store.list(f"versions/{_V1}"), [_T])
        self.assertEqual(self.store.list(f"versions/{_V2}"), [])


class _AzNotFound(Exception):
    status_code = 404


class _AzExists(Exception):
    status_code = 409


class _FakeAzure:
    """A ContainerClient as AzureStore uses it, on a dict."""

    def __init__(self):
        self.blobs = {}  # name -> (bytes, datetime)
        self.staged = {}  # (name, block) -> bytes
        self.clock = time.time() - 7200

    def _now(self):
        import datetime

        return datetime.datetime.fromtimestamp(self.clock, tz=datetime.timezone.utc)

    def get_blob_client(self, name):
        return _FakeAzureBlob(self, name)

    def delete_blob(self, name):
        if name not in self.blobs:
            raise _AzNotFound(name)
        del self.blobs[name]

    def walk_blobs(self, name_starts_with, delimiter):
        seen = set()
        for name in sorted(self.blobs):
            if not name.startswith(name_starts_with):
                continue
            rest = name[len(name_starts_with) :]
            if delimiter in rest:
                folder = name_starts_with + rest.split(delimiter)[0] + delimiter
                if folder not in seen:
                    seen.add(folder)
                    yield types.SimpleNamespace(name=folder)
            else:
                yield types.SimpleNamespace(name=name)


class _FakeAzureBlob:
    def __init__(self, container, name):
        self.c, self.name = container, name

    def get_blob_properties(self):
        if self.name not in self.c.blobs:
            raise _AzNotFound(self.name)
        data, when = self.c.blobs[self.name]
        return types.SimpleNamespace(size=len(data), last_modified=when)

    def download_blob(self):
        if self.name not in self.c.blobs:
            raise _AzNotFound(self.name)
        data = self.c.blobs[self.name][0]
        return types.SimpleNamespace(
            size=len(data),
            readall=lambda: data,
            chunks=lambda: iter([data[i : i + 7] for i in range(0, len(data), 7)]),
        )

    def upload_blob(self, data, overwrite):
        if not overwrite and self.name in self.c.blobs:
            raise _AzExists(self.name)
        self.c.blobs[self.name] = (bytes(data), self.c._now())

    def stage_block(self, block, data):
        self.c.staged[(self.name, block)] = bytes(data)

    def commit_block_list(self, blocks, match_condition=None):
        if match_condition is not None and self.name in self.c.blobs:
            raise _AzExists(self.name)
        data = b"".join(self.c.staged.pop((self.name, b)) for b in blocks)
        self.c.blobs[self.name] = (data, self.c._now())


class _FakeRedis:
    """The Redis calls RedisStore makes, on dicts (expiry recorded, not run)."""

    def __init__(self):
        self.values, self.sets, self.ttl = {}, {}, {}

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value, nx=False, ex=None, get=False):
        if nx and key in self.values:
            return None
        old = self.values.get(key)
        self.values[key] = value if isinstance(value, bytes) else str(value).encode()
        self.ttl.pop(key, None)
        if ex is not None:
            self.ttl[key] = ex
        return old if get else True

    def getdel(self, key):
        self.ttl.pop(key, None)
        return self.values.pop(key, None)

    def expire(self, key, seconds):
        if key in self.values:
            self.ttl[key] = seconds

    def persist(self, key):
        return int(self.ttl.pop(key, None) is not None)

    def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)
            self.ttl.pop(key, None)

    def exists(self, key):
        return int(key in self.values)

    def sadd(self, key, member):
        self.sets.setdefault(key, set()).add(member.encode())

    def srem(self, key, member):
        self.sets.get(key, set()).discard(member.encode())

    def smembers(self, key):
        return set(self.sets.get(key, set()))

    def eval(self, script, numkeys, *args):
        keys = args[:numkeys]
        argv = args[numkeys:]
        head_key, chunk_keys = keys[0], keys[1:]
        head_val, exclusive = argv[0], argv[1] == "1"
        if any(k not in self.values for k in chunk_keys):
            self.delete(*chunk_keys)
            return [b"missing"]
        if exclusive and head_key in self.values:
            existing = self.values[head_key]
            self.delete(*chunk_keys)
            return [b"taken", existing]
        replaced = self.values.get(head_key)
        for k in chunk_keys:
            self.ttl.pop(k, None)
        self.set(head_key, head_val)
        return [b"ok", replaced]


class _ObjectStoreCases:
    """What every object store must do, on the store ``self.store`` of a test."""

    def test_an_object_is_there_whole_or_not_at_all(self):
        self.assertIsNone(self.store.read("a/b", limit=10))
        self.assertTrue(self.store.write("a/b", b"hello"))
        self.assertEqual(self.store.read("a/b", limit=10), b"hello")
        self.assertEqual(self.store.size("a/b"), 5)
        with self.assertRaises(ValueError):
            self.store.read("a/b", limit=4)
        self.assertTrue(self.store.write("c/1", b"first", exclusive=True))
        self.assertFalse(self.store.write("c/1", b"second", exclusive=True))
        self.assertEqual(self.store.read("c/1", limit=10), b"first")

    def test_a_large_object_goes_in_pieces_and_reads_back(self):
        data = bytes(range(50))
        with self._small_pieces():
            self.assertTrue(self.store.write_stream("o", [data[:7], data[7:]]))
            self.assertFalse(self.store.write_stream("o", [data], exclusive=True))
        self.assertEqual(
            b"".join(bytes(v) for v in self.store.read_into("o", 50)), data
        )
        with self.assertRaises(RuntimeError):
            list(self.store.read_into("o", 49))

    def test_listing_reuse_and_deletion(self):
        for key in ("a/x", "a/y", "a/b/z"):
            self.store.write(key, b"")
        self.assertEqual(self.store.list("a"), ["x", "y"])
        self.assertEqual(self.store.list("a", directories=True), ["b"])
        self.assertGreater(self.store.age("a/x"), -1)
        self._now()  # the store's clock reaches the present
        self.store.touch("a/x")
        self.assertLess(self.store.age("a/x"), 60)
        self.assertEqual(self.store.list("a"), ["x", "y"])
        self.store.delete("a/x")
        self.assertIsNone(self.store.size("a/x"))
        self.assertEqual(self.store.list("a"), ["y"])

    def test_a_snapshot_round_trip(self):
        storages = _storages()
        metas = _manifest(storages, {}).storages
        source = StoreTransport(self.store).publish(
            storages=dict(storages), storages_meta=metas
        )
        write_manifest(self.store, _T, _manifest(storages, source))
        commit_version(self.store, _G, _V1, 1)
        commit = committed(self.store, _G)
        out = StoreTransport(self.store, threads=2).fetch(
            manifest=read_manifest(self.store, commit, _T), device=_CPU
        )
        for name, expected in storages.items():
            self.assertTrue(torch.equal(out[name], expected), name)


try:
    import azure.core  # noqa: F401

    _HAS_AZURE = True
except ImportError:
    _HAS_AZURE = False


@unittest.skipUnless(_HAS_AZURE, "azure-core is not installed")
class TestAzureStore(_ObjectStoreCases, CustomTestCase):
    """#50943 A4 on Azure Blob, with a stand-in container client."""

    def setUp(self):
        from azure.core import exceptions as az

        self.az = _FakeAzure()
        for patcher in (
            mock.patch.object(az, "ResourceNotFoundError", _AzNotFound),
            mock.patch.object(az, "ResourceExistsError", _AzExists),
            mock.patch.object(store_backends, "_azure_container", lambda a, c: self.az),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.store = store_mod.open_store("az://account/container/snap/policy0")

    def _small_pieces(self):
        return mock.patch.object(store_backends, "_AZURE_BLOCK_BYTES", 16)

    def _now(self):
        self.az.clock = time.time()

    def test_a_location_names_an_account_a_container_and_a_prefix(self):
        self.assertIsInstance(self.store, store_mod.AzureStore)
        self.assertEqual(self.store.root, "az://account/container/snap/policy0")
        https = store_mod.open_store(
            "https://account.blob.core.windows.net/container/snap"
        )
        self.assertIsInstance(https, store_mod.AzureStore)
        with self.assertRaises(ValueError):
            store_mod.AzureStore("az://account", client=self.az)


class TestRedisStore(_ObjectStoreCases, CustomTestCase):
    """#50943 A4 on Redis, with a stand-in client."""

    def setUp(self):
        self.r = _FakeRedis()
        self.store = store_mod.RedisStore(
            "redis://cache:6379/2/snap/policy0", client=self.r
        )

    def _small_pieces(self):
        return mock.patch.object(store_backends, "_REDIS_CHUNK_BYTES", 16)

    def _now(self):
        pass  # the stand-in Redis keeps no clock: the store writes the time

    def test_chunks_outlive_their_write(self):
        self.assertEqual(self.store.root, "redis://cache:6379/2/snap/policy0")
        with self._small_pieces():
            self.store.write("o", bytes(40))
        self.assertEqual(
            self.r.ttl, {}
        )  # persisted once the object's key points at them
        self.assertEqual(
            sum(1 for k in self.r.values if k.startswith("snap/policy0/o#")), 3
        )


class TestObjectStoreFailures(CustomTestCase):
    """What the object stores do when a request is cut short, answered twice,
    raced, or names credentials (#50943 A4)."""

    def test_an_s3_read_cut_short_is_not_the_object(self):
        # A commit hashes what it reads: five of 36 bytes must not pass.
        s3 = _FakeS3()
        store = store_mod.S3Store("s3://bucket/p", client=s3)
        store.write("m", bytes(36))
        real = s3.get_object

        def short(**kwargs):
            got = real(**kwargs)
            got["Body"] = _Body(bytes(5))
            return got

        s3.get_object = short
        with self.assertRaisesRegex(RuntimeError, "5 of its 36 bytes"):
            store.read("m", limit=100)

    def test_a_redis_commit_whose_answer_was_lost_is_this_writers(self):
        r = _FakeRedis()
        store = store_mod.RedisStore("redis://cache:6379/0/p", client=r)
        real = r.set
        calls = []

        def answer_lost_once(key, value, nx=False, ex=None, get=False):
            done = real(key, value, nx=nx, ex=ex, get=get)
            if nx and not calls:
                calls.append(key)
                return real(key, value, nx=nx, ex=ex, get=get)  # the retry: nil
            return done

        r.set = answer_lost_once
        self.assertTrue(store.write("groups/g/commits/00000001", b"x", exclusive=True))
        self.assertEqual(store.read("groups/g/commits/00000001", limit=10), b"x")
        self.assertEqual(store.list("groups/g/commits"), ["00000001"])

    def test_a_redis_object_replaced_under_a_reader_stays_for_it(self):
        r = _FakeRedis()
        store = store_mod.RedisStore("redis://cache:6379/0/p", client=r)
        with mock.patch.object(store_backends, "_REDIS_CHUNK_BYTES", 4):
            store.write("o", b"abcdefgh")
            reading = store.read_into("o", 8)
            first = bytes(next(reading))
            store.write("o", b"abcdefgh")  # another publisher, the same bytes
            rest = b"".join(bytes(v) for v in reading)
        self.assertEqual(first + rest, b"abcdefgh")
        retired = [
            k for k, ttl in r.ttl.items() if ttl == store_backends._REDIS_RETIRED_TTL_S
        ]
        self.assertEqual(len(retired), 2)  # the replaced chunks expire, later

    def test_a_redis_store_above_a_policy_lists_it(self):
        # Garbage collection opens the root; the loader opened its policy.
        r = _FakeRedis()
        store_mod.RedisStore("redis://cache:6379/0/root/policy0", client=r).write(
            "objects/x", b"1"
        )
        root = store_mod.RedisStore("redis://cache:6379/0/root", client=r)
        self.assertEqual(root.list("", directories=True), ["policy0"])

    def test_store_locations_carry_no_credentials(self):
        for location in (
            "redis://:secret@cache:6379/0/p",
            "rediss://cache:6380/0/p?ssl_cert_reqs=none",
            "https://acct.blob.core.windows.net/c/p?sv=2024&sig=secret",
            "s3://bucket/p?x=1",
        ):
            with self.assertRaises(ValueError) as caught:
                store_mod.open_store(location)
            self.assertNotIn("secret", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "not ftp://"):
            store_mod.open_store("ftp://bucket/prefix")
        with mock.patch.dict(
            os.environ, {"AWS_ENDPOINT_URL": "https://storage.googleapis.com"}
        ):
            with self.assertRaisesRegex(ValueError, "GCS"):
                store_mod.S3Store("s3://bucket/p", client=_FakeS3())

    def test_publishers_racing_on_one_object_both_succeed_on_its_bytes(self):
        # The second finds it written by the first: same name, same bytes.
        s3 = _FakeS3()
        store = store_mod.S3Store("s3://bucket/p", client=s3)
        tensor = torch.arange(100, dtype=torch.uint8)
        digest = _digest(tensor)
        real, lookups = store.size, []

        def cold_at_first(key):  # each publisher looked before the other wrote
            lookups.append(key)
            return None if len(lookups) % 2 else real(key)

        store.size = cold_at_first
        transport = StoreTransport(store)
        self.assertTrue(transport._write(tensor, digest))
        self.assertFalse(transport._write(tensor, digest))  # exclusive: taken
        self.assertEqual(real(object_key(digest)), 100)


class _GcsError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class _FakeGcsBlob:
    def __init__(self, bucket, name):
        self.b, self.name = bucket, name

    def _stored(self):
        return self.b.objects.get(self.name)

    @property
    def size(self):
        return len(self._stored()[0])

    @property
    def generation(self):
        return self._stored()[1]

    @property
    def updated(self):
        return self._stored()[2]

    def _put(self, data, if_generation_match):
        if if_generation_match == 0 and self.name in self.b.objects:
            raise _GcsError(412)
        self.b.generation += 1
        self.b.objects[self.name] = (bytes(data), self.b.generation, self.b._now())

    def upload_from_string(self, data, if_generation_match=None):
        self._put(data, if_generation_match)

    def open(self, mode, ignore_flush=False, if_generation_match=None):
        blob, out = self, bytearray()

        class Writer:
            def __enter__(self):
                return self

            def write(self, data):
                out.extend(data)

            def __exit__(self, kind, value, tb):
                if kind is None:  # finalized only on success
                    blob._put(out, if_generation_match)

        self.b.resumable += 1
        return Writer()

    def download_as_bytes(
        self, start=None, end=None, if_generation_match=None, checksum="auto"
    ):
        stored = self._stored()
        if stored is None:
            raise _GcsError(404)
        if if_generation_match is not None and if_generation_match != stored[1]:
            raise _GcsError(412)
        data = stored[0]
        return data if start is None else data[start : end + 1]

    def delete(self):
        if self.b.objects.pop(self.name, None) is None:
            raise _GcsError(404)


class _FakeGcsBucket:
    """A google.cloud.storage Bucket as GcsStore uses it, on a dict."""

    def __init__(self):
        self.objects = {}  # name -> (bytes, generation, datetime)
        self.generation, self.resumable = 0, 0
        self.clock = time.time() - 7200
        self.client = self

    def _now(self):
        import datetime

        return datetime.datetime.fromtimestamp(self.clock, tz=datetime.timezone.utc)

    def get_blob(self, name):
        return _FakeGcsBlob(self, name) if name in self.objects else None

    def blob(self, name, chunk_size=None):
        return _FakeGcsBlob(self, name)

    def list_blobs(self, bucket, prefix, delimiter):
        files, folders = [], set()
        for name in sorted(self.objects):
            if not name.startswith(prefix):
                continue
            rest = name[len(prefix) :]
            if delimiter in rest:
                folders.add(prefix + rest.split(delimiter)[0] + delimiter)
            else:
                files.append(types.SimpleNamespace(name=name))

        class Listing(list):
            prefixes = folders

        return Listing(files)


class TestGcsStore(_ObjectStoreCases, CustomTestCase):
    """#50943 A4 on Google Cloud Storage, with a stand-in bucket."""

    def setUp(self):
        self.gcs = _FakeGcsBucket()
        self.store = store_mod.GcsStore("gs://bucket/snap/policy0", bucket=self.gcs)

    def _small_pieces(self):
        return mock.patch.multiple(
            store_backends, _GCS_SINGLE_BYTES=16, _GCS_PART_BYTES=16
        )

    def _now(self):
        self.gcs.clock = time.time()

    def test_a_location_names_a_bucket_and_large_objects_are_resumable(self):
        self.assertEqual(self.store.root, "gs://bucket/snap/policy0")
        with mock.patch.object(store_backends, "_gcs_bucket", lambda name: self.gcs):
            self.assertIsInstance(
                store_mod.open_store("gs://bucket/x"), store_mod.GcsStore
            )
        with self._small_pieces():
            self.assertTrue(self.store.write("o", bytes(40), exclusive=True))
            self.assertFalse(self.store.write("o", bytes(40), exclusive=True))
        self.assertEqual(self.gcs.resumable, 2)  # each above the one-request size
        self.assertEqual(self.store.size("o"), 40)


class TestObjectStoreSafety(CustomTestCase):
    """A publication commits only over objects that are there; garbage
    collection removes nothing a live commit may name; credentials stay out of
    the record (#50943 A4)."""

    def test_a_refused_write_fails_the_publication(self):
        # A 412 for a policy, not another writer: the object is not there.
        s3 = _FakeS3()
        s3.put_object = lambda **kw: (_ for _ in ()).throw(_S3Error("412"))
        store = store_mod.S3Store("s3://bucket/p", client=s3)
        tensor = torch.arange(10, dtype=torch.uint8)
        with self.assertRaisesRegex(RuntimeError, "is not there"):
            StoreTransport(store)._write(tensor, _digest(tensor))

    def test_a_gcs_policy_refusal_is_not_a_taken_write(self):
        gcs = _FakeGcsBucket()
        store = store_mod.GcsStore("gs://bucket/p", bucket=gcs)
        _FakeGcsBlob.upload_from_string = lambda self, data, if_generation_match=None: (
            _ for _ in ()
        ).throw(_GcsError(412))
        try:
            with self.assertRaises(_GcsError):
                store.write("m", b"x", exclusive=True)
        finally:
            del _FakeGcsBlob.upload_from_string
            _FakeGcsBlob.upload_from_string = (
                lambda self, data, if_generation_match=None: self._put(
                    data, if_generation_match
                )
            )

    def test_a_gcs_read_propagates_generation_mismatch(self):
        # A pinned read that fails raises rather than masquerading as absent.
        gcs = _FakeGcsBucket()
        store = store_mod.GcsStore("gs://bucket/p", bucket=gcs)
        store.write("m", b"manifest")
        real = _FakeGcsBlob.download_as_bytes

        def rewritten(self, **kwargs):
            gcs.generation += 1
            data, _, when = gcs.objects[self.name]
            gcs.objects[self.name] = (data, gcs.generation, when)
            return real(self, **kwargs)

        with mock.patch.object(_FakeGcsBlob, "download_as_bytes", rewritten):
            with self.assertRaises(_GcsError):
                store.read("m", limit=100)

    def test_a_lost_redis_chunk_is_written_again(self):
        r = _FakeRedis()
        store = store_mod.RedisStore("redis://cache:6379/0/p", client=r)
        tensor = torch.arange(100, dtype=torch.uint8)
        digest = _digest(tensor)
        transport = StoreTransport(store)
        self.assertTrue(transport._write(tensor, digest))
        chunk = next(k for k in r.values if "#" in k and k.startswith("p/objects/"))
        del r.values[chunk]  # evicted under memory pressure
        self.assertTrue(transport._write(tensor, digest))
        self.assertEqual(
            bytes(b"".join(bytes(v) for v in store.read_into(object_key(digest), 100))),
            tensor.numpy().tobytes(),
        )

    def test_gc_keeps_what_a_live_commit_names_if_its_manifest_is_unreadable(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = directory.name
        store = FsStore(os.path.join(root, "0123456789abcdef"))
        storages = _storages()
        source = StoreTransport(store).publish(
            storages=dict(storages), storages_meta=_manifest(storages, {}).storages
        )
        write_manifest(store, _T, _manifest(storages, source))
        commit_version(store, _G, _V1, 1)
        os.unlink(os.path.join(store.root, "versions", _V1, _T))  # lost
        os.makedirs(os.path.join(root, "checkpoints"))  # not a policy's
        with open(os.path.join(root, "checkpoints", "model.bin"), "w") as f:
            f.write("x")
        removed = collect_garbage(root, grace_s=-1)
        self.assertEqual(removed["objects"], 0)
        self.assertEqual(len(store.list("objects/blake3", directories=True)), 2)
        self.assertTrue(os.path.exists(os.path.join(root, "checkpoints", "model.bin")))

    def test_s3_gc_aborts_only_its_own_unfinished_uploads(self):
        s3 = _FakeS3()
        s3.create_multipart_upload(Bucket="bucket", Key="root/p/checkpoints/my.bin")
        s3.create_multipart_upload(
            Bucket="bucket", Key="root/p/objects/blake3/aa/" + "a" * 64
        )
        s3.clock = time.time() + 3600
        store = store_mod.S3Store("s3://bucket/root/p", client=s3)
        self.assertEqual(store.reap_temporaries("", older_than_s=60, dry_run=False), 1)
        self.assertEqual(
            [key for _, key, _, _ in s3.uploads.values()], ["root/p/checkpoints/my.bin"]
        )

    def test_endpoints_must_be_the_locations(self):
        s3 = _FakeS3()
        s3.meta = types.SimpleNamespace(endpoint_url="https://storage.googleapis.com")
        with self.assertRaisesRegex(ValueError, "use gs://"):
            store_mod.S3Store("s3://bucket/p", client=s3)
        with mock.patch.dict(
            os.environ,
            {"AZURE_STORAGE_ENDPOINT": "https://accountone.blob.core.windows.net"},
        ):
            with self.assertRaisesRegex(ValueError, "another account"):
                store_backends._azure_endpoint("accounttwo")
            self.assertEqual(
                store_backends._azure_endpoint("accountone"),
                "https://accountone.blob.core.windows.net",
            )
        # Custom internal proxies are accepted without imposing public Blob DNS.
        with mock.patch.dict(
            os.environ,
            {"AZURE_STORAGE_ENDPOINT": "https://blob.internal.corp"},
        ):
            self.assertEqual(
                store_backends._azure_endpoint("accounttwo"),
                "https://blob.internal.corp",
            )

    def test_the_record_of_the_launch_hides_a_store_locations_credentials(self):
        from sglang.srt.server_args import (
            redact_secret_cli_args,
            redact_server_args_secrets,
        )

        redis = '{"store": "redis://:canary@cache:6379/0/p"}'
        sas = {"store": "https://acct.blob.core.windows.net/c/p?sv=1&sig=canary"}
        for value in (redis, sas):
            record = redact_server_args_secrets({"model_loader_extra_config": value})
            self.assertEqual(record["model_loader_extra_config"], "<redacted>")
            self.assertNotIn("canary", str(record))
        for argv in (
            ["--model-loader-extra-config", redis],
            [f"--model-loader-extra-config={redis}"],
            [f"--model-loader-extra-conf={redis}"],
        ):
            self.assertNotIn("canary", " ".join(redact_secret_cli_args(argv)))


if __name__ == "__main__":
    unittest.main()
