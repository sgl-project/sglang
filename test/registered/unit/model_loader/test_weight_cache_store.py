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
                digest=_digest(t) if digests else None,
            )
            for name, t in storages.items()
        },
        load_diff=b"",
        policy_digest=b"",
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
        source = StoreTransport(store).publish(storages=dict(storages), metas=metas)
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
        source = transport.publish(storages=dict(storages), metas=metas)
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


if __name__ == "__main__":
    unittest.main()


