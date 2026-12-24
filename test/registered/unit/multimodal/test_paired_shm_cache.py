"""Behavioral invariants for the paired read-only /dev/shm multimodal feature cache."""

from __future__ import annotations

import dataclasses
import errno
import fcntl
import gc
import os
import pickle
import tempfile
import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import io_struct, mm_utils
from sglang.srt.managers.io_struct import RequestBatchWire, TokenizedEmbeddingReqInput
from sglang.srt.managers.mm_utils import (
    ShmPointerMMData,
    discard_shm_features,
    has_oneshot_shm_features,
    has_shm_features,
    unwrap_shm_features,
    wrap_shm_features,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.cache.preprocess_cache import (
    ADMIT_ALL,
    ADMIT_ON_REUSE,
    MultimodalPreprocessCache,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport import paired_shm_cache as psc
from sglang.srt.multimodal.transport.paired_shm_cache import (
    FIELD_FEATURE,
    CachedShmFeatureRef,
    ShmFeatureReceiverCache,
    ShmFeatureSenderCache,
    create_mm_shm_sender_cache,
    make_feature_cache_key,
    reclaim_stale_cached_shm,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@dataclasses.dataclass(frozen=True)
class _DummyArtifact:
    artifact_key: str
    feature: torch.Tensor


def _ident(tag: int) -> bytes:
    return tag.to_bytes(32, "big")


def _tensor(seed: int, shape: tuple[int, ...] = (64, 64), dtype=torch.float32):
    n = 1
    for d in shape:
        n *= d
    return (
        ((torch.arange(n, dtype=torch.int64) + seed) % 127)
        .to(dtype)
        .reshape(shape)
        .contiguous()
    )


def _shm_files(d: str) -> list[str]:
    return sorted(n for n in os.listdir(d) if n.startswith(psc._CACHE_SHM_PREFIX))


class TestPairedShmFeatureCache(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="sgl_paired_shm_test_")
        self.shm_dir = self._tmpdir.name
        self._senders: list[ShmFeatureSenderCache] = []
        self._receivers: list[ShmFeatureReceiverCache] = []
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for r in self._receivers:
            r.clear()
        for s in self._senders:
            s.shutdown()
        self._tmpdir.cleanup()

    @contextmanager
    def _statvfs(self, total: int = 64 << 20, avail: int = 64 << 20):
        st = SimpleNamespace(
            f_frsize=4096, f_blocks=total // 4096, f_bavail=avail // 4096
        )
        with patch.object(psc.os, "statvfs", return_value=st):
            yield

    def _sender(self, **kw) -> ShmFeatureSenderCache:
        kw.setdefault("max_budget_bytes", 8 << 20)
        kw.setdefault("admission", ADMIT_ON_REUSE)
        kw.setdefault("max_entries", 64)
        kw.setdefault("async_remove", False)
        with self._statvfs():
            s = ShmFeatureSenderCache(shm_dir=self.shm_dir, min_tensor_bytes=16, **kw)
        self._senders.append(s)
        return s

    def _receiver(self, **kw) -> ShmFeatureReceiverCache:
        kw.setdefault("max_bytes", 8 << 20)
        kw.setdefault("max_entries", 64)
        kw.setdefault("async_remove", False)
        r = ShmFeatureReceiverCache(shm_dir=self.shm_dir, **kw)
        self._receivers.append(r)
        return r

    @staticmethod
    def _key(tag: int, t: torch.Tensor) -> bytes:
        return make_feature_cache_key(_ident(tag), FIELD_FEATURE, t.shape, t.dtype)

    def _wrap(
        self,
        s: ShmFeatureSenderCache,
        tag: int,
        t: torch.Tensor,
        admit=True,
        leases=None,
    ):
        return s.try_wrap_tensor(
            cache_key=self._key(tag, t),
            tensor=t,
            precomputed_hash=tag,
            admit_new=admit,
            leases=[] if leases is None else leases,
        )

    @staticmethod
    def _release(leases: list) -> None:
        for lease in leases:
            lease.release()

    def _fake_shm(
        self, suffix: str, payload: bytes, pid: int | None = None, lock: bool = False
    ):
        tmp = os.path.join(self.shm_dir, f".{suffix}")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        if lock:
            fcntl.flock(fd, fcntl.LOCK_SH)
        os.write(fd, payload)
        ino = os.fstat(fd).st_ino
        if not lock:
            os.close(fd)
            fd = -1
        name = f"{psc._CACHE_SHM_PREFIX}{ino}_{pid or os.getpid()}_{suffix}"
        path = os.path.join(self.shm_dir, name)
        os.rename(tmp, path)
        return name, path, ino, fd

    def test_single_turn_zero_retention_and_multiturn_zero_copy_hits(self):
        """Unique single-turn images retain nothing; multi-turn images hit zero-copy across TP ranks."""
        s, tp0, tp1 = self._sender(), self._receiver(), self._receiver()
        with self._statvfs():
            for i in range(3):
                t, leases = _tensor(i, (32, 32), torch.bfloat16), []
                admit = s.begin_request([self._key(i + 1, t)])
                self.assertFalse(admit)
                self.assertIsNone(self._wrap(s, i + 1, t, admit, leases))
                self.assertEqual(leases, [])
            self.assertEqual(
                (_shm_files(self.shm_dir), s.stats()["promotions"]), ([], 0)
            )

            img1 = _tensor(0, (32, 32), torch.bfloat16)
            img4 = _tensor(40, (16, 48), torch.uint8)
            admit = s.begin_request([self._key(1, img1), self._key(4, img4)])
            self.assertTrue(admit)

            l2 = []
            r1 = self._wrap(s, 1, img1, admit, l2)
            r4 = self._wrap(s, 4, img4, admit, l2)
            self.assertIsInstance(r1, CachedShmFeatureRef)
            self.assertIsInstance(r4, CachedShmFeatureRef)
            self.assertEqual(len(_shm_files(self.shm_dir)), 2)

            v0_1, v1_1 = tp0.resolve(r1), tp1.resolve(r1)
            v0_4, v1_4 = tp0.resolve(r4), tp1.resolve(r4)
            self.assertTrue(torch.equal(v0_1, img1) and torch.equal(v1_1, img1))
            self.assertTrue(torch.equal(v0_4, img4) and torch.equal(v1_4, img4))
            self.assertFalse(v0_1.requires_grad)
            self._release(l2)

            self.assertTrue(s.begin_request([self._key(1, img1), self._key(4, img4)]))
            l3 = []
            r1_b = self._wrap(s, 1, img1, True, l3)
            r4_b = self._wrap(s, 4, img4, True, l3)
            self.assertEqual((r1_b.shm_name, r4_b.shm_name), (r1.shm_name, r4.shm_name))
            self.assertEqual(len(_shm_files(self.shm_dir)), 2)
            self.assertEqual(tp0.resolve(r1_b).data_ptr(), v0_1.data_ptr())
            self.assertEqual(tp1.resolve(r4_b).data_ptr(), v1_4.data_ptr())
            self.assertEqual((tp0.stats()["hits"], tp1.stats()["hits"]), (1, 1))
            self._release(l3)

    def test_multi_worker_isolation_and_independent_clear(self):
        """Two tokenizer workers sharing a scheduler receiver never collide on the same identity."""
        wa = self._sender(admission=ADMIT_ALL, tokenizer_worker_num=2)
        wb = self._sender(admission=ADMIT_ALL, tokenizer_worker_num=2)
        r = self._receiver()
        ta, tb, ta2 = _tensor(1, (32, 32)), _tensor(2, (32, 32)), _tensor(3, (32, 32))
        with self._statvfs():
            l1, l2 = [], []
            ra, rb = (
                self._wrap(wa, 99, ta, leases=l1),
                self._wrap(wb, 99, tb, leases=l1),
            )
            self.assertNotEqual(ra.sender_id, rb.sender_id)
            self.assertTrue(torch.equal(r.resolve(ra), ta))
            self.assertTrue(torch.equal(r.resolve(rb), tb))
            self._release(l1)

            wa.clear(drain=True)
            ra2 = self._wrap(wa, 100, ta2, leases=l2)
            self.assertTrue(torch.equal(r.resolve(ra2), ta2))
            self.assertEqual((r.stats()["pruned"], r.stats()["entries"]), (1, 2))
            self.assertTrue(
                torch.equal(r.resolve(self._wrap(wb, 99, tb, leases=l2)), tb)
            )
            self.assertEqual(r.stats()["hits"], 1)
            self._release(l2)

    def test_in_flight_pin_enforces_hard_cap_and_lockstep_eviction(self):
        """Pinned entries resist eviction so max_budget_bytes is never exceeded; live views survive."""
        t1, t2, t3 = _tensor(1), _tensor(2), _tensor(3)
        nb = t1.nbytes
        s = self._sender(max_budget_bytes=2 * nb, admission=ADMIT_ALL)
        r = self._receiver(max_bytes=4 * nb)
        with self._statvfs():
            l1, l2, l3 = [], [], []
            r1 = self._wrap(s, 1, t1, leases=l1)
            r2 = self._wrap(s, 2, t2, leases=l2)
            v1 = r.resolve(r1)
            self.assertTrue(torch.equal(r.resolve(r2), t2))

            self.assertIsNone(self._wrap(s, 3, t3, leases=l3))
            self.assertEqual(
                (s.stats()["live_bytes"], s.stats()["skips_over_budget"]), (2 * nb, 1)
            )

            l1[0].release()
            r3 = self._wrap(s, 3, t3, leases=l3)
            self.assertIsInstance(r3, CachedShmFeatureRef)
            self.assertFalse(os.path.exists(os.path.join(self.shm_dir, r1.shm_name)))
            self.assertTrue(torch.equal(r.resolve(r3), t3))
            self.assertEqual((r.stats()["entries"], r.stats()["pruned"]), (2, 1))
            gc.collect()
            self.assertTrue(torch.equal(v1, t1))
            self._release(l2 + l3)

    def test_preprocess_cache_swap_and_demotion_avoid_double_storage(self):
        """Promotion swaps preprocess-cache heap tensors to SHM; eviction demotes them back."""
        t1, t2 = _tensor(11), _tensor(22)
        pc = MultimodalPreprocessCache(
            max_size_bytes=4 * t1.nbytes, admission=ADMIT_ALL
        )
        pc.put("a1", _DummyArtifact("a1", t1))
        pc.put("a2", _DummyArtifact("a2", t2))
        s = self._sender(
            max_budget_bytes=t1.nbytes, admission=ADMIT_ALL, preprocess_cache=pc
        )
        with self._statvfs():
            l1, l2 = [], []
            r1 = self._wrap(s, 11, t1, leases=l1)
            self.assertIsNotNone(r1)
            swapped = pc.get("a1").feature
            self.assertIsNot(swapped, t1)
            self.assertTrue(torch.equal(swapped, t1))
            l1[0].release()

            self.assertIsNotNone(self._wrap(s, 22, t2, leases=l2))
            self.assertFalse(os.path.exists(os.path.join(self.shm_dir, r1.shm_name)))
            demoted = pc.get("a1").feature
            self.assertIsNot(demoted, swapped)
            self.assertTrue(torch.equal(demoted, t1))
            demoted[0, 0] = -99.0
            self.assertEqual(float(demoted[0, 0]), -99.0)
            l2[0].release()

    def test_clear_defers_unlink_for_in_flight_entries_and_heals_flush(self):
        """clear() keeps in-flight segments alive until leases release, healing receiver flush."""
        s, r, t = (
            self._sender(admission=ADMIT_ALL),
            self._receiver(),
            _tensor(5, (32, 32)),
        )
        with self._statvfs():
            leases = []
            ref = self._wrap(s, 5, t, leases=leases)
            p = os.path.join(self.shm_dir, ref.shm_name)
            r.clear()
            s.clear(drain=True)
            self.assertTrue(os.path.exists(p))
            self.assertEqual(s.stats()["deferred_unlink"], 1)
            self.assertTrue(torch.equal(r.resolve(ref), t))
            leases[0].release()
            self.assertFalse(os.path.exists(p))
            self.assertEqual(
                (s.stats()["deferred_unlink"], s.stats()["live_bytes"]), (0, 0)
            )

    def test_flock_crash_reclaim_works_across_pid_namespaces(self):
        """Reclaim uses flock(LOCK_EX|LOCK_NB), not the PID in the filename."""
        _, dead_path, _, _ = self._fake_shm("dead0001", b"x" * 128)
        _, live_path, _, live_fd = self._fake_shm(
            "live0001", b"y" * 256, pid=999999, lock=True
        )
        try:
            self.assertEqual(reclaim_stale_cached_shm(self.shm_dir), (1, 128))
            self.assertFalse(os.path.exists(dead_path))
            self.assertTrue(os.path.exists(live_path))
        finally:
            os.close(live_fd)
        self.assertEqual(reclaim_stale_cached_shm(self.shm_dir), (1, 256))
        self.assertFalse(os.path.exists(live_path))

    def test_wire_roundtrip_wrap_unwrap_and_discard_safety(self):
        """CachedShmFeatureRef round-trips across msgpack and pickle IPC; discard never unlinks it."""
        s, r = self._sender(admission=ADMIT_ALL), self._receiver()
        ct, one_t = (
            _tensor(7, (32, 32), torch.bfloat16),
            _tensor(8, (16, 16), torch.float32),
        )

        def make_req(with_oneshot: bool):
            item = MultimodalDataItem(modality=Modality.IMAGE, feature=ct)
            item.set_identity(_ident(7))
            items = [item] + (
                [MultimodalDataItem(modality=Modality.IMAGE, feature=one_t)]
                if with_oneshot
                else []
            )
            return TokenizedEmbeddingReqInput(
                rid="r1",
                input_text="",
                input_ids=array("q", [1]),
                mm_inputs=MultimodalProcessorOutput(mm_items=items),
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=1),
                time_stats=APIServerReqTimeStats(),
            )

        with (
            patch.object(mm_utils, "_get_is_default_transport", return_value=False),
            patch.object(
                mm_utils,
                "get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=False),
            ),
            patch.object(mm_utils, "get_mm_shm_receiver_cache", return_value=r),
            self._statvfs(),
        ):
            req, leases = make_req(False), []
            wrap_shm_features(req, shm_cache_sender=s, shm_cache_leases=leases)
            self.assertTrue(
                has_shm_features([req]) and not has_oneshot_shm_features([req])
            )
            ref = req.mm_inputs.mm_items[0].feature
            self.assertIsInstance(ref, CachedShmFeatureRef)

            with patch.object(io_struct, "_USE_PICKLE_IPC", False):
                req.wrap_pickle_fields()
                dec = RequestBatchWire.loads(RequestBatchWire.dumps([req]))[0]
                dec.unwrap_pickle_fields()
            self.assertIsInstance(
                dec.mm_inputs.mm_items[0].feature, CachedShmFeatureRef
            )
            unwrap_shm_features(dec)
            self.assertTrue(torch.equal(dec.mm_inputs.mm_items[0].feature, ct))
            self._release(leases)

            mixed, ml = make_req(True), []
            wrap_shm_features(mixed, shm_cache_sender=s, shm_cache_leases=ml)
            self.assertTrue(has_oneshot_shm_features([mixed]))
            self.assertIsInstance(mixed.mm_inputs.mm_items[1].feature, ShmPointerMMData)
            discard_shm_features(pickle.loads(pickle.dumps(mixed)))
            self.assertTrue(os.path.exists(os.path.join(self.shm_dir, ref.shm_name)))
            self._release(ml)

    def test_receiver_rejects_malformed_traversal_symlink_and_truncated_refs(self):
        """Receiver refuses path traversal, symlinks, inode mismatch, and truncated files."""
        r, pfx = self._receiver(), psc._CACHE_SHM_PREFIX
        kw = dict(
            sender_id="s1",
            cache_key=b"k1",
            shape=(4, 4),
            dtype=torch.float32,
            precomputed_hash=None,
            entry_seq=1,
            min_live_seq=1,
        )
        for bad in ("../etc/passwd", f"{pfx}1_2_a/b", "sgl_shm_mm_1_2"):
            with self.assertRaises(ValueError):
                r.resolve(CachedShmFeatureRef(shm_name=bad, **kw))

        tname, tpath, ino, _ = self._fake_shm("abcd1234", b"short")
        with self.assertRaises(RuntimeError):
            r.resolve(CachedShmFeatureRef(shm_name=tname, **kw))

        bad_ino = f"{pfx}{ino + 1}_{os.getpid()}_abcd1234"
        os.link(tpath, os.path.join(self.shm_dir, bad_ino))
        with self.assertRaises(RuntimeError):
            r.resolve(CachedShmFeatureRef(shm_name=bad_ino, **kw))

        sym = f"{pfx}{ino}_{os.getpid()}_sym00001"
        os.symlink(tpath, os.path.join(self.shm_dir, sym))
        with self.assertRaises(OSError):
            r.resolve(CachedShmFeatureRef(shm_name=sym, **kw))

    def test_transient_vs_permanent_errno_and_non_colocated_bypass(self):
        """Transient ENOSPC retries; permanent EPERM disables; non-colocated modes bypass."""
        s, t = self._sender(admission=ADMIT_ALL), _tensor(1, (32, 32))
        with (
            patch.object(psc.os, "statvfs", side_effect=OSError(errno.ENOSPC, "full")),
            patch.object(psc.time, "monotonic", return_value=100.0),
        ):
            s._statvfs._total_bytes = None
            self.assertIsNone(self._wrap(s, 1, t))
            self.assertTrue(s.enabled)

        leases = []
        with self._statvfs(), patch.object(psc.time, "monotonic", return_value=131.0):
            self.assertIsInstance(
                self._wrap(s, 1, t, leases=leases), CachedShmFeatureRef
            )
        leases[0].release()

        sp = self._sender(admission=ADMIT_ALL)
        with (
            self._statvfs(),
            patch.object(
                sp, "_create_segment", side_effect=OSError(errno.EPERM, "denied")
            ),
        ):
            self.assertIsNone(self._wrap(sp, 1, t))
            self.assertFalse(sp.enabled)

        on = MultimodalPreprocessCache(max_size_bytes=8 << 20)
        self.assertIsNone(
            create_mm_shm_sender_cache(preprocess_cache=MultimodalPreprocessCache(0))
        )
        for mode, enc in (("default", False), ("cuda_ipc", True)):
            with (
                patch.object(psc.sys, "platform", "linux"),
                patch.object(psc, "determine_tensor_transport_mode", return_value=mode),
                patch.object(
                    psc,
                    "get_serving",
                    return_value=SimpleNamespace(
                        skip_tokenizer_init=False, tokenizer_worker_num=1
                    ),
                ),
                patch.object(
                    psc,
                    "get_disagg",
                    return_value=SimpleNamespace(encoder_only=enc, language_only=False),
                ),
            ):
                self.assertIsNone(create_mm_shm_sender_cache(preprocess_cache=on))

    def test_async_remover_thread_limit_fallback_and_full_cache_churn(self):
        """Thread.start failure falls back inline; full-cache async churn promotes cleanly under cap."""
        t1, t2 = _tensor(101), _tensor(102)
        sfb = self._sender(
            max_budget_bytes=t1.nbytes, admission=ADMIT_ALL, async_remove=True
        )
        with (
            self._statvfs(),
            patch.object(
                psc.threading.Thread, "start", side_effect=RuntimeError("no thread")
            ),
        ):
            l1, l2 = [], []
            ra = self._wrap(sfb, 101, t1, leases=l1)
            pa = os.path.join(self.shm_dir, ra.shm_name)
            l1[0].release()
            self.assertIsInstance(
                self._wrap(sfb, 102, t2, leases=l2), CachedShmFeatureRef
            )
            self.assertFalse(os.path.exists(pa))
            self.assertEqual(sfb.stats()["pending_removal_bytes"], 0)
            l2[0].release()

        cap = 6
        sc = self._sender(
            max_budget_bytes=cap * t1.nbytes, admission=ADMIT_ALL, async_remove=True
        )
        with self._statvfs():
            for i in range(12):
                leases = []
                self.assertIsInstance(
                    self._wrap(sc, 200 + i, _tensor(200 + i), leases=leases),
                    CachedShmFeatureRef,
                )
                st = sc.stats()
                self.assertLessEqual(
                    st["live_bytes"]
                    + st["reserved_bytes"]
                    + st["pending_removal_bytes"],
                    cap * t1.nbytes,
                )
                leases[0].release()
                sc._remover.drain()
            self.assertEqual(
                (sc.stats()["promotions"], sc.stats()["skips_over_budget"]), (12, 0)
            )

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
    def test_real_dev_shm_roundtrip_and_cleanup(self):
        """Real /dev/shm promotion, receiver mmap, and shutdown leave zero files behind."""
        s = ShmFeatureSenderCache(
            max_budget_bytes=4 << 20,
            admission=ADMIT_ALL,
            shm_dir="/dev/shm",
            min_tensor_bytes=16,
            async_remove=True,
            run_startup_reclaim=False,
        )
        r = ShmFeatureReceiverCache(
            max_bytes=4 << 20, shm_dir="/dev/shm", async_remove=True
        )
        self._senders.append(s)
        self._receivers.append(r)

        t, leases = _tensor(77, (64, 64), torch.bfloat16), []
        ref = self._wrap(s, 77, t, leases=leases)
        p = os.path.join("/dev/shm", ref.shm_name)
        self.assertTrue(os.path.exists(p))
        self.assertTrue(torch.equal(r.resolve(ref), t))
        leases[0].release()
        r.clear()
        s.shutdown()
        self.assertFalse(os.path.exists(p))


if __name__ == "__main__":
    unittest.main()
