"""Behavioral invariants for the paired read-only /dev/shm multimodal feature cache."""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import fcntl
import gc
import os
import pickle
import socket
import sys
import tempfile
import time
import unittest
import weakref
from array import array
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.managers import io_struct, mm_utils
from sglang.srt.managers.io_struct import (
    MMInputsProcessError,
    RequestBatchWire,
    TokenizedEmbeddingReqInput,
)
from sglang.srt.managers.mm_utils import (
    ShmPointerMMData,
    discard_shm_features,
    has_oneshot_shm_features,
    has_shm_features,
    unwrap_shm_features,
    wrap_shm_features,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.managers.scheduler_components import request_receiver as rr_mod
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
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
from sglang.srt.multimodal.transport.shm_writer import (
    ShmBudgetRejectedError,
    ShmFeatureWriter,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@dataclasses.dataclass(frozen=True)
class _DummyArtifact:
    artifact_key: str
    feature: torch.Tensor

    def cache_size_items(self):
        return (self.feature,)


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
    return sorted(
        n
        for n in os.listdir(d)
        if n.startswith((psc._CACHE_SHM_PREFIX, psc._TEMP_SHM_PREFIX))
    )


def _make_item(tensor: torch.Tensor, tag: int | None = None) -> MultimodalDataItem:
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=tensor)
    if tag is not None:
        item.set_identity(_ident(tag))
    return item


def _make_req(items: list[MultimodalDataItem], rid: str = "r1"):
    return TokenizedEmbeddingReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1]),
        mm_inputs=MultimodalProcessorOutput(mm_items=items),
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        time_stats=APIServerReqTimeStats(),
    )


def _gloo_finalize_worker(
    rank: int,
    port: int,
    shm_dirs,
    batches_bytes,
    expected_bytes,
    ready_q,
    release_ev,
    out_q,
):
    """Run real 2-rank Gloo _finalize_shm_features checks with a delayed rank 1."""
    dist.init_process_group("gloo", f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        group = dist.new_group(ranks=[0, 1], backend="gloo")
        receiver = ShmFeatureReceiverCache(
            max_bytes=8 << 20, shm_dir=shm_dirs[rank], async_remove=False
        )
        req_recv = SchedulerRequestReceiver(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            model_config=SimpleNamespace(is_multimodal=True),
            max_recv_per_poll=-1,
            request_retirer=None,
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )
        expected = pickle.loads(expected_bytes)
        parallel = SimpleNamespace(
            attn_dp_enabled=False, tp_size=2, tp_group=SimpleNamespace(cpu_group=group)
        )
        barrier_calls, real_barrier = [0], rr_mod.barrier

        def counting_barrier(*args, **kwargs):
            barrier_calls[0] += 1
            return real_barrier(*args, **kwargs)

        with (
            patch.object(mm_utils, "_get_is_default_transport", return_value=False),
            patch.object(
                mm_utils,
                "get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=False),
            ),
            patch.object(mm_utils, "get_mm_shm_receiver_cache", return_value=receiver),
            patch.object(rr_mod, "get_parallel", return_value=parallel),
            patch.object(rr_mod, "barrier", side_effect=counting_barrier),
        ):
            # 1. cached-only batch skips barrier; delayed rank 1 still opens pinned file
            b_cached = pickle.loads(batches_bytes[0])
            if rank == 1:
                time.sleep(0.05)
            req_recv._finalize_shm_features(b_cached)
            b1 = barrier_calls[0]
            ok1 = torch.equal(b_cached[0].mm_inputs.mm_items[0].feature, expected[0])
            ready_q.put(rank)
            release_ev.wait(timeout=10.0)

            # 2. mixed batch (cached + one-shot) keeps pre-unlink barrier for delayed rank 1
            b_mix = pickle.loads(batches_bytes[1])
            if rank == 1:
                time.sleep(0.05)
            req_recv._finalize_shm_features(b_mix)
            b2 = barrier_calls[0] - b1
            ok2 = torch.equal(
                b_mix[0].mm_inputs.mm_items[0].feature, expected[0]
            ) and torch.equal(b_mix[1].mm_inputs.mm_items[0].feature, expected[1])

            # 3. rank-1-only open failure rejects bad request on both ranks via all_reduce
            b_fail = pickle.loads(batches_bytes[2])
            req_recv._finalize_shm_features(b_fail)
            ok3 = torch.equal(
                b_fail[0].mm_inputs.mm_items[0].feature, expected[0]
            ) and isinstance(b_fail[1].mm_inputs, MMInputsProcessError)

            receiver.clear()
            out_q.put((rank, b1, b2, ok1, ok2, ok3))
    finally:
        dist.destroy_process_group()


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

    @contextmanager
    def _mm_shm_env(self, receiver: ShmFeatureReceiverCache | None = None):
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(mm_utils, "_get_is_default_transport", return_value=False)
            )
            stack.enter_context(
                patch.object(
                    mm_utils,
                    "get_serving",
                    return_value=SimpleNamespace(skip_tokenizer_init=False),
                )
            )
            if receiver is not None:
                stack.enter_context(
                    patch.object(
                        mm_utils, "get_mm_shm_receiver_cache", return_value=receiver
                    )
                )
            stack.enter_context(self._statvfs())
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
        gen=None,
    ):
        return s.try_wrap_tensor(
            cache_key=self._key(tag, t),
            tensor=t,
            precomputed_hash=tag,
            admit_new=admit,
            leases=[] if leases is None else leases,
            expected_generation=gen,
        )

    @staticmethod
    def _release(leases: list) -> None:
        for lease in leases:
            lease.release()

    def _fake_shm(
        self,
        suffix: str,
        payload: bytes,
        *,
        pid: int | None = None,
        lock: bool = False,
        temp: bool = False,
    ):
        tmp = os.path.join(self.shm_dir, f".raw_{suffix}")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        if lock:
            fcntl.flock(fd, fcntl.LOCK_SH)
        os.write(fd, payload)
        ino = os.fstat(fd).st_ino
        if not lock:
            os.close(fd)
            fd = -1
        use_pid = pid or os.getpid()
        name = (
            f"{psc._TEMP_SHM_PREFIX}{use_pid}_{suffix}"
            if temp
            else f"{psc._CACHE_SHM_PREFIX}{ino}_{use_pid}_{suffix}"
        )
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

            img1, img4 = (
                _tensor(0, (32, 32), torch.bfloat16),
                _tensor(40, (16, 48), torch.uint8),
            )
            admit = s.begin_request([self._key(1, img1), self._key(4, img4)])
            self.assertTrue(admit)

            l2 = []
            r1, r4 = (
                self._wrap(s, 1, img1, admit, l2),
                self._wrap(s, 4, img4, admit, l2),
            )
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
            r1_b, r4_b = (
                self._wrap(s, 1, img1, True, l3),
                self._wrap(s, 4, img4, True, l3),
            )
            self.assertEqual((r1_b.shm_name, r4_b.shm_name), (r1.shm_name, r4.shm_name))
            self.assertEqual(len(_shm_files(self.shm_dir)), 2)
            self.assertEqual(tp0.resolve(r1_b).data_ptr(), v0_1.data_ptr())
            self.assertEqual(tp1.resolve(r4_b).data_ptr(), v1_4.data_ptr())
            self.assertEqual((tp0.stats()["hits"], tp1.stats()["hits"]), (1, 1))
            self._release(l3)

    def test_multi_sender_isolation_and_independent_clear(self):
        """Two distinct senders sharing a receiver never collide on identical item keys."""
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
            self.assertTrue(
                torch.equal(r.resolve(ra), ta) and torch.equal(r.resolve(rb), tb)
            )
            self._release(l1)

            wa.clear(drain=True)
            self.assertTrue(
                torch.equal(r.resolve(self._wrap(wa, 100, ta2, leases=l2)), ta2)
            )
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
        s, r = (
            self._sender(max_budget_bytes=2 * nb, admission=ADMIT_ALL),
            self._receiver(max_bytes=4 * nb),
        )
        with self._statvfs():
            l1, l2, l3 = [], [], []
            r1, r2 = self._wrap(s, 1, t1, leases=l1), self._wrap(s, 2, t2, leases=l2)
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

    def test_preprocess_cache_swap_rebind_on_hit_and_demotion(self):
        """Promotion swaps heap->SHM, hits rebind fresh heap copies after A/B/A eviction,
        and eviction demotes retained entries back to host heap."""
        t1, t2 = _tensor(11), _tensor(22)
        nb = t1.nbytes
        pc = MultimodalPreprocessCache(max_size_bytes=nb + nb // 2, admission=ADMIT_ALL)
        pc.put("a", _DummyArtifact("a", t1))
        s = self._sender(
            max_budget_bytes=nb + nb // 2, admission=ADMIT_ALL, preprocess_cache=pc
        )

        with self._statvfs():
            la, lb, la2 = [], [], []
            ref_a = self._wrap(s, 11, t1, leases=la)
            shm_view_a = pc.get("a").feature
            self.assertIsNot(shm_view_a, t1)

            pc.put("b", _DummyArtifact("b", t2))
            self.assertIsNone(pc.get("a"))
            self.assertIsNone(self._wrap(s, 22, t2, leases=lb))
            la[0].release()

            t1_fresh = _tensor(11)
            pc.put("a", _DummyArtifact("a", t1_fresh))
            ref_a_hit = self._wrap(s, 11, t1_fresh, leases=la2)
            self.assertEqual(ref_a_hit.shm_name, ref_a.shm_name)
            rebound = pc.get("a").feature
            self.assertIsNot(rebound, t1_fresh)
            self.assertEqual(rebound.data_ptr(), shm_view_a.data_ptr())
            la2[0].release()

        pc2 = MultimodalPreprocessCache(max_size_bytes=4 * nb, admission=ADMIT_ALL)
        pc2.put("a1", _DummyArtifact("a1", t1))
        pc2.put("a2", _DummyArtifact("a2", t2))
        s2 = self._sender(
            max_budget_bytes=nb, admission=ADMIT_ALL, preprocess_cache=pc2
        )
        with self._statvfs():
            l1, l2 = [], []
            r1 = self._wrap(s2, 11, t1, leases=l1)
            swapped = pc2.get("a1").feature
            l1[0].release()
            self.assertIsNotNone(self._wrap(s2, 22, t2, leases=l2))
            self.assertFalse(os.path.exists(os.path.join(self.shm_dir, r1.shm_name)))
            demoted = pc2.get("a1").feature
            self.assertIsNot(demoted, swapped)
            self.assertTrue(torch.equal(demoted, t1))
            demoted[0, 0] = -99.0
            self.assertEqual(float(demoted[0, 0]), -99.0)
            l2[0].release()

    def test_clear_defers_unlink_and_preflush_generation_bypasses_cache(self):
        """clear() keeps in-flight segments alive; pre-flush work routes to one-shot SHM under admit=all."""
        s, r, t = (
            self._sender(admission=ADMIT_ALL),
            self._receiver(),
            _tensor(5, (32, 32)),
        )
        with self._mm_shm_env():
            leases = []
            ref = self._wrap(s, 5, t, leases=leases)
            p = os.path.join(self.shm_dir, ref.shm_name)
            stale_gen = s.generation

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

            stale_req, stale_leases = (
                _make_req([_make_item(_tensor(6, (32, 32)), 6)], rid="stale"),
                [],
            )
            wrap_shm_features(
                stale_req,
                shm_cache_sender=s,
                shm_cache_leases=stale_leases,
                shm_cache_generation=stale_gen,
            )
            self.assertIsInstance(
                stale_req.mm_inputs.mm_items[0].feature, ShmPointerMMData
            )
            self.assertEqual(
                (stale_leases, s.stats()["entries"], _shm_files(self.shm_dir)),
                ([], 0, []),
            )
            discard_shm_features(stale_req)

            fresh_req, fresh_leases = (
                _make_req([_make_item(_tensor(6, (32, 32)), 6)], rid="fresh"),
                [],
            )
            wrap_shm_features(
                fresh_req,
                shm_cache_sender=s,
                shm_cache_leases=fresh_leases,
                shm_cache_generation=s.generation,
            )
            self.assertIsInstance(
                fresh_req.mm_inputs.mm_items[0].feature, CachedShmFeatureRef
            )
            self._release(fresh_leases)

    def test_flock_crash_reclaim_covers_published_and_hidden_temp_files(self):
        """Reclaim sweeps published segments and hidden fallback temp files by flock, not PID."""
        _, dead_pub, _, _ = self._fake_shm("dead0001", b"x" * 128)
        _, dead_tmp, _, _ = self._fake_shm("dead0002", b"t" * 64, temp=True)
        _, live_pub, _, live_pub_fd = self._fake_shm(
            "live0001", b"y" * 256, pid=999999, lock=True
        )
        _, live_tmp, _, live_tmp_fd = self._fake_shm(
            "live0002", b"z" * 32, pid=999999, lock=True, temp=True
        )
        try:
            self.assertEqual(reclaim_stale_cached_shm(self.shm_dir), (2, 192))
            self.assertFalse(os.path.exists(dead_pub) or os.path.exists(dead_tmp))
            self.assertTrue(os.path.exists(live_pub) and os.path.exists(live_tmp))
        finally:
            os.close(live_pub_fd)
            os.close(live_tmp_fd)
        self.assertEqual(reclaim_stale_cached_shm(self.shm_dir), (2, 288))
        self.assertFalse(os.path.exists(live_pub) or os.path.exists(live_tmp))

    def test_wire_roundtrip_wrap_unwrap_and_discard_safety(self):
        """CachedShmFeatureRef round-trips across msgpack and pickle IPC; discard never unlinks it."""
        s, r = self._sender(admission=ADMIT_ALL), self._receiver()
        ct, one_t = (
            _tensor(7, (32, 32), torch.bfloat16),
            _tensor(8, (16, 16), torch.float32),
        )

        with self._mm_shm_env(r):
            req, leases = _make_req([_make_item(ct, 7)]), []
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

            mixed, ml = _make_req([_make_item(ct, 7), _make_item(one_t)]), []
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

    def test_warm_cooldown_permanent_errno_and_factory_gates(self):
        """Warm probe/statvfs honor transient cooldown; permanent EPERM disables;
        multi-worker / non-colocated / EPD modes bypass factory."""
        s, t, now = self._sender(admission=ADMIT_ALL), _tensor(1, (32, 32)), [100.0]
        self.assertTrue(s._probe_ok)

        with patch.object(psc.time, "monotonic", side_effect=lambda: now[0]):
            with (
                self._statvfs(),
                patch.object(
                    s, "_create_segment", side_effect=OSError(errno.ENOSPC, "full")
                ) as mc,
            ):
                self.assertIsNone(self._wrap(s, 1, t))
                now[0] = 110.0
                self.assertIsNone(self._wrap(s, 1, t))
                self.assertEqual((mc.call_count, s.enabled), (1, True))

            leases, now[0] = [], 131.0
            with self._statvfs():
                self.assertIsInstance(
                    self._wrap(s, 1, t, leases=leases), CachedShmFeatureRef
                )
            leases[0].release()

            now[0] = 200.0
            with patch.object(
                psc.os, "statvfs", side_effect=OSError(errno.ENOSPC, "full")
            ) as msv:
                self.assertEqual(s._statvfs.total_and_available_bytes(), (0, 0))
                now[0] = 210.0
                self.assertEqual(s._statvfs.total_and_available_bytes(), (0, 0))
                self.assertEqual(msv.call_count, 1)
            now[0] = 231.0
            with self._statvfs():
                self.assertGreater(s._statvfs.total_and_available_bytes()[0], 0)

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
        for mode, enc, workers in (
            ("default", False, 1),
            ("cuda_ipc", True, 1),
            ("cuda_ipc", False, 2),
        ):
            with (
                patch.object(psc.sys, "platform", "linux"),
                patch.object(psc, "determine_tensor_transport_mode", return_value=mode),
                patch.object(
                    psc,
                    "get_serving",
                    return_value=SimpleNamespace(
                        skip_tokenizer_init=False, tokenizer_worker_num=workers
                    ),
                ),
                patch.object(
                    psc,
                    "get_disagg",
                    return_value=SimpleNamespace(encoder_only=enc, language_only=False),
                ),
            ):
                self.assertIsNone(create_mm_shm_sender_cache(preprocess_cache=on))

    def test_async_remover_idle_release_fallback_and_full_cache_churn(self):
        """Idle remover drops last evicted tensor without drain(); Thread.start falls back inline;
        full-cache async churn promotes cleanly under cap."""
        t1, t2 = _tensor(101), _tensor(102)

        pc = MultimodalPreprocessCache(
            max_size_bytes=4 * t1.nbytes, admission=ADMIT_ALL
        )
        pc.put("k1", _DummyArtifact("k1", t1))
        s_idle = self._sender(
            max_budget_bytes=t1.nbytes,
            admission=ADMIT_ALL,
            preprocess_cache=pc,
            async_remove=True,
        )
        with self._statvfs():
            l1, l2 = [], []
            r1 = self._wrap(s_idle, 101, t1, leases=l1)
            entry1 = s_idle._entries[self._key(101, t1)]
            tensor_wref, mapping_wref = (
                weakref.ref(entry1.tensor),
                weakref.ref(entry1.mapping),
            )
            del entry1
            l1[0].release()

            self._wrap(s_idle, 102, t2, leases=l2)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and (
                s_idle.stats()["pending_removal_bytes"] > 0
                or os.path.exists(os.path.join(self.shm_dir, r1.shm_name))
            ):
                time.sleep(0.005)
            time.sleep(0.02)
            gc.collect()
            self.assertIsNone(tensor_wref())
            self.assertIsNone(mapping_wref())
            self.assertTrue(s_idle._remover._thread.is_alive())
            self._release(l2)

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
            self._release(l2)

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

    @unittest.skipUnless(
        sys.platform == "linux" and dist.is_available() and os.path.isdir("/dev/shm"),
        "requires Linux Gloo and /dev/shm",
    )
    def test_two_process_gloo_finalize_shm_features_consensus_and_lifetime(self):
        """Two real Gloo ranks verify barrier skipping, mixed barrier sync, lease lifetime,
        and rank-local failure consensus through _finalize_shm_features."""
        s = self._sender(admission=ADMIT_ALL)
        t_ok, t_one, t_bad = (
            _tensor(31, (32, 32), torch.bfloat16),
            _tensor(32, (16, 16), torch.float32),
            _tensor(33, (32, 32), torch.bfloat16),
        )
        leases = []

        def wrap_one_req(t, tag, rid):
            req = _make_req([_make_item(t, tag)], rid=rid)
            wrap_shm_features(
                req,
                shm_cache_sender=s if tag is not None else None,
                shm_cache_leases=leases if tag is not None else None,
            )
            return req

        with self._mm_shm_env():
            req_cached = wrap_one_req(t_ok, 31, "cached")
            ok_ref = req_cached.mm_inputs.mm_items[0].feature
            self.assertIsInstance(ok_ref, CachedShmFeatureRef)
            batches = (
                pickle.dumps([req_cached]),
                pickle.dumps(
                    [wrap_one_req(t_ok, 31, "m-c"), wrap_one_req(t_one, None, "m-o")]
                ),
                pickle.dumps(
                    [wrap_one_req(t_ok, 31, "f-ok"), wrap_one_req(t_bad, 33, "f-bad")]
                ),
            )

        ok_path = os.path.join(self.shm_dir, ok_ref.shm_name)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(self.shm_dir)) as r1_dir:
            os.link(ok_path, os.path.join(r1_dir, ok_ref.shm_name))
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]

            ctx = mp.get_context("spawn")
            ready_q, out_q, release_ev = ctx.Queue(), ctx.Queue(), ctx.Event()
            expected = pickle.dumps((t_ok, t_one))
            procs = [
                ctx.Process(
                    target=_gloo_finalize_worker,
                    args=(
                        r,
                        port,
                        (self.shm_dir, r1_dir),
                        batches,
                        expected,
                        ready_q,
                        release_ev,
                        out_q,
                    ),
                )
                for r in (0, 1)
            ]
            for p in procs:
                p.start()
            try:
                self.assertEqual(
                    {ready_q.get(timeout=15), ready_q.get(timeout=15)}, {0, 1}
                )
                self.assertTrue(os.path.exists(ok_path))
                release_ev.set()
                results = sorted(out_q.get(timeout=15) for _ in (0, 1))
                for p in procs:
                    p.join(timeout=15)
                    self.assertEqual(p.exitcode, 0)
            finally:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=5)
                self._release(leases)

            for rank, b1, b2, ok1, ok2, ok3 in results:
                self.assertEqual((b1, b2), (0, 1), f"rank {rank} barrier counts")
                self.assertTrue(ok1 and ok2 and ok3, f"rank {rank} checks failed")
            self.assertTrue(os.path.exists(ok_path))
            s.clear(drain=True)
            self.assertFalse(os.path.exists(ok_path))

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
    def test_shm_feature_writer_budget_does_not_double_count_cached_segments(self):
        """ShmFeatureWriter charges ShmByteBudget only for one-shot writes, not cached RO refs."""
        s = self._sender(admission=ADMIT_ALL)
        ct, one_t = _tensor(51, (32, 32)), _tensor(52, (16, 16))

        async def run():
            writer = ShmFeatureWriter(budget_bytes=one_t.nbytes)

            async def call(w, items, rid, **kw):
                req, c_leases, pending = _make_req(items, rid=rid), [], []
                try:
                    lease = await w.write(
                        req,
                        pending_handles=pending,
                        shm_cache_sender=s,
                        shm_cache_leases=c_leases,
                        **kw,
                    )
                except BaseException:
                    self._release(c_leases)
                    raise
                return req, lease, c_leases, pending

            with self._mm_shm_env():
                # 1. Saturated budget: 100%-cached request still writes with 0 B charged.
                blocker = writer.budget.try_acquire(one_t.nbytes)
                req_c, lease_c, lc, pend = await call(writer, [_make_item(ct, 51)], "c")
                self.assertIsNone(lease_c)
                self.assertEqual((pend, writer.budget.held_bytes), ([], one_t.nbytes))
                self.assertIsInstance(
                    req_c.mm_inputs.mm_items[0].feature, CachedShmFeatureRef
                )
                self._release(lc)

                # 2. Rejected mixed request releases its cached leases cleanly.
                with self.assertRaises(ShmBudgetRejectedError):
                    await call(
                        writer,
                        [_make_item(ct, 51), _make_item(one_t)],
                        "rej",
                        max_queued=0,
                    )
                self.assertEqual(s._entries[self._key(51, ct)].in_flight_refs, 0)
                blocker.release()

                # 3. Mixed request charges only the uncached one-shot tensor.
                req_m, lease_m, lm, _ = await call(
                    writer, [_make_item(ct, 51), _make_item(one_t)], "mix"
                )
                self.assertEqual(
                    (lease_m.nbytes, writer.budget.held_bytes),
                    (one_t.nbytes, one_t.nbytes),
                )
                self.assertIsInstance(
                    req_m.mm_inputs.mm_items[0].feature, CachedShmFeatureRef
                )
                self.assertIsInstance(
                    req_m.mm_inputs.mm_items[1].feature, ShmPointerMMData
                )
                discard_shm_features(req_m)
                lease_m.release()
                self._release(lm)
                self.assertEqual(writer.budget.held_bytes, 0)

                # 4. Preacquired lease trims excess bytes covered by paired cache.
                w2 = ShmFeatureWriter(budget_bytes=ct.nbytes + one_t.nbytes)
                pre = w2.budget.try_acquire(ct.nbytes + one_t.nbytes)
                req_p, lease_p, lp, _ = await call(
                    w2,
                    [_make_item(ct, 51), _make_item(one_t)],
                    "pre",
                    preacquired_lease=pre,
                )
                self.assertIs(lease_p, pre)
                self.assertEqual(
                    (lease_p.nbytes, w2.budget.held_bytes), (one_t.nbytes, one_t.nbytes)
                )
                discard_shm_features(req_p)
                lease_p.release()
                self._release(lp)
                self.assertEqual(w2.budget.held_bytes, 0)

        asyncio.run(run())

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
    def test_real_dev_shm_roundtrip_and_cleanup(self):
        """Real /dev/shm promotion, receiver mmap, clear hook drain, and shutdown leave zero files."""
        pc = MultimodalPreprocessCache(max_size_bytes=4 << 20, admission=ADMIT_ALL)
        s = ShmFeatureSenderCache(
            max_budget_bytes=4 << 20,
            admission=ADMIT_ALL,
            preprocess_cache=pc,
            shm_dir="/dev/shm",
            min_tensor_bytes=16,
            async_remove=True,
            run_startup_reclaim=False,
        )
        pc.register_clear_hook(lambda: s.clear(drain=True))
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
        pc.clear()
        self.assertFalse(os.path.exists(p))
        r.clear()
        s.shutdown()


if __name__ == "__main__":
    unittest.main()
