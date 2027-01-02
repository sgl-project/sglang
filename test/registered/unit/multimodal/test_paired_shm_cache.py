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
import threading
import time
import unittest
import weakref
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.managers import io_struct, mm_utils
from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.managers.scheduler_components import (
    mm_request_processor as mm_processor_mod,
)
from sglang.srt.multimodal.cache.preprocess_cache import (
    ADMIT_ALL,
    ADMIT_ON_REUSE,
    MultimodalPreprocessCache,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport import paired_shm_cache as psc
from sglang.srt.multimodal.transport.paired_shm_cache import (
    CachedShmFeatureRef,
    ShmFeatureReceiverCache,
    ShmFeatureSenderCache,
)
from sglang.srt.multimodal.transport.shm_writer import (
    ShmBudgetRejectedError,
    ShmFeatureWriter,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel, run_in_child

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
    raw = (torch.arange(torch.Size(shape).numel(), dtype=torch.int64) + seed) % 127
    return raw.to(dtype).reshape(shape).contiguous()


def _shm_files(d: str) -> list[str]:
    pfx = (psc._CACHE_SHM_PREFIX, psc._TEMP_SHM_PREFIX)
    return sorted(n for n in os.listdir(d) if n.startswith(pfx))


def _req(pairs, rid: str = "r1"):
    items = []
    for t, tag in pairs:
        it = MultimodalDataItem(modality=Modality.IMAGE, feature=t)
        if tag is not None:
            it.set_identity(_ident(tag))
        items.append(it)
    return io_struct.TokenizedEmbeddingReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1]),
        mm_inputs=MultimodalProcessorOutput(mm_items=items),
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        time_stats=APIServerReqTimeStats(),
    )


def _feat(req, idx: int = 0):
    return req.mm_inputs.mm_items[idx].feature


def _gloo_worker(rank: int, port: int, dirs, batches_b, exp_b, rq, ev, oq):
    """Run real 2-rank Gloo prepare_features checks with delayed rank 1."""
    dist.init_process_group("gloo", f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        grp = dist.new_group(ranks=[0, 1], backend="gloo")
        rc = ShmFeatureReceiverCache(
            max_bytes=8 << 20, shm_dir=dirs[rank], async_remove=False
        )
        mm_processor = mm_processor_mod.MultimodalRequestProcessor()
        exp, calls, real_bar = pickle.loads(exp_b), [0], mm_processor_mod.barrier
        par = SimpleNamespace(
            attn_dp_enabled=False, tp_size=2, tp_group=SimpleNamespace(cpu_group=grp)
        )
        srv = SimpleNamespace(skip_tokenizer_init=False)

        def count_bar(*a, **kw):
            calls[0] += 1
            return real_bar(*a, **kw)

        with (
            patch.object(mm_utils, "_get_is_default_transport", return_value=False),
            patch.object(mm_utils, "get_serving", return_value=srv),
            patch.object(mm_utils, "get_mm_shm_receiver_cache", return_value=rc),
            patch.object(mm_processor_mod, "get_parallel", return_value=par),
            patch.object(mm_processor_mod, "barrier", side_effect=count_bar),
        ):
            out = []
            for idx in range(3):
                b = pickle.loads(batches_b[idx])
                if rank == 1 and idx < 2:
                    time.sleep(0.05)
                before = calls[0]
                mm_processor.prepare_features(b)
                out.append((calls[0] - before, b))
                if idx == 0:
                    rq.put(rank)
                    ev.wait(timeout=10.0)
            (b1, bc), (b2, bm), (_, bf) = out
            ok1 = torch.equal(_feat(bc[0]), exp[0])
            ok2 = torch.equal(_feat(bm[0]), exp[0]) and torch.equal(
                _feat(bm[1]), exp[1]
            )
            ok3 = torch.equal(_feat(bf[0]), exp[0]) and isinstance(
                bf[1].mm_inputs, io_struct.MMInputsProcessError
            )
            rc.clear()
            oq.put((rank, b1, b2, ok1, ok2, ok3))
    finally:
        dist.destroy_process_group()


class TestPairedShmFeatureCache(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="sgl_paired_shm_test_")
        self.shm_dir = self._tmpdir.name
        self._senders: list[ShmFeatureSenderCache] = []
        self._receivers: list[ShmFeatureReceiverCache] = []
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for obj in self._receivers:
            obj.clear()
        for obj in self._senders:
            obj.shutdown()
        self._tmpdir.cleanup()

    @contextmanager
    def _statvfs(self, total: int = 64 << 20, avail: int = 64 << 20):
        st = SimpleNamespace(f_frsize=4096, f_blocks=total >> 12, f_bavail=avail >> 12)
        with patch.object(psc.os, "statvfs", return_value=st):
            yield

    @contextmanager
    def _mm_shm_env(self, rc=None):
        srv = SimpleNamespace(skip_tokenizer_init=False)
        with (
            patch.object(mm_utils, "_get_is_default_transport", return_value=False),
            patch.object(mm_utils, "get_serving", return_value=srv),
            self._statvfs(),
        ):
            if rc is not None:
                with patch.object(
                    mm_utils, "get_mm_shm_receiver_cache", return_value=rc
                ):
                    yield
            else:
                yield

    def _sender(self, **kw) -> ShmFeatureSenderCache:
        opts = {"shm_dir": self.shm_dir, "min_tensor_bytes": 16, "max_entries": 64}
        opts |= {"max_budget_bytes": 8 << 20, "admission": ADMIT_ON_REUSE}
        with self._statvfs():
            s = ShmFeatureSenderCache(**(opts | {"async_remove": False} | kw))
        self._senders.append(s)
        return s

    def _receiver(self, **kw) -> ShmFeatureReceiverCache:
        opts = {"shm_dir": self.shm_dir, "max_bytes": 8 << 20, "max_entries": 64}
        r = ShmFeatureReceiverCache(**(opts | {"async_remove": False} | kw))
        self._receivers.append(r)
        return r

    @staticmethod
    def _key(tag: int, t: torch.Tensor) -> bytes:
        return psc.make_feature_cache_key(
            _ident(tag), psc.FIELD_FEATURE, t.shape, t.dtype
        )

    def _wrap(self, s, tag: int, t: torch.Tensor, admit=True, ls=None, gen=None):
        return s.try_wrap_tensor(
            cache_key=self._key(tag, t),
            tensor=t,
            precomputed_hash=tag,
            admit_new=admit,
            leases=[] if ls is None else ls,
            expected_generation=gen,
        )

    @staticmethod
    def _rel(ls: list) -> None:
        for lease in ls:
            lease.release()

    def _warm(self, s, r, pairs):
        ls = []
        for tag, t in pairs:
            ref = self._wrap(s, tag, t, ls=ls)
            if r is not None:
                assert torch.equal(r.resolve(ref), t)
        self._rel(ls)

    def _writer(self, budget_bytes: int) -> ShmFeatureWriter:
        w = ShmFeatureWriter(budget_bytes=budget_bytes)
        self.addCleanup(w.shutdown)
        return w

    async def _wr(self, w: ShmFeatureWriter, s, req, **kw):
        cl, pend = [], []
        try:
            lease = await w.write(
                req, pending_handles=pend, shm_cache_sender=s, shm_cache_leases=cl, **kw
            )
        except BaseException:
            self._rel(cl)
            raise
        return req, lease, cl, pend

    def _fake_shm(self, sfx: str, data: bytes, *, pid=None, lock=False, temp=False):
        tmp = os.path.join(self.shm_dir, f".raw_{sfx}")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        if lock:
            fcntl.flock(fd, fcntl.LOCK_SH)
        os.write(fd, data)
        ino = os.fstat(fd).st_ino
        if not lock:
            os.close(fd)
            fd = -1
        pfx = psc._TEMP_SHM_PREFIX if temp else f"{psc._CACHE_SHM_PREFIX}{ino}_"
        name = f"{pfx}{pid or os.getpid()}_{sfx}"
        path = os.path.join(self.shm_dir, name)
        os.rename(tmp, path)
        return name, path, ino, fd

    def test_single_turn_zero_retention_and_multiturn_zero_copy_hits(self):
        """Unique single-turn images retain nothing; multi-turn images hit zero-copy across TP ranks."""
        s, tp0, tp1 = self._sender(), self._receiver(), self._receiver()
        with self._statvfs():
            for i in range(3):
                t, ls = _tensor(i, (32, 32), torch.bfloat16), []
                assert not s.begin_request([self._key(i + 1, t)])
                assert self._wrap(s, i + 1, t, False, ls) is None and not ls
            assert (_shm_files(self.shm_dir), s.stats()["promotions"]) == ([], 0)
            i1 = _tensor(0, (32, 32), torch.bfloat16)
            i4 = _tensor(40, (16, 48), torch.uint8)
            assert s.begin_request([self._key(1, i1), self._key(4, i4)])
            l2, l3 = [], []
            r1, r4 = self._wrap(s, 1, i1, True, l2), self._wrap(s, 4, i4, True, l2)
            assert isinstance(r1, CachedShmFeatureRef)
            assert isinstance(r4, CachedShmFeatureRef)
            assert len(_shm_files(self.shm_dir)) == 2
            v0_1, v1_1 = tp0.resolve(r1), tp1.resolve(r1)
            v0_4, v1_4 = tp0.resolve(r4), tp1.resolve(r4)
            assert torch.equal(v0_1, i1) and torch.equal(v1_1, i1)
            assert not v0_1.requires_grad
            assert torch.equal(v0_4, i4) and torch.equal(v1_4, i4)
            self._rel(l2)
            assert s.begin_request([self._key(1, i1), self._key(4, i4)])
            r1b, r4b = self._wrap(s, 1, i1, True, l3), self._wrap(s, 4, i4, True, l3)
            assert (r1b.shm_name, r4b.shm_name) == (r1.shm_name, r4.shm_name)
            assert len(_shm_files(self.shm_dir)) == 2
            assert tp0.resolve(r1b).data_ptr() == v0_1.data_ptr()
            assert tp1.resolve(r4b).data_ptr() == v1_4.data_ptr()
            assert (tp0.stats()["hits"], tp1.stats()["hits"]) == (1, 1)
            self._rel(l3)
            with patch.object(s._statvfs, "total_and_available_bytes") as msv:
                assert s.plan_bytes([(self._key(1, i1), i1.nbytes)]) == 0
                assert msv.call_count == 0
            assert s._pinned_bytes == 0

    def test_multi_sender_isolation_and_independent_clear(self):
        """Two distinct senders sharing a receiver never collide on identical item keys."""
        wa = self._sender(admission=ADMIT_ALL, tokenizer_worker_num=2)
        wb = self._sender(admission=ADMIT_ALL, tokenizer_worker_num=2)
        r = self._receiver()
        ta, tb, ta2 = (_tensor(i, (32, 32)) for i in (1, 2, 3))
        with self._statvfs():
            l1, l2 = [], []
            ra, rb = self._wrap(wa, 99, ta, ls=l1), self._wrap(wb, 99, tb, ls=l1)
            assert ra.sender_id != rb.sender_id
            assert torch.equal(r.resolve(ra), ta) and torch.equal(r.resolve(rb), tb)
            self._rel(l1)
            wa.clear(drain=True)
            assert torch.equal(r.resolve(self._wrap(wa, 100, ta2, ls=l2)), ta2)
            assert (r.stats()["pruned"], r.stats()["entries"]) == (1, 2)
            assert torch.equal(r.resolve(self._wrap(wb, 99, tb, ls=l2)), tb)
            assert r.stats()["hits"] == 1
            self._rel(l2)

    def test_in_flight_pin_enforces_hard_cap_and_lockstep_eviction(self):
        """Pinned entries resist eviction so max_budget_bytes is never exceeded; live views survive."""
        t1, t2, t3 = _tensor(1), _tensor(2), _tensor(3)
        nb = t1.nbytes
        s = self._sender(max_budget_bytes=2 * nb, admission=ADMIT_ALL)
        r = self._receiver(max_bytes=4 * nb)
        with self._statvfs():
            l1, l2, l3 = [], [], []
            r1, r2 = self._wrap(s, 1, t1, ls=l1), self._wrap(s, 2, t2, ls=l2)
            v1 = r.resolve(r1)
            assert torch.equal(r.resolve(r2), t2)
            assert self._wrap(s, 3, t3, ls=l3) is None
            st = s.stats()
            assert (st["live_bytes"], st["skips_over_budget"]) == (2 * nb, 1)
            l1[0].release()
            r3 = self._wrap(s, 3, t3, ls=l3)
            assert isinstance(r3, CachedShmFeatureRef)
            assert not os.path.exists(os.path.join(self.shm_dir, r1.shm_name))
            assert torch.equal(r.resolve(r3), t3)
            assert (r.stats()["entries"], r.stats()["pruned"]) == (2, 1)
            gc.collect()
            assert torch.equal(v1, t1)
            self._rel(l2 + l3)

    def test_preprocess_cache_swap_rebind_on_hit_and_demotion(self):
        """Promotion swaps heap->SHM, hits rebind after A/B/A eviction, and eviction demotes to heap."""
        t1, t2 = _tensor(11), _tensor(22)
        nb = t1.nbytes
        pc = MultimodalPreprocessCache(max_size_bytes=nb + nb // 2, admission=ADMIT_ALL)
        pc.put("a", _DummyArtifact("a", t1))
        s = self._sender(
            max_budget_bytes=nb + nb // 2, admission=ADMIT_ALL, preprocess_cache=pc
        )
        pc2 = MultimodalPreprocessCache(max_size_bytes=4 * nb, admission=ADMIT_ALL)
        for k, v in (("a1", t1), ("a2", t2)):
            pc2.put(k, _DummyArtifact(k, v))
        s2 = self._sender(
            max_budget_bytes=nb, admission=ADMIT_ALL, preprocess_cache=pc2
        )
        with self._statvfs():
            la, lb, la2, l1, l2 = [], [], [], [], []
            ref_a = self._wrap(s, 11, t1, ls=la)
            shm_a = pc.get("a").feature
            assert shm_a is not t1
            pc.put("b", _DummyArtifact("b", t2))
            assert pc.get("a") is None and self._wrap(s, 22, t2, ls=lb) is None
            la[0].release()
            t1_f = _tensor(11)
            pc.put("a", _DummyArtifact("a", t1_f))
            assert self._wrap(s, 11, t1_f, ls=la2).shm_name == ref_a.shm_name
            rb = pc.get("a").feature
            assert rb is not t1_f and rb.data_ptr() == shm_a.data_ptr()
            r1, sw = self._wrap(s2, 11, t1, ls=l1), pc2.get("a1").feature
            self._rel(la2 + l1)
            assert self._wrap(s2, 22, t2, ls=l2) is not None
            assert not os.path.exists(os.path.join(self.shm_dir, r1.shm_name))
            dm = pc2.get("a1").feature
            assert dm is not sw and torch.equal(dm, t1)
            dm[0, 0] = -99.0
            assert float(dm[0, 0]) == -99.0
            l2[0].release()

    def test_clear_defers_unlink_and_preflush_generation_bypasses_cache(self):
        """clear() keeps in-flight segments alive; late pre-clear refs read without re-caching."""
        s, r = self._sender(admission=ADMIT_ALL), self._receiver()
        t0, t, t2 = _tensor(4, (32, 32)), _tensor(5, (32, 32)), _tensor(6, (32, 32))
        with self._mm_shm_env():
            l0, ls = [], []
            ref0, ref = self._wrap(s, 4, t0, ls=l0), self._wrap(s, 5, t, ls=ls)
            assert torch.equal(r.resolve(ref0), t0)
            p, sg = os.path.join(self.shm_dir, ref.shm_name), s.generation
            r.clear()
            # Pre-clear seen ref before s.clear() is blocked by _cleared_floor.
            assert torch.equal(r.resolve(ref0), t0)
            assert (r.stats()["entries"], r.stats()["current_bytes"]) == (0, 0)
            s.clear(drain=True)
            assert os.path.exists(p) and s.stats()["deferred_unlink"] == 2
            # Deferred-unlink ref resolved after s.clear() reads without caching.
            assert torch.equal(r.resolve(ref), t)
            assert (r.stats()["entries"], r.stats()["current_bytes"]) == (0, 0)
            self._rel(l0 + ls)
            st = s.stats()
            assert not os.path.exists(p) and s._pinned_bytes == 0
            assert (st["deferred_unlink"], st["live_bytes"]) == (0, 0)

            sr, sl = _req([(t2, 6)], "stale"), []
            mm_utils.wrap_shm_features(
                sr, shm_cache_sender=s, shm_cache_leases=sl, shm_cache_generation=sg
            )
            assert isinstance(_feat(sr), ShmPointerMMData)
            assert (sl, s.stats()["entries"], _shm_files(self.shm_dir)) == ([], 0, [])
            mm_utils.discard_shm_features(sr)
            fr, fl = _req([(t2, 6)], "fresh"), []
            mm_utils.wrap_shm_features(
                fr,
                shm_cache_sender=s,
                shm_cache_leases=fl,
                shm_cache_generation=s.generation,
            )
            assert isinstance(_feat(fr), CachedShmFeatureRef)
            assert torch.equal(r.resolve(_feat(fr)), t2)
            assert (r.stats()["entries"], r.stats()["current_bytes"]) == (1, t2.nbytes)
            self._rel(fl)

    def test_flock_crash_reclaim_and_staging_open_to_flock_race(self):
        """Reclaim sweeps published + temp files by flock; open()->flock() race retries cleanly."""
        _, d_pub, _, _ = self._fake_shm("dead0001", b"x" * 128)
        _, d_tmp, _, _ = self._fake_shm("dead0002", b"t" * 64, temp=True)
        _, l_pub, _, fd1 = self._fake_shm("live0001", b"y" * 256, pid=999999, lock=True)
        _, l_tmp, _, fd2 = self._fake_shm(
            "live0002", b"z" * 32, pid=999999, lock=True, temp=True
        )
        try:
            assert psc.reclaim_stale_cached_shm(self.shm_dir) == (2, 192)
            assert not (os.path.exists(d_pub) or os.path.exists(d_tmp))
            assert os.path.exists(l_pub) and os.path.exists(l_tmp)
        finally:
            os.close(fd1)
            os.close(fd2)
        assert psc.reclaim_stale_cached_shm(self.shm_dir) == (2, 288)
        assert not (os.path.exists(l_pub) or os.path.exists(l_tmp))

        s, r = self._sender(admission=ADMIT_ALL), self._receiver()
        s._use_tmpfile = False
        t, ls, real_flock, swept = _tensor(91, (32, 32)), [], psc.fcntl.flock, [0]

        def racing_flock(fd, op):
            if op == fcntl.LOCK_SH and swept[0] == 0:
                swept[0] = psc.reclaim_stale_cached_shm(self.shm_dir)[0]
            return real_flock(fd, op)

        fl_patch = patch.object(psc.fcntl, "flock", side_effect=racing_flock)
        with self._statvfs(), fl_patch:
            ref = self._wrap(s, 91, t, ls=ls)
        assert (swept[0], s.enabled) == (1, True)
        assert isinstance(ref, CachedShmFeatureRef) and torch.equal(r.resolve(ref), t)
        self._rel(ls)

    def test_wire_roundtrip_wrap_unwrap_and_discard_safety(self):
        """CachedShmFeatureRef round-trips across msgpack and pickle IPC; discard never unlinks it."""
        s, r = self._sender(admission=ADMIT_ALL), self._receiver()
        ct, one_t = _tensor(7, (32, 32), torch.bfloat16), _tensor(8, (16, 16))
        with self._mm_shm_env(r):
            req, ls = _req([(ct, 7)]), []
            assert mm_utils.classify_shm_features([req]) == (False, False)
            mm_utils.wrap_shm_features(req, shm_cache_sender=s, shm_cache_leases=ls)
            assert mm_utils.classify_shm_features([req]) == (True, False)
            assert mm_utils.has_shm_features([req])
            assert not mm_utils.has_oneshot_shm_features([req])
            ref = _feat(req)
            assert isinstance(ref, CachedShmFeatureRef)
            with patch.object(io_struct, "_USE_PICKLE_IPC", False):
                req.encode_ipc_fields()
                wire = io_struct.RequestBatchWire.dumps([req])
                dec = io_struct.RequestBatchWire.loads(wire)[0]
                dec.decode_ipc_fields()
            assert isinstance(_feat(dec), CachedShmFeatureRef)
            mm_utils.unwrap_shm_features(dec)
            assert torch.equal(_feat(dec), ct)
            self._rel(ls)

            mix, ml = _req([(ct, 7), (one_t, None)]), []
            mm_utils.wrap_shm_features(mix, shm_cache_sender=s, shm_cache_leases=ml)
            assert mm_utils.classify_shm_features([mix]) == (True, True)
            assert mm_utils.has_oneshot_shm_features([mix])
            assert isinstance(_feat(mix, 1), ShmPointerMMData)
            mm_utils.discard_shm_features(pickle.loads(pickle.dumps(mix)))
            assert os.path.exists(os.path.join(self.shm_dir, ref.shm_name))
            self._rel(ml)

    def test_receiver_rejects_malformed_traversal_symlink_and_truncated_refs(self):
        """Receiver refuses path traversal, symlinks, inode mismatch, and truncated files."""
        r, pfx = self._receiver(), psc._CACHE_SHM_PREFIX

        def mk(name):
            return CachedShmFeatureRef(
                "s1", b"k1", name, (4, 4), torch.float32, None, 1, 1
            )

        for bad in ("../etc/passwd", f"{pfx}1_2_a/b", "sgl_shm_mm_1_2"):
            with self.assertRaises(ValueError):
                r.resolve(mk(bad))
        tn, tp, ino, _ = self._fake_shm("abcd1234", b"short")
        bi = f"{pfx}{ino + 1}_{os.getpid()}_abcd1234"
        os.link(tp, os.path.join(self.shm_dir, bi))
        for bad in (tn, bi):
            with self.assertRaises(RuntimeError):
                r.resolve(mk(bad))
        sym = f"{pfx}{ino}_{os.getpid()}_sym00001"
        os.symlink(tp, os.path.join(self.shm_dir, sym))
        with self.assertRaises(OSError):
            r.resolve(mk(sym))

    def test_warm_cooldown_permanent_errno_and_factory_gates(self):
        """Warm probe/statvfs honor transient cooldown; permanent EPERM disables; factory gates hold."""
        s, t, now = self._sender(admission=ADMIT_ALL), _tensor(1, (32, 32)), [100.0]
        enospc = OSError(errno.ENOSPC, "full")
        assert s._probe_ok
        with patch.object(psc.time, "monotonic", side_effect=lambda: now[0]):
            with (
                self._statvfs(),
                patch.object(s, "_create_segment", side_effect=enospc) as mc,
            ):
                assert self._wrap(s, 1, t) is None
                now[0] = 110.0
                assert self._wrap(s, 1, t) is None
                assert (mc.call_count, s.enabled) == (1, True)
            ls, now[0] = [], 131.0
            with self._statvfs():
                assert isinstance(self._wrap(s, 1, t, ls=ls), CachedShmFeatureRef)
            ls[0].release()
            now[0] = 200.0
            with patch.object(psc.os, "statvfs", side_effect=enospc) as msv:
                assert s._statvfs.total_and_available_bytes() == (0, 0)
                now[0] = 210.0
                assert s._statvfs.total_and_available_bytes() == (0, 0)
                assert msv.call_count == 1
            now[0] = 231.0
            with self._statvfs():
                assert s._statvfs.total_and_available_bytes()[0] > 0
        sp, eperm = self._sender(admission=ADMIT_ALL), OSError(errno.EPERM, "no")
        with self._statvfs(), patch.object(sp, "_create_segment", side_effect=eperm):
            assert self._wrap(sp, 1, t) is None and not sp.enabled
        on = MultimodalPreprocessCache(max_size_bytes=4 << 20, admission=ADMIT_ALL)
        off = MultimodalPreprocessCache(0)
        assert len(on) == 0 and not bool(on)
        assert psc.create_mm_shm_sender_cache(preprocess_cache=off) is None
        tdir = "/dev/shm" if os.path.isdir("/dev/shm") else self.shm_dir

        def run_factory(mode, enc, wnum):
            srv = SimpleNamespace(skip_tokenizer_init=False, tokenizer_worker_num=wnum)
            dis = SimpleNamespace(encoder_only=enc, language_only=False)
            with (
                self._statvfs(),
                patch.object(psc, "_SHM_DIR", tdir),
                patch.object(psc.sys, "platform", "linux"),
                patch.object(psc, "determine_tensor_transport_mode", return_value=mode),
                patch.object(psc, "get_serving", return_value=srv),
                patch.object(psc, "get_disagg", return_value=dis),
            ):
                return psc.create_mm_shm_sender_cache(preprocess_cache=on)

        for cfg in (("default", False, 1), ("cuda_ipc", True, 1)):
            assert run_factory(*cfg) is None
        assert run_factory("cuda_ipc", False, 2) is None
        live = run_factory("cuda_ipc", False, 1)
        assert isinstance(live, ShmFeatureSenderCache) and live.enabled
        self._senders.append(live)
        live.min_tensor_bytes = 16
        rr, fl = self._receiver(shm_dir=tdir, max_bytes=4 << 20), []
        with self._statvfs():
            lref = self._wrap(live, 9, t, ls=fl)
        lp = os.path.join(tdir, lref.shm_name)
        assert os.path.exists(lp) and torch.equal(rr.resolve(lref), t)
        fl[0].release()
        on.clear()
        assert live.stats()["entries"] == 0 and not os.path.exists(lp)

    def test_async_remover_idle_release_fallback_and_full_cache_churn(self):
        """Idle remover drops last evicted tensor; Thread.start falls back inline; full churn stays under cap."""
        t1, t2 = _tensor(101), _tensor(102)
        nb = t1.nbytes
        pc = MultimodalPreprocessCache(max_size_bytes=4 * nb, admission=ADMIT_ALL)
        pc.put("k1", _DummyArtifact("k1", t1))
        ak = dict(admission=ADMIT_ALL, async_remove=True)
        si = self._sender(max_budget_bytes=nb, preprocess_cache=pc, **ak)
        sfb = self._sender(max_budget_bytes=nb, **ak)
        sc = self._sender(max_budget_bytes=6 * nb, **ak)
        no_thr = patch.object(
            psc.threading.Thread, "start", side_effect=RuntimeError("no")
        )
        with self._statvfs():
            l1, l2 = [], []
            r1 = self._wrap(si, 101, t1, ls=l1)
            e1 = si._entries[self._key(101, t1)]
            tw, mw = weakref.ref(e1.tensor), weakref.ref(e1.mapping)
            del e1
            l1[0].release()
            self._wrap(si, 102, t2, ls=l2)
            p1, end = os.path.join(self.shm_dir, r1.shm_name), time.monotonic() + 3.0
            while time.monotonic() < end and (
                si.stats()["pending_removal_bytes"] > 0 or os.path.exists(p1)
            ):
                time.sleep(0.005)
            time.sleep(0.02)
            gc.collect()
            assert tw() is None and mw() is None and si._remover._thread.is_alive()
            self._rel(l2)
            with no_thr:
                l1, l2 = [], []
                ra = self._wrap(sfb, 101, t1, ls=l1)
                l1[0].release()
                assert isinstance(self._wrap(sfb, 102, t2, ls=l2), CachedShmFeatureRef)
                assert not os.path.exists(os.path.join(self.shm_dir, ra.shm_name))
                assert sfb.stats()["pending_removal_bytes"] == 0
                self._rel(l2)
            for i in range(12):
                ls = []
                ref = self._wrap(sc, 200 + i, _tensor(200 + i), ls=ls)
                st = sc.stats()
                used = st["live_bytes"] + st["reserved_bytes"]
                assert isinstance(ref, CachedShmFeatureRef)
                assert used + st["pending_removal_bytes"] <= 6 * nb
                ls[0].release()
                sc._remover.drain()
            st = sc.stats()
            assert (st["promotions"], st["skips_over_budget"]) == (12, 0)

    def test_remover_survives_demotion_failure_and_evicts_leaked_mapping(self):
        """Demotion failure still unlinks SHM, evicts undemotable cache entries, and keeps worker alive."""
        t1, t2, t3 = _tensor(301), _tensor(302), _tensor(303)
        nb = t1.nbytes
        t_big1 = _tensor(304, (128, 64))  # 2 * nb
        t_big2 = _tensor(305, (192, 64))  # 3 * nb

        # 1. Async remover: clone() failure on job 1 while jobs 2 & 3 are queued behind it.
        pc = MultimodalPreprocessCache(max_size_bytes=8 * nb, admission=ADMIT_ALL)
        for k, t in (("k1", t1), ("k2", t2), ("k3", t3)):
            pc.put(k, _DummyArtifact(k, t))
        s = self._sender(
            max_budget_bytes=3 * nb,
            preprocess_cache=pc,
            admission=ADMIT_ALL,
            async_remove=True,
        )
        with self._statvfs():
            l1, l2, l3 = [], [], []
            r1 = self._wrap(s, 301, t1, ls=l1)
            r2 = self._wrap(s, 302, t2, ls=l2)
            r3 = self._wrap(s, 303, t3, ls=l3)
            e1 = s._entries[self._key(301, t1)]
            e2 = s._entries[self._key(302, t2)]
            shm_t1_id = id(e1.tensor)
            tw1, mw1 = weakref.ref(e1.tensor), weakref.ref(e1.mapping)
            tw2, mw2 = weakref.ref(e2.tensor), weakref.ref(e2.mapping)
            del e1, e2
            self._rel(l1 + l2 + l3)

            started, proceed = threading.Event(), threading.Event()
            orig_clone = torch.Tensor.clone

            def fail_t1_clone(tensor, *args, **kwargs):
                if id(tensor) == shm_t1_id:
                    started.set()
                    assert proceed.wait(5.0)
                    raise RuntimeError("simulated CPU clone OOM")
                return orig_clone(tensor, *args, **kwargs)

            with self.assertLogs(psc.logger, level="WARNING") as logs:
                with patch.object(torch.Tensor, "clone", fail_t1_clone):
                    # Evict t1 (2*nb needs 1*nb evicted from 3*nb budget); worker blocks inside clone().
                    self._wrap(s, 304, t_big1)
                    assert started.wait(5.0)
                    # Queue t2 & t3 removals behind the blocked failing job.
                    self._wrap(s, 305, t_big2)
                    proceed.set()
                    s._remover.drain(timeout_s=5.0)
                assert any(r1.shm_name in m for m in logs.output)
                gc.collect()
                # LogRecord must not retain the exception traceback or SHM tensor/mapping.
                assert tw1() is None and mw1() is None
                assert tw2() is None and mw2() is None

            for ref in (r1, r2, r3):
                assert not os.path.exists(os.path.join(self.shm_dir, ref.shm_name))
            assert s._remover._thread is not None and s._remover._thread.is_alive()
            st = s.stats()
            assert (st["pending_removal_bytes"], s._pending_removal_entries) == (0, 0)
            assert not s._live_names
            # Undemotable entry k1 was evicted; queued k2 and k3 demoted cleanly to heap.
            assert pc.get("k1") is None and pc.current_size_bytes == 2 * nb
            for k, orig in (("k2", t2), ("k3", t3)):
                dm = pc.get(k).feature
                assert torch.equal(dm, orig)
                dm[0, 0] = -42.0
                assert float(dm[0, 0]) == -42.0
            # Cache remains usable after recovery.
            la = []
            ref_after = self._wrap(s, 306, _tensor(306), ls=la)
            assert isinstance(ref_after, CachedShmFeatureRef)
            self._rel(la)

        # 2. Patched demote_feature_tensor raising directly still evicts leaked SHM entry.
        pc_dir = MultimodalPreprocessCache(max_size_bytes=4 * nb, admission=ADMIT_ALL)
        pc_dir.put("d1", _DummyArtifact("d1", t1))
        sd = self._sender(
            max_budget_bytes=nb,
            preprocess_cache=pc_dir,
            admission=ADMIT_ALL,
            async_remove=True,
        )
        with self._statvfs():
            ld = []
            rd1 = self._wrap(sd, 311, t1, ls=ld)
            ed1 = sd._entries[self._key(311, t1)]
            twd, mwd = weakref.ref(ed1.tensor), weakref.ref(ed1.mapping)
            del ed1
            self._rel(ld)
            with patch.object(
                pc_dir, "demote_feature_tensor", side_effect=MemoryError("oom")
            ):
                self._wrap(sd, 312, t2)
                sd._remover.drain(timeout_s=5.0)
            gc.collect()
            assert not os.path.exists(os.path.join(self.shm_dir, rd1.shm_name))
            assert pc_dir.get("d1") is None and pc_dir.current_size_bytes == 0
            assert twd() is None and mwd() is None
            assert sd._remover._thread is not None and sd._remover._thread.is_alive()
            assert sd.stats()["pending_removal_bytes"] == 0

        # 3. Inline multi-eviction: failure on first evicted entry does not abandon second or leak reservation.
        pc_in = MultimodalPreprocessCache(max_size_bytes=8 * nb, admission=ADMIT_ALL)
        pc_in.put("i1", _DummyArtifact("i1", t1))
        pc_in.put("i2", _DummyArtifact("i2", t2))
        sin = self._sender(
            max_budget_bytes=2 * nb,
            preprocess_cache=pc_in,
            admission=ADMIT_ALL,
            async_remove=False,
        )
        with self._statvfs():
            li1, li2, li3 = [], [], []
            ri1 = self._wrap(sin, 321, t1, ls=li1)
            ri2 = self._wrap(sin, 322, t2, ls=li2)
            ei1 = sin._entries[self._key(321, t1)]
            shm_i1_id = id(ei1.tensor)
            twi, mwi = weakref.ref(ei1.tensor), weakref.ref(ei1.mapping)
            del ei1
            self._rel(li1 + li2)
            orig_clone = torch.Tensor.clone

            def fail_i1_clone(tensor, *args, **kwargs):
                if id(tensor) == shm_i1_id:
                    raise RuntimeError("inline clone failure")
                return orig_clone(tensor, *args, **kwargs)

            with patch.object(torch.Tensor, "clone", fail_i1_clone):
                ri3 = self._wrap(sin, 323, t_big1, ls=li3)
            gc.collect()
            assert isinstance(ri3, CachedShmFeatureRef)
            assert not os.path.exists(os.path.join(self.shm_dir, ri1.shm_name))
            assert not os.path.exists(os.path.join(self.shm_dir, ri2.shm_name))
            assert pc_in.get("i1") is None
            assert torch.equal(pc_in.get("i2").feature, t2)
            assert twi() is None and mwi() is None
            st_in = sin.stats()
            assert (st_in["reserved_bytes"], st_in["pending_removal_bytes"]) == (0, 0)
            self._rel(li3)

        # 4. Direct _ShmRemover guards: on_done failure and unexpected _run_job error keep worker alive.
        rem = psc._ShmRemover(name="test-remover-faults")
        f1 = os.path.join(self.shm_dir, "rem_fault_1")
        f2 = os.path.join(self.shm_dir, "rem_fault_2")
        f3 = os.path.join(self.shm_dir, "rem_fault_3")
        for p in (f1, f2, f3):
            with open(p, "wb") as fp:
                fp.write(b"x")
        done2, done3 = threading.Event(), threading.Event()
        try:
            rem.submit(
                psc._RemovalJob(
                    f1,
                    None,
                    None,
                    None,
                    on_done=lambda: (_ for _ in ()).throw(RuntimeError("done fail")),
                )
            )
            rem.submit(psc._RemovalJob(f2, None, None, None, on_done=done2.set))
            rem.drain(timeout_s=5.0)
            assert done2.wait(1.0) and not os.path.exists(f1) and not os.path.exists(f2)
            assert rem._thread is not None and rem._thread.is_alive()

            orig_run = rem._run_job
            boom_once = [True]

            def flaky_run(job):
                if boom_once[0]:
                    boom_once[0] = False
                    raise RuntimeError("unexpected worker error")
                return orig_run(job)

            with patch.object(rem, "_run_job", side_effect=flaky_run):
                rem.submit(psc._RemovalJob(None, None, None, None))
                rem.submit(psc._RemovalJob(f3, None, None, None, on_done=done3.set))
                rem.drain(timeout_s=5.0)
            assert done3.wait(1.0) and not os.path.exists(f3)
            assert rem._thread is not None and rem._thread.is_alive()
        finally:
            if rem._queue is not None and rem._thread is not None:
                rem._queue.put(None)
                rem._thread.join(timeout=2.0)

    @unittest.skipUnless(
        sys.platform == "linux" and dist.is_available() and os.path.isdir("/dev/shm"),
        "requires Linux Gloo and /dev/shm",
    )
    def test_two_process_gloo_finalize_shm_features_consensus_and_lifetime(self):
        """Two Gloo ranks verify barrier skipping, mixed sync, lease lifetime, and failure consensus."""
        s, ls = self._sender(admission=ADMIT_ALL), []
        t_ok = _tensor(31, (32, 32), torch.bfloat16)
        t_one, t_bad = _tensor(32, (16, 16)), _tensor(33, (32, 32), torch.bfloat16)

        def w1(t, tag, rid):
            req = _req([(t, tag)], rid)
            kw = dict(shm_cache_sender=s, shm_cache_leases=ls) if tag else {}
            mm_utils.wrap_shm_features(req, **kw)
            return req

        with self._mm_shm_env():
            rc = w1(t_ok, 31, "c")
            ok_ref = _feat(rc)
            assert isinstance(ok_ref, CachedShmFeatureRef)
            batches = (
                pickle.dumps([rc]),
                pickle.dumps([w1(t_ok, 31, "mc"), w1(t_one, None, "mo")]),
                pickle.dumps([w1(t_ok, 31, "f0"), w1(t_bad, 33, "f1")]),
            )
        ok_path = os.path.join(self.shm_dir, ok_ref.shm_name)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(self.shm_dir)) as r1_dir:
            os.link(ok_path, os.path.join(r1_dir, ok_ref.shm_name))
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            ctx = mp.get_context("fork")
            rq, oq, ev = ctx.Queue(), ctx.Queue(), ctx.Event()
            exp, dirs = pickle.dumps((t_ok, t_one)), (self.shm_dir, r1_dir)
            procs = [
                ctx.Process(
                    target=run_in_child,
                    args=(_gloo_worker, r, port, dirs, batches, exp, rq, ev, oq),
                )
                for r in (0, 1)
            ]
            for p in procs:
                p.start()
            try:
                assert {rq.get(timeout=15), rq.get(timeout=15)} == {0, 1}
                assert os.path.exists(ok_path)
                ev.set()
                res = sorted(oq.get(timeout=15) for _ in (0, 1))
                for p in procs:
                    p.join(timeout=15)
                    assert p.exitcode == 0
            finally:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=5)
                self._rel(ls)
            for rank, b1, b2, ok1, ok2, ok3 in res:
                assert (b1, b2) == (0, 1) and ok1 and ok2 and ok3, f"rank {rank}"
            assert os.path.exists(ok_path)
            s.clear(drain=True)
            assert not os.path.exists(ok_path)

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
    async def test_shm_writer_charges_promotions_once_and_preserves_shared_lease(self):
        """New promotions count against ShmByteBudget; concurrent sharers charge once until last finishes."""
        ta, tb, tc, td, te = (_tensor(51 + i, (64, 96)) for i in range(5))
        one_t = _tensor(56, (32, 32))
        s = self._sender(max_budget_bytes=128 << 10, admission=ADMIT_ALL)
        w = self._writer(32 << 10)

        def wr(pairs, rid, **kw):
            return self._wr(w, s, _req(pairs, rid), **kw)

        with self._mm_shm_env():
            # 1. Two distinct 24 KiB promotions serialize under a 32 KiB budget.
            r1, l1, cl1, _ = await wr([(ta, 51)], "r1")
            assert isinstance(_feat(r1), CachedShmFeatureRef)
            assert w.budget.held_bytes == ta.nbytes
            t_r2 = asyncio.create_task(wr([(tb, 52)], "r2"))
            await asyncio.sleep(0)
            self._rel(cl1)  # first-output pin release keeps terminal budget held
            await asyncio.sleep(0)
            assert not t_r2.done() and w.budget.held_bytes == ta.nbytes
            l1.release()
            r2, l2, cl2, _ = await asyncio.wait_for(t_r2, timeout=2.0)
            assert isinstance(_feat(r2), CachedShmFeatureRef)
            assert w.budget.held_bytes == tb.nbytes
            self._rel(cl2 + [l2])
            # 2. Concurrent hit on in-flight promotion shares one charge until last finishes.
            rc1, lc1, clc1, _ = await wr([(tc, 53)], "c1")
            rc2, lc2, clc2, _ = await wr([(tc, 53)], "c2")
            assert _feat(rc1).shm_name == _feat(rc2).shm_name
            assert w.budget.held_bytes == tc.nbytes
            t_rd = asyncio.create_task(wr([(td, 54)], "d1"))
            await asyncio.sleep(0)
            lc1.release()
            await asyncio.sleep(0)
            assert w.budget.held_bytes == tc.nbytes and not t_rd.done()
            lc2.release()
            rd, ld, cld, _ = await asyncio.wait_for(t_rd, timeout=2.0)
            assert isinstance(_feat(rd), CachedShmFeatureRef)
            self._rel(clc1 + clc2 + cld + [ld])
            # 3. Saturated budget: warm hit uses 0 B; fresh promotion & uncached part reject.
            blk = w.budget.try_acquire(32 << 10)
            rw, lw, clw, pend = await wr([(tc, 53)], "warm")
            assert (lw, pend, w.budget.held_bytes) == (None, [], 32 << 10)
            assert isinstance(_feat(rw), CachedShmFeatureRef)
            self._rel(clw)
            rej = (([(te, 55)], "cold-rej"), ([(tc, 53), (one_t, None)], "mix-rej"))
            for pairs, rid in rej:
                with self.assertRaises(ShmBudgetRejectedError):
                    await wr(pairs, rid, max_queued=0)
            assert self._key(55, te) not in s._entries
            assert s._entries[self._key(53, tc)].in_flight_refs == 0
            blk.release()
            # 4. Mixed request with warm hit charges only the one-shot tensor.
            rm, lm, clm, _ = await wr([(tc, 53), (one_t, None)], "mix")
            assert (lm.nbytes, w.budget.held_bytes) == (one_t.nbytes, one_t.nbytes)
            mm_utils.discard_shm_features(rm)
            self._rel(clm + [lm])
            assert w.budget.held_bytes == 0

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
    async def test_shm_writer_revalidates_generation_after_budget_wait_and_flush(self):
        """A mixed budget waiter flushed while queued re-waits if needed and never refills receiver."""
        s, r = self._sender(admission=ADMIT_ALL), self._receiver()
        ta, tu = _tensor(61, (64, 48)), _tensor(62, (64, 64))
        w = self._writer(32 << 10)
        with self._mm_shm_env(r):
            self._warm(s, r, [(61, ta)])
            sg = s.generation
            partial = w.budget.try_acquire(12 << 10)
            blk = w.budget.try_acquire(20 << 10)
            mreq = _req([(ta, 61), (tu, None)], "mw")
            task = asyncio.create_task(self._wr(w, s, mreq, shm_cache_generation=sg))
            await asyncio.sleep(0)
            assert not task.done() and s._entries[self._key(61, ta)].in_flight_refs == 0
            r.clear()
            s.clear(drain=True)
            assert (s.stats()["deferred_unlink"], _shm_files(self.shm_dir)) == (0, [])
            blk.release()
            await asyncio.sleep(0)
            assert not task.done()  # flush raised need to 28 KiB -> re-waits
            partial.release()
            req, lease, cl, _ = await asyncio.wait_for(task, timeout=2.0)
            nb = ta.nbytes + tu.nbytes
            assert (cl, lease.nbytes, w.budget.held_bytes) == ([], nb, nb)
            assert all(isinstance(_feat(req, i), ShmPointerMMData) for i in (0, 1))
            assert (s.stats()["entries"], _shm_files(self.shm_dir)) == (0, [])
            dec = pickle.loads(pickle.dumps(req))
            mm_utils.unwrap_shm_features(dec)
            assert torch.equal(_feat(dec, 0), ta) and torch.equal(_feat(dec, 1), tu)
            assert r.stats()["entries"] == 0
            lease.release()
            assert w.budget.held_bytes == 0

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
    async def test_budget_waiter_overtaken_by_cache_hit_preserves_receiver_order(self):
        """Sequence numbers follow post-wait/post-write dispatch order; late refs self-heal."""
        s, r = self._sender(admission=ADMIT_ALL), self._receiver()
        ta, tb, tc = (_tensor(71 + i, (32, 64)) for i in range(3))
        tu, w = _tensor(74, (64, 128)), self._writer(32 << 10)
        with self._mm_shm_env(r):
            self._warm(s, r, [(71, ta), (72, tb)])
            blk = w.budget.try_acquire(32 << 10)
            tm = asyncio.create_task(self._wr(w, s, _req([(ta, 71), (tu, None)], "m")))
            await asyncio.sleep(0)
            assert not tm.done()
            req_b, lb, bl, _ = await self._wr(w, s, _req([(tb, 72)], "fast"))
            ref_b = _feat(req_b)
            assert lb is None and isinstance(ref_b, CachedShmFeatureRef)
            blk.release()
            req_m, lm, ml, _ = await asyncio.wait_for(tm, timeout=2.0)
            ref_a = _feat(req_m)
            assert isinstance(ref_a, CachedShmFeatureRef)
            assert ref_b.entry_seq < ref_a.entry_seq
            assert torch.equal(r.resolve(ref_b), tb)
            assert torch.equal(r.resolve(ref_a), ta)
            assert s.sender_id not in r._sender_unordered_until
            mm_utils.discard_shm_features(req_m)
            self._rel(bl + ml + [lm])
            assert w.budget.held_bytes == 0
            # Overtake during async off-loop _write_on_threads (>=5 one-shot segments).
            orig_wt, started, go = w._write_on_threads, asyncio.Event(), asyncio.Event()

            async def slow_wt(writes, pend):
                started.set()
                await go.wait()
                return await orig_wt(writes, pend)

            p5 = [(ta, 71), *((_tensor(75 + i, (16, 16)), None) for i in range(5))]
            with patch.object(w, "_write_on_threads", side_effect=slow_wt):
                t5 = asyncio.create_task(self._wr(w, s, _req(p5, "m5")))
                await asyncio.wait_for(started.wait(), timeout=2.0)
                rb2, lb2, bl2, _ = await self._wr(w, s, _req([(tb, 72)], "fast2"))
                go.set()
                rm2, lm2, ml2, _ = await asyncio.wait_for(t5, timeout=2.0)
            assert lb2 is None and _feat(rb2).entry_seq < _feat(rm2).entry_seq
            assert torch.equal(r.resolve(_feat(rb2)), tb)
            assert torch.equal(r.resolve(_feat(rm2)), ta)
            assert s.sender_id not in r._sender_unordered_until
            mm_utils.discard_shm_features(rm2)
            self._rel(bl2 + ml2 + [lm2])
            l_late = []
            ref_c = self._wrap(s, 73, tc, ls=l_late)
            r.resolve(dataclasses.replace(ref_a, entry_seq=ref_b.entry_seq - 1))
            assert s.sender_id in r._sender_unordered_until
            pruned = dataclasses.replace(ref_c, min_live_seq=ref_c.entry_seq)
            assert torch.equal(r.resolve(pruned), tc)
            assert s.sender_id not in r._sender_unordered_until
            assert r.stats()["entries"] == 1
            self._rel(l_late)

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "requires /dev/shm")
    async def test_guarded_batch_deduplicates_bytes_and_limits_inline_fallback(self):
        """acquire_batch deduplicates warm/cold shared images and keeps warm hits zero-copy on fallback."""
        s = self._sender(max_budget_bytes=128 << 10, admission=ADMIT_ALL)
        ta, tcold = _tensor(81, (64, 48)), _tensor(82, (64, 48))
        tu0, tu1 = _tensor(83, (64, 40)), _tensor(84, (64, 40))
        w = self._writer(32 << 10)
        with self._mm_shm_env():
            self._warm(s, None, [(81, ta)])
            gen = s.generation
            blk = w.budget.try_acquire(16 << 10)

            def acq(reqs, **kw):
                gens = [gen] * len(reqs)
                return w.acquire_batch(
                    reqs, shm_cache_sender=s, shm_cache_generations=gens, **kw
                )

            def wr(req, **kw):
                return self._wr(
                    w, s, req, shm_cache_generation=gen, block_on_budget=False, **kw
                )

            # 1. Warm shared 12 KiB image fits (0 B, not 24 KiB) in blocking & PD modes.
            for block in (True, False):
                reqs = [_req([(ta, 81)], f"w{i}-{block}") for i in (0, 1)]
                res = await acq(reqs, block_on_budget=block, timeout_s=0.05)
                assert res == ([None, None], False)
                for req in reqs:
                    _, ol, cl, _ = await wr(req)
                    assert ol is None and isinstance(_feat(req), CachedShmFeatureRef)
                    self._rel(cl)
            # 2. Cold shared 12 KiB image reserves 12 KiB once across the batch.
            creqs = [_req([(tcold, 82)], f"c{i}") for i in (0, 1)]
            cls_, cfi = await acq(creqs, block_on_budget=False)
            assert not cfi and cls_[0].nbytes == tcold.nbytes and cls_[1] is None
            assert w.budget.held_bytes == (16 << 10) + tcold.nbytes
            outs = [await wr(r, preacquired_lease=p) for r, p in zip(creqs, cls_)]
            assert _feat(creqs[0]).shm_name == _feat(creqs[1]).shm_name
            outs[0][1].release()
            assert w.budget.held_bytes == (16 << 10) + tcold.nbytes
            self._rel([outs[1][1], *outs[0][2], *outs[1][2]])
            assert w.budget.held_bytes == 16 << 10
            # 3. Nonblocking overflow forces only uncached tensors inline; rollback preserves peers.
            pds = [
                _req([(ta, 81), (tu, None)], f"p{i}") for i, tu in enumerate((tu0, tu1))
            ]
            assert await acq(pds, block_on_budget=False) == (None, True)
            _, o0, kcl, _ = await wr(pds[0], force_inline=True)
            assert o0 is None and isinstance(_feat(pds[0], 0), CachedShmFeatureRef)
            assert isinstance(_feat(pds[0], 1), torch.Tensor)
            boom = patch.object(
                mm_utils, "_compact_inline_tensors", side_effect=RuntimeError("boom")
            )
            with boom, self.assertRaises(RuntimeError):
                await wr(pds[1], force_inline=True)
            key81 = self._key(81, ta)
            assert s._entries[key81].in_flight_refs == 1
            self._rel(kcl + [blk])
            assert (s._entries[key81].in_flight_refs, w.budget.held_bytes) == (0, 0)


if __name__ == "__main__":
    unittest.main()
