"""
Unit tests for the victim_l3 HiCache storage backend (decode-node DRAM tier).

The backend runs against an in-process transport whose "lender" is a CPU tensor,
and against small host pools that hand out page pointers,
the way HostKVCache.get_page_buffer_meta does.
Writes and reads are the calls HiCache's backup and prefetch threads make.

These are pure CPU tests; they do not launch a server or need CUDA.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_victim_l3_storage.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import argparse
import builtins
import ctypes
import multiprocessing
import os
import random
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import msgspec
import numpy as np
import psutil
import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.victim_l3.config import VictimL3Config
from sglang.srt.mem_cache.storage.victim_l3.index import (
    BLOCK_BYTES,
    BlockArena,
    Segment,
)
from sglang.srt.mem_cache.storage.victim_l3.registry import (
    LenderInfo,
    claim_slot,
    release_slot,
)
from sglang.srt.mem_cache.storage.victim_l3.store import VictimL3Storage
from sglang.srt.mem_cache.storage.victim_l3.transport import VictimTransport
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs

PAGE = 4  # tokens per page
PAGE_BYTES = 4096
STATE_BYTES = 8192
RESERVED = 4096
_KILLED_AT_WRITE = 77


class _DyingFile:
    """A writable file whose process dies at the write that ends the countdown."""

    def __init__(self, f, countdown: list[int]):
        self._f, self._countdown = f, countdown

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.close()

    def write(self, data):
        self._countdown[0] -= 1
        if self._countdown[0] == 0:
            os._exit(_KILLED_AT_WRITE)
        return self._f.write(data)

    def flush(self):
        self._f.flush()

    def fileno(self):
        return self._f.fileno()


def _psutil_start_ticks(pid: int) -> int:
    """A process's start in clock ticks since boot, from psutil."""
    proc = psutil.Process(pid)
    return round((proc.create_time() - psutil.boot_time()) * os.sysconf("SC_CLK_TCK"))


def _claim_dying_at_write(registry: str, nth: int) -> None:
    """Claim a slot in a process that dies at its nth file write."""
    countdown = [nth]
    real_fdopen, real_open = os.fdopen, builtins.open

    def dying_open(file, mode="r", *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        return _DyingFile(f=f, countdown=countdown) if "w" in mode else f

    os.fdopen = lambda *args, **kwargs: _DyingFile(
        f=real_fdopen(*args, **kwargs), countdown=countdown
    )
    builtins.open = dying_open
    ident = f"{socket.gethostname()} pid={os.getpid()} tp=0/1"
    claim_slot(registry=registry, sharers=1, ident=ident)
    os._exit(0)


class LocalTransport(VictimTransport):
    """Lender sessions are local buffers; a dead session fails every call."""

    name = "local"
    device = "local0"

    def __init__(self):
        self.segments: dict[str, tuple[int, int]] = {}
        self.dead: set[str] = set()

    def register(self, ptr, size):
        return None

    def _io(self, session, local_ptrs, remote_ptrs, sizes, write):
        if session in self.dead or session not in self.segments:
            return -1
        base, size = self.segments[session]
        for lp, rp, n in zip(local_ptrs, remote_ptrs, sizes):
            if rp < base or rp + n > base + size:
                return -3
            if write:
                ctypes.memmove(rp, lp, n)
            else:
                ctypes.memmove(lp, rp, n)
        return 0

    def write(self, session, local_ptrs, remote_ptrs, sizes):
        return self._io(
            session=session,
            local_ptrs=local_ptrs,
            remote_ptrs=remote_ptrs,
            sizes=sizes,
            write=True,
        )

    def read(self, session, local_ptrs, remote_ptrs, sizes):
        return self._io(
            session=session,
            local_ptrs=local_ptrs,
            remote_ptrs=remote_ptrs,
            sizes=sizes,
            write=False,
        )


def make_lender(n_blocks, transport, host="h"):
    """A lender of n_blocks blocks in a CPU tensor, served by ``transport``."""
    lend = torch.zeros(RESERVED + n_blocks * BLOCK_BYTES, dtype=torch.uint8)
    token = os.urandom(16)
    lend[:16] = torch.frombuffer(bytearray(token), dtype=torch.uint8)
    transport.segments["s0"] = (lend.data_ptr(), lend.numel())
    transport.memory = lend  # the lender's memory lives as long as the transport
    info = LenderInfo(
        host=host,
        ip="127.0.0.1",
        socket=0,
        base=lend.data_ptr(),
        size=lend.numel(),
        reserved=RESERVED,
        token=token.hex(),
        engines={transport.device: "s0"},
    )
    return info, lend


class _HostPool:
    """Pages of page_size slots; component c of every page lives in its own buffer,
    so a page's components are never adjacent in memory,
    as in a layer-first host pool."""

    def __init__(self, n_pages, page_size, page_bytes, n_comps):
        self.page_size = page_size
        self.page_bytes, self.n_comps = page_bytes, n_comps
        self.part = page_bytes // n_comps
        self.buf = torch.zeros(n_comps, n_pages, self.part, dtype=torch.uint8)
        self.free_pages = list(range(n_pages))

    def alloc(self, need):
        n = need // self.page_size
        pages, self.free_pages = self.free_pages[:n], self.free_pages[n:]
        idx = [p * self.page_size + i for p in pages for i in range(self.page_size)]
        return torch.tensor(idx, dtype=torch.int64)

    def pages_of(self, indices):
        return (indices[:: self.page_size] // self.page_size).tolist()

    def get_page_buffer_meta(self, indices):
        ptrs, sizes = [], []
        for p in self.pages_of(indices):
            for c in range(self.n_comps):
                ptrs.append(self.buf[c, p].data_ptr())
                sizes.append(self.part)
        return ptrs, sizes

    def read_pages(self, pages):
        return torch.cat([self.buf[c, pages] for c in range(self.n_comps)], dim=1)

    def write_pages(self, pages, data):
        for c in range(self.n_comps):
            self.buf[c, pages] = data[:, c * self.part : (c + 1) * self.part]

    def fill(self, n_pages):
        """Allocate n_pages and fill them with random bytes: (indices, bytes)."""
        idx = self.alloc(n_pages * self.page_size)
        data = torch.randint(0, 256, (n_pages, self.page_bytes), dtype=torch.uint8)
        self.write_pages(pages=self.pages_of(idx), data=data)
        return idx, data


def _make_backend(
    n_blocks=8,
    hybrid=True,
    expect_enabled=True,
    slot=0,
    tp_size=1,
    attn_cp_size=1,
    **conf,
):
    transport = LocalTransport()
    lender, lend = make_lender(n_blocks=n_blocks, transport=transport)
    section = {
        "sharers": 1,
        "pd_devices": ["pd0"],
        "put_staging_mib": 1,
        "get_staging_mib": 1,
        "copy_threads": 1,
        "put_mbps_cap": 0,
        "read_fail_hold_s": 0,
        **conf,
    }
    cfg = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=attn_cp_size,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=None,
        extra_config={"victim_l3": section},
        logical_page_size=PAGE,
    )
    backend = VictimL3Storage(
        storage_config=cfg, transport=transport, lenders=[lender], slot=slot
    )
    if not expect_enabled:
        return backend
    assert backend.enabled, backend._disabled_reason
    kv = _HostPool(n_pages=64, page_size=PAGE, page_bytes=PAGE_BYTES, n_comps=2)
    backend.register_mem_pool_host(kv)
    state = None
    if hybrid:
        state = _HostPool(n_pages=32, page_size=1, page_bytes=STATE_BYTES, n_comps=1)
        backend.register_mem_host_pool_v2(
            host_pool=state, host_pool_name=PoolName.MAMBA
        )
    backend.on_host_pools_registered()
    return backend, kv, state, lend, transport


def _mamba(keys, host_indices=None):
    return PoolTransfer(
        name=PoolName.MAMBA,
        keys=list(keys),
        host_indices=host_indices,
        hit_policy=PoolHitPolicy.TRAILING_PAGES,
    )


def _put_kv(backend, kv, keys):
    """Back up fresh pages under keys, as the backup thread does:
    returns the bytes written."""
    idx, data = kv.fill(len(keys))
    assert backend.batch_set_v1(keys=keys, host_indices=idx) == [True] * len(keys)
    return data


def _put_state(backend, state, key):
    slot, data = state.fill(1)
    assert backend.batch_set_v2([_mamba(keys=[key], host_indices=slot)]) == {
        PoolName.MAMBA: [True]
    }
    return data


def _read_kv(backend, kv, keys):
    dst = kv.alloc(len(keys) * PAGE)
    return backend.batch_get_v1(keys=keys, host_indices=dst), kv.read_pages(
        kv.pages_of(dst)
    )


class TestVictimL3Storage(unittest.TestCase):
    def test_round_trip_restores_kv_and_state_bytes(self):
        """Pages and a state read into other host pages equal what was backed up,
        bit for bit: guards stream offsets, block extents,
        staging tiling and the order of a page's components."""
        backend, kv, state, _, _ = _make_backend()
        keys = ["a0", "a1", "a2"]
        want_kv = _put_kv(backend=backend, kv=kv, keys=keys)
        want_state = _put_state(backend=backend, state=state, key=keys[-1])
        hit = backend.batch_exists_v2(keys=keys, pool_transfers=[_mamba(keys[-1:])])
        self.assertEqual(hit.kv_hit_pages, 3)
        got, got_kv = _read_kv(backend=backend, kv=kv, keys=keys)
        self.assertEqual(got, [True] * 3)
        self.assertTrue(torch.equal(got_kv, want_kv))
        dst_s = state.alloc(1)
        out = backend.batch_get_v2([_mamba(keys=keys[-1:], host_indices=dst_s)])
        self.assertEqual(out[PoolName.MAMBA], [True])
        self.assertTrue(torch.equal(state.read_pages(dst_s.tolist()), want_state))

    def test_a_held_key_is_not_written_again_and_new_keys_get_their_own_pages(
        self,
    ):
        """A write that repeats held keys stores only the new ones,
        each from its own host page:
        catches a rewrite of held keys and new keys staged from the wrong pages."""
        backend, kv, _, _, _ = _make_backend(hybrid=False)
        first = _put_kv(backend=backend, kv=kv, keys=["b0", "b1"])
        put_bytes = backend._stats["put_bytes"]
        second = _put_kv(backend=backend, kv=kv, keys=["b0", "b1", "b2"])
        self.assertEqual(backend._stats["put_bytes"] - put_bytes, PAGE_BYTES)
        got, got_kv = _read_kv(backend=backend, kv=kv, keys=["b0", "b1", "b2"])
        self.assertEqual(got, [True] * 3)
        self.assertTrue(torch.equal(got_kv[:2], first))
        self.assertTrue(torch.equal(got_kv[2], second[2]))

    def test_trailing_state_decides_the_restorable_prefix(self):
        """KV of four pages with a state stored only after the second:
        a lookup that needs the state at its last page can resume after page 2,
        and no later. Catches pools sharing one key space."""
        backend, kv, state, _, _ = _make_backend()
        keys = ["c0", "c1", "c2", "c3"]
        _put_kv(backend=backend, kv=kv, keys=keys)
        _put_state(backend=backend, state=state, key="c1")
        hit = backend.batch_exists_v2(keys=keys, pool_transfers=[_mamba(keys[-1:])])
        self.assertEqual(hit.kv_hit_pages, 2)
        self.assertEqual(hit.restorable_prefix_pages, [2])

    def test_a_state_larger_than_one_write_chunk_round_trips(self):
        """A state object larger than chunk_mib but within the staging,
        such as a 41 MiB Kimi-Linear-48B KDA state against the 32 MiB default,
        is stored in a write of its own, found by a lookup and read back bit for bit.
        Catches a writer that fits zero objects into a chunk,
        and so refuses every such state,
        which leaves no restorable prefix at all."""
        mib = 1 << 20
        backend, kv, _, _, _ = _make_backend(
            n_blocks=8, put_staging_mib=4, get_staging_mib=4, chunk_mib=2
        )
        big = _HostPool(n_pages=4, page_size=1, page_bytes=3 * mib, n_comps=1)
        backend.register_mem_host_pool_v2(host_pool=big, host_pool_name=PoolName.MAMBA)
        keys = ["s0", "s1"]
        _put_kv(backend=backend, kv=kv, keys=keys)
        slot, want = big.fill(1)
        self.assertEqual(
            backend.batch_set_v2([_mamba(keys=keys[-1:], host_indices=slot)]),
            {PoolName.MAMBA: [True]},
        )
        hit = backend.batch_exists_v2(keys=keys, pool_transfers=[_mamba(keys[-1:])])
        # The state sits at the last page only: the prefix of both pages.
        self.assertEqual(hit.restorable_prefix_pages, [2])
        dst = big.alloc(1)
        out = backend.batch_get_v2([_mamba(keys=keys[-1:], host_indices=dst)])
        self.assertEqual(out[PoolName.MAMBA], [True])
        self.assertTrue(torch.equal(big.read_pages(dst.tolist()), want))

    def test_fingerprint_mismatch_reads_as_miss(self):
        """Lender bytes that changed under a stored op, as after a lender restart,
        must read as a miss and never reach the host pages."""
        backend, kv, _, lend, _ = _make_backend(hybrid=False)
        _put_kv(backend=backend, kv=kv, keys=["d0"])
        self.assertEqual(backend.batch_exists(["d0"]), 1)
        lend[RESERVED : RESERVED + BLOCK_BYTES] = torch.randint(
            0, 256, (BLOCK_BYTES,), dtype=torch.uint8
        )
        got, got_kv = _read_kv(backend=backend, kv=kv, keys=["d0"])
        self.assertEqual(got, [False])
        self.assertEqual(int(got_kv.sum()), 0)
        self.assertEqual(backend.batch_exists(["d0"]), 0)

    def test_lender_error_withdraws_every_op_on_it(self):
        """After a transfer error on a lender,
        no op with a block there is offered again,
        even once the lender answers again."""
        backend, kv, _, _, transport = _make_backend(hybrid=False)
        _put_kv(backend=backend, kv=kv, keys=["e0", "e1"])
        transport.dead.add("s0")
        got, _ = _read_kv(backend=backend, kv=kv, keys=["e0", "e1"])
        self.assertEqual(got, [False, False])
        transport.dead.clear()
        backend.segments[0].down_t = 0.0
        backend._revive_segments()
        self.assertTrue(backend.segments[0].healthy)
        self.assertEqual(backend.batch_exists(["e0", "e1"]), 0)

    def test_failed_write_stores_nothing_and_returns_its_blocks(self):
        """A write that fails is reported as failed,
        publishes nothing and gives its blocks back: after two failed writes,
        four one-block writes still fit in four blocks."""
        backend, kv, _, _, transport = _make_backend(n_blocks=4, hybrid=False)
        transport.dead.add("s0")
        for key in ("f0", "f1"):
            idx, _ = kv.fill(1)
            self.assertEqual(
                backend.batch_set_v1(keys=[key], host_indices=idx), [False]
            )
            self.assertEqual(backend.batch_exists([key]), 0)
            transport.dead.clear()
            backend.segments[0].down_t = 0.0
            backend._revive_segments()
            transport.dead.add("s0")
        transport.dead.clear()
        keys = [f"g{i}" for i in range(4)]
        for key in keys:
            _put_kv(backend=backend, kv=kv, keys=[key])
        self.assertEqual([backend.batch_exists([k]) for k in keys], [1, 1, 1, 1])

    def test_full_tier_evicts_least_recent_and_read_ops_first(self):
        """With one block per write and four blocks, a fifth write evicts the oldest;
        a write that was read is back in the host tier,
        so it goes before the older unread writes (exclusive tiering)."""
        backend, kv, _, _, _ = _make_backend(n_blocks=4, hybrid=False, read_keep_s=0.0)
        keys = [f"h{i}" for i in range(6)]
        for k in keys[:5]:
            _put_kv(backend=backend, kv=kv, keys=[k])
        held = [backend.batch_exists([k]) for k in keys[:5]]
        self.assertEqual(held, [0, 1, 1, 1, 1])
        got, _ = _read_kv(backend=backend, kv=kv, keys=[keys[3]])
        self.assertEqual(got, [True])
        _put_kv(backend=backend, kv=kv, keys=[keys[5]])
        held = [backend.batch_exists([k]) for k in keys]
        self.assertEqual(held, [0, 1, 1, 0, 1, 1])

    def test_slots_are_claimed_exclusively(self):
        """Ranks sharing the lenders must never write the same slice."""
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(claim_slot(registry=d, sharers=2, ident="rank-a"), 0)
            self.assertEqual(claim_slot(registry=d, sharers=2, ident="rank-b"), 1)
            with self.assertRaises(RuntimeError):
                claim_slot(registry=d, sharers=2, ident="rank-c")

    def test_close_frees_the_slot_for_a_restarted_server(self):
        """A closed backend must not leave its slot claimed:
        the next server on the same registry gets the slot and an enabled tier,
        and a rank never drops a claim it does not hold."""
        with tempfile.TemporaryDirectory() as d:
            first = _make_backend(slot=None, registry=d, sharers=1)[0]
            first.close()
            second = _make_backend(slot=None, registry=d, sharers=1)[0]
            self.assertEqual(second.slot, 0)
            release_slot(registry=d, slot=0, ident="another-rank")
            with self.assertRaises(RuntimeError):
                claim_slot(registry=d, sharers=1, ident="rank-c")

    def test_unset_sharers_split_each_lender_among_the_server_ranks(self):
        """With sharers unset, every rank of an 8-GPU server claims its own slot,
        and the 8 slices cover each lender.
        Under DP attention the storage config's tp_size is the attention TP size,
        attention CP ranks are already counted in the TP size,
        and each DP replica has its own TP ranks."""
        n_blocks = 8
        # (layout, server widths, the storage config's tp_size and attn_cp_size)
        layouts = (
            ("dp attention", {"tp_size": 8, "attn_dp_size": 8}, 1, 1),
            ("attention cp", {"tp_size": 8, "attn_cp_size": 2}, 8, 2),
            ("dp replicas", {"tp_size": 4, "dp_size": 2}, 4, 1),
        )
        for name, widths, cfg_tp, cfg_cp in layouts:
            server = {
                "dp_size": 1,
                "attn_dp_size": 1,
                "attn_cp_size": 1,
                "pp_size": 1,
                **widths,
            }
            # Set every width of the topology,
            # so the override's check passes after any earlier test's widths.
            server["attn_tp_size"] = server["tp_size"] // (
                server["attn_dp_size"] * server["attn_cp_size"]
            )
            server.update(moe_ep_size=1, moe_dp_size=1, moe_tp_size=server["tp_size"])
            with (
                self.subTest(name),
                tempfile.TemporaryDirectory() as d,
                get_parallel().override(**server),
            ):
                ranks = [
                    _make_backend(
                        n_blocks=n_blocks,
                        slot=None,
                        tp_size=cfg_tp,
                        attn_cp_size=cfg_cp,
                        registry=d,
                        sharers=0,
                    )[0]
                    for _ in range(8)
                ]
                self.assertEqual(sorted(b.slot for b in ranks), list(range(8)))
                # Page alignment leaves less than a page of each slice unused.
                self.assertGreater(
                    sum(b.capacity for b in ranks), n_blocks * BLOCK_BYTES - 8 * 4096
                )
                for b in ranks:
                    b.close()

    def test_each_gpu_of_the_node_gets_a_lender_device(self):
        """With gpus_per_node unset, the 8 GPUs of an 8-GPU node spread one each
        over a lender's 8 RDMA devices, in order;
        a GPU id past an explicit gpus_per_node is a config error."""
        devices = {f"mlx5_{i}": f"127.0.0.1:{17000 + i}" for i in range(8)}
        lender = LenderInfo(
            host="h", ip="127.0.0.1", socket=0, base=0, size=1 << 30, engines=devices
        )
        backend = _make_backend()[0]
        with mock.patch.object(torch.cuda, "device_count", return_value=8):
            picked = [
                backend._pick_device(local_gpu=gpu, lenders=[lender])
                for gpu in range(8)
            ]
        self.assertEqual(picked, sorted(devices))
        four = _make_backend(gpus_per_node=4)[0]
        with self.assertRaises(ValueError):
            four._pick_device(local_gpu=4, lenders=[lender])

    def test_an_exited_holder_slot_is_taken_over_once(self):
        """A killed server leaves its claims behind. On restart,
        exactly one rank takes over a claim whose holder on this host has exited,
        or an empty claim, which names no holder;
        a live holder or a holder on another host keeps its slot."""
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        host = socket.gethostname()
        dead = f"{host} pid={child.pid} tp=0/1"
        me = f"{host} pid={os.getpid()} tp=0/1"
        ticks = _psutil_start_ticks(os.getpid())
        mine = f"{host} pid={os.getpid()} start={ticks} tp=0/1"
        reused = f"{host} pid={os.getpid()} start={ticks + 1} tp=0/1"
        cases = (
            ("exited", dead, False, True),
            ("empty", "", False, True),
            ("empty, being taken over", "", True, False),
            ("being taken over", dead, True, False),
            ("live", me, False, False),
            ("live, same start", mine, False, False),
            ("PID now held by a newer process", reused, False, True),
            ("other host", f"x{host} pid={child.pid} tp=0/1", False, False),
        )
        for name, holder, marker, taken in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "claim-0000")
                with open(path, "w") as f:
                    f.write(holder)
                if marker:
                    key = child.pid if holder else f"empty-{os.stat(path).st_ino}"
                    open(f"{path}.takeover-{key}", "w").close()
                if taken:
                    self.assertEqual(claim_slot(registry=d, sharers=1, ident=me), 0)
                    with open(path) as f:
                        self.assertEqual(f.read(), me)
                with self.assertRaises(RuntimeError):
                    claim_slot(registry=d, sharers=1, ident=me)

    def test_a_rank_claim_names_its_pid_and_start_time(self):
        """The claim a rank writes names its PID and start time,
        which a takeover needs to tell it from a newer process with that PID."""
        with tempfile.TemporaryDirectory() as d:
            rank = _make_backend(slot=None, registry=d, sharers=1)[0]
            with open(os.path.join(d, "claim-0000")) as f:
                words = f.read().split()
            rank.close()
        pid = os.getpid()
        self.assertEqual(
            words[1:3], [f"pid={pid}", f"start={_psutil_start_ticks(pid)}"]
        )

    def test_a_pid_taken_over_before_is_taken_over_again(self):
        """Two exited holders that had the same PID at different times
        are each taken over once:
        the first takeover does not block the second."""
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        host = socket.gethostname()
        me = f"{host} pid={os.getpid()} tp=0/1"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "claim-0000")
            for start in (100, 200):
                with open(path, "w") as f:
                    f.write(f"{host} pid={child.pid} start={start} tp=0/1")
                self.assertEqual(claim_slot(registry=d, sharers=1, ident=me), 0)

    def test_a_rank_killed_at_any_write_leaves_no_ownerless_claim(self):
        """A rank killed at any write while claiming a free slot,
        or while taking over an exited holder's slot,
        leaves the claim absent or naming a holder, never empty;
        after a kill during a free-slot claim, a restarted rank gets the slot."""
        exited = subprocess.Popen([sys.executable, "-c", "pass"])
        exited.wait()
        host = socket.gethostname()
        me = f"{host} pid={os.getpid()} tp=0/1"
        for holder in ("", f"{host} pid={exited.pid} tp=0/1"):
            for nth in range(1, 9):
                with (
                    self.subTest(holder=holder, nth=nth),
                    tempfile.TemporaryDirectory() as d,
                ):
                    path = os.path.join(d, "claim-0000")
                    if holder:
                        with open(path, "w") as f:
                            f.write(holder)
                    child = multiprocessing.get_context("fork").Process(
                        target=_claim_dying_at_write, kwargs={"registry": d, "nth": nth}
                    )
                    child.start()
                    child.join(timeout=30)
                    self.assertIn(child.exitcode, (0, _KILLED_AT_WRITE))
                    if os.path.exists(path):
                        with open(path) as f:
                            self.assertNotEqual(f.read(), "")
                    if not holder:
                        self.assertEqual(claim_slot(registry=d, sharers=1, ident=me), 0)
                # Every write has been a kill point once the claim completes.
                if child.exitcode == 0:
                    break
            self.assertGreater(nth, 1)

    def test_arena_never_hands_out_a_block_twice(self):
        """Random alloc / release with one segment down: live blocks never overlap,
        no block of a down segment is handed out,
        and its parked blocks come back once it is up."""
        segs = [
            Segment(
                idx=i,
                lender=f"l{i}",
                session=f"s{i}",
                base=(i + 1) << 40,
                length=16 * BLOCK_BYTES,
                token_addr=0,
                token=b"",
            )
            for i in range(2)
        ]
        arena = BlockArena(segs)
        seg_ok = np.array([True, False])
        rng = random.Random(0)
        live: list[np.ndarray] = []
        for _ in range(200):
            if live and rng.random() < 0.4:
                arena.release(live.pop(rng.randrange(len(live))))
                continue
            got = arena.alloc(count=rng.randint(1, 4), seg_ok=seg_ok)
            if got is None:
                continue
            self.assertTrue((arena.seg[got] == 0).all())
            held = np.concatenate(live) if live else np.zeros(0, np.int32)
            self.assertEqual(len(np.intersect1d(held, got)), 0)
            self.assertEqual(len(np.unique(got)), len(got))
            live.append(got)
        for b in live:
            arena.release(b)
        seg_ok[1] = True
        arena.unpark(1)
        everything = arena.alloc(count=32, seg_ok=seg_ok)
        self.assertIsNotNone(everything)
        self.assertEqual(sorted(everything.tolist()), list(range(32)))

    def test_path_check_applies_only_to_named_pd_devices(self):
        # No P->D devices named (a server without PD disaggregation): the tier is on.
        backend, *_ = _make_backend(pd_devices=[])
        self.assertTrue(backend.enabled, backend._disabled_reason)
        self.assertTrue(backend.path_split.startswith("pd=unnamed"), backend.path_split)
        # The L3 device is one of the named P->D devices: the tier stays off ...
        backend = _make_backend(
            pd_devices=[LocalTransport.device], expect_enabled=False
        )
        self.assertFalse(backend.enabled)
        self.assertIn("SHARED", backend._disabled_reason)
        # ... unless sharing is allowed.
        backend, *_ = _make_backend(
            pd_devices=[LocalTransport.device], allow_shared_path=True
        )
        self.assertIn("shared, allowed", backend.path_split)

    def test_config_rejects_unknown_fields(self):
        """A misspelled setting must fail loudly, not fall back to a default."""
        self.assertEqual(VictimL3Config.from_extra_config(None).lenders, 1)
        with self.assertRaises(msgspec.ValidationError):
            VictimL3Config.from_extra_config({"victim_l3": {"registry_dir": "/x"}})

    def test_the_server_cli_accepts_the_backend(self):
        """A backend registered with the factory,
        but left out of the --hicache-storage-backend choices,
        cannot be selected at launch."""
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(
            ["--model-path", "dummy", "--hicache-storage-backend", "victim_l3"]
        )
        self.assertEqual(args.hicache_storage_backend, "victim_l3")


if __name__ == "__main__":
    unittest.main()
