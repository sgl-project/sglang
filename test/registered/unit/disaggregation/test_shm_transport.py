"""CPU coverage for the SHM wire format, ring credits and transport contract."""

import errno
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.header import TransportId, WireCodec
from sglang.srt.disaggregation.common.messages import AbortNotification, WireError
from sglang.srt.disaggregation.shm import ring
from sglang.srt.disaggregation.shm.conn import Receive, ShmKVManager
from sglang.srt.disaggregation.shm.transport import (
    PACKED,
    STAGING,
    Peer,
    ShmHandle,
    ShmTransport,
)
from sglang.srt.disaggregation.shm.wire import BODIES, VERSION, Chunk
from sglang.srt.disaggregation.transport.base import Copy, Status
from sglang.srt.disaggregation.utils import KVClassType, TransferBackend, get_kv_class
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture()
def area(monkeypatch):
    monkeypatch.setattr(ring, "SLOT_BYTES", 4096)
    owner = ring.Ring(None)
    try:
        yield owner
    finally:
        owner.close()


def test_cross_mapping_and_alias_deregister(area):
    remote = Peer(ring.Ring(None, area.name))
    t = ShmTransport(None)
    data = np.arange(64, dtype=np.uint8)
    try:
        for key in [PACKED, STAGING]:
            t.register(key, data.ctypes.data, data.nbytes, -1)
        t.deregister([STAGING])
        ranges = np.array([[9, 12, 6], [33, 25, 8]], dtype=np.uint64)
        handles = t.write_all(remote, [Copy(PACKED, STAGING, ranges)])
        assert t.status_all(handles).status is Status.DONE
        expected = np.zeros(40, dtype=np.uint8)
        expected[12:18] = data[9:15]
        expected[25:33] = data[33:41]
        np.testing.assert_array_equal(area.view(0, 40).numpy(), expected)
        for bad in (
            ranges.astype(np.int32),
            ranges[:, :2],
            np.array([[0, 0, 2], [63, 0, 2]], dtype=np.uint64),
            np.array([[0, 2**64 - 1, 2]], dtype=np.uint64),
        ):
            handle = t.write(remote, PACKED, STAGING, bad)
            assert t.status(handle).status is Status.FAILED
            assert t.status_all([handles[0], handle]).status is Status.FAILED
        np.testing.assert_array_equal(area.view(0, 40).numpy(), expected)
    finally:
        t.close()
        remote.ring.close()


def test_pending_then_sticky_done():
    t = ShmTransport(None)
    handle = ShmHandle()
    handle.event = Mock()
    handle.event.query.side_effect = [False, True]
    assert t.status_all([handle]).status is Status.PENDING
    assert t.status(handle).status is Status.DONE
    assert t.status(handle).status is Status.DONE
    assert handle.event.query.call_count == 2


def test_duplicate_and_expired_tickets(area):
    leases = [area.acquire(1, lambda: False) for _ in range(ring.SLOTS)]
    slot, ticket = leases[0]
    with pytest.raises(TimeoutError):
        area.acquire(0, lambda: False)
    area.publish(slot, ticket, 0)
    same, new = area.acquire(1, lambda: False)
    assert same == slot and ticket != new
    area.publish(slot, new, 1)
    with pytest.raises(ValueError), area.consume(slot, ticket):
        pytest.fail("stale read")
    with area.consume(slot, new):
        with pytest.raises(TimeoutError):
            area.acquire(0, lambda: False)
    with pytest.raises(ValueError), area.consume(slot, new):
        pytest.fail("duplicate read")
    with pytest.raises(InterruptedError):
        area.acquire(1, lambda: True)


def test_bind_before_fallocate_and_pin(monkeypatch):
    monkeypatch.setattr(ring, "SLOT_BYTES", 4096)
    calls = []
    allocate = os.posix_fallocate

    def reserve(fd, offset, size):
        assert os.fstat(fd).st_size == size
        calls.append("allocate")
        allocate(fd, offset, size)

    monkeypatch.setattr(ring, "_bind_local", lambda *args: calls.append("bind"))
    monkeypatch.setattr(ring.os, "posix_fallocate", reserve)
    cuda = Mock()
    cuda.cudaHostRegister.side_effect = lambda *args: calls.append("pin")
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "check_error", Mock())
    owner = ring.Ring(0)
    try:
        peer = ring.Ring(0, owner.name)
        peer.close()
        assert calls == ["bind", "allocate", "pin", "pin"]
    finally:
        owner.close()


def test_fallocate_failure_unlinks_before_pin(monkeypatch):
    name = os.urandom(16).hex()
    monkeypatch.setattr(ring.secrets, "token_hex", lambda n: name)
    monkeypatch.setattr(ring, "_bind_local", Mock())
    reserve = Mock(side_effect=OSError(errno.ENOSPC, "SHM full"))
    monkeypatch.setattr(ring.os, "posix_fallocate", reserve)
    cuda = Mock()
    monkeypatch.setattr(torch.cuda, "cudart", cuda)
    with pytest.raises(OSError) as failure:
        ring.Ring(0)
    assert failure.value.errno == errno.ENOSPC
    cuda.assert_not_called()
    assert not (Path("/dev/shm") / f"sglang-pd-{name}").exists()
    with pytest.raises(OSError) as closed:
        os.fstat(reserve.call_args.args[0])
    assert closed.value.errno == errno.EBADF


def test_failed_pin_unwinds_creator_and_peer(area, monkeypatch):
    monkeypatch.setattr(ring, "_bind_local", Mock())
    monkeypatch.setattr(
        torch.cuda, "cudart", Mock(side_effect=RuntimeError("pin failed"))
    )
    name = os.urandom(16).hex()
    monkeypatch.setattr(ring.secrets, "token_hex", lambda n: name)
    for peer in [None, area.name]:
        with pytest.raises(RuntimeError, match="pin failed"):
            ring.Ring(0, peer)
    assert not (Path("/dev/shm") / f"sglang-pd-{name}").exists()
    assert (Path("/dev/shm") / f"sglang-pd-{area.name}").exists()
    with pytest.raises(ValueError):
        ring.Ring(None, "../invalid")


def manager():
    m = ShmKVManager.__new__(ShmKVManager)
    m.lock = threading.RLock()
    m.request_status = {7: KVPoll.Bootstrapping}
    m.kv_args = SimpleNamespace(
        aux_item_lens=[4], aux_data_ptrs=[1], kv_data_ptrs=[1, 2]
    )
    m.pages = SimpleNamespace(item=256, page_size=1, total_heads=2, head_bytes=128)
    m.kv_args.gpu_id = 0
    m.transfer_infos = {}
    m.peers = {}
    m.receives = {}
    m.req_to_decode_prefix_len = {}
    m.is_mla_backend = False
    m.attn_tp_rank = 0
    m.attn_tp_size = 1
    m.rank_port = 6000
    m.local_ip = "127.0.0.1"
    m.wire_codec = WireCodec(
        transport=TransportId.SHM, versions=m.supported_versions, bodies=BODIES
    )
    return m


def test_wire_and_prefix(area):
    assert get_kv_class(TransferBackend("shm"), KVClassType.MANAGER) is ShmKVManager
    d, p = manager(), manager()
    d.ring = area
    d.receives[7] = Receive(b"x" * 16, np.array([1]), 0, {}, 1)
    p.prefill = True
    frames = d.build_registration_frames(version=VERSION)
    assert frames[0][:8] == bytes.fromhex("ff01050100020000")
    with patch("sglang.srt.disaggregation.shm.conn.Ring", return_value=area):
        p._handle(p.wire_codec.decode(frames))
    frames = d.build_transfer_frames(
        version=VERSION,
        bootstrap_room=7,
        required_dst_info_num=1,
        kv_indices=np.array([1]),
        aux_index=0,
        state_indices=[],
        decode_prefix_len=32,
        is_dummy=False,
    )
    assert frames[0][:8] == bytes.fromhex("ff01050200020000")
    p._handle(p.wire_codec.decode(frames))
    assert p.req_to_decode_prefix_len[7] == 32
    assert p.check_status(7) == KVPoll.WaitingForInput
    assert p.decode_versioned([frames[0][:6]]) is None
    with pytest.raises(WireError):
        p._handle(p.wire_codec.decode(frames[:-1]))


def test_abort_waits_for_outstanding_write():
    p = manager()
    p._deferred_ack_targets = {}
    p._deferred_ack_poisoned_rooms = set()
    p.enable_deferred_decode_kv_release = True
    p._staging_outstanding = {7: 1}
    p._send_abort_ack = Mock()
    p._abort(AbortNotification(7, "127.0.0.1", 6000, 2))
    assert p.check_status(7) == KVPoll.Failed
    p._send_abort_ack.assert_not_called()
    p._pop_staging_outstanding(7)
    p._maybe_ack_drained_abort(7)
    p._send_abort_ack.assert_called_once()


def test_late_chunk_does_not_touch_reused_room():
    d = manager()
    d.ring = Mock()
    d.receives[7] = Receive(b"B" * 16, np.array([7]), 1, {}, 1)
    d._receive(Chunk(7, b"A" * 16, 0, 0, 1, 0, b"x" * 16, True), [])
    d.ring.consume.assert_not_called()
    assert d.receives[7].progress == {}


def test_head_mapping():
    from sglang.srt.disaggregation.shm.pages import head_slice

    assert head_slice(2, 1, 1, 0, 8) == (0, 4, 4)
    assert head_slice(1, 2, 0, 1, 8) == (4, 4, 0)
    assert head_slice(2, 2, 1, 1, 8) == (0, 4, 0)
    with pytest.raises(ValueError):
        head_slice(2, 2, 0, 1, 8)
    with pytest.raises(ValueError):
        head_slice(1, 2, 0, 1, 1)


def test_refuse_incompatible_registration(area):
    d, p = manager(), manager()
    d.ring = area
    p.prefill = True
    d.pages.head_bytes *= 2
    frames = d.build_registration_frames(version=VERSION)
    with pytest.raises(WireError, match="Incompatible SHM registration"):
        p._handle(p.wire_codec.decode(frames))
    assert not p.peers


def test_failed_post_drains_before_recycling(area):
    p = manager()
    p._cancelled = Mock(return_value=False)
    p.timeout = 1
    p.stream = Mock()
    p.transport = Mock()
    p.transport.status.return_value = SimpleNamespace(
        status=Status.FAILED, reason="bad post"
    )
    peer = Peer(area)
    with pytest.raises(RuntimeError, match="bad post"):
        p._write(None, peer, 0, 32)
    p.stream.synchronize.assert_called_once()
    leases = [area.acquire(1, lambda: False) for _ in range(ring.SLOTS)]
    assert len({slot for slot, _ in leases}) == ring.SLOTS


def test_fan_in_waits_for_both_and_uses_one_aux_writer():
    d = manager()
    d.prefill = False
    d.enable_staging = False
    d.prefill_response_tracker = {7: set()}
    d.required_prefill_response_num_table = {7: 2}
    d._install_aux = Mock()
    generation = b"r" * 16
    d.receives[7] = Receive(generation, np.array([], dtype=np.int32), 1, {}, 2)
    d._receive(Chunk(7, generation, 1, 0, 0, -1, b"", True), [])
    d._install_aux.assert_not_called()
    assert d.check_status(7) != KVPoll.Success
    d._receive(Chunk(7, generation, 0, 0, 0, -1, b"", True), [b"data"])
    d._install_aux.assert_called_once_with(1, [b"data"])
    assert d.check_status(7) == KVPoll.Success


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
