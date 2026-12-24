#!/usr/bin/env python3
"""Codec KV-backend glue regression tests (CPU only).

Regression for the Scheduler-attribute ownership bug in the prefill mixin:
`_send_kv_chunk` read `self.codec_service` and `_enqueue_codec_aux_only` read
`self.kv_manager`, but both live on `PrefillBootstrapQueue`, not on the
Scheduler the mixin methods run on. On the pre-fix code any request entering
`send_kv_chunk` with the codec service active raised AttributeError (or, for
the aux-only path, silently dropped the enqueue inside its try/except).

The tests call the mixin functions unbound with a strict stub that defines
exactly the attributes the fixed code reads, so a wrong-object read fails
loudly instead of being masked by a permissive mock.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo python/

from types import SimpleNamespace as NS

import numpy as np
import torch

from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

PAGE = 256
fails = []


def check(name, fn):
    try:
        fn(); print("PASS", name)
    except Exception as e:
        fails.append((name, e)); print("FAIL", name, "->", type(e).__name__, e)


class RecorderKVManager:
    """Records add_transfer_request calls; nothing else may be touched."""

    def __init__(self):
        self.calls = []

    def add_transfer_request(self, **kwargs):
        self.calls.append(kwargs)


class StubSender:
    supports_host_tensor_indices = False

    def __init__(self):
        self.sent = []

    def bind_source_slot(self, req_pool_idx):
        self.source_slot = req_pool_idx

    def release_source(self):
        return True

    def get_max_transfer_tokens(self):
        return None

    def should_send_kv_chunk(self, num_pages, last_chunk):
        return num_pages > 0 or last_chunk

    def send(self, *args, **kwargs):
        self.sent.append((args, kwargs))


def make_stub_self():
    # torch tensor: kv_to_page_indices in the send path assumes one.
    req_to_token = torch.zeros((4, 4096), dtype=torch.int32)
    req_to_token[0, :512] = torch.arange(512, dtype=torch.int32) * PAGE
    queue = NS(codec_service=object(), kv_manager=RecorderKVManager())
    return NS(
        token_to_kv_pool_allocator=NS(
            page_size=PAGE,
            translate_kv_indices_for_transfer=lambda indices: indices,
        ),
        req_to_token_pool=NS(req_to_token=req_to_token),
        enable_staging=False,
        disagg_prefill_bootstrap_queue=queue,
        disagg_prefill_pending_chunk_rids=set(),
    ), queue


def make_req(sender):
    return NS(
        rid="pd-codec-regression",
        start_send_idx=0,
        extend_end=512,
        origin_input_ids=[0] * 512,
        bootstrap_host="10.0.0.9",
        bootstrap_room=7,
        kv=NS(req_pool_idx=0),
        disagg_kv_sender=sender,
    )


def t_send_kv_chunk_codec_branch_reads_queue():
    """Mid-chunk send with an active codec service must skip the native send
    without touching Scheduler-owned attributes; the rid still lands in the
    pending-chunk set."""
    stub, queue = make_stub_self()
    sender = StubSender()
    req = make_req(sender)
    SchedulerDisaggregationPrefillMixin._send_kv_chunk(stub, req, last_chunk=False)
    assert sender.sent == [], f"native send ran under codec: {sender.sent}"
    assert req.rid in stub.disagg_prefill_pending_chunk_rids
    assert req.start_send_idx == 512


def t_enqueue_aux_only_reads_queue_kv_manager():
    """The codec aux-only enqueue must reach the queue's kv_manager: empty KV
    indices, is_last_chunk, the sender's aux_index, and the room."""
    stub, queue = make_stub_self()
    sender = NS(aux_index=5)
    req = NS(rid="pd-codec-regression", bootstrap_room=7)
    SchedulerDisaggregationPrefillMixin._enqueue_codec_aux_only(stub, sender, req)
    calls = queue.kv_manager.calls
    assert len(calls) == 1, f"aux-only enqueue lost: {calls}"
    call = calls[0]
    assert call["bootstrap_room"] == 7
    assert call["is_last_chunk"] is True
    assert call["aux_index"] == 5
    assert call["state_indices"] is None
    assert len(call["kv_indices"]) == 0


def t_sink_contiguous_seq():
    """Sink tracks the highest contiguous landed wire seq per (request,
    rank): stalls at a hole, advances when it fills, isolated per rank."""
    from sglang.srt.disaggregation.codec.sink import MooncakeSink

    sink = MooncakeSink(pools=None, session_id="s",
                        dst_addrs=[0], dst_lengths=[0], register_at_start=False)

    def msg(rank, seq):
        return NS(request_id="pd-codec-contig", dst_rank=rank, wire_seq=seq)

    sink._mark_landed(msg(0, 1))
    assert sink.contiguous_seq("pd-codec-contig", 0) == -1  # hole at 0
    sink._mark_landed(msg(0, 0))
    assert sink.contiguous_seq("pd-codec-contig", 0) == 1
    sink._mark_landed(msg(0, 3))
    assert sink.contiguous_seq("pd-codec-contig", 0) == 1  # hole at 2
    sink._mark_landed(msg(0, 2))
    assert sink.contiguous_seq("pd-codec-contig", 0) == 3
    # Rank isolation: rank 1 untouched.
    assert sink.contiguous_seq("pd-codec-contig", 1) == -1
    # Unknown request: -1.
    assert sink.contiguous_seq("other", 0) == -1


def t_sink_drop_request_clears_seq_state():
    from sglang.srt.disaggregation.codec.sink import MooncakeSink

    sink = MooncakeSink(pools=None, session_id="s",
                        dst_addrs=[0], dst_lengths=[0], register_at_start=False)
    sink._mark_landed(NS(request_id="pd-codec-drop", dst_rank=0, wire_seq=0))
    sink._mark_landed(NS(request_id="pd-codec-keep", dst_rank=0, wire_seq=0))
    sink.drop_request("pd-codec-drop")
    assert sink.contiguous_seq("pd-codec-drop", 0) == -1
    assert sink.contiguous_seq("pd-codec-keep", 0) == 0


def t_grants_with_wait_retries_then_succeeds():
    from sglang.srt.disaggregation.codec.control import (
        GrantUnavailable,
        grants_with_wait,
    )

    calls = []

    class Control:
        def grants(self, room, request_id, packs_by_rank):
            calls.append(1)
            if len(calls) < 3:
                raise GrantUnavailable(room, 0, 0, 2)

    assert grants_with_wait(Control(), 7, "r", {0: [1, 2]}, timeout_s=1.0)
    assert len(calls) == 3, calls


def t_grants_with_wait_times_out():
    from sglang.srt.disaggregation.codec.control import (
        GrantUnavailable,
        grants_with_wait,
    )

    class Control:
        def grants(self, room, request_id, packs_by_rank):
            raise GrantUnavailable(room, 0, 0, 2)

    assert not grants_with_wait(Control(), 7, "r", {0: [1, 2]}, timeout_s=0.0)


def t_grants_with_wait_aborts_on_cancel():
    from sglang.srt.disaggregation.codec.control import (
        GrantUnavailable,
        grants_with_wait,
    )

    calls = []

    class Control:
        def grants(self, room, request_id, packs_by_rank):
            calls.append(1)
            raise GrantUnavailable(room, 0, 0, 2)

    assert not grants_with_wait(
        Control(), 7, "r", {0: [1, 2]}, timeout_s=10.0,
        should_abort=lambda: True)
    assert calls == [1], calls


def t_sink_room_counts_and_callback():
    from sglang.srt.disaggregation.codec.sink import MooncakeSink

    sink = MooncakeSink(pools=None, session_id="s", dst_addrs=[0],
                        dst_lengths=[0], register_at_start=False)
    events = []
    sink.set_settle_callback(
        lambda rid, rank, ok, reason: events.append((rid, rank, ok, reason)))
    msg = NS(request_id="7", dst_rank=0, wire_seq=0, payload_digest=1,
             epoch=1)
    sink._track(10, msg, [1])
    assert sink.room_counts("7", 0)["submitted"] == 1
    sink._settle(msg, True)
    assert sink.room_counts("7", 0)["settled"] == 1
    assert events[-1] == ("7", 0, True, None)
    sink._settle(msg, False, "boom")
    assert sink.room_counts("7", 0)["failed"] == 1
    sink.drop_request("7")
    assert sink.room_counts("7", 0) == {
        "submitted": 0, "settled": 0, "failed": 0}


def t_selection_switches_only_manager_sender():
    from sglang.srt.disaggregation.utils import (
        KVClassType,
        TransferBackend,
        get_kv_class,
    )
    from sglang.srt.disaggregation.mooncake.conn import (
        MooncakeKVBootstrapServer,
        MooncakeKVManager,
        MooncakeKVSender,
    )
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(
        disaggregation_mode="prefill", pd_data_plane="native"
    ):
        assert get_kv_class(
            TransferBackend.MOONCAKE, KVClassType.MANAGER
        ) is MooncakeKVManager
        assert get_kv_class(
            TransferBackend.MOONCAKE, KVClassType.SENDER
        ) is MooncakeKVSender
    with get_context().override_server_args(
        disaggregation_mode="prefill", pd_data_plane="codec-staging"
    ):
        from sglang.srt.disaggregation.codec.backend import (
            CodecStagingKVManager,
            CodecStagingKVSender,
        )
        assert get_kv_class(
            TransferBackend.MOONCAKE, KVClassType.MANAGER
        ) is CodecStagingKVManager
        assert get_kv_class(
            TransferBackend.MOONCAKE, KVClassType.SENDER
        ) is CodecStagingKVSender


def t_staging_grant_plan_sequential():
    from sglang.srt.disaggregation.codec.data_plane import (
        CodecStagingDataPlane,
    )
    from sglang.srt.disaggregation.codec.pack import HEADER_SIZE

    packs = [NS(payload_bytes=64), NS(payload_bytes=128)]
    plan = CodecStagingDataPlane._grant_plan(1000, 1000, packs)
    assert plan == (
        [1000, 1000 + HEADER_SIZE + 64],
        [HEADER_SIZE + 64, HEADER_SIZE + 128],
    ), plan
    assert CodecStagingDataPlane._grant_plan(1000, 100, packs) is None


for name, fn in (("staging: sequential grant plan", t_staging_grant_plan_sequential),
                 ("selection: only manager/sender switch", t_selection_switches_only_manager_sender),
                 ("sink: room counts and settle callback", t_sink_room_counts_and_callback),
                 ("send_kv_chunk codec branch reads the queue", t_send_kv_chunk_codec_branch_reads_queue),
                 ("aux-only enqueue reads the queue's kv_manager", t_enqueue_aux_only_reads_queue_kv_manager),
                 ("sink: contiguous landed seq tracking", t_sink_contiguous_seq),
                 ("sink: drop_request clears seq state", t_sink_drop_request_clears_seq_state),
                 ("grants: wait retries then succeeds", t_grants_with_wait_retries_then_succeeds),
                 ("grants: wait times out", t_grants_with_wait_times_out),
                 ("grants: wait aborts on cancel", t_grants_with_wait_aborts_on_cancel)):
    check(name, fn)
print()
total = 10
print("VERDICT:", "FAIL" if fails else f"PASS ({total}/{total})")
sys.exit(1 if fails else 0)
