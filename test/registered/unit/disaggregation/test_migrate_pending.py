"""The hand-over of requests that wait for their KV (srt/disaggregation/migrate.py with
SGLANG_PD_REQUEST_MIGRATION_PENDING=1), on test_migrate.py's engines. A decode engine's two queues hold the engine's
own ``DecodeRequest`` entries in the engine's own request lists, and an entry's rows are given back by the transfer
queue's own release (``DecodeTransferQueue._defer_release`` / ``_do_release``); the KV receiver and the KV manager
are stand-ins that record what a hand-over does to them.
"""

import contextlib
import os
import threading
import time
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import test_migrate as tm
import torch

from sglang.srt.disaggregation import migrate
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import (
    DecodeRequest,
    DecodeTransferQueue,
)
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import MigrateRequestsReqOutput
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import enter_scope

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PENDING, PROMPT, SCRIPT = migrate.PENDING_ENV, tm.PROMPT, tm.SCRIPT


class Engine(tm.Engine):
    """tm.Engine whose transfer queue is a ``Transfer``."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.s.disagg_decode_transfer_queue = Transfer(self.s)
        self.s.disagg_decode_prealloc_queue.kv_manager.__dict__.update(
            request_status={},
            defer_decode_allocation=False,
            waiting_timeout=1000,
            enable_deferred_decode_kv_release=True,
            cleared=[],
            acked=set(),  # the rooms whose release or abort the prefill engine has acknowledged
        )
        mgr = self.s.disagg_decode_prealloc_queue.kv_manager
        mgr.clear_deferred_abort_state = mgr.cleared.append
        mgr.is_abort_release_safe = lambda room, required: room in mgr.acked
        # the replies the scheduler sends after the command's handler has returned (Scheduler.send_control_output)
        self.replies = []
        self.s.send_control_output = lambda output, recv_req: self.replies.append(
            output
        )


class CommitQueue(DecodeTransferQueue):
    """The engine's transfer queue as far as it commits a transfer to its request."""

    def __init__(self):
        pass


class Receiver:
    """common/conn.py CommonKVReceiver as far as a hand-over goes. ``can_release_claim``: whether the prefill
    engine keeps a request whose receiver gives its room up; ``sent``: what goes to that engine; ``on_release``:
    what that engine does when it is told the room is given up."""

    can_release_claim, prefill_dp_rank = True, 5

    def __init__(self, mgr, room, status):
        self.kv_mgr, self.room, self.calls, self.sent = mgr, room, [], []
        self.abort_notified, self.bootstrap_infos = False, [{}]
        self.on_release = lambda: mgr.acked.add(room)
        mgr.request_status[room] = status

    # Failed here, and ABORT to the prefill engine unless it has been told
    def abort(self):
        self.calls.append("abort")
        self.kv_mgr.request_status[self.room] = KVPoll.Failed
        if not self.abort_notified:
            self.sent.append("ABORT")
        self.abort_notified = True

    def release_claim(self):  # ABORT with keep to the prefill engine, nothing here
        self.calls.append("release")
        self.sent.append("ABORT keep")
        self.abort_notified = True
        self.on_release()

    def end_room(self):  # the plain ABORT, for a room that is no longer this receiver's
        self.sent.append("ABORT end")

    def failure_exception(self):  # the room and its failure record go, and it raises
        self.calls.append("failure")
        self.kv_mgr.request_status.pop(self.room, None)
        raise RuntimeError("Aborted by AbortReq.")

    def clear(self):
        self.calls.append("clear")
        self.kv_mgr.request_status.pop(self.room, None)


class Transfer:
    """disaggregation/decode.py DecodeTransferQueue as far as a hand-over goes: its two lists and, the engine's
    own, its two ways to give an entry's rows back."""

    _defer_release = DecodeTransferQueue._defer_release
    _do_release = DecodeTransferQueue._do_release
    _required_abort_acks = DecodeTransferQueue._required_abort_acks
    _is_host_destination = DecodeTransferQueue._is_host_destination
    _unregister_staging_room = DecodeTransferQueue._unregister_staging_room
    request_lists = DecodeTransferQueue.request_lists

    def __init__(self, scheduler):
        self.queue = IndexedReqList(
            ListKind.PD_RECEIVING, req_of=lambda entry: entry.req
        )
        self._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda held: held[0].req
        )
        self.enable_deferred_kv_release, self.deferred_kv_release_timeout = True, 30.0
        self.enable_host_receive = self.enable_staging = False
        self.request_retirer = scheduler.request_retirer
        self.cleaned, self.slots = (
            [],
            [],
        )  # entries whose prefetch was cleaned; slots given back
        self.metadata_buffers = NS(clear_slot=lambda idx: None)
        self.req_to_metadata_buffer_idx_allocator = NS(free=self.slots.append)

    def _clean_hicache_prefetch_resources(self, entry):
        self.cleaned.append(entry)

    @property
    def held(self):
        """The entries whose rows wait for the prefill engine to be done with them."""
        return [held[0] for held in self._deferred_releases.items()]


def waiting(
    a, rid, published=True, status=KVPoll.WaitingForInput, entry=None, sp=None, **more
):
    """A request of A that waits for its KV: in the transfer queue (its rows allocated and given to the prefill
    engine), or not yet that far, in the preallocation queue."""
    mgr = a.s.disagg_decode_prealloc_queue.kv_manager
    req = tm.request(
        rid,
        tm.sampling(**(sp or {})),
        bootstrap_room=1000 + len(mgr.request_status),
        **more,
    )
    req.lock = f"lock-{rid}" if published else None
    decode_req = DecodeRequest(
        req=req,
        kv_receiver=Receiver(mgr, req.bootstrap_room, status),
        waiting_for_input=True,
        metadata_buffer_index=7 if published else -1,
    )
    for name, value in (entry or {}).items():
        setattr(decode_req, name, value)
    move(
        [decode_req],
        (
            a.s.disagg_decode_transfer_queue
            if published
            else a.s.disagg_decode_prealloc_queue
        ).queue,
    )
    return decode_req


def queues(a):
    return (
        [r.rid for r in a.s.disagg_decode_transfer_queue.queue],
        [r.rid for r in a.s.disagg_decode_prealloc_queue.queue],
    )


def out(a, command):
    """A's reply to the command: the handler's, or, when it offered waiting requests, the one A sends some turns of
    its loop later. Of those turns only the look at the answers is run here, so what the relays posted is still to
    be delivered, as the tests below expect."""
    reply = migrate.migrate_out(a.s, command)
    if reply is None:
        relays = a.s._pd_migrate_relays
        tm.wait(lambda: migrate._settle(a.s, relays) or a.replies)
        reply = a.replies.pop()
    return reply


def relay_of(a, rid):
    return next(relay for relay in a.relays if relay.req.rid == rid)


def finish_all(a):
    for relay in a.relays:
        tm.finish(a, relay)


def without_kv(breaks=lambda: False):
    """``migrate._stream`` to a target that takes the request and has no KV for it yet (test_migrate.py's engine
    has it, and the first token, as soon as it has the request): it answers and is silent, until its stream
    ``breaks``."""

    @contextlib.contextmanager
    def stream(url, payload, headers, idle):
        def lines():
            while not breaks():
                time.sleep(0.001)
                yield b""
            raise ConnectionError("reset")

        yield lines()

    return stream


class Case(tm.Case):
    def setUp(self):
        super().setUp()
        enter_scope(self, mock.patch.dict(os.environ, {PENDING: "1"}))


class EngineA(Case):
    def test_without_the_switch_a_waiting_request_stays(self):
        del os.environ[PENDING]
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        kept = [waiting(a, "sent"), waiting(a, "unsent", published=False)]
        a.run(tm.request("run"), until=3)
        reply = out(a, tm.command(b))
        self.assertEqual(
            (reply.migrated, reply.pending_migrated, reply.skipped), (["run"], [], {})
        )
        self.assertEqual(queues(a), (["sent"], ["unsent"]))
        self.assertEqual([e.kv_receiver.calls for e in kept], [[], []])
        self.assertEqual([p["rid"] for _, p in tm.POSTS], ["m1-run"])
        self.assertNotIn(
            "pending_migrated", migrate.merge([reply])
        )  # the reply is the one it was
        finish_all(a)

    def test_a_waiting_request_goes_and_the_client_gets_the_stream_it_would_have_got(
        self,
    ):
        for sp in (dict(max_new_tokens=12), dict(max_new_tokens=40, stop=["w7 w8"])):
            for deferred in (True, False):
                with self.subTest(sp=sp, deferred=deferred):
                    tm.ENGINES.clear(), tm.POSTS.clear(), tm.IDLE.clear()
                    want = tm.view(tm.alone(tm.sampling(**sp)))
                    a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
                    transfer, mgr = (
                        a.s.disagg_decode_transfer_queue,
                        a.s.disagg_decode_prealloc_queue.kv_manager,
                    )
                    transfer.enable_deferred_kv_release = deferred
                    entry = waiting(a, "r", sp=sp)
                    req, kv, receiver = entry.req, entry.req.kv, entry.kv_receiver
                    reply = out(a, tm.command(b))
                    self.assertEqual(
                        (
                            reply.success,
                            reply.migrated,
                            reply.pending_migrated,
                            reply.skipped,
                        ),
                        (True, ["r"], ["r"], {}),
                    )
                    self.assertEqual(queues(a), ([], []))
                    # the prefill engine is told the room is given up and nothing more, and this engine's room goes
                    self.assertEqual(
                        (receiver.sent, receiver.calls[:3], mgr.request_status),
                        (["ABORT keep"], ["release", "abort", "failure"], {}),
                    )
                    relay = relay_of(a, "r")
                    # the rows stay with the request and the queue's entry until the prefill engine writes
                    # them no more; the client's stream goes on as a twin that holds nothing
                    self.assertEqual(
                        (
                            entry.req is req,
                            req.kv is kv,
                            req.lock,
                            transfer.cleaned,
                        ),
                        (True, True, "lock-r", [entry]),
                    )
                    self.assertEqual(
                        (
                            relay.req is req,
                            relay.req.kv is kv,
                            relay.req.kv.holds_kv,
                            relay.req.lock,
                        ),
                        (False, False, False, None),
                    )
                    self.assertEqual(
                        (transfer.held, req.send_via),
                        ([entry] * deferred, "migrate_out"),
                    )
                    self.assertEqual(
                        (req.exit_via, transfer.slots),
                        (None, []) if deferred else ("release", [7]),
                    )
                    if deferred:  # the prefill engine's acknowledgement, or the timeout
                        self.assertFalse(
                            a.s.is_fully_idle()
                        )  # rows still held: not idle, no role switch
                        held = next(transfer._deferred_releases.items())
                        self.assertEqual((held[3], held[4]), (7, 1))
                        transfer._do_release(entry, held[3])
                    self.assertEqual(
                        (
                            req.exit_via,
                            req.owner_list,
                            transfer.slots,
                            transfer.held,
                        ),
                        ("release", None, [7], []),
                    )
                    self.assertEqual(
                        (mgr.cleared, entry.kv_receiver),
                        ([req.bootstrap_room], None),
                    )
                    tm.finish(a, relay)
                    self.assertEqual(
                        tm.view(a), want
                    )  # ids, text, finish, usage (cached tokens too), worker
                    self.assertEqual(
                        (list(a.clients), a.clients["r"].retractions), (["r"], 0)
                    )
                    self.assertEqual(
                        (relay.req.owner_list, relay.req.send_via), (None, "stream")
                    )
                    self.assertTrue(a.s.is_fully_idle() and not migrate.relaying(a.s))
                    # B got the prompt alone with the request's room, and asked the prefill engine for nothing
                    body = tm.POSTS[0][1]
                    self.assertEqual(
                        (
                            body["rid"],
                            body["input_ids"],
                            body["pd_migrate_adopt"],
                            body["bootstrap_room"],
                            body["disagg_prefill_dp_rank"],
                        ),
                        ("m1-r", PROMPT, True, req.bootstrap_room, 5),
                    )
                    self.assertNotIn("pd_migrate_resume_ids", body)
                    self.assertEqual((b.asked, b.recomputed), ([], [len(PROMPT)]))
                    self.assertEqual(
                        tm.IDLE, [1060]
                    )  # it may be silent for as long as a request waits for its KV

    def test_the_loop_turns_while_a_target_answers(self):
        """The command's handler returns at once and the engine's other requests go on; the reply comes when the
        target has answered and the prefill engine has acknowledged that the room is given up."""
        answer = threading.Event()

        @contextlib.contextmanager
        def slow(url, payload, headers, idle):
            answer.wait(tm.PATIENCE)
            with tm.post_stream(url, payload, headers, idle) as lines:
                yield lines

        enter_scope(self, mock.patch.object(migrate, "_stream", slow))
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        entry = waiting(a, "r")
        receiver, mgr = entry.kv_receiver, a.s.disagg_decode_prealloc_queue.kv_manager
        receiver.on_release = lambda: None  # the acknowledgement comes below
        a.admit(tm.request("run"))
        had, began = len(a.clients["run"].ids), time.monotonic()
        self.assertIsNone(migrate.migrate_out(a.s, tm.command(b, rids=["r"])))
        self.assertLess(time.monotonic() - began, 1)
        for _ in range(
            3
        ):  # turns of the loop: the running request gets its tokens, the offered one waits on
            a.ingest(), a.step()
        self.assertEqual(
            (len(a.clients["run"].ids), a.replies, queues(a), entry.kv_receiver.calls),
            (had + 3, [], (["r"], []), []),
        )
        self.assertTrue(migrate.relaying(a.s))  # the loop polls for the answer
        # a second command meanwhile does not offer the request again
        again = migrate.migrate_out(a.s, tm.command(b, rids=["r"]))
        self.assertIn("not answered yet", again.skipped["r"])
        answer.set()
        # the target has answered: the room is given up, and the request waits here for the acknowledgement
        tm.wait(lambda: a.ingest() or receiver.calls)
        a.ingest()
        self.assertEqual(
            (receiver.sent, receiver.calls, a.replies, queues(a)),
            (["ABORT keep"], ["release"], [], (["r"], [])),
        )
        mgr.acked.add(receiver.room)
        tm.wait(lambda: a.ingest() or a.replies)
        reply = a.replies.pop()
        self.assertEqual((reply.migrated, reply.pending_migrated), (["r"], ["r"]))
        self.assertEqual((queues(a), a.s._pd_migrate_relays.commands), (([], []), []))
        finish_all(a)
        self.assertEqual(
            (a.clients["r"].ids, a.clients["r"].finish["type"]),
            (SCRIPT[:12], "length"),
        )

    def test_a_request_whose_kv_arrives_before_the_answer_stays(self):
        answer = threading.Event()

        @contextlib.contextmanager
        def slow(url, payload, headers, idle):
            answer.wait(tm.PATIENCE)
            with tm.post_stream(url, payload, headers, idle) as lines:
                yield lines

        enter_scope(self, mock.patch.object(migrate, "_stream", slow))
        for arrives, text in (
            ("status", "its KV has arrived"),
            ("batch", "waits for its KV no more"),
        ):
            with self.subTest(arrives=arrives):
                self.setUp()
                answer.clear()
                a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
                entry = waiting(a, "r")
                req, mgr = entry.req, a.s.disagg_decode_prealloc_queue.kv_manager
                receiver = entry.kv_receiver
                self.assertIsNone(migrate.migrate_out(a.s, tm.command(b)))
                if arrives == "status":
                    mgr.request_status[req.bootstrap_room] = KVPoll.Success
                else:  # the loop has put it in a batch
                    move([req], a.s.running_reqs)
                answer.set()
                tm.wait(lambda: a.ingest() or a.replies)
                reply = a.replies.pop()
                self.assertEqual((reply.migrated, reply.pending_migrated), ([], []))
                self.assertIn(text, reply.skipped["r"])
                # it is this engine's as before, and B is told to drop its copy
                self.assertEqual(
                    (entry.req is req, receiver.calls, migrate.relaying(a.s)),
                    (True, [], False),
                )
                tm.wait(lambda: b.aborted == ["m1-r"])
                a.ingest()  # what B streamed for it goes nowhere
                self.assertEqual(a.clients, {})

    def test_running_and_waiting_requests_are_told_apart_in_the_reply(self):
        a, targets = (
            Engine(30000, SCRIPT),
            [Engine(30001 + i, SCRIPT) for i in range(3)],
        )  # an engine of the test turns in its one relay's thread
        (
            waiting(a, "w1"),
            waiting(a, "w2"),
            waiting(a, "kept", return_logprob=True),
        )
        a.run(tm.request("run", tm.sampling(min_new_tokens=5)), until=3)
        reply = out(a, tm.command(*targets))
        self.assertEqual(
            (reply.migrated, reply.pending_migrated, list(reply.skipped)),
            (["run", "w1", "w2"], ["w1", "w2"], ["kept"]),
        )
        Reply = MigrateRequestsReqOutput
        merged = migrate.merge(
            [
                reply,
                Reply(
                    success=True,
                    message="ok",
                    migrated=["x", "y"],
                    pending_migrated=["y"],
                ),
            ]
        )
        self.assertEqual(
            (merged["migrated"], merged["pending_migrated"]),
            (["run", "w1", "w2", "x", "y"], ["w1", "w2", "y"]),
        )
        finish_all(a)
        self.assertEqual(
            {rid: c.ids for rid, c in a.clients.items()},
            {rid: SCRIPT[:12] for rid in ("run", "w1", "w2")},
        )

    def test_what_waits_on(self):
        a, b, c = Engine(30000, SCRIPT), Engine(30001, SCRIPT), Engine(30002, SCRIPT)
        stays = {
            "arrived": dict(status=KVPoll.Success),
            "failed": dict(status=KVPoll.Failed),
            "aborting": dict(to_finish=FINISH_ABORT()),
            "warmup": dict(bootstrap_host="2.2.2.2"),
            "whole": dict(stream=False),
            "host": dict(entry=dict(host_staged=True)),
            "unpublished": dict(entry=dict(awaiting_publish=True)),
            "held": dict(entry=dict(pending_metadata=(None, (), {}))),
            "grammar": dict(grammar=object()),
            "early": dict(published=False, entry=dict(waiting_for_input=False)),
        }
        entries = [waiting(a, rid, **more) for rid, more in stays.items()]
        waiting(a, "mamba", published=False).req.kv.mamba_pool_idx = 3
        # queued for the metadata sender's thread, which has not begun to send its rows
        waiting(a, "queued").kv_receiver._sent_metadata = None
        waiting(a, "other"), waiting(a, "ok")
        before = queues(a)
        reply = out(a, tm.command(b, rids=["ok", "grammar", "gone"]))
        self.assertEqual(
            (reply.migrated, reply.pending_migrated, list(reply.skipped)),
            (["ok"], ["ok"], ["grammar"]),
        )
        reply = out(a, tm.command(c))
        self.assertEqual(
            (reply.pending_migrated, sorted(reply.skipped)),
            (["other"], sorted([*stays, "mamba", "queued"])),
        )
        for rid, text in (
            ("arrived", "has arrived"),
            ("whole", "not a streaming request"),
            ("early", "handshake"),
            ("failed", "aborted"),
            ("warmup", "no prefill engine"),
            ("host", "host memory"),
            ("mamba", "Mamba"),
            ("unpublished", "not given to the prefill engine"),
            ("held", "not given to the prefill engine"),
            ("queued", "not given to the prefill engine"),
        ):
            self.assertIn(text, reply.skipped[rid])
        self.assertEqual(
            queues(a), ([r for r in before[0] if r not in ("ok", "other")], before[1])
        )
        self.assertEqual([e.kv_receiver.calls for e in entries], [[]] * len(entries))
        self.assertEqual([p["rid"] for _, p in tm.POSTS], ["m1-ok", "m1-other"])
        finish_all(a)

        # an engine whose ranks share its requests, one that allocates only when the prefill is done, a rank without the socket
        def widths(**more):  # the engine's ranks, as migrate.py reads them
            ranks = NS(**{"pp_size": 1, "attn_tp_size": 1, "attn_cp_size": 1, **more})
            return mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=ranks
            )

        for arrange, text in (
            (lambda a: widths(attn_tp_size=2), "share"),
            (lambda a: widths(attn_cp_size=2), "share"),
            (
                lambda a: setattr(
                    a.s.disagg_decode_prealloc_queue.kv_manager,
                    "defer_decode_allocation",
                    True,
                ),
                "prefill_complete",
            ),
            (
                lambda a: setattr(a.s.ipc_channels.send_to_detokenizer, "socket", None),
                "share",
            ),
        ):
            with self.subTest(text=text):
                self.setUp()
                a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
                entry = waiting(a, "r")
                with arrange(a) or contextlib.nullcontext():
                    reply = out(a, tm.command(b))
                self.assertEqual(
                    (
                        reply.migrated,
                        reply.pending_migrated,
                        queues(a),
                        entry.kv_receiver.calls,
                        tm.POSTS,
                    ),
                    ([], [], (["r"], []), [], []),
                )
                self.assertIn(text, reply.skipped["r"])

    def test_a_request_no_target_takes_stays_as_it_is(self):
        def down(b):
            tm.DOWN.add(b.url)

        def says_no(b):  # in the stream, after its HTTP status
            b.error = f"pd_migrate_adopt needs {PENDING}=1 on this engine and no pd_migrate_resume_ids"

        def silent(b):
            @contextlib.contextmanager
            def never(url, payload, headers, idle):
                time.sleep(0.5)
                yield []

            enter_scope(self, mock.patch.object(migrate, "_stream", never))
            enter_scope(self, mock.patch.object(migrate, "ANSWER_TIMEOUT_S", 0.05))

        for breaks, text in (
            (down, "refused the connection"),
            (says_no, "pd_migrate_adopt needs"),
            (silent, "no answer"),
        ):
            with (
                self.subTest(breaks=breaks.__name__),
                self.assertLogs(migrate.logger, "WARNING") as logged,
            ):
                self.setUp()
                a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
                entry = waiting(a, "r")
                req, kv, mgr = (
                    entry.req,
                    entry.req.kv,
                    a.s.disagg_decode_prealloc_queue.kv_manager,
                )
                breaks(b)
                reply = out(a, tm.command(b))
                self.assertEqual(
                    (reply.success, reply.migrated, reply.pending_migrated),
                    (True, [], []),
                )
                self.assertIn(text, reply.skipped["r"])
                self.assertIn(b.url, reply.skipped["r"])
                self.assertIn("stays", logged.output[0])
                # it waits on as it did: in its queue, with its receiver, its rows and its room, which is still
                # this engine's to receive: nothing goes to the prefill engine
                self.assertEqual(queues(a), (["r"], []))
                receiver = entry.kv_receiver
                self.assertEqual(
                    (entry.req is req, req.kv is kv, receiver.calls, receiver.sent),
                    (True, True, [], []),
                )
                self.assertEqual(
                    (mgr.request_status, req.exit_via, req.send_via),
                    ({req.bootstrap_room: KVPoll.WaitingForInput}, None, None),
                )
                transfer = a.s.disagg_decode_transfer_queue
                self.assertEqual(
                    (
                        transfer.held,
                        transfer.slots,
                        migrate.relaying(a.s),
                        a.clients,
                    ),
                    ([], [], False, {}),
                )
                tm.wait(
                    lambda: b.aborted == ["m1-r"]
                )  # and B is told to drop what it may have of it
                a.ingest()  # what the relay that failed posted goes nowhere
                self.assertEqual((a.clients, queues(a)), ({}, (["r"], [])))
        # two targets, one of them down: what was offered to it stays, and goes with a later command
        self.setUp()
        a, b, c, d = (
            Engine(30000, SCRIPT),
            Engine(30001, SCRIPT),
            Engine(30002, SCRIPT),
            Engine(30003, SCRIPT),
        )
        waiting(a, "r1"), waiting(a, "r2")
        tm.DOWN.add(b.url)
        with self.assertLogs(migrate.logger, "WARNING"):
            reply = out(a, tm.command(b, c))
        self.assertEqual(
            (reply.pending_migrated, list(reply.skipped)), (["r2"], ["r1"])
        )
        self.assertEqual(queues(a), (["r1"], []))
        # the next command comes before the loop has looked at what the first relay of r1 posted: its
        # failure is not taken for the second relay's
        self.assertEqual(out(a, tm.command(d, b)).pending_migrated, ["r1"])
        finish_all(a)
        self.assertEqual(
            [
                (a.clients[rid].ids, a.clients[rid].finish["type"])
                for rid in ("r1", "r2")
            ],
            [(SCRIPT[:12], "length")] * 2,
        )

    def test_a_target_that_fails_after_it_took_the_request_ends_it_with_an_error(self):
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        entry = waiting(a, "r")
        b.permits = threading.Semaphore(
            0
        )  # B has the request and is at its first decode step
        self.assertEqual(out(a, tm.command(b)).pending_migrated, ["r"])
        tm.wait(lambda: b.parked)
        b.cut_after = 1
        b.open()
        finish_all(a)
        c = a.clients["r"]
        self.assertEqual(
            (c.finish["type"], c.finish["status_code"], c.ids),
            ("abort", 502, SCRIPT[:2]),
        )
        # it had left: as any relay that fails. The target had its KV, so the prefill engine is done with the room
        # and is told nothing more.
        self.assertEqual(
            (queues(a), entry.kv_receiver.calls, entry.kv_receiver.sent),
            (([], []), ["release", "abort", "failure"], ["ABORT keep"]),
        )

    def test_a_request_the_prefill_engine_was_done_with_stays(self):
        """The prefill engine finished the room for A just before A gave it up: its Success is in ahead of its
        acknowledgement, and the request stays like any whose KV has arrived."""
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        entry = waiting(a, "r")
        receiver, mgr = entry.kv_receiver, a.s.disagg_decode_prealloc_queue.kv_manager

        def done_first():
            mgr.request_status[receiver.room] = KVPoll.Success
            mgr.acked.add(receiver.room)

        receiver.on_release = done_first
        reply = out(a, tm.command(b))
        self.assertEqual((reply.migrated, reply.pending_migrated), ([], []))
        self.assertIn("its KV has arrived", reply.skipped["r"])
        self.assertEqual(
            (queues(a), receiver.calls, migrate.relaying(a.s), a.clients),
            ((["r"], []), ["release"], False, {}),
        )
        tm.wait(lambda: b.aborted == ["m1-r"])  # B drops its copy

    def test_a_target_that_fails_with_the_room_leaves_the_next_one_to_ask_anew(self):
        """The room is the failed target's at the prefill engine, as far as A can tell: the next target gets a
        room of its own and asks the prefill engine for the KV, whether A has left yet or still waits for the
        prefill engine's acknowledgement. The request that engine keeps for the old room is ended: no engine
        comes for it."""
        want = tm.view(tm.alone(tm.sampling()))
        enter_scope(self, mock.patch.object(migrate, "RELEASE_TIMEOUT_S", 0.3))
        for left in (True, False):
            with self.subTest(left=left):
                self.setUp()
                a, b, c = (
                    Engine(30000, SCRIPT),
                    Engine(30001, SCRIPT),
                    Engine(30002, SCRIPT),
                )
                entry = waiting(a, "r")
                room, receiver = entry.req.bootstrap_room, entry.kv_receiver
                if not left:
                    receiver.on_release = lambda: None

                @contextlib.contextmanager
                def answers_and_fails(url, payload, headers, idle):
                    target = url[: -len("/generate")]
                    tm.POSTS.append((target, dict(payload)))
                    if target != b.url:
                        yield tm.ENGINES[target].generate(payload)
                        return

                    def lines():
                        tm.wait(lambda: a.relays if left else receiver.calls)
                        raise ConnectionError("reset")
                        yield

                    yield lines()

                with mock.patch.object(migrate, "_stream", answers_and_fails):
                    self.assertEqual(out(a, tm.command(b, c)).pending_migrated, ["r"])
                    finish_all(a)
                (first_target, first), (second_target, second) = tm.POSTS
                self.assertEqual((first_target, second_target), (b.url, c.url))
                self.assertEqual(
                    (first["pd_migrate_adopt"], first["bootstrap_room"]), (True, room)
                )
                self.assertEqual(
                    (second.get("pd_migrate_adopt"), second["pd_migrate_resume_ids"]),
                    (None, []),
                )
                self.assertNotIn(second["bootstrap_room"], (room, None, 0))
                self.assertEqual(c.recomputed, [len(PROMPT)])
                self.assertEqual(tm.view(a), want)
                self.assertEqual(receiver.sent, ["ABORT keep", "ABORT end"])

    def test_a_request_that_fails_after_it_left_with_its_room_is_ended_at_the_prefill_engine(
        self,
    ):
        """B's stream breaks while A gives the room up: the relay has ended, so no other target is asked, and the
        request, which leaves all the same, fails here. The prefill engine must not keep it for a receiver that
        never comes."""
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        receiver = waiting(a, "r").kv_receiver
        broke = threading.Event()

        def breaks_first():
            broke.set()
            tm.wait(lambda: not a.s._pd_migrate_relays.events.empty())
            receiver.kv_mgr.acked.add(receiver.room)

        receiver.on_release = breaks_first
        with mock.patch.object(migrate, "_stream", without_kv(broke.is_set)):
            self.assertEqual(out(a, tm.command(b)).pending_migrated, ["r"])
            finish_all(a)
        finish = a.clients["r"].finish
        self.assertEqual((finish["type"], finish["status_code"]), ("abort", 502))
        self.assertEqual(receiver.sent, ["ABORT keep", "ABORT end"])

    def test_a_request_that_ends_here_after_it_gave_its_room_up_is_ended_at_the_prefill_engine(
        self,
    ):
        """While A waits for the prefill engine's acknowledgement the client goes away. A's abort reaches that
        engine no more (it was told the room is given up) and B's keeps the request there."""
        enter_scope(self, mock.patch.object(migrate, "RELEASE_TIMEOUT_S", 0.05))
        enter_scope(self, mock.patch.object(migrate, "_stream", without_kv()))
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        receiver = waiting(a, "r").kv_receiver
        # no acknowledgement, and the request is aborted here
        receiver.on_release = receiver.abort
        reply = out(a, tm.command(b))
        self.assertEqual(
            (reply.migrated, reply.skipped), ([], {"r": "it is being aborted"})
        )
        self.assertEqual(receiver.sent, ["ABORT keep", "ABORT end"])
        tm.wait(lambda: b.aborted == ["m1-r"])  # B drops its copy

    def test_a_request_that_cannot_leave_with_its_room_stays(self):
        """The reply says why, and nothing goes to the target or to the prefill engine, where the request is not
        aborted."""
        for why, case in (
            ("the prefill engine has no row of it yet", "row"),
            ("its target is this engine", "target"),
            ("its prefill engine is no longer this engine's", "prefill"),
            ("its room at the prefill engine cannot be handed on", "keeps"),
        ):
            with self.subTest(case=case):
                self.setUp()
                a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
                entry = waiting(a, "r", published=case != "row")
                req, receiver = entry.req, entry.kv_receiver
                if case == "prefill":
                    a.s.disagg_decode_prealloc_queue.kv_manager.prefill_info_table.clear()
                receiver.can_release_claim = case != "keeps"
                before = queues(a)
                reply = out(a, tm.command(a if case == "target" else b))
                self.assertEqual(
                    (reply.success, reply.migrated, reply.pending_migrated),
                    (True, [], []),
                )
                self.assertEqual(reply.skipped, {"r": why})
                self.assertEqual(
                    (queues(a), entry.req is req, receiver.calls, receiver.sent),
                    (before, True, [], []),
                )
                self.assertEqual((tm.POSTS, migrate.relaying(a.s)), ([], False))

    def test_a_request_resumed_here_goes_on_with_the_tokens_it_has(self):
        """One handed to this engine that waits for the KV this engine asked the prefill engine to recompute. The
        next target asks anew, under a room of its own and with the request's tokens, and this engine's call ends
        at the prefill engine with a plain abort: no router waits for it."""
        # resumed from three tokens; handed over before its first
        for ids in (SCRIPT[:3], []):
            with self.subTest(ids=ids):
                self.setUp()
                b, c = Engine(30001, SCRIPT), Engine(30002, SCRIPT)
                entry = waiting(
                    b,
                    "m1-r",
                    entry=dict(is_rebootstrap=True),
                    pd_migrate_resume_ids=list(ids),
                )
                req, receiver = entry.req, entry.kv_receiver
                self.assertTrue(migrate.resume_in(b.s, req))
                reply = out(b, tm.command(c))
                self.assertEqual(
                    (reply.migrated, reply.pending_migrated, reply.skipped),
                    (["m1-r"], ["m1-r"], {}),
                )
                # the room is not given up for the target: this engine's call for it ends at the prefill engine,
                # and the rows wait for that engine's acknowledgement as an aborted receive's do
                self.assertEqual(
                    (receiver.sent, receiver.calls[:2]),
                    (["ABORT"], ["abort", "failure"]),
                )
                transfer = b.s.disagg_decode_transfer_queue
                self.assertEqual((queues(b), transfer.held), (([], []), [entry]))
                body = tm.POSTS[0][1]
                self.assertEqual(
                    (
                        body["rid"],
                        body["pd_migrate_resume_ids"],
                        "pd_migrate_adopt" in body,
                    ),
                    ("m2-r", ids, False),
                )
                self.assertNotIn(body["bootstrap_room"], (req.bootstrap_room, None, 0))
                finish_all(b)
                # the target had the prefill engine recompute the prompt and all but the last token, and this
                # engine streams what comes after the tokens the request had
                self.assertEqual(c.recomputed, [len(PROMPT) + max(len(ids) - 1, 0)])
                client = b.clients["m1-r"]
                self.assertEqual(
                    (client.ids, client.finish["type"]),
                    (SCRIPT[len(ids) : 12], "length"),
                )
                self.assertFalse(migrate.relaying(b.s))

    def test_an_abort_ends_a_request_that_left_with_its_room_at_the_prefill_engine_too(
        self,
    ):
        """B's abort of its copy keeps the request at the prefill engine (B cannot tell whether the room is
        still A's), so A ends it there; not once B has its KV, when that engine is done with the room."""
        for has_kv in (False, True):
            with self.subTest(has_kv=has_kv):
                self.setUp()
                a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
                receiver = waiting(a, "r").kv_receiver
                b.permits = threading.Semaphore(0)
                stream = migrate._stream if has_kv else without_kv()
                with mock.patch.object(migrate, "_stream", stream):
                    out(a, tm.command(b))
                    if has_kv:
                        tm.wait(lambda: relay_of(a, "r").payload is None)
                    a.s.abort_request(tm.AbortReq(rid="r"))  # the client went away
                    tm.wait(lambda: b.aborted == ["m1-r"])
                self.assertEqual(
                    (a.clients["r"].finish["type"], migrate.relaying(a.s)),
                    ("abort", False),
                )
                self.assertEqual(
                    receiver.sent,
                    ["ABORT keep"] + ["ABORT end"] * (not has_kv),
                )
                b.open()

    def test_what_the_target_is_asked(self):
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        waiting(
            a,
            "r",
            sp=dict(
                max_new_tokens=40,
                min_new_tokens=10,
                sampling_seed=42,
                logit_bias={"7": 2.0},
            ),
        )
        out(a, tm.command(b))
        params = tm.POSTS[0][1]["sampling_params"]
        self.assertEqual(
            (
                params["max_new_tokens"],
                params["min_new_tokens"],
                params["sampling_seed"],
                params["logit_bias"],
            ),
            (40, 10, 42, {"7": 2.0}),
        )
        finish_all(a)


class EngineB(Case):
    def test_a_request_that_comes_with_its_room_is_a_new_one_whose_abort_keeps_it(self):
        b = Engine(30001, SCRIPT)
        req = tm.request(
            "m1-r", bootstrap_host=FAKE_BOOTSTRAP_HOST, pd_migrate_adopt=True
        )
        self.assertFalse(migrate.resume_in(b.s, req))  # no rebootstrap: the KV comes
        self.assertEqual((req.to_finish, req.pd_migrate_resumed_len), (None, None))
        # its receiver, and none after it, keeps the request at the prefill engine when it aborts
        prealloc = tm.PreallocQueue(NS())
        keeps = []
        for _ in range(2):
            prealloc.queue = IndexedReqList(
                ListKind.PD_PREALLOC, req_of=lambda entry: entry.req
            )
            receiver = prealloc._create_receiver_and_enqueue(req).kv_receiver
            keeps.append(getattr(receiver, "keep_on_abort", False))
        self.assertEqual(keeps, [True, False])
        # refused like a resumed request where it cannot continue, and by a front end without the switch
        req = tm.request("m1-r", pd_migrate_adopt=True, return_logprob=True)
        self.assertFalse(migrate.resume_in(b.s, req))
        self.assertIn("logprobs", req.to_finish.message)
        adopt = dict(pd_migrate_resume_ids=None, is_single=True, session_params=None)
        migrate.check_request(NS(pd_migrate_adopt=True, **adopt), tm.VOCAB)
        with self.assertRaisesRegex(ValueError, "pd_migrate_adopt"):
            migrate.check_request(
                NS(pd_migrate_adopt=True, **{**adopt, "pd_migrate_resume_ids": []}),
                tm.VOCAB,
            )
        del os.environ[PENDING]
        with self.assertRaisesRegex(ValueError, PENDING):
            migrate.check_request(NS(pd_migrate_adopt=True, **adopt), tm.VOCAB)

    def test_a_request_without_a_token_is_a_rebootstrap_with_nothing_to_replay(self):
        b = Engine(30001, SCRIPT)
        req = tm.request("m1-r", pd_migrate_resume_ids=[])
        self.assertTrue(migrate.resume_in(b.s, req))
        self.assertEqual(
            (list(req.output_ids), migrate.takes_first_token(req)), ([], True)
        )
        self.assertEqual((req.send_token_offset, req.reasoning_tokens), (0, 0))
        self.assertEqual(
            req.build_rebootstrap_payload()["input_ids"], PROMPT
        )  # the prefill engine is asked for the prompt
        self.assertFalse(migrate.resume_in(b.s, req))  # once
        for more, text in (
            (dict(grammar=object()), "grammar"),
            (dict(return_logprob=True), "logprobs"),
        ):
            req = tm.request("m1-r", pd_migrate_resume_ids=[], **more)
            self.assertFalse(migrate.resume_in(b.s, req))
            self.assertIn(text, req.to_finish.message)
        with tm.published_topology(disaggregation_mode="prefill"):
            req = tm.request("m1-r", pd_migrate_resume_ids=[])
            self.assertFalse(migrate.resume_in(b.s, req))
        self.assertIn("not a decode engine", req.to_finish.message)

    def test_only_a_request_handed_over_without_a_token_takes_the_prefill_engines(self):
        b = Engine(30001, SCRIPT)
        fresh, resumed = (
            tm.request("r"),
            tm.request("m1-r", pd_migrate_resume_ids=SCRIPT[:3]),
        )
        self.assertTrue(migrate.resume_in(b.s, resumed))
        self.assertEqual(
            [migrate.takes_first_token(r) for r in (fresh, resumed)], [False, False]
        )  # a retraction's, a resumed one's
        b.run(
            tm.request("m1-w", tm.sampling(max_new_tokens=4), pd_migrate_resume_ids=[])
        )
        c = b.clients["m1-w"]
        self.assertEqual(
            (c.ids, c.text, c.usage["completion"]), (SCRIPT[:4], " w1 w2 w3 w4", 4)
        )  # the prefill engine's token is its first

    def test_the_transfer_commit_keeps_the_prefill_engines_token_only_for_a_request_without_one(
        self,
    ):
        """The engine's own commit of a transfer (DecodeTransferQueue._commit_transfer_to_req)."""
        b = Engine(30001, SCRIPT)

        def commit(req, token=41):
            queue = CommitQueue()
            queue.scheduler = NS(
                batch_result_processor=b.s.batch_result_processor,
                kv_checksum_computer=None,
            )
            queue.spec_algorithm = NS(is_none=lambda: True)
            buf = (
                torch.tensor([token]),
                torch.zeros(7, dtype=torch.long),
                torch.zeros(1),
                torch.zeros(1, dtype=torch.long),
                torch.zeros(1),
                torch.zeros(1, dtype=torch.long),
                *[None] * 7,
                torch.tensor([req.bootstrap_room]),
            )
            queue.metadata_buffers = NS(
                get_buf=lambda idx: buf, get_customized_info=lambda idx: None
            )
            queue._commit_transfer_to_req(
                DecodeRequest(
                    req=req,
                    kv_receiver=NS(clear=lambda: None),
                    metadata_buffer_index=0,
                    is_rebootstrap=True,
                )
            )
            return list(req.output_ids)

        handed_early, resumed = (
            tm.request("m1-w", pd_migrate_resume_ids=[]),
            tm.request("m1-r", pd_migrate_resume_ids=SCRIPT[:3]),
        )
        self.assertTrue(
            migrate.resume_in(b.s, handed_early) and migrate.resume_in(b.s, resumed)
        )
        self.assertEqual(commit(handed_early), [41])  # its first token
        handed_early.output_ids.extend(SCRIPT[1:3])  # it decodes here, and is retracted
        self.assertEqual(
            commit(handed_early), [41, *SCRIPT[1:3]]
        )  # as any rebootstrap: its ids are kept, the prefill engine's token dropped
        self.assertEqual(
            commit(resumed), SCRIPT[:3]
        )  # the last resumed token is replayed, the prefill engine's dropped
        retracted = tm.request("r")
        retracted.output_ids.extend(SCRIPT[:2])
        self.assertEqual(
            commit(retracted), SCRIPT[:2]
        )  # a retraction of B's own: as before
        del os.environ[
            migrate.ENV
        ]  # off: a rebootstrap without an output id is still a bug
        with self.assertRaises(AssertionError):
            commit(tm.request("r"))

    def test_the_front_end_takes_no_token_only_with_the_switch(self):
        empty = NS(
            pd_migrate_resume_ids=[],
            pd_migrate_adopt=None,
            is_single=True,
            session_params=None,
        )
        migrate.check_request(empty, tm.VOCAB)
        with self.assertRaises(ValueError):
            migrate.check_request(
                NS(
                    pd_migrate_resume_ids=[tm.VOCAB],
                    pd_migrate_adopt=None,
                    is_single=True,
                    session_params=None,
                ),
                tm.VOCAB,
            )
        del os.environ[PENDING]
        with self.assertRaisesRegex(ValueError, "non-empty"):
            migrate.check_request(empty, tm.VOCAB)

    def test_the_prefill_engine_samples_the_first_token_as_the_request_asks(self):
        sp = tm.sampling(min_new_tokens=4, sampling_seed=42, logit_bias={"7": 2.0})
        retraction = {
            "max_new_tokens": 1,
            "temperature": 1.0,
        }  # Req.build_rebootstrap_payload
        for req, more in (
            (
                tm.request("m1-r", sp, pd_migrate_resumed_len=0),
                dict(min_new_tokens=1, sampling_seed=42, logit_bias={"7": 2.0}),
            ),
            (tm.request("m1-r", pd_migrate_resumed_len=0), dict(min_new_tokens=0)),
            (
                tm.request("m1-r", sp, pd_migrate_resumed_len=0, output_ids=[41, 2]),
                {},
            ),  # it has its first token by now: a retraction of it
            (
                tm.request("m1-r", sp, pd_migrate_resumed_len=5),
                {},
            ),  # its token is replayed
            (tm.request("r", sp), {}),
        ):  # a retraction of B's own
            payload = {"sampling_params": dict(retraction)}
            migrate.first_token_params(req, payload)
            # the prefill engine's front end takes it: min_new_tokens is within the payload's max_new_tokens
            tm.SamplingParams(**payload["sampling_params"]).verify(tm.VOCAB)
            self.assertEqual(payload["sampling_params"], {**retraction, **more})


if __name__ == "__main__":
    unittest.main()
