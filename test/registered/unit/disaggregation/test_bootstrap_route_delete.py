"""A prefill engine that leaves its role (a runtime role switch) deregisters from its bootstrap server, without a
GPU: the server's ``DELETE /route`` and the generation its replies carry, what a decode engine makes of a changed
generation, and the call in the prefill teardown."""

import asyncio
import functools
import itertools
import json
import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace as NS
from unittest import mock
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import requests

from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import conn
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import PdRoleSwitchReqInput
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HEADER = conn.PREFILL_GENERATION_HEADER
ADDR = "127.0.0.1:8998"
ROUTE = f"http://{ADDR}/route"
RANK = "prefill_dp_rank={}&prefill_cp_rank=0&target_tp_rank=0&target_pp_rank=0"
INFO = "prefill_dp_rank=-1&prefill_cp_rank=-1&target_tp_rank=-1&target_pp_rank=-1"


class Request:
    """What the bootstrap server's handlers read of a request."""

    def __init__(self, method, query, headers, body):
        self.method, self.query, self.headers, self.body = method, query, headers, body

    async def json(self):
        return self.body


class Reply:
    """What the engines read of a reply."""

    def __init__(self, reply):
        self.status_code, self.text = reply.status, reply.text
        self.headers = reply.headers

    def json(self):
        return json.loads(self.text)


class Http:
    """``requests`` as the engines call it, answered by the bootstrap server's own handlers."""

    def __init__(self, server):
        self.server = server

    def send(self, method, url, json=None, headers=None, **_):
        parts = urlsplit(url)
        request = Request(method, dict(parse_qsl(parts.query)), headers or {}, json)
        if parts.path == "/health":
            return Reply(asyncio.run(self.server._handle_health_check(request)))
        return Reply(asyncio.run(self.server._handle_route(request)))

    get = functools.partialmethod(send, "GET")
    put = functools.partialmethod(send, "PUT")
    delete = functools.partialmethod(send, "DELETE")


def row(dp_rank, rank_port, **more):
    """What a rank of a prefill engine of two DP ranks registers."""
    return dict(
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_cp_size=1,
        attn_dcp_size=1,
        attn_cp_rank=0,
        attn_dp_size=2,
        attn_dp_rank=dp_rank,
        pp_size=1,
        pp_rank=0,
        system_dp_size=1,
        system_dp_rank=0,
        rank_ip="10.0.0.1",
        rank_port=rank_port,
        page_size=1,
        kv_cache_dtype="auto",
        **more,
    )


class Engine(unittest.TestCase):
    """A prefill engine of two DP ranks and its bootstrap server, with ``requests`` wired to the server."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        with mock.patch.object(conn.CommonKVBootstrapServer, "run"):  # no listener
            self.server = conn.CommonKVBootstrapServer("127.0.0.1", 8998)
        self.http = Http(self.server)
        for name in ("get", "put", "delete"):
            self.patch(conn.requests, name, getattr(self.http, name))
        self.ranks, self.ports = [], itertools.count(7000)

    def patch(self, target, name, new):
        patcher = mock.patch.object(target, name, new)
        patcher.start()
        self.addCleanup(patcher.stop)

    def kv_manager(self, mode, **attrs):
        """A rank's KV manager from its constructor, which binds no socket and registers no row here."""
        kv_args = NS(
            # what the constructor reads and try_ensure_parallel_info compares with the prefill engine's
            page_size=1,
            engine_rank=0,
            watermark_policy=None,
            kv_cache_dtype_str="auto",
            kv_layout=None,
            kv_item_lens=[],
            state_types=[],
            system_dp_rank=0,
            pp_rank=0,
        )
        rank = dict(attn_tp_rank=0, attn_cp_rank=0, attn_dcp_rank=0, attn_dp_rank=0)
        with (
            get_context().parallel.override(pp_rank=0, pp_group=None, **rank),
            mock.patch.object(conn, "get_local_ip_auto", return_value="127.0.0.1"),
            mock.patch.object(conn, "get_zmq_socket_on_host", return_value=(0, None)),
            mock.patch.object(conn.CommonKVManager, "register_to_bootstrap"),
        ):
            km = conn.CommonKVManager(kv_args, mode, get_context().server_args)
        self.addCleanup(km._zmq_ctx.term)
        km.__dict__.update(attrs)
        return km

    def prefill_rank(self, **attrs):
        """A prefill rank's KV manager, as far as registering and deregistering go."""
        attrs = {"bootstrap_host": "0.0.0.0", **attrs}  # the engine's --host
        return self.kv_manager(DisaggregationMode.PREFILL, **attrs)

    def become_prefill(self, **more):
        """Every rank builds a KV manager, which binds a new port and registers it. Returns the ports."""
        self.ranks, ports = [self.prefill_rank(), self.prefill_rank()], []
        for dp_rank, km in enumerate(self.ranks):
            ports.append(next(self.ports))
            km._register_topology_row(ROUTE, row(dp_rank, ports[-1], **more))
        return ports

    def leave_prefill(self):
        for km in self.ranks:
            km.deregister_from_bootstrap()

    def route(self, query=INFO):
        return self.http.get(f"{ROUTE}?{query}")


class BootstrapServer(Engine):
    def test_every_ok_reply_carries_the_generation_and_a_departure_advances_it(self):
        self.http.delete(
            ROUTE, headers={HEADER: "0"}
        )  # nothing registered: no departure
        self.assertEqual(self.http.get(f"http://{ADDR}/health").headers[HEADER], "0")
        registered = self.http.put(ROUTE, json=row(0, 7000))
        self.assertEqual((registered.text, registered.headers[HEADER]), ("OK", "0"))
        self.http.put(ROUTE, json=row(1, 7001))
        info, rank = self.route(), self.route(RANK.format(1))
        self.assertEqual((info.headers[HEADER], rank.headers[HEADER]), ("0", "0"))
        # the header is all a reply says of the generation: the bodies are what they were
        self.assertNotIn("generation", info.json())
        self.assertEqual(rank.json(), {"rank_ip": "10.0.0.1", "rank_port": 7001})

        reply = self.http.delete(ROUTE, headers={HEADER: "0"})
        self.assertEqual((reply.status_code, reply.headers[HEADER]), (200, "1"))
        # the rows are gone, and a fetch waits for every rank of the next prefill stint
        self.assertEqual(self.route().status_code, 503)
        reply = self.http.get(f"http://{ADDR}/health")
        self.assertEqual((reply.text, reply.headers[HEADER]), ("OK", "1"))

    def test_a_duplicate_or_late_delete_does_not_clear_the_ranks_registered_since(self):
        """BUG REGRESSION. Every rank of a prefill engine deregisters, and a DELETE can arrive after the engine
        is a prefill engine again: it cleared the new ranks, and fetches from the server got 503 from then on."""
        self.become_prefill()
        first, late = self.ranks
        first.deregister_from_bootstrap()
        self.assertEqual(self.route().status_code, 503)
        self.become_prefill()
        late.deregister_from_bootstrap()  # the old generation's: its ranks are gone already
        self.assertEqual(self.route().status_code, 200)
        self.assertEqual(self.route(RANK.format(0)).json()["rank_port"], 7002)
        self.assertEqual(self.server._generation, 1)
        for headers in ({}, {HEADER: "x"}):  # a DELETE names the generation it clears
            self.assertEqual(self.http.delete(ROUTE, headers=headers).status_code, 400)
        self.assertEqual(self.route().status_code, 200)

    def test_the_generation_is_read_from_the_header_only(self):
        self.assertEqual(conn._prefill_generation_of({HEADER: "3"}), 3)
        for headers in ({}, None, {HEADER: "x"}, {HEADER: None}):
            self.assertIsNone(conn._prefill_generation_of(headers))


class Decode(Engine):
    """A decode engine's KV manager and receivers against the prefill engine, through role switches."""

    def setUp(self):
        super().setUp()
        self.sent = []  # (port of the prefill rank, kind) of every message a receiver sent

        def connect(info):
            def send(frames):
                self.sent.append((info["rank_port"], frames[0]))

            return NS(send_multipart=send), threading.Lock()

        self.patch(conn, "_get_bootstrap_session", lambda _addr: self.http)
        self.patch(
            conn.CommonKVReceiver, "_connect_to_bootstrap_server", staticmethod(connect)
        )
        self.manager = self.kv_manager(
            DisaggregationMode.DECODE,
            session_pool=defaultdict(lambda: self.http),
            build_registration_frames=lambda *, version: [b"REGISTER"],
            build_transfer_frames=lambda *, version, **fields: [b"TRANSFER"],
        )

    def receiver(self, room, dp_rank):
        """A request for the prefill engine's DP rank, up to the handshake."""
        self.assertTrue(self.manager.try_ensure_parallel_info(ADDR))
        receiver = conn.CommonKVReceiver(self.manager, ADDR, room)
        receiver.init(dp_rank)
        return receiver

    def send_metadata(self, receiver):
        """The scheduler polls a request before it gives it KV pages and sends their indices."""
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        receiver.send_metadata(np.array([1], dtype=np.int32), aux_index=0)

    def served(self, room, dp_rank):
        """A request that the prefill engine finishes: it is idle when it leaves its role."""
        receiver = self.receiver(room, dp_rank)
        self.send_metadata(receiver)
        self.manager.update_status(room, KVPoll.Success)
        self.assertEqual(receiver.poll(), KVPoll.Success)
        receiver.clear()
        self.assertIsNone(receiver._sent_metadata)  # the KV indices are let go

    def heartbeat(self):
        rounds = iter([False])  # one beat, then the checker thread is told to stop
        self.manager._heartbeat_shutdown = NS(
            is_set=lambda: False, wait=lambda _interval: next(rounds, True)
        )
        self.manager._start_heartbeat_checker_thread().join(10)

    def switch_out_and_back(self, **more):
        self.leave_prefill()
        return self.become_prefill(**more)

    def test_ranks_that_left_before_the_first_heartbeat_are_dropped_at_it(self):
        """BUG REGRESSION. The decode engine first compared at its second heartbeat: ranks that left before
        the first one stayed cached, and its requests went to endpoints that were gone until they timed out."""
        self.become_prefill()
        self.served(room=1, dp_rank=0)
        new_ports = self.switch_out_and_back()
        self.heartbeat()
        self.assertEqual(self.manager.connection_pool, {})
        receiver = self.receiver(room=2, dp_rank=0)
        self.assertEqual(receiver.bootstrap_infos[0]["rank_port"], new_ports[0])

    def test_a_request_bound_to_ranks_that_left_is_sent_to_the_ones_registered_now(
        self,
    ):
        """BUG REGRESSION. A request sent after the engine was a prefill engine again and before the next heartbeat
        went to the old endpoint: the heartbeat failed it, and the new prefill rank waited until the timeout."""
        old_ports = self.become_prefill()
        self.served(room=1, dp_rank=0)
        self.heartbeat()
        new_ports = self.switch_out_and_back()
        receiver = self.receiver(room=2, dp_rank=0)
        self.send_metadata(receiver)
        self.assertEqual(self.sent[-1], (old_ports[0], b"TRANSFER"))

        del self.sent[:]
        self.heartbeat()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.assertEqual(
            self.sent, [(new_ports[0], b"REGISTER"), (new_ports[0], b"TRANSFER")]
        )
        # bound once: the next polls send nothing more
        self.heartbeat()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.assertEqual(len(self.sent), 2)

    def test_a_request_waiting_for_its_prefill_is_bound_to_the_ranks_registered_now(
        self,
    ):
        """BUG REGRESSION. With --disaggregation-decode-allocation-policy prefill_complete a room is Bootstrapping
        until its prefill is done, and only a room that was WaitingForInput was bound again: its Bootstrap had gone
        to the old endpoint, the new prefill rank never heard of the room and it waited until the timeout."""
        policy = "prefill_complete"
        self.manager.__dict__.update(local_ip="10.0.0.2", rank_port=9000)
        with get_context().override_server_args(
            disaggregation_decode_allocation_policy=policy
        ):
            old_ports = self.become_prefill(decode_allocation_policy=policy)
            self.receiver(room=1, dp_rank=0)  # the rank's endpoint is cached
            new_ports = self.switch_out_and_back(decode_allocation_policy=policy)
            receiver = self.receiver(room=2, dp_rank=0)
            self.assertEqual(self.sent[-1], (old_ports[0], conn.BOOTSTRAP_TAG))

            del self.sent[:]
            self.heartbeat()
            self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
            self.assertEqual(
                self.sent,
                [(new_ports[0], b"REGISTER"), (new_ports[0], conn.BOOTSTRAP_TAG)],
            )

    def test_a_request_bound_to_the_new_ranks_outlives_the_heartbeat_that_sees_the_switch(
        self,
    ):
        """BUG REGRESSION. With two DP ranks, a request for the rank the decode engine had no endpoint of yet
        fetched the new one and was served by it, and the next heartbeat failed it with the old ranks' requests."""
        self.become_prefill()
        self.served(room=1, dp_rank=0)
        self.heartbeat()
        new_ports = self.switch_out_and_back()
        receiver = self.receiver(room=2, dp_rank=1)
        self.send_metadata(receiver)
        # the rows it fetched are the new rank's: kept, not fetched and registered again at the poll
        self.assertEqual(self.sent.count((new_ports[1], b"REGISTER")), 1)

        self.heartbeat()
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.assertNotIn(2, self.manager.failure_records)
        self.assertEqual(self.sent.count((new_ports[1], b"TRANSFER")), 1)
        # and the other rank's old endpoint is not used again
        other = self.receiver(room=3, dp_rank=0)
        self.assertEqual(other.bootstrap_infos[0]["rank_port"], new_ports[0])

    def test_a_request_bound_to_ranks_that_left_fails_when_none_are_registered(self):
        self.become_prefill()
        receiver = self.receiver(room=1, dp_rank=0)
        self.leave_prefill()
        self.heartbeat()
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertIn("Could not fetch bootstrap info", self.manager.failure_records[1])


class Deregister(Engine):
    def test_the_engines_own_bootstrap_server_is_told_the_generation(self):
        with mock.patch.object(conn.requests, "delete") as delete:
            delete.return_value = NS(status_code=200)
            # no generation (the Rust registry, which has no DELETE): nothing is sent
            self.prefill_rank().deregister_from_bootstrap()
            for attrs in (
                {},
                {"dist_init_addr": "10.0.0.5:5000"},
                {"bootstrap_host": "10.0.0.7"},
            ):
                km = self.prefill_rank(_registered_generation=3, **attrs)
                km.deregister_from_bootstrap()
        self.assertEqual(
            [(c.args[0], c.kwargs) for c in delete.call_args_list],
            [
                (f"http://{host}:8998/route", {"headers": {HEADER: "3"}, "timeout": 5})
                for host in ("127.0.0.1", "10.0.0.5", "10.0.0.7")
            ],
        )

    def switch_to_decode(self, km):
        """``/pd_role_switch`` to decode on an idle prefill scheduler whose KV manager is ``km``."""
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        km.__dict__.update(supports_role_switch=True, teardown=lambda: None)
        scheduler = NS(
            server_args=NS(enable_pd_role_switch=True),
            disaggregation_mode=DisaggregationMode.PREFILL,
            disagg_prefill_bootstrap_queue=NS(kv_manager=km),
            _pd_role_switch_unhealthy=False,
            _pd_role_switch_in_progress=False,
            is_fully_idle=lambda: True,
            request_lists=lambda: {},
            disable_radix_cache=True,
            tp_worker=mock.MagicMock(),
            gc_controller=mock.MagicMock(),
            init_disaggregation=mock.MagicMock(),
            emit_graph_memory_usage=mock.MagicMock(),
        )
        request = PdRoleSwitchReqInput(new_role="decode")
        return scheduler, role_switch.handle_pd_role_switch(scheduler, request)

    def test_a_deregistration_that_fails_is_tried_again(self):
        """BUG REGRESSION. The DELETE was sent once: a 503 or a timeout that would have passed failed the switch,
        and the instance was to be restarted."""
        self.become_prefill()
        replies = [
            NS(status_code=503, text="Service Unavailable"),
            requests.Timeout("read timed out"),
            NS(status_code=200),
        ]
        with (
            mock.patch.object(conn.requests, "delete", side_effect=replies) as delete,
            mock.patch.object(conn.time, "sleep") as sleep,
        ):
            scheduler, out = self.switch_to_decode(self.ranks[0])
        self.assertTrue(out.success, out.message)
        self.assertFalse(scheduler._pd_role_switch_unhealthy)
        self.assertEqual((delete.call_count, sleep.call_count), (3, 2))

    def test_a_deregistration_the_server_does_not_confirm_fails_the_role_switch(self):
        """BUG REGRESSION. A DELETE answered 503, or on its way when the client gave up, let the switch go on:
        decode engines kept the old endpoints, and the late DELETE cleared the ranks that registered afterwards."""
        held = []

        def unavailable(url, **kwargs):
            return NS(status_code=503, text="Service Unavailable", headers={})

        def delayed(url, **kwargs):
            held.append(lambda: Http.delete(self.http, url, **kwargs))
            raise requests.Timeout("read timed out")

        for fault, reason in ((unavailable, "status 503"), (delayed, "timed out")):
            with self.subTest(fault=fault.__name__):
                self.become_prefill()
                with (
                    mock.patch.object(conn.requests, "delete", fault),
                    mock.patch.object(conn.time, "sleep") as sleep,
                ):
                    scheduler, out = self.switch_to_decode(self.ranks[0])
                self.assertEqual(sleep.call_count, 2)  # every attempt failed
                self.assertFalse(out.success)
                self.assertIn(reason, out.message)
                # no switch back to prefill can race the DELETE: the instance is to be restarted
                self.assertTrue(scheduler._pd_role_switch_unhealthy)
                again = role_switch.handle_pd_role_switch(
                    scheduler, PdRoleSwitchReqInput(new_role="prefill")
                )
                self.assertIn("unhealthy", again.message)
                self.assertEqual(self.route().status_code, 200)
                self.ranks[1].deregister_from_bootstrap()  # the other rank's arrives
        # the delayed DELETEs arrive at last, after ranks registered again
        self.become_prefill()
        self.assertEqual(len(held), 3)
        for late in held:
            late()
        self.assertEqual(self.route().status_code, 200)

    def test_a_prefill_engines_teardown_deregisters_after_the_kv_manager_is_down(self):
        km = mock.MagicMock(spec=conn.CommonKVManager)
        s = NS(
            request_lists=lambda: {},
            disaggregation_mode=DisaggregationMode.PREFILL,
            disagg_prefill_bootstrap_queue=NS(kv_manager=km),
            disable_radix_cache=True,
        )
        role_switch.teardown_disaggregation(s)
        self.assertEqual(
            [c[0] for c in km.method_calls], ["teardown", "deregister_from_bootstrap"]
        )
        self.assertIsNone(s.disagg_prefill_bootstrap_queue)


if __name__ == "__main__":
    unittest.main()
