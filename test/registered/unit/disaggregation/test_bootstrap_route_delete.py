"""A prefill engine that leaves its role (a runtime role switch) deregisters from its bootstrap server, without a
GPU: the server's ``DELETE /route``, the count of departures in its health reply, what a decode engine's heartbeat
makes of a changed count, and the call in the prefill teardown."""

import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.common import conn
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HEADER = conn.PREFILL_RANKS_LEFT_HEADER


class BootstrapServer(unittest.TestCase):
    def server(self, registered):
        s = object.__new__(conn.CommonKVBootstrapServer)  # no listener thread
        s.lock, s._left = asyncio.Lock(), 0
        s.prefill_port_table = {0: {0: {}}} if registered else {}
        s._registered_count = registered
        return s

    def test_health_says_ok_and_counts_the_departures_in_a_header(self):
        s = self.server(registered=2)
        reply = asyncio.run(s._handle_health_check(None))
        self.assertEqual(
            (reply.status, reply.text, reply.headers[HEADER]), (200, "OK", "0")
        )

        reply = asyncio.run(s._handle_route(NS(method="DELETE")))
        self.assertEqual((reply.status, reply.text), (200, "OK"))
        # the rows are gone, a fetch waits for every rank of the next prefill stint, and the departure is counted
        self.assertEqual(
            (s.prefill_port_table, s._registered_count, s._left), ({}, 0, 1)
        )
        reply = asyncio.run(s._handle_health_check(None))
        self.assertEqual((reply.text, reply.headers[HEADER]), ("OK", "1"))

    def test_a_delete_with_nothing_registered_is_not_a_departure(self):
        s = self.server(registered=0)
        asyncio.run(s._handle_route_delete(None))
        self.assertEqual(s._left, 0)


class Heartbeat(unittest.TestCase):
    def test_the_count_is_read_from_the_header_only(self):
        self.assertEqual(conn._prefill_left_count({HEADER: "3"}), 3)
        for headers in ({}, None, {HEADER: "x"}, {HEADER: None}):
            self.assertIsNone(conn._prefill_left_count(headers))

    def test_a_changed_count_says_the_prefill_ranks_left(self):
        m = object.__new__(conn.CommonKVManager)
        m._bootstrap_left = {}

        def beat(addr, headers):
            return m._prefill_ranks_left(addr, NS(headers=headers))

        self.assertFalse(
            beat("p1:8998", {HEADER: "0"})
        )  # the first reply: nothing to compare with
        self.assertFalse(beat("p1:8998", {HEADER: "0"}))
        self.assertFalse(beat("p2:8998", {HEADER: "4"}))  # counted per server
        self.assertTrue(beat("p1:8998", {HEADER: "1"}))
        # what was fetched is dropped by the caller, and the next reply is a first one again
        self.assertFalse(beat("p1:8998", {HEADER: "1"}))
        self.assertTrue(beat("p2:8998", {HEADER: "5"}))
        # a server without the count (the Rust server) says nothing, whatever was seen before
        self.assertFalse(beat("p1:8998", {}))
        self.assertFalse(beat("p3:8998", {}))
        self.assertFalse(m._prefill_ranks_left("p3:8998", NS()))


class Deregister(unittest.TestCase):
    def manager(self, **attrs):
        m = object.__new__(conn.CommonKVManager)
        m.__dict__.update(
            dict(bootstrap_host="0.0.0.0", bootstrap_port=8998, dist_init_addr=None),
            **attrs,
        )
        return m

    def test_the_engines_own_bootstrap_server_is_told(self):
        with mock.patch.object(conn.requests, "delete") as delete:
            self.manager().deregister_from_bootstrap()
            self.manager(dist_init_addr="10.0.0.5:5000").deregister_from_bootstrap()
            self.manager(bootstrap_host="10.0.0.7").deregister_from_bootstrap()
        self.assertEqual(
            [(c.args[0], c.kwargs) for c in delete.call_args_list],
            [
                (f"http://{host}:8998/route", {"timeout": 5})
                for host in ("127.0.0.1", "10.0.0.5", "10.0.0.7")
            ],
        )

    def test_a_server_that_does_not_answer_does_not_stop_the_switch(self):
        with (
            mock.patch.object(conn.requests, "delete", side_effect=OSError("down")),
            self.assertLogs(conn.logger, "WARNING"),
        ):
            self.manager().deregister_from_bootstrap()

    def test_a_prefill_engines_teardown_deregisters_after_the_kv_manager_is_down(self):
        km = mock.MagicMock()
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
