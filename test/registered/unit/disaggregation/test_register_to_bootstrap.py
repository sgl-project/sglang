"""What a prefill rank registers on its bootstrap server: its topology row, and the DP rank of each room."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


import threading
import unittest
from types import MethodType
from unittest.mock import MagicMock, patch

import requests

from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.test_utils import CustomTestCase


class TestRegisterToBootstrap(CustomTestCase):
    """Tests for CommonKVManager.register_to_bootstrap retry/backoff behavior."""

    def setUp(self):
        # register_to_bootstrap reads get_parallel().load_balance_method /
        # .enable_dsa_cache_layer_split and get_serving().port from the
        # published config.
        override = get_context().override_server_args(
            load_balance_method="follow_bootstrap_room", port=30000
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_rust_attention_dp_replicates_complete_topology_across_hosts(
        self, mock_put
    ):
        mock_world_group = MagicMock()
        success_resp = MagicMock()
        success_resp.status_code = 200
        mock_put.return_value = success_resp

        schedulers = (
            (0, 0, "10.0.0.1", 17000, 8765),
            (0, 1, "10.0.0.1", 17001, None),
            (1, 0, "10.0.0.2", 17002, 8766),
            (1, 1, "10.0.0.2", 17003, None),
        )

        def gather_topology(payload):
            return [
                {
                    **payload,
                    "attn_dp_rank": dp_rank,
                    "attn_tp_rank": tp_rank,
                    "rank_ip": host,
                    "rank_port": rank_port,
                }
                for dp_rank, tp_rank, host, rank_port, _ in schedulers
            ]

        mock_world_group.all_gather_object.side_effect = gather_topology

        with (
            get_parallel().override(world_group=mock_world_group),
            envs.SGLANG_RUST_SERVER.override(True),
        ):
            for dp_rank, tp_rank, local_ip, _, rust_http_port in schedulers:
                manager = self._make_manager()
                manager.attn_dp_size = 2
                manager.attn_dp_rank = dp_rank
                manager.attn_tp_size = 2
                manager.attn_tp_rank = tp_rank
                manager.local_ip = local_ip
                manager.bootstrap_host = local_ip
                manager.kv_args.rust_http_port = rust_http_port
                manager.register_to_bootstrap()

        topology_by_registry = {}
        for put_call in mock_put.call_args_list:
            payload = put_call.kwargs["json"]
            topology_by_registry.setdefault(put_call.args[0], {})[
                (payload["attn_dp_rank"], payload["attn_tp_rank"])
            ] = (payload["rank_ip"], payload["rank_port"])
        complete_topology = {
            (dp, tp): (host, rank_port) for dp, tp, host, rank_port, _ in schedulers
        }
        self.assertEqual(
            topology_by_registry,
            {
                "http://10.0.0.1:8765/route": complete_topology,
                "http://10.0.0.2:8766/route": complete_topology,
            },
        )
        self.assertEqual(mock_put.call_count, 8)
        self.assertEqual(
            {
                (put_call.args[0], put_call.kwargs["json"]["prefill_http_port"])
                for put_call in mock_put.call_args_list
            },
            {
                ("http://10.0.0.1:8765/route", 8765),
                ("http://10.0.0.2:8766/route", 8766),
            },
        )
        self.assertEqual(
            [
                (
                    gather_call.args[0]["attn_dp_rank"],
                    gather_call.args[0]["attn_tp_rank"],
                )
                for gather_call in mock_world_group.all_gather_object.call_args_list
            ],
            [(dp, tp) for dp, tp, _, _, _ in schedulers],
        )

    @patch("sglang.srt.disaggregation.common.conn.time")
    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_wildcard_host_0000_uses_ipv4_loopback(self, mock_put, mock_time):
        """When --host 0.0.0.0 is used, the PUT must target IPv4 loopback.

        Scenario: cross-node P/D disagg where each role runs on a single node
        (tp=1).  Each machine runs its own SGLang instance with --host 0.0.0.0
        to accept remote connections.  dist_init_addr is None because tp=1
        needs no multi-node rendezvous, so register_to_bootstrap takes the
        else-branch and would use bootstrap_host="0.0.0.0" as the PUT target.
        aiohttp >=3.9 rejects that with HTTP 403 because 0.0.0.0 is not a
        valid Host header value.

        Fix: substitute same-family loopback when bootstrap_host is a wildcard.
        """
        mock_time.monotonic.return_value = 0.0
        success_resp = MagicMock()
        success_resp.status_code = 200
        mock_put.return_value = success_resp

        mgr = self._make_manager()
        mgr.bootstrap_host = "0.0.0.0"
        mgr.local_ip = "192.168.1.10"
        mgr.register_to_bootstrap()

        url_used = mock_put.call_args[0][0]
        self.assertNotIn("0.0.0.0", url_used)
        self.assertIn("127.0.0.1", url_used)

    def _make_manager(self, dist_init_addr=None):
        """Create a lightweight mock manager that has the attributes needed
        by register_to_bootstrap, without going through CommonKVManager.__init__
        (which requires zmq, ServerArgs model resolution, etc.)."""
        from sglang.srt.disaggregation.common.conn import CommonKVManager
        from sglang.srt.disaggregation.common.negotiation import LEGACY_VERSIONS

        mgr = MagicMock(spec=CommonKVManager)
        # Bind the real method to the mock
        mgr.register_to_bootstrap = CommonKVManager.register_to_bootstrap.__get__(
            mgr, CommonKVManager
        )
        mgr._register_topology_row = CommonKVManager._register_topology_row.__get__(
            mgr, CommonKVManager
        )
        mgr._bootstrap_request_with_retry = (
            CommonKVManager._bootstrap_request_with_retry.__get__(mgr, CommonKVManager)
        )  # a spec mock would swallow the call
        mgr._registered_attn_tp_cp = CommonKVManager._registered_attn_tp_cp.__get__(
            mgr, CommonKVManager
        )
        mgr._required_aux_item_lens = CommonKVManager._required_aux_item_lens.__get__(
            mgr, CommonKVManager
        )

        # Set attributes that register_to_bootstrap reads
        mgr.dist_init_addr = dist_init_addr
        mgr.bootstrap_host = "127.0.0.1"
        mgr.bootstrap_port = 8765
        mgr.attn_tp_size = 1
        mgr.attn_tp_rank = 0
        mgr.attn_cp_size = 1
        mgr.attn_cp_rank = 0
        mgr.attn_dp_size = 1
        mgr.attn_dp_rank = 0
        mgr.pp_size = 1
        mgr.pp_rank = 0
        mgr.system_dp_size = 1
        mgr.system_dp_rank = 0
        mgr.local_ip = "127.0.0.1"
        mgr.rank_port = 12345
        # Target-only prefill: knows it injects no draft KV.
        mgr.spec_kv_layout = {}
        mgr.transfer_backend = "mooncake"
        # A spec mock returns a Mock for class attributes, not their values.
        mgr.supported_versions = LEGACY_VERSIONS

        mgr.kv_args = MagicMock()
        mgr.kv_args.page_size = 16
        mgr.kv_args.rust_http_port = None
        mgr.kv_args.aux_item_lens = [8, 64]
        # Resolved per-runner value threaded through KVArgs (the payload field).
        mgr.kv_cache_dtype_str = "auto"

        return mgr


class StalledBootstrapServer:
    """`Session.post` against a server that withholds its replies until released."""

    def __init__(self):
        self.asked, self.answer = threading.Event(), threading.Event()
        self.ranks, self.order = {}, []
        self.drop_next_connection = False

    def post(self, url, json, timeout):
        self.asked.set()
        self.answer.wait()
        if self.drop_next_connection:
            self.drop_next_connection = False
            raise requests.ConnectionError("closed while idle")
        self.order.append(json["bootstrap_room"])
        if json["bootstrap_room"] == BAD_ROOM:
            raise requests.ReadTimeout("no reply")
        self.ranks[json["bootstrap_room"]] = json["dp_rank"]
        return MagicMock(status_code=200)


BAD_ROOM = 13


class TestRegisterPrefillDpRank(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            tp_size=2, dp_size=2, load_balance_method="total_tokens"
        )
        override.install()
        self.addCleanup(override.restore)
        self.enterContext(
            get_parallel().override(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0)
        )
        self.server = StalledBootstrapServer()
        patcher = patch("requests.Session.post", self.server.post)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _manager(self, dp_rank):
        mgr = MagicMock(
            prefill_dp_rank=dp_rank,
            sender_trace_module=None,
            deferred_bootstrap=None,
            is_dummy_cp_rank=False,
            _dp_rank_publisher=None,
            _registered_generation=None,
            _staging_ctx=None,
        )
        for name in ("publish_prefill_dp_rank", "deregister_from_bootstrap"):
            setattr(mgr, name, MethodType(getattr(CommonKVManager, name), mgr))
        self.addCleanup(mgr.deregister_from_bootstrap)
        self.addCleanup(self.server.answer.set)
        return mgr

    def _drain(self, mgr):
        """Let the server answer until nothing is pending."""
        self.server.answer.set()
        publisher = mgr._dp_rank_publisher
        mgr.deregister_from_bootstrap()
        if publisher is not None:
            publisher._thread.join()

    def test_a_stalled_bootstrap_server_does_not_hold_the_scheduler(self):
        """The scheduler builds senders while the server withholds its replies; every
        room is registered once it answers, in order, and a failed one stops no other."""
        mgr = self._manager(dp_rank=1)
        rooms = [10, BAD_ROOM, 12]
        senders = [CommonKVSender(mgr, "127.0.0.1:8998", room) for room in rooms]
        self.assertEqual(self.server.order, [])
        self._drain(mgr)
        for sender in senders:
            sender.clear()
        self.assertEqual(self.server.order, rooms)
        self.assertEqual(self.server.ranks, {10: 1, 12: 1})

    def test_a_released_room_is_not_registered_late(self):
        """A client may cancel and reuse the room; the retry can land on another DP
        rank, whose registration the first rank must not overwrite."""
        sender = CommonKVSender(self._manager(dp_rank=0), "127.0.0.1:8998", 10)
        self.server.asked.wait()
        threading.Timer(0.1, self.server.answer.set).start()
        sender.clear()
        self.assertEqual(self.server.ranks, {10: 0})

    def test_only_the_rank_answering_the_client_registers_a_room(self):
        """TP rank 0 waits for its own registration before it answers, not for one a
        peer is still sending, which would land after the client reused the room."""
        managers = [self._manager(dp_rank=1) for _ in range(2)]
        for tp_rank, mgr in enumerate(managers):
            with get_parallel().override(attn_tp_rank=tp_rank):
                CommonKVSender(mgr, "127.0.0.1:8998", 10)
        for mgr in managers:
            self._drain(mgr)
        self.assertEqual(self.server.order, [10])

    def test_releasing_a_room_does_not_wait_for_the_registrations_ahead_of_it(self):
        """Only a request being sent can still land late. One queued behind a stalled
        server is withdrawn, so releasing its room does not hold the scheduler."""
        mgr = self._manager(dp_rank=0)
        sending, cleared, aborted = (
            CommonKVSender(mgr, "127.0.0.1:8998", room) for room in (10, 11, 12)
        )
        self.server.asked.wait()
        release = threading.Thread(target=cleared.clear, daemon=True)
        release.start()
        release.join(timeout=5)
        self.assertFalse(release.is_alive())
        # Aborts are marked before any room is released.
        aborted.abort()
        self._drain(mgr)
        sending.clear()
        self.assertEqual(self.server.order, [10])

    def test_a_connection_the_server_closed_while_idle_loses_no_registration(self):
        self.server.drop_next_connection = True
        mgr = self._manager(dp_rank=1)
        CommonKVSender(mgr, "127.0.0.1:8998", 10)
        self._drain(mgr)
        self.assertEqual(self.server.ranks, {10: 1})


if __name__ == "__main__":
    unittest.main()
