"""Unit tests for srt/disaggregation/common/conn — register_to_bootstrap retry logic."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.srt.disaggregation.common.conn import CommonKVBootstrapServer
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.test_utils import CustomTestCase


class TestRegistrationReport(CustomTestCase):
    """The /route report is the decode's only view of each prefill rank's
    effective host-destination and drain capability."""

    def _server(self):
        with patch.object(CommonKVBootstrapServer, "run"):
            return CommonKVBootstrapServer("127.0.0.1", 0)

    def _register(self, server, tp_rank, tp_size=2, **capabilities):
        payload = {
            "attn_tp_size": tp_size,
            "attn_tp_rank": tp_rank,
            "attn_cp_size": 1,
            "attn_cp_rank": 0,
            "attn_dp_size": 1,
            "attn_dp_rank": 0,
            "pp_size": 1,
            "pp_rank": 0,
            "system_dp_size": 1,
            "system_dp_rank": 0,
            "rank_ip": "127.0.0.1",
            "rank_port": 6000 + tp_rank,
            "page_size": 16,
            "kv_cache_dtype": "auto",
            **capabilities,
        }
        response = asyncio.run(
            server._handle_route_put(
                SimpleNamespace(json=AsyncMock(return_value=payload))
            )
        )
        self.assertEqual(response.status, 200)

    def _route(self, server, tp_rank):
        query = {
            "prefill_dp_rank": "0",
            "prefill_cp_rank": "0",
            "target_tp_rank": str(tp_rank),
            "target_pp_rank": "0",
        }
        response = asyncio.run(server._handle_route_get(SimpleNamespace(query=query)))
        self.assertEqual(response.status, 200)
        return json.loads(response.text)

    def test_all_decode_ranks_get_the_same_host_capability(self):
        server = self._server()
        self._register(server, 0, decode_host_destination=True, num_draft_entries=2)
        self._register(server, 1)  # Legacy prefill without the capability.
        for unsupported in (
            {},
            {"decode_host_destination": False},
            {"decode_host_destination": "true"},
        ):
            self._register(server, 1, **unsupported)
            for tp_rank in (0, 1):
                with self.subTest(unsupported=unsupported, tp_rank=tp_rank):
                    self.assertEqual(
                        self._route(server, tp_rank),
                        {"rank_ip": "127.0.0.1", "rank_port": 6000 + tp_rank},
                    )

        # A restarted rank now supports HOST, but transfers fewer draft entries.
        self._register(server, 1, decode_host_destination=True, num_draft_entries=1)
        for tp_rank in (0, 1):
            report = self._route(server, tp_rank)
            self.assertIs(report["decode_host_destination"], True)
            self.assertEqual(report["num_draft_entries"], 1)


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

    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_prefill_reports_its_effective_host_destination_capability(self, mock_put):
        """The decode negotiates host destinations from this report, so each
        rank must publish the effective backend/env result, not the CLI flag."""
        success_resp = MagicMock()
        success_resp.status_code = 200
        mock_put.return_value = success_resp

        mgr = self._make_manager()
        mgr.host_destination_capability = MagicMock(return_value=True)
        mgr.kv_args.num_draft_entries = 2
        mgr.register_to_bootstrap()

        payload = mock_put.call_args.kwargs["json"]
        self.assertIs(payload["decode_host_destination"], True)
        self.assertEqual(payload["num_draft_entries"], 2)

    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_a_backend_without_host_support_omits_the_field(self, mock_put):
        """Only NIXL states the capability; a backend that never writes a host
        pool must leave the field out so no consumer reads a stale yes."""
        success_resp = MagicMock()
        success_resp.status_code = 200
        mock_put.return_value = success_resp

        mgr = self._make_manager()
        mgr.host_destination_capability = MagicMock(return_value=None)
        mgr.register_to_bootstrap()

        payload = mock_put.call_args.kwargs["json"]
        self.assertNotIn("decode_host_destination", payload)
        self.assertNotIn("num_draft_entries", payload)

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
        mgr._registered_attn_tp_cp = CommonKVManager._registered_attn_tp_cp.__get__(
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
        mgr.kv_args.num_draft_entries = 0
        # Resolved per-runner value threaded through KVArgs (the payload field).
        mgr.kv_cache_dtype_str = "auto"
        # Host-destination negotiation is reported per rank at registration.
        mgr.host_destination_capability = MagicMock(return_value=False)
        mgr.enable_deferred_decode_kv_release = False

        return mgr


if __name__ == "__main__":
    unittest.main()
