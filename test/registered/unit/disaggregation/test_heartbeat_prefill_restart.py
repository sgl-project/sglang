"""Unit tests for prefill fast-restart detection via X-SGLang-Instance-Id."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import asyncio
import dataclasses
import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    BOOTSTRAP_INSTANCE_ID_HEADER,
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    PrefillServerInfo,
)
from sglang.test.test_utils import CustomTestCase

SENTINEL_QUERY = dict.fromkeys(
    ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"), "-1"
)


def _make_bootstrap_server() -> CommonKVBootstrapServer:
    with patch.object(CommonKVBootstrapServer, "run"):
        return CommonKVBootstrapServer("127.0.0.1", 0)


class _DecodeManagerStub(CommonKVManager):
    def __init__(self):
        self.connection_lock = threading.Lock()
        self.connection_pool = {}
        self.prefill_info_table = {}
        self.prefill_instance_ids = {}
        self.heartbeat_failures = {}
        self.addr_to_rooms_tracker = defaultdict(set)
        self.request_status = {}
        self.failure_records = {}
        self.failure_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self.session_pool_lock = threading.Lock()
        self.heartbeat_interval = 0
        self.max_failures = 2
        self.kv_args = SimpleNamespace(page_size=64, engine_rank=0)
        self.kv_cache_dtype_str = "bf16"
        self.kv_layout = None
        self.dsv41_spec_layout = None
        self.spec_kv_layout = None
        self.attn_tp_size = self.attn_cp_size = self.pp_size = 1
        self.dcp_size = 1
        self.attn_cp_rank = self.pp_rank = 0
        self.is_mla_backend = self.is_hybrid_mla_backend = False


def _make_decode_manager() -> _DecodeManagerStub:
    return _DecodeManagerStub()


def _run_heartbeat_rounds(mgr: _DecodeManagerStub, responses: list):
    """Drive the real heartbeat_checker thread for ``len(responses)`` rounds."""
    remaining = list(responses)
    sessions = {}

    class _FakeSession:
        def __init__(self):
            self.closed = False

        def get(self, *_args, **_kwargs):
            return remaining.pop(0)

        def close(self):
            self.closed = True

    def _session_factory():
        session = _FakeSession()
        sessions[len(sessions)] = session
        return session

    mgr.session_pool = defaultdict(_session_factory)
    rounds = iter(range(len(responses)))
    mgr._heartbeat_shutdown = SimpleNamespace(
        is_set=lambda: False,
        wait=lambda _s: next(rounds, None) is None,
    )
    on_success = Mock()
    mgr._on_heartbeat_success = on_success
    mgr._start_heartbeat_checker_thread().join(10)
    return on_success, sessions


class TestBootstrapServerInstanceId(CustomTestCase):
    def test_health_and_route_emit_consistent_instance_id(self):
        server = _make_bootstrap_server()
        self.assertTrue(isinstance(server.instance_id, str) and server.instance_id)

        health_resp = asyncio.run(server._handle_health_check(SimpleNamespace()))
        self.assertEqual(health_resp.status, 200)
        self.assertEqual(
            health_resp.headers.get(BOOTSTRAP_INSTANCE_ID_HEADER),
            server.instance_id,
        )

        put_payload = {
            "attn_tp_size": 1,
            "attn_tp_rank": 0,
            "attn_cp_size": 1,
            "attn_cp_rank": 0,
            "attn_dp_size": 1,
            "attn_dp_rank": 0,
            "pp_size": 1,
            "pp_rank": 0,
            "system_dp_size": 1,
            "system_dp_rank": 0,
            "rank_ip": "10.0.0.1",
            "rank_port": 17000,
            "page_size": 64,
            "kv_cache_dtype": "bf16",
        }
        put_resp = asyncio.run(
            server._handle_route_put(
                SimpleNamespace(json=AsyncMock(return_value=put_payload))
            )
        )
        self.assertEqual(put_resp.status, 200)

        info_resp = asyncio.run(
            server._handle_route_get(SimpleNamespace(query=dict(SENTINEL_QUERY)))
        )
        self.assertEqual(info_resp.status, 200)
        self.assertEqual(
            info_resp.headers.get(BOOTSTRAP_INSTANCE_ID_HEADER),
            server.instance_id,
        )

        rank_query = {
            "prefill_dp_rank": "0",
            "prefill_cp_rank": "0",
            "target_tp_rank": "0",
            "target_pp_rank": "0",
        }
        rank_resp = asyncio.run(
            server._handle_route_get(SimpleNamespace(query=rank_query))
        )
        self.assertEqual(rank_resp.status, 200)
        self.assertEqual(
            rank_resp.headers.get(BOOTSTRAP_INSTANCE_ID_HEADER),
            server.instance_id,
        )

    def test_restarted_bootstrap_server_generates_distinct_instance_id(self):
        server_old = _make_bootstrap_server()
        server_new = _make_bootstrap_server()
        self.assertNotEqual(server_old.instance_id, server_new.instance_id)

        resp_old = asyncio.run(server_old._handle_health_check(SimpleNamespace()))
        resp_new = asyncio.run(server_new._handle_health_check(SimpleNamespace()))
        self.assertNotEqual(
            resp_old.headers.get(BOOTSTRAP_INSTANCE_ID_HEADER),
            resp_new.headers.get(BOOTSTRAP_INSTANCE_ID_HEADER),
        )


class TestHeartbeatPrefillRestartEviction(CustomTestCase):
    def test_fast_restart_evicts_connection_pool_and_disconnects_stale_endpoints(self):
        mgr = _make_decode_manager()
        addr = "10.0.0.1:8998"
        other_addr = "10.0.0.2:8998"
        mgr.prefill_info_table = {addr: object()}
        mgr.connection_pool = {
            f"{addr}_0_0_0": [{"rank_ip": "10.0.0.1", "rank_port": 20001}],
            f"{addr}_0_0_1": [{"rank_ip": "10.0.0.1", "rank_port": 20002}],
            f"{other_addr}_0_0_0": [{"rank_ip": "10.0.0.2", "rank_port": 20003}],
        }
        mgr.addr_to_rooms_tracker[addr] = {10, 11}
        mgr.request_status = {10: KVPoll.WaitingForInput, 11: KVPoll.Success}

        responses = [
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-a"}
            ),
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-a"}
            ),
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-b"}
            ),
        ]

        with patch.object(CommonKVReceiver, "disconnect_endpoint") as mock_disconnect:
            on_success, sessions = _run_heartbeat_rounds(mgr, responses)

        self.assertEqual(on_success.call_count, 2)
        self.assertNotIn(f"{addr}_0_0_0", mgr.connection_pool)
        self.assertNotIn(f"{addr}_0_0_1", mgr.connection_pool)
        self.assertIn(f"{other_addr}_0_0_0", mgr.connection_pool)
        self.assertNotIn(addr, mgr.prefill_info_table)
        self.assertNotIn(addr, mgr.prefill_instance_ids)
        self.assertNotIn(addr, mgr.session_pool)
        self.assertTrue(sessions[0].closed)
        self.assertEqual(mgr.request_status[10], KVPoll.Failed)
        self.assertEqual(mgr.request_status[11], KVPoll.Success)
        disconnected = {call.args[0] for call in mock_disconnect.call_args_list}
        self.assertEqual(disconnected, {"tcp://10.0.0.1:20001", "tcp://10.0.0.1:20002"})

    def test_restart_before_first_heartbeat_detected_via_route_header(self):
        mgr = _make_decode_manager()
        addr = "10.0.0.1:8998"
        info = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=64,
            kv_cache_dtype="bf16",
            follow_bootstrap_room=True,
        )
        route_resp = SimpleNamespace(
            status_code=200,
            headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-a"},
            json=lambda: dataclasses.asdict(info),
        )
        with patch(
            "sglang.srt.disaggregation.common.conn.requests.get",
            return_value=route_resp,
        ):
            self.assertTrue(mgr.try_ensure_parallel_info(addr))

        self.assertEqual(mgr.prefill_instance_ids.get(addr), "inst-a")
        mgr.connection_pool[f"{addr}_0_0_0"] = [
            {"rank_ip": "10.0.0.1", "rank_port": 21001}
        ]

        # Prefill restarts before Decode's very first heartbeat.
        responses = [
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-b"}
            ),
        ]
        with patch.object(CommonKVReceiver, "disconnect_endpoint") as mock_disconnect:
            on_success, _ = _run_heartbeat_rounds(mgr, responses)

        on_success.assert_not_called()
        self.assertEqual(mgr.connection_pool, {})
        self.assertNotIn(addr, mgr.prefill_info_table)
        self.assertNotIn(addr, mgr.prefill_instance_ids)
        mock_disconnect.assert_called_once_with("tcp://10.0.0.1:21001")

    def test_re_registered_prefill_stabilizes_on_new_instance_id(self):
        mgr = _make_decode_manager()
        addr = "10.0.0.1:8998"
        mgr.prefill_info_table = {addr: object()}

        evictions = []
        orig_handle = mgr._handle_node_failure

        def _handle_and_reregister(failed_addr):
            evictions.append(failed_addr)
            orig_handle(failed_addr)
            # Simulate a subsequent request rediscovering the restarted prefill.
            mgr.prefill_info_table[failed_addr] = object()

        mgr._handle_node_failure = _handle_and_reregister

        responses = [
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-a"}
            ),
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-b"}
            ),
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-b"}
            ),
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-b"}
            ),
        ]
        on_success, _ = _run_heartbeat_rounds(mgr, responses)

        self.assertEqual(evictions, [addr])
        self.assertEqual(on_success.call_count, 3)
        self.assertEqual(mgr.prefill_instance_ids.get(addr), "inst-b")

    def test_legacy_server_without_header_is_compatible_and_upgrade_evicts_once(self):
        mgr = _make_decode_manager()
        addr = "10.0.0.1:8998"
        mgr.prefill_info_table = {addr: object()}
        mgr.connection_pool[f"{addr}_0_0_0"] = [
            {"rank_ip": "10.0.0.1", "rank_port": 22001}
        ]

        responses = [
            SimpleNamespace(status_code=200, headers={}),
            SimpleNamespace(status_code=200),
            SimpleNamespace(
                status_code=200, headers={BOOTSTRAP_INSTANCE_ID_HEADER: "inst-new"}
            ),
        ]
        with patch.object(CommonKVReceiver, "disconnect_endpoint") as mock_disconnect:
            on_success, _ = _run_heartbeat_rounds(mgr, responses)

        # First two legacy responses succeed without eviction; third upgrades and evicts.
        self.assertEqual(on_success.call_count, 2)
        self.assertEqual(mgr.connection_pool, {})
        self.assertNotIn(addr, mgr.prefill_info_table)
        mock_disconnect.assert_called_once_with("tcp://10.0.0.1:22001")


if __name__ == "__main__":
    unittest.main()
