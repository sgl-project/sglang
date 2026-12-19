# SPDX-License-Identifier: Apache-2.0
import threading
import unittest
from unittest.mock import Mock

import msgspec
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sglang.srt.managers.kv_control import contracts as kv
from sglang.srt.managers.kv_control import service as rpc
from sglang.srt.managers.kv_control.http import install_kv_control_routes
from sglang.srt.managers.kv_hints import KvHintAction, KvHintsEnvelope
from sglang.srt.utils.auth import add_api_key_middleware
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def envelope(*ids):
    target = {"kind": "tokens", "namespace": "ns", "token_ids": [1, 2]}
    src, dst = {"tier": "storage"}, {"tier": "host"}
    payload = {"target": target, "source": src, "destination": dst}
    fields = {"action_type": "sglang.prefetch", "action_version": "1.0"}
    actions = [KvHintAction(action_id=i, payload=payload, **fields) for i in ids]
    return KvHintsEnvelope(protocol_version="0.1", message_id="m", actions=actions)


class TestKVControl(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.clock = Mock(return_value=100)
        self.cache = Mock()
        self.cache._kv_control_owner_thread = threading.get_ident()
        events = Mock(state_epoch="e", state_generation=1, state_version=0)
        self.cache.tree_core.kv_events = events
        self.backend = self.cache.create_kv_control_executor.return_value
        paths = {"prefetch": [("storage", "host")]}
        caps = {"reason": None, "namespace": "ns", "directions": paths}
        self.backend.capabilities.return_value = caps
        running = kv.ExecutionUpdate(status=kv.Status.RUNNING, quiescent=False)
        self.backend.start.return_value = running
        limits = kv.Limits(retention_seconds=10)
        config = rpc.ServiceConfig(namespace="ns", limits=limits)
        self.service = rpc.KVControlService(self.cache, config, clock=self.clock)

    def test_release_fences_and_token_bounds(self):
        leases = self.service._protection
        leases.max_records = 1
        ref = Mock(context=self.service.control.context("caller"))
        release = kv.Pin(
            mode="release",
            claim_id="c",
            revision=2,
            location=kv.PublicLocation(tier="gpu"),
        )
        update, claim = leases.apply(ref, release, None, None)
        assert update.completed_steps == ("protection_released",)
        assert claim.state == "released" and claim.remaining_ttl is None
        other = msgspec.structs.replace(release, claim_id="d")
        with pytest.raises(kv.ControlError, match="capacity"):
            leases.apply(ref, other, None, None)
        with pytest.raises(kv.ControlError, match="revision"):
            leases.apply(ref, msgspec.structs.replace(release, revision=1), None, None)
        self.clock.return_value += 11
        leases.apply(ref, other, None, None)
        with pytest.raises(kv.ControlError):
            kv.validated({"namespace": "ns", "token_ids": [2**32]}, kv.TokensTarget)

    def test_prepared_ipc_owns_immutable_tokens(self):
        control = self.service.control
        body = dict(
            kind="submit",
            context=msgspec.to_builtins(control.context("router")),
            envelope=msgspec.to_builtins(envelope("a")),
        )
        command = rpc._prepare_command(body, control.limits)
        body["envelope"]["actions"][0]["payload"]["target"]["token_ids"][0] = 9
        reply = rpc.dispatch(self.service, command)
        assert reply["success"], reply
        assert self.backend.start.call_args.args[0].target.content.token_ids == (1, 2)
        assert rpc.dispatch(self.service, body)["error"]["code"] == "conflict"

    def test_atomic_preflight(self):
        for limits in (kv.Limits(max_actions=1), kv.Limits(max_active=1)):
            core = rpc.KVControl("engine", "ns", enabled=True, limits=limits)
            with pytest.raises(kv.ControlError) as err:
                core.submit(envelope("a", "b"), core.context("router"))
            assert err.value.code == "capacity"
            empty = {"active": 0, "records": 0, "messages": 0}
            assert core.registry.capacity() == empty

    def test_failure_survives_drain_ack_and_replay_until_expiry(self):
        core = self.service.control
        ctx, env = core.context("router"), envelope("a")
        cancelled = kv.ExecutionUpdate(status=kv.Status.CANCELLED, quiescent=True)
        self.backend.poll.side_effect = [RuntimeError("read failed"), cancelled]
        self.backend.cancel.return_value = None
        assert core.submit(env, ctx).results[0].status == "running"
        core.progress()
        assert core.progress()[0].status == "failed"
        self.clock.return_value = 105
        ack = core.registry.acknowledge(ctx, "m")
        assert ack.summaries[0].reason == "RuntimeError: read failed"
        replay = core.submit(env, ctx)
        assert replay.replayed and replay.summaries == ack.summaries
        self.clock.return_value = 110
        assert not core.submit(env, ctx).replayed

    def test_shard_preparation_votes_before_gathering_errors(self):
        service = self.service
        service.tp_group = object()
        service.all_shards_ready = Mock(side_effect=[True, False])
        service.shard_values = Mock(return_value=[None, ("missing", "peer miss")])
        assert service.prepare_shards(lambda: 3) == 3
        service.shard_values.assert_not_called()
        with pytest.raises(kv.ControlError, match="peer miss"):
            service.prepare_shards(lambda: 4)
        service.shard_values.assert_called_once_with(None)

    def test_config_limits(self):
        nan = float("nan")
        for field, valid, invalid in (
            ("max_pinned_gpu_ratio", (0, 1), (-0.1, 1.1, nan)),
            ("max_prefetch_backlog_ratio", (0, 64, None), (-1, 65, nan)),
            ("max_prefetch_lookahead_ratio", (0.25, 1, None), (0, -1, 1.1, nan)),
            ("pin_handoff_timeout_s", (0, 45, 300), (-1, 301, 2.5, None)),
            ("prefetch_lookahead_requests", (0, 16), (-1, 17, 1.5, None)),
        ):
            for value in (*valid, *invalid):
                limits = {field: value}
                if field != "max_pinned_gpu_ratio":
                    limits = {"cache_limits": limits}
                config = dict(namespace="ns", **limits)
                with self.subTest(field=field, value=value):
                    if value in valid:
                        rpc.parse_config(config)
                    else:
                        with pytest.raises(ValueError):
                            rpc.parse_config(config)

    def test_http_round_trip(self):
        async def send(command):
            self.cache._kv_control_owner_thread = threading.get_ident()
            return rpc.dispatch(self.service, command)

        app = FastAPI()
        install_kv_control_routes(app, lambda: Mock(kv_control=send))
        add_api_key_middleware(app, get_keys=lambda: ("user", "admin"))
        with TestClient(app) as client:

            def post(kind, **fields):
                return client.post("/v1/kv/control", json=dict(kind=kind, **fields))

            client.headers["Authorization"] = "Bearer user"
            assert client.get("/v1/kv/capabilities").status_code == 401
            client.headers["Authorization"] = "Bearer admin"
            caps = client.get("/v1/kv/capabilities").json()["data"]
            public = caps["public_protocol"]
            assert set(public["schema_versions"]) == {"sglang.pin", "sglang.prefetch"}
            assert set(public["actions"]) == {"sglang.prefetch"}
            ctx = msgspec.to_builtins(self.service.control.context("router"))
            env = msgspec.to_builtins(envelope("a"))

            def submit(context=ctx):
                return post("submit", context=context, envelope=env)

            results = submit().json()["data"]["results"]
            assert results[0]["update"]["status"] == "running"
            assert submit().json()["data"]["replayed"]
            queried = post("query", context=ctx, message_id="m")
            assert queried.json()["data"]["results"] == results
            other = ctx | {"caller_id": "peer"}
            assert post("query", context=other, message_id="m").status_code == 404
            peer = submit(other).json()["data"]["results"][0]
            assert peer["ref"] != results[0]["ref"]
            stale = submit(ctx | {"engine_epoch": "old"})
            assert stale.json()["error"]["code"] == "stale_epoch"
            env["actions"][0]["action_id"] = "b"
            assert submit().status_code == 409


if __name__ == "__main__":
    unittest.main()
