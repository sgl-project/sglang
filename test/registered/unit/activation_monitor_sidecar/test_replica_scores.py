"""One public URL, two independent scoring runtimes, deliberately no affinity."""

import asyncio
import json
import re
import socket
import sys
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
import pytest
import uvicorn
from fastapi.responses import StreamingResponse
from sglang_activation_monitor_sidecar import routing
from sglang_activation_monitor_sidecar.routing import ScoreRoute
from sglang_activation_monitor_sidecar.service import Sidecar, create_app
from test_service import CumulativeScorer, finish, input_start, rows

from sglang.srt.activation_monitors.request_id import reject_reserved_caller_rids
from sglang.srt.arg_groups.serving_hook import handle_grpc_args
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.runtime_context import (
    create_context,
    get_context,
    get_serving,
    use_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import NetworkAddress
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@asynccontextmanager
async def serve(app, sock):
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(5):
            while not server.started:
                if task.done():
                    await task
                await asyncio.sleep(0.01)
        yield
    finally:
        server.should_exit = True
        await task


def publish_members(path, addresses):
    new = path.with_suffix(".new")
    new.write_text("".join(f"{NetworkAddress(*addr)}\n" for addr in addresses))
    new.replace(path)


def launcher_context(*args):
    server = ServerArgs(
        model_path="dummy",
        grpc_port=50051,
        sidecar="sglang_activation_monitor_sidecar",
        sidecar_args=["--monitor", "probe=/unused", *args],
    )
    # --sidecar needs --grpc-port, which only the Rust server serves.
    with envs.SGLANG_RUST_SERVER.override(True):
        handle_grpc_args(server)
    return create_context(server, role="tokenizer")


@pytest.mark.parametrize("clustered", [False, True], ids=["repro", "clustered"])
def test_active_generation_via_other_replica(clustered, tmp_path, monkeypatch):
    members = tmp_path / "monitor-replicas"
    monkeypatch.setattr(routing, "DEFAULT_REPLICA_FILE", members)
    asyncio.run(check_active_generation(clustered, members))


async def check_active_generation(clustered, members):
    loop = asyncio.get_running_loop()
    hosts = ["127.0.0.1", "127.0.0.2"]
    finish_generation = asyncio.Event()
    async with AsyncExitStack() as stack:
        owner, other = [Sidecar({"probe": CumulativeScorer()}) for _ in hosts]
        first = stack.enter_context(socket.create_server((hosts[0], 0)))
        second = stack.enter_context(socket.create_server((hosts[1], 0)))
        addresses = [first.getsockname(), second.getsockname()]
        if clustered:
            publish_members(members, addresses)
        routes = [ScoreRoute.from_listener(*addr, None) for addr in addresses]
        apps = [
            create_app(s, score_route=route) for s, route in zip((owner, other), routes)
        ]
        stack.enter_context(
            use_context(
                launcher_context("--host", hosts[0], "--port", str(addresses[0][1]))
            )
        )

        @apps[0].post("/v1/chat/completions")
        async def generate():
            request = GenerateReqInput(text="hello")
            request.normalize_batch_and_arguments()
            public_id = request.rid

            # Token generation is synthetic. The scorer receives its usual lifecycle.
            def prefill():
                input_start(owner, key=public_id)
                rows(owner, 0, [1, 2, 3], key=public_id)
                owner.tick()

            await loop.run_in_executor(apps[0].state.worker, prefill)

            async def chat():
                yield f"data: {json.dumps({'id': public_id})}\n\n"
                await finish_generation.wait()

                def decode():
                    rows(owner, 3, [4], key=public_id, output_length=2)
                    finish(owner, 2, key=public_id)

                await loop.run_in_executor(apps[0].state.worker, decode)
                yield "data: [DONE]\n\n"

            return StreamingResponse(chat(), media_type="text/event-stream")

        class LoadBalancer(httpx.AsyncHTTPTransport):
            async def handle_async_request(self, request):
                assert request.url.host == "public.test"
                host, port = addresses[0 if request.method == "POST" else 1]
                request.url = request.url.copy_with(host=host, port=port)
                return await super().handle_async_request(request)

        owner_server = await stack.enter_async_context(AsyncExitStack())
        await owner_server.enter_async_context(serve(apps[0], first))
        await stack.enter_async_context(serve(apps[1], second))
        client = await stack.enter_async_context(
            httpx.AsyncClient(base_url="http://public.test", transport=LoadBalancer())
        )
        chat = await stack.enter_async_context(
            client.stream("POST", "/v1/chat/completions")
        )
        stack.callback(finish_generation.set)
        chunks = chat.aiter_lines()
        rid = json.loads((await anext(chunks)).removeprefix("data: "))["id"]
        assert re.fullmatch(r"[A-Za-z0-9_-]+", rid)
        path = f"/v1/monitor_scores/{rid}"
        snapshot = await client.get(path, params={"scope": "input"})
        if not clustered:
            assert snapshot.status_code == 404
            assert snapshot.json()["scorer_instance_id"] == other.instance_id
            assert (await client.get(path + "/stream")).status_code == 404
            return

        snapshot.raise_for_status()
        assert snapshot.json()["scorer_instance_id"] == owner.instance_id
        assert snapshot.json()["monitors"]["probe"]["scores"] == [[1], [3], [6]]
        async with client.stream(
            "GET", path + "/stream", params={"limit": 1}
        ) as stream:
            stream.raise_for_status()
            lines = stream.aiter_lines()
            assert await anext(lines) == "event: scores"
            first_score = json.loads((await anext(lines)).removeprefix("data: "))
            assert first_score["status"] == "running"
            assert first_score["monitors"]["probe"]["scores"] == [[6]]
        # Disconnect while generation is live. The proxy must release the owner's pin.
        async with asyncio.timeout(3):
            while await loop.run_in_executor(
                apps[0].state.worker, lambda: owner.resolve(rid).pins
            ):
                await asyncio.sleep(0.01)
        async with client.stream(
            "GET", path + "/stream", params={"since": first_score["cursor"]}
        ) as stream:
            stream.raise_for_status()
            finish_generation.set()
            data = [
                line[6:]
                async for line in stream.aiter_lines()
                if line.startswith("data: ")
            ]
            assert data.pop() == "[DONE]"
            assert [
                row
                for event in data
                for row in json.loads(event)["monitors"]["probe"]["scores"]
            ] == [[10]]
        resumed = await client.get(
            "/v1/monitor_scores", params={"rid": rid, "since": first_score["cursor"]}
        )
        assert resumed.json()["monitors"]["probe"]["scores"] == [[10]]
        assert (await client.get("/v1/monitor_scores/missing")).status_code == 404

        expired = await client.get(path + "0")
        assert expired.status_code == 404
        assert expired.json()["scorer_instance_id"] == owner.instance_id

        # A is still serving. Removing it from membership must prevent forwarding.
        publish_members(members, [addresses[1]])
        removed = await client.get(path)
        assert removed.status_code == 404
        assert removed.json()["scorer_instance_id"] == other.instance_id

        # Unavailable membership cannot fall back to a stale snapshot.
        members.unlink()
        assert (await client.get(path)).status_code == 503
        members.write_text("invalid endpoint\n")
        assert (await client.get(path)).status_code == 503
        await loop.run_in_executor(
            apps[1].state.worker, input_start, other, "caller-id"
        )
        assert (await client.get("/v1/monitor_scores/caller-id")).status_code == 200
        publish_members(members, addresses)
        assert (await client.get(path)).json()[
            "scorer_instance_id"
        ] == owner.instance_id

        await owner_server.aclose()
        assert (await client.get(path)).status_code == 503

        # A is offline, but B still serves its own generation through the same URL.
        b_rid = f"am1_{routes[1].owner}_1234"
        await loop.run_in_executor(apps[1].state.worker, input_start, other, b_rid)
        local = await client.get(f"/v1/monitor_scores/{b_rid}")
        local.raise_for_status()
        assert local.json()["scorer_instance_id"] == other.instance_id


@pytest.mark.parametrize("address", ["192.0.2.10", "2001:db8::a"])
def test_only_listed_scorer_addresses_can_receive_a_lookup(address, tmp_path):
    members = tmp_path / "monitor-replicas"
    owner = ScoreRoute(address, 8123, members)
    other = ScoreRoute("192.0.2.11", 8001, members)
    rid = f"chatcmpl-am1_{owner.owner}_1234"
    publish_members(members, [(address, 8123)])
    assert asyncio.run(owner.remote_address(rid)) is None
    assert asyncio.run(other.remote_address(rid)) == (address, 8123)
    # The same IP with a different port is a different destination.
    publish_members(members, [(address, 8124)])
    assert asyncio.run(other.remote_address(rid)) is None
    assert asyncio.run(other.remote_address("caller-chosen-id")) is None


def test_launcher_uses_private_address_and_preserves_custom_ids(tmp_path, monkeypatch):
    members = tmp_path / "monitor-replicas"
    publish_members(members, [("192.0.2.10", 8001)])
    monkeypatch.setenv("SGLANG_HOST_IP", "192.0.2.10")
    with use_context(launcher_context("--replica-file", str(members))):
        assert get_serving().sidecar_args[-2:] == [
            "--advertise-address",
            "192.0.2.10:8001",
        ]
        request = GenerateReqInput(text=["first", "second"])
        request.normalize_batch_and_arguments()
        other = ScoreRoute("192.0.2.20", 8001, members)
        assert len(set(request.rid)) == 2
        for rid in request.rid:
            assert asyncio.run(other.remote_address(rid)) == ("192.0.2.10", 8001)
        custom = GenerateReqInput(text="hello", rid="caller-id")
        custom.normalize_batch_and_arguments()
        assert custom.rid == "caller-id"
    with get_context().override_server_args(activation_monitor_score_owner=None):
        assert re.fullmatch(r"[0-9a-f]{32}", custom.regenerate_rid())


def test_caller_rids_cannot_abort_owner_tagged_requests(tmp_path, monkeypatch):
    """With owner routing on, a caller rid that is a prefix of a generated rid
    would abort every generated request on disconnect; admission rejects it."""
    members = tmp_path / "monitor-replicas"
    publish_members(members, [("192.0.2.10", 8001)])
    monkeypatch.setenv("SGLANG_HOST_IP", "192.0.2.10")
    abort_prefixes = ["", "a", "am", "am1", "am1_"]
    impersonations = ["am1_x", "chatcmpl-am1_x", "cmpl-am1_x"]
    with use_context(launcher_context("--replica-file", str(members))):
        generated = GenerateReqInput(text="hello")
        generated.normalize_batch_and_arguments()
        assert all(generated.rid.startswith(rid) for rid in abort_prefixes)
        for rid in abort_prefixes + impersonations:
            with pytest.raises(ValueError, match="reserved"):
                reject_reserved_caller_rids(GenerateReqInput(text="hello", rid=rid))
        with pytest.raises(ValueError, match="reserved"):
            reject_reserved_caller_rids(
                GenerateReqInput(text=["x", "y"], rid=["ok", "a"])
            )
        for rid in (None, "caller-id", ["ok-1", "ok-2"], "b"):
            reject_reserved_caller_rids(GenerateReqInput(text="hello", rid=rid))
    with get_context().override_server_args(activation_monitor_score_owner=None):
        reject_reserved_caller_rids(GenerateReqInput(text="hello", rid="a"))


def test_advertised_address_and_startup_diagnostic(tmp_path, caplog, monkeypatch):
    from sglang_activation_monitor_sidecar.__main__ import argument_parser

    members = tmp_path / "monitor-replicas"
    publish_members(members, [("192.0.2.7", 9100)])
    serving = launcher_context(
        "--replica-file",
        str(members),
        "--host",
        "0.0.0.0",
        "--port",
        "8001",
        "--advertise-address",
        "192.0.2.7:9100",
    ).config_bag("serving")
    monkeypatch.setenv("SGLANG_HOST_IP", "192.0.2.99")
    args = argument_parser().parse_args(serving.sidecar_args)
    route = ScoreRoute.from_listener(
        args.host, args.port, args.replica_file, args.advertise_address
    )
    assert serving.activation_monitor_score_owner == route.owner
    route.check_local_membership()
    assert not caplog.records
    publish_members(members, [("192.0.2.7", 8001)])
    route.check_local_membership()
    assert "192.0.2.7:9100" in caplog.text and str(members) in caplog.text


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
