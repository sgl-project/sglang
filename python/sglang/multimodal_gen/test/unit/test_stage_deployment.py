# SPDX-License-Identifier: Apache-2.0
"""Contracts, placement, and real coordinator fan-out/join without model weights."""

import asyncio
import base64
import json
import pickle
import sys
import threading
from dataclasses import dataclass
from graphlib import CycleError
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
import zmq
import zmq.asyncio

import sglang.multimodal_gen.runtime.disaggregation.deployment.launch as deployment_launch
import sglang.multimodal_gen.runtime.disaggregation.deployment.worker as deployment_worker
import sglang.multimodal_gen.runtime.entrypoints.launch_server as launch_module
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.wan import WanT2V_1_3B_SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.deployment import client, transport
from sglang.multimodal_gen.runtime.disaggregation.deployment.coordinator import (
    DeploymentServer,
)
from sglang.multimodal_gen.runtime.disaggregation.deployment.payload import (
    capture_request,
    decode_rank_data,
    encode_rank_data,
    load_reply,
    pack_fields,
    restore_request,
    unpack_fields,
)
from sglang.multimodal_gen.runtime.disaggregation.deployment.plan import (
    REQUEST_CONTEXT,
    Deployment,
    ExecutionPlan,
    RoleSpec,
    StageSpec,
)
from sglang.multimodal_gen.runtime.disaggregation.deployment.transport import rpc
from sglang.multimodal_gen.runtime.disaggregation.deployment.worker import (
    DeploymentWorker,
    run_partition,
    run_stage_worker,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.buffer import (
    SlotHandle,
    TransferTensorBuffer,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_message,
    encode_message,
    local_types,
    request_types,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    LTX2FlowMatchScheduler,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.executors.sync_executor import (
    SyncExecutor,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.postprocess import (
    PostprocessStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser
from sglang.multimodal_gen.runtime.utils.image_io import inline_local_image_paths
from sglang.srt.utils.network import get_free_port


def specs():
    return (
        StageSpec(
            "text", outputs=("extra.text",), components=("text_encoder",), after=()
        ),
        StageSpec("image", outputs=("extra.image",), components=("vae",), after=()),
        StageSpec(
            "denoise",
            inputs=("extra.text", "extra.image"),
            outputs=("latents",),
            components=("transformer",),
            after=(),
        ),
        StageSpec(
            "decode",
            inputs=("latents",),
            outputs=("result.output",),
            components=("vae",),
        ),
    )


@pytest.mark.parametrize(
    "argv, expected, stages",
    [([], 8, ()), (["--disagg-max-slots-per-instance", "3"], 3, specs())],
)
def test_stage_launch_uses_real_server_args_capacity(
    monkeypatch, argv, expected, stages
):
    parser = FlexibleArgumentParser()
    ServerArgs.add_disagg_cli_args(parser)
    options = parser.parse_args(argv)
    # model/device resolution is external to this launch-option contract
    monkeypatch.setattr(ServerArgs, "__post_init__", lambda self: None)
    args = ServerArgs(
        model_path="unused",
        stage_deployment="plan.json",
        scheduler_ports=[19021],
        disagg_max_slots_per_instance=options.disagg_max_slots_per_instance,
    )
    deployment = Deployment(
        {
            stage.name: RoleSpec((stage.name,), (f"tcp://127.0.0.1:{19100 + i}",))
            for i, stage in enumerate(specs())
        },
        stages=stages,
    )
    monkeypatch.setattr(Deployment, "load", lambda _: deployment)
    monkeypatch.setattr(
        deployment_launch,
        "get_model_info",
        # a deployment that names its stages needs no pipeline
        lambda *args, **kwargs: SimpleNamespace(
            pipeline_cls=None if stages else SimpleNamespace(stage_specs=specs())
        ),
    )
    monkeypatch.setattr(
        deployment_launch, "resolve_sampling_params_cls", lambda _: SamplingParams
    )
    monkeypatch.setattr(launch_module, "configure_logger", lambda _: None)
    monkeypatch.setattr(launch_module, "launch_http_server_only", lambda _: None)
    started = []
    monkeypatch.setattr(
        DeploymentServer,
        "start",
        lambda server, endpoint: started.append(server.capacity),
    )
    monkeypatch.setattr(DeploymentServer, "stop", lambda server: None)

    deployment_launch.launch_stage_deployment(args)

    assert started == [expected]


@pytest.mark.parametrize("capacity", [0, -1])
def test_stage_launch_rejects_nonpositive_capacity(monkeypatch, capacity):
    monkeypatch.setattr(ServerArgs, "__post_init__", lambda self: None)
    args = ServerArgs(model_path="unused", disagg_max_slots_per_instance=capacity)

    with pytest.raises(ValueError, match="timeout and capacity must be positive"):
        deployment_launch.launch_stage_deployment(args)


def test_contracts_compile_and_tensor_tree_round_trip():
    plan = ExecutionPlan.compile(
        Deployment(
            {
                stage.name: RoleSpec((stage.name,), (f"tcp://127.0.0.1:{19000 + i}",))
                for i, stage in enumerate(specs())
            }
        ),
        specs(),
    )
    assert not plan.roles["text"].dependencies
    assert not plan.roles["image"].dependencies
    assert plan.roles["denoise"].dependencies == {"text", "image"}
    assert plan.roles["denoise"].inputs == {
        "extra.text": "text",
        "extra.image": "image",
    }
    assert plan.roles["decode"].components == {"vae"}
    values = {
        "extra.text": (torch.arange(5), {"mask": torch.ones(5, dtype=torch.bool)}),
        "extra.image": None,
        "empty": torch.empty(0, 3),
    }
    tensors, scalar = pack_fields(values)
    restored = unpack_fields(tensors, scalar)
    torch.testing.assert_close(restored["extra.text"][0], values["extra.text"][0])
    assert restored["extra.image"] is None
    assert restored["empty"].shape == (0, 3)
    with pytest.raises(ValueError):
        unpack_fields({}, scalar)
    with pytest.raises(TypeError):
        pack_fields({"required": object()})


def test_automatic_context_compiles_three_separate_roles():
    stages = (
        StageSpec("encode", components=("text_encoder", "tokenizer")),
        StageSpec("denoise", components=("transformer", "scheduler")),
        StageSpec("decode", components=("vae",)),
    )
    plan = ExecutionPlan.compile(
        Deployment(
            {
                name: RoleSpec((index,), (f"tcp://localhost:{19000 + index}",))
                for index, name in enumerate(("encoder", "denoiser", "decoder"))
            }
        ),
        stages,
    )
    assert plan.order == ("encoder", "denoiser", "decoder")
    assert plan.roles["denoiser"].inputs == {REQUEST_CONTEXT: "encoder"}
    assert plan.roles["decoder"].inputs == {REQUEST_CONTEXT: "denoiser"}
    assert plan.roles["encoder"].components == {"text_encoder", "tokenizer"}
    assert plan.outputs == {"result.output": "decoder"}
    assert REQUEST_CONTEXT not in plan.roles["decoder"].outputs


def test_request_context_preserves_nested_state_rng_and_aliases():
    req = Req(prompt="original", width=512, height=512)
    req.width = 640
    generator = torch.Generator().manual_seed(42)
    torch.randn(7, generator=generator)
    req.generator = [generator, generator]
    req.prompt_embeds = [torch.arange(6).reshape(2, 3)]
    req.extra["model_specific"] = {"mask": req.prompt_embeds[0], "sizes": (640, 512)}
    req.scheduler = SimpleNamespace(sigmas=torch.linspace(1, 0, 4), step_index=2)
    context = capture_request(req)
    # the control-plane structure contains tensor references, never tensor storage
    assert len(context["tensors"]) == 3
    tensors, scalar = pack_fields({REQUEST_CONTEXT: context})
    received = unpack_fields(tensors, scalar)[REQUEST_CONTEXT]
    restored = Req(prompt="receiver")
    metrics = restored.metrics
    restore_request(restored, received, "cpu")
    assert restored.width == 640
    assert restored.extra["model_specific"]["sizes"] == (640, 512)
    assert restored.extra["model_specific"]["mask"] is restored.prompt_embeds[0]
    assert restored.generator[0] is restored.generator[1]
    assert restored.metrics is metrics
    assert restored.scheduler.step_index == 2
    torch.testing.assert_close(restored.scheduler.sigmas, req.scheduler.sigmas)
    torch.testing.assert_close(
        torch.randn(16, generator=restored.generator[0]),
        torch.randn(16, generator=req.generator[0]),
        rtol=0,
        atol=0,
    )
    req.extra["module"] = torch.nn.Linear(2, 2)
    with pytest.raises(TypeError, match="Model modules"):
        capture_request(req)


@pytest.mark.parametrize(
    "tensor",
    [
        torch.tensor(3),
        torch.tensor(0.5),
        torch.tensor(True),
        torch.arange(6).reshape(2, 3).T,
    ],
)
def test_context_tensor_buffer_handles_scalars_and_views(tensor):
    buffer = object.__new__(TransferTensorBuffer)
    buffer._pool = torch.empty(64, dtype=torch.uint8)
    slot = SlotHandle(request_id="context", offset=0, size=64)
    assert buffer.write_tensor(slot, tensor) == tensor.numel() * tensor.element_size()
    restored = buffer.read_tensor(slot, list(tensor.shape), tensor.dtype)
    torch.testing.assert_close(restored, tensor, rtol=0, atol=0)


@pytest.mark.parametrize("selectors", [(0, 1, 2, 3), ("text", 1, "denoise", 3)])
def test_stage_indices_resolve_to_registered_names(tmp_path, selectors):
    path = tmp_path / "deployment.json"
    path.write_text(
        json.dumps(
            {
                "roles": {
                    stage.name: {
                        "stages": [selector],
                        "endpoints": [f"tcp://localhost:{19000 + index}"],
                    }
                    for index, (stage, selector) in enumerate(zip(specs(), selectors))
                }
            }
        )
    )
    plan = ExecutionPlan.compile(Deployment.load(path), specs())
    assert [role.stages for role in plan.roles.values()] == [
        (stage.name,) for stage in specs()
    ]
    assert plan.roles["denoise"].dependencies == {"text", "image"}
    # indices refer to the full contract list, not the selected subgraph
    subset = ExecutionPlan.compile(
        Deployment(
            {"image": RoleSpec((1,), ("tcp://localhost:1",))},
            outputs=("extra.image",),
        ),
        specs(),
    )
    assert subset.roles["image"].stages == ("image",)
    grouped = ExecutionPlan.compile(
        Deployment({"worker": RoleSpec((3, 1, 0, 2), ("tcp://localhost:1",))}),
        specs(),
    )
    assert grouped.roles["worker"].stages == tuple(stage.name for stage in specs())


@pytest.mark.parametrize(
    "selectors", [(-1,), (4,), (True,), (1.0,), ("0",), (0, "text")]
)
def test_invalid_stage_indices_rejected(selectors):
    with pytest.raises(ValueError):
        ExecutionPlan.compile(
            Deployment({"worker": RoleSpec(selectors, ("tcp://localhost:1",))}),
            specs(),
        )


def test_request_context_remaps_the_sender_device_to_the_receiver():
    # torch.device needs no card, so the remap is checked for every device type.
    for sender, receiver in (("cuda", "cuda:1"), ("xpu", "xpu:1")):
        req = Req(prompt="original")
        req.extra["devices"] = (torch.device(sender, 0), torch.device("cpu"))
        context = capture_request(req)
        tensors, scalar = pack_fields({REQUEST_CONTEXT: context})
        received = unpack_fields(tensors, scalar)[REQUEST_CONTEXT]
        restored = Req(prompt="receiver")
        restore_request(restored, received, receiver)
        assert restored.extra["devices"] == (
            torch.device(receiver),
            torch.device("cpu"),
        )


def test_worker_retains_reusable_model_outputs():
    buffer = torch.zeros(2)

    def forward(req):
        buffer.add_(1)
        req.latents = buffer
        return req

    worker = object.__new__(DeploymentWorker)
    worker.device = "cpu"
    worker.device_module = SimpleNamespace(
        set_device=lambda *args: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_reserved=lambda: 1024**2,
        Event=lambda: SimpleNamespace(record=lambda: None),
    )
    worker.role = SimpleNamespace(outputs=("latents",))
    worker.scheduler = SimpleNamespace(
        server_args=None,
        worker=SimpleNamespace(forward_request=forward),
        _is_multi_rank=lambda: False,
    )
    first, _, _, peak = worker._execute(Req(prompt="first"))
    second, *_ = worker._execute(Req(prompt="second"))
    torch.testing.assert_close(first["latents"], torch.ones(2))
    torch.testing.assert_close(second["latents"], torch.full((2,), 2.0))
    assert peak == 1


def test_stage_runner_leaves_monolithic_runs_untouched():
    def execute(stage, current):
        return OutputBatch(output=torch.ones(1))

    executor = object.__new__(SyncExecutor)
    runner = executor.stage_runner(SimpleNamespace(stage_deployment=None), execute)
    assert runner is execute


def test_deployed_postprocess_can_precede_another_stage():
    stages = [object(), object()]
    req = Req(prompt="test")

    def execute(stage, current):
        if stage is stages[0]:
            return OutputBatch(output=torch.ones(3, 2, 2))
        current.output = current.output + 1
        return current

    executor = object.__new__(SyncExecutor)
    run = executor.stage_runner(SimpleNamespace(stage_deployment="plan"), execute)
    current = run(stages[0], req)
    assert current is req
    current = run(stages[1], current)
    assert current is req
    torch.testing.assert_close(current.output, torch.full((3, 2, 2), 2.0))


def test_inline_local_image_paths_passes_through_non_files(tmp_path):
    local = tmp_path / "ref.png"
    local.write_bytes(b"png")
    others = [
        "https://example.com/x.png",
        "http://[bad/x.png",
        "data:image/png;base64," + "A" * 8192,
        "x" * 5000,
        None,
    ]
    inlined = inline_local_image_paths([str(local), *others])
    assert inlined[0] == "data:application/octet-stream;base64," + base64.b64encode(
        b"png"
    ).decode("ascii")
    assert inlined[1:] == others


def test_postprocess_stage_matches_monolithic_decode_output():
    calls = []

    class Config:
        def post_decoding(self, frames, server_args):
            calls.append("post_decoding")
            return frames * 2

        def postprocess_decoded_batch(self, frames, batch, server_args):
            calls.append("postprocess_decoded_batch")
            return frames[:, :, 1:]

    req = Req(prompt="test")
    req.output = torch.ones(1, 3, 4, 2, 2)
    req.audio = torch.zeros(1, 2, 8)
    req.audio_sample_rate = 16000
    result = PostprocessStage().forward(req, SimpleNamespace(pipeline_config=Config()))
    assert calls == ["post_decoding", "postprocess_decoded_batch"]
    torch.testing.assert_close(result.output, torch.full((1, 3, 3, 2, 2), 2.0))
    assert result.audio is req.audio
    assert result.audio_sample_rate == 16000


@pytest.mark.parametrize(
    "roles",
    [
        {
            "a": RoleSpec(("text", "denoise"), ("tcp://localhost:1",)),
            "b": RoleSpec(("image", "decode"), ("tcp://localhost:2",)),
        },
        {"a": RoleSpec(("text", "unknown"), ("tcp://localhost:1",))},
        {
            "a": RoleSpec(("text",), ("tcp://localhost:1",)),
            "b": RoleSpec(("text",), ("tcp://localhost:2",)),
        },
    ],
)
def test_invalid_partition_rejected(roles):
    with pytest.raises((ValueError, CycleError)):
        ExecutionPlan.compile(Deployment(roles), specs())


@pytest.mark.parametrize("colocate_writes", [False, True])
def test_exports_use_the_producing_roles_final_writer(colocate_writes):
    stages = (
        StageSpec("first", outputs=("extra.value",)),
        StageSpec("consume", inputs=("extra.value",), outputs=("result.output",)),
        StageSpec("last", outputs=("extra.value",)),
    )
    roles = {
        "producer": RoleSpec(
            ("first", "last") if colocate_writes else ("first",), ("tcp://localhost:1",)
        ),
        "consumer": RoleSpec(("consume",), ("tcp://localhost:2",)),
    }
    if colocate_writes:
        with pytest.raises(ValueError, match="overwritten version"):
            ExecutionPlan.compile(Deployment(roles), stages)
    else:
        roles["later"] = RoleSpec(("last",), ("tcp://localhost:3",))
        plan = ExecutionPlan.compile(Deployment(roles), stages)
        assert plan.roles["consumer"].inputs == {"extra.value": "producer"}


def test_coordinator_parallel_join_and_cleanup():
    async def run():
        context = zmq.asyncio.Context()
        sockets, tasks, completed, live = [], [], set(), set()
        both_started = asyncio.Event()
        require_join = True
        started = set()

        async def peer(name, socket):
            while True:
                message = decode_message(await socket.recv(), request_types())
                method = message["method"]
                if method == "execute":
                    if require_join and name in ("text", "image"):
                        started.add(name)
                        if len(started) == 2:
                            both_started.set()
                        await asyncio.wait_for(both_started.wait(), 2)
                    if name == "denoise":
                        assert {"text", "image"} <= completed
                        assert {
                            item["ticket"].split(":")[-1] for item in message["sources"]
                        } == {"text", "image"}
                    completed.add(name)
                    live.add(message["ticket"])
                    reply = {
                        "ticket": message["ticket"],
                        "sizes": {path: 0 for path in plan.roles[name].outputs},
                    }
                else:
                    live.discard(message["ticket"])
                    reply = {}
                await socket.send(encode_message(reply))

        roles = {}
        for stage in specs():
            socket = context.socket(zmq.REP)
            socket.setsockopt(zmq.LINGER, 0)
            port = socket.bind_to_random_port("tcp://127.0.0.1")
            sockets.append(socket)
            roles[stage.name] = RoleSpec((stage.name,), (f"tcp://127.0.0.1:{port}",))
        plan = ExecutionPlan.compile(Deployment(roles), specs())
        server = DeploymentServer(plan, timeout=5, capacity=1)
        server.context = context
        for name, socket in zip(roles, sockets):
            tasks.append(asyncio.create_task(peer(name, socket)))
        try:
            result = await server.execute(
                Req(image_path=["data:image/png;base64," + "A" * 1024])
            )
            assert completed == set(roles)
            assert result["sources"][0]["fields"] == ["result.output"]
            await server.release(result["lease"])
            assert not live
            require_join = False
            completed.clear()
            result = await server.execute(Req(prompt="text only"), role="text")
            assert completed == {"text"}
            assert result["sources"][0]["fields"] == ["extra.text"]
            await server.release(result["lease"])
            assert not live
            with pytest.raises(KeyError):
                await server.execute(
                    Req(prompt="text only"), ["extra.image"], role="text"
                )
            assert not live
            control = context.socket(zmq.ROUTER)
            sockets.append(control)
            port = control.bind_to_random_port("tcp://127.0.0.1")
            endpoint = f"tcp://127.0.0.1:{port}"

            async def control_peer():
                while True:
                    frames = await control.recv_multipart()
                    await server._handle(
                        control,
                        frames[:-1],
                        decode_message(frames[-1], request_types()),
                    )

            tasks.append(asyncio.create_task(control_peer()))
            descriptor = await rpc(
                context,
                endpoint,
                {
                    "method": "encode",
                    "job_id": "leased",
                    "request": Req(prompt="leased"),
                    "outputs": None,
                },
                5,
            )
            assert server.admission.locked()
            for _ in range(2):
                await rpc(
                    context,
                    endpoint,
                    {"method": "release", "lease": descriptor["lease"]},
                    5,
                )
            assert not live and not server.admission.locked()
            # a cancel that overtakes its encode request must not leave a lease behind
            await rpc(context, endpoint, {"method": "cancel", "job_id": "late"}, 5)
            with pytest.raises(RuntimeError, match="cancelled"):
                await rpc(
                    context,
                    endpoint,
                    {
                        "method": "encode",
                        "job_id": "late",
                        "request": Req(prompt="late"),
                        "outputs": None,
                    },
                    5,
                )
            assert not server.leases and not server.cancelled and not live
            await server.admission.acquire()
            assert server.admission.locked()
            server.admission.release()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for socket in sockets:
                socket.close()
            context.term()

    asyncio.run(run())


def test_empty_partition_error_is_not_success():
    device_module = SimpleNamespace(
        reset_peak_memory_stats=lambda: None, max_memory_reserved=lambda: 0
    )

    def fail(*args):
        raise RuntimeError("")

    scheduler = SimpleNamespace(
        worker=SimpleNamespace(forward_request=fail),
        server_args=None,
        _is_multi_rank=lambda: False,
    )
    assert (
        run_partition(scheduler, SimpleNamespace(extra={}), device_module)
        == "RuntimeError"
    )


def test_non_root_stage_rank_runs_partition_on_its_device(monkeypatch):
    calls = []
    monkeypatch.setattr(
        deployment_worker.current_platform, "get_device", lambda local_rank: "cpu"
    )
    monkeypatch.setattr(
        deployment_worker, "broadcast_request", lambda scheduler, req: "req"
    )
    monkeypatch.setattr(
        deployment_worker,
        "run_partition",
        lambda scheduler, req, device_module: calls.append((req, device_module)),
    )
    pending = iter([object(), None])
    scheduler = SimpleNamespace(
        gpu_id=1,
        worker=SimpleNamespace(local_rank=1),
        _broadcast_to_all_ranks=lambda _: next(pending),
    )
    run_stage_worker(scheduler)
    assert calls == [("req", torch.cpu)]


@pytest.mark.parametrize("error", ["invalid encoder input", ""])
def test_client_failure_cancels_outstanding_rpc(monkeypatch, error):
    closed = []

    class NoGpuTransport:
        def __init__(self, *args):
            pass

        def close(self):
            closed.append(True)

    monkeypatch.setattr(client, "TensorTransport", NoGpuTransport)

    async def run():
        context = zmq.asyncio.Context()
        socket = context.socket(zmq.ROUTER)
        socket.setsockopt(zmq.LINGER, 0)
        port = socket.bind_to_random_port("tcp://127.0.0.1")

        async def peer():
            first = True
            while True:
                frames = await socket.recv_multipart()
                message = decode_message(frames[-1], request_types())
                if message["method"] == "encode":
                    if not first:
                        continue
                    first = False
                    reply = {"error": error}
                else:
                    reply = {}
                await socket.send_multipart([*frames[:-1], encode_message(reply)])

        task = asyncio.create_task(peer())
        try:
            with pytest.raises(
                RuntimeError, match=error or "Remote deployment request failed"
            ):
                async with client.EncodingClient(f"tcp://127.0.0.1:{port}") as encoder:
                    await asyncio.gather(encoder.encode({}), encoder.encode({}))
            assert closed
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            socket.close()
            context.term()

    asyncio.run(asyncio.wait_for(run(), 5))


def test_client_prefetch_is_bounded_ordered_and_cleans_up(monkeypatch):
    class NoGpuTransport:
        def __init__(self, *args):
            pass

        def close(self):
            pass

    monkeypatch.setattr(client, "TensorTransport", NoGpuTransport)

    async def run():
        active, seen = set(), []
        peak = 0

        async def remote(self, request, outputs, role):
            nonlocal peak
            active.add(request)
            seen.append(request)
            peak = max(peak, len(active))
            try:
                await asyncio.sleep(0.02 if request % 2 == 0 else 0)
                if request == -1:
                    raise RuntimeError("invalid sample")
                return {role: torch.full((request + 1,), request)}
            finally:
                active.remove(request)

        monkeypatch.setattr(client.EncodingClient, "_encode", remote)
        async with client.EncodingClient("unused", max_in_flight=2) as encoder:
            async with encoder.prefetch(range(6), role="text", depth=3) as batches:
                for index in range(6):
                    result = await anext(batches)
                    torch.testing.assert_close(
                        result["text"], torch.full((index + 1,), index)
                    )
                    await asyncio.sleep(0.03)  # slow consumer must not drain the input
                    assert len(seen) <= index + 4
                with pytest.raises(StopAsyncIteration):
                    await anext(batches)
            assert peak == 2 and not active and not encoder.pending
            async with encoder.prefetch(range(100), role="text", depth=3) as batches:
                await anext(batches)
            assert not active and not encoder.pending
            with pytest.raises(RuntimeError, match="invalid sample"):
                async with encoder.prefetch([0, -1, 2, 3], role="text") as batches:
                    async for _ in batches:
                        pass
            assert not active and not encoder.pending
            result = await encoder.encode(0, role="image")
            assert result["image"].tolist() == [0]

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("cancel", [False, True])
def test_receive_waits_for_copy_before_freeing_slot(monkeypatch, cancel):
    entered, complete = threading.Event(), threading.Event()
    freed = []
    tensors, scalar = pack_fields({"extra.value": torch.ones(2)})

    class CopyEvent:
        def synchronize(self):
            entered.set()
            assert complete.wait(2)

    def load(key, manifest, device, *, stream):
        assert stream is receiver.receive_stream
        return tensors, CopyEvent()

    def free(key):
        assert complete.is_set()
        freed.append(key)

    async def reply(*args):
        return {"manifest": {}, "scalar": scalar}

    monkeypatch.setattr(transport, "rpc", reply)
    receiver = object.__new__(transport.TensorTransport)
    receiver.device = torch.device("cpu")
    receiver.receive_stream = object()
    receiver.manager = SimpleNamespace(
        allocate_receive_slot=lambda *args: SimpleNamespace(
            slot=SimpleNamespace(offset=0)
        ),
        session_id="test",
        pool_data_ptr=0,
        load_tensors_async=load,
        free_receive_slot=free,
    )

    async def run():
        source = {
            "fields": ["extra.value"],
            "sizes": {"extra.value": 8},
            "endpoint": "unused",
            "ticket": "test",
        }
        task = asyncio.create_task(receiver.receive(None, source, 1))
        # another coroutine can run while the receive stream is busy
        assert await asyncio.to_thread(entered.wait, 1)
        assert not freed
        if cancel:
            task.cancel()
            timer = threading.Timer(0.02, complete.set)
            timer.start()
            with pytest.raises(asyncio.CancelledError):
                await task
            timer.join()
        else:
            complete.set()
            assert (await task)["extra.value"].tolist() == [1, 1]
        assert len(freed) == 1

    asyncio.run(asyncio.wait_for(run(), 5))


@dataclass
class _UnknownMetadata:
    pass


@pytest.mark.parametrize("coordinator", [True, False])
def test_stage_router_rejects_unknown_types_and_keeps_serving(coordinator):
    async def run():
        socket = AsyncMock()
        allowed = request_types(WanT2V_1_3B_SamplingParams)

        async def decode(message):
            return await transport.decode_request(
                socket,
                [b"peer", b"", encode_message(message)],
                allowed,
                coordinator=coordinator,
            )

        assert await decode({"method": "ping", "extra": _UnknownMetadata()}) is None
        assert await decode([]) is None
        assert await decode({"method": "ping"}) == {"method": "ping"}
        assert socket.send_multipart.await_count == 2
        req = Req(sampling_params=WanT2V_1_3B_SamplingParams(), request_id="stage")
        if coordinator:
            assert (await decode([req]))[0].request_id == "stage"
        else:
            assert await decode(req) is None
            message = await decode({"method": "execute", "request": req})
            assert message["request"].request_id == "stage"

    asyncio.run(run())


def test_stage_rpc_rejects_unregistered_reply_and_closes_socket():
    socket = Mock()
    socket.send = AsyncMock()
    socket.recv = AsyncMock(return_value=encode_message({"values": _UnknownMetadata()}))
    context = SimpleNamespace(socket=lambda _: socket)
    with pytest.raises(ValueError):
        asyncio.run(rpc(context, "tcp://127.0.0.1:1234", {"method": "ping"}, 5))
    socket.close.assert_called_once()


def test_rank_broadcast_preserves_ltx_scheduler():
    req = Req(prompt="ltx")
    req.scheduler = LTX2FlowMatchScheduler()
    req.scheduler.set_timesteps(sigmas=[1.0, 0.5], device="cpu")

    (received,) = decode_rank_data(
        encode_rank_data([req]), local_types(type(req.sampling_params))
    )
    assert type(received.scheduler) is LTX2FlowMatchScheduler
    torch.testing.assert_close(received.scheduler.sigmas, req.scheduler.sigmas)
    received.scheduler.set_timesteps(sigmas=[0.4, 0.2], device="cpu")
    torch.testing.assert_close(received.scheduler.sigmas, torch.tensor([0.4, 0.2, 0.0]))

    class UnregisteredScheduler(LTX2FlowMatchScheduler):
        pass

    req.scheduler = UnregisteredScheduler()
    with pytest.raises(TypeError, match="Unsupported media field"):
        encode_rank_data([req])


def test_rank_broadcast_supports_local_and_diffusers_schedulers():
    import diffusers.schedulers as diffusers_schedulers
    import msgspec

    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_dpm_solver_multistep import (
        DPMSolverMultistepScheduler,
    )
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_helios import (
        HeliosScheduler,
        HeliosSchedulerConfig,
    )
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_self_forcing_flow_match import (
        SelfForcingFlowMatchScheduler,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ideogram import (
        Ideogram4Scheduler,
    )

    for scheduler in (
        HeliosScheduler(num_train_timesteps=100, shift=2.0),
        DPMSolverMultistepScheduler(),
        SelfForcingFlowMatchScheduler(),
        Ideogram4Scheduler(),
        diffusers_schedulers.DDIMScheduler(),
    ):
        req = Req(prompt="sched")
        req.scheduler = scheduler
        (received,) = decode_rank_data(encode_rank_data([req]), local_types())
        assert type(received.scheduler) is type(scheduler)
        if isinstance(scheduler, HeliosScheduler):
            assert isinstance(received.scheduler.config, HeliosSchedulerConfig)
            assert received.scheduler.config.shift == 2.0

    bad = msgspec.msgpack.encode({"version": 1, "value": ["schedule", "os.system", {}]})
    with pytest.raises(ValueError, match="Unsupported stage scheduler"):
        decode_rank_data(bad, local_types())


def test_nested_stage_context_has_separate_contract():
    req = Req(sampling_params=WanT2V_1_3B_SamplingParams(), request_id="context")
    req.scheduler = FlowUniPCMultistepScheduler(shift=2.0)
    req.extra["_deployment_result"] = OutputBatch(output=[torch.ones(2)])
    context = capture_request(req)
    restored = Req(prompt="receiver")
    restore_request(restored, context, "cpu", WanT2V_1_3B_SamplingParams)
    assert restored.scheduler.config.shift == 2.0
    torch.testing.assert_close(restored.scheduler.sigmas, req.scheduler.sigmas)
    result = restored.extra["_deployment_result"]
    torch.testing.assert_close(
        load_reply(encode_message(result)).output[0], torch.ones(2)
    )
    with pytest.raises(ValueError):
        load_reply(pickle.dumps(req.scheduler))

    req.extra["unregistered"] = _UnknownMetadata()
    with pytest.raises(ValueError):
        restore_request(
            restored, capture_request(req), "cpu", WanT2V_1_3B_SamplingParams
        )
    assert "unregistered" not in restored.extra


@pytest.mark.parametrize("host", ["0.0.0.0", "[::]", "*", "[::ffff:0.0.0.0]"])
def test_stage_router_never_binds_wildcard(host):
    socket = Mock()
    with pytest.raises(ValueError, match="concrete address"):
        transport.bind_router(Mock(), socket, f"tcp://{host}:1234")
    socket.bind.assert_not_called()


def test_coordinator_continues_after_rejecting_message():
    async def run():
        context = zmq.asyncio.Context()
        endpoint = f"tcp://127.0.0.1:{get_free_port()}"
        coordinator = DeploymentServer(SimpleNamespace(roles={}))
        task = asyncio.create_task(coordinator.serve(endpoint))
        while not coordinator.ready.is_set():
            if task.done():
                task.result()
            await asyncio.sleep(0.01)
        try:
            with pytest.raises(RuntimeError, match="Invalid stage request"):
                await rpc(
                    context,
                    endpoint,
                    {"method": "ping", "extra": _UnknownMetadata()},
                    3,
                )
            assert await rpc(context, endpoint, {"method": "ping"}, 3) == {
                "status": "ok"
            }
        finally:
            coordinator.stopped.set()
            await task
            context.destroy(linger=0)

    asyncio.run(run())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-x"]))
