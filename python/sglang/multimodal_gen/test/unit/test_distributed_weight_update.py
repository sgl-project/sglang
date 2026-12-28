import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
    InitWeightsUpdateGroupReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromTensorReqInput,
)
from sglang.multimodal_gen.runtime.managers import scheduler as scheduler_module
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.post_training import scheduler_post_training_mixin
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import AsyncSchedulerClient


def test_collective_request_reaches_dp_replicas_concurrently():
    async def run():
        client = AsyncSchedulerClient()
        client.context = object()
        client.request_logger = MagicMock()
        client.server_args = SimpleNamespace(scheduler_endpoints=["a", "b"])
        entered = []
        ready = asyncio.Event()

        async def forward(endpoint, batch, timeout):
            entered.append(endpoint)
            if len(entered) == 2:
                ready.set()
            await ready.wait()
            return OutputBatch(
                output={"success": endpoint == "a"},
                error="rank failure" if endpoint == "b" else None,
            )

        client._forward_one = forward
        req = InitWeightsUpdateGroupReqInput(
            master_address="127.0.0.1",
            master_port=12345,
            rank_offset=1,
            world_size=3,
            group_name="update",
        )
        result = await asyncio.wait_for(client.forward(req), timeout=2)
        assert set(entered) == {"a", "b"}
        assert result.error == "rank failure"

    asyncio.run(run())


@pytest.fixture
def two_rank_scheduler(monkeypatch):
    module = scheduler_post_training_mixin
    monkeypatch.setattr(
        module,
        "get_world_group",
        lambda: SimpleNamespace(world_size=2, cpu_group="world"),
    )
    gathered = []

    def gather(results, result, group):
        gathered.append(result)
        results[:] = [result, (False, "load failed")]

    monkeypatch.setattr(module.dist, "all_gather_object", gather)
    return module.SchedulerPostTrainingMixin(), gathered


def test_non_primary_worker_failure_reaches_http_result(two_rank_scheduler):
    scheduler, _ = two_rank_scheduler
    result = scheduler._run_on_all_ranks(lambda req: (True, "loaded"), None)
    assert not result.output["success"]
    assert result.error == "Rank 1: load failed"


def test_raising_rank_still_joins_the_gather(two_rank_scheduler):
    scheduler, gathered = two_rank_scheduler

    def op(req):
        raise RuntimeError("out of memory")

    result = scheduler._run_on_all_ranks(op, None)
    assert gathered == [(False, "RuntimeError: out of memory")]
    assert result.error == "Rank 0: RuntimeError: out of memory"


@pytest.fixture
def replica_rank(monkeypatch):
    """A scheduler on the second rank of dp replica 1, with every request type registered.
    Its peer answers ``peer_error``."""
    for name in (
        "BatchAdmissionController",
        "GPUWorker",
        "configure_media_url_policy",
        "install_stack_dump_handler",
        "set_global_server_args",
    ):
        monkeypatch.setattr(scheduler_module, name, MagicMock())
    server_args = MagicMock(
        num_gpus=4,
        dp_size=2,
        cancel_endpoint=None,
        batching_delay_ms=0,
        async_output_save=False,
        enable_batching_metrics=False,
    )
    monkeypatch.setattr(scheduler_module.Scheduler, "_init_disagg_state", MagicMock())
    scheduler = scheduler_module.Scheduler(server_args, gpu_id=3, port_args=MagicMock())
    worker = scheduler.worker = MagicMock()
    worker.is_sleeping.return_value = False
    worker.update_weights_from_disk.return_value = True, "own"
    worker.update_weights_from_tensor.return_value = True, "own"
    own = {"success": True, "sleeping": True, "message": "own"}
    worker.release_memory_occupation.return_value = own
    worker.resume_memory_occupation.return_value = own

    peer = SimpleNamespace(error=None, gathered=[])
    replica = SimpleNamespace(world_size=2, ranks=[2, 3], cpu_group="replica")
    module = scheduler_post_training_mixin
    monkeypatch.setattr(module, "get_replica_group", lambda: replica)

    def gather(errors, own_error, group):
        # A gather over other replicas would wait for ranks without the request.
        assert group == "replica"
        peer.gathered.append(own_error)
        errors[:] = [peer.error, own_error]

    monkeypatch.setattr(module.dist, "all_gather_object", gather)
    return scheduler, peer


@pytest.mark.parametrize(
    "req, operation",
    [
        (UpdateWeightFromDiskReqInput(model_path="x"), "update_weights_from_disk"),
        (UpdateWeightFromTensorReqInput([]), "update_weights_from_tensor"),
        (ReleaseMemoryOccupationReqInput(), "release_memory_occupation"),
        (ResumeMemoryOccupationReqInput(), "resume_memory_occupation"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_replica_fails_when_any_of_its_ranks_does(replica_rank, req, operation):
    scheduler, peer = replica_rank
    result = scheduler._dispatch_single_request(req)
    assert result.error is None and result.output["message"] == "own"

    peer.error = "out of memory"
    result = scheduler._dispatch_single_request(req)
    assert result.error == "Rank 2: out of memory" and not result.output["success"]

    # A rank that raises still joins the gather its peer is waiting in.
    peer.error = None
    getattr(scheduler.worker, operation).side_effect = RuntimeError("bad payload")
    result = scheduler._dispatch_single_request(req)
    assert peer.gathered[-1] == "RuntimeError: bad payload"
    assert result.error == "Rank 3: RuntimeError: bad payload"
