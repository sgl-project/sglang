# SPDX-License-Identifier: Apache-2.0
"""A weight endpoint must report a failed scheduler handler, not crash or answer 200.

The scheduler replies `OutputBatch(error=...)` with `output=None` when a handler
raises; every weight route has to turn that reply into an error response that
carries the message.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen.runtime.entrypoints.post_training import weights_api
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/update_weights_from_tensor", {"serialized_named_tensors": ["payload"]}),
        (
            "/update_weights_from_tensor_checker",
            {
                "target_module": "transformer",
                "expected_named_tensors_sha256": {"weight": "0" * 64},
            },
        ),
        ("/get_weights_checksum", {"module_names": ["transformer"]}),
    ],
)
def test_failed_handler_reply_is_reported_with_its_message(endpoint, body):
    async def forward(req):
        return OutputBatch(error="handler raised: out of memory")

    app = FastAPI()
    app.include_router(weights_api.router)
    with patch.object(
        weights_api, "async_scheduler_client", SimpleNamespace(forward=forward)
    ):
        response = TestClient(app).post(endpoint, json=body)

    assert response.status_code == 500
    assert "handler raised: out of memory" in response.text


@pytest.mark.parametrize("as_text", [True, False])
def test_weight_messagepack_round_trip(as_text):
    import torch

    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        decode_named_tensors,
        encode_named_tensors,
    )
    from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorMetadata

    weights = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    meta = FlattenedTensorMetadata("proj", weights.shape, weights.dtype, 0, 6, 6)
    data = {
        "transformer": [("proj", weights)],
        "bucket": {"flattened_tensor": weights, "metadata": [meta]},
    }
    restored = decode_named_tensors(encode_named_tensors(data, output_str=as_text))
    assert restored["bucket"]["metadata"] == [meta]
    torch.testing.assert_close(restored["transformer"][0][1], weights)
    assert restored["transformer"][0][1] is restored["bucket"]["flattened_tensor"]
    with pytest.raises(ValueError):
        decode_named_tensors(b"legacy-input")


def test_weight_messagepack_rejects_invalid_cuda_view_before_ipc():
    import msgspec

    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        decode_named_tensors,
    )

    # Two float32 elements cannot fit in four bytes.
    ref = [
        [2],
        0,
        "torch.float32",
        bytes(66),
        4,
        0,
        b"/torch_1_2_3",
        0,
        bytes(64),
        True,
    ]
    payload = msgspec.msgpack.encode(
        {"version": 1, "value": ["list", [["cuda_weight", ref]]]}
    )
    with patch(
        "sglang.multimodal_gen.runtime.distributed.rank_wire.open_peer_tensor"
    ) as open_peer:
        with pytest.raises(ValueError, match="Invalid CUDA weight metadata"):
            decode_named_tensors(payload)
        open_peer.assert_not_called()


def test_shared_weight_failure_skips_broadcast():
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire

    payload = weight_wire.encode_named_tensors([("x", torch.ones(4))])
    group = SimpleNamespace(rank_in_group=1, cpu_group=object())
    with patch.object(
        weight_wire.dist,
        "all_reduce",
        side_effect=lambda status, group: status.fill_(1),
    ):
        with pytest.raises(ValueError, match="Another worker"):
            weight_wire.decode_named_tensors(payload, shared_group=group)


def _fake_cuda_payload(names):
    import msgspec

    def ref(n):
        return [
            "cuda_weight",
            [
                [n],
                0,
                "torch.float32",
                bytes(64),
                n * 4,
                0,
                b"/torch_1_2_3",
                0,
                bytes(64),
                True,
                "",
            ],
        ]

    return msgspec.msgpack.encode(
        {"version": 1, "value": ["list", [["tuple", [name, ref(4)]] for name in names]]}
    )


def test_lazy_shared_weight_streams_one_tensor_at_a_time():
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    broadcasts, allocs = [], []

    class _FakeGroup:
        rank_in_group, world_size, cpu_group = 1, 2, object()

        def broadcast(self, tensor):
            broadcasts.append(tensor.numel())
            tensor.view(torch.float32).fill_(float(len(broadcasts)))

    with patch.object(weight_wire.dist, "all_reduce", lambda s, group: None):
        decoded = weight_wire.decode_named_tensors(
            _fake_cuda_payload(["w1", "w2"]),
            shared_group=_FakeGroup(),
            lazy_shared=True,
        )
    assert broadcasts == []
    assert all(isinstance(w, weight_wire.SharedCudaWeight) for _, w in decoded)

    module = torch.nn.Module()
    module.w1 = torch.nn.Parameter(torch.zeros(4))
    module.w2 = torch.nn.Parameter(torch.zeros(4))
    pipeline = SimpleNamespace(modules={"transformer": module})
    real_empty = torch.empty
    with patch.object(
        weight_wire.torch,
        "empty",
        side_effect=lambda shape, *, device=None, dtype=None: (
            allocs.append(tuple(shape)) or real_empty(shape, dtype=dtype)
        ),
    ):
        ok, _ = WeightsUpdater(pipeline).update_weights_from_tensor(
            named_tensors=decoded, target_modules=["transformer"]
        )
    assert ok and allocs == [(4,), (4,)] and broadcasts == [16, 16]
    assert torch.equal(module.w1.data, torch.full((4,), 1.0))
    assert torch.equal(module.w2.data, torch.full((4,), 2.0))


def test_post_training_uses_replica_group_and_guards_dp_shared_cuda_ipc():
    import torch

    from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
        UpdateWeightFromTensorReqInput,
    )
    from sglang.multimodal_gen.runtime.post_training import (
        gpu_worker_post_training_mixin as worker_mod,
    )
    from sglang.multimodal_gen.runtime.post_training import (
        scheduler_post_training_mixin as sched_mod,
    )
    from sglang.multimodal_gen.runtime.post_training import (
        weight_wire,
    )

    replica = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group="replica-cpu")
    world = SimpleNamespace(world_size=4, rank_in_group=0, cpu_group="world-cpu")
    worker = worker_mod.GPUWorkerPostTrainingMixin()
    worker.pipeline = SimpleNamespace(modules={})
    worker._restore_server_lora = lambda: None
    seen = []
    with (
        patch.object(worker_mod, "get_replica_group", return_value=replica),
        patch.object(worker_mod, "get_world_group", return_value=world),
        patch.object(
            weight_wire.dist,
            "all_reduce",
            side_effect=lambda s, group: seen.append(group),
        ),
        patch(
            "sglang.multimodal_gen.runtime.distributed.rank_wire.open_peer_tensor"
        ) as open_peer,
    ):
        ok, msg = worker.update_weights_from_tensor(
            UpdateWeightFromTensorReqInput(
                serialized_named_tensors=[_fake_cuda_payload(["w"])]
            )
        )
    assert not ok and "dp_size > 1" in msg and seen == ["replica-cpu"]
    open_peer.assert_not_called()

    module = torch.nn.Module()
    module.w = torch.nn.Parameter(torch.zeros(4))
    worker.pipeline = SimpleNamespace(modules={"transformer": module})
    req_cpu = UpdateWeightFromTensorReqInput(
        serialized_named_tensors=[
            weight_wire.encode_named_tensors([("w", torch.ones(4))], use_cuda_ipc=False)
        ]
    )
    seen.clear()
    with (
        patch.object(worker_mod, "get_replica_group", return_value=replica),
        patch.object(worker_mod, "get_world_group", return_value=world),
        patch.object(
            weight_wire.dist,
            "all_reduce",
            side_effect=lambda s, group: seen.append(group),
        ),
    ):
        ok, _ = worker.update_weights_from_tensor(req_cpu)
    assert ok and seen == ["replica-cpu"] and torch.equal(module.w.data, torch.ones(4))

    sched = sched_mod.SchedulerPostTrainingMixin()
    sched.worker = SimpleNamespace(update_weights_from_tensor=lambda _req: (True, "ok"))
    seen.clear()
    with (
        patch.object(sched_mod, "get_replica_group", return_value=replica),
        patch.object(
            sched_mod.torch.distributed,
            "all_reduce",
            side_effect=lambda s, group: seen.append(group),
        ),
    ):
        out = sched._handle_update_weights_from_tensor([req_cpu])
    assert out.error is None and seen == ["replica-cpu"]
