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

    def ref(n, offset=0):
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
                offset,
                bytes(64),
                True,
                "",
            ],
        ]

    return msgspec.msgpack.encode(
        {
            "version": 1,
            "value": [
                "list",
                [["tuple", [name, ref(4, idx)]] for idx, name in enumerate(names)],
            ],
        }
    )


def _make_in_memory_all_reduce(num_ranks: int):
    import threading

    import torch

    barrier = threading.Barrier(num_ranks)
    lock = threading.Lock()
    slots: list[torch.Tensor] = []

    def all_reduce(tensor, op=None, group=None):
        with lock:
            slots.append(tensor.clone())
        barrier.wait(timeout=5)
        stacked = torch.stack(slots, dim=0)
        if op == torch.distributed.ReduceOp.MIN:
            reduced = stacked.min(dim=0).values
        elif op == torch.distributed.ReduceOp.MAX:
            reduced = stacked.max(dim=0).values
        else:
            reduced = stacked.sum(dim=0)
        barrier.wait(timeout=5)
        with lock:
            slots.clear()
        tensor.copy_(reduced)
        barrier.wait(timeout=5)

    return all_reduce


def _run_two_ranks(fn):
    import threading

    threads = [threading.Thread(target=fn, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()


class _FakeSharedGroup:
    def __init__(self, rank=1, world_size=2, *, on_broadcast=None):
        self.rank_in_group = rank
        self.world_size = world_size
        self.cpu_group = "replica-cpu"
        self._on_broadcast = on_broadcast

    def broadcast(self, tensor):
        if self._on_broadcast is not None:
            self._on_broadcast(self.rank_in_group, tensor)


def _make_peak_live_empty():
    import weakref

    import torch

    real_empty = torch.empty
    live_refs = []
    peak = [0]

    def _tracking_empty(shape, *, device=None, dtype=None):
        if device == "meta":
            return real_empty(shape, device="meta", dtype=dtype)
        t = real_empty(shape, dtype=dtype)
        live_refs[:] = [r for r in live_refs if r() is not None]
        live_refs.append(weakref.ref(t))
        peak[0] = max(peak[0], len(live_refs))
        return t

    return _tracking_empty, peak


def test_lazy_shared_weight_streams_one_tensor_at_a_time():
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    broadcasts, allocs = [], []

    def _on_broadcast(_rank, tensor):
        broadcasts.append(tensor.numel())
        tensor.view(torch.float32).fill_(float(len(broadcasts)))

    assert not hasattr(weight_wire._WeightDecoder(None), "tensors")

    with patch.object(
        weight_wire.dist, "all_reduce", lambda s, op=None, group=None: None
    ):
        decoded = weight_wire.decode_named_tensors(
            _fake_cuda_payload(["w1", "w2"]),
            shared_group=_FakeSharedGroup(rank=1, on_broadcast=_on_broadcast),
        )
        assert broadcasts == []
        assert all(isinstance(w, weight_wire.SharedCudaWeight) for _, w in decoded)

        module = torch.nn.Module()
        module.w1 = torch.nn.Parameter(torch.zeros(4))
        module.w2 = torch.nn.Parameter(torch.zeros(4))
        pipeline = SimpleNamespace(modules={"transformer": module})
        real_empty = torch.empty

        def _recording_empty(shape, *, device=None, dtype=None):
            if device == "meta":
                return real_empty(shape, device="meta", dtype=dtype)
            allocs.append(tuple(shape))
            return real_empty(shape, dtype=dtype)

        with patch.object(weight_wire.torch, "empty", side_effect=_recording_empty):
            ok, _ = WeightsUpdater(pipeline).update_weights_from_tensor(
                named_tensors=decoded, target_modules=["transformer"]
            )
    assert ok and allocs == [(4,), (4,)] and broadcasts == [16, 16]
    assert torch.equal(module.w1.data, torch.full((4,), 1.0))
    assert torch.equal(module.w2.data, torch.full((4,), 2.0))


def test_shared_weight_update_aborts_before_broadcast_when_peer_lacks_module():
    """Two-GPU Vidu S3 (--encoder-parallel replicate): rank 1 lacks text_encoder."""
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    broadcast_calls = []
    enc = torch.nn.Module()
    enc.w = torch.nn.Parameter(torch.zeros(4))
    pipelines = {
        0: SimpleNamespace(modules={"text_encoder": enc}),
        1: SimpleNamespace(modules={}),
    }
    results = {}

    def run_rank(rank):
        group = _FakeSharedGroup(
            rank=rank, on_broadcast=lambda r, _t: broadcast_calls.append(r)
        )
        decoded = [
            (
                "w",
                weight_wire.SharedCudaWeight(
                    group,
                    [4],
                    torch.float32,
                    torch.ones(4) if rank == 0 else None,
                    handle_id=0,
                ),
            )
        ]
        results[rank] = WeightsUpdater(pipelines[rank]).update_weights_from_tensor(
            named_tensors=decoded,
            target_modules=["text_encoder"],
            shared_group=group,
        )

    with patch.object(
        weight_wire.dist, "all_reduce", side_effect=_make_in_memory_all_reduce(2)
    ):
        _run_two_ranks(run_rank)

    assert broadcast_calls == []
    assert not results[0][0] and "Another worker" in results[0][1]
    assert not results[1][0] and "not found in pipeline" in results[1][1]


def test_shared_weight_buffer_oom_wakes_peer_before_broadcast():
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire

    broadcast_calls = []
    errors = {}
    real_empty = torch.empty

    def _oom_on_peer(shape, *, device=None, dtype=None):
        if device == "cuda":
            raise torch.OutOfMemoryError("peer OOM")
        return real_empty(shape, device=device, dtype=dtype)

    def run_rank(rank):
        group = _FakeSharedGroup(
            rank=rank, on_broadcast=lambda r, _t: broadcast_calls.append(r)
        )
        handle = weight_wire.SharedCudaWeight(
            group, [4], torch.float32, torch.ones(4) if rank == 0 else None, handle_id=0
        )
        try:
            handle.materialize()
        except Exception as exc:
            errors[rank] = exc

    orig_materialize = weight_wire.SharedCudaWeight.materialize

    def _cpu_safe_rank0(self):
        if self.group.rank_in_group == 0:
            self._tensor = SimpleNamespace(
                device=SimpleNamespace(index=0),
                reshape=lambda *a: SimpleNamespace(
                    view=lambda _d: torch.ones(16, dtype=torch.uint8)
                ),
            )
        return orig_materialize(self)

    with (
        patch.object(
            weight_wire.dist, "all_reduce", side_effect=_make_in_memory_all_reduce(2)
        ),
        patch.object(weight_wire.torch, "empty", side_effect=_oom_on_peer),
        patch.object(weight_wire.torch.cuda, "current_device", return_value=0),
        patch.object(weight_wire.SharedCudaWeight, "materialize", _cpu_safe_rank0),
    ):
        _run_two_ranks(run_rank)

    assert broadcast_calls == []
    assert isinstance(errors[0], ValueError) and "Another worker" in str(errors[0])
    assert isinstance(errors[1], torch.OutOfMemoryError)


def test_shared_weight_plan_mismatch_aborts_before_broadcast():
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    broadcast_calls = []
    m0, m1 = torch.nn.Module(), torch.nn.Module()
    m0.w1, m0.w2 = (
        torch.nn.Parameter(torch.zeros(4)),
        torch.nn.Parameter(torch.zeros(4)),
    )
    m1.w1 = torch.nn.Parameter(torch.zeros(4))
    pipelines = {
        0: SimpleNamespace(modules={"transformer": m0}),
        1: SimpleNamespace(modules={"transformer": m1}),
    }
    results = {}

    def run_rank(rank):
        group = _FakeSharedGroup(
            rank=rank, on_broadcast=lambda r, _t: broadcast_calls.append(r)
        )
        decoded = [
            (
                name,
                weight_wire.SharedCudaWeight(
                    group,
                    [4],
                    torch.float32,
                    torch.ones(4) if rank == 0 else None,
                    handle_id=idx,
                ),
            )
            for idx, name in enumerate(("w1", "w2"))
        ]
        results[rank] = WeightsUpdater(pipelines[rank]).update_weights_from_tensor(
            named_tensors=decoded, target_modules=["transformer"], shared_group=group
        )

    with patch.object(
        weight_wire.dist, "all_reduce", side_effect=_make_in_memory_all_reduce(2)
    ):
        _run_two_ranks(run_rank)

    assert broadcast_calls == []
    assert not results[0][0] and "disagreed" in results[0][1]
    assert not results[1][0] and "disagreed" in results[1][1]


def test_offloaded_fused_shard_rejected_before_earlier_writes_and_broadcast():
    import torch

    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
        LayerwiseOffloadableModuleMixin,
    )
    from sglang.multimodal_gen.runtime.post_training import weight_wire
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    cpu_writes, broadcasts = [], []

    class _FakeManager:
        enabled = True

        def update_cpu_weights(self, single):
            cpu_writes.append(list(single.keys()))
            return set(single.keys())

    class _FakeOffloadedModule(LayerwiseOffloadableModuleMixin, torch.nn.Module):
        param_names_mapping = {
            r"^(.*)\.to_q\.weight$": (r"\1.to_qkv.weight", 0, 3),
        }

        def __init__(self):
            super().__init__()
            self.norm = torch.nn.Parameter(torch.zeros(4))
            self.self_attn = torch.nn.Module()
            self.self_attn.to_qkv = torch.nn.Linear(4, 12, bias=False)
            self.layerwise_offload_managers = [_FakeManager()]

    module = _FakeOffloadedModule()
    group = _FakeSharedGroup(
        rank=1, on_broadcast=lambda _r, t: broadcasts.append(t.numel())
    )
    decoded = [
        (
            "norm",
            weight_wire.SharedCudaWeight(group, [4], torch.float32, None, handle_id=0),
        ),
        (
            "self_attn.to_q.weight",
            weight_wire.SharedCudaWeight(group, [4], torch.float32, None, handle_id=1),
        ),
    ]
    pipeline = SimpleNamespace(modules={"transformer": module})
    with patch.object(
        weight_wire.dist, "all_reduce", lambda s, op=None, group=None: None
    ):
        ok, msg = WeightsUpdater(pipeline).update_weights_from_tensor(
            named_tensors=decoded, target_modules=["transformer"], shared_group=group
        )
    assert not ok
    assert "Fused-parameter weight updates are not supported" in msg
    assert cpu_writes == []
    assert broadcasts == []
    assert torch.equal(module.norm.data, torch.zeros(4))


def test_module_loader_streams_shared_cuda_weights_lazily():
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    broadcasts = []

    def _on_broadcast(_rank, tensor):
        broadcasts.append(len(broadcasts) + 1)
        tensor.view(torch.float32).fill_(float(len(broadcasts)))

    class _LoaderModule(torch.nn.Module):
        weight_updates_use_load_weights = True

        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.zeros(4))
            self.fused = torch.nn.Parameter(torch.zeros(8))

        def load_weights(self, weights, params=None):
            params_dict = dict(self.named_parameters()) if params is None else params
            for name, loaded in weights:
                if name == "part_a":
                    params_dict["fused"].data[:4].copy_(loaded)
                elif name == "part_b":
                    params_dict["fused"].data[4:].copy_(loaded)
                else:
                    params_dict[name].data.copy_(loaded)

    tracking_empty, peak_live = _make_peak_live_empty()
    group = _FakeSharedGroup(rank=1, on_broadcast=_on_broadcast)
    decoded = [
        (
            name,
            weight_wire.SharedCudaWeight(group, [4], torch.float32, None, handle_id=i),
        )
        for i, name in enumerate(("w1", "part_a", "part_b"))
    ]
    module = _LoaderModule()
    pipeline = SimpleNamespace(modules={"text_encoder": module})

    with (
        patch.object(
            weight_wire.dist, "all_reduce", lambda s, op=None, group=None: None
        ),
        patch.object(weight_wire.torch, "empty", side_effect=tracking_empty),
    ):
        ok, msg = WeightsUpdater(pipeline).update_weights_from_tensor(
            named_tensors=decoded, target_modules=["text_encoder"], shared_group=group
        )

    assert ok, msg
    assert broadcasts == [1, 2, 3]
    assert peak_live[0] == 1
    assert torch.equal(module.w1.data, torch.full((4,), 1.0))
    assert torch.equal(module.fused.data[:4], torch.full((4,), 2.0))
    assert torch.equal(module.fused.data[4:], torch.full((4,), 3.0))


def test_lora_loader_streams_shared_cuda_weights_lazily():
    import contextlib

    import torch

    from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
    from sglang.multimodal_gen.runtime.post_training import weight_wire
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        LORA_MERGE_WEIGHT_UPDATE_MODE,
        WeightsUpdater,
    )

    applied = []

    class _FakeLoraLayer:
        merged = False

        def __init__(self, name):
            self.name = name

        def set_lora_weights(self, lora_a, lora_b, **kwargs):
            applied.append((self.name, tuple(lora_a.shape), tuple(lora_b.shape)))

    class _FakeLoraPipeline(LoRAPipeline):
        def __init__(self):
            self.modules = {"transformer": torch.nn.Module()}
            self.lora_initialized = True
            self.lora_layers = {
                "proj1": _FakeLoraLayer("proj1"),
                "proj2": _FakeLoraLayer("proj2"),
            }
            self.lora_layers_transformer_2 = {}
            self.is_lora_merged = {}
            self.cur_adapter_name = {}
            self.cur_adapter_path = {}
            self.cur_adapter_strength = {}
            self.cur_adapter_config = {}

        def create_pipeline_stages(self, server_args):
            pass

        def _resolve_lora_merge_mode(self, *args):
            return "unmerged"

        def _should_merge_lora_for_layers(self, *args):
            return False

        def _temporarily_disable_offload(self, **kwargs):
            return contextlib.nullcontext()

    tracking_empty, peak_live = _make_peak_live_empty()
    group = _FakeSharedGroup(
        rank=1, on_broadcast=lambda _r, t: t.view(torch.float32).fill_(1.0)
    )
    decoded = [
        (
            "proj1.lora_A.weight",
            weight_wire.SharedCudaWeight(
                group, [2, 4], torch.float32, None, handle_id=0
            ),
        ),
        (
            "proj1.lora_B.weight",
            weight_wire.SharedCudaWeight(
                group, [4, 2], torch.float32, None, handle_id=1
            ),
        ),
        (
            "proj2.lora_A.weight",
            weight_wire.SharedCudaWeight(
                group, [2, 4], torch.float32, None, handle_id=2
            ),
        ),
        (
            "proj2.lora_B.weight",
            weight_wire.SharedCudaWeight(
                group, [4, 2], torch.float32, None, handle_id=3
            ),
        ),
    ]
    with (
        patch.object(
            weight_wire.dist, "all_reduce", lambda s, op=None, group=None: None
        ),
        patch.object(weight_wire.torch, "empty", side_effect=tracking_empty),
    ):
        ok, msg = WeightsUpdater(_FakeLoraPipeline()).update_weights_from_tensor(
            named_tensors=decoded,
            target_modules=["transformer"],
            weight_update_mode=LORA_MERGE_WEIGHT_UPDATE_MODE,
            shared_group=group,
        )

    assert ok, msg
    assert applied == [("proj1", (2, 4), (4, 2)), ("proj2", (2, 4), (4, 2))]
    # At most one layer's (lora_A, lora_B) pair is live at a time, never all 4 tensors.
    assert peak_live[0] <= 2


def test_weights_api_rejects_dp_shared_cuda_ipc_unopened_and_reclaims():
    import base64

    from sglang.multimodal_gen.runtime.post_training import weight_wire

    payload_bytes = _fake_cuda_payload(["w1", "w2"])
    payload_str = base64.b64encode(payload_bytes).decode("ascii")
    forwarded = []

    async def forward(req):
        forwarded.append(req)
        return OutputBatch(output={"success": True, "message": "ok"})

    app = FastAPI()
    app.include_router(weights_api.router)
    with (
        patch.object(
            weights_api, "async_scheduler_client", SimpleNamespace(forward=forward)
        ),
        patch.object(
            weights_api,
            "get_global_server_args",
            return_value=SimpleNamespace(dp_size=2),
        ),
    ):
        resp = TestClient(app).post(
            "/update_weights_from_tensor",
            json={"serialized_named_tensors": [payload_str]},
        )

    assert resp.status_code == 400
    body = resp.json()
    assert body["success"] is False
    assert body["cuda_ipc_handles_opened"] is False
    assert "dp_size > 1" in body["message"]
    assert forwarded == []

    released = []
    with (
        patch.object(
            weight_wire.torch.UntypedStorage,
            "_release_ipc_counter_cuda",
            side_effect=lambda h, o: released.append((h, o)),
        ),
        patch.object(weight_wire.torch.cuda, "is_available", return_value=False),
    ):
        count = weight_wire.release_unopened_cuda_weights(payload_str)
    assert count == 2
    assert set(released) == {
        (b"/torch_1_2_3", 0),
        (b"/torch_1_2_3", 1),
    }

    # A parameter literally named "cuda_weight" with a CPU tensor must not be
    # mistaken for a CUDA IPC export tag.
    cpu_named_payload = weight_wire.encode_named_tensors(
        [("cuda_weight", weight_wire.torch.zeros(2))],
        output_str=True,
        use_cuda_ipc=False,
    )
    assert weight_wire.has_cuda_ipc_weights(cpu_named_payload) is False
    assert weight_wire.release_unopened_cuda_weights(cpu_named_payload) == 0

    # Invalid counter path must be rejected before calling _release_ipc_counter_cuda.
    import msgspec

    bad_payload = msgspec.msgpack.encode(
        {
            "version": 1,
            "value": [
                "list",
                [
                    [
                        "cuda_weight",
                        [
                            [4],
                            0,
                            "torch.float32",
                            bytes(64),
                            16,
                            0,
                            b"/../bad_counter",
                            0,
                            bytes(64),
                            True,
                            "",
                        ],
                    ]
                ],
            ],
        }
    )
    with patch.object(
        weight_wire.torch.UntypedStorage, "_release_ipc_counter_cuda"
    ) as rel:
        with pytest.raises(ValueError, match="Invalid CUDA weight metadata"):
            weight_wire.release_unopened_cuda_weights(bad_payload)
        rel.assert_not_called()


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
            side_effect=lambda s, op=None, group=None: seen.append(group),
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
            side_effect=lambda s, op=None, group=None: seen.append(group),
        ),
    ):
        ok, _ = worker.update_weights_from_tensor(req_cpu)
    assert (
        ok
        and set(seen) == {"replica-cpu"}
        and torch.equal(module.w.data, torch.ones(4))
    )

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
