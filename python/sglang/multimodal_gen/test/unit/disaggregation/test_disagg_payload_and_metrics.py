# SPDX-License-Identifier: Apache-2.0
"""Unit tests for exact disagg payload sizing and decoder metrics forwarding."""

import pickle
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import zmq

from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
    DiffusionServer,
    _TransferRequestState,
)
from sglang.multimodal_gen.runtime.disaggregation.request_state import RequestTracker
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
    SchedulerDisaggMixin,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.buffer import (
    TransferTensorBuffer,
    tensor_payload_size,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.codec import unpack_tensors
from sglang.multimodal_gen.runtime.disaggregation.transport.engine import (
    BaseTransferEngine,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.manager import (
    DiffusionTransferManager,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.protocol import (
    decode_transfer_msg,
)
from sglang.multimodal_gen.runtime.observability.perf_logger import (
    MemorySnapshot,
    RequestMetrics,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)


class _DummyTransferEngine(BaseTransferEngine):
    def __init__(self, session_id: str = "dummy-session"):
        self._session_id = session_id

    @property
    def session_id(self) -> str:
        return self._session_id

    def register_buffer(self, ptr: int, length: int) -> None:
        pass

    def deregister_buffer(self, ptr: int) -> None:
        pass

    def transfer_sync(
        self, dst_session_id: str, src_addr: int, dst_addr: int, length: int
    ) -> int:
        return 0

    def batch_transfer_sync(
        self,
        dst_session_id: str,
        src_addrs: list[int],
        dst_addrs: list[int],
        lengths: list[int],
    ) -> int:
        return 0


class _RecordingSocket:
    def __init__(self):
        self.messages: list[list[bytes]] = []

    def send_multipart(self, frames: list[bytes]) -> None:
        self.messages.append(frames)


class _FakeScheduler(SchedulerDisaggMixin):
    def __init__(self, role: RoleType, manager: DiffusionTransferManager | None):
        self._disagg_role = role
        self._transfer_manager = manager
        self._transfer_stream = None
        self._pool_result_push = _RecordingSocket()
        self._disagg_metrics = None
        self.worker = None

    def _disagg_trace_dispatch(self, _req):
        return nullcontext()


def _make_manager(pool_size: int = 8 << 20) -> DiffusionTransferManager:
    buffer = TransferTensorBuffer(
        pool_size=pool_size,
        min_block_size=1 << 20,
        role_name="test",
        device="cpu",
    )
    return DiffusionTransferManager(engine=_DummyTransferEngine(), buffer=buffer)


def _make_bare_server() -> DiffusionServer:
    server = object.__new__(DiffusionServer)
    server._lock = threading.Lock()
    server._pending = {}
    server._assignments = {}
    server._transfer_state = {}
    server._tracker = RequestTracker(None)
    server._pools = {
        RoleType.DENOISER: SimpleNamespace(free_slots=[2], peers={}),
        RoleType.DECODER: SimpleNamespace(free_slots=[2], peers={}),
    }
    server._frontend = _RecordingSocket()
    return server


def _make_sample_metrics(request_id: str) -> RequestMetrics:
    metrics = RequestMetrics(request_id=request_id)
    metrics.record_stage("vae_decoding", 0.25)
    metrics.denoising_stages.add("denoise")
    metrics.record_step(0.05)
    metrics.total_duration_ms = 300.0
    metrics.record_memory_snapshot(
        "after_decode",
        MemorySnapshot(
            allocated_mb=10.5,
            reserved_mb=20.0,
            peak_allocated_mb=30.5,
            peak_reserved_mb=40.0,
            peak_host_anon_mb=50.0,
        ),
    )
    return metrics


@pytest.mark.parametrize(
    "tensor_fields",
    [
        {"prompt_embeds": torch.zeros(1024, dtype=torch.float32)},  # 4 KiB < 1 MiB
        {
            "latents": torch.zeros(320 * 1024, dtype=torch.float32),  # 1.25 MiB < 2 MiB
            "mask": torch.zeros(128, dtype=torch.uint8),  # + 512 B aligned
        },
    ],
)
def test_staged_transfer_payload_size_smaller_than_buddy_slot(tensor_fields):
    manager = _make_manager()
    expected = tensor_payload_size(tensor_fields)
    staged, _event = manager.stage_tensors_async(
        request_id="req-size",
        tensor_fields=tensor_fields,
        scalar_fields={"seed": 7},
    )
    assert staged is not None
    assert staged.slot is not None
    assert staged.payload_size == expected
    assert staged.payload_size < staged.slot.size
    manager.free_staged("req-size")


def test_staged_transfer_empty_payload_size_is_zero():
    manager = _make_manager()
    staged, event = manager.stage_tensors_async(
        request_id="req-empty",
        tensor_fields={},
    )
    assert staged is not None
    assert event is None
    assert staged.slot is None
    assert staged.payload_size == 0
    manager.free_staged("req-empty")


def test_encoder_transfer_staged_msg_uses_exact_payload_size():
    manager = _make_manager()
    scheduler = _FakeScheduler(RoleType.ENCODER, manager)
    tensors = {"prompt_embeds": torch.ones(1000, dtype=torch.float32)}  # 4000B -> 4096B
    expected = tensor_payload_size(tensors)
    assert expected == 4096

    scheduler._disagg_encoder_transfer_stage("req-enc", tensors, {"seed": 1})
    assert len(scheduler._pool_result_push.messages) == 1
    msg = decode_transfer_msg(scheduler._pool_result_push.messages[0])
    staged = manager._staged["req-enc"]
    assert msg["msg_type"] == "transfer_staged"
    assert msg["data_size"] == expected == staged.payload_size
    assert msg["data_size"] < staged.slot.size
    manager.free_staged("req-enc")

    scheduler._disagg_encoder_transfer_stage("req-enc-empty", {}, {})
    empty_msg = decode_transfer_msg(scheduler._pool_result_push.messages[1])
    assert empty_msg["data_size"] == 0
    manager.free_staged("req-enc-empty")


@pytest.mark.parametrize(
    "role,expected_type,expected_staged_flag",
    [
        (RoleType.DENOISER, "transfer_done", True),
        (RoleType.IMAGE_ENCODER, "transfer_staged", False),
    ],
)
def test_forward_and_stage_msg_uses_exact_payload_size(
    role, expected_type, expected_staged_flag
):
    manager = _make_manager()
    scheduler = _FakeScheduler(role, manager)
    result_req = Req(request_id="req-mid")
    result_req.latents = torch.ones(330_000, dtype=torch.float32)  # ~1.26 MiB < 2 MiB
    expected = tensor_payload_size({"latents": result_req.latents})
    scheduler.worker = SimpleNamespace(execute_forward=lambda *_a, **_k: result_req)

    scheduler._disagg_forward_and_stage(result_req, "req-mid")
    assert len(scheduler._pool_result_push.messages) == 1
    msg = decode_transfer_msg(scheduler._pool_result_push.messages[0])
    staged = manager._staged["req-mid"]
    assert msg["msg_type"] == expected_type
    assert msg["staged_for_decoder"] is expected_staged_flag
    assert msg["data_size"] == expected == staged.payload_size
    assert msg["data_size"] < staged.slot.size
    manager.free_staged("req-mid")


def test_recycle_prealloc_slot_preserves_original_capacity():
    server = _make_bare_server()
    prealloc_size = 64 << 20
    peer_info = {
        "session_id": "rx",
        "pool_ptr": 0x1000,
        "free_preallocated_slots": [
            {"offset": 0, "size": prealloc_size, "slot_id": 0, "addr": 0x1000}
        ],
    }
    server._pools[RoleType.DENOISER].peers[0] = peer_info
    sender_push = _RecordingSocket()
    p2p = _TransferRequestState(
        sender_role=RoleType.ENCODER,
        receiver_role=RoleType.DENOISER,
        data_size=4096,
        sender_instance=0,
        receiver_instance=0,
    )

    assert server._try_fast_path_push("req-1", p2p, peer_info, [sender_push], "d", 0)
    push_msg = decode_transfer_msg(sender_push.messages[0])
    assert push_msg["transfer_size"] == 4096

    server._recycle_prealloc_slot(p2p, RoleType.DENOISER)
    assert len(peer_info["free_preallocated_slots"]) == 1
    assert peer_info["free_preallocated_slots"][0]["size"] == prealloc_size

    p2p2 = _TransferRequestState(
        sender_role=RoleType.ENCODER,
        receiver_role=RoleType.DENOISER,
        data_size=1 << 20,
        sender_instance=0,
        receiver_instance=0,
    )
    assert server._try_fast_path_push("req-2", p2p2, peer_info, [sender_push], "d", 0)
    assert decode_transfer_msg(sender_push.messages[1])["transfer_size"] == (1 << 20)


def test_decoder_result_forwards_metrics_usage_and_peak_memory():
    primary_metrics = _make_sample_metrics("req-dec")
    extra_metrics = _make_sample_metrics("req-dec-item-0")
    usage = {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 46}
    expected_output = torch.ones(1, 3, 2, 2)
    output_batch = OutputBatch(
        output=expected_output,
        usage=usage,
        peak_memory_mb=1234.5,
        metrics=primary_metrics,
        metrics_list=[extra_metrics, None],
    )

    scheduler = _FakeScheduler(RoleType.DECODER, None)
    scheduler.worker = SimpleNamespace(execute_forward=lambda *_a, **_k: output_batch)

    with zmq.Context() as context:
        with context.socket(zmq.PUSH) as sender, context.socket(zmq.PULL) as receiver:
            sender.bind("inproc://decoder-metrics-test")
            receiver.connect("inproc://decoder-metrics-test")
            receiver.rcvtimeo = 1000
            scheduler._pool_result_push = sender
            scheduler._disagg_decoder_compute(Req(request_id="req-dec"), "req-dec")
            tensor_fields, scalar_fields = unpack_tensors(
                receiver.recv_multipart(), device="cpu"
            )

    assert scalar_fields["usage"] == usage
    assert scalar_fields["peak_memory_mb"] == pytest.approx(1234.5)
    assert scalar_fields["metrics"]["request_id"] == "req-dec"
    assert len(scalar_fields["metrics_list"]) == 2
    assert scalar_fields["metrics_list"][1] is None

    server = _make_bare_server()
    server._pending["req-dec"] = b"client-1"
    server._handle_decoder_result(tensor_fields, scalar_fields)

    assert len(server._frontend.messages) == 1
    result: OutputBatch = pickle.loads(server._frontend.messages[0][2])
    torch.testing.assert_close(result.output, expected_output)
    assert result.usage == usage
    assert result.peak_memory_mb == pytest.approx(1234.5)
    assert result.metrics is not None
    assert result.metrics.request_id == "req-dec"
    assert result.metrics.stages == {"vae_decoding": 250.0}
    assert result.metrics.denoising_stages == {"denoise"}
    assert result.metrics.steps == [50.0]
    assert result.metrics.total_duration_ms == 300.0
    assert result.metrics.memory_snapshots["after_decode"].peak_allocated_mb == 30.5
    assert result.metrics_list is not None
    assert len(result.metrics_list) == 2
    assert result.metrics_list[0].request_id == "req-dec-item-0"
    assert result.metrics_list[1] is None


@pytest.mark.parametrize(
    "scalar_fields",
    [
        {"request_id": "req-none"},
        {
            "request_id": "req-none",
            "metrics": None,
            "metrics_list": None,
            "usage": None,
            "peak_memory_mb": None,
        },
        {
            "request_id": "req-none",
            "metrics_list": [],
        },
    ],
)
def test_decoder_result_handles_missing_and_none_metrics(scalar_fields):
    server = _make_bare_server()
    server._pending["req-none"] = b"client-2"
    server._handle_decoder_result({"output": torch.zeros(1, 3, 2, 2)}, scalar_fields)

    assert len(server._frontend.messages) == 1
    result: OutputBatch = pickle.loads(server._frontend.messages[0][2])
    assert result.error is None
    assert result.metrics is None
    assert result.metrics_list is None
    assert result.usage is None
    assert result.peak_memory_mb == 0.0


def test_decoder_compute_omits_unset_optional_metadata():
    output_batch = OutputBatch(output=torch.zeros(1, 3, 2, 2))
    scheduler = _FakeScheduler(RoleType.DECODER, None)
    scheduler.worker = SimpleNamespace(execute_forward=lambda *_a, **_k: output_batch)

    with zmq.Context() as context:
        with context.socket(zmq.PUSH) as sender, context.socket(zmq.PULL) as receiver:
            sender.bind("inproc://decoder-empty-metrics-test")
            receiver.connect("inproc://decoder-empty-metrics-test")
            receiver.rcvtimeo = 1000
            scheduler._pool_result_push = sender
            scheduler._disagg_decoder_compute(Req(request_id="req-empty"), "req-empty")
            _tensors, scalar_fields = unpack_tensors(
                receiver.recv_multipart(), device="cpu"
            )

    assert "usage" not in scalar_fields
    assert "metrics" not in scalar_fields
    assert "metrics_list" not in scalar_fields
    assert scalar_fields["peak_memory_mb"] == 0.0
