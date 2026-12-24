# SPDX-License-Identifier: Apache-2.0
"""Unit tests for heterogeneous stage execution domains, bounded channels,
AsyncStageRunner, RoleType.POSTPROCESSOR, and MediaEncodeStage.
"""

from __future__ import annotations

import gc
import threading
import time
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import (
    RoleType,
    filter_modules_for_role,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.observability.perf_logger import RequestMetrics
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageExecutionDomain,
    StageExecutionMode,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
    EncodeWhileDecoding,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.execution import (
    AsyncStageRunner,
    StageChannelCancelledError,
    StageChunkChannel,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.media_encode import (
    MediaEncodeStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.postprocess import (
    PostprocessStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class _Payload:
    """Weak-referenceable chunk object for verifying prompt memory release."""

    def __init__(self, tag: int, size: int = 16) -> None:
        self.tag = tag
        self.data = bytearray(size)


class _DummyGpuStage(PipelineStage):
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        return batch


def _make_req(**extra) -> Req:
    req = Req(sampling_params=SamplingParams(prompt="test"))
    req.fps = 16
    req.num_frames = 8
    req.output_compression = None
    req.x264_preset = None
    req.extra.update(extra)
    return req


def _make_fake_device_module(
    expected_device: int, events: list[str] | None = None
) -> tuple[SimpleNamespace, Mock, list[int]]:
    current = [0]
    stream = Mock()

    @contextmanager
    def device(index: int):
        prev = current[0]
        current[0] = index
        if events is not None:
            events.append(f"enter_device:{index}")
        try:
            yield
        finally:
            current[0] = prev
            if events is not None:
                events.append(f"exit_device:{prev}")

    def make_stream():
        assert current[0] == expected_device
        if events is not None:
            events.append("create_stream")
        return stream

    @contextmanager
    def use_stream(selected):
        assert selected is stream
        if events is not None:
            events.append("enter_stream")
        try:
            yield
        finally:
            if events is not None:
                events.append("exit_stream")

    if events is not None:
        stream.wait_event.side_effect = lambda ev: events.append(f"wait_event:{ev}")
        stream.synchronize.side_effect = lambda: events.append("synchronize")
    device_module = SimpleNamespace(
        device=device,
        Stream=Mock(side_effect=make_stream),
        stream=use_stream,
    )
    return device_module, stream, current


def _active_named_threads(prefix: str) -> list[threading.Thread]:
    return [
        t for t in threading.enumerate() if t.name.startswith(prefix) and t.is_alive()
    ]


# ---------------------------------------------------------------------------
# Stage execution metadata & RoleType.POSTPROCESSOR
# ---------------------------------------------------------------------------


def test_stage_execution_defaults_and_media_encode_metadata():
    gpu_stage = _DummyGpuStage()
    assert gpu_stage.execution_domain == StageExecutionDomain.GPU
    assert gpu_stage.execution_mode == StageExecutionMode.SYNC

    post_stage = PostprocessStage()
    assert post_stage.role_affinity == RoleType.DECODER
    assert post_stage.execution_domain == StageExecutionDomain.GPU
    assert post_stage.execution_mode == StageExecutionMode.SYNC

    media_stage = MediaEncodeStage()
    assert media_stage.parallelism_type == StageParallelismType.MAIN_RANK_ONLY
    assert media_stage.execution_domain == StageExecutionDomain.MEDIA_CODEC
    assert media_stage.execution_mode == StageExecutionMode.ASYNC_TAIL
    assert media_stage.role_affinity == RoleType.POSTPROCESSOR


def test_role_type_postprocessor_routing_and_fallback():
    assert RoleType.from_string("postprocessor") == RoleType.POSTPROCESSOR
    assert RoleType.from_string("POSTPROCESSOR") == RoleType.POSTPROCESSOR
    assert "postprocessor" in RoleType.choices()

    # Transfer receiver includes POSTPROCESSOR alongside existing receiver roles.
    assert RoleType.POSTPROCESSOR.is_transfer_receiver
    assert RoleType.DECODER.is_transfer_receiver
    assert RoleType.DENOISER.is_transfer_receiver
    assert RoleType.IMAGE_ENCODER.is_transfer_receiver
    assert not RoleType.ENCODER.is_transfer_receiver
    assert not RoleType.MONOLITHIC.is_transfer_receiver

    # Monolithic runs postprocessor stages unconditionally.
    assert RoleType.MONOLITHIC.includes_stage(RoleType.POSTPROCESSOR)
    assert RoleType.MONOLITHIC.includes_stage(
        RoleType.POSTPROCESSOR, has_dedicated_postprocessor=True
    )

    # Dedicated postprocessor runs only POSTPROCESSOR stages.
    assert RoleType.POSTPROCESSOR.includes_stage(RoleType.POSTPROCESSOR)
    assert not RoleType.POSTPROCESSOR.includes_stage(RoleType.DECODER)
    assert not RoleType.POSTPROCESSOR.includes_stage(RoleType.DENOISER)
    assert not RoleType.POSTPROCESSOR.includes_stage(RoleType.ENCODER)

    # Decoder absorbs POSTPROCESSOR stages unless a dedicated worker is deployed.
    assert RoleType.DECODER.includes_stage(RoleType.POSTPROCESSOR)
    assert not RoleType.DECODER.includes_stage(
        RoleType.POSTPROCESSOR, has_dedicated_postprocessor=True
    )

    # Unrelated roles never include POSTPROCESSOR stages.
    for role in (
        RoleType.ENCODER,
        RoleType.PROMPT_ENCODER,
        RoleType.IMAGE_ENCODER,
        RoleType.DENOISER,
        RoleType.SERVER,
    ):
        assert not role.includes_stage(RoleType.POSTPROCESSOR)

    # Module filtering excludes encoder/denoiser/decoder weights for POSTPROCESSOR.
    filtered = filter_modules_for_role(
        ["text_encoder", "tokenizer", "transformer", "vae", "scheduler"],
        RoleType.POSTPROCESSOR,
    )
    assert filtered == ["scheduler"]

    # Port offset is registered and unique.
    offsets = ServerArgs.DISAGG_RESULT_PORT_OFFSETS
    assert RoleType.POSTPROCESSOR in offsets
    assert len(set(offsets.values())) == len(offsets)


# ---------------------------------------------------------------------------
# StageChunkChannel
# ---------------------------------------------------------------------------


def test_chunk_channel_fifo_close_and_drain():
    ch: StageChunkChannel[int] = StageChunkChannel(max_bytes=128)
    for idx in range(4):
        ch.put(idx, 16)
    ch.close()

    with pytest.raises(RuntimeError, match="closed"):
        ch.put(99, 16)

    assert list(ch.iter_chunks()) == [0, 1, 2, 3]
    assert ch.get() is None
    assert ch.queued_bytes == 0
    assert ch.queued_chunks == 0
    assert ch.peak_queued_bytes == 64
    assert ch.peak_queued_chunks == 4


def test_chunk_channel_enforces_hard_max_bytes_backpressure():
    ch: StageChunkChannel[int] = StageChunkChannel(max_bytes=100)
    entered_blocked_put = threading.Event()
    put_completed = threading.Event()
    errors: list[BaseException] = []

    def producer() -> None:
        try:
            ch.put(1, 60)
            ch.put(2, 40)  # now at exact 100-byte limit
            entered_blocked_put.set()
            ch.put(3, 50)  # must block until consumer frees >= 50 bytes
            put_completed.set()
            ch.close()
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=producer, name="test-channel-producer")
    t.start()
    try:
        assert entered_blocked_put.wait(timeout=5.0)
        # Give producer thread a moment to settle inside wait(); it must stay blocked.
        assert not put_completed.wait(timeout=0.05)
        assert ch.queued_bytes == 100

        # Draining 60 bytes frees enough room for the 50-byte chunk (40 + 50 <= 100).
        assert ch.get(timeout=5.0) == 1
        assert put_completed.wait(timeout=5.0)
        assert list(ch.iter_chunks()) == [2, 3]
    finally:
        t.join(timeout=5.0)

    assert not t.is_alive()
    assert not errors
    assert ch.peak_queued_bytes <= 100


def test_chunk_channel_enforces_max_chunks_and_oversized_guard():
    ch: StageChunkChannel[int] = StageChunkChannel(max_bytes=1024, max_chunks=2)
    ch.put(1, 10)
    ch.put(2, 10)
    with pytest.raises(TimeoutError):
        ch.put(3, 10, timeout=0.02)
    assert ch.get(timeout=1.0) == 1
    ch.put(3, 10, timeout=1.0)
    ch.close()
    assert list(ch.iter_chunks()) == [2, 3]

    # Single oversized chunk admitted when empty (no deadlock), but blocks a second chunk.
    oversized_ch: StageChunkChannel[int] = StageChunkChannel(
        max_bytes=100, allow_oversized_single=True
    )
    oversized_ch.put(1, 180)
    with pytest.raises(TimeoutError):
        oversized_ch.put(2, 10, timeout=0.02)
    assert oversized_ch.get(timeout=1.0) == 1
    oversized_ch.put(2, 10, timeout=1.0)
    oversized_ch.close()
    assert list(oversized_ch.iter_chunks()) == [2]

    # Strict mode rejects oversized single chunk immediately.
    strict_ch: StageChunkChannel[int] = StageChunkChannel(
        max_bytes=100, allow_oversized_single=False
    )
    with pytest.raises(ValueError, match="exceeds StageChunkChannel"):
        strict_ch.put(1, 101)


def test_chunk_channel_producer_fail_wakes_consumer_and_releases_refs():
    ch: StageChunkChannel[_Payload] = StageChunkChannel(max_bytes=1024)
    p1 = _Payload(1)
    ref1 = weakref.ref(p1)
    ch.put(p1, 64)
    del p1

    # Also test a consumer blocked on an empty channel.
    empty_ch: StageChunkChannel[int] = StageChunkChannel(max_bytes=1024)
    consumer_exc: list[BaseException] = []
    consumer_started = threading.Event()

    def consumer() -> None:
        consumer_started.set()
        try:
            empty_ch.get()
        except BaseException as exc:
            consumer_exc.append(exc)

    t = threading.Thread(target=consumer, name="test-channel-consumer")
    t.start()
    try:
        assert consumer_started.wait(timeout=5.0)
        time.sleep(0.02)
        boom = OSError("decode failed")
        empty_ch.fail(boom)
        ch.fail(boom)
    finally:
        t.join(timeout=5.0)

    assert not t.is_alive()
    assert len(consumer_exc) == 1 and isinstance(consumer_exc[0], OSError)

    gc.collect()
    assert ref1() is None
    assert ch.queued_bytes == 0
    assert ch.queued_chunks == 0
    with pytest.raises(OSError, match="decode failed"):
        ch.get()


@pytest.mark.parametrize("mode", ["fail", "cancel"])
def test_chunk_channel_consumer_abort_unblocks_producer_and_drops_refs(mode):
    ch: StageChunkChannel[_Payload] = StageChunkChannel(max_bytes=100)
    refs: list[weakref.ReferenceType[_Payload]] = []
    producer_blocked = threading.Event()
    producer_exc: list[BaseException] = []

    def producer() -> None:
        try:
            p1 = _Payload(1)
            refs.append(weakref.ref(p1))
            ch.put(p1, 100)
            del p1

            p2 = _Payload(2)
            refs.append(weakref.ref(p2))
            producer_blocked.set()
            ch.put(p2, 50)  # blocks because 100 + 50 > 100
        except BaseException as exc:
            producer_exc.append(exc)

    t = threading.Thread(target=producer, name="test-channel-blocked-prod")
    t.start()
    try:
        assert producer_blocked.wait(timeout=5.0)
        time.sleep(0.02)
        assert t.is_alive()
        if mode == "fail":
            ch.fail(RuntimeError("encoder crashed"))
        else:
            ch.cancel("request cancelled")
    finally:
        t.join(timeout=5.0)

    assert not t.is_alive()
    assert len(producer_exc) == 1
    if mode == "fail":
        assert isinstance(producer_exc[0], RuntimeError)
        assert "encoder crashed" in str(producer_exc[0])
    else:
        assert isinstance(producer_exc[0], StageChannelCancelledError)

    # Already-queued payload is dropped immediately; blocked payload is also not
    # pinned by the channel's stored exception once the caller drops the exc.
    gc.collect()
    assert refs[0]() is None
    producer_exc.clear()
    gc.collect()
    assert refs[1]() is None
    assert ch.queued_bytes == 0
    assert ch.queued_chunks == 0


# ---------------------------------------------------------------------------
# AsyncStageRunner
# ---------------------------------------------------------------------------


def test_async_stage_runner_enforces_max_inflight_backpressure():
    started = threading.Event()
    release = threading.Event()
    third_blocked = threading.Event()
    third_submitted = threading.Event()
    prefix = "test-async-backpressure"

    with AsyncStageRunner(
        max_inflight=2, max_workers=1, thread_name_prefix=prefix
    ) as runner:

        def slow_task(idx: int) -> int:
            if idx == 0:
                started.set()
                assert release.wait(timeout=5.0)
            return idx

        f0 = runner.submit(lambda: slow_task(0), stage_name="MediaEncodeStage")
        assert started.wait(timeout=5.0)
        f1 = runner.submit(lambda: slow_task(1), stage_name="MediaEncodeStage")
        assert runner.inflight_count == 2

        f2_holder: list = []

        def submit_third() -> None:
            third_blocked.set()
            f2_holder.append(
                runner.submit(lambda: slow_task(2), stage_name="MediaEncodeStage")
            )
            third_submitted.set()

        t = threading.Thread(target=submit_third)
        t.start()
        try:
            assert third_blocked.wait(timeout=5.0)
            assert not third_submitted.wait(timeout=0.05)
            release.set()
            assert third_submitted.wait(timeout=5.0)
            assert [
                f0.result(timeout=5.0),
                f1.result(timeout=5.0),
                f2_holder[0].result(timeout=5.0),
            ] == [
                0,
                1,
                2,
            ]
        finally:
            t.join(timeout=5.0)

        assert runner.inflight_count == 0

    assert runner.closed
    assert _active_named_threads(prefix) == []
    with pytest.raises(RuntimeError, match="closed"):
        runner.submit(lambda: None)


def test_async_stage_runner_orders_device_stream_and_records_metrics(monkeypatch):
    events: list[str] = []
    device_module, _stream, current = _make_fake_device_module(2, events)
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)

    metrics = RequestMetrics("req-1")
    suppressed = RequestMetrics("req-2")
    suppressed.suppress_stage_breakdown = True

    with AsyncStageRunner(
        max_inflight=2,
        max_workers=1,
        thread_name_prefix="test-async-stream",
        device_index=2,
    ) as runner:
        f1 = runner.submit(
            lambda: (events.append("work:1"), "ok-1")[1],
            stage_name="MediaEncodeStage",
            metrics=[metrics, suppressed],
            done_event="ev-1",
        )
        assert f1.result(timeout=5.0) == "ok-1"

        f2 = runner.submit(
            lambda: (events.append("work:2"), "ok-2")[1],
            stage_name="MediaEncodeStage",
            metrics=metrics,
            done_event="ev-2",
        )
        assert f2.result(timeout=5.0) == "ok-2"

    # Dedicated stream was created once on device 2 and reused across both tasks.
    device_module.Stream.assert_called_once()
    assert events == [
        "enter_device:2",
        "create_stream",
        "wait_event:ev-1",
        "enter_stream",
        "work:1",
        "exit_stream",
        "synchronize",
        "exit_device:0",
        "enter_device:2",
        "wait_event:ev-2",
        "enter_stream",
        "work:2",
        "exit_stream",
        "synchronize",
        "exit_device:0",
    ]
    assert "MediaEncodeStage" in metrics.stages
    assert metrics.stages["MediaEncodeStage"] >= 0.0
    assert "MediaEncodeStage" not in suppressed.stages
    assert current[0] == 0


def test_async_stage_runner_propagates_errors_and_releases_slots():
    with AsyncStageRunner(
        max_inflight=1, max_workers=1, thread_name_prefix="test-async-err"
    ) as runner:
        failed = runner.submit(
            lambda: (_ for _ in ()).throw(ValueError("bad codec")),
            stage_name="MediaEncodeStage",
        )
        with pytest.raises(ValueError, match="bad codec"):
            failed.result(timeout=5.0)

        # Slot was released despite failure; subsequent tasks succeed.
        ok = runner.submit(lambda: 42, stage_name="MediaEncodeStage")
        assert ok.result(timeout=5.0) == 42
        runner.drain(timeout=5.0)
        assert runner.inflight_count == 0


# ---------------------------------------------------------------------------
# MediaEncodeStage (batch async-tail + streaming chunk mode)
# ---------------------------------------------------------------------------


def test_media_encode_stage_batch_async_mode_and_close():
    metrics = RequestMetrics("media-batch")
    observed: list[str] = []

    def materialize(output_batch: OutputBatch, req: Req) -> None:
        observed.append(req.prompt)
        output_batch.output_file_paths = ["/tmp/out.mp4"]
        output_batch.output = None

    stage = MediaEncodeStage(max_inflight=2, materialize_fn=materialize)
    req = _make_req()
    output_batch = OutputBatch(output=torch.zeros(1, 3, 2, 4, 4), metrics=metrics)
    try:
        future = stage.run_async(output_batch, req)
        result = future.result(timeout=5.0)
        assert result is output_batch
        assert result.output_file_paths == ["/tmp/out.mp4"]
        assert result.output is None
        assert observed == ["test"]
        assert "MediaEncodeStage" in metrics.stages
    finally:
        stage.close(wait=True)


def test_media_encode_stream_session_backpressure_and_fifo_order(tmp_path):
    stage = MediaEncodeStage()
    req = _make_req()
    req.metrics = RequestMetrics("stream-req")

    gate = threading.Event()
    first_chunk_seen = threading.Event()
    written_values: list[float] = []
    closed_flag = threading.Event()

    class _FakeEncoder:
        def write(self, chunk: torch.Tensor) -> None:
            written_values.append(float(chunk[0, 0, 0, 0].item()))
            if len(written_values) == 1:
                first_chunk_seen.set()
                assert gate.wait(timeout=5.0)

        def close(self) -> None:
            closed_flag.set()

        def abort(self) -> None:
            raise AssertionError("abort should not be called on success")

    # Each chunk [1, 3, 1, 4, 4] float32 = 3 * 1 * 4 * 4 * 4 = 192 bytes.
    chunk_bytes = 3 * 1 * 4 * 4 * 4
    save_path = str(tmp_path / "streamed.mp4")
    session = stage.open_stream_session(
        save_path,
        req,
        max_bytes=chunk_bytes * 2,
        encoder_factory=lambda path, frames, kwargs: _FakeEncoder(),
    )

    # Consumer thread must not spawn until the first chunk is pushed.
    assert session._consumer_thread is None

    producer_blocked = threading.Event()
    producer_done = threading.Event()

    def produce() -> None:
        # Chunk 0 pops immediately into _FakeEncoder.write (blocked on gate).
        session.push(torch.full((1, 3, 1, 4, 4), 0.0))
        assert first_chunk_seen.wait(timeout=5.0)
        # Chunks 1 & 2 fill the 2-chunk channel capacity (2 * chunk_bytes).
        session.push(torch.full((1, 3, 1, 4, 4), 1.0))
        session.push(torch.full((1, 3, 1, 4, 4), 2.0))
        # Chunk 3 must block until gate releases the consumer.
        producer_blocked.set()
        session.push(torch.full((1, 3, 1, 4, 4), 3.0))
        producer_done.set()

    t = threading.Thread(target=produce)
    t.start()
    try:
        assert producer_blocked.wait(timeout=5.0)
        assert not producer_done.wait(timeout=0.05)
        assert session.channel.queued_bytes == chunk_bytes * 2

        gate.set()
        assert producer_done.wait(timeout=5.0)
        assert session.finish() == [save_path]
    finally:
        t.join(timeout=5.0)

    assert closed_flag.is_set()
    assert written_values == [0.0, 1.0, 2.0, 3.0]
    assert session.encoded_frames == 4
    assert session.channel.peak_queued_bytes <= chunk_bytes * 2
    assert "MediaEncodeStage" in req.metrics.stages
    assert not session._consumer_thread.is_alive()


def test_media_encode_stream_session_midstream_failure_cleans_up_and_unblocks(
    tmp_path,
):
    stage = MediaEncodeStage()
    req = _make_req()
    abort_calls = 0
    chunk_seen = threading.Event()
    fail_now = threading.Event()

    class _FailingEncoder:
        def write(self, chunk: torch.Tensor) -> None:
            chunk_seen.set()
            assert fail_now.wait(timeout=5.0)
            raise OSError("broken ffmpeg pipe")

        def close(self) -> None:
            raise AssertionError("close should not run after write failure")

        def abort(self) -> None:
            nonlocal abort_calls
            abort_calls += 1

    chunk_bytes = 3 * 1 * 4 * 4 * 4
    session = stage.open_stream_session(
        str(tmp_path / "fail.mp4"),
        req,
        max_bytes=chunk_bytes,
        encoder_factory=lambda path, frames, kwargs: _FailingEncoder(),
    )

    blocked_push_started = threading.Event()
    producer_finished = threading.Event()

    def produce() -> None:
        session.push(torch.zeros((1, 3, 1, 4, 4)))
        assert chunk_seen.wait(timeout=5.0)
        session.push(torch.ones((1, 3, 1, 4, 4)))
        blocked_push_started.set()
        # Channel is full; this push blocks until the consumer fails the channel.
        session.push(torch.full((1, 3, 1, 4, 4), 2.0))
        producer_finished.set()

    t = threading.Thread(target=produce)
    t.start()
    try:
        assert blocked_push_started.wait(timeout=5.0)
        assert not producer_finished.wait(timeout=0.05)
        fail_now.set()
        assert producer_finished.wait(timeout=5.0)
        assert session.finish() is None
    finally:
        t.join(timeout=5.0)

    assert abort_calls == 1
    assert isinstance(session.error, OSError)
    assert session.channel.queued_bytes == 0
    assert not session._consumer_thread.is_alive()


def test_media_encode_stream_session_explicit_abort_teardown(tmp_path):
    stage = MediaEncodeStage()
    req = _make_req()
    entered_write = threading.Event()
    unblock_write = threading.Event()
    abort_calls = 0

    class _BlockingEncoder:
        def write(self, chunk: torch.Tensor) -> None:
            entered_write.set()
            unblock_write.wait(timeout=5.0)

        def close(self) -> None:
            raise AssertionError("close must not be called on abort")

        def abort(self) -> None:
            nonlocal abort_calls
            abort_calls += 1
            unblock_write.set()

    session = stage.open_stream_session(
        str(tmp_path / "abort.mp4"),
        req,
        max_bytes=4096,
        encoder_factory=lambda path, frames, kwargs: _BlockingEncoder(),
    )
    session.push(torch.zeros((1, 3, 1, 4, 4)))
    assert entered_write.wait(timeout=5.0)

    session.abort()

    assert abort_calls == 1
    assert session.channel.cancelled
    assert session.channel.queued_bytes == 0
    assert not session._consumer_thread.is_alive()
    assert session.finish() is None


# ---------------------------------------------------------------------------
# Regressions: GPUWorker._finalize_deferred & EncodeWhileDecoding
# ---------------------------------------------------------------------------


def test_gpu_worker_finalize_deferred_delegates_to_media_encode_stage(monkeypatch):
    device_module, stream, current = _make_fake_device_module(1)
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)

    worker = GPUWorker.__new__(GPUWorker)
    worker.local_rank = 1
    worker._deferred_save_stream = None
    metrics = RequestMetrics("deferred-1")
    called = []
    worker._finalize_output_batch = lambda **kwargs: called.append(kwargs["deferred"])

    done_event = object()
    worker._finalize_deferred(
        output_batch=OutputBatch(metrics=metrics),
        req=_make_req(),
        save_output_paths=lambda _: None,
        output_metrics=[metrics],
        done_event=done_event,
    )

    assert called == [True]
    assert current[0] == 0
    stream.wait_event.assert_called_once_with(done_event)
    stream.synchronize.assert_called_once()
    assert isinstance(worker._media_encode_stage, MediaEncodeStage)
    assert "MediaEncodeStage" in metrics.stages


def test_encode_while_decoding_lazy_open_and_fallback_without_thread_leak(tmp_path):
    req = _make_req()
    save_path = str(tmp_path / "clip.mp4")

    # Probing _open() directly (as model tests do) spawns no consumer thread.
    fake_encoder = Mock()
    stream = EncodeWhileDecoding(save_path, req, use_nvenc=False)
    with patch(
        "sglang.multimodal_gen.runtime.entrypoints.utils.CudaVideoEncoder.open",
        return_value=fake_encoder,
    ) as open_cuda:
        assert stream._open(torch.zeros((3, 2, 8, 8))) is fake_encoder
    open_cuda.assert_called_once()
    assert open_cuda.call_args.kwargs["max_queued_frames"] > 0
    assert stream.session._consumer_thread is None

    # Returning None from encoder open degrades cleanly to finish() -> None.
    fallback_stream = EncodeWhileDecoding(save_path, req, use_nvenc=False)
    with patch(
        "sglang.multimodal_gen.runtime.entrypoints.utils.CudaVideoEncoder.open",
        return_value=None,
    ):
        fallback_stream(torch.zeros((1, 3, 2, 8, 8)))
        assert fallback_stream.finish() is None
    assert not fallback_stream.session._consumer_thread.is_alive()

    # NVENC path records written frame count and muxes audio on close.
    audio = torch.zeros(800)
    nvenc_writer = Mock()
    nvenc_stream = EncodeWhileDecoding(
        save_path,
        req,
        finish_frames=lambda frames: (frames / 2 + 0.5).clamp(0, 1),
        audio=audio,
        audio_sample_rate=16000,
        use_nvenc=True,
    )
    with (
        patch(
            "sglang.multimodal_gen.runtime.postprocess.nvenc_video_encoder.NvencVideoEncoder.open",
            return_value=nvenc_writer,
        ) as open_nvenc,
        patch(
            "sglang.multimodal_gen.runtime.entrypoints.utils._maybe_mux_audio_into_mp4"
        ) as mux_audio,
    ):
        nvenc_stream(torch.zeros((1, 3, 2, 8, 8)))
        nvenc_stream(torch.zeros((1, 3, 3, 8, 8)))
        assert nvenc_stream.finish() == [save_path]

    assert open_nvenc.call_args.kwargs["audio"] is None
    assert open_nvenc.call_args.kwargs["max_queued_frames"] > 0
    assert nvenc_writer.write.call_count == 2
    nvenc_writer.close.assert_called_once()
    assert len(mux_audio.call_args.kwargs["frames"]) == 5
    assert mux_audio.call_args.kwargs["audio"] is audio
    assert not nvenc_stream.session._consumer_thread.is_alive()
