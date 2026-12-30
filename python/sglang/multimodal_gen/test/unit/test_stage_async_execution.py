# SPDX-License-Identifier: Apache-2.0
"""Unit tests for stage execution metadata, StageChunkChannel, stream ordering,
and MediaEncodeStage / MediaEncodeStreamSession memory & failure bounds.
"""

from __future__ import annotations

import gc
import threading
import time
import weakref
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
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
    StageChannelCancelledError,
    StageChunkChannel,
    execute_ordered_on_stream,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.media_encode import (
    MediaEncodeStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.postprocess import (
    PostprocessStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class _Payload:
    """Weak-referenceable payload for checking prompt refcount release."""

    def __init__(self, tag: int, size: int = 16) -> None:
        self.tag = tag
        self.data = bytearray(size)


class _DummyGpuStage(PipelineStage):
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        return batch


def _make_req() -> Req:
    req = Req(sampling_params=SamplingParams(prompt="test"))
    req.fps = 16
    req.num_frames = 8
    req.output_compression = None
    req.x264_preset = None
    return req


@contextmanager
def _gc_disabled():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _fake_device_module(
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


# ---------------------------------------------------------------------------
# Stage execution metadata
# ---------------------------------------------------------------------------


def test_stage_execution_metadata_defaults_and_media_encode_contract():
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
    assert media_stage.role_affinity == RoleType.DECODER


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
            ch.put(2, 40)
            entered_blocked_put.set()
            ch.put(3, 50)
            put_completed.set()
            ch.close()
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=producer, name="test-channel-producer")
    t.start()
    try:
        assert entered_blocked_put.wait(timeout=5.0)
        assert not put_completed.wait(timeout=0.05)
        assert ch.queued_bytes == 100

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

    strict_ch: StageChunkChannel[int] = StageChunkChannel(
        max_bytes=100, allow_oversized_single=False
    )
    with pytest.raises(ValueError, match="exceeds StageChunkChannel"):
        strict_ch.put(1, 101)


@pytest.mark.parametrize("mode", ["fail", "cancel"])
def test_chunk_channel_abort_unblocks_and_drops_refs_with_gc_disabled(mode):
    """Queue teardown must release payloads by refcount without relying on cyclic GC."""
    with _gc_disabled():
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
                ch.put(p2, 50)
            except BaseException as exc:
                producer_exc.append(exc)

        t = threading.Thread(target=producer, name="test-channel-blocked-prod")
        t.start()
        try:
            assert producer_blocked.wait(timeout=5.0)
            time.sleep(0.02)
            assert t.is_alive()
            if mode == "fail":
                try:
                    raise OSError("encoder crashed")
                except OSError as raised_exc:
                    ch.fail(raised_exc)
            else:
                ch.cancel("request cancelled")
        finally:
            t.join(timeout=5.0)

        assert not t.is_alive()
        assert len(producer_exc) == 1
        if mode == "fail":
            assert isinstance(producer_exc[0], OSError)
            assert ch.error is not None and ch.error.__traceback__ is None
        else:
            assert isinstance(producer_exc[0], StageChannelCancelledError)

        # Already-queued payload is freed immediately with GC disabled.
        assert refs[0]() is None
        # Blocked payload is also freed immediately once the caller drops its exc.
        producer_exc.clear()
        assert refs[1]() is None
        assert ch.queued_bytes == 0
        assert ch.queued_chunks == 0

        # Blocked consumer also wakes immediately on fail/cancel.
        empty_ch: StageChunkChannel[int] = StageChunkChannel(max_bytes=100)
        consumer_exc: list[BaseException] = []
        started = threading.Event()

        def consumer() -> None:
            started.set()
            try:
                empty_ch.get()
            except BaseException as exc:
                consumer_exc.append(exc)

        c = threading.Thread(target=consumer)
        c.start()
        try:
            assert started.wait(timeout=5.0)
            time.sleep(0.02)
            if mode == "fail":
                empty_ch.fail(OSError("decode failed"))
            else:
                empty_ch.cancel("stopped")
        finally:
            c.join(timeout=5.0)
        assert not c.is_alive()
        assert len(consumer_exc) == 1


# ---------------------------------------------------------------------------
# Stream-ordered helper & metrics attribution
# ---------------------------------------------------------------------------


def test_execute_ordered_on_stream_orders_work_and_records_metrics(monkeypatch):
    events: list[str] = []
    device_module, _stream, current = _fake_device_module(2, events)
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)

    metrics = RequestMetrics("req-1")
    suppressed = RequestMetrics("req-2")
    suppressed.suppress_stage_breakdown = True
    cached: list = []

    def get_stream(mod):
        if not cached:
            cached.append(mod.Stream())
        return cached[0]

    for idx in (1, 2):
        res = execute_ordered_on_stream(
            lambda i=idx: (events.append(f"work:{i}"), f"ok-{i}")[1],
            device_index=2,
            done_event=f"ev-{idx}",
            stage_name="MediaEncodeStage",
            metrics=[metrics, suppressed],
            stream_getter=get_stream,
        )
        assert res == f"ok-{idx}"

    device_module.Stream.assert_called_once()
    assert current[0] == 0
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
    assert metrics.stages["MediaEncodeStage"] >= 0.0
    assert "MediaEncodeStage" not in suppressed.stages


# ---------------------------------------------------------------------------
# MediaEncodeStreamSession: backing-storage bounds, cycle-free failure & abort
# ---------------------------------------------------------------------------


def test_stream_session_detaches_oversized_views_to_enforce_hard_memory_bound(
    tmp_path,
):
    """Sliced views from consecutive large windows must not retain full windows."""
    stage = MediaEncodeStage()
    req = _make_req()
    req.metrics = RequestMetrics("vidu-views")

    gate = threading.Event()
    first_seen = threading.Event()
    written_chunks: list[tuple[torch.Tensor, int]] = []

    class _StallingEncoder:
        def write(self, chunk: torch.Tensor) -> None:
            storage_bytes = int(chunk.untyped_storage().nbytes())
            written_chunks.append((chunk.clone(), storage_bytes))
            if len(written_chunks) == 1:
                first_seen.set()
                assert gate.wait(timeout=5.0)

        def close(self) -> None:
            pass

        def abort(self) -> None:
            raise AssertionError("abort should not be called on success")

    # Frame shape [3, 1, 16, 16] float32 = 3072 bytes/frame.
    # Full 24-frame window = 73,728 bytes; channel budget = 20 frames (61,440 bytes)
    # so push()'s chunk_frames = max_bytes // 4 // frame_bytes = 5 keeps 2- and
    # 5-frame slices unsplit, directly exercising view compaction.
    frame_bytes = 3 * 16 * 16 * 4
    max_bytes = 20 * frame_bytes
    save_path = str(tmp_path / "views.mp4")
    session = stage.open_stream_session(
        save_path,
        req,
        max_bytes=max_bytes,
        encoder_factory=lambda path, frames, kwargs: _StallingEncoder(),
    )

    window_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    producer_blocked = threading.Event()
    producer_done = threading.Event()
    expected_slices: list[torch.Tensor] = []

    def push_slice(value: float, start: int, stop: int) -> None:
        window = torch.full((1, 3, 24, 16, 16), value)
        window_refs.append(weakref.ref(window))
        sl = window[:, :, start:stop]
        expected_slices.append(sl[0].clone())
        session.push(sl)
        del window, sl

    def produce() -> None:
        # Chunk 0 (2 frames) enters _StallingEncoder.write and stalls on gate.
        push_slice(1.0, 0, 2)
        assert first_seen.wait(timeout=5.0)

        # Five consecutive 24-frame windows contribute slices totaling exactly
        # 20 frames (2 + 5 + 5 + 5 + 3 = max_bytes). Without compacting views,
        # those slices would pin 120 frames (6x the channel budget).
        for value, start, stop in (
            (2.0, 22, 24),
            (3.0, 0, 5),
            (4.0, 19, 24),
            (5.0, 0, 5),
            (6.0, 21, 24),
        ):
            push_slice(value, start, stop)

        # Next slice must block because the channel is at its exact 20-frame cap.
        producer_blocked.set()
        push_slice(7.0, 0, 2)
        producer_done.set()

    with _gc_disabled():
        t = threading.Thread(target=produce)
        t.start()
        try:
            assert producer_blocked.wait(timeout=5.0)
            assert not producer_done.wait(timeout=0.05)

            # All six 24-frame backing windows were released immediately despite
            # their slices sitting queued inside the stalled channel.
            for idx in range(6):
                assert window_refs[idx]() is None
            assert session.channel.queued_bytes == max_bytes

            gate.set()
            assert producer_done.wait(timeout=5.0)
            assert session.finish() == [save_path]
        finally:
            t.join(timeout=5.0)

    assert len(written_chunks) == 7
    for (actual, storage_bytes), expected in zip(
        written_chunks, expected_slices, strict=True
    ):
        torch.testing.assert_close(actual, expected)
        assert storage_bytes == expected.numel() * expected.element_size()
    assert session.encoded_frames == 24
    assert session.channel.peak_queued_bytes <= max_bytes
    assert not session._consumer_thread.is_alive()


@pytest.mark.parametrize("mode", ["write_error", "unavailable"])
def test_stream_session_failure_releases_chunk_and_session_without_gc(tmp_path, mode):
    """Real raised failures must not retain failing chunks or sessions via tracebacks."""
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

    factory = (
        (lambda path, frames, kwargs: _FailingEncoder())
        if mode == "write_error"
        else (lambda path, frames, kwargs: None)
    )
    chunk_bytes = 3 * 1 * 4 * 4 * 4

    with _gc_disabled():
        session = stage.open_stream_session(
            str(tmp_path / f"fail_{mode}.mp4"),
            req,
            max_bytes=chunk_bytes,
            encoder_factory=factory,
        )
        session_ref = weakref.ref(session)
        chunk_refs: list[weakref.ReferenceType[torch.Tensor]] = []

        if mode == "write_error":
            blocked_push = threading.Event()
            producer_done = threading.Event()

            def produce(target_session) -> None:
                c0 = torch.zeros((1, 3, 1, 4, 4))
                chunk_refs.append(weakref.ref(c0))
                target_session.push(c0)
                del c0
                assert chunk_seen.wait(timeout=5.0)

                c1 = torch.ones((1, 3, 1, 4, 4))
                chunk_refs.append(weakref.ref(c1))
                target_session.push(c1)
                del c1

                c2 = torch.full((1, 3, 1, 4, 4), 2.0)
                chunk_refs.append(weakref.ref(c2))
                blocked_push.set()
                target_session.push(c2)
                del c2
                producer_done.set()

            t = threading.Thread(target=produce, args=(session,))
            t.start()
            try:
                assert blocked_push.wait(timeout=5.0)
                assert not producer_done.wait(timeout=0.05)
                fail_now.set()
                assert producer_done.wait(timeout=5.0)
                assert session.finish() is None
            finally:
                t.join(timeout=5.0)
            del t

            assert abort_calls == 1
            assert isinstance(session.error, OSError)
            assert session.error.__traceback__ is None
        else:
            c0 = torch.zeros((1, 3, 1, 4, 4))
            chunk_refs.append(weakref.ref(c0))
            session.push(c0)
            del c0
            assert session.finish() is None
            assert session.error is None

        assert session.channel.queued_bytes == 0
        assert session._consumer_thread is not None
        assert not session._consumer_thread.is_alive()
        # Every failing/queued chunk tensor is freed immediately with GC disabled.
        assert all(ref() is None for ref in chunk_refs)

        # Dropping the caller's session reference frees the session with GC disabled.
        del session
        assert session_ref() is None


def test_stream_session_explicit_abort_teardown(tmp_path):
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


def test_stream_session_abort_after_dequeue_opens_no_replacement_encoder(tmp_path):
    """Abort after dequeuing chunk 2 must never open a replacement encoder."""
    stage = MediaEncodeStage()
    req = _make_req()
    chunk1_written = threading.Event()
    chunk2_dequeued = threading.Event()
    allow_chunk2_yield = threading.Event()
    enc1_aborted = threading.Event()
    open_count = 0
    abort_counts: list[int] = []
    encoder_refs: list[weakref.ReferenceType[Any]] = []

    class _TrackedEncoder:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            abort_counts.append(0)

        def write(self, chunk: torch.Tensor) -> None:
            if self.idx == 0:
                chunk1_written.set()

        def close(self) -> None:
            raise AssertionError("close must not be called on abort")

        def abort(self) -> None:
            abort_counts[self.idx] += 1
            if self.idx == 0:
                enc1_aborted.set()

    def factory(path, frames, kwargs):
        nonlocal open_count
        enc = _TrackedEncoder(open_count)
        open_count += 1
        encoder_refs.append(weakref.ref(enc))
        return enc

    with _gc_disabled():
        session = stage.open_stream_session(
            str(tmp_path / "abort_after_dequeue.mp4"),
            req,
            max_bytes=4096,
            encoder_factory=factory,
        )
        session_ref = weakref.ref(session)
        orig_iter = session._channel.iter_chunks

        def paused_iter(_orig=orig_iter):
            for idx, item in enumerate(_orig()):
                if idx == 1:
                    chunk2_dequeued.set()
                    assert allow_chunk2_yield.wait(timeout=5.0)
                yield item

        session._channel.iter_chunks = paused_iter
        del orig_iter, paused_iter

        c1 = torch.zeros((1, 3, 1, 4, 4))
        c1_ref = weakref.ref(c1)
        session.push(c1)
        del c1
        assert chunk1_written.wait(timeout=5.0)

        c2 = torch.ones((1, 3, 1, 4, 4))
        c2_ref = weakref.ref(c2)
        session.push(c2)
        del c2
        assert chunk2_dequeued.wait(timeout=5.0)

        abort_thread = threading.Thread(target=session.abort)
        abort_thread.start()
        try:
            assert enc1_aborted.wait(timeout=5.0)
            allow_chunk2_yield.set()
        finally:
            abort_thread.join(timeout=5.0)
        del abort_thread

        assert open_count == 1
        assert abort_counts == [1]
        assert session._encoder is None
        assert not session._consumer_thread.is_alive()
        assert session.finish() is None
        assert c1_ref() is None
        assert c2_ref() is None
        assert encoder_refs[0]() is None

        # Remove the test-local instance override before checking session refcount.
        del session._channel.iter_chunks, session
        assert session_ref() is None


def test_stream_session_abort_mid_open_aborts_and_releases_encoder(tmp_path):
    """Abort firing while open_encoder() is in flight must immediately abort it."""
    stage = MediaEncodeStage()
    req = _make_req()
    in_open = threading.Event()
    abort_cancelled = threading.Event()
    allow_open_return = threading.Event()
    open_count = 0
    write_count = 0
    abort_count = 0
    encoder_refs: list[weakref.ReferenceType[Any]] = []

    class _SlowOpenEncoder:
        def write(self, chunk: torch.Tensor) -> None:
            nonlocal write_count
            write_count += 1

        def close(self) -> None:
            raise AssertionError("close must not be called on abort")

        def abort(self) -> None:
            nonlocal abort_count
            abort_count += 1

    def factory(path, frames, kwargs):
        nonlocal open_count
        open_count += 1
        enc = _SlowOpenEncoder()
        encoder_refs.append(weakref.ref(enc))
        in_open.set()
        assert allow_open_return.wait(timeout=5.0)
        return enc

    with _gc_disabled():
        session = stage.open_stream_session(
            str(tmp_path / "abort_mid_open.mp4"),
            req,
            max_bytes=4096,
            encoder_factory=factory,
        )
        session_ref = weakref.ref(session)
        orig_cancel = session._channel.cancel

        def tracked_cancel(reason: str = "cancelled", _orig=orig_cancel) -> None:
            _orig(reason)
            abort_cancelled.set()

        session._channel.cancel = tracked_cancel
        del orig_cancel, tracked_cancel

        c1 = torch.zeros((1, 3, 1, 4, 4))
        c1_ref = weakref.ref(c1)
        session.push(c1)
        del c1
        assert in_open.wait(timeout=5.0)

        abort_thread = threading.Thread(target=session.abort)
        abort_thread.start()
        try:
            assert abort_cancelled.wait(timeout=5.0)
            allow_open_return.set()
        finally:
            abort_thread.join(timeout=5.0)
        del abort_thread

        assert open_count == 1
        assert write_count == 0
        assert abort_count == 1
        assert session._encoder is None
        assert not session._consumer_thread.is_alive()
        assert session.finish() is None
        assert c1_ref() is None
        assert encoder_refs[0]() is None

        del session._channel.cancel, session
        assert session_ref() is None


def test_stream_session_abort_after_acquire_does_not_overlap_nvenc_write(tmp_path):
    """Session abort after _acquire_encoder() must not let NVENC write inline concurrently."""
    import io

    import av
    import numpy as np

    from sglang.multimodal_gen.runtime.postprocess.video.nvenc import (
        NvencVideoEncoder,
    )

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="h264") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        frame = av.VideoFrame.from_ndarray(
            np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24"
        )
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    headers = buf.getvalue()

    class _FakeMuxer:
        def SetUniformPtsIncrement(self, inc: int) -> None:
            pass

        def MuxVideoPacket(self, *args, **kwargs) -> None:
            pass

        def Finalize(self) -> None:
            pass

    class _FakeNvc:
        def GetMediaFormat(self, path: str) -> str:
            return "mp4"

        def FFmpegMuxer(self, **kwargs) -> _FakeMuxer:
            return _FakeMuxer()

    class _FakeStream:
        def synchronize(self) -> None:
            pass

    stage = MediaEncodeStage()
    req = _make_req()
    save_path = Path(tmp_path, "nvenc_abort_after_acquire.mp4")
    save_path.write_bytes(b"partial")

    worker_entered = threading.Event()
    release_worker = threading.Event()
    chunk2_acquired = threading.Event()
    allow_chunk2_write = threading.Event()
    shutdown_entered = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0
    write_calls = 0
    encoder_refs: list[weakref.ReferenceType[Any]] = []
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda", 0) if use_cuda else torch.device("cpu")

    def factory(path: str, frames: torch.Tensor, kwargs: dict[str, Any]):
        fake_session = SimpleNamespace(
            key=(0, 16, 16, 24, 25),
            nvc=_FakeNvc(),
            stream=_FakeStream(),
            encoder=SimpleNamespace(GetSequenceParams=lambda: headers),
            frame_count=0,
        )
        if use_cuda:
            enc = NvencVideoEncoder(
                path, fake_session, cache_hit=False, max_queued_frames=4
            )
        else:
            with patch.object(torch, "device", return_value=device):
                enc = NvencVideoEncoder(
                    path, fake_session, cache_hit=False, max_queued_frames=4
                )

        def tracked_write_frames(chunk, ready=None):
            nonlocal active, max_active, write_calls
            with guard:
                active += 1
                write_calls += 1
                max_active = max(max_active, active)
                is_first = write_calls == 1
            try:
                if is_first:
                    worker_entered.set()
                    assert release_worker.wait(timeout=5.0)
            finally:
                with guard:
                    active -= 1

        orig_shutdown = enc._executor.shutdown

        def tracked_shutdown(*args, _orig=orig_shutdown, **kwargs):
            shutdown_entered.set()
            return _orig(*args, **kwargs)

        enc._write_frames = tracked_write_frames
        stack.enter_context(
            patch.object(enc._executor, "shutdown", side_effect=tracked_shutdown)
        )
        encoder_refs.append(weakref.ref(enc))
        return enc

    with _gc_disabled(), ExitStack() as stack:
        if not use_cuda:
            stack.enter_context(
                patch.object(
                    torch.cuda,
                    "Event",
                    side_effect=lambda: SimpleNamespace(record=lambda _stream: None),
                )
            )
            stack.enter_context(
                patch.object(
                    torch.cuda,
                    "current_stream",
                    return_value=_FakeStream(),
                )
            )

        session = stage.open_stream_session(
            str(save_path),
            req,
            max_bytes=16 * 1024,
            encoder_factory=factory,
        )
        session_ref = weakref.ref(session)
        orig_acquire = session._acquire_encoder
        acquire_count = 0

        def paused_acquire(chunk, _orig=orig_acquire):
            nonlocal acquire_count
            enc = _orig(chunk)
            acquire_count += 1
            if acquire_count == 2:
                chunk2_acquired.set()
                assert allow_chunk2_write.wait(timeout=5.0)
            return enc

        session._acquire_encoder = paused_acquire
        del orig_acquire, paused_acquire

        c1 = torch.zeros((1, 3, 1, 16, 16), device=device)
        c1_ref = weakref.ref(c1)
        session.push(c1)
        del c1
        assert worker_entered.wait(timeout=5.0)

        c2 = torch.ones((1, 3, 1, 16, 16), device=device)
        c2_ref = weakref.ref(c2)
        session.push(c2)
        del c2
        assert chunk2_acquired.wait(timeout=5.0)

        abort_thread = threading.Thread(target=session.abort)
        abort_thread.start()
        try:
            assert shutdown_entered.wait(timeout=5.0)
            allow_chunk2_write.set()
            # Consumer must exit immediately without waiting on or overlapping the worker.
            session._consumer_thread.join(timeout=5.0)
            assert not session._consumer_thread.is_alive()
        finally:
            release_worker.set()
            abort_thread.join(timeout=5.0)
        del abort_thread

        assert write_calls == 1
        assert max_active == 1
        assert session.error is None
        assert not session._consumer_thread.is_alive()
        assert session.finish() is None
        assert not save_path.exists()
        assert c1_ref() is None
        assert c2_ref() is None
        assert encoder_refs[0]() is None

        del session._acquire_encoder, session
        assert session_ref() is None


# ---------------------------------------------------------------------------
# Integration: streamed encode + deferred finalization & lazy _open()
# ---------------------------------------------------------------------------


def test_streamed_encode_then_deferred_finalize_preserves_duration(
    tmp_path, monkeypatch
):
    """Deferred finalize of a pre-encoded video must not overwrite MediaEncodeStage."""
    device_module, stream, _current = _fake_device_module(1)
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)

    prometheus = Mock()
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.execution.get_metrics",
        lambda: prometheus,
    )

    req = _make_req()
    req.metrics = RequestMetrics("stream-then-defer")
    save_path = str(tmp_path / "streamed.mp4")

    class _SlowEncoder:
        def write(self, chunk: torch.Tensor) -> None:
            time.sleep(0.01)

        def close(self) -> None:
            pass

        def abort(self) -> None:
            pass

    media_stage = MediaEncodeStage(device_index=1)
    session = media_stage.open_stream_session(
        save_path,
        req,
        max_bytes=4096,
        encoder_factory=lambda path, frames, kwargs: _SlowEncoder(),
    )
    session.push(torch.zeros((1, 3, 2, 4, 4)))
    saved_paths = session.finish()
    assert saved_paths == [save_path]

    streamed_ms = req.metrics.stages["MediaEncodeStage"]
    assert streamed_ms > 0.0
    assert prometheus.observe_stage.call_count == 1

    worker = GPUWorker.__new__(GPUWorker)
    worker.local_rank = 1
    worker._deferred_save_stream = None
    worker._finalize_output_batch = lambda **kwargs: None

    # Pre-encoded batch (output=None, output_file_paths populated) keeps streamed timing.
    worker._finalize_deferred(
        output_batch=OutputBatch(
            output=None, output_file_paths=saved_paths, metrics=req.metrics
        ),
        req=req,
        save_output_paths=lambda _: None,
        output_metrics=[req.metrics],
        done_event=object(),
    )
    assert req.metrics.stages["MediaEncodeStage"] == streamed_ms
    assert prometheus.observe_stage.call_count == 1

    # Non-streamed batch (output tensor still present) records MediaEncodeStage once.
    batch_metrics = RequestMetrics("batch-defer")
    worker._finalize_deferred(
        output_batch=OutputBatch(output=torch.zeros(1), metrics=batch_metrics),
        req=req,
        save_output_paths=lambda _: None,
        output_metrics=[batch_metrics],
        done_event=object(),
    )
    assert batch_metrics.stages["MediaEncodeStage"] >= 0.0
    assert prometheus.observe_stage.call_count == 2
    assert stream.wait_event.call_count == 2


def test_encode_while_decoding_probe_open_spawns_no_thread(tmp_path):
    req = _make_req()
    save_path = str(tmp_path / "clip.mp4")
    fake_encoder = Mock()
    stream = EncodeWhileDecoding(save_path, req, use_nvenc=False)
    with patch(
        "sglang.multimodal_gen.runtime.postprocess.video.encoder.CudaVideoEncoder.open",
        return_value=fake_encoder,
    ) as open_cuda:
        assert stream._open(torch.zeros((3, 2, 8, 8))) is fake_encoder
    open_cuda.assert_called_once()
    assert open_cuda.call_args.kwargs["max_queued_frames"] > 0
    assert stream.session._consumer_thread is None
