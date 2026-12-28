# SPDX-License-Identifier: Apache-2.0

import errno
import os
import pickle
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.ipc import array as ipc_array
from sglang.multimodal_gen.runtime.ipc.array import (
    NumpyArrayFileRef,
    TorchTensorFileRef,
    array_ipc_request,
    is_local_endpoint,
    materialize_file_refs,
    spill_large_arrays_to_file_refs,
)
from sglang.multimodal_gen.runtime.ipc.shared_frames import (
    FrameWriter,
    frame_digest,
    frames_attached,
)


@pytest.fixture
def ipc_request(monkeypatch, tmp_path):
    monkeypatch.setattr(ipc_array, "_array_ipc_dir", lambda: str(tmp_path))
    with array_ipc_request("ipc://test") as identity:
        yield identity
    assert not list(tmp_path.iterdir())


def test_spill_large_arrays_round_trips_and_removes_file(ipc_request):
    array = np.arange(ipc_array._MIN_FILE_REF_BYTES, dtype=np.uint8)

    spilled = spill_large_arrays_to_file_refs([array], ipc_request)

    assert isinstance(spilled[0], NumpyArrayFileRef)
    spilled_path = Path(spilled[0].path)
    assert spilled_path.exists()

    materialized = materialize_file_refs(spilled)

    assert np.array_equal(materialized[0], array)
    assert not spilled_path.exists()


def test_small_arrays_are_kept_inline(ipc_request):
    array = np.arange(16, dtype=np.uint8)

    spilled = spill_large_arrays_to_file_refs((array,), ipc_request)

    assert spilled[0] is array


def test_large_arrays_are_kept_inline_without_shm(monkeypatch):
    monkeypatch.setattr(ipc_array, "_array_ipc_dir", lambda: None)
    array = np.arange(ipc_array._MIN_FILE_REF_BYTES, dtype=np.uint8)

    with array_ipc_request("ipc://test") as identity:
        assert identity is None
        spilled = spill_large_arrays_to_file_refs(array, identity)

    assert spilled is array


def test_spill_removes_temp_file_when_save_fails(monkeypatch, ipc_request):
    array = np.arange(ipc_array._MIN_FILE_REF_BYTES, dtype=np.uint8)
    created_paths = []

    def fail_save(*args, **kwargs):
        raise OSError("simulated write failure")

    original_mkstemp = tempfile.mkstemp

    def tracked_mkstemp(*args, **kwargs):
        fd, path = original_mkstemp(*args, **kwargs)
        created_paths.append(Path(path))
        return fd, path

    monkeypatch.setattr(tempfile, "mkstemp", tracked_mkstemp)
    monkeypatch.setattr(np, "save", fail_save)

    # A failed spill falls back to sending the payload inline.
    assert spill_large_arrays_to_file_refs(array, ipc_request) is array

    assert created_paths
    assert not created_paths[0].exists()


def test_local_endpoint_detection():
    assert is_local_endpoint("tcp://127.0.0.1:30000")
    assert is_local_endpoint("tcp://localhost:30000")
    assert is_local_endpoint("ipc:///tmp/sgl.sock")
    assert is_local_endpoint("inproc://scheduler")
    assert not is_local_endpoint("tcp://10.0.0.2:30000")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.uint8])
def test_spill_large_tensors_round_trips(ipc_request, dtype):
    elements = (
        ipc_array._MIN_FILE_REF_BYTES // torch.empty((), dtype=dtype).element_size()
    )
    tensor = torch.arange(elements, dtype=torch.int64).to(dtype).reshape(2, -1)

    spilled = spill_large_arrays_to_file_refs([tensor], ipc_request)

    assert isinstance(spilled[0], TorchTensorFileRef)
    spilled_path = Path(spilled[0].ref.path)
    assert spilled_path.exists()

    materialized = materialize_file_refs(spilled)[0]

    assert materialized.dtype == tensor.dtype
    assert materialized.shape == tensor.shape
    assert torch.equal(materialized, tensor)
    assert not spilled_path.exists()


def test_non_contiguous_tensor_round_trips(ipc_request):
    elements = ipc_array._MIN_FILE_REF_BYTES // 2
    tensor = torch.arange(elements, dtype=torch.float32).reshape(2, -1).T

    materialized = materialize_file_refs(
        spill_large_arrays_to_file_refs(tensor, ipc_request)
    )

    assert torch.equal(materialized, tensor)


def test_small_tensors_are_kept_inline(ipc_request):
    tensor = torch.zeros(16)

    spilled = spill_large_arrays_to_file_refs((tensor,), ipc_request)

    assert spilled[0] is tensor


def test_tensor_spill_falls_back_inline_when_shm_is_full(monkeypatch, ipc_request):
    tensor = torch.zeros(ipc_array._MIN_FILE_REF_BYTES, dtype=torch.uint8)

    def fail_save(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(np, "save", fail_save)

    assert spill_large_arrays_to_file_refs(tensor, ipc_request) is tensor


@pytest.mark.parametrize(
    "identity",
    [None, b"opaque", b"sgldiffusion-request-../escape", b"sgldiffusion-request-\xff"],
)
def test_unmanaged_reply_stays_inline(ipc_request, identity):
    array = np.zeros(ipc_array._MIN_FILE_REF_BYTES, dtype=np.uint8)
    assert spill_large_arrays_to_file_refs(array, identity) is array


def test_retired_request_cannot_leave_files(monkeypatch, tmp_path):
    monkeypatch.setattr(ipc_array, "_array_ipc_dir", lambda: str(tmp_path))
    array = np.zeros(ipc_array._MIN_FILE_REF_BYTES, dtype=np.uint8)
    with array_ipc_request("ipc://test") as identity:
        spilled = spill_large_arrays_to_file_refs(array, identity)
        assert Path(spilled.path).exists()
    assert not list(tmp_path.iterdir())
    assert spill_large_arrays_to_file_refs(array, identity) is array
    assert not list(tmp_path.iterdir())


def test_request_cleanup_does_not_remove_another_reply(monkeypatch, tmp_path):
    monkeypatch.setattr(ipc_array, "_array_ipc_dir", lambda: str(tmp_path))
    monkeypatch.setattr(ipc_array, "_MIN_FILE_REF_BYTES", 16)
    array = np.arange(16, dtype=np.uint8)
    with array_ipc_request("ipc://test") as first:
        pending = spill_large_arrays_to_file_refs(array, first)
        with array_ipc_request("ipc://test") as second:
            spill_large_arrays_to_file_refs(array, second)
        assert np.array_equal(materialize_file_refs(pending), array)
    assert not list(tmp_path.iterdir())


def test_cleanup_during_write_and_between_arrays(monkeypatch, tmp_path):
    monkeypatch.setattr(ipc_array, "_array_ipc_dir", lambda: str(tmp_path))
    monkeypatch.setattr(ipc_array, "_MIN_FILE_REF_BYTES", 16)
    writing, resume = Event(), Event()
    save = np.save

    def paused_save(*args, **kwargs):
        writing.set()
        assert resume.wait(5)
        return save(*args, **kwargs)

    monkeypatch.setattr(np, "save", paused_save)
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            with array_ipc_request("ipc://test") as identity:
                future = executor.submit(
                    spill_large_arrays_to_file_refs, [np.zeros(16)] * 2, identity
                )
                assert writing.wait(5)
            assert not list(tmp_path.iterdir())
        finally:
            resume.set()
        future.result(timeout=5)
    assert not list(tmp_path.iterdir())


def test_request_directory_failure_and_remote_endpoint_stay_inline(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(ipc_array, "_array_ipc_dir", lambda: str(tmp_path))

    def fail_create(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(tempfile, "mkdtemp", fail_create)
    for endpoint in ("ipc://test", "tcp://10.0.0.2:30000"):
        with array_ipc_request(endpoint) as identity:
            assert identity is None


def test_shared_frames_outlive_their_owner_but_not_their_descriptor():
    """A receiver keeps valid pixels after release and never maps a reused fd."""
    pixels = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    source = [pixels + value for value in (1, 2)]
    writer = FrameWriter()
    owned = writer.write([source[0], None, source[1]])
    payload = pickle.dumps(owned)
    received = pickle.loads(payload)
    # a frame appended later is visible through the existing mapping
    (appended,) = pickle.loads(pickle.dumps(writer.write([source[0] + 7])))
    assert appended.segment is received[0].segment
    np.testing.assert_array_equal(appended, source[0] + 7)
    fd = owned[0].segment.fd
    del owned, writer, appended

    np.testing.assert_array_equal(received[0], source[0])
    np.testing.assert_array_equal(received[2], source[1])
    assert received[1] is None
    # a slice covers other bytes, so it must not forward the full frame
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(received[2][2:])), source[1][2:]
    )

    del received
    unrelated = FrameWriter().write(source)
    if unrelated[0].segment.fd != fd:
        os.dup2(unrelated[0].segment.fd, fd)
    late = pickle.loads(payload)
    assert not frames_attached([late[0]], group=None)


def test_frames_travel_inline_when_shared_memory_is_full(monkeypatch):
    def full(*_args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "pwrite", full)
    source = np.full((4, 6, 3), 5, dtype=np.uint8)
    (kept,) = FrameWriter().write([source], with_digest=True)
    monkeypatch.undo()

    received = pickle.loads(pickle.dumps(kept))
    np.testing.assert_array_equal(received, source)
    assert frame_digest(received) == frame_digest(FrameWriter().write([source])[0])
