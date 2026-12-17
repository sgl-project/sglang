import asyncio
import errno
import gc
import os
import pickle
import resource
import sys
import threading
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
import zmq
import zmq.asyncio

from sglang.srt.managers import io_struct, mm_utils, tokenizer_manager
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.load_snapshot import PushedToRanks
from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.managers.multi_tokenizer_mixin import MultiTokenizerRouter
from sglang.srt.managers.pending_abort_table import PendingAbortTable
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport import memory_pool, shm_writer
from sglang.srt.multimodal.transport.cuda_ipc import (
    CudaIpcTensorTransportProxy,
    MmItemMemoryPool,
)
from sglang.srt.multimodal.transport.shm_writer import (
    ShmByteBudget,
    ShmFeatureWriter,
    resolve_shm_budget_bytes,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.rust_server import parity as rust_parity
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel


@pytest.fixture(autouse=True)
def _shm_transport():
    with (
        patch.object(mm_utils, "_get_is_default_transport", return_value=False),
        patch.object(
            mm_utils,
            "get_serving",
            return_value=SimpleNamespace(skip_tokenizer_init=False),
        ),
    ):
        yield


maybe_stub_sgl_kernel()


register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _request(feature, rid="request"):
    return TokenizedEmbeddingReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1]),
        mm_inputs=MultimodalProcessorOutput(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE, feature=feature)]
        ),
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        time_stats=APIServerReqTimeStats(),
    )


def _manager():
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.tokenizer_ipc_name = None
    manager.mm_processor = None
    manager.cuda_vmm_feature_transport = SimpleNamespace(
        prepare_for_dispatch_async=AsyncMock(return_value=[]),
        cancel_for_dispatch=Mock(),
    )
    manager.positional_embeds_transport = SimpleNamespace(
        prepare_for_dispatch=Mock(return_value=[]), cancel_for_dispatch=Mock()
    )
    manager.rid_to_state = {
        "request": SimpleNamespace(dispatched=False, abort_sent=False)
    }
    manager.encoder_dispatch_ready = {}
    return manager


@pytest.mark.parametrize("pickle_ipc", [False, True])
def test_async_dispatch_preserves_enqueue_future(pickle_ipc):
    async def drive():
        context = zmq.asyncio.Context()
        sender = context.socket(zmq.PUSH)
        receiver = context.socket(zmq.PULL)
        try:
            receiver.bind("inproc://dispatch-contract")
            sender.connect("inproc://dispatch-contract")
            manager = _manager()
            manager.send_to_scheduler = sender
            request = _request(None)
            with patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc):
                request.wrap_pickle_fields()
                future = manager._dispatch_to_scheduler(request)
                assert asyncio.isfuture(future)
                await asyncio.wait_for(future, 3)
                received = await asyncio.wait_for(
                    io_struct.async_sock_recv(receiver), 3
                )
            assert received.rid == request.rid
        finally:
            sender.close(linger=0)
            receiver.close(linger=0)
            context.term()

    asyncio.run(drive())


@pytest.fixture
def _cuda_ipc_pool():
    # Model CUDA control words on CPU; use the actual lease allocator and proxy API.
    storage = memory_pool.StreamOrderedMmFeaturePool.__new__(
        memory_pool.StreamOrderedMmFeaturePool
    )
    storage.byte_tensor = torch.zeros(1280, dtype=torch.uint8)
    storage.base_address = storage.byte_tensor.data_ptr()
    storage.device_id = 0
    storage.consumer_count = 2
    storage.control_words_per_slot = 3
    storage.transport_name = "CUDA IPC"
    storage.data_start = 256
    storage._control_words = storage.byte_tensor[:48].view(torch.int32).view(4, 3)
    storage._available_ranges = [(256, 1280)]
    storage._available_slots = list(reversed(range(4)))
    storage._slot_generations = [0] * 4
    storage._occupied = {}
    storage._lock = threading.Lock()
    pool = MmItemMemoryPool.__new__(MmItemMemoryPool)
    pool._pool = storage
    pool._pool_ipc_handle = ("test-pool",)
    original_tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        if str(kwargs.get("device", "")).startswith("cuda:"):
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    def write(_device, address, value, _transport):
        storage._control_words.view(-1)[(address - storage.base_address) // 4] = value

    def wait(_device, address, value, _transport):
        assert (
            storage._control_words.view(-1)[(address - storage.base_address) // 4]
            == value
        )

    with (
        patch.object(torch.cuda, "device", side_effect=lambda *_: nullcontext()),
        patch.object(torch.cuda, "set_device"),
        patch.object(memory_pool, "stream_wait_value32", side_effect=wait),
        patch.object(memory_pool, "stream_write_value32", side_effect=write),
        patch.object(torch, "tensor", side_effect=cpu_tensor),
    ):
        yield pool


def _publish_cuda_ipc_proxy(pool, source):
    storage = pool._pool
    with storage._lock:
        lease = storage._allocate_locked(source.numel() * source.element_size())
    assert lease is not None
    destination = storage.byte_tensor[lease.start : lease.start + lease.nbytes]
    destination.copy_(source.view(torch.uint8))
    storage._control_words[lease.slot, 0] = lease.generation
    return CudaIpcTensorTransportProxy(
        data=destination,
        info_data=source,
        pool_ipc_handle=pool._pool_ipc_handle,
        pool_byte_offset=lease.start,
        ready_byte_offset=lease.ready_byte_offset,
        ack_byte_offset=lease.ack_byte_offset,
        generation=lease.generation,
        total_consumer_count=2,
        use_pool_handle_cache=True,
    )


@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize("reused", [False, True])
def test_cuda_ipc_cleanup_preserves_reused_pool_slots(
    _cuda_ipc_pool, pickle_ipc, reused
):
    pool = _cuda_ipc_pool
    source = torch.arange(16, dtype=torch.float32)
    old = _publish_cuda_ipc_proxy(pool, source)
    old._acknowledge_on_stream(pool._pool.base_address, 0, 2)
    pool._pool._recycle_ready_leases_locked()
    if reused:
        fresh = _publish_cuda_ipc_proxy(pool, source + 1)
        assert fresh.ready_byte_offset == old.ready_byte_offset
        assert fresh.generation != old.generation
    before = pool._pool.byte_tensor.clone()
    manager = _manager()
    manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)
    request = _request(old)
    with patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc):
        request.wrap_pickle_fields()
        manager._cancel_cuda_ipc_features([request])
        manager._cancel_cuda_ipc_features([request])
    assert pool.active_lease_count == int(reused)
    assert torch.equal(pool._pool.byte_tensor, before)


@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_cuda_ipc_cleanup_deduplicates_shared_leases(
    _cuda_ipc_pool, pickle_ipc, batched
):
    pool = _cuda_ipc_pool
    source = torch.arange(16, dtype=torch.float32)
    shared = _publish_cuda_ipc_proxy(pool, source)
    requests = [_request(shared)]
    if batched:
        requests.append(_request(shared, rid="second"))
    else:
        requests[0].mm_inputs.mm_items[0].precomputed_embeddings = shared
    requests[-1].mm_inputs.mm_items.append(
        MultimodalDataItem(
            modality=Modality.IMAGE, feature=_publish_cuda_ipc_proxy(pool, source + 1)
        )
    )
    manager = _manager()
    manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)
    cancel = pool.cancel_proxy
    cancelled = []

    def cancel_and_recycle(proxy):
        cancelled.append((proxy.ready_byte_offset, proxy.generation))
        cancel(proxy)
        pool._pool._recycle_ready_leases_locked()

    with (
        patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc),
        patch.object(pool, "cancel_proxy", side_effect=cancel_and_recycle),
    ):
        for request in requests:
            request.wrap_pickle_fields()
        manager._cancel_cuda_ipc_features(requests)
    assert len(cancelled) == len(set(cancelled)) == 2
    assert pool.active_lease_count == 0


@pytest.mark.parametrize("invalid", ["pool", "offset"])
def test_cuda_ipc_cleanup_rejects_invalid_proxies(_cuda_ipc_pool, invalid):
    pool = _cuda_ipc_pool
    proxy = _publish_cuda_ipc_proxy(pool, torch.arange(16, dtype=torch.float32))
    if invalid == "pool":
        proxy.proxy_state["ipc_extra"]["pool_handle"] = ("other-pool",)
    else:
        proxy.ready_byte_offset += 1
    manager = _manager()
    manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)
    with pytest.raises(RuntimeError, match="does not belong|Invalid"):
        manager._cancel_cuda_ipc_features([_request(proxy)])
    assert pool.active_lease_count == 1
    assert not pool._pool._control_words[:, 1:].any()


def _parallel_request(pool, proxy, n):
    manager = _manager()
    manager.canary_info_hook = None
    manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)
    manager.rid_to_state = {}
    obj = GenerateReqInput(
        text=["prompt"],
        sampling_params={"n": n, "max_new_tokens": 1},
    )
    obj.normalize_batch_and_arguments()

    def init_state(req):
        state = ReqState(
            out_list=[],
            finished=False,
            event=asyncio.Event(),
            obj=req,
            time_stats=APIServerReqTimeStats(),
        )
        manager.rid_to_state[req.rid] = state
        return state

    manager._init_req_state = init_state
    states = {rid: init_state(obj[index]) for index, rid in enumerate(obj.rid)}

    async def tokenize(req):
        return TokenizedGenerateReqInput(
            rid=req.rid,
            input_text=req.text,
            input_ids=array("q", [1]),
            input_embeds=None,
            mm_inputs=_request(proxy).mm_inputs,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            time_stats=states[req.rid].time_stats,
        )

    manager._tokenize_one_request = tokenize
    return manager, obj, states


def test_parallel_samples_read_own_features_after_warmup(_cuda_ipc_pool):
    """Each sample of an n>1 request reads its own features, even after the
    warmup is consumed and another request reuses the warmup's pool slice."""

    async def run():
        pool = _cuda_ipc_pool
        source = torch.arange(16, dtype=torch.float32)
        proxy = _publish_cuda_ipc_proxy(pool, source)
        manager, obj, states = _parallel_request(pool, proxy, n=2)
        sent = {}

        async def send(tokenized):
            sent[tokenized.rid] = tokenized

        async def wait_one_response(req, request, state):
            feature = sent[req.rid].mm_inputs.mm_items[0].feature
            output = {"meta_info": {"id": req.rid}}
            if sent[req.rid].sampling_params.max_new_tokens == 0:
                if isinstance(feature, CudaIpcTensorTransportProxy):
                    feature._acknowledge_on_stream(pool._pool.base_address, 0, 2)
                pool._pool._recycle_ready_leases_locked()
                reused = _publish_cuda_ipc_proxy(pool, source + 1)
                assert reused.ready_byte_offset == proxy.ready_byte_offset
            elif isinstance(feature, CudaIpcTensorTransportProxy):
                extra = feature.proxy_state["ipc_extra"]
                start = extra["pool_byte_offset"]
                data = pool._pool.byte_tensor[start : start + extra["nbytes"]]
                output["feature"] = data.view(torch.float32).clone()
            else:
                output["feature"] = feature
            state.finished = True
            del manager.rid_to_state[req.rid]
            yield output

        manager._send_one_request = send
        manager._wait_one_response = wait_one_response
        generator = manager._handle_batch_request(obj, None, states)
        try:
            outputs = await anext(generator)
        finally:
            await generator.aclose()
        assert len(outputs) == 2
        for output in outputs:
            assert torch.equal(output["feature"], source)
        assert pool.active_lease_count == 1

    asyncio.run(run())


@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize("http_request", [False, True])
def test_parallel_cuda_ipc_cancel_after_warmup(
    _cuda_ipc_pool, pickle_ipc, http_request
):
    async def run():
        pool = _cuda_ipc_pool
        source = torch.arange(16, dtype=torch.float32)
        proxy = _publish_cuda_ipc_proxy(pool, source)
        manager, obj, states = _parallel_request(pool, proxy, n=3)
        context = zmq.asyncio.Context()
        sender = context.socket(zmq.PUSH)
        receiver = context.socket(zmq.PULL)
        stalled = context.socket(zmq.PUSH)
        sender.bind("inproc://parallel-ipc-cancel")
        receiver.connect("inproc://parallel-ipc-cancel")
        dispatch = manager._dispatch_to_scheduler
        futures = []
        caller = asyncio.current_task()
        unrelated_bytes = None

        def dispatch_and_cancel(packet):
            warmup = packet.sampling_params.max_new_tokens == 0
            manager.send_to_scheduler = sender if warmup else stalled
            future = dispatch(packet)
            futures.append(future)
            if not warmup:
                assert not future.done()
                asyncio.get_running_loop().call_soon(caller.cancel)
            return future

        manager._dispatch_to_scheduler = dispatch_and_cancel

        async def wait_warmup(req, request, state):
            nonlocal unrelated_bytes
            received = await io_struct.async_sock_recv(receiver)
            received.unwrap_pickle_fields()
            mm_utils.unwrap_shm_features(received)
            assert torch.equal(received.mm_inputs.mm_items[0].feature, source)
            pool._pool._recycle_ready_leases_locked()
            assert pool.active_lease_count == 0
            fresh = _publish_cuda_ipc_proxy(pool, source + 1)
            assert fresh.ready_byte_offset == proxy.ready_byte_offset
            assert fresh.generation != proxy.generation
            unrelated_bytes = pool._pool.byte_tensor.clone()
            state.finished = True
            del manager.rid_to_state[req.rid]
            yield {"meta_info": {"id": req.rid}}

        manager._wait_one_response = wait_warmup
        request = Mock() if http_request else None
        generator = manager._handle_batch_request(obj, request, states)
        try:
            with (
                patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc),
                pytest.raises(asyncio.CancelledError),
            ):
                await anext(generator)
            assert len(futures) == 2
            assert futures[0].done() and not futures[0].cancelled()
            assert futures[1].cancelled()
            assert pool.active_lease_count == 1
            assert torch.equal(pool._pool.byte_tensor, unrelated_bytes)
            if http_request:
                request.is_disconnected.assert_not_called()
        finally:
            await generator.aclose()
            sender.close(linger=0)
            receiver.close(linger=0)
            stalled.close(linger=0)
            context.destroy(linger=0)

    asyncio.run(run())


class _RecordingExecutor(ThreadPoolExecutor):
    def __init__(self):
        super().__init__(max_workers=1)
        self.submitted = asyncio.Event()

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)
        self.submitted.set()
        return future


def test_parallel_cuda_ipc_cancel_before_host_copy_starts(_cuda_ipc_pool):
    """An n>1 request cancelled while its host copy still waits for a worker
    thread must not keep its CUDA IPC lease: the copy runs and returns it."""

    async def run():
        pool = _cuda_ipc_pool
        proxy = _publish_cuda_ipc_proxy(pool, torch.arange(16, dtype=torch.float32))
        manager, obj, states = _parallel_request(pool, proxy, n=2)
        loop = asyncio.get_running_loop()
        executor = _RecordingExecutor()
        loop.set_default_executor(executor)
        release = threading.Event()
        busy = loop.run_in_executor(None, release.wait)
        executor.submitted.clear()
        generator = manager._handle_batch_request(obj, None, states)
        task = asyncio.create_task(anext(generator))
        try:
            await executor.submitted.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            await busy
            # One worker runs jobs in order, so the host copy has finished.
            await loop.run_in_executor(None, lambda: None)
            pool._pool._recycle_ready_leases_locked()
            assert pool.active_lease_count == 0
        finally:
            release.set()
            await generator.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        "cancel_pending",
        "timeout",
        "dispatch_error",
        "prepare_error",
        "aborted",
        "queued_cancel",
        "timing_error",
    ],
)
def test_cuda_ipc_dispatch_lease_ownership(
    _cuda_ipc_pool, batched, pickle_ipc, failure
):
    async def run():
        pool = _cuda_ipc_pool
        manager = _manager()
        manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)
        requests = []
        source = torch.arange(16, dtype=torch.float32)
        for index in range(2 if batched else 1):
            request = _request(_publish_cuda_ipc_proxy(pool, source), rid=str(index))
            request.mm_inputs.mm_items[
                0
            ].precomputed_embeddings = _publish_cuda_ipc_proxy(pool, source + 1)
            requests.append(request)
            manager.rid_to_state[request.rid] = SimpleNamespace(
                dispatched=False, abort_sent=failure == "aborted"
            )
        leases = list(pool._pool._occupied.values())
        queued = failure in ("queued_cancel", "timing_error")
        context = zmq.asyncio.Context()
        sender = context.socket(zmq.PUSH)
        receiver = context.socket(zmq.PULL)
        sender.bind("inproc://cudaipc-cleanup")
        if queued:
            receiver.connect("inproc://cudaipc-cleanup")
        if failure == "timeout":
            sender.setsockopt(zmq.SNDTIMEO, 10)
        manager.send_to_scheduler = sender
        original_dispatch = manager._dispatch_to_scheduler
        caller = asyncio.current_task()

        def dispatch(packet):
            if failure == "dispatch_error":
                raise RuntimeError("dispatch failed")
            future = original_dispatch(packet)
            assert future.done() == queued
            if failure == "queued_cancel":
                completion = asyncio.get_running_loop().create_future()

                def finish_and_cancel():
                    completion.set_result(None)
                    caller.cancel()

                asyncio.get_running_loop().call_soon(finish_and_cancel)
                return completion
            if failure == "cancel_pending":
                asyncio.get_running_loop().call_soon(caller.cancel)
            return future

        manager._dispatch_to_scheduler = dispatch
        if failure == "prepare_error":
            manager.cuda_vmm_feature_transport.prepare_for_dispatch_async.side_effect = RuntimeError(
                "preparation failed"
            )
        timing_patch = (
            patch.object(
                APIServerReqTimeStats,
                "set_api_server_dispatch_finish_time",
                side_effect=RuntimeError("timing failed"),
            )
            if failure == "timing_error"
            else nullcontext()
        )
        error = (
            asyncio.CancelledError
            if "cancel" in failure
            else zmq.Again
            if failure == "timeout"
            else RuntimeError
        )
        try:
            with patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc), timing_patch:
                expected = (
                    nullcontext() if failure == "aborted" else pytest.raises(error)
                )
                with expected:
                    if batched:
                        await manager._send_batch_request(requests)
                    else:
                        await manager._send_one_request(requests[0])
                assert all(
                    manager.rid_to_state[request.rid].dispatched == queued
                    for request in requests
                )
                if queued:
                    assert pool.active_lease_count == len(leases)
                    packet = await asyncio.wait_for(
                        io_struct.async_sock_recv(receiver), 2
                    )
                    received = packet.batch if batched else [packet]
                    for request in received:
                        request.unwrap_pickle_fields()
                        for offset, proxy in enumerate(
                            (
                                request.mm_inputs.mm_items[0].feature,
                                request.mm_inputs.mm_items[0].precomputed_embeddings,
                            )
                        ):
                            assert isinstance(proxy, CudaIpcTensorTransportProxy)
                            extra = proxy.proxy_state["ipc_extra"]
                            start = extra["pool_byte_offset"]
                            actual = pool._pool.byte_tensor[
                                start : start + extra["nbytes"]
                            ].view(torch.float32)
                            assert torch.equal(actual, source + offset)
                    assert all(
                        not pool._pool._control_words[lease.slot, 1:].any()
                        for lease in leases
                    )
                    for lease in leases:
                        pool._pool._control_words[lease.slot, 1:] = lease.generation
                pool._pool._recycle_ready_leases_locked()
                assert pool.active_lease_count == 0
                assert pool._pool._available_ranges == [(256, 1280)]
        finally:
            sender.close(linger=0)
            receiver.close(linger=0)
            context.destroy(linger=0)

    asyncio.run(run())


@contextmanager
def _exhaust_descriptors():
    original = resource.getrlimit(resource.RLIMIT_NOFILE)
    opened = []
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(original[0], 256), original[1]))
        while True:
            try:
                opened.append(os.open(os.devnull, os.O_RDONLY))
            except OSError as error:
                assert error.errno == errno.EMFILE
                break
        yield
    finally:
        for fd in opened:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, original)


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX shared memory")
def test_descriptor_exhaustion_cleanup_preserves_opened_receiver():
    source = torch.arange(256, dtype=torch.float32)
    pointer = ShmPointerMMData(source, precomputed_hash=123)
    receiver = pickle.loads(pickle.dumps(pointer))
    try:
        with _exhaust_descriptors():
            pointer.close_and_unlink()
        assert not os.path.exists(f"/dev/shm/{pointer.shm_name}")
        assert receiver.precomputed_hash == 123
        actual = receiver.materialize()
        assert torch.equal(actual, source)
        actual[0] = -1
        assert source[0] == 0
        pointer.close_and_unlink()  # Repeated rank cleanup is harmless.
    finally:
        pointer.close_and_unlink()
        receiver.close_and_unlink()


@pytest.mark.parametrize("failure", ["partial", "serialize", "sync", "async"])
def test_send_failure_releases_new_allocations_only(failure):
    async def run():
        manager = _manager()
        borrowed = ShmPointerMMData(torch.tensor([7.0]))
        request = _request([torch.ones(16), torch.ones(16), borrowed])
        created = []

        def allocate(*args, **kwargs):
            if failure == "partial" and created:
                raise RuntimeError("preparation failed")
            pointer = ShmPointerMMData(*args, **kwargs)
            created.append(pointer)
            return pointer

        manager._dispatch_to_scheduler = Mock(side_effect=RuntimeError("send failed"))
        if failure == "async":
            future = asyncio.get_running_loop().create_future()
            future.set_exception(RuntimeError("send failed"))
            manager._dispatch_to_scheduler = Mock(return_value=future)
        if failure == "serialize":
            request.time_stats.unpicklable = lambda: None
        try:
            with (
                patch.object(mm_utils, "ShmPointerMMData", side_effect=allocate),
                patch.object(io_struct, "_USE_PICKLE_IPC", False),
            ):
                with pytest.raises(Exception):
                    await manager._send_one_request(request)
            assert created
            assert all(not os.path.exists(f"/dev/shm/{p.shm_name}") for p in created)
            assert os.path.exists(f"/dev/shm/{borrowed.shm_name}")
            manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_called_once()
            manager.positional_embeds_transport.cancel_for_dispatch.assert_called_once()
        finally:
            for pointer in [*created, borrowed]:
                pointer.close_and_unlink()

    asyncio.run(run())


@pytest.mark.parametrize(
    "batched,model_data", [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("pickle_ipc", [False, True])
def test_real_send_cancellation_transfers_ownership(
    batched, model_data, queued, pickle_ipc
):
    async def run():
        manager = _manager()
        size = mm_utils._SHM_MODEL_DATA_MIN_BYTES // 4 if model_data else 16
        source = torch.arange(size, dtype=torch.float32)
        request = _request(None if model_data else source)
        if model_data:
            request.mm_inputs.shm_model_specific_data = True
            request.mm_inputs.mm_items[0].model_specific_data = {"tensor": source}
        context = zmq.asyncio.Context()
        sender = context.socket(zmq.PUSH)
        receiver = context.socket(zmq.PULL)
        sender.bind("inproc://cleanup")
        if queued:
            receiver.connect("inproc://cleanup")
        manager.send_to_scheduler = sender
        original = manager._dispatch_to_scheduler
        caller = asyncio.current_task()

        def dispatch(packet):
            future = original(packet)
            if queued:
                assert future.done() and future.exception() is None
                # Enqueue finishes while the caller is suspended in await.
                completion = asyncio.get_running_loop().create_future()

                def finish_and_cancel():
                    completion.set_result(None)
                    caller.cancel()

                asyncio.get_running_loop().call_soon(finish_and_cancel)
                return completion
            else:
                asyncio.get_running_loop().call_soon(caller.cancel)
            return future

        manager._dispatch_to_scheduler = dispatch
        try:
            with (
                patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc),
                patch.object(
                    mm_utils.envs.SGLANG_ENABLE_UOCR_SHM_WRAP_MODEL_DATA,
                    "get",
                    return_value=True,
                ),
            ):
                with pytest.raises(asyncio.CancelledError):
                    if batched:
                        await manager._send_batch_request([request])
                    else:
                        await manager._send_one_request(request)
                assert manager.rid_to_state[request.rid].dispatched == queued
                if queued:
                    packet = await asyncio.wait_for(
                        io_struct.async_sock_recv(receiver), 5
                    )
                    received = packet.batch[0] if batched else packet
                    mm_utils.unwrap_shm_features(received)
                    item = received.mm_inputs.mm_items[0]
                    actual = (
                        item.model_specific_data["tensor"]
                        if model_data
                        else item.feature
                    )
                    assert torch.equal(actual, source)
                    actual[0] = -1
                    assert source[0] == 0
                    manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_not_called()
                else:
                    manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_called_once()
                    if not batched:
                        item = request.mm_inputs.mm_items[0]
                        pointer = (
                            item.model_specific_data["tensor"]
                            if model_data
                            else item.feature
                        )
                        assert not os.path.exists(f"/dev/shm/{pointer.shm_name}")
        finally:
            mm_utils.discard_shm_features(request)
            sender.close(linger=0)
            receiver.close(linger=0)
            context.destroy(linger=0)

    asyncio.run(run())


@pytest.mark.parametrize("feature_kind", ["tensor", "list", "tuple"])
@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_router_failed_forward_releases_received_features(
    feature_kind, pickle_ipc, batched
):
    async def run():
        tensors = [torch.ones(16384), torch.zeros(16384)]
        if feature_kind == "tensor":
            feature = tensors[0]
        elif feature_kind == "tuple":
            feature = tuple(tensors)
        else:
            feature = tensors
        requests = [_request(feature)]
        requests[0].mm_inputs.mm_items.append(
            MultimodalDataItem(modality=Modality.IMAGE, precomputed_embeddings=feature)
        )
        if batched:
            child = _request(None, rid="second")
            child.mm_inputs.mm_items[0].precomputed_embeddings = feature
            requests.append(child)
        handles = []
        context = zmq.asyncio.Context()
        worker = context.socket(zmq.PUSH)
        receiver = context.socket(zmq.PULL)
        scheduler_sender = context.socket(zmq.PUSH)
        worker.bind("inproc://router-cleanup")
        receiver.connect("inproc://router-cleanup")
        scheduler_sender.setsockopt(zmq.SNDTIMEO, 10)
        router = MultiTokenizerRouter.__new__(MultiTokenizerRouter)
        router.receive_from_worker = receiver
        router.send_to_scheduler = scheduler_sender
        router.pending_aborts = PendingAbortTable()
        router.pushed_to_ranks = PushedToRanks(num_dp_ranks=1)
        try:
            pointer = ShmPointerMMData(torch.ones(16))
            handles.append(pointer)
            requests[0].mm_inputs.mm_items[0].model_specific_data["tensor"] = pointer
            with patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc):
                for request in requests:
                    mm_utils.wrap_shm_features(request, pending_handles=handles)
                    request.wrap_pickle_fields()
                packet = (
                    io_struct.BatchTokenizedEmbeddingReqInput(batch=requests)
                    if batched
                    else requests[0]
                )
                await asyncio.wait_for(io_struct.async_sock_send(worker, packet), 5)
                with pytest.raises(zmq.Again):
                    await asyncio.wait_for(router.router_worker_obj(), 5)
            # Never forwarded: not counted as sent either.
            assert router.pushed_to_ranks.get(0) == (0, 0)
            assert handles
            assert all(not os.path.exists(f"/dev/shm/{p.shm_name}") for p in handles)
        finally:
            for pointer in handles:
                pointer.close_and_unlink()
            worker.close(linger=0)
            receiver.close(linger=0)
            scheduler_sender.close(linger=0)
            context.destroy(linger=0)

    asyncio.run(run())


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("failure", ["mark_dispatched", "timing_finish", "lost_future"])
def test_bookkeeping_failure_preserves_queued_request(
    batched, pickle_ipc, pending, failure
):
    async def run():
        manager = _manager()
        source = torch.arange(16, dtype=torch.float32)
        request = _request(source)
        context = zmq.asyncio.Context()
        sender = context.socket(zmq.PUSH)
        receiver = context.socket(zmq.PULL)
        sender.bind("inproc://bookkeeping")
        if not pending:
            receiver.connect("inproc://bookkeeping")
        manager.send_to_scheduler = sender
        original_dispatch = manager._dispatch_to_scheduler
        enqueue_futures = []

        def dispatch(packet):
            future = original_dispatch(packet)
            enqueue_futures.append(future)
            assert future.done() == (not pending)
            if pending:
                asyncio.get_running_loop().call_soon(
                    receiver.connect, "inproc://bookkeeping"
                )
            return None if failure == "lost_future" else future

        manager._dispatch_to_scheduler = dispatch
        if batched:
            mm_utils.wrap_shm_features(request)
        if failure == "mark_dispatched":
            failure_patch = patch.object(
                manager,
                "_mark_state_dispatched",
                side_effect=RuntimeError("bookkeeping failed"),
            )
        elif failure == "timing_finish":
            failure_patch = patch.object(
                APIServerReqTimeStats,
                "set_api_server_dispatch_finish_time",
                side_effect=RuntimeError("bookkeeping failed"),
            )
        else:
            failure_patch = nullcontext()
        error_type, error_message = (
            (TypeError, "must return its enqueue Future")
            if failure == "lost_future"
            else (RuntimeError, "bookkeeping failed")
        )
        try:
            with (
                patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc),
                failure_patch,
            ):
                with pytest.raises(error_type, match=error_message):
                    if batched:
                        await manager._send_batch_request([request])
                    else:
                        await manager._send_one_request(request)
                if failure == "lost_future":
                    await asyncio.wait_for(enqueue_futures[0], 5)
                packet = await asyncio.wait_for(io_struct.async_sock_recv(receiver), 5)
                received = packet.batch[0] if batched else packet
                mm_utils.unwrap_shm_features(received)
                assert torch.equal(received.mm_inputs.mm_items[0].feature, source)
                manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_not_called()
                manager.positional_embeds_transport.cancel_for_dispatch.assert_not_called()
        finally:
            mm_utils.discard_shm_features(request)
            sender.close(linger=0)
            receiver.close(linger=0)
            context.destroy(linger=0)

    asyncio.run(run())


_MiB = 1 << 20


@pytest.mark.parametrize(
    "requested_mb,shm_bytes,workers,expected",
    [
        (-1, 64 << 30, 1, None),
        (0, 64 * _MiB, 1, None),  # Docker's default /dev/shm
        (0, None, 1, None),  # no /dev/shm
        (0, 64 << 30, 4, 8 << 30),
        (100, 64 * _MiB, 2, 50 * _MiB),
    ],
)
def test_shm_budget_resolution(requested_mb, shm_bytes, workers, expected):
    statvfs = Mock(
        side_effect=FileNotFoundError if shm_bytes is None else None,
        return_value=SimpleNamespace(f_blocks=(shm_bytes or 0) // 4096, f_frsize=4096),
    )
    with patch.object(shm_writer.os, "statvfs", statvfs):
        budget = resolve_shm_budget_bytes(
            requested_mb=requested_mb, tokenizer_worker_num=workers
        )
        writer = ShmFeatureWriter.from_config(
            requested_mb=requested_mb, tokenizer_worker_num=workers
        )
    assert budget == expected
    # Without a budget nothing bounds an off-loop writer, so features stay on
    # the event loop.
    assert (writer is None) == (expected is None)


def test_shm_budget_admits_in_arrival_order():
    async def run():
        budget = ShmByteBudget(10)
        first = await budget.acquire(6)
        second = asyncio.create_task(budget.acquire(6))
        # Fits now, but must not pass the request queued before it.
        third = asyncio.create_task(budget.acquire(1))
        await asyncio.sleep(0)
        assert not second.done() and not third.done()
        first.release()
        first.release()
        leases = [await asyncio.wait_for(task, 1) for task in (second, third)]
        assert budget.held_bytes == 7
        for lease in leases:
            lease.release()
        assert budget.held_bytes == 0

    asyncio.run(run())


def test_shm_budget_runs_an_oversize_request_alone():
    async def run():
        budget = ShmByteBudget(10)
        small = await budget.acquire(4)
        oversize = asyncio.create_task(budget.acquire(25))
        after = asyncio.create_task(budget.acquire(1))
        await asyncio.sleep(0)
        assert not oversize.done()
        small.release()
        big = await asyncio.wait_for(oversize, 1)
        await asyncio.sleep(0)
        assert budget.held_bytes == 25 and not after.done()
        big.release()
        (await asyncio.wait_for(after, 1)).release()
        assert budget.held_bytes == 0

    asyncio.run(run())


@pytest.mark.parametrize("admitted", [False, True])
def test_shm_budget_cancelled_waiter_returns_its_bytes(admitted):
    async def run():
        budget = ShmByteBudget(10)
        held = await budget.acquire(8)
        waiter = asyncio.create_task(budget.acquire(8))
        behind = asyncio.create_task(budget.acquire(2))
        await asyncio.sleep(0)
        if admitted:
            held.release()  # Admits the waiter before it resumes.
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        lease = await asyncio.wait_for(behind, 1)
        held.release()
        lease.release()
        assert budget.held_bytes == 0

    asyncio.run(run())


def test_shm_budget_dropped_lease_returns_its_bytes():
    async def run():
        budget = ShmByteBudget(10)
        lease = await budget.acquire(4)
        del lease
        gc.collect()
        await asyncio.sleep(0)
        assert budget.held_bytes == 0

    asyncio.run(run())


def _mixed_request():
    big = mm_utils._SHM_MODEL_DATA_MIN_BYTES // 4
    batch = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64)
    request = _request(torch.arange(64, dtype=torch.float32).reshape(8, 8))
    request.mm_inputs.mm_items[0].hash = 1234
    request.mm_inputs.shm_model_specific_data = True
    request.mm_inputs.mm_items += [
        # A slice of a larger batch, and a non-contiguous view.
        MultimodalDataItem(
            modality=Modality.IMAGE, feature=[batch[1], torch.ones(8, 4).t()]
        ),
        MultimodalDataItem(
            modality=Modality.IMAGE, precomputed_embeddings=torch.full((4, 4), 2.0)
        ),
        MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(4),
            model_specific_data={
                "tensor": torch.arange(big, dtype=torch.float32),
                "small": torch.ones(2),
            },
        ),
    ]
    return request


def _feature_values(request):
    values = []
    for item in request.mm_inputs.mm_items:
        for value in (item.feature, item.precomputed_embeddings):
            values += value if isinstance(value, list) else [value]
        values += (item.model_specific_data or {}).values()
    return values


@pytest.mark.parametrize("full", [False, True])
def test_threaded_shm_write_matches_the_loop_write(full):
    """The writer's tensor walk must follow wrap_shm_features, and a segment
    that cannot be allocated falls back inline with no torch work off the loop."""
    expected = [
        None if value is None else value.clone()
        for value in _feature_values(_mixed_request())
    ]
    original = mm_utils.ShmPointerMMData
    compact = mm_utils._compact_inline_tensors
    compact_threads = []

    def allocate(tensor, *args, **kwargs):
        if full and tensor.untyped_storage().nbytes() > tensor.nbytes:
            raise OSError(errno.ENOSPC, "No space left on device")
        return original(tensor, *args, **kwargs)

    def compact_on(value, memo=None):
        compact_threads.append(threading.current_thread())
        return compact(value, memo)

    async def write(request, handles):
        writer = ShmFeatureWriter(budget_bytes=64 * _MiB)
        with (
            patch.object(mm_utils, "ShmPointerMMData", side_effect=allocate),
            patch.object(mm_utils, "_compact_inline_tensors", side_effect=compact_on),
        ):
            lease = await writer.write(request, pending_handles=handles)
        return writer, lease

    loop_handles, handles = [], []
    on_loop, threaded = _mixed_request(), _mixed_request()
    with patch.object(
        mm_utils.envs.SGLANG_ENABLE_UOCR_SHM_WRAP_MODEL_DATA, "get", return_value=True
    ):
        mm_utils.wrap_shm_features(on_loop, pending_handles=loop_handles)
        writer, lease = asyncio.run(write(threaded, handles))
    try:
        assert len(loop_handles) == 6
        assert len(handles) == 6 - full
        assert writer.budget.held_bytes == lease.nbytes
        assert set(compact_threads) == {threading.main_thread()}
        assert threaded.mm_inputs.mm_items[0].feature.precomputed_hash == 1234
        inline = 0
        for value, loop_value, want in zip(
            _feature_values(threaded), _feature_values(on_loop), expected
        ):
            if isinstance(value, ShmPointerMMData):
                assert isinstance(loop_value, ShmPointerMMData)
                value = pickle.loads(pickle.dumps(value)).materialize()
            elif isinstance(loop_value, ShmPointerMMData):
                # Inline, without the rest of the batch's storage.
                assert value.untyped_storage().nbytes() == value.nbytes
                inline += 1
            assert (value is None and want is None) or torch.equal(value, want)
        assert inline == full
    finally:
        for pointer in [*loop_handles, *handles]:
            pointer.close_and_unlink()
        writer.shutdown()
    lease.release()
    assert writer.budget.held_bytes == 0


@pytest.mark.parametrize("failure", ["cancel", "send"])
def test_threaded_shm_write_failure_frees_segments_and_budget(failure):
    """A started write cannot be stopped: cancellation waits for it, so its
    segment is unlinked with the rest and the request's bytes return."""

    async def run():
        manager = _manager()
        writer = manager.shm_feature_writer = ShmFeatureWriter(budget_bytes=64 * _MiB)
        request = _request([torch.ones(16), torch.ones(16)])
        original = mm_utils.ShmPointerMMData
        created = []
        started = threading.Event()
        proceed = threading.Event()

        def allocate(*args, **kwargs):
            started.set()
            assert proceed.wait(5)
            pointer = original(*args, **kwargs)
            created.append(pointer)
            return pointer

        manager._dispatch_to_scheduler = Mock(side_effect=RuntimeError("send failed"))
        if failure == "send":
            proceed.set()
        with patch.object(mm_utils, "ShmPointerMMData", side_effect=allocate):
            task = asyncio.create_task(manager._send_one_request(request))
            if failure == "cancel":
                assert await asyncio.to_thread(started.wait, 5)
                task.cancel()
                await asyncio.sleep(0.05)
                assert not task.done()
                proceed.set()
            with pytest.raises(
                asyncio.CancelledError if failure == "cancel" else RuntimeError
            ):
                await task
        try:
            assert created
            assert all(not os.path.exists(f"/dev/shm/{p.shm_name}") for p in created)
            assert writer.budget.held_bytes == 0
        finally:
            for pointer in created:
                pointer.close_and_unlink()
            writer.shutdown()

    asyncio.run(run())


def test_dispatched_shm_features_hold_the_budget_until_released():
    """A lone segment is written on the loop: on a thread, single-image
    requests were served measurably slower."""

    async def run():
        manager = _manager()
        writer = manager.shm_feature_writer = ShmFeatureWriter(budget_bytes=64 * _MiB)
        request = _request(torch.ones(256))
        manager._dispatch_to_scheduler = Mock(return_value=None)
        original = mm_utils.ShmPointerMMData
        threads = []

        def allocate(*args, **kwargs):
            threads.append(threading.current_thread())
            return original(*args, **kwargs)

        with patch.object(mm_utils, "ShmPointerMMData", side_effect=allocate):
            await manager._send_one_request(request)
        state = manager.rid_to_state[request.rid]
        try:
            assert threads == [threading.main_thread()]
            assert state.dispatched
            assert writer.budget.held_bytes == state.shm_feature_lease.nbytes == 1024
        finally:
            mm_utils.discard_shm_features(request)
            writer.shutdown()
        state.shm_feature_lease.release()
        assert writer.budget.held_bytes == 0

    asyncio.run(run())


@pytest.mark.parametrize("abort_all", [False, True])
def test_abort_wakes_shm_budget_waiter_without_writing_and_admits_peer(abort_all):
    """Aborting a request waiting on the SHM budget releases its waiter without
    writing segments and immediately admits FIFO peers queued behind it."""

    async def run():
        manager = _manager()
        manager.enable_metrics = False
        manager.pending_aborts = PendingAbortTable()
        writer = manager.shm_feature_writer = ShmFeatureWriter(budget_bytes=256)
        manager._dispatch_to_scheduler = Mock(return_value=None)
        manager.rid_to_state = {
            "aborted": SimpleNamespace(
                dispatched=False, abort_sent=False, waiting_at_pause_gate=False
            ),
            "peer": SimpleNamespace(
                dispatched=False, abort_sent=False, waiting_at_pause_gate=False
            ),
        }
        held = await writer.budget.acquire(200)
        aborted_req = _request(torch.ones(64, dtype=torch.float32), rid="aborted")
        peer_req = _request(torch.ones(14, dtype=torch.float32), rid="peer")
        created = []

        def fake_pointer(tensor, precomputed_hash=None, *, use_pwrite=False):
            ptr = SimpleNamespace(
                shm_name=f"fake_{len(created)}",
                precomputed_hash=precomputed_hash,
                close_and_unlink=Mock(),
            )
            created.append(ptr)
            return ptr

        try:
            with patch.object(mm_utils, "ShmPointerMMData", side_effect=fake_pointer):
                aborted_task = asyncio.create_task(
                    manager._send_one_request(aborted_req)
                )
                peer_task = asyncio.create_task(manager._send_one_request(peer_req))
                await asyncio.sleep(0)
                assert not aborted_task.done() and not peer_task.done()
                if abort_all:
                    # Keep the peer behind the pause gate so abort_all drops only
                    # the aborted waiter and lets the peer proceed when unblocked.
                    manager.rid_to_state["peer"].waiting_at_pause_gate = True
                    manager.abort_request(abort_all=True)
                else:
                    manager.abort_request(rid="aborted")
                await asyncio.wait_for(aborted_task, 1)
                await asyncio.wait_for(peer_task, 1)
            assert not manager.rid_to_state["aborted"].dispatched
            assert manager.rid_to_state["peer"].dispatched
            # Only the peer wrote a segment; the aborted waiter skipped /dev/shm.
            assert len(created) == 1
            assert writer.budget.held_bytes == 200 + 56
            manager.rid_to_state["peer"].shm_feature_lease.release()
        finally:
            held.release()
            writer.shutdown()
        assert writer.budget.held_bytes == 0

    asyncio.run(run())


def test_pre_aborted_request_skips_shm_budget_and_writes():
    async def run():
        manager = _manager()
        writer = manager.shm_feature_writer = ShmFeatureWriter(budget_bytes=64)
        manager.rid_to_state["request"].abort_sent = True
        held = await writer.budget.acquire(64)
        request = _request([torch.ones(16), torch.ones(16)])
        try:
            with patch.object(mm_utils, "ShmPointerMMData") as allocate:
                await asyncio.wait_for(manager._send_one_request(request), 1)
            allocate.assert_not_called()
            assert not manager.rid_to_state["request"].dispatched
            assert writer.budget.held_bytes == 64
        finally:
            held.release()
            writer.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["contiguous", "submit"])
def test_threaded_shm_write_partial_setup_failure_leaks_nothing(failure):
    """Errors during contiguous preparation or mid-loop executor submission
    must not leave running threads creating segments after cleanup."""

    async def run():
        manager = _manager()
        writer = manager.shm_feature_writer = ShmFeatureWriter(budget_bytes=64 * _MiB)
        first = torch.ones(16)
        second = torch.ones(16)
        request = _request([first, second])
        started = threading.Event()
        proceed = threading.Event()
        unlinked = []

        def fake_pointer(tensor, precomputed_hash=None, *, use_pwrite=False):
            started.set()
            assert proceed.wait(5)
            ptr = SimpleNamespace(shm_name="fake", precomputed_hash=precomputed_hash)
            ptr.close_and_unlink = lambda p=ptr: unlinked.append(p)
            return ptr

        try:
            if failure == "contiguous":
                real_contiguous = torch.Tensor.contiguous

                def fail_second(self, *args, **kwargs):
                    if self is second:
                        raise RuntimeError("contiguous failed")
                    return real_contiguous(self, *args, **kwargs)

                with (
                    patch.object(torch.Tensor, "contiguous", fail_second),
                    patch.object(writer._executor, "submit") as submit,
                    pytest.raises(RuntimeError, match="contiguous failed"),
                ):
                    await manager._send_one_request(request)
                submit.assert_not_called()
                assert writer.budget.held_bytes == 0
            else:
                real_submit = writer._executor.submit
                calls = 0

                def fail_second_submit(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        assert started.wait(5)
                        proceed.set()
                        raise RuntimeError("executor shutdown")
                    return real_submit(*args, **kwargs)

                with (
                    patch.object(
                        mm_utils, "ShmPointerMMData", side_effect=fake_pointer
                    ),
                    patch.object(
                        writer._executor, "submit", side_effect=fail_second_submit
                    ),
                    pytest.raises(RuntimeError, match="executor shutdown"),
                ):
                    await manager._send_one_request(request)
                # The first thread finished before cleanup ran, so its segment
                # was recorded in pending_handles and unlinked.
                assert len(unlinked) == 1
                assert writer.budget.held_bytes == 0
        finally:
            proceed.set()
            writer.shutdown()

    asyncio.run(run())


def test_duplicate_mm_item_wraps_once_without_leaking():
    """A duplicated MultimodalDataItem object in mm_items is mutated once by
    wrap_shm_features, so shm_feature_writes must list it only once."""
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(16))
    request = _request(None)
    request.mm_inputs = MultimodalProcessorOutput(mm_items=[item, item])
    writes = mm_utils.shm_feature_writes(request)
    assert len(writes) == 1


def test_pwrite_posix_segment_handles_scalar_bf16_and_short_write():
    """The pwrite path handles 0-dim tensors, bfloat16, requires_grad, chunked
    pwrite, and turns a zero-byte pwrite into an OSError with cleanup."""
    buffers = {}
    unlinked = []
    unregistered = []
    closed = []

    def fake_shm_open(name, flags, mode=0o600):
        fd = 100 + len(buffers)
        buffers[fd] = bytearray()
        return fd

    def fake_shm_unlink(name):
        unlinked.append(name)

    def fake_close(fd):
        closed.append(fd)

    with (
        patch.object(mm_utils.sys, "platform", "linux"),
        patch.object(mm_utils.shared_memory, "_USE_POSIX", True),
        patch.object(mm_utils.shared_memory._posixshmem, "shm_open", fake_shm_open),
        patch.object(mm_utils.shared_memory._posixshmem, "shm_unlink", fake_shm_unlink),
        patch.object(mm_utils.resource_tracker, "ensure_running"),
        patch.object(mm_utils.resource_tracker, "register"),
        patch.object(
            mm_utils.resource_tracker,
            "unregister",
            side_effect=lambda name, rtype: unregistered.append(name),
        ),
        patch.object(mm_utils.os, "close", fake_close),
    ):
        # 0-dim scalar tensor + chunked pwrite (2 bytes per call).
        def chunked_pwrite(fd, data, offset):
            chunk = bytes(data[:2])
            assert offset == len(buffers[fd])
            buffers[fd].extend(chunk)
            return len(chunk)

        with patch.object(mm_utils.os, "pwrite", chunked_pwrite):
            scalar = torch.tensor(3.5, dtype=torch.float32)
            ptr_scalar = ShmPointerMMData(scalar, use_pwrite=True)
            assert (
                bytes(buffers[100])
                == scalar.reshape(-1).view(torch.uint8).numpy().tobytes()
            )
            assert ptr_scalar.shape == ()

            bf16 = torch.tensor(
                [1.0, -2.5, 3.25], dtype=torch.bfloat16, requires_grad=True
            )
            ShmPointerMMData(bf16, use_pwrite=True)
            assert (
                bytes(buffers[101]) == bf16.detach().view(torch.uint8).numpy().tobytes()
            )

        # Zero-byte pwrite must fail instead of looping forever, and unlink.
        with (
            patch.object(mm_utils.os, "pwrite", return_value=0),
            pytest.raises(OSError) as err,
        ):
            ShmPointerMMData(torch.ones(4), use_pwrite=True)
        assert err.value.errno == errno.EIO
        assert len(unlinked) == 1
        assert unregistered == unlinked
        assert closed == [100, 101, 102]


def test_init_shm_feature_writer_skips_inactive_transport():
    manager = _manager()
    manager.mm_processor = object()
    for skip_tokenizer_init, transport in (
        (True, "cuda_ipc"),
        (False, "default"),
    ):
        with (
            patch.object(
                tokenizer_manager,
                "get_serving",
                return_value=SimpleNamespace(
                    skip_tokenizer_init=skip_tokenizer_init, tokenizer_worker_num=1
                ),
            ),
            patch.object(
                tokenizer_manager,
                "get_mm",
                return_value=SimpleNamespace(mm_feature_shm_budget_mb=256),
            ),
            patch.object(
                tokenizer_manager,
                "determine_tensor_transport_mode",
                return_value=transport,
            ),
        ):
            manager.init_shm_feature_writer()
            assert manager.shm_feature_writer is None


def test_rust_server_parity_classifies_mm_feature_shm_budget_mb():
    reads = rust_parity.frontend_reads(rust_parity.PYTHON_FRONTEND_SOURCES, ())
    assert "mm_feature_shm_budget_mb" in reads
    assert "mm_feature_shm_budget_mb" in rust_parity.RUST_SERVER_IGNORED_BY_DESIGN


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
