import asyncio
import errno
import gc
import inspect
import os
import pickle
import resource
import sys
import threading
import weakref
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import fastapi
import msgspec
import pytest
import torch
import zmq
import zmq.asyncio

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers import (
    io_struct,
    mm_utils,
    multi_tokenizer_mixin,
    tokenizer_manager,
)
from sglang.srt.managers.io_struct import (
    BatchStrOutput,
    BlockReqInput,
    BlockReqType,
    EmbeddingReqInput,
    GenerateReqInput,
    RequestOutputStats,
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
from sglang.srt.managers.scheduler_input_blocker import SchedulerInputBlocker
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
from sglang.srt.observability.req_time_stats import (
    APIServerReqTimeStats,
    RequestStage,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel


@pytest.fixture(autouse=True)
def _shm_transport():
    with get_context().override_server_args(nnodes=1, skip_tokenizer_init=True):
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
                request.encode_ipc_fields()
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
        request.encode_ipc_fields()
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
            request.encode_ipc_fields()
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


def _configure_tokenizer_manager_for_mm_tokenize(manager, pool, process_mm_data_async):
    manager.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Qwen3VLForConditionalGeneration"]),
        is_multimodal=True,
        is_multimodal_gen=False,
        is_embedding_gemma=False,
        joint_head_config=None,
        pointer_head=None,
        context_len=16,
    )
    manager.is_generation = True
    manager.is_single_token_read = False
    manager.skip_tokenizer_init = False
    manager.max_req_input_len = 8
    manager.max_req_len = 16
    manager.num_reserved_tokens = 0
    manager.allow_auto_truncate = False
    manager.validate_total_tokens = True
    manager.mm_needs_remote_encoder = False
    manager.mm_receiver = None
    manager.enable_metrics = False
    manager._pd_decode_metadata_only_mm_inputs = False
    manager.async_dynamic_batch_tokenizer = None
    manager.enable_tokenizer_batch_encode = False
    manager.tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: [1, 2],
    )
    manager.mm_processor = SimpleNamespace(
        cudaipc_mmfeature_pool=pool,
        prefer_tokenized_input=False,
        generates_input_ids_from_raw_prompt=True,
        process_mm_data_async=process_mm_data_async,
        finalize_cache_identities=lambda mm_inputs: None,
        hash_executor=SimpleNamespace(set_pad_values=AsyncMock()),
    )
    manager._validate_mm_limits = lambda obj: None
    manager._normalize_mm_content_hashes = lambda obj: None
    manager._create_tokenized_object = lambda obj, *args: _request(
        args[3].mm_items[0].feature if args[3] is not None else None, rid=obj.rid
    )
    return manager


def test_tokenize_one_request_validation_failure_cancels_cuda_ipc_leases(
    _cuda_ipc_pool,
):
    pool = _cuda_ipc_pool
    source = torch.arange(16, dtype=torch.float32)

    async def process_overlong(**kwargs):
        proxy = _publish_cuda_ipc_proxy(pool, source)
        return MultimodalProcessorOutput(
            input_ids=[1] * 20,
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)],
        )

    manager = _configure_tokenizer_manager_for_mm_tokenize(
        _manager(), pool, process_overlong
    )

    async def run():
        with (
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(
                    language_only=False,
                    language_model_only=False,
                    disaggregation_mode="null",
                    disaggregation_transfer_backend="mooncake",
                    enable_pd_role_switch=False,
                ),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
                ),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=False),
            ),
        ):
            for idx in range(6):
                req = GenerateReqInput(
                    text="describe <image>",
                    image_data=[f"img-{idx}"],
                    rid=f"overlong-{idx}",
                    sampling_params={"max_new_tokens": 1},
                )
                with pytest.raises(
                    ValueError, match="too long after expanding multimodal tokens"
                ):
                    await manager._tokenize_one_request(req)
                pool._pool._recycle_ready_leases_locked()
                assert pool.active_lease_count == 0

    asyncio.run(run())


def test_batch_tokenize_failure_cancels_prior_cuda_ipc_leases(_cuda_ipc_pool):
    from sglang.srt.managers.req_types import get_request_return_hidden_states_mode

    pool = _cuda_ipc_pool
    source = torch.arange(16, dtype=torch.float32)
    call_count = 0

    async def process_mixed(**kwargs):
        nonlocal call_count
        call_count += 1
        proxy = _publish_cuda_ipc_proxy(pool, source + call_count)
        length = 4 if call_count == 1 else 20
        return MultimodalProcessorOutput(
            input_ids=[1] * length,
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)],
        )

    manager = _configure_tokenizer_manager_for_mm_tokenize(
        _manager(), pool, process_mixed
    )
    batch_reqs = [
        GenerateReqInput(
            input_ids=[1, 2],
            image_data=["img-ok"],
            rid="ok-0",
            sampling_params={"max_new_tokens": 1},
        ),
        GenerateReqInput(
            input_ids=[1, 2],
            image_data=["img-too-long"],
            rid="bad-1",
            sampling_params={"max_new_tokens": 1},
        ),
    ]

    async def run():
        with (
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(
                    language_only=False,
                    language_model_only=False,
                    disaggregation_mode="null",
                    disaggregation_transfer_backend="mooncake",
                    enable_pd_role_switch=False,
                ),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
                ),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=False),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_server_return_hidden_states_mode",
                return_value=get_request_return_hidden_states_mode(False),
            ),
        ):
            with pytest.raises(
                ValueError, match="too long after expanding multimodal tokens"
            ):
                await manager._tokenize_batch_requests(batch_reqs)
            pool._pool._recycle_ready_leases_locked()
            assert pool.active_lease_count == 0

    asyncio.run(run())


def test_concurrent_batch_tokenize_cancellation_cancels_completed_cuda_ipc_leases(
    _cuda_ipc_pool,
):
    from sglang.srt.managers.req_types import get_request_return_hidden_states_mode

    pool = _cuda_ipc_pool
    source = torch.arange(16, dtype=torch.float32)

    async def run():
        first_done = asyncio.Event()
        second_started = asyncio.Event()
        second_gate = asyncio.Event()

        async def process_mm(*, request_obj, **kwargs):
            if request_obj.rid.startswith("fast-"):
                proxy = _publish_cuda_ipc_proxy(pool, source)
                first_done.set()
                return MultimodalProcessorOutput(
                    input_ids=[1, 2, 3],
                    mm_items=[
                        MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)
                    ],
                )
            second_started.set()
            await second_gate.wait()
            proxy = _publish_cuda_ipc_proxy(pool, source + 1)
            return MultimodalProcessorOutput(
                input_ids=[1, 2, 3],
                mm_items=[MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)],
            )

        manager = _configure_tokenizer_manager_for_mm_tokenize(
            _manager(), pool, process_mm
        )

        with (
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(
                    language_only=False,
                    language_model_only=False,
                    disaggregation_mode="null",
                    disaggregation_transfer_backend="mooncake",
                    enable_pd_role_switch=False,
                ),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
                ),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=False),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_server_return_hidden_states_mode",
                return_value=get_request_return_hidden_states_mode(False),
            ),
        ):
            for idx in range(4):
                first_done.clear()
                second_started.clear()
                batch_reqs = [
                    GenerateReqInput(
                        input_ids=[1, 2],
                        image_data=[f"img-fast-{idx}"],
                        rid=f"fast-{idx}",
                        sampling_params={"max_new_tokens": 1, "n": 2},
                    ),
                    GenerateReqInput(
                        input_ids=[1, 2],
                        image_data=[f"img-slow-{idx}"],
                        rid=f"slow-{idx}",
                        sampling_params={"max_new_tokens": 1, "n": 2},
                    ),
                ]
                parent = asyncio.create_task(
                    manager._tokenize_batch_requests_concurrent(batch_reqs)
                )
                await asyncio.wait_for(first_done.wait(), timeout=5)
                await asyncio.wait_for(second_started.wait(), timeout=5)
                # Let the first child task finish and return its IPC proxy.
                await asyncio.sleep(0)
                assert pool.active_lease_count == 1

                parent.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await parent

                pool._pool._recycle_ready_leases_locked()
                assert pool.active_lease_count == 0

    asyncio.run(run())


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
            received.decode_ipc_fields()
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
                        request.decode_ipc_fields()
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
            with patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc):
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


def _router(receive_from_worker, send_to_scheduler):
    router = MultiTokenizerRouter.__new__(MultiTokenizerRouter)
    router.receive_from_worker = receive_from_worker
    router.send_to_scheduler = send_to_scheduler
    router.pending_aborts = PendingAbortTable()
    router.pushed_to_ranks = PushedToRanks(num_dp_ranks=1)
    return router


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
        router = _router(receiver, scheduler_sender)
        try:
            pointer = ShmPointerMMData(torch.ones(16))
            handles.append(pointer)
            requests[0].mm_inputs.mm_items[0].model_specific_data["tensor"] = pointer
            with patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc):
                for request in requests:
                    mm_utils.wrap_shm_features(request, pending_handles=handles)
                    request.encode_ipc_fields()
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


def _async_test(fn):
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    wrapper.__name__ = fn.__name__
    wrapper.__qualname__ = fn.__qualname__
    wrapper.__doc__ = fn.__doc__
    wrapper.__signature__ = inspect.signature(fn)
    return wrapper


def _fake_shm_pointer_factory(created: list, *, on_create=None):
    def fake_pointer(tensor, precomputed_hash=None, *, use_pwrite=False):
        if on_create is not None:
            on_create()
        ptr = SimpleNamespace(
            shm_name=f"fake_{len(created)}",
            precomputed_hash=precomputed_hash,
            nbytes=tensor.numel() * tensor.element_size(),
            use_pwrite=use_pwrite,
            thread=threading.current_thread(),
            unlinked=False,
        )
        ptr.close_and_unlink = lambda p=ptr: setattr(p, "unlinked", True)
        created.append(ptr)
        return ptr

    return fake_pointer


@contextmanager
def _tm_runtime_context(
    *, max_queued_requests=None, tokenizer_worker_num: int = 1, priority: bool = False
):
    overrides = {
        "get_serving": SimpleNamespace(
            skip_tokenizer_init=True,
            tokenizer_worker_num=tokenizer_worker_num,
            enable_strict_thinking=False,
            enable_tokenizer_batch_encode=False,
            batch_notify_size=1,
        ),
        "get_disagg": SimpleNamespace(
            language_only=False, disaggregation_transfer_backend="fake"
        ),
        "get_schedule": SimpleNamespace(
            max_queued_requests=max_queued_requests,
            enable_priority_scheduling=priority,
            schedule_low_priority_values_first=priority,
        ),
        "get_spec": SimpleNamespace(speculative_algorithm=None),
        "get_parallel": SimpleNamespace(attn_dp_enabled=False),
    }
    with ExitStack() as stack:
        for attr, val in overrides.items():
            stack.enter_context(patch.object(tokenizer_manager, attr, return_value=val))
        yield


def _full_manager(budget_bytes: int | None = None, *, feature_bytes: int = 64):
    manager = _manager()
    shrink_ready = asyncio.Event()
    shrink_ready.set()
    no = Mock(return_value=False)
    manager.__dict__.update(
        dict.fromkeys(
            ("enable_metrics", "enable_trace", "enable_lora", "_is_pause"), False
        ),
        rid_to_state={},
        pending_aborts=PendingAbortTable(),
        is_generation=True,
        is_pause_cond=asyncio.Condition(),
        _elastic_shrink_pause_event=shrink_ready,
        _elastic_shrink_retiring=set(),
        elastic_worker_count=1,
        model_update_lock=SimpleNamespace(reader_lock=nullcontext()),
        request_logger=SimpleNamespace(
            log_received_request=Mock(),
            log_finished_request=Mock(),
            logs_field_on_finish=no,
        ),
        request_metrics_exporter_manager=SimpleNamespace(exporter_enabled=no),
        dump_requests_folder="",
        crash_dump_folder="",
        incremental_streaming_output=True,
        tokenizer=None,
        auto_create_handle_loop=Mock(),
        _validate_and_resolve_lora=AsyncMock(),
        config_value=Mock(return_value="v0"),
        shm_feature_writer=(
            ShmFeatureWriter(budget_bytes=budget_bytes)
            if budget_bytes is not None
            else None
        ),
    )

    async def default_tokenize(sub):
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(feature_bytes, dtype=torch.uint8),
        )
        return TokenizedGenerateReqInput(
            rid=sub.rid,
            input_text="",
            input_ids=array("q", [1]),
            input_embeds=None,
            mm_inputs=MultimodalProcessorOutput(mm_items=[item]),
            token_type_ids=None,
            sampling_params=SamplingParams(
                max_new_tokens=2, custom_params=sub.sampling_params.get("custom_params")
            ),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=sub.stream,
            time_stats=APIServerReqTimeStats(),
        )

    manager._tokenize_one_request = default_tokenize
    return manager


@contextmanager
def _writer_ctx(
    budget_bytes: int = 64 * _MiB,
    *,
    full: bool = False,
    feature_bytes: int = 64,
    fake_shm: bool | None = None,
    on_create=None,
    **runtime_kw,
):
    created = []
    if full:
        manager = _full_manager(budget_bytes, feature_bytes=feature_bytes)
        if fake_shm is None:
            fake_shm = True
    else:
        manager = _manager()
        manager.shm_feature_writer = ShmFeatureWriter(budget_bytes=budget_bytes)
    with ExitStack() as stack:
        stack.callback(manager.shm_feature_writer.shutdown)
        if full:
            stack.enter_context(_tm_runtime_context(**runtime_kw))
        if fake_shm:
            stack.enter_context(
                patch.object(
                    mm_utils,
                    "ShmPointerMMData",
                    side_effect=_fake_shm_pointer_factory(created, on_create=on_create),
                )
            )
        yield manager, manager.shm_feature_writer, created


def _spawn_gen(manager, rid: str, text: str = "p", **kw):
    sp = kw.pop("sampling_params", {})
    req = GenerateReqInput(text=text, rid=rid, sampling_params=sp, **kw)
    return asyncio.create_task(manager.generate_request(req).__anext__())


def _gate_tokenize(manager, wait_rid: str, event: asyncio.Event):
    orig = manager._tokenize_one_request

    async def gated(sub):
        if sub.rid == wait_rid:
            await event.wait()
        return await orig(sub)

    manager._tokenize_one_request = gated


def _fail_second_submit(executor, error_msg: str, before_raise=None):
    real_submit, calls = executor.submit, 0

    def wrapped(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            if before_raise is not None:
                before_raise(fn, args, kwargs)
            raise RuntimeError(error_msg)
        return real_submit(fn, *args, **kwargs)

    return patch.object(executor, "submit", side_effect=wrapped)


async def _wait_until(pred, steps: int = 50, delay: float = 0.01):
    for _ in range(steps):
        if pred():
            return
        await asyncio.sleep(delay)


def _deliver_batch_output(
    manager: TokenizerManager, rid: str, text: str, finished: bool
):
    stats = RequestOutputStats(
        prompt_tokens=1,
        cached_tokens=0,
        cached_tokens_details=None,
        retraction_count=0,
        image_tokens=0,
        audio_tokens=0,
        video_tokens=0,
        time_stats=None,
    )
    overrides = {
        "rids": [rid],
        "finished_reasons": [{"type": "stop"} if finished else None],
        "output_strs": [text],
        "output_ids_flat": array("q", [1]),
        "output_ids_offsets": array("q", [0, 1]),
        "request_stats": [stats],
        "completion_tokens": [1],
        "spec_verify_ct": [0],
        "spec_accepted_tokens": [0],
        "queue_time": [0],
        "output_token_sampling_mask": None,
    }
    kwargs = {
        f.name: overrides.get(f.name, [[]])
        for f in msgspec.structs.fields(BatchStrOutput)
        if f.name in overrides
        or (f.default is msgspec.NODEFAULT and f.default_factory is msgspec.NODEFAULT)
    }
    return manager._handle_batch_output(BatchStrOutput(**kwargs))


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
    cfg = dict(requested_mb=requested_mb, tokenizer_worker_num=workers)
    with patch.object(shm_writer.os, "statvfs", statvfs):
        assert resolve_shm_budget_bytes(**cfg) == expected
        assert (ShmFeatureWriter.from_config(**cfg) is None) == (expected is None)


@_async_test
async def test_shm_budget_admits_in_arrival_order():
    budget = ShmByteBudget(10)
    first = await budget.acquire(6)
    second = asyncio.create_task(budget.acquire(6))
    # Fits now, but must not pass the request queued before it.
    third = asyncio.create_task(budget.acquire(1))
    await asyncio.sleep(0)
    assert not second.done() and not third.done()
    first.release()
    first.release()
    leases = [await asyncio.wait_for(t, 1) for t in (second, third)]
    assert budget.held_bytes == 7
    for lease in leases:
        lease.release()
    assert budget.held_bytes == 0


@_async_test
async def test_shm_budget_runs_an_oversize_request_alone():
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


@pytest.mark.parametrize("admitted", [False, True])
@_async_test
async def test_shm_budget_cancelled_waiter_returns_its_bytes(admitted):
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


@_async_test
async def test_shm_budget_dropped_lease_returns_its_bytes():
    budget = ShmByteBudget(10)
    lease = await budget.acquire(4)
    del lease
    gc.collect()
    await asyncio.sleep(0)
    assert budget.held_bytes == 0


def _mixed_request():
    big = mm_utils._SHM_MODEL_DATA_MIN_BYTES // 4
    batch = torch.arange(3 * 64, dtype=torch.float32).reshape(3, 64)
    req = _request(torch.arange(64, dtype=torch.float32).reshape(8, 8))
    req.mm_inputs.mm_items[0].hash = 1234
    req.mm_inputs.shm_model_specific_data = True
    img = lambda **kw: MultimodalDataItem(modality=Modality.IMAGE, **kw)
    req.mm_inputs.mm_items += [
        img(feature=[batch[1], torch.ones(8, 4).t()]),
        img(precomputed_embeddings=torch.full((4, 4), 2.0)),
        img(
            feature=torch.zeros(4),
            model_specific_data={
                "tensor": torch.arange(big, dtype=torch.float32),
                "small": torch.ones(2),
            },
        ),
    ]
    return req


def _feature_values(request):
    values = []
    for item in request.mm_inputs.mm_items:
        for val in (item.feature, item.precomputed_embeddings):
            values += val if isinstance(val, list) else [val]
        values += (item.model_specific_data or {}).values()
    return values


def test_repeated_item_inline_fallback_preserves_next_shm_pointer():
    request = _request(torch.arange(8)[:2])
    first = request.mm_inputs.mm_items[0]
    second = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(3))
    request.mm_inputs.mm_items.extend([first, second])
    pointer = object()

    with patch.object(mm_utils, "_uses_shm_transport", return_value=True):
        assert len(mm_utils.shm_feature_writes(request)) == 2
        mm_utils.wrap_shm_features(request, written=iter([None, pointer]))

    assert torch.equal(first.feature, torch.arange(2))
    assert first.feature.untyped_storage().nbytes() == first.feature.nbytes
    assert second.feature is pointer


@pytest.mark.parametrize("full", [False, True])
def test_threaded_shm_write_matches_the_loop_write(full):
    """Writer matches wrap_shm_features; ENOSPC falls back inline on main thread."""
    expected = [
        None if v is None else v.clone() for v in _feature_values(_mixed_request())
    ]
    orig, compact, compact_threads = (
        mm_utils.ShmPointerMMData,
        mm_utils._compact_inline_tensors,
        [],
    )

    def allocate(tensor, *args, **kwargs):
        if full and tensor.untyped_storage().nbytes() > tensor.nbytes:
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig(tensor, *args, **kwargs)

    def compact_on(value, memo=None):
        compact_threads.append(threading.current_thread())
        return compact(value, memo)

    loop_handles, handles = [], []
    on_loop, threaded = _mixed_request(), _mixed_request()
    with _writer_ctx() as (_, writer, _):
        try:
            mm_utils.wrap_shm_features(on_loop, pending_handles=loop_handles)
            with patch.multiple(
                mm_utils,
                ShmPointerMMData=allocate,
                _compact_inline_tensors=compact_on,
            ):
                lease = asyncio.run(writer.write(threaded, pending_handles=handles))
            assert len(loop_handles) == 6 and len(handles) == 6 - full
            assert writer.budget.held_bytes == lease.nbytes
            assert set(compact_threads) == {threading.main_thread()}
            assert threaded.mm_inputs.mm_items[0].feature.precomputed_hash == 1234
            inline = 0
            for val, loop_val, want in zip(
                _feature_values(threaded), _feature_values(on_loop), expected
            ):
                if isinstance(val, ShmPointerMMData):
                    assert isinstance(loop_val, ShmPointerMMData)
                    val = pickle.loads(pickle.dumps(val)).materialize()
                elif isinstance(loop_val, ShmPointerMMData):
                    assert val.untyped_storage().nbytes() == val.nbytes
                    inline += 1
                assert (val is None and want is None) or torch.equal(val, want)
            assert inline == full
            lease.release()
            assert writer.budget.held_bytes == 0
        finally:
            for p in [*loop_handles, *handles]:
                p.close_and_unlink()


@pytest.mark.parametrize("failure", ["cancel", "send"])
@_async_test
async def test_threaded_shm_write_failure_frees_segments_and_budget(failure):
    """Cancellation waits for in-flight writes so segments unlink and budget returns."""
    with _writer_ctx() as (manager, writer, _):
        req = _request([torch.ones(16) for _ in range(5)])  # >= 5 -> async off-loop
        orig, created = mm_utils.ShmPointerMMData, []
        started, proceed = threading.Event(), threading.Event()
        if failure == "send":
            proceed.set()

        def allocate(*a, **kw):
            started.set()
            assert proceed.wait(5)
            created.append(ptr := orig(*a, **kw))
            return ptr

        manager._dispatch_to_scheduler = Mock(side_effect=RuntimeError("send failed"))
        try:
            with patch.object(mm_utils, "ShmPointerMMData", side_effect=allocate):
                task = asyncio.create_task(manager._send_one_request(req))
                if failure == "cancel":
                    assert await asyncio.to_thread(started.wait, 5)
                    task.cancel()
                    await asyncio.sleep(0.05)
                    assert not task.done()
                    proceed.set()
                err = asyncio.CancelledError if failure == "cancel" else RuntimeError
                with pytest.raises(err):
                    await task
            assert created and writer.budget.held_bytes == 0
            assert all(not os.path.exists(f"/dev/shm/{p.shm_name}") for p in created)
        finally:
            proceed.set()
            for p in created:
                p.close_and_unlink()


@_async_test
async def test_dispatched_shm_features_hold_the_budget_until_released():
    """A lone segment writes on the event loop and holds budget until released."""
    with _writer_ctx() as (manager, writer, _):
        req = _request(torch.ones(256))
        manager._dispatch_to_scheduler = Mock(return_value=None)
        orig, threads = mm_utils.ShmPointerMMData, []
        try:
            with patch.object(
                mm_utils,
                "ShmPointerMMData",
                side_effect=lambda *a, **kw: (
                    threads.append(threading.current_thread()),
                    orig(*a, **kw),
                )[1],
            ):
                await manager._send_one_request(req)
            state = manager.rid_to_state[req.rid]
            assert threads == [threading.main_thread()] and state.dispatched
            assert writer.budget.held_bytes == state.shm_feature_lease.nbytes == 1024
            state.shm_feature_lease.release()
            assert writer.budget.held_bytes == 0
        finally:
            mm_utils.discard_shm_features(req)


@pytest.mark.parametrize("abort_all", [False, True])
@_async_test
async def test_abort_wakes_shm_budget_waiter_without_writing_and_admits_peer(abort_all):
    """Aborting a budget waiter skips /dev/shm and immediately admits FIFO peers."""
    with _writer_ctx(256, fake_shm=True) as (manager, writer, created):
        manager.enable_metrics, manager.pending_aborts = False, PendingAbortTable()
        manager._dispatch_to_scheduler = Mock(return_value=None)
        manager.rid_to_state = {
            r: SimpleNamespace(
                dispatched=False, abort_sent=False, waiting_at_pause_gate=False
            )
            for r in ("aborted", "peer")
        }
        held = await writer.budget.acquire(200)
        send = lambda n, rid: asyncio.create_task(
            manager._send_one_request(
                _request(torch.ones(n, dtype=torch.float32), rid=rid)
            )
        )
        try:
            t_aborted, t_peer = send(64, "aborted"), send(14, "peer")
            await asyncio.sleep(0)
            assert not t_aborted.done() and not t_peer.done()
            if abort_all:
                manager.rid_to_state["peer"].waiting_at_pause_gate = True
                manager.abort_request(abort_all=True)
            else:
                manager.abort_request(rid="aborted")
            await asyncio.wait_for(asyncio.gather(t_aborted, t_peer), 1)
            assert not manager.rid_to_state["aborted"].dispatched
            assert manager.rid_to_state["peer"].dispatched and len(created) == 1
            assert writer.budget.held_bytes == 256
            manager.rid_to_state["peer"].shm_feature_lease.release()
        finally:
            held.release()
        assert writer.budget.held_bytes == 0


@_async_test
async def test_pre_aborted_request_skips_shm_budget_and_writes():
    with _writer_ctx(64) as (manager, writer, _):
        manager.rid_to_state["request"].abort_sent = True
        held = await writer.budget.acquire(64)
        try:
            with patch.object(mm_utils, "ShmPointerMMData") as allocate:
                await asyncio.wait_for(
                    manager._send_one_request(
                        _request([torch.ones(16), torch.ones(16)])
                    ),
                    1,
                )
            allocate.assert_not_called()
            assert not manager.rid_to_state["request"].dispatched
            assert writer.budget.held_bytes == 64
        finally:
            held.release()


@pytest.mark.parametrize("failure", ["contiguous", "submit"])
@_async_test
async def test_threaded_shm_write_partial_setup_failure_leaks_nothing(failure):
    """Contiguous or mid-loop submit failures clean up segments and return budget."""
    started, proceed = threading.Event(), threading.Event()

    def on_create():
        started.set()
        assert proceed.wait(5)

    with _writer_ctx(fake_shm=(failure == "submit"), on_create=on_create) as (
        manager,
        writer,
        created,
    ):
        first, second = torch.ones(16), torch.ones(16)
        req = _request([first, second])
        try:
            if failure == "contiguous":
                real_contig = torch.Tensor.contiguous

                def fail_second(self, *a, **kw):
                    if self is second:
                        raise RuntimeError("contiguous failed")
                    return real_contig(self, *a, **kw)

                with (
                    patch.object(torch.Tensor, "contiguous", fail_second),
                    patch.object(writer._executor, "submit") as submit,
                    pytest.raises(RuntimeError, match="contiguous failed"),
                ):
                    await manager._send_one_request(req)
                submit.assert_not_called()
            else:

                def wait_and_unblock(*_):
                    assert started.wait(5)
                    proceed.set()

                with (
                    _fail_second_submit(
                        writer._executor, "executor shutdown", wait_and_unblock
                    ),
                    pytest.raises(RuntimeError, match="executor shutdown"),
                ):
                    await manager._send_one_request(req)
                assert len(created) == 1 and created[0].unlinked
            assert writer.budget.held_bytes == 0
        finally:
            proceed.set()


def test_duplicate_mm_item_wraps_once_without_leaking():
    """A duplicated MultimodalDataItem in mm_items yields a single SHM write."""
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(16))
    req = _request(None)
    req.mm_inputs = MultimodalProcessorOutput(mm_items=[item, item])
    assert len(mm_utils.shm_feature_writes(req)) == 1


def test_pwrite_posix_segment_handles_scalar_bf16_and_short_write():
    """The pwrite path handles 0-dim, bf16+grad, chunked pwrite, and 0-byte EIO."""
    buffers, unlinked, unregistered, closed = {}, [], [], []

    def fake_shm_open(name, flags, mode=0o600):
        fd = 100 + len(buffers)
        buffers[fd] = bytearray()
        return fd

    def chunked_pwrite(fd, data, offset):
        chunk = bytes(data[:2])
        assert offset == len(buffers[fd])
        buffers[fd].extend(chunk)
        return len(chunk)

    with (
        patch.object(mm_utils.sys, "platform", "linux"),
        patch.object(mm_utils.shared_memory, "_USE_POSIX", True),
        patch.multiple(
            mm_utils.shared_memory._posixshmem,
            shm_open=fake_shm_open,
            shm_unlink=unlinked.append,
        ),
        patch.multiple(
            mm_utils.resource_tracker,
            ensure_running=Mock(),
            register=Mock(),
            unregister=lambda name, _rtype: unregistered.append(name),
        ),
        patch.object(mm_utils.os, "close", closed.append),
    ):
        with patch.object(mm_utils.os, "pwrite", chunked_pwrite):
            scalar = torch.tensor(3.5, dtype=torch.float32)
            assert ShmPointerMMData(scalar, use_pwrite=True).shape == ()
            assert (
                bytes(buffers[100])
                == scalar.reshape(-1).view(torch.uint8).numpy().tobytes()
            )
            bf16 = torch.tensor(
                [1.0, -2.5, 3.25], dtype=torch.bfloat16, requires_grad=True
            )
            ShmPointerMMData(bf16, use_pwrite=True)
            assert (
                bytes(buffers[101]) == bf16.detach().view(torch.uint8).numpy().tobytes()
            )

        with (
            patch.object(mm_utils.os, "pwrite", return_value=0),
            pytest.raises(OSError) as err,
        ):
            ShmPointerMMData(torch.ones(4), use_pwrite=True)
        assert err.value.errno == errno.EIO and len(unlinked) == 1
        assert unregistered == unlinked and closed == [100, 101, 102]


def test_init_shm_feature_writer_skips_inactive_transport():
    manager = _manager()
    manager.init_shm_feature_writer()
    assert manager.shm_feature_writer is None
    manager.mm_processor = object()
    with get_context().override_server_args(nnodes=2, skip_tokenizer_init=False):
        manager.init_shm_feature_writer()
        assert manager.shm_feature_writer is None


@pytest.mark.parametrize("generate", [True, False])
@_async_test
async def test_skip_tokenizer_shm_round_trip_follows_topology(generate):
    """The writer and receiver must agree after every topology change."""
    manager = _full_manager()
    manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=None)
    source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    for nnodes in (1, 2, 1):
        with (
            get_context().override_server_args(
                nnodes=nnodes,
                skip_tokenizer_init=True,
                mm_feature_shm_budget_mb=1,
                _model_config=SimpleNamespace(is_multimodal=True),
            ),
            ExitStack() as cleanup,
        ):
            manager.init_shm_feature_writer()
            writer = manager.shm_feature_writer
            if writer is not None:
                cleanup.callback(writer.shutdown)
            assert (writer is not None) == (nnodes == 1)
            if generate:
                req = await manager._tokenize_one_request(
                    GenerateReqInput(rid="request", input_ids=[1], sampling_params={})
                )
                req.mm_inputs.mm_items[0].feature = source
            else:
                req = _request(source)
            cleanup.callback(mm_utils.discard_shm_features, req)
            wire = []
            manager.send_to_scheduler = SimpleNamespace(
                send=lambda data, flags: wire.append(data)
            )
            request_type = GenerateReqInput if generate else EmbeddingReqInput
            manager._init_req_state(request_type(rid=req.rid, input_ids=[1]))
            state = manager.rid_to_state[req.rid]
            cleanup.callback(state.release_shm_feature_lease)
            await manager._send_one_request(req)
            received = io_struct.msgpack_decode(wire[0])
            received.decode_ipc_fields()
            feature = received.mm_inputs.mm_items[0].feature
            if nnodes == 1:
                assert isinstance(feature, ShmPointerMMData)
                assert writer.budget.held_bytes == source.nbytes
            else:
                assert isinstance(feature, torch.Tensor)
            mm_utils.unwrap_shm_features(received)
            assert torch.equal(received.mm_inputs.mm_items[0].feature, source)
            manager._handle_abort_req(io_struct.AbortReq(rid=req.rid))
            assert not manager.rid_to_state
            if writer is not None:
                assert writer.budget.held_bytes == 0


@pytest.mark.parametrize("failure", ["encode", "cancel"])
@_async_test
async def test_skip_tokenizer_failed_dispatch_releases_shm_and_rid(failure):
    """An unsent request must return its segment, admission bytes and RID."""
    with (
        _writer_ctx(64, full=True, fake_shm=False) as (manager, writer, _),
        patch.object(io_struct, "_USE_PICKLE_IPC", False),
    ):
        pointers = []
        encode = TokenizedGenerateReqInput.encode_ipc_fields

        def encode_request(req):
            pointers.append(req.mm_inputs.mm_items[0].feature)
            if failure == "encode":
                raise TypeError("encode failed")
            encode(req)

        pending = asyncio.get_running_loop().create_future()
        manager._dispatch_to_scheduler = lambda _: pending
        with patch.object(
            TokenizedGenerateReqInput, "encode_ipc_fields", encode_request
        ):
            task = _spawn_gen(manager, "failed", text=None, input_ids=[1])
            if failure == "encode":
                with pytest.raises(TypeError, match="encode failed"):
                    await task
            else:
                await _wait_until(lambda: pointers)
                assert writer.budget.held_bytes == 64
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        assert not manager.rid_to_state and writer.budget.held_bytes == 0
        assert len(pointers) == 1
        assert not os.path.exists(f"/dev/shm/{pointers[0].shm_name}")


@_async_test
async def test_dp_rejection_releases_shm_and_routes_abort_to_owner():
    """Only the owning worker can retire the rejected RID and release its lease."""
    from sglang.srt.managers.data_parallel_controller import DataParallelController

    with (
        _writer_ctx(64, full=True, fake_shm=False, tokenizer_worker_num=2) as (
            manager,
            writer,
            _,
        ),
        patch.object(io_struct, "_USE_PICKLE_IPC", False),
    ):
        manager.tokenizer_ipc_name = "owner"
        requests, aborts = [], []
        manager.send_to_scheduler = SimpleNamespace(
            send=lambda data, flags: requests.append(io_struct.msgpack_decode(data))
        )
        controller = SimpleNamespace(
            send_to_tokenizer=SimpleNamespace(
                send=lambda data, flags: aborts.append(io_struct.msgpack_decode(data))
            )
        )
        task = _spawn_gen(manager, "rejected", text=None, input_ids=[1])
        await _wait_until(lambda: requests)
        req = requests[0]
        pointer = req.mm_inputs.mm_items[0].feature
        try:
            assert writer.budget.held_bytes == 64
            DataParallelController._abort_undispatchable(controller, req, "no worker")
            assert not os.path.exists(f"/dev/shm/{pointer.shm_name}")
            assert aborts[0].http_worker_ipc == "owner"
            manager._handle_abort_req(aborts[0])
            result = await asyncio.wait_for(task, 2)
            assert result["meta_info"]["finish_reason"]["type"] == "abort"
            assert not manager.rid_to_state and writer.budget.held_bytes == 0
        finally:
            pointer.close_and_unlink()


@pytest.mark.parametrize("request_type", [GenerateReqInput, EmbeddingReqInput])
@pytest.mark.parametrize("batch_encode", [False, True])
def test_multimodal_batch_uses_per_request_dispatch(request_type, batch_encode):
    """One image must route the whole batch through per-request SHM admission."""
    manager = _manager()
    manager.is_generation = request_type is GenerateReqInput
    with get_context().override_server_args(
        enable_tokenizer_batch_encode=batch_encode, skip_tokenizer_init=not batch_encode
    ):
        inputs = {"text": ["a", "b"]} if batch_encode else {"input_ids": [[1], [2]]}
        batch = request_type(**inputs)
        batch.normalize_batch_and_arguments()
        assert manager._should_use_batch_tokenization(2, batch)
        multimodal = request_type(**inputs, image_data=[[], ["image"]])
        multimodal.normalize_batch_and_arguments()
        assert not manager._should_use_batch_tokenization(2, multimodal)


@pytest.mark.parametrize("count", [1, 5])
@_async_test
async def test_shm_writer_preserves_empty_features(count):
    """Empty tensors must stay inline without shifting the following SHM handles."""
    source = [torch.empty(0, 3), *[torch.tensor([i]) for i in range(count)]]
    req = _request(list(source))
    with _writer_ctx() as (_, writer, _), ExitStack() as cleanup:
        handles = []
        cleanup.callback(mm_utils.discard_shm_features, req)
        lease = await writer.write(req, pending_handles=handles)
        cleanup.callback(lease.release)
        assert len(handles) == count
        assert lease.nbytes == sum(t.nbytes for t in source)
        received = pickle.loads(pickle.dumps(req))
        mm_utils.unwrap_shm_features(received)
        actual = received.mm_inputs.mm_items[0].feature
        assert len(actual) == len(source)
        assert all(torch.equal(a, b) for a, b in zip(actual, source))


@_async_test
async def test_small_multi_segment_writes_sync_and_large_writes_async():
    """2-4 small segments pwrite in parallel synchronously without yielding;
    5+ segments write asynchronously off the event loop."""
    in_write, release_write = threading.Event(), threading.Event()
    release_write.set()

    def gate():
        in_write.set()
        assert release_write.wait(5)

    with _writer_ctx(fake_shm=True, on_create=gate) as (_, writer, _):
        ran = asyncio.Event()

        async def probe():
            ran.set()

        try:
            # 3 small segments (< 5 and < 64 MiB): sync parallel pwrite, no yield.
            h_small, pt = [], asyncio.create_task(probe())
            lease_s = await writer.write(
                _request([torch.ones(16) for _ in range(3)], rid="s"),
                pending_handles=h_small,
            )
            assert not ran.is_set()
            await pt
            assert len(h_small) == 3 and all(p.use_pwrite for p in h_small)
            assert any(p.thread is not threading.main_thread() for p in h_small)
            lease_s.release()

            # 5 segments (>= 5): async off-loop lets probe run mid-write.
            ran.clear()
            in_write.clear()
            release_write.clear()
            h_big = []
            wt = asyncio.create_task(
                writer.write(
                    _request([torch.ones(16) for _ in range(5)], rid="b"),
                    pending_handles=h_big,
                )
            )
            assert await asyncio.to_thread(in_write.wait, 5)
            pt = asyncio.create_task(probe())
            await asyncio.wait_for(ran.wait(), 1)
            assert not wt.done()
            release_write.set()
            (await asyncio.wait_for(wt, 2)).release()
            await pt
            assert len(h_big) == 5 and writer.budget.held_bytes == 0
        finally:
            release_write.set()


@pytest.mark.parametrize("reserved_bytes", [42, 0, 8])
@pytest.mark.parametrize("budget_bytes", [64, 256])
@_async_test
async def test_colocated_batch_gen_larger_than_shm_budget_does_not_deadlock(
    reserved_bytes,
    budget_bytes,
):
    """Spills use available SHM without waiting inside the guarded batch."""
    with (
        _writer_ctx(budget_bytes, full=True, feature_bytes=42) as (
            manager,
            writer,
            created,
        ),
        envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.override(True),
    ):
        if reserved_bytes < 42:
            # Model a GPU feature without CUDA, then spill it after BLOCK.
            tokenize = manager._tokenize_one_request

            async def with_gpu_feature(sub):
                tok = await tokenize(sub)
                item = tok.mm_inputs.mm_items[0]
                item.feature = torch.empty(42, dtype=torch.uint8, device="meta")
                if reserved_bytes:
                    item.precomputed_embeddings = torch.zeros(
                        reserved_bytes, dtype=torch.uint8
                    )
                return tok

            async def spill(inputs):
                item = inputs[0].mm_items[0]
                item.feature = torch.zeros_like(item.feature, device="cpu")
                return []

            manager._tokenize_one_request = with_gpu_feature
            manager.cuda_vmm_feature_transport.prepare_for_dispatch_async = spill

        blocker = SchedulerInputBlocker(noop=False)
        barrier = blocker._global_unblock_barrier
        sent, released, finish_tasks = [], [], []
        request_bytes = 42 + (8 if reserved_bytes == 8 else 0)
        # An all-CPU batch reserves both requests together before BLOCK.
        shared_requests = 2 if reserved_bytes == 42 or budget_bytes == 256 else 1

        def collective():
            barrier.global_pending = barrier._local_pending
            barrier.global_polling = barrier._local_polling
            return barrier._local_arrived

        def dispatch(packet):
            sent.append(packet)
            if (
                isinstance(packet, BlockReqInput)
                and packet.req_type == BlockReqType.UNBLOCK
            ):
                assert writer.budget.held_bytes == shared_requests * request_bytes
            for req in blocker.handle([packet]):
                released.append(req)
                finish_tasks.append(
                    asyncio.create_task(
                        _deliver_batch_output(manager, req.rid, "ok", True)
                    )
                )

        manager._dispatch_to_scheduler = dispatch
        batch = GenerateReqInput(
            text=["p0", "p1"], rid=["b0", "b1"], sampling_params={"max_new_tokens": 2}
        )
        with patch.object(barrier, "_compute_global_arrived", side_effect=collective):
            outputs = await asyncio.wait_for(
                manager.generate_request(batch).__anext__(), timeout=3
            )
        await asyncio.gather(*finish_tasks)
        assert [o["meta_info"]["id"] for o in outputs] == ["b0", "b1"]
        assert [r.rid for r in released] == ["b0", "b1"]
        assert sum(ptr.nbytes for ptr in created) == shared_requests * request_bytes
        for req in released[:shared_requests]:
            assert any(req.mm_inputs.mm_items[0].feature is ptr for ptr in created)
        for req in released[shared_requests:]:
            assert req.mm_inputs.mm_items[0].feature.is_cpu
        assert [p.req_type for p in sent if isinstance(p, BlockReqInput)] == [
            BlockReqType.BLOCK,
            BlockReqType.UNBLOCK,
        ]
        assert writer.budget.held_bytes == 0


@pytest.mark.parametrize(
    "mode", ["tokenize_fail", "budget_rejected", "aborted", "mid_send_fail"]
)
@_async_test
async def test_colocated_batch_undispatched_paths_cancel_cuda_ipc_leases(
    _cuda_ipc_pool, mode
):
    """Undispatched colocated batches must return published CUDA IPC leases."""
    pool = _cuda_ipc_pool
    source = torch.arange(16, dtype=torch.float32)
    runtime_kw = {"max_queued_requests": 1} if mode == "budget_rejected" else {}
    with (
        _writer_ctx(128, full=True, feature_bytes=42, **runtime_kw) as (
            manager,
            writer,
            _,
        ),
        envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.override(True),
    ):
        manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)
        manager._dispatch_to_scheduler = lambda obj: None
        orig_tokenize = manager._tokenize_one_request

        async def tokenize_with_ipc(sub):
            if mode == "tokenize_fail" and sub.rid == "b1":
                raise ValueError("second item failed")
            tok = await orig_tokenize(sub)
            tok.mm_inputs.mm_items[0].precomputed_embeddings = _publish_cuda_ipc_proxy(
                pool, source
            )
            return tok

        manager._tokenize_one_request = tokenize_with_ipc
        batch = GenerateReqInput(
            text=["p0", "p1"], rid=["b0", "b1"], sampling_params={"max_new_tokens": 2}
        )
        if mode == "tokenize_fail":
            with pytest.raises(ValueError, match="second item failed"):
                await manager.generate_request(batch).__anext__()
        elif mode == "budget_rejected":
            holder = await writer.budget.acquire(128)
            try:
                with pytest.raises(fastapi.HTTPException) as exc_info:
                    await manager.generate_request(batch).__anext__()
                assert exc_info.value.status_code == HTTPStatus.SERVICE_UNAVAILABLE
            finally:
                holder.release()
        elif mode == "mid_send_fail":

            def fail_first_request(packet):
                if isinstance(packet, TokenizedGenerateReqInput):
                    raise RuntimeError("send failed")
                return None

            manager._dispatch_to_scheduler = fail_first_request
            with pytest.raises(RuntimeError, match="send failed"):
                await manager.generate_request(batch).__anext__()
        else:
            holder = await writer.budget.acquire(128)
            try:
                task = asyncio.create_task(manager.generate_request(batch).__anext__())
                for _ in range(50):
                    if writer.budget.live_waiter_count() > 0:
                        break
                    await asyncio.sleep(0.01)
                assert writer.budget.live_waiter_count() > 0
                manager.abort_request(abort_all=True)
                outputs = await asyncio.wait_for(task, timeout=3)
                assert [o["meta_info"]["id"] for o in outputs] == ["b0", "b1"]
            finally:
                holder.release()
        pool._pool._recycle_ready_leases_locked()
        assert pool.active_lease_count == 0
        assert writer.budget.held_bytes == 0


@_async_test
async def test_streaming_batch_deferred_send_cancels_cuda_ipc_leases_on_tokenize_error(
    _cuda_ipc_pool,
):
    """A late tokenize error in a streaming batch cancels earlier deferred IPC leases."""
    pool = _cuda_ipc_pool
    source = torch.arange(16, dtype=torch.float32)
    with (
        _writer_ctx(64, full=True, feature_bytes=42) as (manager, writer, _),
        envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.override(False),
    ):
        manager.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)
        orig_tokenize = manager._tokenize_one_request

        async def tokenize_with_ipc(sub):
            if sub.rid == "s1":
                raise ValueError("late streaming tokenize error")
            tok = await orig_tokenize(sub)
            tok.mm_inputs.mm_items[0].precomputed_embeddings = _publish_cuda_ipc_proxy(
                pool, source
            )
            return tok

        manager._tokenize_one_request = tokenize_with_ipc
        batch = GenerateReqInput(
            text=["p0", "p1"],
            rid=["s0", "s1"],
            stream=True,
            sampling_params={"max_new_tokens": 2},
        )
        with pytest.raises(ValueError, match="late streaming tokenize error"):
            await manager.generate_request(batch).__anext__()
        pool._pool._recycle_ready_leases_locked()
        assert pool.active_lease_count == 0
        assert writer.budget.held_bytes == 0


@_async_test
async def test_uocr_doc_prefetch_waits_for_predecessor_dispatch_under_tight_budget():
    """A faster-loading successor window must not claim the only SHM budget slot
    and deadlock DocPrefetch ahead of its predecessor."""
    with _writer_ctx(64, full=True) as (manager, writer, _):
        w0_gate, w1_entered = asyncio.Event(), asyncio.Event()
        parked, finished, dispatch_order = [], set(), []

        def dispatch(req):
            dispatch_order.append(req.rid)
            cp = req.sampling_params.custom_params
            after = cp.get("uocr_doc_after") if isinstance(cp, dict) else None
            if after is not None and after not in finished:
                parked.append(req)
                return

            async def finish_req(r):
                await asyncio.sleep(0.01)
                finished.add(r.rid)
                await _deliver_batch_output(manager, r.rid, f"done:{r.rid}", True)
                ready = [
                    x
                    for x in parked
                    if x.sampling_params.custom_params.get("uocr_doc_after") == r.rid
                ]
                for p in ready:
                    parked.remove(p)
                    asyncio.create_task(finish_req(p))

            asyncio.create_task(finish_req(req))

        _gate_tokenize(manager, "w0", w0_gate)
        orig_wait = manager._wait_for_predecessor_dispatch

        async def tracked_wait(after_rid, rid):
            w1_entered.set()
            return await orig_wait(after_rid, rid)

        manager._dispatch_to_scheduler = dispatch
        manager._wait_for_predecessor_dispatch = tracked_wait
        try:
            manager.expect_predecessor_dispatch("w0")
            t0 = _spawn_gen(manager, "w0", sampling_params={"max_new_tokens": 2})
            t1 = _spawn_gen(
                manager,
                "w1",
                sampling_params={
                    "max_new_tokens": 2,
                    "custom_params": {"uocr_doc_after": "w0"},
                },
            )
            await asyncio.wait_for(w1_entered.wait(), timeout=2)
            assert writer.budget.held_bytes == 0 and dispatch_order == []
            w0_gate.set()
            out0, out1 = await asyncio.wait_for(asyncio.gather(t0, t1), timeout=3)
            assert (out0["text"], out1["text"]) == ("done:w0", "done:w1")
            assert dispatch_order == ["w0", "w1"] and writer.budget.held_bytes == 0
        finally:
            manager.clear_predecessor_dispatch("w0")


@_async_test
async def test_pd_disaggregation_decode_falls_back_inline_to_avoid_cross_leg_deadlock():
    """Independent Prefill/Decode 1-req budgets must not deadlock on crossed order."""
    with (
        _writer_ctx(64, full=True) as (prefill, p_writer, _),
        _writer_ctx(64, full=True) as (decode, d_writer, _),
    ):
        prefill.disaggregation_mode = DisaggregationMode.PREFILL
        decode.disaggregation_mode = DisaggregationMode.DECODE
        dispatched_p, dispatched_d = {}, {}
        p_a_done, d_b_done = asyncio.Event(), asyncio.Event()

        def make_dispatch(bucket, signal_rid, signal_ev):
            def _dispatch(req):
                bucket[req.rid] = req
                if req.rid == signal_rid:
                    signal_ev.set()
                if req.rid in dispatched_p and req.rid in dispatched_d:

                    async def finish(rid=req.rid):
                        await asyncio.sleep(0)
                        await _deliver_batch_output(prefill, rid, f"p:{rid}", True)
                        await _deliver_batch_output(decode, rid, f"d:{rid}", True)

                    asyncio.create_task(finish())

            return _dispatch

        prefill._dispatch_to_scheduler = make_dispatch(dispatched_p, "A", p_a_done)
        decode._dispatch_to_scheduler = make_dispatch(dispatched_d, "B", d_b_done)
        _gate_tokenize(prefill, "B", p_a_done)
        _gate_tokenize(decode, "A", d_b_done)

        results = await asyncio.wait_for(
            asyncio.gather(
                _spawn_gen(prefill, "A"),
                _spawn_gen(decode, "B"),
                _spawn_gen(prefill, "B"),
                _spawn_gen(decode, "A"),
            ),
            timeout=3,
        )
        assert [r["text"] for r in results] == ["p:A", "d:B", "p:B", "d:A"]
        assert isinstance(
            dispatched_d["B"].mm_inputs.mm_items[0].feature, SimpleNamespace
        )
        assert isinstance(dispatched_d["A"].mm_inputs.mm_items[0].feature, torch.Tensor)
        assert isinstance(
            dispatched_p["A"].mm_inputs.mm_items[0].feature, SimpleNamespace
        )
        assert isinstance(dispatched_p["B"].mm_inputs.mm_items[0].feature, torch.Tensor)
        assert p_writer.budget.held_bytes == d_writer.budget.held_bytes == 0


@_async_test
async def test_shm_budget_enforces_max_queued_requests_and_waiting_timeout():
    """SHM budget waiters enforce --max-queued-requests, waiting timeout, and
    priority eviction with scheduler 503 abort responses."""

    async def assert_503(coro, substr):
        with pytest.raises(fastapi.HTTPException) as exc:
            await asyncio.wait_for(coro, timeout=2)
        assert exc.value.status_code == HTTPStatus.SERVICE_UNAVAILABLE
        assert substr in exc.value.detail.lower()

    async def finish(mgr, rid, txt, task):
        await _deliver_batch_output(mgr, rid, txt, True)
        return await asyncio.wait_for(task, timeout=2)

    # 1. Queue limit (non-stream + stream 503) and FIFO completion.
    with _writer_ctx(64, full=True, max_queued_requests=1) as (mgr, writer, _):
        dispatched = []
        mgr._dispatch_to_scheduler = lambda req: dispatched.append(req) or None
        t0 = _spawn_gen(mgr, "q0")
        await asyncio.sleep(0)
        t1 = _spawn_gen(mgr, "q1")
        await asyncio.sleep(0)
        assert [r.rid for r in dispatched] == ["q0"]
        assert writer.budget.live_waiter_count() == 1

        await assert_503(_spawn_gen(mgr, "q2"), "queue is full")
        stream_out = await _spawn_gen(mgr, "q3", stream=True)
        assert (
            stream_out["meta_info"]["finish_reason"]["status_code"]
            == HTTPStatus.SERVICE_UNAVAILABLE
        )
        assert "q2" not in mgr.rid_to_state and "q3" not in mgr.rid_to_state

        out0 = await finish(mgr, "q0", "ok0", t0)
        await asyncio.sleep(0)
        assert [r.rid for r in dispatched] == ["q0", "q1"]
        assert (out0["text"], (await finish(mgr, "q1", "ok1", t1))["text"]) == (
            "ok0",
            "ok1",
        )
        assert writer.budget.held_bytes == 0

    # Two workers cannot each treat the same last queue slot as theirs.
    with _writer_ctx(64, full=True, max_queued_requests=1, tokenizer_worker_num=2) as (
        mgr,
        writer,
        _,
    ):
        mgr._dispatch_to_scheduler = Mock(return_value=None)
        hold = _spawn_gen(mgr, "hold")
        await asyncio.sleep(0)
        await assert_503(_spawn_gen(mgr, "extra"), "queue is full")
        assert writer.budget.live_waiter_count() == 0
        await finish(mgr, "hold", "done", hold)

    # 2. SGLANG_REQ_WAITING_TIMEOUT expires a queued SHM waiter.
    with (
        envs.SGLANG_REQ_WAITING_TIMEOUT.override(0.05),
        _writer_ctx(64, full=True) as (mgr, writer, _),
    ):
        mgr._dispatch_to_scheduler = Mock(return_value=None)
        t_hold = _spawn_gen(mgr, "hold")
        await asyncio.sleep(0)
        await assert_503(_spawn_gen(mgr, "wait_to"), "waiting timeout")
        assert "wait_to" not in mgr.rid_to_state
        assert writer.budget.live_waiter_count() == 0
        await finish(mgr, "hold", "done", t_hold)
        assert writer.budget.held_bytes == 0

    # 3. Priority scheduling evicts lower-priority SHM waiter.
    with _writer_ctx(64, full=True, max_queued_requests=1, priority=True) as (
        mgr,
        writer,
        _,
    ):
        mgr._dispatch_to_scheduler = Mock(return_value=None)
        t_run = _spawn_gen(mgr, "p_run", priority=5)
        await asyncio.sleep(0)
        t_low = _spawn_gen(mgr, "p_low", priority=10)
        await asyncio.sleep(0)
        t_high = _spawn_gen(mgr, "p_high", priority=1)
        await assert_503(t_low, "higher priority")
        await finish(mgr, "p_run", "run", t_run)
        await asyncio.sleep(0)
        assert (await finish(mgr, "p_high", "hi", t_high))["text"] == "hi"
        assert writer.budget.held_bytes == 0


async def _drain_router(router, to_router, sched_sent):
    async def recv(_):
        if not to_router:
            raise StopAsyncIteration
        return to_router.pop(0)

    async def async_send(_, obj):
        sched_sent.append(obj)

    with patch.multiple(
        multi_tokenizer_mixin,
        async_sock_recv=recv,
        async_sock_send=async_send,
        sock_send=lambda _, obj, flags=0: sched_sent.append(obj),
    ):
        try:
            await router.router_worker_obj()
        except StopAsyncIteration:
            pass


@_async_test
async def test_colocated_partial_abort_unregisters_only_skipped_child():
    """A skipped child must leave the router even when its sibling is admitted."""
    with (
        _writer_ctx(128, full=True, tokenizer_worker_num=2) as (manager, writer, _),
        envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.override(True),
    ):
        router = _router(object(), object())
        manager.tokenizer_ipc_name = "owner"
        to_router, sent = [], []
        manager._dispatch_to_scheduler = to_router.append
        held = await writer.budget.acquire(128)
        batch = GenerateReqInput(
            input_ids=[[1], [2]], image_data=[["a"], ["b"]], rid=["a", "b"]
        )
        task = asyncio.create_task(anext(manager.generate_request(batch)))
        try:
            await _wait_until(lambda: writer.budget.live_waiter_count() == 2)
            await _drain_router(router, to_router, sent)
            assert router._shm_waiter_workers == {"a": "owner", "b": "owner"}
            manager.abort_request(rid="a")
            assert writer.budget.live_waiter_count() == 2
        finally:
            held.release()
        await _wait_until(
            lambda: any(isinstance(r, TokenizedGenerateReqInput) for r in to_router)
        )
        await _drain_router(router, to_router, sent)
        assert [r.rid for r in sent if isinstance(r, TokenizedGenerateReqInput)] == [
            "b"
        ]
        assert not router._shm_waiter_workers
        assert writer.budget.held_bytes == 64
        await _deliver_batch_output(manager, "b", "ok", True)
        aborted, completed = await asyncio.wait_for(task, 2)
        assert aborted["meta_info"]["finish_reason"]["type"] == "abort"
        assert completed["text"] == "ok"
        assert not manager.rid_to_state and writer.budget.held_bytes == 0


@_async_test
async def test_multi_tokenizer_cross_worker_abort_wakes_waiter_past_pending_abort_ttl():
    """With 2 workers, /abort_request (single rid or abort_all) on worker B wakes
    worker A's SHM waiter past PendingAbortTable.TTL while allowing RID reuse."""
    now = [100.0]
    with (
        _writer_ctx(64, full=True, tokenizer_worker_num=2) as (worker_a, w_a, created),
        _writer_ctx(64, full=True, tokenizer_worker_num=2) as (worker_b, _, _),
        patch(
            "sglang.srt.managers.pending_abort_table.time.monotonic",
            side_effect=lambda: now[0],
        ),
    ):
        worker_a.tokenizer_ipc_name, worker_b.tokenizer_ipc_name = "ipc_a", "ipc_b"
        router = _router(object(), object())
        router.all_worker_ipcs, router._shm_waiter_workers = {"ipc_a", "ipc_b"}, {}
        workers = {"ipc_a": worker_a, "ipc_b": worker_b}
        router.socket_mapping = SimpleNamespace(
            send_output=lambda ipc, msg: workers[ipc]._handle_abort_broadcast(msg)
        )
        to_router, sched_sent = [], []
        worker_a._dispatch_to_scheduler = worker_b._dispatch_to_scheduler = lambda o: (
            to_router.append(o) or None
        )

        async def drain():
            await _drain_router(router, to_router, sched_sent)

        async def queue_on_a(rid):
            held = await w_a.budget.acquire(64)
            task = _spawn_gen(worker_a, rid)
            await asyncio.sleep(0)
            await drain()
            return held, task

        # The broadcast can arrive after dispatch. The router must still
        # replay the early abort immediately behind the forwarded request.
        worker_b.abort_request(rid="early")
        await drain()
        to_router.append(
            io_struct.ShmWaiterTrackReq(rid="early", http_worker_ipc="ipc_a")
        )
        await drain()
        assert "early" in router.pending_aborts
        to_router.append(_request(torch.zeros(1), rid="early"))
        await drain()
        assert isinstance(sched_sent[-2], TokenizedEmbeddingReqInput)
        assert isinstance(sched_sent[-1], io_struct.AbortReq)
        assert sched_sent[-1].rid == "early"
        assert not router.pending_aborts
        sched_sent.clear()

        # The waiter timed out before receiving the broadcast. No worker
        # will acknowledge the abort, and no generate can consume it.
        for abort_first in (True, False):
            rid = "timed-out"
            track = io_struct.ShmWaiterTrackReq(rid=rid, http_worker_ipc="ipc_a")
            abort = io_struct.AbortReq(rid=rid, from_non_owner=True)
            to_router.extend([abort, track] if abort_first else [track, abort])
            await drain()
            assert rid in router.pending_aborts
            for sender in ("ipc_b", "ipc_a"):
                to_router.append(
                    io_struct.ShmWaiterTrackReq(
                        rid=rid, http_worker_ipc=sender, active=False
                    )
                )
                await drain()
                assert (rid in router.pending_aborts) == (sender != "ipc_a")
            assert rid not in router._shm_waiter_workers
            sched_sent.clear()
            to_router.append(_request(torch.zeros(1), rid=rid))
            await drain()
            assert len(sched_sent) == 1
            assert isinstance(sched_sent[0], TokenizedEmbeddingReqInput)
            sched_sent.clear()

        # 1. Single-rid cross-worker abort wakes waiter past PendingAbortTable.TTL.
        held, t_r1 = await queue_on_a("r1")
        assert router._shm_waiter_workers.get("r1") == "ipc_a"
        worker_b.abort_request(rid="r1")
        await drain()
        await drain()  # AbortConsumedReq clears router.pending_aborts.
        now[0] += PendingAbortTable.TTL + 10.0
        assert (await asyncio.wait_for(t_r1, 2))["meta_info"]["finish_reason"][
            "type"
        ] == "abort"
        assert len(created) == 0 and not router.pending_aborts

        # 2. Immediate RID reuse succeeds without false replay abort.
        held.release()
        sched_sent.clear()
        t_reuse = _spawn_gen(worker_a, "r1", text="new")
        await asyncio.sleep(0)
        await drain()
        assert [type(x).__name__ for x in sched_sent] == ["TokenizedGenerateReqInput"]
        await _deliver_batch_output(worker_a, "r1", "reused_ok", True)
        assert (await asyncio.wait_for(t_reuse, 2))["text"] == "reused_ok"

        # 3. abort_all=True on worker B wakes worker A's waiter.
        held2, t_r2 = await queue_on_a("r2")
        worker_b.abort_request(abort_all=True)
        await drain()
        assert (await asyncio.wait_for(t_r2, 2))["meta_info"]["finish_reason"][
            "type"
        ] == "abort"
        held2.release()
        assert w_a.budget.held_bytes == 0


@pytest.mark.parametrize("stream", [False, True])
@_async_test
async def test_parallel_sampling_releases_pixels_under_one_sample_budget(stream):
    """Warmup and both samples must finish while only one feature fits."""
    with _writer_ctx(64, full=True, fake_shm=False) as (manager, writer, _):
        tokenize = manager._tokenize_one_request
        pixels, sent = [], []

        async def capture_pixels(sub):
            req = await tokenize(sub)
            pixels.append(weakref.ref(req.mm_inputs.mm_items[0].feature))
            return req

        manager._tokenize_one_request = capture_pixels
        manager._dispatch_to_scheduler = sent.append
        req = GenerateReqInput(
            input_ids=[1], image_data=["image"], stream=stream, sampling_params={"n": 2}
        )

        async def collect():
            return [out async for out in manager.generate_request(req)]

        task = asyncio.create_task(collect())
        try:
            for index in range(3):
                await _wait_until(lambda: len(sent) > index or task.done())
                if task.done():
                    await task
                assert len(sent) == index + 1
                packet = sent[index]
                assert (packet.sampling_params.max_new_tokens == 0) == (index == 0)
                assert writer.budget.held_bytes == 64
                assert isinstance(
                    packet.mm_inputs.mm_items[0].feature, ShmPointerMMData
                )
                mm_utils.discard_shm_features(packet)
                if index == 2:
                    assert len(pixels) == 1 and pixels[0]() is None
                await _deliver_batch_output(manager, packet.rid, str(index), True)
            outputs = await asyncio.wait_for(task, 2)
            samples = outputs if stream else outputs[0]
            assert sorted(item["text"] for item in samples) == ["1", "2"]
            assert not manager.rid_to_state and writer.budget.held_bytes == 0
        finally:
            for packet in sent:
                mm_utils.discard_shm_features(packet)


@_async_test
async def test_streaming_parallel_sampling_yields_first_chunk_while_sibling_waits_for_shm():
    """For stream=True, n=2 with 1-sample budget, sample 0 yields its first chunk
    before finishing while sample 1 still waits on SHM."""
    with _writer_ctx(64, full=True) as (manager, writer, _):
        dispatched = []

        def dispatch(req):
            dispatched.append(req)
            if req.sampling_params.max_new_tokens == 0:
                asyncio.create_task(_deliver_batch_output(manager, req.rid, "", True))

        manager._dispatch_to_scheduler = dispatch
        gen = manager.generate_request(
            GenerateReqInput(
                text="hi",
                rid="parent",
                stream=True,
                sampling_params={"n": 2, "max_new_tokens": 4},
            )
        )

        async def step(rid, text, finished, task=None):
            t = task or asyncio.create_task(gen.__anext__())
            await _deliver_batch_output(manager, rid, text, finished=finished)
            return await asyncio.wait_for(t, 2)

        first = asyncio.create_task(gen.__anext__())
        await _wait_until(lambda: len(dispatched) >= 2)
        assert len(dispatched) == 2 and writer.budget.live_waiter_count() == 1
        s0_rid = dispatched[1].rid

        c1 = await step(s0_rid, "tok1", False, task=first)
        assert c1["text"] == "tok1" and c1["meta_info"]["finish_reason"] is None
        assert len(dispatched) == 2  # sample 1 still waiting
        assert (await step(s0_rid, "tok2", True))["meta_info"]["finish_reason"][
            "type"
        ] == "stop"

        await _wait_until(lambda: len(dispatched) >= 3)
        assert len(dispatched) == 3
        assert (await step(dispatched[2].rid, "s2", True))["text"] == "s2"
        await gen.aclose()
        assert writer.budget.held_bytes == 0


@_async_test
async def test_first_worker_start_failure_releases_queued_tensor():
    with _writer_ctx(fake_shm=True) as (manager, writer, created):
        pool = writer._executor
        tensor = torch.ones(16)
        ref = weakref.ref(tensor)
        req = _request([tensor, torch.ones(16)])
        with (
            patch.object(
                threading.Thread, "start", side_effect=RuntimeError("no thread")
            ),
            pytest.raises(RuntimeError, match="no thread"),
        ):
            await writer.write(req, pending_handles=[])
        del req, tensor
        gc.collect()
        assert ref() is None
        assert writer.budget.held_bytes == 0 and not created
        assert writer._executor is not pool
        manager._dispatch_to_scheduler = Mock(return_value=None)
        await manager._send_one_request(_request([torch.ones(16), torch.ones(16)]))
        manager._dispatch_to_scheduler.assert_called_once()
        manager.rid_to_state["request"].shm_feature_lease.release()


@pytest.mark.parametrize("reuse_rid", [False, True])
@_async_test
async def test_stream_closed_during_shm_write_skips_dispatch(reuse_rid):
    with _writer_ctx(fake_shm=True) as (manager, writer, created):
        manager._dispatch_to_scheduler = Mock()
        req = _request([torch.ones(16) for _ in range(5)])
        write = writer._write_on_threads

        async def close_during_write(*args):
            written = await write(*args)
            del manager.rid_to_state[req.rid]
            if reuse_rid:
                manager.rid_to_state[req.rid] = SimpleNamespace(
                    dispatched=False, abort_sent=False
                )
            return written

        with patch.object(writer, "_write_on_threads", close_during_write):
            await manager._send_one_request(req)
        manager._dispatch_to_scheduler.assert_not_called()
        assert len(created) == 5 and all(ptr.unlinked for ptr in created)
        assert writer.budget.held_bytes == 0
        if reuse_rid:
            assert not manager.rid_to_state[req.rid].dispatched


@pytest.mark.parametrize("num_segments", [2, 5])
@_async_test
async def test_thread_start_failure_unlinks_orphaned_late_shm_write(num_segments):
    """When ThreadPoolExecutor.submit() queues a work item before raising on thread
    creation, the closed per-request gate skips/unlinks late writes cleanly."""
    started, proceed = threading.Event(), threading.Event()

    def on_create():
        started.set()
        assert proceed.wait(5)

    with _writer_ctx(fake_shm=True, on_create=on_create) as (manager, writer, created):
        req = _request([torch.ones(16) for _ in range(num_segments)])
        orphaned = []

        def record_and_unblock(fn, a, kw):
            # Raising before the first worker claims its future would let
            # cancel() take the write back, leaving nothing to orphan.
            assert started.wait(5)
            proceed.set()
            orphaned.append((fn, a, kw))

        with (
            _fail_second_submit(
                writer._executor, "can't start new thread", record_and_unblock
            ),
            pytest.raises(RuntimeError, match="can't start new thread"),
        ):
            await manager._send_one_request(req)
        assert len(created) == 1 and created[0].unlinked
        assert writer.budget.held_bytes == 0

        fn, args, kwargs = orphaned[0]
        assert fn(*args, **kwargs) is None and len(created) == 1
        late_ptr = _fake_shm_pointer_factory(created)(torch.ones(16))
        assert not kwargs["gate"].add_or_unlink(late_ptr) and late_ptr.unlinked


@_async_test
async def test_dispatch_trace_span_covers_shm_wrapping_and_closes_on_cancel():
    """API_SERVER_DISPATCH trace span covers SHM wait/write and closes on cancel."""
    events, stage = [], RequestStage.API_SERVER_DISPATCH.stage_name
    trace_ctx = SimpleNamespace(
        tracing_enable=True,
        trace_slice_start=lambda name, *_: events.append(("start", name)),
        trace_slice_end=lambda name, *_, **__: events.append(("end", name)),
        abort=lambda info=None: events.append(("abort", info)),
    )
    with _writer_ctx(
        64, fake_shm=True, on_create=lambda: events.append(("shm_write",))
    ) as (manager, writer, _):
        manager._dispatch_to_scheduler = Mock(return_value=None)
        req = _request(torch.zeros(64, dtype=torch.uint8), rid="request")
        req.time_stats.trace_ctx = trace_ctx
        await manager._send_one_request(req)
        assert events == [("start", stage), ("shm_write",), ("end", stage)]
        manager.rid_to_state["request"].shm_feature_lease.release()

        events.clear()
        held = await writer.budget.acquire(64)
        manager.rid_to_state["req2"] = SimpleNamespace(
            dispatched=False, abort_sent=False
        )
        req2 = _request(torch.zeros(64, dtype=torch.uint8), rid="req2")
        req2.time_stats.trace_ctx = trace_ctx
        task = asyncio.create_task(manager._send_one_request(req2))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events == [("start", stage), ("end", stage)]
        held.release()
        assert writer.budget.held_bytes == 0


@pytest.mark.parametrize("reuse_rid", [False, True])
@_async_test
async def test_stream_closed_while_waiting_for_budget_skips_dispatch(reuse_rid):
    """A request suspended in ``ShmByteBudget.acquire`` resumes after its stream
    closed, and after the RID was handed to a new request."""
    with _writer_ctx(64, fake_shm=True) as (manager, writer, created):
        manager._dispatch_to_scheduler = Mock()
        holder = writer.budget.try_acquire(64)
        assert holder is not None

        req = _request(torch.ones(16))
        task = asyncio.create_task(manager._send_one_request(req))
        for _ in range(10):
            await asyncio.sleep(0)
        assert not task.done(), "expected the request to wait for budget"

        del manager.rid_to_state[req.rid]
        if reuse_rid:
            manager.rid_to_state[req.rid] = SimpleNamespace(
                dispatched=False, abort_sent=False
            )
        holder.release()
        await asyncio.wait_for(task, 3)

        manager._dispatch_to_scheduler.assert_not_called()
        assert all(ptr.unlinked for ptr in created)
        assert writer.budget.held_bytes == 0
        if reuse_rid:
            assert not manager.rid_to_state[req.rid].dispatched


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
