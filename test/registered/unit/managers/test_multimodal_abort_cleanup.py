import asyncio
import concurrent.futures
import copy
import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.dllm.mixin.scheduler import DllmManager
from sglang.srt.managers import mm_schedule
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import (
    AbortReq,
    PauseGenerationReqInput,
    ReleaseMemoryOccupationReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport import cuda_vmm as vmm
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.runtime_context import get_context, get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import Session
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    empty_request_lists,
    idle_sampling_params_pool,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture
def vmm_pool():
    # exercise the real slice allocator and ACK protocol with host-backed storage
    pool = object.__new__(vmm.CudaVmmMemoryPool)
    pool.memory_pool = torch.zeros(1024, dtype=torch.uint8)
    pool.consumer_count = 2
    pool.device_index = 0
    pool._recycle_stream = None
    pool._lock = threading.Lock()
    pool.available_chunks = [vmm._CudaVmmMemoryChunk(0, 1024)]
    pool.occupied_chunks = []
    with (
        get_context().override_server_args(tp_size=2),
        patch.object(torch.cuda, "device", return_value=nullcontext()),
        patch.object(torch.cuda, "stream", return_value=nullcontext()),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(
            vmm.CudaVmmTensorTransportProxy,
            "_pool",
            return_value=SimpleNamespace(memory=pool.memory_pool),
        ),
    ):
        yield pool


def _publish(pool):
    chunk = pool._reserve_chunk(1024)
    assert chunk is not None, "a previous request stranded the pool slice"
    pool.memory_pool.zero_()
    pool.occupied_chunks.append(chunk)
    proxy = vmm.CudaVmmTensorTransportProxy(
        fabric_handle=b"test",
        posix_socket_path=None,
        allocation_size=1024,
        data_offset=256,
        data_nbytes=768,
        control_offset=0,
        consumer_count=2,
        shape=(768,),
        dtype=torch.uint8,
    )
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=pool.memory_pool[256:])
    item.set_pad_value()
    item.feature = proxy
    return [copy.deepcopy(item), copy.deepcopy(item)]


def _rank(rank):
    return get_parallel().override(
        tp_rank=rank, attn_tp_rank=rank, attn_tp_size=2, attn_cp_rank=0, attn_cp_size=1
    )


def _queued_scheduler(req):
    scheduler = object.__new__(Scheduler)
    empty_request_lists(scheduler)
    if req is not None:
        move([req], scheduler.waiting_queue)
    scheduler.mm_receiver = None
    scheduler.tree_cache = MagicMock()
    scheduler.beam_coordinator = MagicMock()
    scheduler.ipc_channels = MagicMock()
    scheduler.rust_server = None
    scheduler.output_streamer = MagicMock()
    scheduler.collect_inflight_reqs = lambda: set()
    scheduler.hisparse_coordinator = None
    scheduler.sampling_params_pool = idle_sampling_params_pool()
    scheduler.init_request_retirer()
    return scheduler


def test_queued_abort_recycles_unconsumed_vmm_slices(vmm_pool):
    """Client cancellations before prefill must not exhaust the bounded pool."""
    for _ in range(3):
        for rank, item in enumerate(_publish(vmm_pool)):
            req = Req("queued-image", "", [1], SamplingParams())
            req.multimodal_inputs = MultimodalInputs(mm_items=[item])
            scheduler = _queued_scheduler(req)
            with _rank(rank):
                scheduler.abort_request(AbortReq(rid=req.rid))
            assert list(scheduler.waiting_queue) == []
        vmm_pool._recycle_chunks()
        assert not vmm_pool.occupied_chunks


@pytest.mark.parametrize("path", ["full", "per_image", "batch"])
def test_embedding_hit_cannot_recycle_another_ranks_live_proxy(vmm_pool, path):
    """A rank's cache hit must not retire another rank's proxy before cleanup."""
    items = _publish(vmm_pool)
    cache = MultiModalStaticCache(1 << 20)
    cached = torch.ones(1, 2)
    cache_key = items[0].cache_key
    cache.set(cache.combine_hashes([cache_key]), EmbeddingResult(embedding=cached))
    cache.set(cache_key, EmbeddingResult(embedding=cached))

    def encode(_):
        pytest.fail("cache hit unexpectedly ran the encoder")

    for rank, item in enumerate(items):
        item.offsets = [(0, 0)]
        with _rank(rank), patch.object(mm_schedule, "embedding_cache", cache):
            if path == "full":
                embedding, _ = mm_schedule._get_chunked_embedding_full(
                    encode,
                    [item],
                    [(0, 0)],
                    0,
                    1,
                    torch.tensor([1]),
                    torch.device("cpu"),
                    owner="req",
                )
            elif path == "per_image":
                [embedding] = mm_schedule._get_chunked_embedding_by_item(
                    encode, [item], 0, 1, torch.device("cpu"), owner="req"
                )
            else:
                request = mm_schedule.PerImageRequestInfo(
                    0, [item], [(0, 0)], 0, 1, owner="req"
                )
                embeddings = mm_schedule._batch_encode_per_image_misses(
                    encode,
                    [request],
                    torch.device("cpu"),
                )
                embedding = embeddings[(cache_key, 1)]
        assert torch.equal(embedding, cached)
        assert not item.feature._consumer_acknowledged, (
            "cache eviction may need this input again"
        )
    for rank, item in enumerate(items):
        with _rank(rank):
            item.release_transport_proxies()
    vmm_pool._recycle_chunks()
    assert not vmm_pool.occupied_chunks

    _publish(vmm_pool)
    for rank, item in enumerate(items):
        with _rank(rank):
            MultimodalInputs(mm_items=[item]).release_features()
    vmm_pool._recycle_chunks()
    assert vmm_pool.occupied_chunks, "late cleanup acknowledged a recycled slice"


def test_aborted_session_turn_releases_new_media_not_history(vmm_pool):
    """An aborted append owns new media, but only borrows historical features."""
    for rank, item in enumerate(_publish(vmm_pool)):
        session = Session(100, streaming=True)
        session._inflight = True
        history = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(3))
        req = Req("session-image", "", [1], SamplingParams(), session=session)
        req.multimodal_inputs = MultimodalInputs(mm_items=[history])
        req.extend_image_inputs(MultimodalInputs(mm_items=[item]))
        with _rank(rank):
            _queued_scheduler(req).abort_request(AbortReq(rid=req.rid))
        assert torch.equal(history.feature, torch.ones(3))
        assert not session._inflight
    vmm_pool._recycle_chunks()
    assert not vmm_pool.occupied_chunks


def test_other_rank_materialization_failure_releases_local_proxies(vmm_pool):
    """A healthy rank still owns lazy slices when another rank rejects the input."""
    for rank, item in enumerate(_publish(vmm_pool)):
        recv = TokenizedGenerateReqInput(
            rid="peer-failure",
            input_text="",
            input_ids=[1],
            input_embeds=None,
            mm_inputs=MultimodalInputs(mm_items=[item]),
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        scheduler = _queued_scheduler(None)
        scheduler._gather_vmm_materialization_errors = lambda error: [
            None,
            "copy failed",
        ]
        with _rank(rank):
            errors = scheduler._materialize_cuda_vmm_inputs(recv)
        assert "copy failed" in errors[0]
        assert recv.mm_inputs is None
    vmm_pool._recycle_chunks()
    assert not vmm_pool.occupied_chunks


def _gather_vmm_errors(local_error, world_size, peer_errors, exchange=None):
    """Run the VMM error agreement of one rank against mocked peers.

    `peer_errors[r]` is rank r's error (`local_error` goes in slot 0). Returns
    the agreed list and the mocks of the flag and object collectives.
    """
    rank_errors = [local_error, *peer_errors]
    any_failed = int(any(error is not None for error in rank_errors))

    def all_reduce(flag, op, group):
        assert flag.dtype == torch.int32 and flag.shape == (1,)
        assert op == torch.distributed.ReduceOp.MAX
        flag.fill_(max(int(flag.item()), any_failed))

    def gather(errors, local_error, group):
        errors[:] = rank_errors

    scheduler = object.__new__(Scheduler)
    scheduler.dp_tp_cpu_group = object()
    with (
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(torch.distributed, "get_world_size", return_value=world_size),
        patch.object(
            scheduler_module, "get_shm_exchange", return_value=exchange
        ) as get_exchange,
        patch.object(
            torch.distributed, "all_reduce", side_effect=all_reduce
        ) as reduce_flag,
        patch.object(
            torch.distributed, "all_gather_object", side_effect=gather
        ) as all_gather,
    ):
        errors = scheduler._gather_vmm_materialization_errors(local_error)
    if world_size > 1:
        get_exchange.assert_called_once_with(
            scheduler.dp_tp_cpu_group, kind="vmm_errors"
        )
    return errors, reduce_flag, all_gather


@pytest.mark.parametrize("world_size", [1, 2])
def test_materialization_errors_gather_only_across_peers(world_size):
    """A one-rank group answers locally; a larger group still hears every peer."""
    errors, reduce_flag, all_gather = _gather_vmm_errors(
        None, world_size, ["peer copy failed"] * (world_size - 1)
    )
    assert errors == [None] + ["peer copy failed"] * (world_size - 1)
    assert all_gather.called == (world_size > 1)
    assert reduce_flag.called == (world_size > 1)


def test_materialization_success_agrees_with_one_flag_collective():
    """When every rank materialized, one int32 MAX all-reduce settles it."""
    errors, reduce_flag, all_gather = _gather_vmm_errors(None, 8, [None] * 7)
    assert errors == [None] * 8
    all_gather.assert_not_called()
    reduce_flag.assert_called_once()


def test_materialization_success_agrees_through_the_shm_exchange():
    """With the shared-memory exchange, no gloo collective runs at all."""
    exchange = MagicMock()
    exchange.allgather.return_value = [[0]] * 8
    errors, reduce_flag, all_gather = _gather_vmm_errors(
        None, 8, [None] * 7, exchange=exchange
    )
    assert errors == [None] * 8
    all_gather.assert_not_called()
    reduce_flag.assert_not_called()
    exchange.allgather.assert_called_once_with([0])


@pytest.mark.parametrize("use_shm", [False, True])
def test_materialization_failure_on_one_rank_names_that_rank(use_shm):
    """A failure flagged by any rank still collects every rank's message."""
    peer_errors = [None] * 7
    peer_errors[2] = "RuntimeError: copy failed"  # group rank 3
    exchange = None
    if use_shm:
        exchange = MagicMock()
        exchange.allgather.return_value = [[0], [0], [0], [1], [0], [0], [0], [0]]
    errors, reduce_flag, all_gather = _gather_vmm_errors(
        None, 8, peer_errors, exchange=exchange
    )
    assert errors == [None, *peer_errors]
    assert [rank for rank, error in enumerate(errors) if error] == [3]
    all_gather.assert_called_once()
    assert reduce_flag.called != use_shm


def test_repeated_cancellation_during_publication_does_not_leak(vmm_pool):
    """Cancellation must not orphan slices still being published on another thread."""
    transport = object.__new__(vmm.CudaVmmFeatureTransport)
    transport.pool = vmm_pool
    started, release = threading.Event(), threading.Event()
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(2))

    def publish(_):
        started.set()
        assert release.wait(timeout=5)
        return _publish(vmm_pool)[0].feature

    async def run():
        task = asyncio.create_task(
            transport.prepare_for_dispatch_async(
                [MultimodalProcessorOutput(mm_items=[item])]
            )
        )
        while not started.is_set():
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        transport._publisher_executor = executor
        with patch.object(vmm_pool, "wrap_tensor", side_effect=publish):
            try:
                asyncio.run(run())
            finally:
                release.set()
                executor.shutdown(wait=True)
    assert not vmm_pool.occupied_chunks


def test_recycler_does_not_hold_allocator_lock_or_free_reused_slice(vmm_pool):
    """A slow ACK poll cannot block cancellation or retire a republished offset."""
    old = _publish(vmm_pool)
    vmm_pool._stop_recycler = threading.Event()
    vmm_pool._recycle_interval = 0.001
    vmm_pool._pool_error = None
    vmm_pool.memory_pool[:8].view(torch.int32).fill_(1)
    stack = torch.stack

    def poll(tensors):
        vmm_pool._stop_recycler.set()
        assert vmm_pool._lock.acquire(blocking=False), (
            "CUDA poll held the allocator lock"
        )
        vmm_pool._lock.release()
        snapshot = stack(tensors)
        vmm_pool.cancel_proxy(old[0].feature)
        _publish(vmm_pool)
        return snapshot

    with patch.object(torch, "stack", side_effect=poll):
        vmm_pool._recycle_loop()
    assert vmm_pool._pool_error is None
    assert vmm_pool.occupied_chunks, "old poll result retired a new allocation"


def _deferred_proxy():
    proxy = object.__new__(CudaIpcTensorTransportProxy)
    proxy.total_consumer_count = 1
    proxy.acknowledge_consumption = MagicMock()
    return proxy


def test_release_features_keeps_cleanup_error_request_local():
    proxy = _deferred_proxy()
    proxy.acknowledge_consumption.side_effect = RuntimeError("ack failed")
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)
    mm_inputs = MultimodalInputs(mm_items=[item])

    mm_inputs.release_features()

    assert item.feature is None


@pytest.fixture
def kept_rows():
    mm_schedule.release_prefill_rows()
    mm_schedule._prefill_rows[("req", "item", Modality.VIDEO, (7,), ((0, 9),))] = (
        object()
    )
    yield mm_schedule._prefill_rows
    mm_schedule.release_prefill_rows()


def _admission_scheduler():
    """A scheduler between two chunks of a prefill,
    whose admission records how many kept entries it found."""
    scheduler = Scheduler.__new__(Scheduler)
    empty_request_lists(scheduler)
    move([MagicMock(owner_list=None)], scheduler.chunked_reqs)
    scheduler.prefill_delayer = None
    scheduler.scheduler_stage_metrics = None
    scheduler.entries_at_admission = []

    def admit(prefill_delayer_single_pass, running_batch):
        scheduler.entries_at_admission.append(len(mm_schedule._prefill_rows))
        return None, running_batch

    scheduler._get_new_batch_prefill_raw = admit
    return scheduler


def test_kept_rows_stay_while_a_request_is_mid_prefill_and_go_after(kept_rows):
    scheduler = _admission_scheduler()
    scheduler.get_new_batch_prefill(running_batch=None)

    # An abort or the last chunk leaves no chunked request for the next step.
    move([scheduler.chunked_req], scheduler.prefill_launched_reqs)
    scheduler.get_new_batch_prefill(running_batch=None)

    assert scheduler.entries_at_admission == [1, 0]


def test_last_chunk_still_reads_its_kept_rows(kept_rows):
    scheduler = _admission_scheduler()

    def last_chunk(prefill_delayer_single_pass, running_batch):
        # add_chunked_req returns None for a request's last chunk,
        # whose forward in this step still reads the kept rows.
        move([scheduler.chunked_req], scheduler.prefill_launched_reqs)
        return None, running_batch

    scheduler._get_new_batch_prefill_raw = last_chunk
    scheduler.get_new_batch_prefill(running_batch=None)

    assert len(kept_rows) == 1


def _pause_scheduler():
    scheduler = Scheduler.__new__(Scheduler)
    empty_request_lists(scheduler)
    scheduler.pause_state = PauseState()
    scheduler.enable_overlap = False
    scheduler.enable_overlap_mlx = False
    scheduler.last_batch = None
    scheduler.cur_batch_for_debug = None
    scheduler.running_batch = MagicMock()
    scheduler.running_batch.reqs = []
    scheduler.decode_offload_manager = None
    scheduler.tree_cache = MagicMock()
    scheduler.request_retirer = MagicMock()
    scheduler._add_request_to_queue = MagicMock(
        side_effect=lambda req, **_: move([req], scheduler.waiting_queue)
    )
    scheduler.metrics_reporter = MagicMock()
    scheduler.metrics_reporter.current_scheduler_metrics_enabled = False
    scheduler.kv_events_publisher = MagicMock()
    chunked_req = MagicMock(owner_list=None)
    chunked_req.finished.return_value = False
    move([chunked_req], scheduler.chunked_reqs)
    return scheduler


@pytest.fixture
def published_server_args():
    publish(ServerArgs(model_path="dummy"), role="test")
    yield
    reset_context()


@pytest.mark.parametrize(
    "mode, disaggregation_mode, kept",
    [
        ("retract", "null", 0),
        # The live chunked request stays and resumes after the pause.
        ("retract", "prefill", 1),
        ("in_place", "null", 1),
    ],
)
def test_pause_drops_kept_rows_only_with_the_chunked_request(
    published_server_args, kept_rows, mode, disaggregation_mode, kept
):
    get_context().override("test", disaggregation_mode=disaggregation_mode)
    scheduler = _pause_scheduler()

    with patch("sglang.srt.managers.scheduler.retract_all"):
        scheduler.pause_generation(PauseGenerationReqInput(mode=mode))

    assert len(kept_rows) == kept


def test_release_that_keeps_the_kv_cache_drops_kept_rows(kept_rows):
    with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
        manager = SchedulerWeightUpdaterManager(
            tp_worker=None,
            draft_worker=None,
            memory_saver_adapter=Mock(),
            # This path never reaches flush_cache;
            # a stub that keeps the rows shows the manager itself releases them.
            flush_cache=Mock(return_value=True),
            is_fully_idle=lambda **kwargs: True,
        )

    weight_updater = "sglang.srt.managers.scheduler_components.weight_updater"
    with (
        # One rank, whose gather returns its own verdict.
        patch(
            f"{weight_updater}.control_request_all_gather_object",
            side_effect=lambda obj: [obj],
        ),
        patch(f"{weight_updater}.control_request_barrier"),
        patch("torch.get_device_module"),
    ):
        manager.release_memory_occupation(
            ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH])
        )

    manager.flush_cache.assert_not_called()
    assert not kept_rows


@pytest.mark.parametrize("prefix_len, in_progress", [(4, True), (0, False)])
def test_dllm_context_is_in_progress_once_part_is_prefilled(prefix_len, in_progress):
    manager = DllmManager(dllm_config=None, abort=Mock())
    move(
        [
            SimpleNamespace(
                dllm_phase=DllmReqPhase.STAGING_PREFILL,
                prefix_len=prefix_len,
                owner_list=None,
            )
        ],
        manager.waiting_queue,
    )

    assert manager.any_context_in_progress() is in_progress


def test_dllm_abort_drops_only_the_aborted_rows(published_server_args, kept_rows):
    # Other dLLM contexts stay part-way prefilled; only the aborted one's rows go.
    req = Req("dllm-video", "", [1], SamplingParams())
    survivor = Req("dllm-other", "", [1], SamplingParams())
    scheduler = _queued_scheduler(None)
    scheduler.dllm_config = object()
    scheduler.dllm_manager = DllmManager(
        dllm_config=None, abort=scheduler._abort_dllm_req
    )
    move([req, survivor], scheduler.dllm_manager.waiting_queue)
    kept_rows.clear()
    kept_rows[(req.rid, "item")] = object()
    kept_rows[(survivor.rid, "item")] = object()

    scheduler.abort_request(AbortReq(rid=req.rid))

    assert list(scheduler.dllm_manager.waiting_queue) == [survivor]
    assert list(kept_rows) == [(survivor.rid, "item")]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
