"""Unit tests for the encode-disaggregation receiver."""

import asyncio
import copy
import gc
import threading
import time
import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import torch
import zmq
import zmq.asyncio

from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    EmbeddingPool,
    MMReceiverHTTP,
    MultiModalEmbeddingData,
    WaitingMMRequestStatus,
    WaitingRDMARequest,
    WaitingZmqRequest,
)
from sglang.srt.managers.io_struct import AbortReq, TokenizedGenerateReqInput
from sglang.srt.managers.mm_utils import prepare_mm_inputs
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport.receive_budget import ReceiveFeatureBudget
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestWaitingRequestTimeout(CustomTestCase):
    def test_a_result_reached_in_the_timeout_tick_is_kept(self):
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.recv_timeout = 0.0
        receiver.waiting_by_rid = {}
        receiver.tp_group = SimpleNamespace(cpu_group=None)
        receiver._drain_scheduler_embeddings = Mock()
        receiver.create_req = Mock()
        retire_unadmitted = Mock()
        receiver.scheduler = SimpleNamespace(
            request_retirer=SimpleNamespace(retire_unadmitted=retire_unadmitted)
        )
        waiting_req = SimpleNamespace(
            rid="r",
            recv_req=SimpleNamespace(rid="r"),
            start_time=0.0,
            status=WaitingMMRequestStatus.PENDING,
            release_resources=Mock(),
            close_recv_socket=Mock(),
        )

        def recv():
            waiting_req.status = WaitingMMRequestStatus.SUCCESS

        waiting_req._try_recv_mm_data = recv
        receiver.waiting_list = [waiting_req]

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs = receiver._process_waiting_requests([], None)

        self.assertEqual(new_recv_reqs, [waiting_req.recv_req])
        retire_unadmitted.assert_not_called()
        waiting_req.release_resources.assert_not_called()

    def test_an_abort_in_the_completion_tick_stops_the_waiting_request(self):
        """An AbortReq arriving in the tick its waiting request receives its
        embeddings must abort the request instead of letting it trail the
        AbortReq in new_recv_reqs and enter the scheduler."""
        receiver = _abort_test_receiver()
        waiting_req = _completing_waiting_req(SimpleNamespace(rid="r"))
        receiver.waiting_list = [waiting_req]
        receiver.waiting_by_rid = {"r": waiting_req}
        abort = AbortReq(rid="r")

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs = receiver._process_waiting_requests([abort], None)

        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(len(receiver.aborted), 1)
        self.assertIs(receiver.aborted[0].recv_req, waiting_req.recv_req)
        self.assertEqual(receiver.aborted[0].finished_reason.message, "Aborted by user")
        self.assertEqual(
            receiver.aborted[0].finished_reason.status_code, HTTPStatus.BAD_REQUEST
        )
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_an_abort_batched_after_its_request_stops_the_request(self):
        """A request and its AbortReq read in one batch: the request starts
        waiting, then the AbortReq after it must abort it before it receives its
        embeddings in the same tick and trails the AbortReq into the scheduler."""
        receiver = _empty_abort_receiver()
        recv_req = Mock(
            spec=TokenizedGenerateReqInput,
            rid="r",
            need_wait_for_mm_inputs=True,
            encoder_urls=["http://encoder"],
        )
        started = []

        def waiting_cls(*, rid, recv_req, **kwargs):
            waiting_req = _completing_waiting_req(recv_req)
            waiting_req.send_encode_request = Mock()
            started.append(waiting_req)
            return waiting_req

        abort = AbortReq(rid="r")

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs = receiver._process_waiting_requests(
                [recv_req, abort], waiting_cls
            )

        self.assertEqual(len(started), 1)
        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(len(receiver.aborted), 1)
        self.assertIs(receiver.aborted[0].recv_req, recv_req)
        self.assertEqual(receiver.aborted[0].finished_reason.message, "Aborted by user")
        self.assertEqual(
            receiver.aborted[0].finished_reason.status_code, HTTPStatus.BAD_REQUEST
        )
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_an_abort_applies_only_to_requests_received_before_it(self):
        """With [abort_all, new_request] in one poll, the new request must keep
        waiting for its embeddings; the forwarded AbortReq reaching the
        scheduler must not abort it a second time."""
        receiver = _empty_abort_receiver()
        recv_req = Mock(
            spec=TokenizedGenerateReqInput,
            rid="new",
            need_wait_for_mm_inputs=True,
            encoder_urls=["http://encoder"],
        )

        def waiting_cls(*, rid, recv_req, **kwargs):
            waiting_req = _completing_waiting_req(recv_req)
            waiting_req.start_time = time.time()
            waiting_req._try_recv_mm_data = lambda: None
            waiting_req.send_encode_request = Mock()
            return waiting_req

        abort = AbortReq(abort_all=True)

        with patch("torch.distributed.all_reduce"):
            new_recv_reqs = receiver._process_waiting_requests(
                [abort, recv_req], waiting_cls
            )
        scheduler = SimpleNamespace(
            mm_receiver=receiver,
            request_lists=lambda: {},
            collect_inflight_reqs=lambda: [],
        )
        for req in new_recv_reqs:
            Scheduler.abort_request(scheduler, req)

        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(receiver.aborted, [])
        self.assertEqual(len(receiver.waiting_list), 1)
        self.assertEqual(
            receiver.waiting_list[0].status, WaitingMMRequestStatus.PENDING
        )


def _abort_test_receiver():
    receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
    receiver.recv_timeout = 10.0
    receiver.tp_size = 1
    receiver.tp_group = SimpleNamespace(cpu_group=None)
    receiver._drain_scheduler_embeddings = Mock()
    receiver.aborted = []

    def create_req(recv_req):
        req = SimpleNamespace(
            recv_req=recv_req, return_logprob=False, finished_reason=None
        )
        req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
        return req

    receiver.create_req = create_req
    receiver.scheduler = SimpleNamespace(
        request_retirer=SimpleNamespace(retire_unadmitted=receiver.aborted.append)
    )
    return receiver


def _empty_abort_receiver():
    receiver = _abort_test_receiver()
    receiver.waiting_list = []
    receiver.waiting_by_rid = {}
    receiver.mm_processor = None
    receiver.model_type = None
    receiver.hostname = "localhost"
    receiver.scheduler_recv_socket = None
    receiver.scheduler_context = None
    receiver.scheduler_embedding_port = 0
    return receiver


def _completing_waiting_req(recv_req):
    """A waiting request that receives its embeddings on its first receive
    attempt unless it was failed first."""
    waiting_req = SimpleNamespace(
        rid=recv_req.rid,
        recv_req=recv_req,
        start_time=0.0,
        status=WaitingMMRequestStatus.PENDING,
        error_msg=None,
        error_code=None,
        release_resources=Mock(),
        close_recv_socket=Mock(),
    )

    def fail_and_release(error_msg, error_code=None):
        waiting_req.error_msg = error_msg
        waiting_req.error_code = error_code
        waiting_req.status = WaitingMMRequestStatus.FAIL
        waiting_req.release_resources()
        waiting_req.close_recv_socket()

    def recv():
        if waiting_req.status == WaitingMMRequestStatus.PENDING:
            waiting_req.status = WaitingMMRequestStatus.SUCCESS

    waiting_req._fail_and_release = fail_and_release
    waiting_req._try_recv_mm_data = recv
    return waiting_req


class _DummyMMProcessor:
    """Minimal processor returning a MultimodalProcessorOutput with views into embeddings."""

    prefer_tokenized_input = False

    def __init__(self, num_items: int = 1):
        self.num_items = num_items

    def get_validated_mm_data(self, prompt, embeddings, **kwargs):
        img_emb = embeddings[Modality.IMAGE]
        tokens_per_item = img_emb.shape[0] // self.num_items
        items = []
        for idx in range(self.num_items):
            start = idx * tokens_per_item
            end = start + tokens_per_item
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    precomputed_embeddings=img_emb[start:end],
                    offsets=[(start, end - 1)],
                )
            )
        return MultimodalProcessorOutput(
            input_ids=list(range(img_emb.shape[0])),
            mm_items=items,
        )


class TestEmbeddingFrames(CustomTestCase):
    @staticmethod
    def frames(rid, index, count, value):
        embedding = torch.full((2, 4), float(value))
        part = EmbeddingData(
            f"{rid}_local_part_{index}",
            count,
            index,
            torch.tensor([[1, 1, 2]]),
            Modality.IMAGE,
            embedding,
        )
        return [part.encode_metadata(), embedding.numpy()]

    @staticmethod
    def waiting_request(rid, ctx, request_cls, **kwargs):
        req = SimpleNamespace(
            rid=rid,
            num_items_assigned={Modality.IMAGE: [1, 1]},
            input_text="",
            input_ids=[],
            token_indices_to_pool=None,
            mm_routing_labels=None,
            mm_inputs=None,
        )
        return request_cls(
            rid=rid,
            recv_req=req,
            mm_processor=_DummyMMProcessor(),
            encoder_urls=["http://encoder0", "http://encoder1"],
            model_type=None,
            host_name="localhost",
            receive_count=1,
            zmq_context=ctx,
            embedding_port=1,
            **kwargs,
        )

    def test_shared_socket_routes_once_and_preserves_part_order(self):
        # the client rid itself may contain the suffix used for part routing
        rid = "image_local_part_7"
        with (
            zmq.Context() as ctx,
            ctx.socket(zmq.PULL) as pull,
            ctx.socket(zmq.PUSH) as push,
        ):
            pull.bind("inproc://embedding")
            push.connect("inproc://embedding")
            good = self.waiting_request(rid, ctx, WaitingZmqRequest)
            bad = self.waiting_request("bad", ctx, WaitingZmqRequest)
            receiver = SimpleNamespace(
                scheduler_recv_socket=pull, waiting_by_rid={rid: good, "bad": bad}
            )
            push.send_multipart(self.frames(rid, 1, 2, 1))
            # a broken result must fail only its owner, even between two good parts
            push.send_multipart([*self.frames("bad", 0, 2, 9), b"extra"])
            push.send_multipart(self.frames(rid, 0, 2, 0))
            with patch.object(
                EmbeddingData, "decode_metadata", wraps=EmbeddingData.decode_metadata
            ) as decode:
                MMReceiverHTTP._drain_scheduler_embeddings(receiver)
            self.assertEqual(bad.status, WaitingMMRequestStatus.FAIL)
            self.assertIsNone(bad.recv_req.mm_inputs)
            self.assertEqual(good.status, WaitingMMRequestStatus.SUCCESS)
            self.assertEqual(decode.call_count, 3)
            torch.testing.assert_close(
                good.recv_req.mm_inputs.mm_items[0].precomputed_embeddings,
                torch.cat([torch.zeros(2, 4), torch.ones(2, 4)]),
            )

    def test_mooncake_ack_matches_reserved_part(self):
        # two differently sized parts share a single landing buffer
        tensors = [torch.ones(2, 4), torch.full((3, 4), 2.0)]

        async def post(url, *, json):
            index = json["part_idx"]
            tensor = tensors[index]
            if url.endswith("/scheduler_receive_meta_data"):
                return SimpleNamespace(
                    status=200,
                    json=AsyncMock(
                        return_value={
                            **json,
                            "embedding_len": tensor.shape[0],
                            "embedding_dim": tensor.shape[1],
                            "embedding_size": tensor.nbytes,
                        }
                    ),
                )
            self.assertTrue(url.endswith("/send"))
            buffer = waiting.embeddings_buffer
            offset = json["buffer_address"] - buffer.data_ptr()
            buffer[offset : offset + tensor.nbytes].view(tensor.dtype).copy_(
                tensor.flatten()
            )
            return SimpleNamespace(status=200)

        for case, tensor, count, extra in (
            ("same bytes, transposed shape", tensors[1].T, 2, []),
            ("wrong byte count", tensors[1].half(), 2, []),
            ("wrong part count", tensors[1], 3, []),
            ("extra frame", tensors[1], 2, [b"extra"]),
            ("valid", tensors[1], 2, []),
        ):
            with self.subTest(case=case), zmq.Context() as ctx:
                pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=256)
                waiting = self.waiting_request(
                    "r",
                    ctx,
                    WaitingRDMARequest,
                    embedding_pool=pool,
                    embeddings_engine=SimpleNamespace(session_id="test"),
                    device_type="cpu",
                    dtype=torch.float32,
                )
                with patch("aiohttp.ClientSession.post", AsyncMock(side_effect=post)):
                    asyncio.run(waiting._pull_meta_and_receive_embedding())

                # the first arrival must match its own reservation before assembly
                second = EmbeddingData(
                    "r_local_part_1",
                    count,
                    1,
                    torch.tensor([[1, 1, 3]]),
                    Modality.IMAGE,
                    tensor,
                )
                waiting.consume_parts([second.encode_metadata(), *extra])
                if case == "valid":
                    self.assertEqual(waiting.status, WaitingMMRequestStatus.PENDING)
                    first, _ = self.frames("r", 0, 2, 1)
                    waiting.consume_parts([first])
                    self.assertEqual(waiting.status, WaitingMMRequestStatus.SUCCESS)
                    torch.testing.assert_close(
                        waiting.recv_req.mm_inputs.mm_items[0].precomputed_embeddings,
                        torch.cat(tensors),
                    )
                    waiting.release_resources()
                else:
                    self.assertEqual(waiting.status, WaitingMMRequestStatus.FAIL)
                    self.assertIsNone(waiting.recv_req.mm_inputs)
                # a rejected acknowledgement must leave the entire slot reusable
                self.assertIsNotNone(pool.try_alloc(pool.size_bytes))

    def test_tokenizer_requires_one_matching_payload(self):
        async def receive(frames):
            with (
                zmq.asyncio.Context() as ctx,
                ctx.socket(zmq.PULL) as pull,
                ctx.socket(zmq.PUSH) as push,
            ):
                pull.bind("inproc://embedding")
                push.connect("inproc://embedding")
                await push.send_multipart(frames)
                return await asyncio.wait_for(
                    MMReceiverHTTP._recv_mm_data(
                        SimpleNamespace(model_type=None),
                        "r",
                        pull,
                        _DummyMMProcessor(),
                        "",
                    ),
                    timeout=5,
                )

        header, data = self.frames("r", 0, 1, 2)
        result = asyncio.run(receive([header, data]))
        torch.testing.assert_close(
            result.mm_items[0].precomputed_embeddings, torch.full((2, 4), 2.0)
        )
        for frames in ([header], [header, data, b"extra"], [header, data[:1]]):
            with self.subTest(frame_count=len(frames)):
                self.assertIsNone(asyncio.run(receive(frames)))


def _make_rdma_waiting_req(
    pool: EmbeddingPool,
    *,
    fill_val: int,
    num_tokens: int = 64,
    hidden_size: int = 128,
    num_items: int = 1,
) -> tuple[WaitingRDMARequest, int, int]:
    nbytes = num_tokens * hidden_size * 2  # bfloat16
    view, addr, slot_id = pool.alloc(nbytes)
    view.fill_(fill_val)
    part = EmbeddingData(
        req_id=f"rid_{fill_val}",
        num_parts=1,
        part_idx=0,
        grid_dim=torch.tensor([[1, 2, 2]]),
        modality=Modality.IMAGE,
        embedding_shape=[num_tokens, hidden_size],
        dtype=torch.bfloat16,
    )
    req = WaitingRDMARequest.__new__(WaitingRDMARequest)
    req.rid = f"rid_{fill_val}"
    req.recv_req = SimpleNamespace(
        rid=req.rid,
        input_text="",
        input_ids=[],
        token_indices_to_pool=None,
        mm_inputs=None,
        mm_routing_labels=None,
    )
    req.mm_processor = _DummyMMProcessor(num_items=num_items)
    req.dtype = torch.bfloat16
    req.embedding_pool = pool
    req.embeddings_buffer = view
    req._pool_slot_id = slot_id
    req._mm_finalizer = None
    req.registration_future = None
    req.recv_socket = None
    req._buffer_lock = threading.Lock()
    req._terminal = False
    req._receive_running = False
    req.status = WaitingMMRequestStatus.PENDING
    req.recv_embedding_data = MultiModalEmbeddingData.from_embedding_data(part)
    return req, addr, slot_id


def _take_mm_inputs(req):
    # The scheduler drops the processor output before prefill runs.
    inputs = MultimodalInputs.from_processor_output(
        req.recv_req.mm_inputs, requires_mm_token_modalities=False
    )
    req.recv_req.mm_inputs = None
    return inputs


class TestEmbeddingPoolSlotLifetime(CustomTestCase):
    def test_rdma_slot_survives_from_processor_output_until_release_features(self):
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=1024 * 1024)
        req1, addr1, slot1 = _make_rdma_waiting_req(pool, fill_val=7)

        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())
        self.assertEqual(req1.status, WaitingMMRequestStatus.SUCCESS)
        self.assertIn(slot1, pool._inflight)

        mm_inputs1 = _take_mm_inputs(req1)
        del req1
        gc.collect()

        self.assertIn(slot1, pool._inflight)
        self.assertNotIn(
            "_embedding_pool_lease", mm_inputs1.mm_items[0].model_specific_data
        )

        # Concurrent allocation must get a disjoint segment and never overwrite req1.
        view2, addr2, slot2 = pool.alloc(64 * 128 * 2)
        view2.fill_(15)
        self.assertNotEqual(addr1, addr2)
        self.assertEqual(
            mm_inputs1.mm_items[0]
            .precomputed_embeddings.view(torch.uint8)
            .unique()
            .tolist(),
            [7],
        )

        # Explicit request completion releases slot1 and clears the dangling view.
        mm_inputs1.release_features()
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)
        self.assertIsNone(mm_inputs1.mm_items[0].precomputed_embeddings)

        # Freed segment can now be reused by a later allocation.
        _, addr3, slot3 = pool.alloc(64 * 128 * 2)
        self.assertEqual(addr3, addr1)
        pool.release(slot2)
        pool.release(slot3)

    def test_rdma_slot_survives_receive_budget_materialize(self):
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=1024 * 1024)
        req1, addr1, slot1 = _make_rdma_waiting_req(pool, fill_val=9)
        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())

        budget = ReceiveFeatureBudget(gpu_budget_bytes=1024 * 1024, device_index=0)
        mm_inputs1 = budget.materialize(
            req1.recv_req.mm_inputs, requires_mm_token_modalities=False
        )
        req1.recv_req.mm_inputs = mm_inputs1
        del req1
        gc.collect()

        self.assertIn(slot1, pool._inflight)
        view2, addr2, slot2 = pool.alloc(64 * 128 * 2)
        view2.fill_(22)
        self.assertNotEqual(addr1, addr2)
        self.assertEqual(
            mm_inputs1.mm_items[0]
            .precomputed_embeddings.view(torch.uint8)
            .unique()
            .tolist(),
            [9],
        )

        mm_inputs1.release_features()
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)
        pool.release(slot2)

    def test_zmq_staged_slot_survives_from_processor_output(self):
        slot_bytes = 64 * 128 * 2
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=slot_bytes * 2)
        # Occupy the entire pool first so ZMQ staging hits full-pool PENDING once, then succeeds.
        _, _, blocker = pool.alloc(slot_bytes * 2)

        raw1 = torch.full((slot_bytes,), 3, dtype=torch.uint8)
        part = EmbeddingData(
            req_id="zmq_1",
            num_parts=1,
            part_idx=0,
            grid_dim=torch.tensor([[1, 2, 2]]),
            modality=Modality.IMAGE,
            embedding_shape=[64, 128],
            dtype=torch.bfloat16,
            embedding=raw1.view(torch.bfloat16).reshape(64, 128),
        )
        req = WaitingZmqRequest.__new__(WaitingZmqRequest)
        req.rid = "zmq_1"
        req.recv_req = SimpleNamespace(
            rid="zmq_1",
            input_text="",
            input_ids=[],
            token_indices_to_pool=None,
            mm_inputs=None,
            mm_routing_labels=None,
        )
        req.mm_processor = _DummyMMProcessor(num_items=1)
        req.embedding_pool = pool
        req.embeddings_buffer = None
        req._pool_slot_id = None
        req._mm_finalizer = None
        req.registration_future = None
        req.recv_socket = None
        req._pool_full_warned = False
        req.status = WaitingMMRequestStatus.PENDING
        req.recv_embedding_data = MultiModalEmbeddingData.from_embedding_data(part)

        # Full pool keeps the request PENDING and sets _pool_full_warned once.
        self.assertFalse(req._assemble_mm_inputs_from_embeddings())
        self.assertEqual(req.status, WaitingMMRequestStatus.PENDING)
        self.assertTrue(req._pool_full_warned)

        # Freeing capacity allows the retry tick to stage and assemble.
        pool.release(blocker)
        self.assertTrue(req._assemble_mm_inputs_from_embeddings())
        self.assertEqual(len(pool._inflight), 1)
        slot1 = next(iter(pool._inflight))

        mm_inputs1 = MultimodalInputs.from_processor_output(
            req.recv_req.mm_inputs, requires_mm_token_modalities=False
        )
        req.recv_req.mm_inputs = None
        del req
        gc.collect()

        self.assertIn(slot1, pool._inflight)
        raw2 = torch.full((slot_bytes,), 19, dtype=torch.uint8)
        staged2 = pool.try_stage([raw2])
        self.assertIsNotNone(staged2)
        _, slot2 = staged2
        self.assertEqual(
            mm_inputs1.mm_items[0]
            .precomputed_embeddings.view(torch.uint8)
            .unique()
            .tolist(),
            [3],
        )

        mm_inputs1.release_features()
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)
        pool.release(slot2)

    def test_multi_item_copy_and_merge_keep_slot_until_last_consumer_releases(self):
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=1024 * 1024)
        req1, _, slot1 = _make_rdma_waiting_req(pool, fill_val=5, num_items=2)
        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())

        mm_inputs1 = _take_mm_inputs(req1)
        del req1
        gc.collect()

        # Simulate mm_utils bundled-item copy and Req.extend_image_inputs() merge.
        copied_item = copy.copy(mm_inputs1.mm_items[0])
        merged = MultimodalInputs(mm_items=[])
        merged.merge(mm_inputs1)
        del mm_inputs1
        gc.collect()
        self.assertIn(slot1, pool._inflight)

        # Releasing merged items still keeps the slot alive while copied_item holds a view.
        merged.release_features()
        gc.collect()
        self.assertIn(slot1, pool._inflight)

        # Dropping the last holder releases the shared slot.
        copied_item.release_transport_proxies()
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)

    def test_session_retained_items_leave_the_pool_at_request_finish(self):
        """A session keeps its mm_items after the request finishes; the pool slot must
        be freed anyway, and the retained embeddings must survive segment reuse."""
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=1024 * 1024)
        req1, addr1, slot1 = _make_rdma_waiting_req(pool, fill_val=13)
        rid = req1.rid
        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())
        mm_inputs1 = _take_mm_inputs(req1)
        del req1
        gc.collect()

        session_req = SimpleNamespace(
            rid=rid,
            multimodal_inputs=mm_inputs1,
            session=object(),
            finished_reason=None,
        )
        Scheduler._release_mm_inputs(None, session_req)
        gc.collect()
        self.assertIs(session_req.multimodal_inputs, mm_inputs1)
        self.assertNotIn(slot1, pool._inflight)
        item = mm_inputs1.mm_items[0]
        self.assertIsNone(item.get_embedding_pool_lease())
        self.assertFalse(item.keep_device_embedding)

        view2, addr2, slot2 = pool.alloc(64 * 128 * 2)
        self.assertEqual(addr2, addr1)
        view2.fill_(29)
        self.assertEqual(
            item.precomputed_embeddings.view(torch.uint8).unique().tolist(), [13]
        )
        pool.release(slot2)

    def test_abort_before_scheduler_releases_slot_immediately(self):
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=1024 * 1024)
        req1, _, slot1 = _make_rdma_waiting_req(pool, fill_val=11)
        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())
        self.assertIn(slot1, pool._inflight)

        req1.release_resources()
        self.assertNotIn(slot1, pool._inflight)
        # Idempotent on repeated release / GC.
        req1.release_resources()
        del req1
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)

    def test_pending_cuda_event_defers_segment_reuse_until_stream_completes(self):
        class _FakeEvent:
            def __init__(self):
                self.done = False

            def query(self) -> bool:
                return self.done

        slot_bytes = 16 * 1024
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=slot_bytes)
        req1, addr1, slot1 = _make_rdma_waiting_req(
            pool, fill_val=4, num_tokens=64, hidden_size=128
        )
        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())
        mm_inputs1 = _take_mm_inputs(req1)
        del req1

        fake_ev = _FakeEvent()
        lease = mm_inputs1.mm_items[0].get_embedding_pool_lease()
        self.assertIsNotNone(lease)
        lease.record_use(SimpleNamespace(cuda_stream=1), event=fake_ev)
        del lease

        # Release on CPU before GPU kernel finishes: slot leaves inflight but stays pending.
        mm_inputs1.release_features()
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)
        self.assertIsNone(pool.try_alloc(slot_bytes))

        # Completing the GPU event unblocks waiting alloc() and reuses the segment.
        def _complete_later():
            time.sleep(0.02)
            fake_ev.done = True

        t = threading.Thread(target=_complete_later)
        t.start()
        alloc2 = pool.alloc(slot_bytes, timeout=2.0)
        t.join()

        self.assertIsNotNone(alloc2)
        _, addr2, slot2 = alloc2
        self.assertEqual(addr2, addr1)
        pool.release(slot2)

    def test_event_query_exception_preserves_segment_until_next_reclaim(self):
        class _FlakyEvent:
            def __init__(self):
                self.calls = 0

            def query(self) -> bool:
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("transient query error")
                return True

        slot_bytes = 256
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=slot_bytes)
        _, addr1, slot1 = pool.alloc(slot_bytes)
        ev = _FlakyEvent()
        with self.assertRaises(RuntimeError):
            pool.release(slot1, use_events=[(1, ev)])

        # Segment must remain preserved in _pending_free (never lost!) and reclaim on next alloc.
        self.assertNotIn(slot1, pool._inflight)
        self.assertEqual(len(pool._pending_free), 1)
        alloc2 = pool.try_alloc(slot_bytes)
        self.assertIsNotNone(alloc2)
        _, addr2, slot2 = alloc2
        self.assertEqual(addr2, addr1)
        self.assertEqual(pool._pending_free, [])
        pool.release(slot2)

    def test_lease_invisible_to_identity_wire_encode_and_preserved_by_map_object_fields(
        self,
    ):
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=1024 * 1024)
        req1, _, slot1 = _make_rdma_waiting_req(pool, fill_val=6)
        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())
        out1 = req1.recv_req.mm_inputs
        item_with_lease = out1.mm_items[0]

        # Compare cache_key against an identical item without a pool lease.
        item_plain = MultimodalDataItem(
            modality=Modality.IMAGE,
            precomputed_embeddings=item_with_lease.precomputed_embeddings.clone(),
            offsets=list(item_with_lease.offsets),
        )
        self.assertEqual(item_with_lease.cache_key, item_plain.cache_key)
        self.assertNotIn("_embedding_pool_lease", item_with_lease.model_specific_data)

        # msgspec wire encoding ignores __dict__["_embedding_pool_lease"].
        wire_item = MultimodalDataItem(
            modality=Modality.IMAGE, offsets=list(item_with_lease.offsets)
        )
        wire_item.set_embedding_pool_lease(item_with_lease.get_embedding_pool_lease())
        encoded = msgspec.msgpack.encode(wire_item)
        decoded = msgspec.msgpack.decode(encoded, type=MultimodalDataItem)
        self.assertIsNone(decoded.get_embedding_pool_lease())

        # map_object_fields rebuild preserves lease on both items and wrapper.
        rebuilt = out1.map_object_fields(lambda vals: list(vals))
        self.assertIsNot(rebuilt, out1)
        self.assertIs(
            rebuilt.mm_items[0].get_embedding_pool_lease(),
            item_with_lease.get_embedding_pool_lease(),
        )
        del req1, out1, item_with_lease, wire_item
        gc.collect()
        self.assertIn(slot1, pool._inflight)
        # Releasing the item still keeps the slot pinned via rebuilt wrapper's lease.
        rebuilt.mm_items[0].release_transport_proxies()
        gc.collect()
        self.assertIn(slot1, pool._inflight)
        del rebuilt
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)

    def test_prepare_mm_inputs_records_lease_even_when_embed_raises(self):
        pool = EmbeddingPool(device_type="cpu", gpu_id=0, size_bytes=1024 * 1024)
        req1, _, slot1 = _make_rdma_waiting_req(pool, fill_val=8)
        rid = req1.rid
        self.assertTrue(req1._assemble_mm_inputs_from_embeddings())
        mm_inputs1 = _take_mm_inputs(req1)
        del req1

        # Simulate a non-CPU device tensor while running 0-GPU CPU test.
        call_order = []
        fake_stream = SimpleNamespace(cuda_stream=42, synchronize=Mock())

        def _record(s):
            call_order.append(("record", s))

        def _boom(**kw):
            call_order.append(("embed", None))
            raise RuntimeError("mid-batch boom")

        fake_event = SimpleNamespace(
            record=Mock(side_effect=_record), query=Mock(return_value=False)
        )
        fake_dev_mod = SimpleNamespace(
            current_stream=Mock(return_value=fake_stream),
            Event=Mock(return_value=fake_event),
        )
        fake_tensor = Mock(spec=torch.Tensor)
        fake_tensor.device = SimpleNamespace(type="cuda", index=0)
        mm_inputs1.mm_items[0].precomputed_embeddings = fake_tensor

        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: False, is_target_verify=lambda: False
            ),
            contains_mm_inputs=lambda: True,
            mm_inputs=[mm_inputs1],
            rids=[rid],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[64],
        )
        lang_model = SimpleNamespace(get_input_embeddings=lambda: Mock())

        with (
            patch("sglang.srt.managers.mm_utils.get_server_args", return_value=None),
            patch(
                "sglang.srt.managers.mm_utils.embed_mm_inputs",
                side_effect=_boom,
            ),
            patch("torch.get_device_module", return_value=fake_dev_mod),
        ):
            with self.assertRaises(RuntimeError):
                prepare_mm_inputs(
                    forward_batch=forward_batch,
                    language_model=lang_model,
                    input_ids=torch.zeros(64, dtype=torch.long),
                    kwargs={},
                )

        # Even though embed_mm_inputs raised, finally recorded the consuming stream event AFTER embed!
        fake_event.record.assert_called_once_with(fake_stream)
        self.assertEqual(call_order, [("embed", None), ("record", fake_stream)])
        mm_inputs1.release_features()
        gc.collect()
        self.assertNotIn(slot1, pool._inflight)
        self.assertEqual(len(pool._pending_free), 1)
        fake_event.query.return_value = True
        self.assertIsNotNone(pool.try_alloc(64 * 128 * 2))


class TestReceiverDPShardAndPP0(CustomTestCase):
    """Verify MMReceiverBase scopes receive_count and collectives to a single
    DP shard, and Scheduler/MetricsReporter skip mm_receiver on pp_rank > 0."""

    def _make_receiver(self, parallel, *, scheduler=True):
        disagg = SimpleNamespace(
            encoder_transfer_backend="zmq_to_scheduler",
            encoder_urls=["http://encoder:30010"],
        )
        serving = SimpleNamespace(host="127.0.0.1")
        device = SimpleNamespace(device="cpu", gpu_id=0)
        fake_sock = Mock()
        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.get_disagg",
                return_value=disagg,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.get_serving",
                return_value=serving,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.get_device",
                return_value=device,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.get_local_ip_auto",
                return_value="127.0.0.1",
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                return_value=(12345, fake_sock),
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver._ReceiveRegistrationRunner",
                return_value=Mock(),
            ),
            patch("sglang.srt.disaggregation.encoder.receiver.zmq.asyncio.Context"),
            patch("sglang.srt.disaggregation.encoder.receiver.zmq.Context"),
        ):
            receiver = MMReceiverHTTP(
                server_args=SimpleNamespace(),
                scheduler=SimpleNamespace() if scheduler else None,
            )
        receiver._drain_scheduler_embeddings = Mock()
        receiver.mm_processor = None
        receiver.model_type = None
        return receiver

    def _run_one_mm_req(self, receiver):
        recv_req = Mock(
            spec=TokenizedGenerateReqInput,
            rid="r-dp",
            need_wait_for_mm_inputs=True,
            encoder_urls=["http://encoder:30010"],
        )
        captured = {}

        def waiting_cls(*, rid, recv_req, receive_count, **kwargs):
            captured["receive_count"] = receive_count
            waiting_req = _completing_waiting_req(recv_req)
            waiting_req.send_encode_request = Mock()
            return waiting_req

        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.gather_errors",
                side_effect=lambda grp, val: [val] * grp.world_size,
            ) as mock_gather_errors,
            patch("torch.distributed.all_reduce") as mock_all_reduce,
        ):
            new_reqs, aborts = receiver._process_waiting_requests(
                [recv_req], waiting_cls
            )
        return (
            captured["receive_count"],
            new_reqs,
            aborts,
            mock_gather_errors,
            mock_all_reduce,
        )

    def test_attn_dp_scopes_receive_count_and_collectives_to_attn_tp_group(self):
        tp_group = Mock(cpu_group="tp_cpu", world_size=16)
        attn_tp_group = Mock(cpu_group="attn_tp_cpu", world_size=4)
        parallel = SimpleNamespace(
            tp_rank=0,
            tp_size=16,
            tp_group=tp_group,
            attn_dp_enabled=True,
            attn_tp_size=4,
            attn_tp_group=attn_tp_group,
            attn_cp_size=1,
            attn_cp_group=None,
        )
        receiver = self._make_receiver(parallel)
        (
            receive_count,
            new_reqs,
            aborts,
            mock_gather_errors,
            mock_all_reduce,
        ) = self._run_one_mm_req(receiver)

        self.assertEqual(receive_count, 4)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        mock_gather_errors.assert_called_once_with(attn_tp_group, None)
        mock_all_reduce.assert_called_once()
        self.assertEqual(mock_all_reduce.call_args.kwargs["group"], "attn_tp_cpu")

    def test_attn_dp_equal_tp_skips_collectives_and_sets_receive_count_one(self):
        tp_group = Mock(cpu_group="tp_cpu", world_size=2)

        class _SingleRankShardParallel:
            tp_rank = 1
            tp_size = 2
            attn_dp_enabled = True
            attn_tp_size = 1
            attn_cp_size = 1

            @property
            def attn_tp_group(self):
                raise AssertionError("attn_tp_group should not be accessed when size=1")

            @property
            def attn_cp_group(self):
                raise AssertionError("attn_cp_group should not be accessed when size=1")

        parallel = _SingleRankShardParallel()
        parallel.tp_group = tp_group
        receiver = self._make_receiver(parallel)
        with patch(
            "sglang.srt.disaggregation.encoder.receiver.torch.tensor",
            wraps=torch.tensor,
        ) as mock_tensor:
            (
                receive_count,
                new_reqs,
                aborts,
                mock_gather_errors,
                mock_all_reduce,
            ) = self._run_one_mm_req(receiver)

        self.assertEqual(receive_count, 1)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        mock_gather_errors.assert_not_called()
        mock_all_reduce.assert_not_called()
        mock_tensor.assert_not_called()

    def test_tokenizer_side_receiver_skips_scheduler_groups(self):
        class _TokenizerParallel:
            tp_size = 8
            attn_dp_enabled = True
            attn_dp_size = 2
            attn_tp_size = 2
            attn_cp_size = 2

            @property
            def tp_rank(self):
                raise AssertionError("tokenizer receiver must not read tp_rank")

            @property
            def tp_group(self):
                raise AssertionError("tokenizer receiver must not read tp_group")

            @property
            def attn_tp_group(self):
                raise AssertionError("tokenizer receiver must not read attn_tp_group")

            @property
            def attn_cp_group(self):
                raise AssertionError("tokenizer receiver must not read attn_cp_group")

        receiver = self._make_receiver(_TokenizerParallel(), scheduler=False)
        self.assertEqual(receiver.tp_size, 4)
        self.assertIsNone(receiver.tp_rank)
        self.assertIsNone(receiver.tp_group)
        self.assertEqual(receiver._sync_groups, [])

    def test_attn_dp_with_cp_merges_fail_info_and_startup_errors(self):
        tp_group = Mock(cpu_group="tp_cpu")
        attn_tp_group = Mock(cpu_group="attn_tp_cpu")
        attn_cp_group = Mock(cpu_group="attn_cp_cpu")
        parallel = SimpleNamespace(
            tp_rank=0,
            tp_size=8,
            tp_group=tp_group,
            attn_dp_enabled=True,
            attn_tp_size=2,
            attn_tp_group=attn_tp_group,
            attn_cp_size=2,
            attn_cp_group=attn_cp_group,
        )
        receiver = self._make_receiver(parallel)

        # 2D gather: attn_tp_group returns local rank + peer, attn_cp_group returns
        # local chunk + remote CP peer chunk containing the error payload.
        def fake_fail_gather(grp, val):
            if grp is attn_tp_group:
                return [val, [(None, None)]]
            if grp is attn_cp_group:
                return [val, [(None, None), ("encoder failed on remote cp rank", 502)]]
            raise AssertionError(f"unexpected group {grp}")

        waiting_req = SimpleNamespace(error_msg=None, error_code=None)
        with patch(
            "sglang.srt.disaggregation.encoder.receiver.gather_errors",
            side_effect=fake_fail_gather,
        ):
            receiver._sync_fail_info_across_tp(waiting_req)
        self.assertEqual(waiting_req.error_msg, "encoder failed on remote cp rank")
        self.assertEqual(waiting_req.error_code, 502)

        # Startup error propagation across 2D shard aborts even when local rank succeeds.
        def fake_startup_gather(grp, val):
            if grp is attn_tp_group:
                return [val, [None]]
            if grp is attn_cp_group:
                return [val, [None, "RuntimeError: peer bind failed"]]
            raise AssertionError(f"unexpected group {grp}")

        receiver.create_req = lambda req: req
        recv_req = Mock(
            spec=TokenizedGenerateReqInput,
            rid="r-startup-err",
            need_wait_for_mm_inputs=True,
            encoder_urls=["http://encoder:30010"],
        )

        def waiting_cls(*, rid, recv_req, **kwargs):
            req = _completing_waiting_req(recv_req)
            req.send_encode_request = Mock()
            return req

        with patch(
            "sglang.srt.disaggregation.encoder.receiver.gather_errors",
            side_effect=fake_startup_gather,
        ):
            new_reqs, aborts = receiver._process_waiting_requests(
                [recv_req], waiting_cls
            )
        self.assertEqual(new_reqs, [])
        self.assertEqual(len(aborts), 1)
        self.assertIn("rank 3: RuntimeError: peer bind failed", aborts[0][1])
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_attn_dp_with_cp_syncs_across_both_attn_tp_and_attn_cp_groups(self):
        tp_group = Mock(cpu_group="tp_cpu", world_size=8)
        attn_tp_group = Mock(cpu_group="attn_tp_cpu", world_size=2)
        attn_cp_group = Mock(cpu_group="attn_cp_cpu", world_size=2)
        parallel = SimpleNamespace(
            tp_rank=0,
            tp_size=8,
            tp_group=tp_group,
            attn_dp_enabled=True,
            attn_tp_size=2,
            attn_tp_group=attn_tp_group,
            attn_cp_size=2,
            attn_cp_group=attn_cp_group,
        )
        receiver = self._make_receiver(parallel)
        (
            receive_count,
            new_reqs,
            aborts,
            mock_gather_errors,
            mock_all_reduce,
        ) = self._run_one_mm_req(receiver)

        self.assertEqual(receive_count, 4)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        self.assertEqual(
            [call.args[0] for call in mock_gather_errors.call_args_list],
            [attn_tp_group, attn_cp_group],
        )
        groups_called = [
            call.kwargs["group"] for call in mock_all_reduce.call_args_list
        ]
        self.assertEqual(groups_called, ["attn_tp_cpu", "attn_cp_cpu"])

    def test_attn_dp_with_cp_consumes_reduced_statuses_across_both_groups(self):
        tp_group = Mock(cpu_group="tp_cpu", world_size=8)
        attn_tp_group = Mock(cpu_group="attn_tp_cpu", world_size=2)
        attn_cp_group = Mock(cpu_group="attn_cp_cpu", world_size=2)

        def fake_gather(grp, val):
            if grp is attn_tp_group:
                return [val, [(None, None)]]
            if grp is attn_cp_group:
                return [val, [(None, None), ("remote cp encode error", 502)]]
            raise AssertionError(f"unexpected group {grp}")

        parallel = SimpleNamespace(
            tp_rank=0,
            tp_size=8,
            tp_group=tp_group,
            attn_dp_enabled=True,
            attn_tp_size=2,
            attn_tp_group=attn_tp_group,
            attn_cp_size=2,
            attn_cp_group=attn_cp_group,
        )
        receiver = self._make_receiver(parallel)
        receiver.create_req = lambda req: req

        reqs = [
            _completing_waiting_req(SimpleNamespace(rid=rid))
            for rid in ("r-pending", "r-fail", "r-ok")
        ]
        receiver.waiting_list = list(reqs)
        receiver.waiting_by_rid = {req.rid: req for req in reqs}

        seen_tensors = []

        def fake_all_reduce(tensor, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, torch.int32)
            seen_tensors.append((group, tensor))
            if group == "attn_tp_cpu":
                self.assertEqual(
                    tensor.tolist(),
                    [
                        WaitingMMRequestStatus.SUCCESS,
                        WaitingMMRequestStatus.SUCCESS,
                        WaitingMMRequestStatus.SUCCESS,
                    ],
                )
                tensor[0] = WaitingMMRequestStatus.PENDING
            elif group == "attn_cp_cpu":
                self.assertEqual(
                    tensor.tolist(),
                    [
                        WaitingMMRequestStatus.PENDING,
                        WaitingMMRequestStatus.SUCCESS,
                        WaitingMMRequestStatus.SUCCESS,
                    ],
                )
                tensor[1] = WaitingMMRequestStatus.FAIL
            else:
                raise AssertionError(f"unexpected group {group}")

        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.gather_errors",
                side_effect=fake_gather,
            ),
            patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        ):
            new_reqs, aborts = receiver._process_waiting_requests([], None)

        self.assertEqual([g for g, _ in seen_tensors], ["attn_tp_cpu", "attn_cp_cpu"])
        self.assertIs(seen_tensors[0][1], seen_tensors[1][1])
        self.assertEqual(new_reqs, [reqs[2].recv_req])
        self.assertEqual(aborts, [(reqs[1].recv_req, "remote cp encode error", 502)])
        self.assertEqual(receiver.waiting_list, [reqs[0]])
        self.assertEqual(receiver.waiting_by_rid, {"r-pending": reqs[0]})
        reqs[0].release_resources.assert_not_called()
        reqs[1].release_resources.assert_called_once()
        reqs[1].close_recv_socket.assert_called_once()
        reqs[2].close_recv_socket.assert_called_once()

    def test_non_dp_keeps_full_tp_group(self):
        tp_group = Mock(cpu_group="tp_cpu", world_size=8)
        parallel = SimpleNamespace(
            tp_rank=0,
            tp_size=8,
            tp_group=tp_group,
            attn_dp_enabled=False,
            attn_tp_size=1,
            attn_tp_group=Mock(cpu_group="attn_tp_cpu", world_size=1),
            attn_cp_size=8,
            attn_cp_group=Mock(cpu_group="attn_cp_cpu", world_size=8),
        )
        receiver = self._make_receiver(parallel)
        (
            receive_count,
            new_reqs,
            aborts,
            mock_gather_errors,
            mock_all_reduce,
        ) = self._run_one_mm_req(receiver)

        self.assertEqual(receive_count, 8)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        mock_gather_errors.assert_called_once_with(tp_group, None)
        mock_all_reduce.assert_called_once()
        self.assertEqual(mock_all_reduce.call_args.kwargs["group"], "tp_cpu")

    def test_scheduler_init_disaggregation_only_creates_mm_receiver_on_pp0(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        for backend in ("zmq_to_scheduler", "mooncake"):
            for pp_rank, should_create in ((0, True), (1, False)):
                sched = SimpleNamespace(
                    disaggregation_mode=DisaggregationMode.NULL,
                    server_args=SimpleNamespace(),
                    model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=None),
                    _abort_prefill_transfer=Mock(),
                    _abort_decode_prealloc=Mock(),
                    _abort_decode_transfer=Mock(),
                    draft_worker=None,
                    spec_algorithm=SimpleNamespace(
                        carries_draft_hidden_states=lambda: False
                    ),
                )
                disagg = SimpleNamespace(
                    language_only=True,
                    encoder_transfer_backend=backend,
                    disaggregation_transfer_backend="mooncake",
                )
                parallel = SimpleNamespace(pp_rank=pp_rank)
                with (
                    patch(
                        "sglang.srt.managers.scheduler.get_disagg", return_value=disagg
                    ),
                    patch(
                        "sglang.srt.managers.scheduler.get_parallel",
                        return_value=parallel,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler.create_mm_receiver",
                        return_value="fake_receiver",
                    ) as mock_create,
                ):
                    Scheduler.init_disaggregation(sched)
                if should_create:
                    mock_create.assert_called_once()
                    self.assertEqual(sched.mm_receiver, "fake_receiver")
                else:
                    mock_create.assert_not_called()
                    self.assertIsNone(sched.mm_receiver)

    def test_metrics_reporter_handles_missing_and_none_mm_receiver(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler_components.metrics_reporter import (
            PrefillStats,
            SchedulerMetricsReporter,
        )

        def make_reporter(scheduler_kwargs):
            scheduler = SimpleNamespace(
                device="cuda",
                disaggregation_mode=DisaggregationMode.NULL,
                waiting_queue=[],
                forward_ct=1,
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
                kv_events_publisher=SimpleNamespace(
                    emit_kv_metrics=Mock(),
                    publish_kv_events=Mock(),
                ),
                pool_stats_observer=SimpleNamespace(
                    get_pool_stats=lambda: SimpleNamespace(
                        get_prefill_usage_msg_parts=lambda: [],
                        get_decode_usage_msg_parts=lambda: [],
                    )
                ),
                **scheduler_kwargs,
            )
            metrics_ctx = SimpleNamespace(
                enable_metrics=False,
                is_stats_logging_rank=True,
                current_scheduler_metrics_enabled=False,
            )
            parallel = SimpleNamespace(
                attn_dp_rank=0,
                attn_tp_rank=0,
                attn_cp_rank=0,
                pp_rank=0,
                pp_size=1,
            )
            observability = SimpleNamespace(
                decode_log_interval=1,
                enable_forward_pass_metrics=False,
            )
            from sglang.srt.environ import envs

            with (
                envs.SGLANG_LOG_SCHEDULER_STATUS_TARGET.override(""),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
                    False,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.get_parallel",
                    return_value=parallel,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.get_observability",
                    return_value=observability,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.time.perf_counter",
                    return_value=0.0,
                ),
            ):
                return SchedulerMetricsReporter(
                    scheduler=scheduler,
                    metrics_collector_context=metrics_ctx,
                    metrics_collector=None,
                )

        batch = SimpleNamespace(reqs=[], forward_iter=1)
        prefill_stats = PrefillStats(
            log_input_tokens=4,
            log_hit_tokens=0,
            new_token_ratio=1.0,
            num_running_reqs=SimpleNamespace(total=0),
            num_new_seqs=1,
        )

        cases = [
            # language_only=False short-circuits before encoder_transfer_backend or mm_receiver.
            (
                SimpleNamespace(language_only=False),
                {},
                False,
            ),
            # Missing mm_receiver attribute with EPD active falls back via getattr without raising.
            (
                SimpleNamespace(
                    language_only=True, encoder_transfer_backend="zmq_to_scheduler"
                ),
                {},
                False,
            ),
            # Non-zmq_to_scheduler backend omits waiting-image-req even when mm_receiver is present.
            (
                SimpleNamespace(
                    language_only=True, encoder_transfer_backend="mooncake"
                ),
                {"mm_receiver": SimpleNamespace(waiting_list=[object()])},
                False,
            ),
            # pp_rank > 0: language_only=True with mm_receiver=None omits waiting-image-req.
            (
                SimpleNamespace(
                    language_only=True, encoder_transfer_backend="zmq_to_scheduler"
                ),
                {"mm_receiver": None},
                False,
            ),
            # pp_rank == 0: language_only=True with active mm_receiver logs waiting-image-req.
            (
                SimpleNamespace(
                    language_only=True, encoder_transfer_backend="zmq_to_scheduler"
                ),
                {"mm_receiver": SimpleNamespace(waiting_list=[object(), object()])},
                True,
            ),
        ]

        for disagg, scheduler_kwargs, expect_waiting_image_req in cases:
            reporter = make_reporter(scheduler_kwargs)
            with (
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
                    False,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.RECORD_STEP_TIME",
                    False,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.get_disagg",
                    return_value=disagg,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.time.perf_counter",
                    return_value=10.0,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.metrics_reporter.logger.info"
                ) as mock_log,
            ):
                reporter.report_prefill_stats(
                    batch, prefill_stats, can_run_cuda_graph=False
                )
                reporter.report_decode_stats(
                    can_run_cuda_graph=False, running_batch=batch
                )

            self.assertEqual(mock_log.call_count, 2)
            for call in mock_log.call_args_list:
                msg = call.args[0]
                if expect_waiting_image_req:
                    self.assertIn("waiting-image-req: 2,", msg)
                else:
                    self.assertNotIn("waiting-image-req:", msg)


if __name__ == "__main__":
    unittest.main()
