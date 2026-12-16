"""Unit tests for the encode-disaggregation receiver."""

import asyncio
import base64
import copy
import gc
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import msgspec
import torch
import zmq
import zmq.asyncio

from sglang.srt.disaggregation.encoder.affinity import (
    EncoderAffinityRouter,
    image_affinity_key,
    needs_inline_image_hash,
    rendezvous_order,
)
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    EmbeddingPool,
    MMReceiverBase,
    MMReceiverHTTP,
    MultiModalEmbeddingData,
    WaitingMMRequestStatus,
    WaitingRDMARequest,
    WaitingZmqRequest,
)
from sglang.srt.environ import envs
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


class _EncoderResponse:
    """Network boundary usable by both await post() and async with post()."""

    def __init__(self, status=200, headers=None):
        self.status = status
        self.headers = (
            headers
            if headers is not None
            else {
                "X-SGLang-Encoder-Pending": "0",
                "X-SGLang-Encoder-Queue-Wait-Ms": "0",
            }
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def __await__(self):
        return self.__aenter__().__await__()

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    async def text(self):
        return "OK" if self.status < 400 else f"HTTP {self.status}"


class TestEncoderAffinity(CustomTestCase):
    def setUp(self):
        self.key = image_affinity_key({"content_hash": "image"})
        self.configure_encoders(2)

    def configure_encoders(self, count):
        self.now = 0.0
        self.urls = [f"http://e{index}" for index in range(count)]
        self.router = EncoderAffinityRouter(4, 50.0, 2.0, 10.0, lambda: self.now)
        order = rendezvous_order(self.key, self.urls)
        self.first, self.second = order[:2]
        for url in self.urls:
            self.sample(url)
        return order

    def keys_for_order(self, order, count=1):
        keys = []
        for index in range(2048):
            key = image_affinity_key({"content_hash": f"hot-{index}"})
            if rendezvous_order(key, self.urls) == order:
                keys.append(key)
                if len(keys) == count:
                    return keys
        self.fail(f"Could not construct {count} hot keys with order {order}")

    def sample(self, url, pending=0, wait=0, *, elapsed_ms=None):
        headers = {
            "X-SGLang-Encoder-Pending": str(pending),
            "X-SGLang-Encoder-Queue-Wait-Ms": str(wait),
        }
        started_at = None if elapsed_ms is None else self.now - elapsed_ms / 1000.0
        self.router.observe_headers(url, headers, request_started_at=started_at)

    def select(self):
        return self.router.select([self.key], self.urls, [self.second])[0]

    def receiver(self):
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.affinity_router = self.router
        receiver.encode_urls = self.urls.copy()
        receiver.host = "prefill"
        return receiver

    def tokenizer_receiver(self):
        receiver = self.receiver()
        receiver.context = object()
        receiver.recv_timeout = 2
        receiver.encode_urls = [self.first, self.second]
        request = SimpleNamespace(
            image_data=[{"url": "https://image", "content_hash": "image"}],
            video_data=None,
            audio_data=None,
            mm_content_hashes=None,
        )
        return receiver, request

    def test_content_key_normalizes_base64_and_parameter_order(self):
        encoded = base64.b64encode(b"image bytes").decode()
        raw = {"url": encoded, "size": {"width": 32, "height": 16}}
        inline = {
            "url": f"data:image/png;base64,{encoded}",
            "size": {"height": 16, "width": 32},
        }
        self.assertEqual(image_affinity_key(raw), image_affinity_key(inline))
        self.assertEqual(
            image_affinity_key(raw),
            image_affinity_key(dict(raw, url=encoded[:4] + "\n" + encoded[4:])),
        )
        inline["size"]["width"] = 64
        self.assertNotEqual(image_affinity_key(raw), image_affinity_key(inline))
        explicit = {"url": "https://signed/image?token=a", "content_hash": "same"}
        refreshed = dict(explicit, url="https://signed/image?token=b")
        self.assertEqual(image_affinity_key(explicit), image_affinity_key(refreshed))
        for source in ("https://unhashed/image", "bad base64!", "data:image/png,abc"):
            with self.subTest(source=source):
                self.assertIsNone(image_affinity_key({"url": source}))
        self.assertIsNone(image_affinity_key(dict(explicit, option=object())))

    def test_explicit_content_hash_matches_inline_image_affinity(self):
        payload = b"same encoded image bytes"
        encoded = base64.b64encode(payload).decode()
        digest = hashlib.sha256(payload).hexdigest()
        inline = {"url": encoded, "detail": "auto"}
        key = image_affinity_key(inline)
        for source in (encoded, f"data:image/png;base64,{encoded}", "https://image"):
            for hex_digest in (digest, digest.upper()):
                with self.subTest(source=source, digest=hex_digest):
                    explicit = dict(
                        inline, url=source, content_hash="sha256:" + hex_digest
                    )
                    self.assertEqual(key, image_affinity_key(explicit))
                    self.assertEqual(
                        rendezvous_order(key, self.urls),
                        rendezvous_order(image_affinity_key(explicit), self.urls),
                    )
        self.assertNotEqual(key, image_affinity_key(dict(inline, detail="high")))
        self.assertNotEqual(
            key,
            image_affinity_key(dict(inline, content_hash="sha256:" + "0" * 64)),
        )

    def test_unordered_endpoint_lists_and_membership_changes(self):
        order = self.configure_encoders(4)
        for urls in (self.urls[::-1], self.urls[1:] + self.urls[:1]):
            with self.subTest(urls=urls):
                other_prefill = EncoderAffinityRouter(4, 50, 2, 10, lambda: self.now)
                for url in urls:
                    other_prefill.observe_headers(url, _EncoderResponse().headers)
                self.assertEqual(rendezvous_order(self.key, urls), order)
                self.assertEqual(
                    other_prefill.select([self.key], urls, [self.second]),
                    self.router.select([self.key], self.urls, [self.second]),
                )
        self.assertEqual(
            rendezvous_order(self.key, self.urls + [self.urls[0] + "/"]),
            order,
        )
        remaining = [url for url in self.urls if url != self.first]
        self.assertEqual(rendezvous_order(self.key, remaining), order[1:])

    def test_independent_prefills_ignore_python_hash_seed(self):
        self.configure_encoders(4)
        script = (
            "import json, sys; "
            "from sglang.srt.disaggregation.encoder.affinity import rendezvous_order; "
            "print(json.dumps([rendezvous_order(str(i), json.loads(sys.argv[1])) "
            "for i in range(16)]))"
        )
        results = []
        for seed, urls in (("1", self.urls), ("42", self.urls[::-1])):
            response = subprocess.run(
                [sys.executable, "-c", script, json.dumps(urls)],
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            results.append(json.loads(response.stdout))
        self.assertEqual(results[0], results[1])
        self.assertTrue(all(len(order) == 4 for order in results[0]))

    def test_overload_requires_both_watermark_and_load_difference(self):
        self.sample(self.first, pending=8)
        self.sample(self.second, pending=6)
        self.assertEqual(self.select(), self.first)
        self.sample(self.first, pending=3)
        self.sample(self.second)
        self.assertEqual(self.select(), self.first)
        self.sample(self.first, pending=8)
        self.assertEqual(self.select(), self.second)

    def test_queue_wait_and_local_inflight_can_trigger_overflow(self):
        self.sample(self.first, wait=100)
        self.assertEqual(self.select(), self.second)
        self.sample(self.first)
        for _ in range(4):
            self.router.start_request(self.first)
        self.assertEqual(self.select(), self.second)
        for _ in range(4):
            self.router.finish_request(self.first)
        self.assertEqual(self.select(), self.first)

    def test_hysteresis_does_not_flap_near_high_watermark(self):
        self.sample(self.first, pending=8)
        self.assertEqual(self.select(), self.second)
        for pending in (3, 4, 3):
            self.sample(self.first, pending=pending)
            self.assertEqual(self.select(), self.second)
        self.sample(self.first, pending=1)
        self.assertEqual(self.select(), self.first)
        self.sample(self.first, pending=3)
        self.assertEqual(self.select(), self.first)

    def test_feedback_decays_and_expires_back_to_primary(self):
        self.sample(self.first, pending=8)
        self.assertEqual(self.select(), self.second)
        self.now = 8.0
        self.assertEqual(self.select(), self.first)
        self.now = 10.0
        self.assertEqual(self.select(), self.first)
        self.router.record_failure(self.first)
        self.assertEqual(self.select(), self.second)
        self.now = 20.0
        self.assertEqual(self.select(), self.first)

    def test_sequential_overflow_reaches_each_later_candidate(self):
        for count in (3, 4):
            with self.subTest(encoders=count):
                order = self.configure_encoders(count)
                self.sample(order[0], pending=8)
                self.sample(order[1], pending=3)
                # Stop at the first bounded E even though later E are idle.
                self.assertEqual(self.select(), order[1])
                for index in range(1, count - 1):
                    self.sample(order[index], pending=8)
                    self.assertEqual(self.select(), order[index + 1])

    def test_uniform_overload_preserves_primary_even_after_overflow(self):
        for count in (3, 4):
            with self.subTest(encoders=count):
                order = self.configure_encoders(count)
                for url in order[:2]:
                    self.sample(url, pending=8)
                self.assertEqual(self.select(), order[2])
                for url in order:
                    self.sample(url, pending=8)
                self.assertEqual(self.select(), order[0])
                self.sample(order[0], pending=10)
                self.assertEqual(self.select(), order[0])

    def test_colliding_hot_images_use_their_later_affinity_candidates(self):
        order = self.configure_encoders(4)
        alternate_order = order[:2] + order[2:][::-1]
        keys = self.keys_for_order(order) + self.keys_for_order(alternate_order)
        for url in order[:2]:
            self.sample(url, pending=8)
        # Both hot images collide on Top-1/Top-2, then use separate cold E.
        self.assertEqual(
            self.router.select(keys, self.urls, [self.first] * 2), order[2:]
        )

    def test_projected_shard_load_relays_colliding_images_to_fourth_encoder(self):
        order = self.configure_encoders(4)
        first_key, second_key = self.keys_for_order(order, count=2)
        for url in order[:2]:
            self.sample(url, pending=8)
        # Unkeyed items keep their original E and split the hot images into
        # separate shards. Four projected shards fill the third candidate.
        keys = [first_key, None, second_key, None] * 2 + [first_key]
        self.assertEqual(
            self.router.select(keys, self.urls, [self.first] * len(keys)),
            [order[2], self.first] * 4 + [order[3]],
        )

    def test_projected_shards_add_to_existing_pending_without_double_counting(self):
        for local, remote in ((0, 3), (2, 3), (3, 2), (3, 3)):
            with self.subTest(local=local, remote=remote):
                first, second, third = self.configure_encoders(3)
                self.sample(first, pending=remote)
                for _ in range(local):
                    self.router.start_request(first)
                # A balanced legacy plan gives each E ten images. Unkeyed
                # images keep E3, separating keyed images into distinct shards.
                urls = [third, first, second]
                fallback = [url for url in urls for _ in range(10)]
                selected = self.router.select([self.key, None] * 15, urls, fallback)
                # Existing pending=3 plus one new shard reaches watermark=4.
                # The first shard still fits; the following shards overflow.
                self.assertEqual(
                    selected[:6], [first, third, second, third, second, third]
                )

    def test_feedback_decay_precedes_adding_projected_shards(self):
        for remote, age, primary_shards in ((6, 5.0, 1), (100, 10.0, 4)):
            with self.subTest(remote=remote, age=age):
                first, second, third = self.configure_encoders(3)
                self.sample(first, pending=remote)
                self.now = age
                urls = [third, first, second]
                fallback = [url for url in urls for _ in range(10)]
                selected = self.router.select([self.key, None] * 15, urls, fallback)
                # Decay only the remote sample. Newly planned shards remain
                # fully counted, including once all feedback has expired.
                self.assertEqual(
                    selected[::2][:primary_shards], [first] * primary_shards
                )
                self.assertEqual(selected[2 * primary_shards], second)

    def test_contiguous_images_count_as_one_projected_shard(self):
        first, second, _ = self.configure_encoders(3)
        self.sample(first, pending=3)
        selected = self.router.select([self.key] * 20, self.urls, [first] * 20)
        # Once the first shard fills E1's watermark, one contiguous shard at
        # E2 handles all remaining images without incrementing pending per image.
        self.assertEqual(selected, [first] + [second] * 19)

    def test_multihop_hysteresis_and_ttl_restore_primary(self):
        for count in (3, 4):
            with self.subTest(encoders=count):
                order = self.configure_encoders(count)
                for url in order[:-1]:
                    self.sample(url, pending=8)
                self.assertEqual(self.select(), order[-1])
                for pending in (3, 4, 3):
                    for url in order[:-1]:
                        self.sample(url, pending=pending)
                    self.assertEqual(self.select(), order[-1])

                # Release the last overflow hop while earlier hops stay latched.
                self.sample(order[-2], pending=1)
                self.assertEqual(self.select(), order[-2])
                self.sample(order[-2], pending=3)
                self.assertEqual(self.select(), order[-2])
                self.sample(order[-2], pending=8)
                self.assertEqual(self.select(), order[-1])

                self.now = 10.0
                self.assertEqual(self.select(), order[0])
                self.assertEqual(self.router._overflow, {})

    def test_hop_hysteresis_survives_change_of_suffix_minimum(self):
        order = self.configure_encoders(4)
        self.sample(order[0], pending=8)
        self.sample(order[1], pending=8)
        self.sample(order[2], pending=1)
        self.assertEqual(self.select(), order[2])
        # The minimum moves from E3 to E2. E0/E1 remain below the high
        # watermark, so resetting their hop hysteresis would flap back to E0.
        self.sample(order[0], pending=3)
        self.sample(order[1], pending=3)
        self.sample(order[2])
        self.sample(order[3], pending=1)
        self.assertEqual(self.select(), order[2])

    def test_hysteresis_state_is_bounded_by_endpoint_pairs_and_expires(self):
        order = self.configure_encoders(4)
        for url in order[:-1]:
            self.sample(url, pending=8)
        for index in range(512):
            key = image_affinity_key({"content_hash": f"unique-{index}"})
            self.router.select([key], self.urls, [self.first])
        allowed_hops = {(a, b) for a in self.urls for b in self.urls if a != b}
        self.assertGreater(len(self.router._overflow), 1)
        self.assertLessEqual(len(self.router._overflow), 4 * 3)
        self.assertLessEqual(set(self.router._overflow), allowed_hops)
        # Discovery churn retires hops involving the removed endpoint.
        self.urls.remove(order[1])
        self.second = rendezvous_order(self.key, self.urls)[1]
        self.select()
        self.assertTrue(all(order[1] not in hop for hop in self.router._overflow))
        self.now = 10.0
        self.assertEqual(self.select(), order[0])
        self.assertEqual(self.router._overflow, {})

    def test_unknown_later_encoder_retains_legacy_fallback(self):
        order = self.configure_encoders(4)
        self.router.observe_headers(order[-1], {})
        self.assertEqual(self.select(), self.second)
        self.sample(order[-1])
        self.assertEqual(self.select(), self.first)

    def test_legacy_or_invalid_headers_retain_random_fallback(self):
        invalid = (
            {},
            {"X-SGLang-Encoder-Pending": "1"},
            {
                "X-SGLang-Encoder-Pending": "nan",
                "X-SGLang-Encoder-Queue-Wait-Ms": "0",
            },
            {
                "X-SGLang-Encoder-Pending": "0",
                "X-SGLang-Encoder-Queue-Wait-Ms": "-1",
            },
        )
        for headers in invalid:
            with self.subTest(headers=headers):
                self.sample(self.first)
                self.router.observe_headers(self.first, headers)
                self.assertEqual(self.select(), self.second)
        self.sample(self.first)
        self.assertEqual(self.select(), self.first)

    def test_recent_failure_is_skipped_even_when_the_backup_is_busy(self):
        self.sample(self.second, pending=12)
        self.router.record_failure(self.first + "/")
        for now in (0.0, 9.99):
            self.now = now
            self.assertEqual(self.select(), self.second)
        self.now = 10.0
        self.assertEqual(self.select(), self.first)

    def test_cold_failure_is_skipped_even_without_an_affinity_key(self):
        self.router.observe_headers(self.first, {})
        self.router.record_failure(self.first)
        self.assertEqual(
            self.router.select([self.key, None, None], self.urls, [self.first] * 3),
            [self.second] * 3,
        )

    def test_rank_healthy_encoders_without_waiting_for_failed_peers(self):
        order = self.configure_encoders(3)
        self.router.observe_headers(order[-1], {})
        self.assertEqual(self.select(), self.second)
        self.router.record_failure(order[-1])
        self.assertEqual(self.select(), self.first)

    def test_all_failed_encoders_keep_fallback_until_one_recovers(self):
        fallback = [self.first, self.second]
        for url in fallback:
            self.router.record_failure(url)
        self.assertEqual(
            self.router.select([self.key, None], self.urls, fallback), fallback
        )
        self.router.observe_headers(self.second, _EncoderResponse().headers)
        self.assertEqual(
            self.router.select([self.key, None], self.urls, fallback),
            [self.second, self.second],
        )

    def test_cooldown_filters_all_modalities_before_balancing(self):
        primary, backup, failed = self.configure_encoders(3)
        receiver = self.receiver()
        self.router.record_failure(failed + "/")
        urls = [failed, backup, primary]
        for modalities in (
            [Modality.AUDIO],
            [Modality.VIDEO],
            [Modality.IMAGE, Modality.VIDEO, Modality.AUDIO],
        ):
            with (
                self.subTest(modalities=modalities),
                patch("random.shuffle", lambda _: None),
            ):
                items = [
                    {"modality": modality, "content_hash": "image"}
                    for modality in modalities
                ]
                targets, counts = receiver._plan_encoder_dispatch(items, urls)
                self.assertNotIn(failed, targets)
                # Only the image follows its hash. Video and audio retain
                # the rotating assignment over the two healthy endpoints.
                expected = receiver._assign_items_by_modality(items, 2)
                for modality in modalities:
                    self.assertEqual(sum(counts[modality]), 1)
                    target = targets[counts[modality].index(1)]
                    self.assertEqual(
                        target,
                        primary
                        if modality == Modality.IMAGE
                        else [backup, primary][expected[modality].index(1)],
                    )

    def test_audio_cooldown_preserves_fallback_and_expires(self):
        receiver = self.receiver()
        items = [{"modality": Modality.AUDIO}] * 4
        self.router.record_failure(self.first)
        self.now = 1.0
        self.router.record_failure(self.second)
        self.assertEqual(
            receiver._plan_encoder_dispatch(items, self.urls),
            (self.urls, {Modality.AUDIO: [2, 2]}),
        )
        self.now = 10.0
        self.assertEqual(
            receiver._plan_encoder_dispatch(items, self.urls),
            ([self.first], {Modality.AUDIO: [4]}),
        )

    def test_default_off_and_unsupported_inputs_preserve_original_plan(self):
        with (
            envs.SGLANG_ENABLE_ENCODER_AFFINITY.override(False),
            patch.object(MMReceiverBase, "__init__", return_value=None),
        ):
            disabled = MMReceiverHTTP(None)
        cases = (
            (disabled, self.urls, [{"modality": Modality.IMAGE, "content_hash": "x"}]),
            (
                self.receiver(),
                self.urls[:1],
                [{"modality": Modality.IMAGE, "content_hash": "x"}],
            ),
            (
                self.receiver(),
                self.urls,
                [{"modality": Modality.IMAGE, "url": "https://image"}],
            ),
            (
                self.receiver(),
                self.urls,
                [{"modality": Modality.VIDEO, "content_hash": "x"}],
            ),
        )
        for receiver, urls, items in cases:
            with self.subTest(urls=urls, items=items):
                with patch("random.shuffle", lambda values: None):
                    expected = receiver._assign_items_by_modality(items, len(urls))
                    actual_urls, counts = receiver._plan_encoder_dispatch(items, urls)
                self.assertEqual(actual_urls, urls)
                self.assertEqual(counts, expected)

    def test_single_env_switch_reuses_batch_size_and_defaults(self):
        self.assertEqual(
            {name for name in vars(type(envs)) if "ENCODER_AFFINITY" in name},
            {"SGLANG_ENABLE_ENCODER_AFFINITY"},
        )
        with (
            envs.SGLANG_ENABLE_ENCODER_AFFINITY.override(None),
            patch.object(MMReceiverBase, "__init__", return_value=None),
        ):
            envs.SGLANG_ENABLE_ENCODER_AFFINITY.clear()
            self.assertIsNone(MMReceiverHTTP(None).affinity_router)
            with envs.SGLANG_ENABLE_ENCODER_AFFINITY.override(True):
                for batch_size, expected in (
                    (None, 8),
                    (-1, 2),
                    (0, 2),
                    (1, 2),
                    (2, 2),
                    (12, 12),
                ):
                    with (
                        self.subTest(batch_size=batch_size),
                        envs.SGLANG_ENCODER_MAX_BATCH_SIZE.override(batch_size),
                    ):
                        router = MMReceiverHTTP(None).affinity_router
                        self.assertEqual(router.pending_threshold, expected)
                        self.assertEqual(router.queue_wait_threshold_ms, 150.0)
                        self.assertEqual(router.load_ratio, 2.0)
                        self.assertEqual(router.feedback_ttl, 5.0)
        with envs.SGLANG_ENCODER_MAX_BATCH_SIZE.override(None):
            envs.SGLANG_ENCODER_MAX_BATCH_SIZE.clear()
            self.assertEqual(EncoderAffinityRouter.from_env().pending_threshold, 8)

    def test_constructor_defaults_and_validation(self):
        router = EncoderAffinityRouter()
        self.assertEqual(router.pending_threshold, 8)
        self.assertEqual(router.queue_wait_threshold_ms, 150.0)
        self.assertEqual(router.load_ratio, 2.0)
        self.assertEqual(router.feedback_ttl, 5.0)
        for values in (
            (0, 50, 2, 10),
            (4, -1, 2, 10),
            (4, 50, 1, 10),
            (4, 50, 2, float("nan")),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                EncoderAffinityRouter(*values)

    def test_service_ema_subtracts_queue_wait_and_smooths_across_encoders(self):
        self.router = EncoderAffinityRouter(clock=lambda: self.now)
        self.sample(self.first, elapsed_ms=200)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 300.0)
        self.sample(self.second, wait=1000, elapsed_ms=1400)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 360.0)
        self.sample(self.first, wait=1000, elapsed_ms=1100)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 318.0)

    def test_service_ema_watermark_is_bounded_and_recovers_after_slow_sample(self):
        self.router = EncoderAffinityRouter(clock=lambda: self.now)
        self.sample(self.first, elapsed_ms=5)
        self.assertEqual(self.router.queue_wait_threshold_ms, 100.0)
        self.sample(self.second, elapsed_ms=10000)
        self.assertEqual(self.router.queue_wait_threshold_ms, 1000.0)
        for _ in range(40):
            self.sample(self.first, elapsed_ms=0)
            self.assertGreaterEqual(self.router.queue_wait_threshold_ms, 100.0)
            self.assertLessEqual(self.router.queue_wait_threshold_ms, 1000.0)
        self.assertEqual(self.router.queue_wait_threshold_ms, 100.0)

    def test_queue_snapshot_longer_than_round_trip_trains_ema_with_zero(self):
        self.router = EncoderAffinityRouter(clock=lambda: self.now)
        self.sample(self.first, elapsed_ms=200)
        # Another batch or DP rank can report a longer wait than this request.
        self.sample(self.first, wait=400, elapsed_ms=50)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 240.0)
        self.sample(self.second)
        self.assertEqual(self.select(), self.second)

    def test_untimed_feedback_and_explicit_watermarks_remain_deterministic(self):
        self.router = EncoderAffinityRouter(clock=lambda: self.now)
        self.sample(self.first, wait=10000)
        self.assertEqual(self.router.queue_wait_threshold_ms, 150.0)
        self.sample(self.second, elapsed_ms=200)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 300.0)
        self.now = 100.0
        self.sample(self.first, wait=10000)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 300.0)
        for fixed in (50.0, 150.0):
            with self.subTest(fixed=fixed):
                self.router = EncoderAffinityRouter(
                    queue_wait_threshold_ms=fixed, clock=lambda: self.now
                )
                self.sample(self.first, elapsed_ms=10000)
                self.sample(self.second, wait=1000, elapsed_ms=1001)
                self.assertEqual(self.router.queue_wait_threshold_ms, fixed)

    def test_invalid_elapsed_time_and_load_do_not_train_ema(self):
        self.router = EncoderAffinityRouter(clock=lambda: self.now)
        for elapsed_ms in (None, -1.0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(elapsed_ms=elapsed_ms):
                self.sample(self.first, elapsed_ms=elapsed_ms)
                self.assertEqual(self.router.queue_wait_threshold_ms, 150.0)
        self.sample(self.first, elapsed_ms=200)
        self.router.observe_headers(self.first, {}, request_started_at=self.now)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 300.0)
        self.sample(self.first, wait=float("nan"), elapsed_ms=10000)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 300.0)

    def test_adaptive_watermark_drives_overflow_and_recovery(self):
        self.router = EncoderAffinityRouter(pending_threshold=4, clock=lambda: self.now)
        self.sample(self.first, wait=120)
        self.sample(self.second)
        self.assertEqual(self.select(), self.first)
        self.sample(self.second, elapsed_ms=10)
        self.assertEqual(self.router.queue_wait_threshold_ms, 100.0)
        self.assertEqual(self.select(), self.second)
        self.sample(self.second, elapsed_ms=1000)
        self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 312.0)
        self.assertEqual(self.select(), self.first)

    def test_http_feedback_learns_only_successful_request_timings(self):
        async def run():
            self.router = EncoderAffinityRouter(clock=lambda: self.now)
            receiver = self.receiver()
            headers = {
                "X-SGLang-Encoder-Pending": "0",
                "X-SGLang-Encoder-Queue-Wait-Ms": "50",
            }
            responses = (
                _EncoderResponse(headers=headers),
                _EncoderResponse(400),
                _EncoderResponse(503),
                _EncoderResponse(headers={}),
            )

            async def post(url, json):
                self.now += 0.25
                return response

            session = SimpleNamespace(post=post)
            for response in responses:
                actual = await receiver._post_encode_with_feedback(
                    session, self.first, "encode", {}
                )
                self.assertIs(actual, response)
                self.assertAlmostEqual(self.router.queue_wait_threshold_ms, 300.0)

        asyncio.run(run())

    def test_burst_accounts_for_plans_before_http_tasks_run(self):
        async def run():
            receiver = self.receiver()
            image = {"modality": Modality.IMAGE, "content_hash": "image", "url": "a"}
            posted = []
            ready = asyncio.Event()
            release = asyncio.Event()

            async def post(session, url, json):
                posted.append(url.removesuffix("/encode"))
                if len(posted) == 32:
                    ready.set()
                await release.wait()
                return _EncoderResponse()

            with patch("aiohttp.ClientSession.post", post):
                tasks = [
                    asyncio.create_task(
                        receiver.encode(str(i), [image], 1234, "encode")
                    )
                    for i in range(32)
                ]
                try:
                    await asyncio.wait_for(ready.wait(), timeout=5)
                    self.assertIn(self.second, posted)
                    self.assertIn(self.first, posted)
                    self.assertEqual(sum(self.router._in_flight.values()), 32)
                    self.assertFalse(self.router._reserved)
                finally:
                    release.set()
                    await asyncio.gather(*tasks)
            self.assertFalse(self.router._in_flight)
            self.assertFalse(self.router._reserved)

        asyncio.run(run())

    def test_thread_plans_reserve_shards_and_release_on_start_failure(self):
        receiver, request = self.tokenizer_receiver()
        request.image_data *= 2
        request.rid = "r"
        threads = []

        def make_thread(**kwargs):
            threads.append(kwargs)
            return SimpleNamespace(start=lambda: None)

        with patch("threading.Thread", make_thread):
            for i in range(4):
                request.rid = str(i)
                receiver.send_encode_request(request)
        # Three contiguous pairs produce one shard each. The fourth pair
        # crosses the watermark and splits into two actual HTTP parts.
        self.assertEqual(self.router._reserved, {self.first: 4, self.second: 1})
        with patch("threading.Thread") as thread:
            thread.return_value.start.side_effect = RuntimeError("start failed")
            with self.assertRaisesRegex(RuntimeError, "start failed"):
                receiver.send_encode_request(request)
        self.assertEqual(self.router._reserved, {self.first: 4, self.second: 1})
        with patch(
            "aiohttp.ClientSession.post", AsyncMock(return_value=_EncoderResponse())
        ) as post:
            for thread in threads:
                thread["target"](*thread["args"])
        self.assertEqual(post.await_count, 5)
        self.assertFalse(self.router._reserved)
        self.assertFalse(self.router._in_flight)

    def test_unsent_parts_are_released_on_setup_error_or_cancellation(self):
        async def run():
            receiver = self.receiver()
            items = [
                {"modality": Modality.IMAGE, "content_hash": "image", "url": "a"},
                {"modality": Modality.AUDIO, "url": "b"},
            ]

            def fail_session(**kwargs):
                self.assertEqual(sum(self.router._reserved.values()), 2)
                raise RuntimeError("session failed")

            with patch("aiohttp.ClientSession", fail_session):
                with self.assertRaisesRegex(RuntimeError, "session failed"):
                    await receiver.encode("failed", items, 1234, "encode")
            self.assertFalse(self.router._reserved)

            with patch("aiohttp.ClientSession.post", new_callable=AsyncMock) as post:
                task = asyncio.create_task(
                    receiver.encode("cancel", items, 1234, "encode")
                )
                # Run encode through planning, then cancel before gather's
                # child coroutines get their first event-loop turn.
                await asyncio.sleep(0)
                self.assertEqual(sum(self.router._reserved.values()), 2)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                post.assert_not_awaited()
            self.assertFalse(self.router._reserved)
            self.assertFalse(self.router._in_flight)

        asyncio.run(run())

    def test_snapshot_preserves_image_order_and_receive_registration(self):
        order = self.configure_encoders(4)
        for url in order[:2]:
            self.sample(url, pending=8)
        receiver = self.receiver()
        hashes = {}
        for index in range(1024):
            content_hash = f"hash-{index}"
            candidates = rendezvous_order(
                image_affinity_key({"content_hash": content_hash}), self.urls
            )
            if candidates[:2] == order[:2]:
                hashes.setdefault(candidates[2], content_hash)
        first, second = order[2:]
        image_hashes = [hashes[first], hashes[first], hashes[second], hashes[first]]
        images = [
            {"url": f"https://image/{index}", "content_hash": content_hash}
            for index, content_hash in enumerate(image_hashes)
        ]
        request = SimpleNamespace(
            rid="r",
            image_data=images,
            video_data=None,
            audio_data=["audio"],
            mm_content_hashes=None,
        )
        threads = []
        posts = []

        def make_thread(**kwargs):
            threads.append(kwargs)
            return SimpleNamespace(start=lambda: None)

        def post(session, url, json):
            posts.append((url, json))
            return _EncoderResponse()

        with (
            patch("threading.Thread", make_thread),
            patch("random.shuffle", lambda values: None),
        ):
            receiver.send_encode_request(request)
        frozen = request.encoder_urls.copy()
        receiver.encode_urls[:] = ["http://replacement"]
        with patch("aiohttp.ClientSession.post", post):
            threads[0]["target"](*threads[0]["args"])
            waiting = WaitingZmqRequest.__new__(WaitingZmqRequest)
            waiting.recv_req = request
            waiting.num_items_assigned = request.num_items_assigned
            waiting.encoder_urls = frozen
            waiting.receive_count = 1
            waiting.host_name = "prefill"
            waiting.embedding_port = 1234
            waiting._start_registration = asyncio.run
            waiting.send_encode_request()
        encode = [
            (url.removesuffix("/encode"), data)
            for url, data in posts
            if url.endswith("/encode")
        ]
        registrations = [
            (url.removesuffix("/scheduler_receive_url"), data)
            for url, data in posts
            if url.endswith("/scheduler_receive_url")
        ]
        self.assertEqual(
            [(url, data["req_id"]) for url, data in encode],
            [(url, data["req_id"]) for url, data in registrations],
        )
        image_parts = [
            (url, data) for url, data in encode if data["modality"] == "IMAGE"
        ]
        self.assertEqual([url for url, _ in image_parts], [first, second, first])
        self.assertEqual(
            [
                item["content_hash"]
                for _, data in image_parts
                for item in data["mm_items"]
            ],
            image_hashes,
        )
        self.assertEqual(
            [data["part_idx"] for _, data in encode], list(range(len(encode)))
        )
        self.assertTrue(all(data["num_parts"] == len(encode) for _, data in encode))
        self.assertNotIn("http://replacement", [url for url, _ in encode])

    def test_tokenizer_receives_http_feedback_after_returning_the_zmq_result(self):
        async def run():
            for status, embedding in ((200, object()), (503, None)):
                with self.subTest(status=status):
                    self.configure_encoders(2)
                    self.router.observe_headers(self.first, {})
                    receiver, request = self.tokenizer_receiver()
                    recv_socket = Mock()
                    posted = asyncio.Event()
                    respond = asyncio.Event()
                    completed = asyncio.Event()
                    posts = []

                    async def post(session, url, json):
                        posts.append((session, url))
                        posted.set()
                        await respond.wait()
                        return _EncoderResponse(status)

                    async def receive(*args):
                        await posted.wait()
                        return embedding

                    encode = receiver.encode

                    async def track_encode(*args, **kwargs):
                        try:
                            return await encode(*args, **kwargs)
                        finally:
                            completed.set()

                    receiver._recv_mm_data = receive
                    receiver.encode = track_encode
                    with (
                        patch(
                            "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                            return_value=(1234, recv_socket),
                        ),
                        patch("aiohttp.ClientSession.post", post),
                        patch("random.shuffle", lambda values: None),
                    ):
                        result = await receiver.recv_mm_data(request, None, "")
                        self.assertIs(result, embedding)
                        self.assertFalse(completed.is_set())
                        recv_socket.close.assert_called_once_with(linger=0)
                        self.assertEqual(
                            [url for _, url in posts], [f"{self.first}/encode"]
                        )
                        respond.set()
                        await asyncio.wait_for(completed.wait(), timeout=1)

                    self.assertTrue(posts[0][0].closed)
                    fallback = self.second if status == 200 else self.first
                    self.assertEqual(
                        self.router.select([self.key], self.urls, [fallback]),
                        [self.first if status == 200 else self.second],
                    )

        asyncio.run(run())

    def test_tokenizer_receive_timeout_reroutes_the_next_request(self):
        async def run():
            receiver, request = self.tokenizer_receiver()
            receiver.recv_timeout = 0.05
            posts = []
            block = asyncio.Event()
            delivered = asyncio.Event()

            async def post(session, url, json):
                posts.append(url)
                if url == f"{self.first}/encode":
                    await block.wait()
                delivered.set()
                return _EncoderResponse()

            async def receive(*args):
                await delivered.wait()
                return "embedding"

            receiver._recv_mm_data = receive
            with (
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                    return_value=(1234, Mock()),
                ),
                patch("aiohttp.ClientSession.post", post),
            ):
                self.assertIsNone(await receiver.recv_mm_data(request, None, ""))
                self.assertEqual(set(self.router._failures), {self.first})
                self.assertFalse(self.router._in_flight)
                self.assertFalse(self.router._reserved)
                self.assertEqual(
                    await receiver.recv_mm_data(request, None, ""), "embedding"
                )
                self.assertEqual(
                    posts, [f"{self.first}/encode", f"{self.second}/encode"]
                )

        asyncio.run(run())

    def test_scheduler_timeout_routes_missing_parts_using_frozen_plan(self):
        receiver, request = self.tokenizer_receiver()
        request.rid = "timeout"
        request.encoder_urls = [self.second, self.first, self.second]
        request.num_items_assigned = {Modality.IMAGE: [1, 1, 1]}
        scheduler = self.receiver()
        scheduler.affinity_router = EncoderAffinityRouter()
        scheduler.tp_group = SimpleNamespace(cpu_group=None)
        scheduler.tp_size = 1
        scheduler.recv_timeout = 0
        aborted = []

        def create_req(recv_req):
            req = SimpleNamespace(
                rid=recv_req.rid, return_logprob=False, finished_reason=None
            )
            req.finish_outside_step = lambda reason: setattr(
                req, "finished_reason", reason
            )
            return req

        scheduler.create_req = create_req
        scheduler.scheduler = SimpleNamespace(
            request_retirer=SimpleNamespace(retire_unadmitted=aborted.append)
        )
        scheduler._drain_scheduler_embeddings = Mock()
        waiting = SimpleNamespace(
            rid=request.rid,
            recv_req=request,
            status=WaitingMMRequestStatus.PENDING,
            start_time=0,
            _try_recv_mm_data=Mock(),
            release_resources=Mock(),
            close_recv_socket=Mock(),
            recv_embedding_data=SimpleNamespace(ready_list=[True, False, True]),
        )
        scheduler.waiting_list = [waiting]
        scheduler.waiting_by_rid = {request.rid: waiting}
        with patch("torch.distributed.all_reduce"):
            new_recv_reqs = scheduler._process_waiting_requests([], None)
        self.assertEqual(new_recv_reqs, [])
        req = aborted[0]
        self.assertEqual(req.finished_reason.status_code, HTTPStatus.REQUEST_TIMEOUT)
        self.assertEqual(req.encoder_timeout_parts, [1])
        self.assertFalse(self.router._failures)
        receiver.encode_urls.reverse()
        receiver.affinity_router.record_delivery_timeout(
            request, req.encoder_timeout_parts
        )
        self.assertEqual(set(self.router._failures), {self.first})
        self.assertEqual(self.select(), self.second)

    def test_timeout_ignores_pool_wait_and_merges_missing_parts_across_tp(self):
        import threading

        scheduler = self.receiver()
        scheduler.tp_size = 1
        waiting = WaitingRDMARequest.__new__(WaitingRDMARequest)
        waiting.status = WaitingMMRequestStatus.TIMEOUT
        waiting._buffer_lock = threading.Lock()
        waiting.num_items_assigned = {Modality.IMAGE: [1, 0, 2]}
        waiting.recv_embedding_data = None
        waiting.pending_metadata = {1}
        self.assertEqual(scheduler._timeout_parts(waiting), [1])
        waiting.pending_metadata = set()
        self.assertEqual(scheduler._timeout_parts(waiting), [])
        waiting.pending_metadata = None
        self.assertEqual(scheduler._timeout_parts(waiting), [0, 1])
        waiting.recv_embedding_data = SimpleNamespace(ready_list=[True, True])
        self.assertEqual(scheduler._timeout_parts(waiting), [])
        scheduler.tp_size = 2
        scheduler.tp_group = SimpleNamespace(
            all_gather_object=Mock(return_value=[[], [1]])
        )
        waiting.status = WaitingMMRequestStatus.SUCCESS
        self.assertEqual(scheduler._timeout_parts(waiting), [1])
        scheduler.tp_group.all_gather_object.assert_called_once_with([])

    def test_tokenizer_timeout_excludes_only_delivered_parts(self):
        async def run():
            self.configure_encoders(3)
            receiver, request = self.tokenizer_receiver()
            receiver.encode_urls = self.urls.copy()
            receiver.recv_timeout = 0.05
            receiver.model_type = "qwen3_vl"
            request.image_data = [f"https://image/{i}" for i in range(3)]
            socket = Mock()
            sent = asyncio.Event()
            block = asyncio.Event()

            async def post(session, url, json):
                if json["part_idx"] == 0:
                    return _EncoderResponse()
                if json["part_idx"] == 1:
                    sent.set()
                await block.wait()

            async def recv_multipart(copy):
                await sent.wait()
                if socket.recv_multipart.call_count == 1:
                    return [b"header", bytearray(4)]
                await block.wait()

            socket.recv_multipart = AsyncMock(side_effect=recv_multipart)
            module = "sglang.srt.disaggregation.encoder.receiver"
            part = SimpleNamespace(
                part_idx=1,
                shape=(1, 1),
                dtype=torch.float32,
                error_msg=None,
                load_zmq_embedding=Mock(),
            )
            with (
                patch(f"{module}.get_zmq_socket_on_host", return_value=(1234, socket)),
                patch(f"{module}.EmbeddingData.decode_metadata", return_value=part),
                patch(f"{module}._embedding_part_matches_request", return_value=True),
                patch(
                    f"{module}._aggregate_embedding_part",
                    return_value=SimpleNamespace(ready=False),
                ),
                patch("aiohttp.ClientSession.post", post),
                patch("random.shuffle", lambda values: None),
            ):
                self.assertIsNone(await receiver.recv_mm_data(request, None, ""))
            self.assertEqual(set(self.router._failures), {self.urls[0], self.urls[2]})
            self.assertFalse(self.router._in_flight)
            self.assertFalse(self.router._reserved)

        asyncio.run(run())

    def test_tokenizer_cancels_stalled_http_at_feedback_deadline(self):
        async def run():
            for affinity_enabled in (True, False):
                with self.subTest(affinity_enabled=affinity_enabled):
                    self.router = EncoderAffinityRouter(feedback_ttl=0.01)
                    receiver, request = self.tokenizer_receiver()
                    if not affinity_enabled:
                        receiver.affinity_router = None
                    posted = asyncio.Event()
                    finished = asyncio.Event()
                    block = asyncio.Event()

                    async def blocked_post(*args, **kwargs):
                        posted.set()
                        await block.wait()

                    async def receive(*args):
                        await posted.wait()
                        return "embedding"

                    encode = receiver.encode

                    async def track_encode(*args, **kwargs):
                        try:
                            return await encode(*args, **kwargs)
                        finally:
                            finished.set()

                    receiver._recv_mm_data = receive
                    receiver.encode = track_encode
                    with (
                        patch(
                            "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                            return_value=(1234, Mock()),
                        ),
                        patch("aiohttp.ClientSession.post", blocked_post),
                    ):
                        self.assertEqual(
                            await receiver.recv_mm_data(request, None, ""), "embedding"
                        )
                        if not affinity_enabled:
                            self.assertTrue(finished.is_set())
                        await asyncio.wait_for(finished.wait(), timeout=1)

                    self.assertFalse(self.router._in_flight)
                    self.assertFalse(self.router._failures)

        asyncio.run(run())

    def test_abandoned_tokenizer_receive_cancels_the_http_dispatch(self):
        async def run():
            receiver, request = self.tokenizer_receiver()
            socket = Mock()
            posted = asyncio.Event()
            block = asyncio.Event()
            sessions = []

            async def blocked_post(session, *args, **kwargs):
                sessions.append(session)
                posted.set()
                await block.wait()

            async def blocked_receive(*args):
                await block.wait()

            receiver._recv_mm_data = blocked_receive
            with (
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                    return_value=(1234, socket),
                ),
                patch("aiohttp.ClientSession.post", blocked_post),
            ):
                receive_task = asyncio.create_task(
                    receiver.recv_mm_data(request, None, "")
                )
                await asyncio.wait_for(posted.wait(), timeout=1)
                receive_task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await receive_task

            self.assertTrue(sessions[0].closed)
            self.assertFalse(self.router._in_flight)
            self.assertFalse(self.router._failures)
            socket.close.assert_called_once_with(linger=0)

        asyncio.run(run())

    def test_http_failures_start_cooldown_and_cancellation_releases_inflight(self):
        async def run():
            receiver = self.receiver()
            for result in (
                _EncoderResponse(503),
                asyncio.TimeoutError(),
                aiohttp.ClientConnectionError(),
            ):
                self.sample(self.first)
                session = SimpleNamespace(post=AsyncMock())
                if isinstance(result, Exception):
                    session.post.side_effect = result
                    with self.assertRaises(type(result)):
                        await receiver._post_encode_with_feedback(
                            session, self.first, "encode", {}
                        )
                else:
                    session.post.return_value = result
                    await receiver._post_encode_with_feedback(
                        session, self.first, "encode", {}
                    )
                self.assertEqual(self.select(), self.second)
                self.now += 10.0
                self.assertEqual(self.select(), self.first)

            ready = asyncio.Event()

            self.router.record_failure(self.first)
            session = SimpleNamespace(
                post=AsyncMock(return_value=_EncoderResponse(400))
            )
            await receiver._post_encode_with_feedback(session, self.first, "encode", {})
            self.assertEqual(
                self.router.select([None], self.urls, [self.first]), [self.second]
            )

            session = SimpleNamespace(
                post=AsyncMock(return_value=_EncoderResponse(headers={}))
            )
            await receiver._post_encode_with_feedback(session, self.first, "encode", {})
            self.assertEqual(
                self.router.select([None], self.urls, [self.first]), [self.first]
            )
            self.assertEqual(self.select(), self.second)
            self.sample(self.first)

            async def blocked_post(*args, **kwargs):
                await ready.wait()

            session = SimpleNamespace(post=blocked_post)
            tasks = [
                asyncio.create_task(
                    receiver._post_encode_with_feedback(
                        session, self.first, "encode", {}
                    )
                )
                for _ in range(4)
            ]
            await asyncio.sleep(0)
            self.assertEqual(self.select(), self.second)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.assertEqual(self.select(), self.first)

        asyncio.run(run())

    def test_late_success_from_before_a_failure_keeps_cooldown(self):
        async def run():
            receiver = self.receiver()
            posted = asyncio.Event()
            respond = asyncio.Event()

            async def slow_success(*args, **kwargs):
                posted.set()
                await respond.wait()
                return _EncoderResponse()

            old_request = asyncio.create_task(
                receiver._post_encode_with_feedback(
                    SimpleNamespace(post=slow_success), self.first, "encode", {}
                )
            )
            await asyncio.wait_for(posted.wait(), timeout=1)
            self.now += 1
            failed = SimpleNamespace(post=AsyncMock(return_value=_EncoderResponse(503)))
            await receiver._post_encode_with_feedback(failed, self.first, "encode", {})
            respond.set()
            await asyncio.wait_for(old_request, timeout=1)
            self.assertEqual(self.select(), self.second)

            self.now += 1
            recovered = SimpleNamespace(post=AsyncMock(return_value=_EncoderResponse()))
            await receiver._post_encode_with_feedback(
                recovered, self.first, "encode", {}
            )
            self.assertEqual(self.select(), self.first)

        asyncio.run(run())

    def test_async_encode_offloads_inline_hashing_without_blocking_event_loop(self):
        encoded = base64.b64encode(b"inline-image-payload").decode()
        inline_item = {
            "url": f"data:image/png;base64,{encoded}",
            "modality": Modality.IMAGE,
            "detail": "auto",
            "content_hash": None,
        }
        expected_key = image_affinity_key(inline_item)
        expected_url = rendezvous_order(expected_key, self.urls)[0]

        async def run():
            receiver = self.receiver()
            loop_thread = threading.get_ident()
            entered = threading.Event()
            release = threading.Event()
            seen_threads = []
            dispatched = []

            def blocking_key(item):
                seen_threads.append(threading.get_ident())
                entered.set()
                release.wait(timeout=2.0)
                return image_affinity_key(item)

            async def fake_dispatch_http(
                req_id,
                mm_data,
                embedding_port,
                endpoint_encode,
                num_items_assigned,
                effective_urls,
                *args,
            ):
                dispatched.append((effective_urls, num_items_assigned))
                return "ok"

            receiver._dispatch_http = fake_dispatch_http
            mm_data = [dict(inline_item), dict(inline_item)]
            to_thread_calls = 0
            real_to_thread = asyncio.to_thread

            async def counting_to_thread(func, *args, **kwargs):
                nonlocal to_thread_calls
                to_thread_calls += 1
                return await real_to_thread(func, *args, **kwargs)

            with (
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.image_affinity_key",
                    side_effect=blocking_key,
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.asyncio.to_thread",
                    side_effect=counting_to_thread,
                ),
            ):
                encode_task = asyncio.create_task(
                    receiver.encode("req-async-1", mm_data, 9000, "encode")
                )
                ticks = 0
                while not entered.is_set() and ticks < 50:
                    await asyncio.sleep(0.01)
                    ticks += 1
                self.assertTrue(entered.is_set())

                # Event loop must stay responsive while hashing is blocked in worker thread.
                heartbeat_ran = False

                async def heartbeat():
                    nonlocal heartbeat_ran
                    await asyncio.sleep(0)
                    heartbeat_ran = True

                await asyncio.wait_for(heartbeat(), timeout=1.0)
                self.assertTrue(heartbeat_ran)

                release.set()
                result = await asyncio.wait_for(encode_task, timeout=2.0)

            self.assertEqual(result, "ok")
            self.assertEqual(to_thread_calls, 1)
            self.assertEqual(len(seen_threads), 2)
            self.assertTrue(all(tid != loop_thread for tid in seen_threads))
            self.assertEqual(dispatched, [([expected_url], {Modality.IMAGE: [2]})])
            self.assertFalse(self.router._in_flight)
            self.assertFalse(self.router._reserved)

        asyncio.run(run())

    def test_send_encode_request_async_offloads_hashing_and_cancel_leaks_no_reservation(
        self,
    ):
        encoded = base64.b64encode(b"scheduler-inline-payload").decode()
        inline_url = f"data:image/png;base64,{encoded}"
        expected_key = image_affinity_key({"url": inline_url})
        expected_url = rendezvous_order(expected_key, self.urls)[0]

        async def run():
            receiver = self.receiver()
            loop_thread = threading.get_ident()
            entered = threading.Event()
            release = threading.Event()
            seen_threads = []
            started = []

            def blocking_key(item):
                seen_threads.append(threading.get_ident())
                entered.set()
                release.wait(timeout=2.0)
                return image_affinity_key(item)

            def fake_run_encode_in_thread(
                rid,
                mm_data,
                endpoint,
                num_items_assigned,
                encode_urls,
                time_stats_json,
                ready_event,
                on_error,
                reservation,
            ):
                started.append((rid, encode_urls, num_items_assigned))
                self.router.release_reservation(reservation)
                ready_event.set()

            receiver._run_encode_in_thread = fake_run_encode_in_thread

            # 1) Normal scheduler-path async dispatch offloads hashing and routes by affinity.
            req_ok = SimpleNamespace(
                rid="req-sched-ok",
                image_data=[inline_url, inline_url],
                video_data=None,
                audio_data=None,
                mm_content_hashes=None,
            )
            with patch(
                "sglang.srt.disaggregation.encoder.receiver.image_affinity_key",
                side_effect=blocking_key,
            ):
                task = asyncio.create_task(receiver.send_encode_request_async(req_ok))
                while not entered.is_set():
                    await asyncio.sleep(0.01)
                release.set()
                ready_event = await asyncio.wait_for(task, timeout=2.0)

            self.assertIsNotNone(ready_event)
            self.assertTrue(ready_event.wait(timeout=2.0))
            self.assertTrue(all(tid != loop_thread for tid in seen_threads))
            self.assertEqual(req_ok.encoder_urls, [expected_url])
            self.assertEqual(req_ok.num_items_assigned, {Modality.IMAGE: [2]})
            self.assertEqual(len(started), 1)
            self.assertFalse(self.router._in_flight)
            self.assertFalse(self.router._reserved)

            # 2) Cancelling during background hashing must not create reservations or threads.
            entered.clear()
            release.clear()
            req_cancel = SimpleNamespace(
                rid="req-sched-cancel",
                image_data=[inline_url],
                video_data=None,
                audio_data=None,
                mm_content_hashes=None,
            )
            with patch(
                "sglang.srt.disaggregation.encoder.receiver.image_affinity_key",
                side_effect=blocking_key,
            ):
                cancel_task = asyncio.create_task(
                    receiver.send_encode_request_async(req_cancel)
                )
                while not entered.is_set():
                    await asyncio.sleep(0.01)
                cancel_task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await cancel_task
                release.set()
                await asyncio.sleep(0.05)

            self.assertEqual(len(started), 1)
            self.assertFalse(self.router._in_flight)
            self.assertFalse(self.router._reserved)

        asyncio.run(run())

    def test_async_key_prep_reuses_content_hash_and_skips_thread_for_fast_paths(self):
        encoded = base64.b64encode(b"fast-path-check").decode()
        self.assertFalse(needs_inline_image_hash({"content_hash": "sha256:abc"}))
        self.assertFalse(needs_inline_image_hash({"url": "https://example.com/a.png"}))
        self.assertFalse(needs_inline_image_hash({"url": "http://example.com/a.png"}))
        self.assertFalse(needs_inline_image_hash({"url": "file:///tmp/a.png"}))
        self.assertFalse(needs_inline_image_hash({"url": "data:text/plain,hello"}))
        self.assertTrue(
            needs_inline_image_hash({"url": f"data:image/png;base64,{encoded}"})
        )
        self.assertTrue(needs_inline_image_hash({"url": encoded}))

        async def run():
            receiver = self.receiver()
            with patch(
                "sglang.srt.disaggregation.encoder.receiver.asyncio.to_thread",
                new_callable=AsyncMock,
            ) as mock_to_thread:
                # 1) Existing content_hash stays on fast synchronous path.
                hashed_mm = [
                    {
                        "url": f"data:image/png;base64,{encoded}",
                        "modality": Modality.IMAGE,
                        "content_hash": "image",
                    }
                ]
                keys = await receiver._prepare_image_affinity_keys(hashed_mm, self.urls)
                self.assertEqual(keys, [self.key])

                # 2) External URLs stay on fast synchronous path.
                ext_mm = [
                    {
                        "url": "https://example.com/a.png",
                        "modality": Modality.IMAGE,
                        "content_hash": None,
                    }
                ]
                keys = await receiver._prepare_image_affinity_keys(ext_mm, self.urls)
                self.assertEqual(keys, [None])

                # 3) Single encoder skips hashing altogether.
                inline_mm = [
                    {
                        "url": f"data:image/png;base64,{encoded}",
                        "modality": Modality.IMAGE,
                        "content_hash": None,
                    }
                ]
                keys = await receiver._prepare_image_affinity_keys(
                    inline_mm, [self.first]
                )
                self.assertIsNone(keys)

                mock_to_thread.assert_not_called()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
