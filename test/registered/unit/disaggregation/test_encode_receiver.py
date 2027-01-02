"""Unit tests for the encode-disaggregation receiver."""

import asyncio
import copy
import gc
import threading
import time
import unittest
from array import array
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
    _select_mm_processor_prompt,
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


class _NoCopyTokenIds:
    def __iter__(self):
        raise AssertionError("input_ids should not be iterated")

    def tolist(self):
        raise AssertionError("input_ids should not be copied")


class TestSelectMMProcessorPrompt(CustomTestCase):
    def test_prefer_tokenized_input_converts_array_and_skips_input_text(self):
        recv_req = SimpleNamespace(
            input_ids=array("q", [10, 20, 30]),
            input_text="raw prompt",
        )
        mm_processor = SimpleNamespace(
            prefer_tokenized_input=True,
            prefer_tokenized_epd_input=False,
        )

        selected = _select_mm_processor_prompt(recv_req, mm_processor)

        self.assertEqual(selected, [10, 20, 30])
        self.assertIsInstance(selected, list)

    def test_prefer_tokenized_epd_input_uses_tokens_for_image_only_request(self):
        recv_req = SimpleNamespace(
            input_ids=array("q", [1, 2, 3]),
            input_text="image prompt",
        )
        mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            prefer_tokenized_epd_input=True,
        )

        selected = _select_mm_processor_prompt(
            recv_req,
            mm_processor,
            extra_meta={"img_grid_thw": torch.tensor([[1, 2, 2]])},
            recv_embedding={Modality.IMAGE: torch.zeros(1, 4)},
        )

        self.assertEqual(selected, [1, 2, 3])
        self.assertIsInstance(selected, list)

    def test_prefer_tokenized_epd_input_falls_back_to_text_for_video_grid(self):
        recv_req = SimpleNamespace(
            input_ids=_NoCopyTokenIds(),
            input_text="video prompt",
        )
        mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            prefer_tokenized_epd_input=True,
        )

        selected = _select_mm_processor_prompt(
            recv_req,
            mm_processor,
            extra_meta={"video_grid_thw": torch.tensor([[1, 2, 2]])},
            recv_embedding={Modality.IMAGE: torch.zeros(1, 4)},
        )

        self.assertEqual(selected, "video prompt")

    def test_prefer_tokenized_epd_input_falls_back_to_text_for_video_embedding(self):
        recv_req = SimpleNamespace(
            input_ids=_NoCopyTokenIds(),
            input_text="video prompt",
        )
        mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            prefer_tokenized_epd_input=True,
        )

        selected = _select_mm_processor_prompt(
            recv_req,
            mm_processor,
            extra_meta={},
            recv_embedding={Modality.VIDEO: torch.zeros(1, 4)},
        )

        self.assertEqual(selected, "video prompt")

    def test_prefer_tokenized_epd_input_falls_back_to_text_when_input_ids_none(self):
        recv_req = SimpleNamespace(
            input_ids=None,
            input_text="text only",
        )
        mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            prefer_tokenized_epd_input=True,
        )

        selected = _select_mm_processor_prompt(
            recv_req,
            mm_processor,
            extra_meta={"img_grid_thw": torch.tensor([[1, 2, 2]])},
            recv_embedding={Modality.IMAGE: torch.zeros(1, 4)},
        )

        self.assertEqual(selected, "text only")

    def test_default_processor_does_not_copy_input_ids_when_input_text_present(self):
        recv_req = SimpleNamespace(
            input_ids=_NoCopyTokenIds(),
            input_text="prompt text",
        )
        mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            prefer_tokenized_epd_input=False,
        )

        selected = _select_mm_processor_prompt(recv_req, mm_processor)

        self.assertEqual(selected, "prompt text")

    def test_falls_back_to_token_list_when_input_text_missing_or_empty(self):
        mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            prefer_tokenized_epd_input=False,
        )
        for input_text in ("", None):
            recv_req = SimpleNamespace(
                input_ids=array("q", [7, 8]),
                input_text=input_text,
            )

            selected = _select_mm_processor_prompt(recv_req, mm_processor)

            self.assertEqual(selected, [7, 8])
            self.assertIsInstance(selected, list)

    def test_get_mm_extra_meta_preserves_missing_video_timestamp_slots(self):
        img_part = EmbeddingData(
            req_id="rollout-req",
            num_parts=3,
            part_idx=0,
            grid_dim=torch.tensor([[1, 2, 2]]),
            modality=Modality.IMAGE,
            embedding=torch.zeros(1, 4),
        )
        # First video encoder omits video_timestamps / second_per_grid_ts during rollout.
        video_part_0 = EmbeddingData(
            req_id="rollout-req",
            num_parts=3,
            part_idx=1,
            grid_dim=torch.tensor([[2, 4, 4]]),
            modality=Modality.VIDEO,
            embedding=torch.zeros(8, 4),
        )
        video_part_1 = EmbeddingData(
            req_id="rollout-req",
            num_parts=3,
            part_idx=2,
            grid_dim=torch.tensor([[2, 4, 4]]),
            modality=Modality.VIDEO,
            embedding=torch.zeros(8, 4),
            video_timestamps=[[5.0, 6.0]],
            second_per_grid_ts=torch.tensor([1.0]),
        )

        agg = MultiModalEmbeddingData.from_embedding_data(img_part, model_type="glm4v")
        agg.add(video_part_0)
        agg.add(video_part_1)
        extra = agg.get_mm_extra_meta()

        self.assertEqual(extra["video_timestamps"], [None, [5.0, 6.0]])
        self.assertIsNone(extra["second_per_grid_ts"][0])
        self.assertEqual(float(extra["second_per_grid_ts"][1]), 1.0)

        # Multi-video part missing timestamps preserves one None slot per video row.
        multi_missing = EmbeddingData(
            req_id="multi-rollout",
            num_parts=2,
            part_idx=0,
            grid_dim=torch.tensor([[2, 4, 4], [3, 4, 4]]),
            modality=Modality.VIDEO,
            embedding=torch.zeros(20, 4),
        )
        trailing_present = EmbeddingData(
            req_id="multi-rollout",
            num_parts=2,
            part_idx=1,
            grid_dim=torch.tensor([[2, 4, 4]]),
            modality=Modality.VIDEO,
            embedding=torch.zeros(8, 4),
            video_timestamps=[[9.0, 10.0]],
        )
        agg_multi = MultiModalEmbeddingData.from_embedding_data(
            multi_missing, model_type="glm5_next"
        )
        agg_multi.add(trailing_present)
        self.assertEqual(
            agg_multi.get_mm_extra_meta()["video_timestamps"],
            [None, None, [9.0, 10.0]],
        )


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


if __name__ == "__main__":
    unittest.main()
