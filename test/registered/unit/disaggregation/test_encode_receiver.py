"""Unit tests for the encode-disaggregation receiver."""

import asyncio
import time
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import aiohttp
import torch

from sglang.srt.disaggregation.encoder.load_balancer import (
    EncoderLoadBalancer,
    split_by_load,
)
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    MMReceiverHTTP,
    MultiModalEmbeddingData,
    WaitingMMRequestStatus,
    WaitingRDMARequest,
    WaitingZmqRequest,
    _aggregate_embedding_part,
    _extract_encoder_error,
    queue_group,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    EncoderPartMovedReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestEncoderLoadBalancing(CustomTestCase):
    def test_runs_level_the_encoders_in_flight_pixels(self):
        """Each encoder gets one contiguous run (parts concatenate in encoder
        order), and the runs fill the least loaded encoders first."""
        self.assertEqual(split_by_load([0, 5], [4, 1, 1, 1, 1, 1]), [4, 2])
        self.assertEqual(split_by_load([10, 0], [1, 1, 1]), [0, 3])
        self.assertEqual(split_by_load([0, 0, 0], [1] * 7), [2, 3, 2])

    def test_an_image_goes_to_the_encoder_with_less_work_in_flight(self):
        balancer = EncoderLoadBalancer()
        urls = ["http://a", "http://b"]
        image = [{"modality": Modality.IMAGE}]
        balancer.assign(urls[:1], image, [100])
        self.assertEqual(balancer.assign(urls, image, [10])[Modality.IMAGE], [0, 1])
        self.assertEqual(balancer.assign(urls, image, [10])[Modality.IMAGE], [0, 1])
        balancer.release("http://a", 100)
        self.assertEqual(balancer.assign(urls, image, [10])[Modality.IMAGE], [1, 0])

    def test_idle_encoders_share_single_images(self):
        """Equal loads do not send every image to the first encoder, so several
        prefills that each see idle encoders spread out."""
        firsts = {
            tuple(
                EncoderLoadBalancer().assign(
                    ["http://a", "http://b"], [{"modality": Modality.IMAGE}], [10]
                )[Modality.IMAGE]
            )
            for _ in range(64)
        }
        self.assertEqual(firsts, {(1, 0), (0, 1)})


class _Response:
    status = 200

    async def read(self):
        return b""


class _Session:
    """aiohttp.ClientSession stand-in whose ``refused`` hosts drop the connection."""

    def __init__(self, refused):
        self.refused = refused
        self.posted = []

    @asynccontextmanager
    async def post(self, url, json):
        self.posted.append(url)
        if url.rsplit("/", 1)[0] in self.refused:
            raise aiohttp.ServerDisconnectedError()
        yield _Response()


class TestEncoderFailover(CustomTestCase):
    def test_a_part_moves_off_an_unreachable_encoder(self):
        """A part whose encoder dropped the connection is sent to the least
        loaded live encoder, the scheduler is told where it went, the dead
        encoder stops getting work, and no load stays reserved."""
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.load_balancer = EncoderLoadBalancer()
        receiver.encode_urls = ["http://a", "http://b", "http://c"]
        receiver.on_encoder_unreachable = receiver.encode_urls.remove
        image = [{"modality": Modality.IMAGE}]
        receiver.load_balancer.assign(["http://c"], image, [50])
        receiver.load_balancer.assign(["http://a"], image, [7])
        moves = []

        async def on_part_moved(move):
            moves.append(move)

        session = _Session(refused={"http://a"})
        request = {"encoder_url": "http://a", "req_id": "r_local_part_1", "part_idx": 1}
        response = asyncio.run(
            receiver._post_part(session, "encode", request, 7, on_part_moved)
        )

        self.assertEqual(response.status, 200)
        self.assertEqual(session.posted, ["http://a/encode", "http://b/encode"])
        self.assertEqual(
            moves, [EncoderPartMovedReq(rid="r", part_idx=1, encoder_url="http://b")]
        )
        self.assertEqual(receiver.encode_urls, ["http://b", "http://c"])
        self.assertEqual(
            dict(receiver.load_balancer._inflight_pixels),
            {"http://a": 0, "http://b": 0, "http://c": 50},
        )

    def test_no_reachable_encoder_is_not_a_server_fault(self):
        """With every encoder gone the request fails with 503, which a router
        reads as a declined request, not as this server being broken."""
        error = asyncio.run(
            _extract_encoder_error(
                [aiohttp.ServerDisconnectedError()], "HTTP request", "req_id=r"
            )
        )
        self.assertEqual(error[1], 503)

    def test_a_moved_part_registers_with_its_new_encoder_only(self):
        waiting_req = WaitingZmqRequest.__new__(WaitingZmqRequest)
        waiting_req.recv_req = SimpleNamespace(rid="r")
        waiting_req.num_items_assigned = {
            Modality.IMAGE: [1, 2],
            Modality.AUDIO: [0, 1],
        }
        waiting_req.encoder_urls = ["http://a", "http://b"]
        waiting_req.moved_parts = {}
        registered = []
        waiting_req._register_receive_url = registered.append
        waiting_req._start_registration = Mock()

        waiting_req.move_part(1, "http://c")

        self.assertEqual(registered, [[("r_local_part_1", Modality.IMAGE, "http://c")]])
        self.assertEqual(
            waiting_req._part_targets(),
            [
                ("r_local_part_0", Modality.IMAGE, "http://a"),
                ("r_local_part_1", Modality.IMAGE, "http://c"),
                ("r_local_part_2", Modality.AUDIO, "http://b"),
            ],
        )

    def test_a_part_delivered_twice_keeps_the_first_copy(self):
        """A dying encoder can deliver a part before its failure moves that part
        to another encoder; the second copy must not fail the request."""

        def part(value):
            return EmbeddingData(
                req_id="r",
                num_parts=2,
                part_idx=0,
                grid_dim=torch.tensor([[1, 2, 2]]),
                modality=Modality.IMAGE,
                embedding=torch.full((1, 4), value),
            )

        current = _aggregate_embedding_part(None, part(1.0), "qwen3_vl")
        current = _aggregate_embedding_part(current, part(2.0), "qwen3_vl")
        self.assertEqual(current.ready_list, [True, False])
        self.assertEqual(current.embedding_list[0][0, 0].item(), 1.0)


class TestReceiverQueueGroup(CustomTestCase):
    def test_dp_attention_agrees_within_the_dp_rank(self):
        """Under DP attention each DP rank has its own requests, so the
        receiver's per-tick agreement and receive count span only that rank's
        attention-TP group: across the TP group, a rank with an image request
        pairs its collective with another rank's unrelated one."""
        attn_tp, tp = object(), object()
        for dp_attention, expected in ((True, attn_tp), (False, tp)):
            parallel = SimpleNamespace(
                attn_dp_enabled=dp_attention, attn_tp_group=attn_tp, tp_group=tp
            )
            self.assertIs(queue_group(parallel), expected)


class TestWaitingRequestTimeout(CustomTestCase):
    def test_a_result_reached_in_the_timeout_tick_is_kept(self):
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.recv_timeout = 0.0
        receiver.waiting_by_rid = {}
        receiver.tp_group = SimpleNamespace(cpu_group=None)
        receiver._drain_scheduler_embeddings = Mock()
        receiver.create_req = Mock()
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
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests([], None)

        self.assertEqual(new_recv_reqs, [waiting_req.recv_req])
        self.assertEqual(abort_reqs, [])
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
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests(
                [abort], None
            )

        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(abort_reqs, [(waiting_req.recv_req, "Aborted by user", 400)])
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_an_abort_batched_after_its_request_stops_the_request(self):
        """A request and its AbortReq read in one batch: the request starts
        waiting, then the AbortReq after it must abort it before it receives its
        embeddings in the same tick and trails the AbortReq into the scheduler."""
        receiver = _abort_test_receiver()
        receiver.waiting_list = []
        receiver.waiting_by_rid = {}
        receiver.mm_processor = None
        receiver.model_type = None
        receiver.hostname = "localhost"
        receiver.scheduler_recv_socket = None
        receiver.scheduler_context = None
        receiver.scheduler_embedding_port = 0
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
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests(
                [recv_req, abort], waiting_cls
            )

        self.assertEqual(len(started), 1)
        self.assertEqual(new_recv_reqs, [abort])
        self.assertEqual(abort_reqs, [(recv_req, "Aborted by user", 400)])
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_an_abort_applies_only_to_requests_received_before_it(self):
        """With [abort_all, new_request] in one poll, the new request must keep
        waiting for its embeddings; the forwarded AbortReq reaching the
        scheduler must not abort it a second time."""
        receiver = _abort_test_receiver()
        receiver.waiting_list = []
        receiver.waiting_by_rid = {}
        receiver.mm_processor = None
        receiver.model_type = None
        receiver.hostname = "localhost"
        receiver.scheduler_recv_socket = None
        receiver.scheduler_context = None
        receiver.scheduler_embedding_port = 0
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
            new_recv_reqs, abort_reqs = receiver._process_waiting_requests(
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
        self.assertEqual(abort_reqs, [])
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
    receiver.create_req = lambda recv_req: recv_req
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


class TestRDMAViewDtype(CustomTestCase):
    def test_view_uses_the_encoder_dtype_over_the_model_dtype(self):
        part = EmbeddingData(
            req_id="rid",
            num_parts=1,
            part_idx=0,
            grid_dim=torch.tensor([[1, 2, 2]]),
            modality=Modality.IMAGE,
            embedding_shape=[4, 8],
            dtype=torch.bfloat16,
        )
        request = WaitingRDMARequest.__new__(WaitingRDMARequest)
        request.dtype = torch.float16
        request.recv_embedding_data = MultiModalEmbeddingData.from_embedding_data(part)

        self.assertEqual(request._view_dtype(), torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
