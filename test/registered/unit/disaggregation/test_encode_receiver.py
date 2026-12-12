"""Unit tests for the encode-disaggregation receiver."""

import time
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    MMReceiverHTTP,
    MultiModalEmbeddingData,
    WaitingMMRequestStatus,
    WaitingRDMARequest,
    _select_mm_processor_prompt,
)
from sglang.srt.managers.io_struct import AbortReq, TokenizedGenerateReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.multimodal.modality import Modality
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


if __name__ == "__main__":
    unittest.main()
