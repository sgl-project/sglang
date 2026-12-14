"""Unit tests for the encode-disaggregation receiver."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    MMReceiverHTTP,
    MultiModalEmbeddingData,
    WaitingMMRequestStatus,
    WaitingRDMARequest,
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

        with patch("torch.distributed.all_reduce") as mock_all_reduce:
            new_reqs, aborts = receiver._process_waiting_requests(
                [recv_req], waiting_cls
            )
        return captured["receive_count"], new_reqs, aborts, mock_all_reduce

    def test_attn_dp_scopes_receive_count_and_collectives_to_attn_tp_group(self):
        tp_group = Mock(cpu_group="tp_cpu")
        attn_tp_group = Mock(cpu_group="attn_tp_cpu")
        attn_tp_group.all_gather_object.return_value = [None, None, None, None]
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
        receive_count, new_reqs, aborts, mock_all_reduce = self._run_one_mm_req(
            receiver
        )

        self.assertEqual(receive_count, 4)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        attn_tp_group.all_gather_object.assert_called_once_with(None)
        tp_group.all_gather_object.assert_not_called()
        mock_all_reduce.assert_called_once()
        self.assertEqual(mock_all_reduce.call_args.kwargs["group"], "attn_tp_cpu")

    def test_attn_dp_equal_tp_skips_collectives_and_sets_receive_count_one(self):
        tp_group = Mock(cpu_group="tp_cpu")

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
            receive_count, new_reqs, aborts, mock_all_reduce = self._run_one_mm_req(
                receiver
            )

        self.assertEqual(receive_count, 1)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        tp_group.all_gather_object.assert_not_called()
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
        attn_tp_group.all_gather_object.side_effect = lambda x: [x, [(None, None)]]
        attn_cp_group.all_gather_object.side_effect = lambda x: [
            x,
            [(None, None), ("encoder failed on remote cp rank", 502)],
        ]
        waiting_req = SimpleNamespace(error_msg=None, error_code=None)
        receiver._sync_fail_info_across_tp(waiting_req)
        self.assertEqual(waiting_req.error_msg, "encoder failed on remote cp rank")
        self.assertEqual(waiting_req.error_code, 502)

        # Startup error propagation across 2D shard aborts even when local rank succeeds.
        attn_tp_group.all_gather_object.side_effect = lambda x: [x, [None]]
        attn_cp_group.all_gather_object.side_effect = lambda x: [
            x,
            [None, "RuntimeError: peer bind failed"],
        ]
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

        new_reqs, aborts = receiver._process_waiting_requests([recv_req], waiting_cls)
        self.assertEqual(new_reqs, [])
        self.assertEqual(len(aborts), 1)
        self.assertIn("rank 3: RuntimeError: peer bind failed", aborts[0][1])
        self.assertEqual(receiver.waiting_list, [])
        self.assertEqual(receiver.waiting_by_rid, {})

    def test_attn_dp_with_cp_syncs_across_both_attn_tp_and_attn_cp_groups(self):
        tp_group = Mock(cpu_group="tp_cpu")
        attn_tp_group = Mock(cpu_group="attn_tp_cpu")
        attn_cp_group = Mock(cpu_group="attn_cp_cpu")
        attn_tp_group.all_gather_object.side_effect = lambda x: [x, x]
        attn_cp_group.all_gather_object.side_effect = lambda x: [x, x]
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
        receive_count, new_reqs, aborts, mock_all_reduce = self._run_one_mm_req(
            receiver
        )

        self.assertEqual(receive_count, 4)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        tp_group.all_gather_object.assert_not_called()
        attn_tp_group.all_gather_object.assert_called_once()
        attn_cp_group.all_gather_object.assert_called_once()
        groups_called = [
            call.kwargs["group"] for call in mock_all_reduce.call_args_list
        ]
        self.assertEqual(groups_called, ["attn_tp_cpu", "attn_cp_cpu"])

    def test_attn_dp_with_cp_consumes_reduced_statuses_across_both_groups(self):
        tp_group = Mock(cpu_group="tp_cpu")
        attn_tp_group = Mock(cpu_group="attn_tp_cpu")
        attn_cp_group = Mock(cpu_group="attn_cp_cpu")
        attn_tp_group.all_gather_object.side_effect = lambda x: [x, [(None, None)]]
        attn_cp_group.all_gather_object.side_effect = lambda x: [
            x,
            [(None, None), ("remote cp encode error", 502)],
        ]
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

        with patch("torch.distributed.all_reduce", side_effect=fake_all_reduce):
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
        tp_group = Mock(cpu_group="tp_cpu")
        tp_group.all_gather_object.return_value = [None] * 8
        parallel = SimpleNamespace(
            tp_rank=0,
            tp_size=8,
            tp_group=tp_group,
            attn_dp_enabled=False,
            attn_tp_size=1,
            attn_tp_group=Mock(cpu_group="attn_tp_cpu"),
            attn_cp_size=8,
            attn_cp_group=Mock(cpu_group="attn_cp_cpu"),
        )
        receiver = self._make_receiver(parallel)
        receive_count, new_reqs, aborts, mock_all_reduce = self._run_one_mm_req(
            receiver
        )

        self.assertEqual(receive_count, 8)
        self.assertEqual(len(new_reqs), 1)
        self.assertEqual(aborts, [])
        tp_group.all_gather_object.assert_called_once_with(None)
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
            reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
            reporter.is_stats_logging_rank = True
            reporter.current_scheduler_metrics_enabled = False
            reporter.enable_mfu_metrics = False
            reporter.last_prefill_stats_tic = 0.0
            reporter.last_decode_stats_tic = 0.0
            reporter.forward_ct_decode = 0
            reporter.decode_log_interval = 1
            reporter.num_generated_tokens = 0
            reporter._graph_backend_label = "cuda graph"
            reporter.stats = SimpleNamespace()
            reporter.scheduler = SimpleNamespace(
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
            return reporter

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
