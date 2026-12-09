"""A step's processing releases what its forward used (in the unified pool, the
pages pending on it), so the host must have seen that forward end by then: a
pipeline stage's received or skipped output, whose completion must be ordered
after the local forward's done event (neither the scheduler's current stream nor
the received outputs follow it), and a prebuilt step's inner idle forward.
"""

import contextlib
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata, SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.forward_steps import ForwardLaunch
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class _Stream:
    def __init__(self, name):
        self.name = name
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


class _Event:
    def __init__(self):
        self.stream = None
        self.after = None

    def record(self, stream=None):
        self.stream = stream
        # What the stream had waited when the event was recorded.
        self.after = list(stream.waited)


class _Device:
    def __init__(self):
        self.current = _Stream("current")
        self.made = []

    def Event(self):
        return _Event()

    def Stream(self):
        stream = _Stream(f"side{len(self.made)}")
        self.made.append(stream)
        return stream

    def current_stream(self):
        return self.current

    @contextlib.contextmanager
    def stream(self, stream):
        outer, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = outer


class _Stage(SchedulerPPMixin):
    def __init__(self):
        self.device = "cpu"
        self.device_module = _Device()
        self.enable_unified_cache_external_linker = False


def _batch():
    return SimpleNamespace(reqs=[object(), object()])


def _launch(stage, forward_result, *, batch=None, is_last_rank=False, comm_queue=None):
    forward_stream = _Stream("forward")
    stage.forward_stream_ctx = stage.device_module.stream(forward_stream)
    stage._pp_wait_forward_dependencies = lambda: None
    stage.run_batch = lambda batch, pp_proxy_tensors: forward_result
    stage.pp_group = SimpleNamespace(is_last_rank=is_last_rank)
    if batch is None:
        batch = SimpleNamespace(reqs=[], spec_algorithm=SpeculativeAlgorithm.NONE)
    mb_metadata = [None]
    stage._pp_launch_batch(
        0, batch, None, mb_metadata, deque() if comm_queue is None else comm_queue
    )
    return forward_stream, mb_metadata[0]


def _forward_result(unified_forward_done=None):
    return SimpleNamespace(
        can_run_cuda_graph=False,
        spec_verify_out_cache_loc=None,
        fpm_timing=None,
        forward_launch=None,
        unified_forward_done=unified_forward_done,
        routed_experts_output=None,
        pp_failed_load_rids=(),
    )


class TestSkippedOutputRetirement(CustomTestCase):
    def test_completion_follows_the_local_forward(self):
        stage = _Stage()
        unified_forward_done = object()
        forward_done = object()
        meta = PPBatchMetadata(
            can_run_cuda_graph=False,
            unified_forward_done=unified_forward_done,
            forward_done=forward_done,
        )
        _, result, completion = stage._pp_make_skip_output_result(_batch(), meta)
        self.assertIs(result.unified_forward_done, unified_forward_done)
        self.assertIsNot(completion.stream, stage.device_module.current)
        self.assertEqual(completion.after, [forward_done])
        # The scheduler's own stream takes no dependency on the forward.
        self.assertEqual(stage.device_module.current.waited, [])
        # One side stream serves every skipped output.
        _, _, again = stage._pp_make_skip_output_result(_batch(), meta)
        self.assertIs(again.stream, completion.stream)
        self.assertEqual(len(stage.device_module.made), 1)

    def test_completion_follows_the_forward_without_the_unified_pool(self):
        stage = _Stage()
        forward_stream, meta = _launch(stage, _forward_result())
        _, result, completion = stage._pp_make_skip_output_result(_batch(), meta)
        self.assertIsNone(result.unified_forward_done)
        self.assertIsNot(completion.stream, stage.device_module.current)
        (forward_done,) = completion.stream.waited
        self.assertIs(forward_done.stream, forward_stream)
        self.assertEqual(stage.device_module.current.waited, [])


class TestReceivedOutputRetirement(CustomTestCase):
    def test_completion_follows_the_local_forward(self):
        stage = _Stage()
        copy_stream = _Stream("copy")
        copy_stream.wait_stream = lambda stream: None
        stage.copy_stream = copy_stream
        stage.copy_stream_ctx = stage.device_module.stream(copy_stream)
        stage.schedule_stream = _Stream("schedule")
        stage._pp_send_output_to_next_stage = lambda *args: []
        stage._pp_recv_dict_from_prev_stage = lambda: ({}, None)
        stage._pp_prep_batch_result = lambda batch, meta, outputs: SimpleNamespace(
            logits_output=None
        )
        forward_done = object()
        meta = PPBatchMetadata(can_run_cuda_graph=False, forward_done=forward_done)
        target = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with (
            mock.patch.object(
                scheduler_pp_mixin,
                "get_parallel",
                return_value=SimpleNamespace(pp_rank=0, pp_size=2),
            ),
            mock.patch.object(scheduler_pp_mixin, "_is_npu", False),
            mock.patch.object(
                scheduler_pp_mixin, "_pp_can_skip_output_comm", return_value=False
            ),
        ):
            _, _, completion, _ = stage._pp_send_recv_and_preprocess_output_tensors(
                0, 0, [target], [meta], deque(), None
            )
        self.assertIs(completion.stream, copy_stream)
        self.assertEqual(completion.after, [forward_done])
        self.assertEqual(stage.device_module.current.waited, [])


def _local_req(**overrides):
    fields = dict(grammar=None, return_sampling_mask=False, bootstrap_host="10.0.0.1")
    return SimpleNamespace(**{**fields, **overrides})


def _local_batch(reqs=None, **overrides):
    fields = dict(
        forward_mode=ForwardMode.EXTEND,
        reqs=[_local_req()] if reqs is None else reqs,
        pp_linker_load=False,
        return_logprob=False,
        spec_info=object(),
    )
    return SimpleNamespace(**{**fields, **overrides})


def _local_stage(is_last_rank):
    stage = _Stage()
    stage._pp_pd_local_result_on = True
    stage.pp_group = SimpleNamespace(is_last_rank=is_last_rank)
    copy_stream = _Stream("copy")
    copy_stream.wait_stream = lambda stream: None
    stage.copy_stream = copy_stream
    stage.copy_stream_ctx = stage.device_module.stream(copy_stream)
    stage.schedule_stream = _Stream("schedule")
    stage._pp_local_outputs = {}
    # A receive no send matches, or a send no stage receives, hangs the ring.
    stage._pp_recv_dict_from_prev_stage = mock.Mock(side_effect=AssertionError)
    stage._pp_send_dict_to_next_stage = mock.Mock(side_effect=AssertionError)
    return stage


def _exchange(stage, pp_rank, next_first_rank_mb_id, next_mb_id, mbs, metas, queue):
    with (
        mock.patch.object(
            scheduler_pp_mixin,
            "get_parallel",
            return_value=SimpleNamespace(pp_rank=pp_rank, pp_size=2),
        ),
        mock.patch.object(scheduler_pp_mixin, "_is_npu", False),
    ):
        return stage._pp_send_recv_and_preprocess_output_tensors(
            next_first_rank_mb_id, next_mb_id, mbs, metas, queue, None
        )


class TestLocalResult(CustomTestCase):
    """SGLANG_ENABLE_PP_PD_LOCAL_RESULT: a PD prefill micro-batch's result stays on
    each stage, so no stage posts an output send or receive for it."""

    def test_earlier_stage_processes_a_host_placeholder_after_its_own_forward(self):
        stage = _local_stage(is_last_rank=False)
        # A placeholder on the device would be read back through the schedule stream.
        stage.device = "cuda"
        forward_done = object()
        meta = PPBatchMetadata(can_run_cuda_graph=False, forward_done=forward_done)
        batch = _local_batch(reqs=[_local_req(), _local_req()])
        outputs, result, completion, work = _exchange(
            stage, 0, 0, 0, [batch], [meta], deque()
        )
        # Nothing to relay to the next stage, and no token for decode's aux.
        self.assertIsNone(outputs)
        self.assertEqual(work, [])
        self.assertTrue(result.skipped_output_comm)
        self.assertEqual(result.next_token_ids.device.type, "cpu")
        self.assertEqual(result.next_token_ids.tolist(), [0, 0])
        self.assertIsNone(batch.spec_info)
        # Its KV is checkpointed and sent only once this stage's forward wrote it.
        self.assertIsNot(completion.stream, stage.device_module.current)
        self.assertEqual(completion.after, [forward_done])
        self.assertEqual(stage.device_module.current.waited, [])

    def test_last_stage_processes_the_outputs_it_kept(self):
        stage = _local_stage(is_last_rank=True)
        prepared = []

        def prep(batch, meta, outputs):
            prepared.append(outputs)
            return SimpleNamespace(logits_output=None, next_token_ids=torch.tensor([7]))

        stage._pp_prep_batch_result = prep
        ready, forward_done = object(), object()
        meta = PPBatchMetadata(can_run_cuda_graph=False, forward_done=forward_done)
        batch = _local_batch()
        kept = PPProxyTensors({"next_token_ids": torch.tensor([7])})
        # PP2: slot 0's send turn comes at its launch, its result one iteration on.
        _exchange(stage, 1, 0, 1, [batch, None], [meta, None], deque([(ready, kept)]))
        self.assertEqual(stage._pp_local_outputs, {0: (ready, kept)})
        outputs, result, completion, _ = _exchange(
            stage, 1, 1, 0, [batch, None], [meta, None], deque()
        )
        self.assertIsNone(outputs)
        self.assertEqual(prepared, [kept])
        self.assertEqual(result.next_token_ids.tolist(), [7])
        self.assertEqual(stage._pp_local_outputs, {})
        # Behind the copy out of the forward's buffers and the forward itself.
        self.assertIs(completion.stream, stage.copy_stream)
        self.assertEqual(completion.after, [ready, forward_done])

    def test_last_stage_copies_the_outputs_it_keeps(self):
        """Kept for pp_loop_size - 1 iterations, they must not alias buffers a
        later forward reuses; a result that travels the ring is sent as is."""
        token_ids = torch.tensor([7])
        for local in (True, False):
            with self.subTest(local=local):
                stage = _Stage()
                stage._pp_pd_local_result_on = local
                stage._pp_prepare_tensor_dict = lambda result, batch: {
                    "next_token_ids": token_ids
                }
                queue = deque()
                forward_stream, _ = _launch(
                    stage,
                    _forward_result(),
                    batch=_local_batch(spec_algorithm=SpeculativeAlgorithm.NONE),
                    is_last_rank=True,
                    comm_queue=queue,
                )
                ((ready, outputs),) = queue
                self.assertIs(ready.stream, forward_stream)
                self.assertEqual(outputs["next_token_ids"].tolist(), [7])
                self.assertEqual(outputs["next_token_ids"] is token_ids, not local)

    def test_stage_votes_against_it_where_an_earlier_stage_needs_the_ring(self):
        defaults = dict(
            env=True,
            backend="mooncake",
            policy="early",
            checksum=None,
            spec_relay=False,
            routed_experts=False,
            observer=None,
        )

        def vote(**overrides):
            case = {**defaults, **overrides}
            stage = _Stage()
            stage.kv_checksum_computer = case["checksum"]
            stage._pp_spec_relay = case["spec_relay"]
            stage.tp_worker = SimpleNamespace(
                model_runner=SimpleNamespace(sampling_observer=case["observer"])
            )
            features = SimpleNamespace(
                enable_return_routed_experts=case["routed_experts"]
            )
            disagg = SimpleNamespace(
                disaggregation_transfer_backend=case["backend"],
                disaggregation_decode_allocation_policy=case["policy"],
            )
            with (
                envs.SGLANG_ENABLE_PP_PD_LOCAL_RESULT.override(case["env"]),
                mock.patch.object(scheduler_pp_mixin, "_is_npu", False),
                mock.patch.object(
                    scheduler_pp_mixin,
                    "get_parallel",
                    return_value=SimpleNamespace(pp_size=2),
                ),
                mock.patch.object(
                    scheduler_pp_mixin, "get_disagg", return_value=disagg
                ),
                mock.patch.object(
                    scheduler_pp_mixin,
                    "get_exec",
                    return_value=SimpleNamespace(features=features),
                ),
            ):
                return stage._pp_pd_local_result_enabled()

        self.assertTrue(vote())
        for override in (
            dict(env=False),
            # Only the Mooncake sender can leave the aux to another stage.
            dict(backend="nixl"),
            # A parked request sends its last chunk, and the aux, after its result.
            dict(policy="prefill_complete"),
            dict(checksum=object()),
            dict(spec_relay=True),
            dict(routed_experts=True),
            dict(observer=object()),
        ):
            with self.subTest(**override):
                self.assertFalse(vote(**override))

    def test_result_another_stage_consumes_keeps_the_ring(self):
        stage = _local_stage(is_last_rank=False)
        self.assertTrue(stage._pp_pd_local_result(_local_batch()))
        for name, batch in (
            ("logprob", _local_batch(return_logprob=True)),
            ("linker load verdict", _local_batch(pp_linker_load=True)),
            (
                "grammar",
                _local_batch(reqs=[_local_req(), _local_req(grammar=object())]),
            ),
            (
                "sampling mask",
                _local_batch(reqs=[_local_req(return_sampling_mask=True)]),
            ),
            (
                "answered by prefill",
                _local_batch(reqs=[_local_req(bootstrap_host=None)]),
            ),
            (
                "fake transfer",
                _local_batch(reqs=[_local_req(bootstrap_host="2.2.2.2")]),
            ),
            ("idle", _local_batch(forward_mode=ForwardMode.IDLE)),
        ):
            with self.subTest(name):
                self.assertFalse(stage._pp_pd_local_result(batch))
        stage._pp_pd_local_result_on = False
        self.assertFalse(stage._pp_pd_local_result(_local_batch()))


class TestPrebuiltInnerForward(CustomTestCase):
    def test_processed_only_after_the_inner_forward_completes(self):
        """A prebuilt step whose inner idle batch ran a forward carries that
        forward's launch: its `copy_done` is synchronized before the step is
        processed."""
        order = []
        scheduler = mock.Mock(enable_fpm=False)
        scheduler.batch_result_processor.process_batch_result_prebuilt.side_effect = (
            lambda batch: order.append("prebuilt")
        )
        scheduler._on_step_processed.side_effect = lambda *a: order.append("processed")
        copy_done = mock.Mock()
        copy_done.synchronize.side_effect = lambda: order.append("synchronized")
        result = GenerationBatchResult(
            copy_done=copy_done, forward_launch=ForwardLaunch(1)
        )
        batch = mock.Mock(reqs=[], forward_mode=ForwardMode.PREBUILT)
        Scheduler.process_batch_result(scheduler, batch, result)
        self.assertEqual(order[:3], ["synchronized", "prebuilt", "processed"])


if __name__ == "__main__":
    unittest.main()
