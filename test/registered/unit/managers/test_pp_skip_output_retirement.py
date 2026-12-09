"""A step's processing releases what its forward used (in the unified pool, the
pages pending on it), so the host must have seen that forward end by then: a
pipeline stage's received or skipped output, whose completion must be ordered
after the local forward's done event (neither the scheduler's current stream nor
the received outputs follow it), and a prebuilt step's inner idle forward.

A skipped output carries nothing, so a linker load verdict that must reach every
stage before that step is processed travels as a host message instead
(SGLANG_ENABLE_PP_LINKER_HOST_VERDICT).
"""

import contextlib
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata, SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.forward_steps import ForwardLaunch
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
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


def _launch(stage, forward_result):
    forward_stream = _Stream("forward")
    stage.forward_stream_ctx = stage.device_module.stream(forward_stream)
    stage._pp_wait_forward_dependencies = lambda: None
    stage.run_batch = lambda batch, pp_proxy_tensors: forward_result
    stage.pp_group = SimpleNamespace(is_last_rank=False)
    batch = SimpleNamespace(reqs=[], spec_algorithm=SpeculativeAlgorithm.NONE)
    mb_metadata = [None]
    stage._pp_launch_batch(0, batch, None, mb_metadata, deque())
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


class _Row:
    """A request whose forward covers its linker boundary."""

    def __init__(self, rid):
        self.rid = rid
        self.pp_linker_verdict_end = self.external_cache_hit_length = 4
        self.pp_external_boundary_frozen = True
        self.extend_end = 8
        self.pp_linker_verdict_pending = False
        self.skip_radix_cache_insert = False
        self.discard_output_reason = None

    def request_discard(self, reason):
        self.discard_output_reason = reason


def _verdict_stage(pp_rank, pp_size, host_verdict=True):
    stage = _Stage()
    stage.enable_unified_cache_external_linker = True
    stage.pp_group = SimpleNamespace(
        is_first_rank=pp_rank == 0, is_last_rank=pp_rank == pp_size - 1
    )
    stage.topology = SimpleNamespace(pp_rank=pp_rank, pp_size=pp_size)
    stage.tree_cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    stage.chunked_req = None
    stage.future_map = SimpleNamespace(stash=lambda *args: None)
    stage._pp_verdict_send_work = []
    stage._pp_linker_verdict_origin_sends = deque()
    if host_verdict:
        stage._pp_linker_host_verdict = True
        stage._pp_linker_failed_rids = set()
    stage.sent, stage.inbox, stage.committed = [], deque(), []

    def send(data, async_send=False, tag=0):
        stage.sent.append((data, async_send, tag))
        return [f"send{len(stage.sent)}"]

    stage._pp_send_pyobj_to_next_stage = send
    stage._pp_recv_pyobj_from_prev_stage = lambda tag=0: stage.inbox.popleft()[tag]
    stage._pp_commit_comm_work = lambda work: stage.committed.append(list(work))
    return stage


def _launch_verdict_batch(
    stage, rows, failed_here=(), failed_earlier=(), earlier_marked=True
):
    """Launch a batch of rows; the stages before this one reported
    ``failed_earlier`` and this one's loads ``failed_here``. ``earlier_marked``:
    whether the stage before this one saw a verdict batch."""
    stage.forward_stream_ctx = stage.device_module.stream(_Stream("forward"))
    stage._pp_wait_forward_dependencies = lambda: None
    result = GenerationBatchResult(
        next_token_ids=torch.zeros(len(rows), dtype=torch.int64),
        pp_failed_load_rids=tuple(failed_here),
        pp_hidden_states_proxy_tensors=PPProxyTensors({}),
    )
    stage.run_batch = lambda batch, pp_proxy_tensors: result
    batch = SimpleNamespace(
        reqs=rows,
        forward_mode=ForwardMode.EXTEND,
        chunked_req=None,
        prefix_lens=[0] * len(rows),
        extend_lens=[8] * len(rows),
        spec_algorithm=SpeculativeAlgorithm.NONE,
        return_logprob=False,
        req_pool_indices=None,
    )
    proxy = None
    if not stage.pp_group.is_first_rank:
        layout = scheduler_pp_mixin._pp_batch_layout(
            batch, stage._pp_layout_launch_seq + 1
        )
        if stage._pp_linker_host_verdict:
            layout += (earlier_marked,)
        proxy = PPProxyTensors(
            {
                scheduler_pp_mixin._PP_BATCH_LAYOUT_KEY: layout,
                scheduler_pp_mixin._PP_FAILED_LOAD_KEY: tuple(failed_earlier),
            }
        )
    mb_metadata, outputs = [None], deque()
    with mock.patch.object(scheduler_pp_mixin, "set_time_batch"):
        stage._pp_launch_batch(0, batch, proxy, mb_metadata, outputs)
    return batch, mb_metadata[0], result, outputs


def _unchanged(rows):
    return all(
        row.discard_output_reason is None and not row.skip_radix_cache_insert
        for row in rows
    )


class TestLinkerHostVerdict(CustomTestCase):
    def _recv(self, stage, meta):
        with mock.patch.object(
            scheduler_pp_mixin, "get_parallel", return_value=stage.topology
        ):
            stage._pp_recv_linker_host_verdict(meta)

    def test_last_stage_sends_every_stages_failures_when_it_launches(self):
        stage = _verdict_stage(pp_rank=2, pp_size=3)
        rows = [_Row("a"), _Row("b"), _Row("c")]
        _, meta, _, outputs = _launch_verdict_batch(
            stage, rows, failed_here=["b"], failed_earlier=["a"]
        )
        tag = scheduler_pp_mixin._LINKER_VERDICT_TAG
        self.assertEqual(stage.sent, [(["a", "b"], True, tag)])
        self.assertEqual(meta.linker_failed_rids, ("a", "b"))
        # The send is waited for only once the first stage has received it.
        self.assertEqual(list(stage._pp_linker_verdict_origin_sends), [["send1"]])
        self.assertEqual(stage.committed, [])
        # The output no longer carries the verdict.
        ((_, output),) = outputs
        self.assertNotIn(scheduler_pp_mixin._PP_FAILED_LOAD_KEY, output.tensors)
        # Known failures only hold back sends; the verdict is applied later.
        self.assertEqual(stage._pp_linker_failed_rids, {"a", "b"})
        self.assertTrue(_unchanged(rows))
        # A batch whose loads all landed sends its (empty) verdict too.
        _launch_verdict_batch(stage, [_Row("d")])
        self.assertEqual(stage.sent[-1], ([], True, tag))

    def test_earlier_stage_passes_failures_forward_and_sends_no_verdict(self):
        stage = _verdict_stage(pp_rank=1, pp_size=3)
        rows = [_Row("a"), _Row("b")]
        _, meta, result, _ = _launch_verdict_batch(
            stage, rows, failed_here=["b"], failed_earlier=["a"]
        )
        self.assertEqual(stage.sent, [])
        # Not the verdict yet: later stages may fail more rows.
        self.assertEqual(meta.linker_failed_rids, ())
        self.assertEqual(stage._pp_linker_failed_rids, {"a", "b"})
        self.assertEqual(
            result.pp_hidden_states_proxy_tensors.tensors[
                scheduler_pp_mixin._PP_FAILED_LOAD_KEY
            ],
            ("a", "b"),
        )
        self.assertTrue(_unchanged(rows))
        # Known until their own verdict is applied, whatever launches meanwhile.
        _launch_verdict_batch(stage, [_Row("c")])
        self.assertEqual(stage._pp_linker_failed_rids, {"a", "b"})

    def test_switch_off_keeps_the_verdict_on_the_output(self):
        stage = _verdict_stage(pp_rank=1, pp_size=2, host_verdict=False)
        rows = [_Row("a"), _Row("b")]
        batch, meta, _, outputs = _launch_verdict_batch(stage, rows, failed_here=["b"])
        self.assertEqual(stage.sent, [])
        self.assertEqual(meta.linker_failed_rids, ())
        ((_, output),) = outputs
        self.assertEqual(output.tensors[scheduler_pp_mixin._PP_FAILED_LOAD_KEY], ("b",))
        # Preparing the received output applies it.
        rows[0].pp_linker_verdict_pending = True
        stage._pp_prep_batch_result(batch, meta, output)
        self.assertIsNotNone(rows[1].discard_output_reason)
        self.assertIsNone(rows[0].discard_output_reason)
        self.assertFalse(rows[0].pp_linker_verdict_pending)

    def test_verdict_is_passed_on_to_every_stage_but_the_last(self):
        tag = scheduler_pp_mixin._LINKER_VERDICT_TAG
        for pp_rank, relays in ((0, True), (1, True), (2, False)):
            with self.subTest(pp_rank=pp_rank):
                stage = _verdict_stage(pp_rank, pp_size=4)
                meta = PPBatchMetadata(can_run_cuda_graph=False, linker_load_reqs=())
                stage.inbox.append({tag: ["a"]})
                self._recv(stage, meta)
                self.assertEqual(meta.linker_failed_rids, ("a",))
                self.assertEqual(stage.sent, [(["a"], True, tag)] if relays else [])
                # Waited for with this iteration's requests.
                self.assertEqual(
                    stage._pp_verdict_send_work, ["send1"] if relays else []
                )

    def test_stage_that_marks_another_verdict_batch_fails_at_launch(self):
        """Verdict messages match batches by order, so a stage whose batch
        carries a verdict where the stage before it saw none (or the reverse)
        stops before it runs, sends or records anything for that batch."""
        for pp_rank in (1, 2):
            for marks_here in (True, False):
                with self.subTest(pp_rank=pp_rank, marks_here=marks_here):
                    stage = _verdict_stage(pp_rank, pp_size=3)
                    row = _Row("a")
                    if not marks_here:
                        row.pp_linker_verdict_end = 0
                    with self.assertRaisesRegex(
                        RuntimeError, "PP batch layout mismatch"
                    ):
                        _launch_verdict_batch(
                            stage,
                            [row],
                            failed_here=["a"],
                            earlier_marked=not marks_here,
                        )
                    self.assertEqual(stage.sent, [])
                    self.assertEqual(stage._pp_linker_failed_rids, set())
                    # The stages agree: it launches.
                    stage = _verdict_stage(pp_rank, pp_size=3)
                    row.pp_linker_verdict_end = 4 * marks_here
                    _, meta, _, _ = _launch_verdict_batch(
                        stage, [row], earlier_marked=marks_here
                    )
                    self.assertEqual(meta.linker_load_reqs is not None, marks_here)

    def test_each_stage_takes_the_verdict_where_it_cannot_stall_another(self):
        tag = scheduler_pp_mixin._LINKER_VERDICT_TAG
        row = _Row("a")
        row.pp_linker_verdict_pending = True

        def stage_with_a_launched_verdict_batch(pp_rank):
            stage = _verdict_stage(pp_rank, pp_size=3)
            meta = PPBatchMetadata(can_run_cuda_graph=False, linker_load_reqs=(row,))
            stage.mbs = [SimpleNamespace(reqs=[row]), None]
            stage.mb_metadata = [meta, None]
            return stage, meta

        # A middle stage: at the start of the iteration, behind the requests.
        stage, meta = stage_with_a_launched_verdict_batch(1)
        stage.inbox.append({tag: ["a"]})
        with mock.patch.object(
            scheduler_pp_mixin, "get_parallel", return_value=stage.topology
        ):
            self.assertIs(stage._pp_take_linker_host_verdict(0), meta)
        self.assertEqual(meta.linker_failed_rids, ("a",))
        self.assertFalse(stage.inbox)
        # No batch in the slot, or one without a verdict: nothing to take.
        self.assertIsNone(stage._pp_take_linker_host_verdict(1))
        meta.linker_load_reqs = None
        self.assertIsNone(stage._pp_take_linker_host_verdict(0))

        # The last stage has it already; by now the first stage received its
        # send, which is only then waited for.
        stage, meta = stage_with_a_launched_verdict_batch(2)
        meta.linker_failed_rids = ("a",)
        stage._pp_linker_verdict_origin_sends.append(["send1"])
        self.assertIs(stage._pp_take_linker_host_verdict(0), meta)
        self.assertEqual(stage.committed, [["send1"]])

        # The first stage: not before the result, the only wait on the last stage.
        stage, meta = stage_with_a_launched_verdict_batch(0)
        stage.inbox.append({tag: ["a"]})
        stage._pp_linker_failed_rids = {"a", "other"}
        with mock.patch.object(
            scheduler_pp_mixin, "get_parallel", return_value=stage.topology
        ):
            self.assertIs(stage._pp_take_linker_host_verdict(0), meta)
            self.assertEqual(len(stage.inbox), 1)
            stage._pp_apply_linker_host_verdict(stage.mbs[0], meta)
        self.assertFalse(stage.inbox)
        self.assertEqual(row.discard_output_reason.status_code, 503)
        self.assertTrue(row.skip_radix_cache_insert)
        self.assertFalse(row.pp_linker_verdict_pending)
        # Applied: the request's own state stops its sends from here on.
        self.assertEqual(stage._pp_linker_failed_rids, {"other"})

    def test_received_output_does_not_apply_a_host_verdict(self):
        stage = _verdict_stage(pp_rank=1, pp_size=2)
        row = _Row("a")
        batch, meta, _, outputs = _launch_verdict_batch(stage, [row], failed_here=["a"])
        row.pp_linker_verdict_pending = True
        stage._pp_prep_batch_result(batch, meta, outputs[0][1])
        # The loop applies it right before it processes the result.
        self.assertTrue(row.pp_linker_verdict_pending)
        self.assertTrue(_unchanged([row]))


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
