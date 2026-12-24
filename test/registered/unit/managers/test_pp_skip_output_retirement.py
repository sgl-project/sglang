"""A step's processing releases what its forward used (in the unified pool, the
pages pending on it), so the host must have seen that forward end by then: a
pipeline stage's received or skipped output, whose completion must be ordered
after the local forward's done event (neither the scheduler's current stream nor
the received outputs follow it), and a prebuilt step's inner idle forward.
"""

import contextlib
import functools
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import pp_local_result_key
from sglang.srt.distributed.utils import get_last_pp_stage_layers
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import pp_load_verdicts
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


class TestDeferredBootstrap(CustomTestCase):
    def test_deferred_requests_resolve_on_pp_consensus(self):
        for policy in ("early", "prefill_start", "prefill_complete"):
            with self.subTest(policy=policy):
                stage = _Stage()
                stage.waiting_queue = []
                stage.disagg_prefill_bootstrap_queue = mock.Mock()
                stage.move_bootstrapped_and_resolve_parked_pp = mock.Mock()
                cfg = SimpleNamespace(disaggregation_decode_allocation_policy=policy)
                with mock.patch.object(
                    scheduler_pp_mixin, "get_disagg", return_value=cfg
                ):
                    stage.process_bootstrapped_queue()
                consensus = stage.move_bootstrapped_and_resolve_parked_pp
                early = stage.disagg_prefill_bootstrap_queue.move_bootstrapped
                self.assertEqual(consensus.call_count, int(policy != "early"))
                self.assertEqual(early.call_count, int(policy == "early"))


def _batch():
    return SimpleNamespace(reqs=[object(), object()])


def _launch(
    stage,
    forward_result,
    *,
    batch=None,
    is_last_rank=False,
    comm_queue=None,
    forward=None,
):
    forward_stream = _Stream("forward")
    stage.forward_stream_ctx = stage.device_module.stream(forward_stream)
    stage._pp_wait_forward_dependencies = lambda: None
    stage.run_batch = lambda batch, pp_proxy_tensors: (
        (forward(batch) if forward else None) or forward_result
    )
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
    fields = dict(
        grammar=None,
        return_sampling_mask=False,
        bootstrap_host="10.0.0.1",
        disagg_pp_local_result=True,
        multimodal_inputs=None,
    )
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
    # SGLANG_PP_COMM_OVERLAP off: PP comm runs on the current stream.
    stage.pp_comm_stream, stage.pp_comm_stream_ctx = None, contextlib.nullcontext()
    stage._pp_local_outputs = {}
    # A receive no send matches, or a send no stage receives, hangs the ring.
    stage._pp_recv_dict_from_prev_stage = mock.Mock(side_effect=AssertionError)
    stage._pp_send_dict_to_next_stage = mock.Mock(side_effect=AssertionError)
    return stage


def _exchange(stage, pp_rank, next_first_rank_mb_id, next_mb_id, mbs, metas, queue):
    stage.mb_metadata = metas
    with (
        mock.patch.object(
            scheduler_pp_mixin,
            "get_parallel",
            return_value=SimpleNamespace(pp_rank=pp_rank, pp_size=2),
        ),
        mock.patch.object(scheduler_pp_mixin, "_is_npu", False),
        # Decided once, at launch: the exchange reads the micro-batch's metadata.
        mock.patch.object(stage, "_pp_pd_local_result", side_effect=AssertionError),
    ):
        return stage._pp_send_recv_and_preprocess_output_tensors(
            next_first_rank_mb_id, next_mb_id, mbs, metas, queue, None
        )


class _LoopStage(mock.Mock):
    """A stage in the PD prefill loop: the launch and the output exchange are the
    real ones, every other step is a no-op."""

    event_loop_pp_disagg_prefill = SchedulerPPMixin.event_loop_pp_disagg_prefill
    _pp_launch_batch = SchedulerPPMixin._pp_launch_batch
    _pp_commit_send_output_work_and_preprocess_output_tensors = (
        SchedulerPPMixin._pp_commit_send_output_work_and_preprocess_output_tensors
    )
    _pp_send_recv_and_preprocess_output_tensors = (
        SchedulerPPMixin._pp_send_recv_and_preprocess_output_tensors
    )
    _pp_send_output_to_next_stage = SchedulerPPMixin._pp_send_output_to_next_stage
    _pp_pd_local_result = SchedulerPPMixin._pp_pd_local_result
    _pp_make_local_result = SchedulerPPMixin._pp_make_local_result
    _pp_make_skip_output_result = SchedulerPPMixin._pp_make_skip_output_result
    _pp_result_done_event = SchedulerPPMixin._pp_result_done_event
    _pp_load_verdicts = None
    _pp_hold_for_load_verdict = SchedulerPPMixin._pp_hold_for_load_verdict
    _pp_process_settled_loads = SchedulerPPMixin._pp_process_settled_loads
    _pp_apply_linker_verdict = SchedulerPPMixin._pp_apply_linker_verdict


def _run_loop(is_last_rank, kv_writes, hf_config=None):
    """One micro-batch off the output ring through a PP2 stage's loop: launched in
    slot 0, processed an iteration later. Its forward queues ``kv_writes`` on the
    stream it runs on. Returns the stage, that stream, and what the host did, in
    order: the event it synchronized, "result", then "release" once the transfer
    queue holds a request to release. The model has 8 layers and ``hf_config``
    (by default no KV sharing)."""
    stage = _LoopStage()
    stage.model_config.num_hidden_layers = 8
    stage.model_config.hf_config = hf_config or SimpleNamespace()
    device = stage.device_module = _Device()
    forward_stream, copy_stream = _Stream("forward"), _Stream("copy")
    copy_stream.wait_stream = lambda stream: None
    stage.forward_stream_ctx = device.stream(forward_stream)
    stage.copy_stream, stage.copy_stream_ctx = copy_stream, device.stream(copy_stream)
    stage.pp_comm_stream_ctx = contextlib.nullcontext()
    stage.pp_group = SimpleNamespace(
        is_last_rank=is_last_rank, cpu_group=None, pp_sdma=None
    )
    stage.pp_loop_size = 2
    stage.mbs, stage.mb_metadata = [None, None], [None, None]
    stage.running_mbs, stage.last_mbs = [mock.Mock(), mock.Mock()], [None, None]
    stage.last_rank_comm_queue, stage._pp_local_outputs = deque(), {}
    stage.pp_outputs = stage._pp_skip_output_stream = None
    stage.enable_staging = False
    stage.enable_unified_cache_external_linker = False
    # A receive no send matches, or a send no stage receives, hangs the ring.
    stage._pp_recv_dict_from_prev_stage.side_effect = AssertionError
    stage._pp_send_dict_to_next_stage.side_effect = AssertionError
    stage._pp_recv_proxy_tensors.return_value = None
    stage.increment_scheduler_iterations.side_effect = [None, None, StopIteration]
    stage.pause_state.may_launch.side_effect = [True, False]
    stage.get_new_batch_prefill.return_value = SimpleNamespace(
        batch_to_run=_local_batch(spec_algorithm=SpeculativeAlgorithm.NONE),
        running_batch=mock.Mock(),
    )
    stage.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda batch: batch

    def forward(batch, pp_proxy_tensors):
        device.current_stream().waited.extend(kv_writes)
        return _forward_result()

    stage.run_batch = forward
    token_ids = torch.tensor([7])
    stage._pp_prepare_tensor_dict.return_value = {"next_token_ids": token_ids}
    stage._pp_prep_batch_result.return_value = SimpleNamespace(next_token_ids=token_ids)
    order, transfer_queue = [], []

    def process_result(batch, result):
        order.append("result")
        transfer_queue.extend(batch.reqs)

    def poll_transfers():
        if transfer_queue:
            order.append("release")
            transfer_queue.clear()

    stage._pp_process_batch_result.side_effect = process_result
    stage.process_disagg_prefill_transfer_queue.side_effect = poll_transfers
    parallel = SimpleNamespace(
        pp_rank=int(is_last_rank), pp_size=2, pp_async_batch_depth=0
    )
    with (
        mock.patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
        mock.patch.object(scheduler_pp_mixin, "_is_npu", False),
        mock.patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda votes, vote, group: votes.__setitem__(
                slice(None), [(False, True)] * 2
            ),
        ),
        mock.patch.object(
            _Event, "synchronize", lambda event: order.append(event), create=True
        ),
        contextlib.suppress(StopIteration),
    ):
        stage.event_loop_pp_disagg_prefill()
    return stage, forward_stream, order


class _VerdictStore(dict):
    """The consensus store of a first stage: the last stage's verdict shows up once
    the loop has asked ``delay`` times."""

    def __init__(self, delay, failed_rows):
        super().__init__()
        self.delay, self.failed_rows = delay, failed_rows

    def collect(self, key):
        assert key == "load-verdict-0"
        self.delay -= 1
        return [None, None if self.delay >= 0 else self.failed_rows]


def _run_loop_with_load(is_last_rank, failed_rids=(), delay=1, announces=None):
    """A micro-batch of requests a and b that loads external KV, off the output ring
    of a PP2 stage: launched in iteration 0 and complete in iteration 1. The first
    stage sees the last one's verdict ``delay`` settle rounds later; the last stage
    learns of it at the same time. With ``announces``, whether an earlier stage's
    announcer knows the proxy layout. Returns the stage and what happened, in order,
    each with its iteration."""
    stage = _LoopStage()
    stage.model_config.num_hidden_layers = 8
    stage.model_config.hf_config = SimpleNamespace()
    device = stage.device_module = _Device()
    forward_stream, copy_stream = _Stream("forward"), _Stream("copy")
    copy_stream.wait_stream = lambda stream: None
    stage.forward_stream_ctx = device.stream(forward_stream)
    stage.copy_stream, stage.copy_stream_ctx = copy_stream, device.stream(copy_stream)
    stage.pp_comm_stream_ctx = contextlib.nullcontext()
    rounds = [[]] * delay + [[tuple(failed_rids)]]
    stage.pp_group = SimpleNamespace(
        is_first_rank=not is_last_rank,
        is_last_rank=is_last_rank,
        cpu_group=None,
        pp_sdma=None if announces is None else object(),
        rank_in_group=int(is_last_rank),
        send_object=mock.Mock(return_value=[]),
        recv_object=mock.Mock(side_effect=rounds),
    )
    stage.pp_loop_size = 2
    stage.mbs, stage.mb_metadata = [None, None], [None, None]
    stage.running_mbs, stage.last_mbs = [mock.Mock(), mock.Mock()], [None, None]
    stage.last_rank_comm_queue, stage._pp_local_outputs = deque(), {}
    stage.pp_outputs = stage._pp_skip_output_stream = None
    stage.enable_staging = False
    stage.enable_unified_cache_external_linker = True
    stage._pp_recv_dict_from_prev_stage.side_effect = AssertionError
    stage._pp_send_dict_to_next_stage.side_effect = AssertionError
    stage._pp_recv_proxy_tensors.return_value = None
    stage._pp_mark_linker_verdict_batch.return_value = None
    stage.disagg_prefill_transfer_queue = []
    reqs = [
        _local_req(
            rid=rid,
            finished=lambda: False,
            pp_linker_verdict_pending=True,
            pp_linker_load_failed=False,
        )
        for rid in ("a", "b")
    ]
    batch = _local_batch(
        reqs=reqs,
        prefix_lens=[0, 0],
        extend_lens=[3, 4],
        pp_linker_load=True,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    store = _VerdictStore(delay, sum(1 << "ab".index(rid) for rid in failed_rids))
    stage.tree_cache.linker.pp_offload_store = store
    stage.chunked_req = reqs[0]
    iteration, order = [-1], []
    # Whole passes over the two slots, the last of them after the result.
    num_iterations = 2 * (delay // 2 + 3)

    def begin_iteration():
        iteration[0] += 1
        if iteration[0] == num_iterations:
            raise StopIteration

    def record(name):
        order.append((iteration[0], name))

    stage.increment_scheduler_iterations.side_effect = begin_iteration
    stage.get_new_batch_prefill.side_effect = lambda running_batch: SimpleNamespace(
        batch_to_run=batch if iteration[0] == 0 else None, running_batch=mock.Mock()
    )
    stage.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda batch: batch

    def forward(batch, pp_proxy_tensors):
        record("launch")
        result = _forward_result()
        result.pp_failed_load_rids = tuple(failed_rids) if is_last_rank else ()
        return result

    def mark_failed(rows, rids):
        assert rows == tuple(reqs)
        record(f"failed {','.join(rids)}")
        return [req for req in reqs if req.rid in rids]

    stage.run_batch = forward
    stage.tree_cache.mark_failed_linker_loads.side_effect = mark_failed
    token_ids = torch.tensor([7, 8])
    stage._pp_prepare_tensor_dict.return_value = {"next_token_ids": token_ids}
    stage._pp_prep_batch_result.return_value = SimpleNamespace(next_token_ids=token_ids)

    def process_result(batch, result):
        record("result")
        # Visible to every check for requests in flight until now.
        assert stage.mbs[2:] == [batch]

    stage._pp_process_batch_result.side_effect = process_result
    stage._pp_ingest_requests.side_effect = lambda: record("ingest")
    stage._pp_send_reqs_to_next_stage.side_effect = lambda reqs: record("relay") or []
    stage._pp_send_capacity_digest.side_effect = lambda: record("digest")
    stage._pp_send_proxy_to_next_stage.side_effect = lambda result: record("proxy")
    stage._pp_announce_proxy.side_effect = lambda *_: (
        record("announce") or bool(announces)
    )
    stage._pp_learn_proxy_layout.side_effect = lambda *_: record("learn")
    stage._pp_send_announced_proxy.side_effect = lambda *_: record("announced proxy")
    stage.on_idle.side_effect = lambda: record("idle")
    parallel = SimpleNamespace(
        pp_rank=int(is_last_rank), pp_size=2, pp_async_batch_depth=0
    )
    with (
        mock.patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
        mock.patch.object(scheduler_pp_mixin, "_is_npu", False),
        mock.patch.object(
            pp_load_verdicts, "all_reduce_attn_tp_cp", side_effect=lambda s, *_: s
        ),
        mock.patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda votes, vote, group: votes.__setitem__(
                slice(None), [(False, True)] * 2
            ),
        ),
        mock.patch.object(_Event, "synchronize", lambda event: None, create=True),
        contextlib.suppress(StopIteration),
    ):
        stage.event_loop_pp_disagg_prefill()
    return stage, store, order


class TestLocalResultWithLoad(CustomTestCase):
    """A local result whose micro-batch loaded external KV needs the last stage's
    verdict, and the loop reads requests while it is on its way."""

    def test_every_stage_goes_on_until_the_verdict(self):
        for is_last_rank in (False, True):
            for delay in (0, 1, 3):
                with self.subTest(is_last_rank=is_last_rank, delay=delay):
                    stage, store, order = _run_loop_with_load(is_last_rank, delay=delay)
                    # Complete in iteration 1, processed ``delay`` rounds later.
                    self.assertEqual(
                        [entry for entry in order if entry[1] == "result"],
                        [(1 + delay, "result")],
                    )
                    ingested = [i for i, name in order if name == "ingest"]
                    self.assertEqual(ingested, list(range(len(ingested))))
                    self.assertGreater(ingested[-1], 1 + delay)
                    self.assertEqual(stage.mbs, [None, None])
                    self.assertFalse(stage.chunked_req.pp_linker_verdict_pending)
                    self.assertEqual(store, {})

    def test_not_idle_while_a_result_is_held(self):
        # Launched in pass 0 (iterations 0 and 1), processed in iteration 5; pass 1
        # launched nothing but held the result.
        _, _, order = _run_loop_with_load(False, delay=4)
        self.assertIn((5, "result"), order)
        self.assertEqual([i for i, name in order if name == "idle"], [7, 9])

    def test_requests_go_on_before_the_launch_waits_for_a_load(self):
        _, _, order = _run_loop_with_load(is_last_rank=False)
        self.assertEqual(
            [name for i, name in order if i == 0],
            ["ingest", "relay", "digest", "launch", "proxy"],
        )
        _, _, order = _run_loop_with_load(is_last_rank=True)
        self.assertEqual([name for i, name in order if i == 0], ["ingest", "launch"])

    def test_the_proxy_is_announced_before_the_launch(self):
        _, _, order = _run_loop_with_load(is_last_rank=False, announces=True)
        self.assertEqual(
            [name for i, name in order if i == 0],
            ["ingest", "relay", "digest", "announce", "launch", "announced proxy"],
        )
        # Not known yet: the whole proxy goes after the launch and teaches the layout.
        _, _, order = _run_loop_with_load(is_last_rank=False, announces=False)
        self.assertEqual(
            [name for i, name in order if i == 0],
            ["ingest", "relay", "digest", "announce", "launch", "learn", "proxy"],
        )

    def test_no_announcement_before_an_output_on_the_ring(self):
        """With forwards in flight the last round's output leaves between the
        announcement and the launch, and the channel takes one message at a time."""
        stage, batch = _Stage(), _local_batch(extend_lens=[3, 4])
        for outputs, announced in (
            (PPProxyTensors({"next_token_ids": torch.tensor([7])}), False),
            (None, True),
        ):
            with self.subTest(announced=announced):
                announcer = mock.Mock(announce=mock.Mock(return_value=True))
                stage.pp_outputs = outputs
                self.assertIs(stage._pp_announce_proxy(announcer, batch), announced)
                self.assertEqual(announcer.announce.call_count, int(announced))

    def test_failed_loads_follow_an_announced_proxy(self):
        """Stage 0 announced a batch with loads and stage 1 launched it: the loads
        that failed on either end up in the result that stage 1 sends on."""
        wire = deque()
        sender, receiver = _Stage(), _Stage()
        sender.pp_group = SimpleNamespace(
            send_tensor_dict=lambda message, async_send: wire.append(message) or []
        )
        batch = _local_batch(reqs=[_local_req(rid="a")], pp_linker_load=True)
        result = _forward_result()
        result.pp_failed_load_rids = ("a",)
        result.pp_hidden_states_proxy_tensors = PPProxyTensors({})
        sender.launch_event = object()
        announcer = mock.Mock(send=mock.Mock(return_value=([], object())))
        sender._pp_send_announced_proxy(announcer, batch, result)
        announcer.send.assert_called_once_with({}, sender.launch_event)

        receiver._pp_recv_typed_dict = lambda expected_kind: (
            wire.popleft() if wire[0]["__msg_type__"] == expected_kind else None,
            None,
        )
        self.assertEqual(receiver._pp_recv_late_failed_loads(), ("a",))
        # Without loads nothing follows, and stage 1 waits for nothing.
        sender._pp_send_announced_proxy(announcer, _local_batch(), result)
        self.assertEqual(len(wire), 0)

    def test_a_failed_load_is_applied_before_the_result(self):
        for is_last_rank in (False, True):
            with self.subTest(is_last_rank=is_last_rank):
                stage, _, order = _run_loop_with_load(is_last_rank, failed_rids=("a",))
                self.assertEqual(
                    [entry for entry in order if entry[1] in ("failed a", "result")],
                    [(2, "failed a"), (2, "result")],
                )
                self.assertIs(stage._pending_chunked_abort_req, stage.chunked_req)

    def test_only_with_the_linker_and_a_verdict_wide_enough(self):
        stage = _local_stage(is_last_rank=False)
        batch = _local_batch(pp_linker_load=True)
        self.assertFalse(stage._pp_pd_local_result(batch))
        stage._pp_load_verdicts = object()
        self.assertTrue(stage._pp_pd_local_result(batch))
        batch.reqs = [_local_req()] * (pp_load_verdicts.MAX_VERDICT_ROWS + 1)
        self.assertFalse(stage._pp_pd_local_result(batch))


class TestLocalResult(CustomTestCase):
    """SGLANG_ENABLE_PP_PD_LOCAL_RESULT: a PD prefill micro-batch's result stays on
    each stage, so no stage posts an output send or receive for it."""

    def test_earlier_stage_processes_a_host_placeholder_after_its_own_forward(self):
        stage = _local_stage(is_last_rank=False)
        # A placeholder on the device would be read back through the schedule stream.
        stage.device = "cuda"
        forward_done = object()
        meta = PPBatchMetadata(
            can_run_cuda_graph=False, forward_done=forward_done, pd_local_result=True
        )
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
        meta = PPBatchMetadata(
            can_run_cuda_graph=False, forward_done=forward_done, pd_local_result=True
        )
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

    def test_next_proxy_receive_waits_for_the_forward_like_the_ring(self):
        """The output send made the comm stream wait for the micro-batch's forward,
        so the next proxy receive and its TP all-gather never ran beside that
        forward's TP all-reduces. A kept result must keep that wait."""
        for local in (True, False):
            with self.subTest(local=local):
                stage = _local_stage(is_last_rank=True)
                stage._pp_send_dict_to_next_stage = functools.partial(
                    SchedulerPPMixin._pp_send_dict_to_next_stage, stage
                )
                stage._pp_tensor_dict_inbox, stage.attn_tp_group = {}, None
                waited_at_recv = []

                def recv_tensor_dict(all_gather_group):
                    waited_at_recv.append(list(stage.device_module.current.waited))
                    return {"__msg_type__": "proxy"}

                stage.pp_group = SimpleNamespace(
                    is_first_rank=False,
                    is_last_rank=True,
                    send_tensor_dict=lambda **kwargs: [],
                    recv_tensor_dict=recv_tensor_dict,
                )
                ready = object()
                meta = PPBatchMetadata(can_run_cuda_graph=False, pd_local_result=local)
                kept = PPProxyTensors({"next_token_ids": torch.tensor([7])})
                queue = deque([(ready, kept)])
                _exchange(stage, 1, 0, 1, [_local_batch(), None], [meta, None], queue)
                stage._pp_recv_proxy_tensors()
                self.assertEqual(waited_at_recv, [[ready]])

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

    def test_last_stage_host_waits_for_what_the_forward_queued(self):
        """The last stage sends a micro-batch's last KV chunk from its result.
        What its host synchronizes before that is recorded on the forward's
        stream after ``run_batch`` returns. The forward is a stand-in: which
        stream a real worker queues each KV write on is not pinned here."""
        kv_writes = ["the forward's work"]
        stage, forward_stream, order = _run_loop(True, kv_writes)
        completion = order[0]
        self.assertEqual(order[1:], ["result", "release"])
        self.assertEqual(
            stage.disagg_prefill_bootstrap_queue.kv_manager.pp_local_result_last_stage_layers,
            range(4, 8),
        )
        self.assertIs(completion.stream, stage.copy_stream)
        ready, forward_done = completion.after
        self.assertIs(forward_done, stage.mb_metadata[0].forward_done)
        for event in (ready, forward_done):
            self.assertIs(event.stream, forward_stream)
            self.assertEqual(event.after, kv_writes)

    def test_earlier_stage_host_waits_for_its_own_forward(self):
        """An earlier stage completes the micro-batch alone. Its host synchronizes
        this stage's own forward of it (a stand-in, as above), then processes the
        result, which queues the requests' transfers; the loop polls finished
        transfers, whose release frees the rows that forward read, after that."""
        stage, forward_stream, order = _run_loop(False, ["the forward's work"])
        completion = order[0]
        self.assertEqual(order[1:], ["result", "release"])
        self.assertEqual(
            stage.disagg_prefill_bootstrap_queue.kv_manager.pp_local_result_last_stage_layers,
            range(4, 8),
        )
        (forward_done,) = completion.after
        self.assertIs(forward_done, stage.mb_metadata[0].forward_done)
        self.assertIs(forward_done.stream, forward_stream)
        self.assertEqual(forward_done.after, ["the forward's work"])

    def test_last_stage_layers_follow_the_kv_sharing_split(self):
        # Mistral Large 4: layers 39, 43, ..., 71 read layer 35's KV, so layers
        # 35-71 share the last stage; the even split starts it later.
        sources = [
            35 if layer >= 39 and layer % 4 == 3 else layer for layer in range(72)
        ]
        for pp_size, even_start in ((2, 36), (4, 54)):
            with self.subTest(pp_size=pp_size):
                self.assertEqual(
                    get_last_pp_stage_layers(72, pp_size, sources), range(35, 72)
                )
                self.assertEqual(
                    get_last_pp_stage_layers(72, pp_size, None), range(even_start, 72)
                )

    def test_loop_takes_the_last_stage_from_the_models_split(self):
        """The model splits along KV sharing only as a DSA model (deepseek_v2.py)."""
        # Layers 5 and 7 read layer 3's KV: the last of two stages holds 3-7.
        kv_sharing = {"kv_sharing_config": {"source_layers_str": "0,1,2,3,4,3,6,3"}}
        dsa = {"architectures": ["MistralLarge4ForCausalLM"], "index_topk": 4}
        for name, hf_config, last_stage in (
            ("KV-sharing DSA", SimpleNamespace(**dsa, **kv_sharing), range(3, 8)),
            ("DSA", SimpleNamespace(**dsa), range(4, 8)),
            ("not DSA", SimpleNamespace(**kv_sharing), range(4, 8)),
        ):
            for is_last_rank in (False, True):
                with self.subTest(name, is_last_rank=is_last_rank):
                    stage, _, _ = _run_loop(is_last_rank, [], hf_config)
                    self.assertEqual(
                        stage.disagg_prefill_bootstrap_queue.kv_manager.pp_local_result_last_stage_layers,
                        last_stage,
                    )

    def test_startup_vote_turns_it_on_only_when_every_stage_votes_for_it(self):
        """The local-result votes ride the early-send votes' collective. With mixed
        votes every stage keeps the ring and the KV manager gets no layers."""
        for votes in ((True, True), (False, True), (True, False), (False, False)):
            for pp_rank, local_vote in enumerate(votes):
                with self.subTest(votes=votes, pp_rank=pp_rank):
                    stage = _LoopStage()
                    stage.model_config.num_hidden_layers = 8
                    stage.model_config.hf_config = SimpleNamespace()
                    kv_manager = SimpleNamespace(pp_local_result_last_stage_layers=None)
                    stage.disagg_prefill_bootstrap_queue.kv_manager = kv_manager
                    stage.pp_group = SimpleNamespace(
                        is_last_rank=bool(pp_rank), cpu_group=object(), pp_sdma=None
                    )
                    stage._pp_pd_local_result_on = False
                    stage.disagg_prefill_early_send_on = False
                    # Here each stage's early-send vote is the opposite of its
                    # local-result vote.
                    stage._pp_pd_early_send_enabled.return_value = not local_vote
                    stage._pp_pd_local_result_enabled.return_value = local_vote
                    stage.pp_loop_size = 1
                    stage.increment_scheduler_iterations.side_effect = StopIteration

                    def gather(gathered, vote, *, group):
                        self.assertEqual(vote, (not local_vote, local_vote))
                        self.assertIs(group, stage.pp_group.cpu_group)
                        self.assertEqual(gathered, [None, None])
                        gathered[:] = [(not local, local) for local in votes]

                    with (
                        mock.patch.object(
                            scheduler_pp_mixin,
                            "get_parallel",
                            return_value=SimpleNamespace(pp_rank=pp_rank, pp_size=2),
                        ),
                        mock.patch(
                            "torch.distributed.all_gather_object", side_effect=gather
                        ) as all_gather,
                        self.assertRaises(StopIteration),
                    ):
                        stage.event_loop_pp_disagg_prefill()

                    all_gather.assert_called_once()
                    self.assertIs(stage._pp_pd_local_result_on, all(votes))
                    self.assertEqual(
                        kv_manager.pp_local_result_last_stage_layers,
                        range(4, 8) if all(votes) else None,
                    )
                    self.assertIs(stage.disagg_prefill_early_send_on, not any(votes))

    def test_stage_votes_against_it_where_an_earlier_stage_needs_the_ring(self):
        defaults = dict(
            env=True,
            backend="mooncake",
            policy="early",
            checksum=None,
            spec_relay=False,
            routed_experts=False,
            observer=None,
            # Five layers over two stages: the first holds two, the last three.
            pp_rank=0,
            pp_size=2,
            mla=False,
            kv_entries=2 * 2,
            layer_ids=[],
            npu=False,
            kv_sources=None,
        )

        def vote(**overrides):
            case = {**defaults, **overrides}
            stage = _Stage()
            stage.kv_checksum_computer = case["checksum"]
            stage._pp_spec_relay = case["spec_relay"]
            stage.model_config = SimpleNamespace(num_hidden_layers=5)
            stage._pp_kv_source_layers = case["kv_sources"]
            kv_manager = SimpleNamespace(
                is_mla_backend=case["mla"],
                kv_args=SimpleNamespace(
                    kv_data_ptrs=[0] * case["kv_entries"],
                    kv_layer_ids=case["layer_ids"],
                ),
            )
            # Only the Mooncake manager has the layout check.
            if case["backend"] == "mooncake":
                kv_manager.kv_layout_shows_pulled_layers = functools.partial(
                    MooncakeKVManager.kv_layout_shows_pulled_layers, kv_manager
                )
            stage.disagg_prefill_bootstrap_queue = SimpleNamespace(
                kv_manager=kv_manager
            )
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
                mock.patch.object(scheduler_pp_mixin, "_is_npu", case["npu"]),
                mock.patch.object(
                    scheduler_pp_mixin,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        pp_rank=case["pp_rank"], pp_size=case["pp_size"]
                    ),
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
        # The policy does not disable the gate; unknown registrations keep the ring.
        self.assertTrue(vote(policy="prefill_complete"))
        # Each stage counts its own layers' entries.
        self.assertTrue(vote(pp_rank=1, kv_entries=2 * 3))
        self.assertTrue(vote(mla=True, kv_entries=2))
        # Entries paired by layer id show which stages decode pulls, draft or not.
        self.assertTrue(vote(kv_entries=2 * 2 + 2, layer_ids=[0, 1, 0, 1, 5, 5]))
        # Layer 2 reads layer 1's KV: the model's first stage holds layers 0-2.
        self.assertTrue(vote(kv_sources=[0, 1, 1, 3, 4], kv_entries=2 * 3))
        for override in (
            dict(env=False),
            dict(pp_size=1),
            dict(npu=True),
            # By position, a decode with draft pointers reads like one that runs PP,
            dict(kv_entries=2 * 2 + 2),
            # and so does one with compressed MLA's buffer groups or a page envelope.
            dict(mla=True, kv_entries=2 * 2),
            dict(kv_entries=1),
            # The model's first stage holds three layers, not the even split's two.
            dict(kv_sources=[0, 1, 1, 3, 4]),
            # Only the Mooncake sender can leave the aux to another stage.
            dict(backend="nixl"),
            dict(checksum=object()),
            dict(spec_relay=True),
            dict(routed_experts=True),
            dict(observer=object()),
        ):
            with self.subTest(**override):
                self.assertFalse(vote(**override))

    def test_choice_is_frozen_before_forward(self):
        for eligible in (True, False):
            with self.subTest(eligible=eligible):
                stage = _local_stage(is_last_rank=False)
                req = _local_req(disagg_pp_local_result=eligible)
                _, metadata = _launch(
                    stage,
                    _forward_result(),
                    batch=_local_batch(
                        reqs=[req], spec_algorithm=SpeculativeAlgorithm.NONE
                    ),
                    forward=lambda batch: setattr(
                        req, "disagg_pp_local_result", not eligible
                    ),
                )
                self.assertIs(metadata.pd_local_result, eligible)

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
            (
                "decode PP",
                _local_batch(reqs=[_local_req(disagg_pp_local_result=False)]),
            ),
            (
                "mixed",
                _local_batch(
                    reqs=[_local_req(), _local_req(disagg_pp_local_result=False)]
                ),
            ),
            ("idle", _local_batch(forward_mode=ForwardMode.IDLE)),
        ):
            with self.subTest(name):
                self.assertFalse(stage._pp_pd_local_result(batch))
        stage._pp_pd_local_result_on = False
        self.assertFalse(stage._pp_pd_local_result(_local_batch()))


class _PrefillStage(SchedulerDisaggregationPrefillMixin, _Stage):
    """A PD prefill stage: the prefill and PP mixins, without a scheduler."""


class _BroadcastGroup:
    """PP0's ``broadcast_object``, which the stores built after it receive."""

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self.obj = obj
        return self.obj


class TestLocalResultBootstrap(CustomTestCase):
    def _decisions(self, votes, *, registered=False, tp_cp_vote=True, enabled=True):
        """Each stage's choice for room 7, whose vote on PP stage i is votes[i]
        (None: decode has not answered that stage). ``registered``: every decode
        PP0 knows pulls the last stage."""
        group = _BroadcastGroup()
        stores = [
            PPConsensusStore(len(votes), rank, group) for rank in range(len(votes))
        ]
        for store in stores:
            self.addCleanup(store.close)
        key = pp_local_result_key(7)
        for store, vote in zip(stores, votes):
            if vote is not None:
                store[key] = int(vote)
        expected = [None if vote is None else int(vote) for vote in votes]
        deadline = time.monotonic() + 30
        while stores[0].collect(key) != expected:
            self.assertLess(time.monotonic(), deadline, "votes never reached PP0")
            time.sleep(0.01)
        wire = []
        decisions = []
        reductions = []

        def reduce(values, *args):
            reductions.append(values.copy())
            return values[:-1] + [values[-1] and tp_cp_vote] if enabled else values

        for rank in range(len(votes)):
            stage = _PrefillStage()
            stage.scheduler_stage_metrics = None
            stage._pp_pd_local_result_on = enabled
            stage.waiting_queue = stage.disagg_prefill_transfer_queue = []
            stage.attn_cp_cpu_group = stage.attn_tp_cpu_group = None
            req = _local_req(
                bootstrap_room=7,
                pending_bootstrap=True,
                disagg_pp_local_result=False,
                disagg_kv_sender=SimpleNamespace(
                    bootstrap_room=7,
                    poll_pp_consensus=lambda: KVPoll.WaitingForInput,
                ),
            )

            def admit(dst, polls):
                self.assertEqual(polls, [KVPoll.WaitingForInput])
                req.pending_bootstrap = None in votes
                return [req]

            stage.disagg_prefill_bootstrap_queue = SimpleNamespace(
                queue=[req],
                pp_rank=rank,
                pp_size=len(votes),
                kv_manager=SimpleNamespace(
                    request_status=stores[rank],
                    registered_decodes_pull_last_pp_stage=lambda: registered,
                ),
                admit_room_waiters=lambda: None,
                move_bootstrapped=admit,
                pp_poll_send_window=mock.Mock(),
            )
            stage.pp_group = SimpleNamespace(
                recv_object=lambda **kw: wire[-1],
                send_object=lambda data, **kw: wire.append(data),
            )
            with mock.patch(
                "sglang.srt.disaggregation.utils.all_reduce_attn_tp_cp", reduce
            ):
                self.assertEqual(
                    stage.move_bootstrapped_and_resolve_parked_pp([]), [req]
                )
            decisions.append(stage._pp_pd_local_result(_local_batch(reqs=[req])))
        self.assertEqual(len(reductions), 1)
        self.assertEqual(len(reductions[0]), 2 if enabled else 1)
        return decisions

    def test_all_stages_pull_last_stage(self):
        self.assertEqual(self._decisions([True, True, True]), [True] * 3)

    def test_stage_disagreement_keeps_ring_on_every_stage(self):
        for votes in ([False, True, True], [True, False, True]):
            with self.subTest(votes=votes):
                self.assertEqual(self._decisions(votes), [False] * 3)

    def test_unanswered_request_follows_the_registered_decodes(self):
        for votes in ([None, None, None], [None, True, True]):
            for registered in (True, False):
                with self.subTest(votes=votes, registered=registered):
                    self.assertEqual(
                        self._decisions(votes, registered=registered), [registered] * 3
                    )

    def test_partial_answer_against_local_result_keeps_ring(self):
        self.assertEqual(
            self._decisions([None, False, True], registered=True), [False] * 3
        )

    def test_decode_registration_must_prove_it_pulls_last_stage(self):
        manager = mock.Mock(spec=MooncakeKVManager)
        pulls_last = functools.partial(
            MooncakeKVManager.decode_pulls_last_pp_stage, manager
        )
        manager.is_mla_backend = False
        manager.decode_kv_args_table = {
            "decode": SimpleNamespace(dst_kv_layer_ids=list(range(8)))
        }
        info = SimpleNamespace(is_dummy=False, mooncake_session_id="decode")
        # An MLA decode rank paired with another prefill TP rank takes neither KV
        # nor aux from this one; it is skipped before its registration is read.
        dummy = SimpleNamespace(is_dummy=True, mooncake_session_id="other")
        manager.transfer_infos = {7: {"decode": info, "other": dummy}}
        self.assertTrue(pulls_last(7, range(4, 8)))
        manager.decode_kv_args_table["decode"].dst_kv_layer_ids = list(range(4))
        self.assertFalse(pulls_last(7, range(4, 8)))
        manager.decode_kv_args_table.clear()
        self.assertFalse(pulls_last(7, range(4, 8)))
        manager.transfer_infos.clear()
        self.assertFalse(pulls_last(7, range(4, 8)))

    def test_every_registered_decode_must_pull_last_stage(self):
        manager = mock.Mock(spec=MooncakeKVManager)
        manager.is_mla_backend = False
        manager.pp_local_result_last_stage_layers = range(4, 8)
        manager.decode_kv_args_table = {}

        def pull_last():
            return MooncakeKVManager.registered_decodes_pull_last_pp_stage(manager)

        self.assertFalse(pull_last())
        peers = manager.decode_kv_args_table
        peers["whole"] = SimpleNamespace(dst_kv_layer_ids=list(range(8)))
        self.assertTrue(pull_last())
        peers["first half"] = SimpleNamespace(dst_kv_layer_ids=list(range(4)))
        self.assertFalse(pull_last())

    def test_tp_cp_disagreement_keeps_ring(self):
        self.assertEqual(self._decisions([True, True], tp_cp_vote=False), [False] * 2)

    def test_disabled_gate_keeps_ring_without_extra_poll_bits(self):
        self.assertEqual(self._decisions([True, True], enabled=False), [False] * 2)

    def test_registration_publishes_vote_before_ready(self):
        for rank, pulls_last, expected in ((0, True, 1), (0, False, 0), (1, False, 1)):
            with self.subTest(rank=rank, pulls_last=pulls_last):
                # A spec mock passes the isinstance check of zero-argument super().
                manager = mock.Mock(spec=MooncakeKVManager)
                manager.pp_local_result_last_stage_layers = range(4, 8)
                manager.pp_rank, manager.pp_size = rank, 2
                manager.request_status = {}
                manager.decode_pulls_last_pp_stage = mock.Mock(return_value=pulls_last)

                def ready(room):
                    self.assertEqual(
                        manager.request_status[pp_local_result_key(room)], expected
                    )
                    return 0

                with mock.patch.object(
                    CommonKVManager,
                    "_on_transfer_info_ready_locked",
                    side_effect=ready,
                ):
                    self.assertEqual(
                        MooncakeKVManager._on_transfer_info_ready_locked(manager, 7), 0
                    )
                self.assertEqual(manager.decode_pulls_last_pp_stage.called, rank == 0)

    def test_disabled_gate_publishes_no_vote(self):
        manager = mock.Mock(spec=MooncakeKVManager)
        # A spec mock answers every class attribute; keep the class default.
        manager.pp_local_result_last_stage_layers = (
            MooncakeKVManager.pp_local_result_last_stage_layers
        )
        manager.request_status = {}
        with mock.patch.object(
            CommonKVManager, "_on_transfer_info_ready_locked", return_value=0
        ):
            MooncakeKVManager._on_transfer_info_ready_locked(manager, 7)
        self.assertEqual(manager.request_status, {})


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
