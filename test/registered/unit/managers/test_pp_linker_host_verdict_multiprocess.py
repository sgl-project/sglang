"""A linker load verdict sent as a host message
(SGLANG_ENABLE_PP_LINKER_HOST_VERDICT), in the real PP prefill loop: one gloo
process per stage, with scheduling, forward, linker and KV transfer stood in.

Every stage must apply the same verdict to the same batch at the same step,
whichever stage's load failed and whether or not the batch's output is sent;
no stage may wait on a message another stage is not about to send.
"""

import functools
import os
import pickle
import tempfile
import unittest

import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=170, stage="weekly", runner_config="cpu")

_CHUNK = 8


class _LoopDone(Exception):
    pass


def _stage_worker(rank, path, case):
    """One stage of the real PP prefill loop. A request is a row
    ``(rid, prompt tokens, linker boundary)``; a prompt longer than a chunk runs
    one chunk an iteration, alone unless a ``_JOINS_A_CHUNK`` row is next.
    ``case["fail"]`` lists the ``(stage, rid)`` loads that fail, and
    ``case["disagrees"]`` the rows a stage alone takes for a verdict batch, or
    alone does not. ``case["mla"]`` gives the stage a KV layout that early send
    does not admit."""
    from collections import deque
    from contextlib import ExitStack, nullcontext
    from datetime import timedelta
    from types import SimpleNamespace as NS

    import torch
    import torch.distributed as dist

    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
    from sglang.srt.environ import envs
    from sglang.srt.managers import scheduler_pp_mixin
    from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.test.test_utils import published_topology

    pp_size = case["pp_size"]
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=pp_size,
        timeout=timedelta(seconds=60),
    )
    # One rank per stage: the attention TP broadcast is the identity.
    scheduler_pp_mixin.attn_cp_tp_broadcast_pyobj = lambda data: data
    scheduler_pp_mixin.set_time_batch = lambda *args, **kwargs: None
    scheduler_pp_mixin._may_send_last_chunk_early = lambda req: True
    # Tensor dicts go as host messages, sent and received where the loop does.
    tags = {"proxy": 11, "output": 12}
    fail = {tuple(entry) for entry in case["fail"]}
    disagrees = {tuple(entry) for entry in case.get("disagrees", ())}

    class Event:
        def record(self, stream=None):
            pass

        def query(self):
            return True

        def synchronize(self):
            pass

    class Stream:
        def wait_event(self, event):
            pass

        def wait_stream(self, stream):
            pass

    stream = Stream()

    class Req:
        def __init__(self, rid, tokens, boundary):
            self.rid = rid
            self.origin_input_ids = [0] * tokens
            self.prefix_len = self.extend_end = 0
            self.pp_linker_verdict_end = self.external_cache_hit_length = boundary
            if (rank, rid) in disagrees:
                self.pp_linker_verdict_end = _CHUNK - boundary
            self.pp_linker_verdict_pending = False
            self.pp_external_boundary_frozen = True
            self.pending_bootstrap = False
            self.metadata_buffer_index = 0
            self.discard_output_reason = None
            self.skip_radix_cache_insert = False
            self.to_finish = self.finished_reason = None
            self.disagg_kv_sender = NS(
                kv_mgr=NS(decode_pulls_last_pp_stage=lambda room, layers: True),
                bootstrap_room=0,
                _next_send_wait_event=None,
            )

        def request_discard(self, reason):
            self.discard_output_reason = reason

    class Stage(SchedulerDisaggregationPrefillMixin, SchedulerPPMixin):
        def __init__(self):
            self.device = "cpu"
            self.device_module = NS(
                Event=Event, Stream=Stream, current_stream=lambda: stream
            )
            self.forward_stream_ctx = self.copy_stream_ctx = nullcontext()
            self.copy_stream = self.schedule_stream = stream
            self.spec_algorithm = SpeculativeAlgorithm.NONE
            self.token_to_kv_pool_allocator = None
            self.enable_unified_cache_external_linker = True
            self.enable_staging = False
            self.kv_checksum_computer = None
            self.tree_cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
            self.disagg_prefill_bootstrap_queue = NS(
                kv_manager=NS(
                    is_mla_backend=case.get("mla", False),
                    kv_args=NS(state_types=[]),
                )
            )
            self.model_config = NS(num_hidden_layers=2 * pp_size)
            self.pp_group = NS(
                is_first_rank=rank == 0,
                is_last_rank=rank == pp_size - 1,
                cpu_group=dist.group.WORLD,
            )
            self.world_group = NS(cpu_group=dist.group.WORLD)
            self.pause_state = NS(may_launch=lambda: True)
            self.flush_wrapper = NS(prepare_pp_probe=lambda vote: False)
            self.checkpoint_manager = NS(pp_step=lambda all_ranks: None)
            self.dp_attn_adapter = NS(maybe_prepare_mlp_sync_batch=lambda batch: batch)
            self.invariant_checker = NS(run=lambda *args: None)
            self.future_map = NS(stash=lambda *args: None)
            self.tp_worker = NS(model_runner=NS(sampling_observer=None))
            self.disagg_prefill_transfer_queue = []
            self.chunked_req = None
            self._pending_chunked_abort_req = None
            self.round = self.forward_ct = 0
            self.queue = deque()
            # What every stage must do alike, and what only this stage does.
            self.log, self.sends, self.output_messages = [], [], 0

        def increment_scheduler_iterations(self):
            self.round += 1

        def ingest_requests(self, stop_at_pause=False):
            if rank:
                received = self._pp_recv_pyobj_from_prev_stage()
            else:
                rows = case["script"].get(self.round)
                received = [] if rows is None else [rows]
            self.queue.extend(received)
            return received

        def process_bootstrapped_queue(self):
            pass

        def _process_hicache_events(self):
            pass

        def process_disagg_prefill_transfer_queue(self):
            pass

        def _apply_war_barrier(self):
            pass

        def _pp_wait_forward_dependencies(self):
            pass

        def process_pending_chunked_abort(self):
            req = self._pending_chunked_abort_req
            if req is None or req.pp_linker_verdict_pending:
                return
            self._pending_chunked_abort_req = None
            if self.chunked_req is req:
                # Its remaining chunks never run.
                self.chunked_req = None
                self.log.append((self.round, "chunked abort", req.rid))

        def process_prefill_chunk(self, last_batch, running_batch, hold_chunk=False):
            if self.chunked_req is not None and hold_chunk:
                self.log.append((self.round, "held chunk", self.chunked_req.rid))

        def get_new_batch_prefill(self, running_batch):
            rows = []
            chunked = self.chunked_req
            if chunked is not None:
                # The next chunk runs ahead of the verdict unless the case says
                # it cannot; then nothing is scheduled until the verdict.
                if not (case.get("hold") and chunked.pp_linker_verdict_pending):
                    rows = [chunked]
                    if self.queue and self.queue[0][0][0] in _JOINS_A_CHUNK:
                        rows += [Req(*row) for row in self.queue.popleft()]
            elif self.queue:
                rows = [Req(*row) for row in self.queue.popleft()]
            batch = None
            if rows:
                self.chunked_req = None
                for req in rows:
                    req.prefix_len = req.extend_end
                    req.extend_end = min(
                        req.prefix_len + _CHUNK, len(req.origin_input_ids)
                    )
                    if req.extend_end < len(req.origin_input_ids):
                        self.chunked_req = req
                self.forward_ct += 1
                batch = NS(
                    reqs=rows,
                    forward_mode=ForwardMode.EXTEND,
                    prefix_lens=[req.prefix_len for req in rows],
                    extend_lens=[req.extend_end - req.prefix_len for req in rows],
                    chunked_req=self.chunked_req,
                    pp_linker_load=False,
                    contains_last_prefill_chunk=any(
                        req is not self.chunked_req for req in rows
                    ),
                    return_logprob=False,
                    forward_iter=self.forward_ct,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    req_pool_indices=None,
                    input_ids=None,
                )
                self.log.append((self.round, "launch", tuple(req.rid for req in rows)))
            return NS(batch_to_run=batch, running_batch=running_batch)

        def run_batch(self, batch, pp_proxy_tensors):
            failed = ()
            if batch.pp_linker_load:
                # A row loads in the chunk that covers its boundary.
                failed = tuple(
                    req.rid
                    for req in batch.reqs
                    if (rank, req.rid) in fail
                    and req.prefix_len < req.external_cache_hit_length <= req.extend_end
                )
            return GenerationBatchResult(
                next_token_ids=torch.arange(len(batch.reqs)),
                pp_failed_load_rids=failed,
                pp_hidden_states_proxy_tensors=PPProxyTensors(
                    {"hidden_states": torch.zeros(1)}
                ),
            )

        def _pp_send_dict_to_next_stage(
            self, tensor_dict, async_send=True, msg_type="default", ready_event=None
        ):
            self.output_messages += msg_type == "output"
            return self._pp_send_pyobj_to_next_stage(
                [dict(tensor_dict)], async_send=True, tag=tags[msg_type]
            )

        def _pp_recv_proxy_tensors(self):
            if self.pp_group.is_first_rank:
                return None
            (tensors,) = self._pp_recv_pyobj_from_prev_stage(tag=tags["proxy"])
            return PPProxyTensors(tensors)

        def _pp_recv_dict_from_prev_stage(self):
            (tensors,) = self._pp_recv_pyobj_from_prev_stage(tag=tags["output"])
            return tensors, None

        def _send_kv(self, req, end_idx, first_output_id=None, send_aux=True):
            self.sends.append((req.rid, "first token" if send_aux else "kv only"))

        def _pp_apply_linker_verdict(self, batch, mb_metadata, failed_rids):
            self.log.append(
                (
                    self.round,
                    "verdict",
                    tuple(req.rid for req in mb_metadata.linker_load_reqs or ()),
                    tuple(failed_rids),
                )
            )
            super()._pp_apply_linker_verdict(batch, mb_metadata, failed_rids)

        def _pp_process_batch_result(self, batch, result):
            rids = tuple(req.rid for req in batch.reqs)
            if result.skipped_output_comm:
                self.sends.append(((self.round, rids), "no output message"))
            self.log.append((self.round, "result", rids))
            for req in batch.reqs:
                if req is batch.chunked_req:
                    continue
                if req.discard_output_reason is not None:
                    self._forget_early_sent_last_chunk(req)
                    self.log.append(
                        (
                            self.round,
                            "abort",
                            req.rid,
                            req.discard_output_reason.status_code,
                        )
                    )
                elif not req.skip_radix_cache_insert:
                    self.log.append((self.round, "insert", req.rid))
                    if not self._forget_early_sent_last_chunk(req):
                        self.sends.append((req.rid, "at result"))

        def on_idle(self):
            if self.round >= case["rounds"]:
                raise _LoopDone()

    stage = Stage()
    try:
        with ExitStack() as stack:
            stack.enter_context(
                published_topology(
                    role="scheduler",
                    ranks={"world_rank": rank},
                    pp_size=pp_size,
                    pp_async_batch_depth=case.get("depth", 0),
                )
            )
            stack.enter_context(
                envs.SGLANG_ENABLE_PP_LINKER_HOST_VERDICT.override(case["host_verdict"])
            )
            stack.enter_context(
                envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True)
            )
            try:
                stage.event_loop_pp_disagg_prefill()
            except _LoopDone:
                pass
            except Exception as error:
                with open(f"{path}.failed{rank}", "w") as f:
                    f.write(f"{type(error).__name__}: {error}")
                raise
            for work in (
                stage.send_req_work,
                stage.send_proxy_work,
                stage.send_output_work,
            ):
                stage._pp_commit_comm_work(work)
        with open(f"{path}.stage{rank}", "wb") as f:
            pickle.dump(
                {
                    "log": stage.log,
                    "sends": stage.sends,
                    "output_messages": stage.output_messages,
                    "host_verdict": stage._pp_linker_host_verdict,
                    "early_send": stage.disagg_prefill_early_send_on,
                    "unsent_verdicts": len(stage._pp_linker_verdict_origin_sends),
                    "failures_left": sorted(stage._pp_linker_failed_rids),
                },
                f,
            )
    finally:
        dist.destroy_process_group()


# Loads fail on the first stage ("f0", "j"), the second ("f1", "g": the middle
# stage of three or more, the last of two) and the last ("fl", "i"). A row is
# (rid, prompt tokens, linker boundary); a boundary of 0 loads nothing.
_SCRIPT = {
    1: [("a", 8, 8)],
    2: [("b", 8, 0)],
    3: [("f0", 8, 8), ("c", 8, 8)],
    4: [("f1", 8, 8), ("d", 8, 0)],
    5: [("fl", 8, 8)],
    # Two chunks, the first carries the verdict and its load fails; the last
    # chunk runs ahead of that verdict.
    6: [("g", 16, 8)],
    7: [("h", 16, 8)],
    # Three chunks, the second carries the verdict.
    8: [("i", 24, 16)],
    # Eight chunks: the verdict arrives while it still has chunks to run.
    9: [("j", 64, 8), ("k", 8, 8)],
    10: [("m", 8, 8)],
    # The last chunk of a request whose load failed shares its batch with a
    # request that has a verdict of its own.
    28: [("p", 16, 8)],
    29: [("n", 8, 8)],
}
_JOINS_A_CHUNK = ("n",)
_LANDED = ("a", "b", "c", "d", "h", "k", "m", "n")
_FAILED_AT_RESULT = {"f0": 0, "f1": 1, "fl": -1, "g": 1, "i": -1, "p": 0}
_FAILED_WHILE_CHUNKING = {"j": 0}


def _case(pp_size, host_verdict, depth=0, rounds=480, **extra):
    script = dict(_SCRIPT)
    # A long tail of single requests and two-chunk requests, with and without a
    # verdict, some failing on each stage in turn.
    tail_failures = {}
    for r in range(40, 200):
        rid, tokens = f"t{r}", _CHUNK * (1 + (r % 3 == 0))
        script[r] = [(rid, tokens, _CHUNK * (r % 2))]
        if r % 2 and r % 5 == 0:
            tail_failures[rid] = r % pp_size
    fail = [
        (stage % pp_size, rid)
        for rid, stage in (
            _FAILED_AT_RESULT | _FAILED_WHILE_CHUNKING | tail_failures
        ).items()
    ]
    return dict(
        pp_size=pp_size,
        depth=depth,
        host_verdict=host_verdict,
        script=script,
        fail=fail,
        rounds=rounds,
        **extra,
    )


def _run(case):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rendezvous")
        mp.spawn(_stage_worker, args=(path, case), nprocs=case["pp_size"], join=True)
        stages = []
        for rank in range(case["pp_size"]):
            with open(f"{path}.stage{rank}", "rb") as f:
                stages.append(pickle.load(f))
        return stages


@functools.lru_cache(maxsize=None)
def _run_script(pp_size, host_verdict, depth, mla):
    """What every stage logged for ``_SCRIPT``; the tests that read a shape share
    one run of it. No defaults: the cache keys on the arguments as passed."""
    return _run(_case(pp_size, host_verdict, depth, mla=mla))


def _entries(stage, kind):
    return [entry for entry in stage["log"] if entry[1] == kind]


class TestLinkerHostVerdictInThePipelineLoop(CustomTestCase):
    def _check_outcomes(self, case, stages, chunk_aborted=_FAILED_WHILE_CHUNKING):
        """``chunk_aborted``: the failed requests whose verdict arrives while
        they still have a chunk to run; the others abort at their last result."""
        failed_stage = {rid: stage for stage, rid in case["fail"]}
        log = stages[0]["log"]
        # Every stage launched, applied, aborted and inserted alike, in the same
        # iterations.
        for rank, stage in enumerate(stages[1:], start=1):
            self.assertEqual(stage["log"], log, f"stage {rank} differs from stage 0")
        aborted = {rid: status for _, _, rid, status in _entries(stages[0], "abort")}
        inserted = {rid for _, _, rid in _entries(stages[0], "insert")}
        self.assertEqual(
            {rid for _, _, rid in _entries(stages[0], "chunked abort")},
            set(chunk_aborted),
        )
        self.assertEqual(set(aborted), set(failed_stage) - set(chunk_aborted))
        self.assertEqual(set(aborted.values()), {503})
        launched = {rid for _, _, rids in _entries(stages[0], "launch") for rid in rids}
        self.assertEqual(inserted, launched - set(failed_stage))
        self.assertTrue(set(_LANDED) <= inserted)
        # Each verdict names exactly its batch's failed rows, and is applied
        # before that batch's result is processed.
        verdicts = _entries(stages[0], "verdict")
        self.assertEqual(
            {rid for _, _, _, failed in verdicts for rid in failed}, set(failed_stage)
        )
        named = set()
        for entry in verdicts:
            _, _, rows, failed = entry
            # A row fails in the verdict of the chunk that loaded for it.
            self.assertEqual(set(failed), set(rows) & set(failed_stage) - named)
            named.update(failed)
            # One result is processed an iteration: this batch's.
            self.assertLess(log.index(entry), log.index((entry[0], "result", rows)))
        return verdicts

    def test_every_stage_applies_the_same_verdict_at_the_same_step(self):
        """A load fails on the first, a middle or the last stage; with two to
        four stages, and with a batch in flight beyond the stage count."""
        for pp_size, depth in ((2, 0), (3, 0), (4, 0), (3, 1)):
            with self.subTest(pp_size=pp_size, depth=depth):
                case = _case(pp_size, host_verdict=True, depth=depth)
                stages = _run_script(pp_size, True, depth, False)
                self.assertTrue(all(stage["host_verdict"] for stage in stages))
                self.assertTrue(all(stage["early_send"] for stage in stages))
                self._check_outcomes(case, stages)
                # Every verdict message was received and no failure outlives
                # its verdict.
                for stage in stages:
                    self.assertEqual(stage["unsent_verdicts"], 0)
                    self.assertEqual(stage["failures_left"], [])
                self._check_sends(case, stages)

    def _check_sends(self, case, stages):
        """Who sent a request's last chunk when its own forward ended."""
        pp_size = case["pp_size"]
        failed_stage = {rid: stage for stage, rid in case["fail"]}
        for rank, stage in enumerate(stages):
            is_last = rank == pp_size - 1
            early = {
                rid for rid, how in stage["sends"] if how in ("kv only", "first token")
            }
            hows = {how for _, how in stage["sends"] if isinstance(_, str)}
            self.assertNotIn("kv only" if is_last else "first token", hows)
            for rid in _LANDED:
                self.assertIn(rid, early, f"stage {rank} did not send {rid} early")
            for rid, failed_at in failed_stage.items():
                if rid in _FAILED_WHILE_CHUNKING:
                    self.assertNotIn(rid, early)
                    continue
                # Stages before the failure cannot know of it; the failing stage
                # and every later one hold the chunk back, the last one always.
                self.assertEqual(
                    rid in early,
                    rank < failed_at,
                    f"stage {rank}, {rid} failed on stage {failed_at}",
                )
            # A failed row's KV never leaves at its result either.
            self.assertFalse(
                {rid for rid, how in stage["sends"] if how == "at result"}
                & set(failed_stage)
            )

    def test_verdict_chunk_needs_no_output_message(self):
        """A chunk that only carries a verdict skips the output trip once the
        verdict is a host message; with the switch off the trip stays, and both
        settings abort and insert the same requests in the same iterations."""
        on, off = (_run_script(3, host, 0, False) for host in (True, False))
        self.assertFalse(any(stage["host_verdict"] for stage in off))
        # The external linker keeps early send off without host verdicts.
        self.assertFalse(any(stage["early_send"] for stage in off))
        verdicts = self._check_outcomes(_case(3, host_verdict=True), on)
        self._check_outcomes(_case(3, host_verdict=False), off)
        # By the iteration that processes them: a request's chunks share a rid.
        verdict_chunks = {
            (r, rows) for r, _, rows, _ in verdicts if rows in (("g",), ("h",), ("i",))
        }
        self.assertEqual(len(verdict_chunks), 3)

        def skipped(stages):
            return {
                chunk
                for chunk, how in stages[-1]["sends"]
                if how == "no output message"
            }

        self.assertTrue(verdict_chunks <= skipped(on))
        self.assertFalse(verdict_chunks & skipped(off))
        self.assertLess(on[-1]["output_messages"], off[-1]["output_messages"])
        # Same outcome either way. The switch moves a verdict within its
        # iteration (from the output's receipt to right before the result).
        self.assertEqual(sorted(on[0]["log"]), sorted(off[0]["log"]))

    def test_kv_layout_without_early_send_takes_host_verdicts(self):
        """The KV layouts the in-tree linker backends serve keep early send off.
        The verdict is still a host message applied before the result; every
        last chunk leaves at its result as with the switch off, and a failed
        row's never does."""
        case = _case(3, host_verdict=True, mla=True)
        on, off = _run_script(3, True, 0, True), _run_script(3, False, 0, False)
        self.assertTrue(all(stage["host_verdict"] for stage in on))
        self.assertFalse(any(stage["early_send"] for stage in on))
        self._check_outcomes(case, on)
        self.assertEqual(sorted(on[0]["log"]), sorted(off[0]["log"]))
        self.assertLess(on[-1]["output_messages"], off[-1]["output_messages"])
        failed = {rid for _, rid in case["fail"]}
        for stage, stage_off in zip(on, off):
            self.assertEqual(stage["unsent_verdicts"], 0)
            self.assertEqual(stage["failures_left"], [])
            self.assertFalse(
                {how for _, how in stage["sends"]} & {"kv only", "first token"}
            )
            sent = sorted(rid for rid, how in stage["sends"] if how == "at result")
            self.assertEqual(
                sent,
                sorted(rid for rid, how in stage_off["sends"] if how == "at result"),
            )
            self.assertFalse(set(sent) & failed)

    def test_scheduling_held_for_a_verdict_resumes_when_it_arrives(self):
        """Where the next chunk may not run ahead, nothing is scheduled between
        a verdict chunk's launch and its verdict, on any stage; the verdict
        releases a row that loaded and stops one that failed."""
        case = _case(3, host_verdict=True, hold=True)
        stages = _run(case)
        tokens = {rid: n for rows in case["script"].values() for rid, n, _ in rows}
        # A failed request with chunks left stops at its verdict.
        self._check_outcomes(
            case,
            stages,
            chunk_aborted={rid for _, rid in case["fail"] if tokens[rid] > _CHUNK},
        )
        applied = {rows: r for r, _, rows, _ in _entries(stages[0], "verdict")}
        launches = _entries(stages[0], "launch")
        for rid, runs_on in (("h", True), ("g", False), ("j", False)):
            chunks = [r for r, _, rids in launches if rid in rids]
            verdict_round = next(r for rows, r in applied.items() if rid in rows)
            # Its first chunk carries the verdict; no launch until it is applied.
            self.assertEqual(
                [r for r, _, _ in launches if chunks[0] < r <= verdict_round], []
            )
            self.assertEqual(len(chunks) > 1, runs_on, rid)

    def test_stage_that_disagrees_on_a_verdict_batch_fails_at_launch(self):
        """The first, a middle or the last stage alone takes "b" for a verdict
        batch, or "c" for none. The first stage that differs from the one before
        it raises when it launches that batch: no stage waits for a verdict
        nobody sends, or applies one to another batch."""
        script = {
            1: [("a", 8, 8)],
            2: [("b", 8, 0)],
            3: [("x", 8, 8)],
            4: [("c", 8, 8)],
            5: [("y", 8, 8)],
            6: [("d", 8, 8)],
        }
        for stage, rid, raises_on in ((0, "b", 1), (1, "c", 1), (2, "b", 2)):
            with self.subTest(stage=stage, rid=rid):
                case = dict(
                    pp_size=3,
                    host_verdict=True,
                    script=script,
                    fail=[(0, "x"), (2, "y")],
                    disagrees=[(stage, rid)],
                    rounds=30,
                )
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "rendezvous")
                    with self.assertRaises(Exception):
                        mp.spawn(_stage_worker, args=(path, case), nprocs=3, join=True)
                    failed = f"{path}.failed{raises_on}"
                    self.assertTrue(os.path.exists(failed), os.listdir(tmp))
                    with open(failed) as f:
                        error = f.read()
                self.assertIn("RuntimeError: PP batch layout mismatch", error)
                self.assertIn(f"(('{rid}', 0, 8),)", error)


if __name__ == "__main__":
    unittest.main()
