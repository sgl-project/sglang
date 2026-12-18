import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.io_struct import (
    CheckpointReqInput,
    CheckpointReqType,
    CheckpointState,
    ReleaseMemoryOccupationReqOutput,
)
from sglang.srt.managers.scheduler_components.checkpoint_manager import (
    SchedulerCheckpointManager,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Group:
    """A process group of ranks that run on threads, one per rank."""

    def __init__(self, size):
        # A rank that skips a collective breaks it instead of hanging the test.
        self._barrier = threading.Barrier(size, timeout=5)
        self._values = [None] * size

    def all_gather_object(self, rank):
        def gather(obj):
            self._values[rank] = obj
            self._barrier.wait()
            out = list(self._values)
            self._barrier.wait()
            return out

        return gather

    def all_true(self, rank):
        return lambda ok: all(self.all_gather_object(rank)(ok))


def _on_ranks(*calls):
    """Run each rank's call on its own thread, as the ranks run in parallel."""
    with ThreadPoolExecutor(len(calls)) as pool:
        return [f.result() for f in [pool.submit(call) for call in calls]]


def _manager(*, idle=True, release_error=None, engine_paused=None, calls, **kwargs):
    """A scheduler checkpoint manager whose pause, KV cache release and resume
    are recorded in `calls`. The release fails with `release_error`."""

    def release_memory_occupation(req):
        if release_error is not None:
            raise release_error
        calls.append("release")
        return ReleaseMemoryOccupationReqOutput(success=True, message="Success")

    return SchedulerCheckpointManager(
        enable_memory_saver=True,
        offload_tags=set(),
        is_engine_paused=lambda: engine_paused is not None and engine_paused[0],
        is_fully_idle=MagicMock(return_value=idle),
        release_memory_occupation=release_memory_occupation,
        resume_memory_occupation=lambda req: calls.append("resume_kv"),
        **kwargs,
    )


def _server(*drained, tp_size=1, release_error=None, nixl_queue=None):
    """A tokenizer over real scheduler checkpoint managers, `tp_size` per DP
    rank. `drained` says whether each DP rank goes idle, and the last TP rank
    of each fails its KV cache release with `release_error`. Pause, continue
    and the KV cache release are recorded in `calls`."""
    calls = []
    engine_paused = [False]

    async def pause_generation(obj):
        calls.append("pause")
        # Abort only holds requests in the tokenizer. Retract pauses the scheduler.
        engine_paused[0] = obj.mode == "retract"

    async def continue_generation(obj):
        calls.append("continue")
        engine_paused[0] = False

    dp_ranks = []
    for idle in drained:
        group = _Group(tp_size)
        dp_ranks.append(
            [
                _manager(
                    idle=idle,
                    release_error=release_error if tp_rank == tp_size - 1 else None,
                    engine_paused=engine_paused,
                    calls=calls,
                    all_gather_object=group.all_gather_object(tp_rank),
                    send_output=None,
                    nixl_queue=nixl_queue,
                )
                for tp_rank in range(tp_size)
            ]
        )

    async def checkpoint_communicator(obj):
        # Only the first TP rank of each DP rank replies.
        return [
            _on_ranks(*[lambda r=r: r.handle(obj) for r in tp_ranks])[0]
            for tp_ranks in dp_ranks
        ]

    tokenizer = SimpleNamespace(
        auto_create_handle_loop=lambda: None,
        checkpoint_lock=asyncio.Lock(),
        checkpoint_active=False,
        is_pause=False,
        checkpoint_communicator=checkpoint_communicator,
        pause_generation=pause_generation,
        continue_generation=continue_generation,
    )
    tokenizer._call_checkpoint = lambda req_type: (
        TokenizerControlMixin._call_checkpoint(tokenizer, req_type)
    )
    ranks = [r for tp_ranks in dp_ranks for r in tp_ranks]
    return tokenizer, ranks, calls


def _pipeline(*stages):
    """The stages of a pipeline, one rank each, built from `_manager` kwargs.
    `iterate()` runs one scheduler iteration: the first stage sends its step
    and every stage takes it at the end."""
    calls, replies = [], []
    group = _Group(len(stages))
    managers = [
        _manager(
            calls=calls,
            all_gather_object=lambda obj: [obj],
            send_output=lambda out, req: replies.append(out),
            pp_rank=pp_rank,
            **stage,
        )
        for pp_rank, stage in enumerate(stages)
    ]

    def iterate():
        step = managers[0].pp_step(all_ranks=lambda ok: ok)
        if step is not None:
            _on_ranks(
                *[
                    lambda m=m, rank=rank: m.run_pp_step(
                        step, all_stages=group.all_true(rank)
                    )
                    for rank, m in enumerate(managers)
                ]
            )

    def request(req_type):
        req = CheckpointReqInput(req_type=req_type)
        return [m.handle(req) for m in managers][0]

    return managers, request, iterate, calls, replies


def _prepare(tokenizer, mode="abort"):
    return asyncio.run(TokenizerControlMixin.checkpoint_prepare(tokenizer, mode))


def _restore(tokenizer):
    return asyncio.run(TokenizerControlMixin.checkpoint_restore(tokenizer))


class TestCheckpointManager(unittest.TestCase):
    def test_prepare_releases_kv_cache_only_after_pause_and_drain(self):
        """A request scheduled after the KV cache is released runs without one,
        so generation is paused first and the release waits for the drain.
        Orchestrators redeliver prepare, so a repeat is a no-op."""
        tokenizer, ranks, calls = _server(True, False)

        out = _prepare(tokenizer)
        self.assertTrue(out.success)
        self.assertEqual(out.state, CheckpointState.PREPARING)
        self.assertEqual(calls, ["pause", "release"])

        ranks[1]._is_fully_idle.return_value = True
        _on_ranks(ranks[1].check_pending)
        out = _prepare(tokenizer)
        self.assertEqual(out.state, CheckpointState.PREPARED)
        self.assertEqual(calls, ["pause", "release", "release"])

    def test_continue_queries_the_scheduler_only_after_a_prepare(self):
        """The scripted runtime answers /continue_generation without stepping
        the scheduler, so a state query before any prepare would never return."""
        tokenizer, ranks, calls = _server(True)
        queries = []
        call_checkpoint = tokenizer._call_checkpoint

        async def counted(req_type):
            queries.append(req_type)
            return await call_checkpoint(req_type)

        tokenizer._call_checkpoint = counted

        def continue_queries():
            before = len(queries)
            asyncio.run(
                TokenizerControlMixin._refuse_continue_during_checkpoint(tokenizer)
            )
            return len(queries) - before

        self.assertEqual(continue_queries(), 0)
        _prepare(tokenizer)
        with self.assertRaises(ValueError):
            continue_queries()
        _restore(tokenizer)
        self.assertEqual(continue_queries(), 0)

    def test_undrainable_retract_is_refused_on_every_dp_rank(self):
        """A retract-paused scheduler stops advancing grammar, KV transfer and
        HiCache work, so a busy rank never drains. The refusal must come before
        any rank releases its KV cache, and the pause must be undone."""
        tokenizer, ranks, calls = _server(False, True)

        out = _prepare(tokenizer, mode="retract")
        self.assertFalse(out.success)
        self.assertIn("retract", out.message)
        self.assertEqual(calls, ["pause", "continue"])
        self.assertEqual([r.state for r in ranks], [CheckpointState.RUNNING] * 2)

    def test_restore_continues_only_the_pause_of_its_cycle(self):
        """Orchestrators redeliver restore. A repeat must not lift a pause a user
        started after the cycle ended."""
        tokenizer, ranks, calls = _server(True, True)
        _prepare(tokenizer)
        calls.clear()

        self.assertEqual(_restore(tokenizer).state, CheckpointState.RUNNING)
        self.assertEqual(calls, ["resume_kv", "resume_kv", "continue"])
        self.assertEqual(_restore(tokenizer).state, CheckpointState.RUNNING)
        self.assertEqual(calls, ["resume_kv", "resume_kv", "continue"])

    def test_nixl_starts_once_between_kv_resume_and_continue(self):
        queue = SimpleNamespace(transfer_backend=TransferBackend.FAKE)
        tokenizer, _, calls = _server(True, nixl_queue=queue)

        def start(backend):
            calls.append(backend)
            queue.transfer_backend = backend

        queue.start_kv_transport = start
        self.assertEqual(_prepare(tokenizer).state, CheckpointState.PREPARED)
        self.assertEqual(calls, ["pause", "release"])
        self.assertEqual(_restore(tokenizer).state, CheckpointState.RUNNING)
        self.assertEqual(_restore(tokenizer).state, CheckpointState.RUNNING)

        # A running agent cannot be captured. Refuse before pausing generation.
        out = _prepare(tokenizer)
        self.assertFalse(out.success)
        self.assertIn("--checkpoint-prepare-on-startup", out.message)
        self.assertEqual(
            calls, ["pause", "release", "resume_kv", TransferBackend.NIXL, "continue"]
        )

    def test_nixl_release_failure_keeps_all_ranks_out_of_restore(self):
        queue = MagicMock(transfer_backend=TransferBackend.FAKE)
        tokenizer, ranks, calls = _server(
            True, tp_size=2, release_error=RuntimeError("oom"), nixl_queue=queue
        )

        self.assertEqual(_prepare(tokenizer).state, CheckpointState.FAILED)
        self.assertEqual(_restore(tokenizer).state, CheckpointState.FAILED)
        self.assertEqual([r.state for r in ranks], [CheckpointState.FAILED] * 2)
        self.assertEqual(calls, ["pause", "release"])
        queue.start_kv_transport.assert_not_called()

    def test_nixl_waits_for_every_rank_to_resume_kv(self):
        queue = MagicMock(transfer_backend=TransferBackend.FAKE)
        tokenizer, ranks, calls = _server(True, tp_size=2, nixl_queue=queue)
        ranks[1]._resume_memory_occupation = MagicMock(side_effect=RuntimeError("oom"))

        self.assertEqual(_prepare(tokenizer).state, CheckpointState.PREPARED)
        out = _restore(tokenizer)
        self.assertEqual(out.state, CheckpointState.FAILED)
        self.assertIn("oom", out.message)
        self.assertNotIn("continue", calls)
        queue.start_kv_transport.assert_not_called()

    def test_nixl_failure_on_a_later_pipeline_stage_fails_restore(self):
        queue = MagicMock(transfer_backend=TransferBackend.FAKE)
        queue.start_kv_transport.side_effect = RuntimeError("registration failed")
        managers, request, iterate, _, replies = _pipeline(
            {"nixl_queue": MagicMock(transfer_backend=TransferBackend.FAKE)},
            {"nixl_queue": queue},
        )
        request(CheckpointReqType.PREPARE)
        iterate()
        request(CheckpointReqType.RESTORE)
        iterate()
        self.assertEqual(replies[0].state, CheckpointState.FAILED)
        self.assertEqual(
            request(CheckpointReqType.RESTORE).state, CheckpointState.FAILED
        )
        queue.start_kv_transport.assert_called_once_with(TransferBackend.NIXL)
        self.assertTrue(all(m.nixl_pending for m in managers))

    def test_failed_release_latches(self):
        """Restoring a half-released server would serve without a KV cache, so a
        failure stops it for good and generation stays paused."""
        tokenizer, ranks, calls = _server(True, release_error=RuntimeError("oom"))

        out = _prepare(tokenizer)
        self.assertEqual(out.state, CheckpointState.FAILED)
        self.assertIn("oom", out.message)
        out = _restore(tokenizer)
        self.assertFalse(out.success)
        self.assertEqual(calls, ["pause"])

    def test_failure_on_a_tp_rank_that_does_not_reply_is_reported(self):
        """Only the first TP rank of a DP rank replies to the tokenizer. If
        another one fails to release its KV cache, the server must not report
        prepared, or it would be captured with that KV cache."""
        tokenizer, ranks, calls = _server(
            True, tp_size=2, release_error=RuntimeError("oom")
        )

        out = _prepare(tokenizer)
        self.assertEqual(
            [r.state for r in ranks], [CheckpointState.PREPARED, CheckpointState.FAILED]
        )
        self.assertEqual(out.state, CheckpointState.FAILED)
        self.assertIn("oom", out.message)

    def test_tp_ranks_release_together(self):
        """The KV cache release runs collectives over the TP ranks, so a rank
        that entered it while a busy peer did not would wait forever."""
        tokenizer, ranks, calls = _server(True, tp_size=2)
        ranks[1]._is_fully_idle.return_value = False

        self.assertEqual(_prepare(tokenizer).state, CheckpointState.PREPARING)
        self.assertEqual(calls, ["pause"])

    def test_pipeline_reports_prepared_only_once_every_stage_released(self):
        """Only the first stage answers. If it reported prepared while a later
        stage still held its KV cache, that stage would be captured with it."""
        managers, request, iterate, calls, _ = _pipeline({}, {"idle": False})

        self.assertTrue(request(CheckpointReqType.PREPARE).success)
        iterate()
        self.assertEqual(
            request(CheckpointReqType.STATE).state, CheckpointState.PREPARING
        )
        self.assertEqual(calls, [])

        managers[1]._is_fully_idle.return_value = True
        iterate()
        self.assertEqual(
            request(CheckpointReqType.STATE).state, CheckpointState.PREPARED
        )
        self.assertEqual(calls, ["release", "release"])

    def test_pipeline_answers_every_redelivered_restore(self):
        """Orchestrators redeliver restore. Each delivery waiting for the same
        pipeline step must get an answer, or its caller waits forever."""
        managers, request, iterate, calls, replies = _pipeline({}, {})
        request(CheckpointReqType.PREPARE)
        iterate()

        self.assertIsNone(request(CheckpointReqType.RESTORE))
        self.assertIsNone(request(CheckpointReqType.RESTORE))
        iterate()
        self.assertEqual([r.state for r in replies], [CheckpointState.RUNNING] * 2)
        self.assertEqual(calls, ["release", "release", "resume_kv", "resume_kv"])

    def test_pipeline_restore_answers_after_every_stage_resumed(self):
        """Generation continues once restore answers, so a stage that failed to
        resume its KV cache must make the answer a failure."""
        managers, request, iterate, calls, replies = _pipeline({}, {})
        request(CheckpointReqType.PREPARE)
        iterate()

        def resume_fails(req):
            raise RuntimeError("oom")

        managers[1]._resume_memory_occupation = resume_fails
        self.assertIsNone(request(CheckpointReqType.RESTORE))
        iterate()
        self.assertEqual(calls, ["release", "release", "resume_kv"])
        self.assertEqual([r.state for r in replies], [CheckpointState.FAILED])
        self.assertIn("another scheduler rank", replies[0].message)


if __name__ == "__main__":
    unittest.main()
