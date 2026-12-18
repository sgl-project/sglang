"""The scheduler reads a step's result back on copy_stream, which does not order with
the forward stream (note_result_readback hands the worker its copy_done event). The
next DSpark decode's verify rewrites the accept buffers that readback reads, and
nothing earlier in the round writes them, so the stock round waits for it right
before its verify: after the step-input launch and the draft launch, which then run
beside the copies. A bound DSpark runtime's round gets the wait before the worker
hands it the round. CPU only: the stream is a stand-in that records the wait in call
order with the round's steps."""

import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


# The DSparkWorkerV2 methods a decode round runs up to its verify launch
_ROUND_METHODS = (
    DSparkWorkerV2.forward_batch_generation,
    DSparkWorkerV2._forward_decode,
    DSparkWorkerV2._gather_step_inputs_now,
    DSparkWorkerV2._take_step_input_relay,
    DSparkWorkerV2._wait_result_readback,
    DSparkWorkerV2.note_result_readback,
    DSparkWorkerV2._dp_verify_tier_num_tokens,
    DSparkWorkerV2._decode_idle_result,
)


class _Verified(Exception):
    """Raised by the stock round's verify launch, which ends the round here."""


class _Stream:
    def __init__(self, calls: list):
        self._calls = calls

    def wait_event(self, event) -> None:
        self._calls.append(("wait", event))


class _Runtime:
    """A bound DSpark runtime that takes every round (returns ``result``) or declines
    it (``result`` None, so the stock round runs)."""

    def __init__(self, calls: list, result):
        self._calls, self._result = calls, result

    def decode_round(self, batch, *, on_publish):
        self._calls.append("decode_round")
        return self._result


class TestResultReadbackWait(CustomTestCase):
    def setUp(self):
        self.calls = []
        self.readback = object()  # the scheduler's copy_done event
        stream = _Stream(self.calls)
        for target, name, value in (
            (
                torch,
                "get_device_module",
                mock.Mock(return_value=SimpleNamespace(current_stream=lambda: stream)),
            ),
            (torch.Tensor, "record_stream", lambda *a: None),
            (
                dspark_worker_v2,
                "alloc_verify_window",
                lambda **kw: (
                    self.calls.append("step_input")
                    or SimpleNamespace(
                        positions_2d=torch.zeros(2, 3, dtype=torch.int64)
                    )
                ),
            ),
            (
                dspark_worker_v2,
                "get_parallel",
                lambda: SimpleNamespace(attn_dp_enabled=False),
            ),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _worker(self, runtime) -> SimpleNamespace:
        # DSparkWorkerV2's round on a namespace with the state it reads up to its verify
        # (the constructor needs a running target worker)
        calls = self.calls
        ids = torch.tensor([[10, 11, 12], [20, 21, 22]])
        proposal = SimpleNamespace(
            draft_block_ids=ids,
            draft_block=SimpleNamespace(draft_tokens=ids[:, 1:]),
            verify_ids=ids,
            confidence=None,
            folded=False,
        )

        def verify(**kw):
            calls.append("verify")
            raise _Verified

        worker = SimpleNamespace(
            device="cpu",
            verify_num_draft_tokens=3,
            _block_pos_offsets=torch.arange(3),
            model_runner=SimpleNamespace(),
            _runtime=runtime,
            _runtime_gathers_step_inputs=False,
            _runtime_waits_for_readback=False,
            _result_readback=None,
            num_folded_verify_ids_steps=0,
            _hosts_draft=True,
            _prepare_inputs_once=False,
            _draft_is_moe=False,
            _compact_attention_dp=False,
            _simulated_num_correct_drafts=None,
            _verify_epilogue=None,
            _draft_context=nullcontext,
            _observers=SimpleNamespace(
                begin_step=lambda: None,
                segment=lambda *a: nullcontext(),
                note_idle_decode_step=lambda: calls.append("idle"),
            ),
            _proposer=SimpleNamespace(
                propose=lambda **kw: calls.append("draft") or proposal
            ),
            _verify_planner=SimpleNamespace(
                mode_value="static",
                resolve_verify_token_budget=lambda **kw: None,
                schedule_layout=lambda **kw: None,
                should_run_compact=lambda **kw: False,
            ),
            _verify_executor=SimpleNamespace(
                verify_epilogue=None,
                begin_simulated_step=lambda: None,
                run_non_compact=verify,
            ),
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    model=object(),
                    sampling_pipeline=SimpleNamespace(
                        bind_verify=lambda *a: SimpleNamespace(needs_host_tree=False)
                    ),
                )
            ),
        )
        for method in _ROUND_METHODS:
            setattr(worker, method.__name__, types.MethodType(method, worker))
        return worker

    def _decode(self, worker: SimpleNamespace, *, idle: bool = False):
        lens = torch.tensor([5, 7])
        batch = SimpleNamespace(
            spec_info=DFlashDraftInputV2.create_idle_input(device="cpu"),
            forward_mode=ForwardMode.IDLE if idle else ForwardMode.DECODE,
            is_extend_in_batch=False,
            global_num_tokens=None,
            seq_lens=lens,
            seq_lens_cpu=lens,
            req_pool_indices=torch.tensor([1, 2]),
            sampling_info=SimpleNamespace(facts=SimpleNamespace()),
        )
        try:
            return worker.forward_batch_generation(batch, on_publish=None)
        except _Verified:
            return None

    def _waits(self) -> list:
        return [c for c in self.calls if isinstance(c, tuple)]

    def test_the_stock_round_waits_after_its_draft_launch_before_its_verify(self):
        worker = self._worker(None)
        worker.note_result_readback(self.readback)
        self._decode(worker)
        self.assertEqual(
            self.calls, ["step_input", "draft", ("wait", self.readback), "verify"]
        )

    def test_a_runtime_round_gets_the_wait_before_the_round(self):
        result = object()
        worker = self._worker(_Runtime(self.calls, result))
        worker.note_result_readback(self.readback)
        self.assertIs(self._decode(worker), result)
        self.assertEqual(self.calls, [("wait", self.readback), "decode_round"])

    def test_a_declined_round_waits_once(self):
        worker = self._worker(_Runtime(self.calls, None))
        worker.note_result_readback(self.readback)
        self._decode(worker)
        self.assertEqual(
            self.calls,
            [
                ("wait", self.readback),
                "decode_round",
                "step_input",
                "draft",
                "verify",
            ],
        )

    def test_an_idle_round_waits_before_its_participation(self):
        worker = self._worker(None)
        worker.note_result_readback(self.readback)
        self._decode(worker, idle=True)
        self.assertEqual(self.calls, [("wait", self.readback), "idle"])

    def test_each_readback_is_waited_for_once(self):
        worker = self._worker(_Runtime(self.calls, object()))
        worker.note_result_readback(self.readback)
        self._decode(worker)
        self._decode(worker)
        self.assertEqual(
            self.calls,
            [("wait", self.readback), "decode_round", "decode_round"],
        )

    def test_without_a_pending_readback_nothing_waits(self):
        for name, runtime in (
            ("taken", _Runtime(self.calls, object())),
            ("declined", _Runtime(self.calls, None)),
            ("none", None),
        ):
            with self.subTest(runtime=name):
                self.calls.clear()
                worker = self._worker(runtime)
                self._decode(worker)
                self.assertEqual(self._waits(), [])
                self.assertTrue(self.calls)  # the round itself still ran
                self.assertFalse(worker._wait_result_readback())


class TestSchedulerHandsOverTheReadback(CustomTestCase):
    """Scheduler._copy_result_to_cpu hands the worker the copy's event after a copy
    it issues directly on a copy_stream that is not the forward stream."""

    def _copy(self, *, same_stream: bool, async_d2h: bool, algo) -> list:
        noted = []
        forward = SimpleNamespace(wait_stream=lambda s: None)
        copy = forward if same_stream else SimpleNamespace(wait_stream=lambda s: None)
        scheduler = SimpleNamespace(
            forward_stream=forward,
            copy_stream=copy,
            copy_stream_ctx=nullcontext(),
            enable_async_d2h_copy=async_d2h,
            async_d2h_worker=SimpleNamespace(submit=lambda fn: fn() or "submitted"),
            model_worker=SimpleNamespace(note_result_readback=noted.append),
        )
        done = object()
        result = SimpleNamespace(
            side_stream_done=None,
            copy_done=None,
            copy_to_cpu=lambda **kw: setattr(result, "copy_done", done),
        )
        batch = SimpleNamespace(
            return_logprob=False, return_hidden_states=False, spec_algorithm=algo
        )
        Scheduler._copy_result_to_cpu(scheduler, result, batch)
        return [n is done for n in noted]

    def test_a_direct_copy_on_its_own_stream_is_handed_over(self):
        dspark = SpeculativeAlgorithm.DSPARK
        self.assertEqual(
            self._copy(same_stream=False, async_d2h=False, algo=dspark), [True]
        )
        # an asynchronous readback still copies a DSpark result directly
        self.assertEqual(
            self._copy(same_stream=False, async_d2h=True, algo=dspark), [True]
        )

    def test_nothing_is_handed_over_on_the_forward_stream_or_off_thread(self):
        dspark, eagle = SpeculativeAlgorithm.DSPARK, SpeculativeAlgorithm.EAGLE
        self.assertEqual(self._copy(same_stream=True, async_d2h=False, algo=dspark), [])
        self.assertEqual(self._copy(same_stream=False, async_d2h=True, algo=eagle), [])


if __name__ == "__main__":
    unittest.main()
