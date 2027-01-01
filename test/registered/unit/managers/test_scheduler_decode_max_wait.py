"""Invariants for --decode-max-wait-ms validation and cross-rank prefill deferral."""

import threading
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.validation_hook import validate_prefill_decode_interval
from sglang.srt.managers.scheduler_components.decode_wait_budget import DecodeWaitBudget
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs, prepare_server_args

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeReq:
    def __init__(
        self,
        *,
        rid: str = "req",
        finished: bool = False,
        inflight_steps: int = 0,
        max_new_tokens: int = 16,
        output_len: int = 0,
    ):
        self.rid = rid
        self._finished = finished
        self.inflight_steps = inflight_steps
        self.beam_group = None
        self.max_new_tokens = max_new_tokens
        self.output_ids = [0] * output_len

    def finished(self) -> bool:
        return self._finished

    def next_output_finishes_by_length(self) -> bool:
        return len(self.output_ids) + 1 >= self.max_new_tokens


class _FakeBatch:
    def __init__(
        self,
        reqs=(),
        *,
        forward_mode: ForwardMode = ForwardMode.DECODE,
        is_prefill_only: bool = False,
    ):
        self.reqs = list(reqs)
        self.forward_mode = forward_mode
        self.is_prefill_only = is_prefill_only

    def is_empty(self) -> bool:
        return len(self.reqs) == 0


def _finishing_inflight(batch: _FakeBatch):
    return [
        req
        for req in batch.reqs
        if req.inflight_steps > 0
        and req.beam_group is None
        and req.next_output_finishes_by_length()
    ]


class _BroadcastGroup:
    """Thread-synchronized stub for TP CPU Gloo broadcast across ranks."""

    def __init__(self, world_size: int, first_rank: int = 0):
        self.world_size = world_size
        self.first_rank = first_rank
        self._barrier = threading.Barrier(world_size, timeout=10)
        self._src_value = None
        self.calls = 0
        self.seen_srcs = []
        self.seen_groups = []
        self._lock = threading.Lock()

    def broadcast(self, tensor, src, group=None):
        rank = threading.current_thread().rank
        with self._lock:
            self.calls += 1
            self.seen_srcs.append(src)
            self.seen_groups.append(group)
        if rank == src:
            self._src_value = int(tensor.item())
        self._barrier.wait()
        tensor[0] = self._src_value
        self._barrier.wait()


def _make_budget(
    *,
    max_wait_ms: float = 500.0,
    world_size: int = 1,
    rank_in_group: int = 0,
    first_rank: int = 0,
    tp_cpu_group=None,
) -> DecodeWaitBudget:
    return DecodeWaitBudget(
        max_wait_ms=max_wait_ms,
        tp_rank_in_group=rank_in_group,
        tp_world_size=world_size,
        tp_first_rank=first_rank,
        tp_cpu_group=tp_cpu_group,
    )


class TestDecodeMaxWaitValidation(CustomTestCase):
    def test_defaults_and_cli_parsing(self):
        default_args = ServerArgs(model_path="dummy")
        self.assertEqual(default_args.decode_max_wait_ms, 0.0)
        default_args.resolve_once()

        cli_args = prepare_server_args(
            ["--model-path", "dummy", "--decode-max-wait-ms", "500"]
        )
        self.assertEqual(cli_args.decode_max_wait_ms, 500.0)
        cli_args.resolve_once()

    def test_zero_allows_all_other_serving_modes(self):
        for kwargs in (
            {"dp_size": 2},
            {"pp_size": 2},
            {"attn_dp_size": 2, "tp_size": 2},
            {"attn_cp_size": 2, "tp_size": 2},
            {"dcp_size": 2, "tp_size": 2},
            {"dwdp_size": 2, "tp_size": 2},
            {"enable_mixed_chunk": True},
            {"enable_two_batch_overlap": True},
            {"prefill_decode_interval": 2},
            {"disaggregation_mode": "prefill"},
            {"dllm_algorithm": "LowConfidence"},
        ):
            with self.subTest(kwargs=kwargs):
                args = ServerArgs(model_path="dummy", decode_max_wait_ms=0.0, **kwargs)
                args.resolve_once()

    def test_invalid_numeric_values_rejected(self):
        for bad_val in (-1.0, -0.001, float("nan"), float("inf"), float("-inf")):
            with self.subTest(decode_max_wait_ms=bad_val):
                with self.assertRaisesRegex(
                    ValueError, "--decode-max-wait-ms must be finite and non-negative"
                ):
                    ServerArgs(
                        model_path="dummy", decode_max_wait_ms=bad_val
                    ).resolve_once()

    def test_incompatible_serving_modes_rejected(self):
        incompatible_cases = (
            {"dp_size": 2},
            {"pp_size": 2},
            {"attn_dp_size": 2, "tp_size": 2},
            {"attn_cp_size": 2, "tp_size": 2},
            {"dcp_size": 2, "tp_size": 2},
            {"dwdp_size": 2, "tp_size": 2},
            {"enable_mixed_chunk": True},
            {"enable_two_batch_overlap": True},
            {"prefill_decode_interval": 1},
            {"disaggregation_mode": "prefill"},
            {"disaggregation_mode": "decode"},
            {"dllm_algorithm": "LowConfidence"},
        )
        for kwargs in incompatible_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(
                    ValueError,
                    "--decode-max-wait-ms requires single-DP/PP/CP serving",
                ):
                    ServerArgs(
                        model_path="dummy", decode_max_wait_ms=500.0, **kwargs
                    ).resolve_once()

    def test_late_derived_prefill_decode_interval_conflict_rejected(self):
        args = ServerArgs(model_path="dummy", decode_max_wait_ms=500.0)
        args.resolve_once()
        declare_resolution(args, "model_override_test", prefill_decode_interval=22)
        with self.assertRaisesRegex(
            ValueError, "--decode-max-wait-ms requires single-DP/PP/CP serving"
        ):
            validate_prefill_decode_interval(args)


class TestDecodeWaitBudget(CustomTestCase):
    def test_non_runnable_batches_clear_anchor(self):
        budget = _make_budget(max_wait_ms=500.0)
        running = _FakeBatch([_FakeReq()])
        extend_last = _FakeBatch([], forward_mode=ForwardMode.EXTEND)

        with patch(
            "sglang.srt.managers.scheduler_components.decode_wait_budget.time.monotonic",
            side_effect=[10.0, 11.0, 12.0, 13.0, 14.0],
        ):
            self.assertFalse(budget.should_defer_prefill(running, extend_last))
            self.assertEqual(budget._wait_since, 10.0)

            self.assertFalse(budget.should_defer_prefill(_FakeBatch([]), extend_last))
            self.assertIsNone(budget._wait_since)

            self.assertFalse(
                budget.should_defer_prefill(
                    _FakeBatch([_FakeReq()], is_prefill_only=True), extend_last
                )
            )
            self.assertIsNone(budget._wait_since)

            self.assertFalse(
                budget.should_defer_prefill(
                    _FakeBatch([_FakeReq(finished=True)]), extend_last
                )
            )
            self.assertIsNone(budget._wait_since)

            self.assertFalse(budget.should_defer_prefill(running, extend_last))
            self.assertEqual(budget._wait_since, 14.0)

    def test_budget_defers_prefill_and_resets_after_decode(self):
        budget = _make_budget(max_wait_ms=500.0)
        running = _FakeBatch([_FakeReq()])
        prefill_last = _FakeBatch([], forward_mode=ForwardMode.EXTEND)
        decode_last = _FakeBatch([], forward_mode=ForwardMode.DECODE)
        idle_last = _FakeBatch([], forward_mode=ForwardMode.IDLE)

        with patch(
            "sglang.srt.managers.scheduler_components.decode_wait_budget.time.monotonic",
            side_effect=[10.0, 10.3, 10.5, 10.6, 10.62, 10.9],
        ):
            self.assertFalse(budget.should_defer_prefill(running, prefill_last))
            self.assertFalse(budget.should_defer_prefill(running, prefill_last))
            self.assertTrue(budget.should_defer_prefill(running, prefill_last))
            # IDLE does not count as a decode round and must not reset the anchor.
            self.assertTrue(budget.should_defer_prefill(running, idle_last))
            self.assertFalse(budget.should_defer_prefill(running, decode_last))
            self.assertEqual(budget._wait_since, 10.62)
            self.assertFalse(budget.should_defer_prefill(running, prefill_last))

    def test_overlap_finishing_inflight_reqs_do_not_trigger_idle_preemption(self):
        """Inflight requests finishing by max_new_tokens=1 must not arm or trip the budget."""
        budget = _make_budget(max_wait_ms=500.0)
        req1 = _FakeReq(rid="r1", inflight_steps=1, max_new_tokens=1)
        req2 = _FakeReq(rid="r2", inflight_steps=1, max_new_tokens=1)
        extend_last = _FakeBatch([], forward_mode=ForwardMode.EXTEND)

        with patch(
            "sglang.srt.managers.scheduler_components.decode_wait_budget.time.monotonic",
            side_effect=[10.0, 10.6, 11.2],
        ):
            self.assertFalse(
                budget.should_defer_prefill(
                    _FakeBatch([req1]),
                    extend_last,
                    get_finishing_reqs=_finishing_inflight,
                )
            )
            self.assertIsNone(budget._wait_since)

            self.assertFalse(
                budget.should_defer_prefill(
                    _FakeBatch([req2]),
                    extend_last,
                    get_finishing_reqs=_finishing_inflight,
                )
            )
            self.assertIsNone(budget._wait_since)

            # A previously armed timer clears when only inflight-finishing reqs remain.
            budget._wait_since = 10.0
            self.assertFalse(
                budget.should_defer_prefill(
                    _FakeBatch([req2]),
                    extend_last,
                    get_finishing_reqs=_finishing_inflight,
                )
            )
            self.assertIsNone(budget._wait_since)

    def test_overlap_mixed_finishing_and_runnable_reqs_still_defer(self):
        budget = _make_budget(max_wait_ms=500.0)
        req_finishing = _FakeReq(rid="r_fin", inflight_steps=1, max_new_tokens=1)
        req_decode = _FakeReq(rid="r_dec", inflight_steps=1, max_new_tokens=8)
        running = _FakeBatch([req_finishing, req_decode])
        extend_last = _FakeBatch([], forward_mode=ForwardMode.EXTEND)

        with patch(
            "sglang.srt.managers.scheduler_components.decode_wait_budget.time.monotonic",
            side_effect=[10.0, 10.6],
        ):
            self.assertFalse(
                budget.should_defer_prefill(
                    running, extend_last, get_finishing_reqs=_finishing_inflight
                )
            )
            self.assertEqual(budget._wait_since, 10.0)
            self.assertTrue(
                budget.should_defer_prefill(
                    running, extend_last, get_finishing_reqs=_finishing_inflight
                )
            )

    def test_tp4_broadcast_keeps_all_ranks_consistent_under_clock_skew(self):
        group = _BroadcastGroup(world_size=4)
        tp_cpu_group = object()
        budgets = [
            _make_budget(
                max_wait_ms=500.0,
                world_size=4,
                rank_in_group=rank,
                first_rank=0,
                tp_cpu_group=tp_cpu_group,
            )
            for rank in range(4)
        ]
        budgets[0]._wait_since = 10.0

        def run_all_ranks(rank0_now: float):
            results = [None] * 4
            errors = [None] * 4
            clock_calls = [0] * 4

            def fake_monotonic():
                rank = threading.current_thread().rank
                clock_calls[rank] += 1
                return rank0_now if rank == 0 else (10.0 if rank0_now >= 10.5 else 99.0)

            def worker(rank: int):
                threading.current_thread().rank = rank
                try:
                    running = _FakeBatch([_FakeReq()])
                    last = _FakeBatch([], forward_mode=ForwardMode.EXTEND)
                    results[rank] = budgets[rank].should_defer_prefill(running, last)
                except Exception as exc:
                    errors[rank] = exc

            with (
                patch(
                    "sglang.srt.managers.scheduler_components.decode_wait_budget.time.monotonic",
                    side_effect=fake_monotonic,
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.decode_wait_budget.torch.distributed.broadcast",
                    side_effect=group.broadcast,
                ),
            ):
                threads = [threading.Thread(target=worker, args=(r,)) for r in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

            self.assertEqual(errors, [None, None, None, None])
            self.assertEqual(clock_calls, [1, 0, 0, 0])
            return results

        self.assertEqual(run_all_ranks(10.2), [False, False, False, False])
        self.assertEqual(run_all_ranks(10.6), [True, True, True, True])
        self.assertEqual(group.calls, 8)
        self.assertTrue(all(src == 0 for src in group.seen_srcs))
        self.assertTrue(all(g is tp_cpu_group for g in group.seen_groups))


if __name__ == "__main__":
    unittest.main()
