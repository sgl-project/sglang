import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.decode import CLIP_MAX_NEW_TOKEN, DecodePreallocQueue
from sglang.srt.environ import envs
from sglang.srt.managers import msfp_lengthblind
from sglang.srt.managers.msfp_lengthblind import sched_max_new
from sglang.srt.managers.schedule_policy import (
    CLIP_MAX_NEW_TOKENS,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _req(
    max_new_tokens, output_len=0, *, ignore_eos=False, priority=0, rid="r", input_len=8
):
    return SimpleNamespace(
        rid=rid,
        priority=priority,
        origin_input_ids=[0] * input_len,
        output_ids=[0] * output_len,
        beam_group=None,
        sampling_params=SimpleNamespace(
            max_new_tokens=max_new_tokens, ignore_eos=ignore_eos
        ),
    )


@patch.object(msfp_lengthblind, "ENABLED", True)
@patch.object(msfp_lengthblind, "RESERVE", 4096)
@patch.object(msfp_lengthblind, "FLOOR", 256)
class TestLengthBlindEnabled(CustomTestCase):
    def test_stand_in_ignores_max_new_tokens(self):
        for n in (0, 100, 3840, 4000, 5000):
            with self.subTest(generated=n):
                values = {sched_max_new(_req(m, n)) for m in (1, 64, 4096, 100000)}
                self.assertEqual(values, {n + max(4096 - n, 256)})

    def test_stand_in_counts_down_then_holds_the_floor(self):
        self.assertEqual(sched_max_new(_req(10, 0)), 4096)
        self.assertEqual(sched_max_new(_req(10, 1000)), 4096)
        self.assertEqual(sched_max_new(_req(10, 4000)), 4000 + 256)
        self.assertEqual(sched_max_new(_req(10, 9000)), 9000 + 256)

    def test_unset_max_new_tokens_passes_through(self):
        self.assertIsNone(sched_max_new(_req(None, 5)))

    def test_running_offset_reads_neither_max_new_tokens_nor_ignore_eos(self):
        adder = SimpleNamespace(new_token_ratio=0.25)
        offsets = {
            PrefillAdder._get_running_request_total_token_offset(
                adder, _req(m, 100, ignore_eos=e)
            )
            for m in (8, 512, 100000)
            for e in (False, True)
        }
        self.assertEqual(offsets, {min(4096 - 100, CLIP_MAX_NEW_TOKENS)})

    def test_longest_output_sort_does_not_reorder_by_max_new_tokens(self):
        queue = [_req(m, rid=str(i)) for i, m in enumerate((8, 100000, 512, 64))]
        SchedulePolicy._sort_by_longest_output(queue, False, 1)
        self.assertEqual([r.rid for r in queue], ["0", "1", "2", "3"])

    def test_retract_ratio_estimate_uses_the_stand_in(self):
        with envs.SGLANG_RETRACT_DECODE_STEPS.override(20):
            for m in (16, 100000):
                with self.subTest(max_new_tokens=m):
                    self.assertAlmostEqual(
                        NewTokenRatioTracker.estimate_new_token_ratio_after_retract(
                            [_req(m, 8), _req(m, 8)]
                        ),
                        (16 + 20 * 2) / (4096 * 2 + 1),
                    )

    def test_decode_admission_demand_reads_the_stand_in(self):
        queue = SimpleNamespace(num_reserved_decode_tokens=0)
        for m in (8, 100000):
            with self.subTest(max_new_tokens=m):
                self.assertEqual(
                    DecodePreallocQueue._required_admission_tokens(
                        queue, _req(m, 1, input_len=100), 0, 0, 0
                    ),
                    # One token generated: the stand-in is 1 + (4096 - 1).
                    100 + min(4096, CLIP_MAX_NEW_TOKEN),
                )

    def test_decode_single_request_space_reads_the_stand_in(self):
        for m in (8, 100000):
            with self.subTest(max_new_tokens=m):
                queue = SimpleNamespace(
                    scheduler=SimpleNamespace(
                        running_batch=SimpleNamespace(reqs=[_req(m, 0, input_len=50)])
                    ),
                    _host_staged_admission_stats=None,
                )
                self.assertEqual(
                    DecodePreallocQueue._need_space_for_single_req(queue, 10),
                    min(4096, CLIP_MAX_NEW_TOKEN) + 50 - 10,
                )

    def test_decode_prealloc_window_demand_reads_the_stand_in(self):
        # Drive move_preallocated to the SWA tail admission check with one queued request; the
        # window demand it prices is captured, then the check refuses so the loop breaks.
        disagg = SimpleNamespace(
            disaggregation_decode_host_receive_threshold=1.0,
            disaggregation_decode_enable_radix_cache=False,
        )
        for m in (8, 100000):
            with self.subTest(max_new_tokens=m):
                req = _req(m, 0, input_len=1000)
                req.finished_reason = None
                decode_req = SimpleNamespace(
                    req=req, waiting_for_input=True, is_rebootstrap=False
                )
                captured = {}

                def fits(demand, **kwargs):
                    captured["window_tokens"] = demand
                    return False

                queue = SimpleNamespace(
                    pp_size=1,
                    _resolve_pending_reqs=lambda: None,
                    _update_handshake_waiters=lambda *args: None,
                    queue=SimpleNamespace(items=lambda: [decode_req]),
                    scheduler=SimpleNamespace(
                        running_batch=SimpleNamespace(reqs=[]),
                        enable_priority_scheduling=False,
                        enable_hisparse=False,
                        enable_lora=False,
                    ),
                    _uses_swa_tail_prealloc=lambda: True,
                    _uses_swa_reservation=lambda: True,
                    _running_window_retractable_tokens=lambda: {"swa": 30},
                    _window_aware_allocatable_token_budgets=lambda **kw: (
                        10**9,
                        {"swa": 10**9},
                    ),
                    _hicache_pending_restore_tokens=lambda: 0,
                    req_to_metadata_buffer_idx_allocator=SimpleNamespace(
                        available_size=lambda: 1
                    ),
                    req_to_token_pool=SimpleNamespace(
                        available_size=lambda: 1, holds_state_slots=False
                    ),
                    token_to_kv_pool_allocator=SimpleNamespace(state=None),
                    tree_cache=None,
                    _required_alloc_tokens=lambda *, fill_len, prefix_len: fill_len,
                    _required_admission_tokens=lambda *args: 0,
                    # Window "swa" keeps a 128-token tail; its prealloc floor is 64.
                    _prealloc_required=lambda r: (0, {"swa": 64}),
                    _window_tails=lambda n: {"swa": min(n, 128)},
                    _pending_state_slots=lambda r: 0,
                    _prealloc_demand=lambda r, full, **kw: kw["window_tokens"],
                    _prealloc_reservation_fits=fits,
                    note_destinations_queued=lambda count: None,
                )
                with patch(
                    "sglang.srt.disaggregation.decode.get_disagg", return_value=disagg
                ):
                    self.assertEqual(
                        DecodePreallocQueue.move_preallocated(queue, []), ([], [])
                    )
                self.assertEqual(
                    captured["window_tokens"],
                    # tail + stand-in decode growth - retractable window tokens, over the floor.
                    {"swa": max(64, 128 + min(4096, CLIP_MAX_NEW_TOKEN) - 30)},
                )

    def test_decode_window_budget_reads_the_stand_in(self):
        for m in (8, 100000):
            with self.subTest(max_new_tokens=m):
                queue = SimpleNamespace(
                    token_to_kv_pool_allocator=SimpleNamespace(
                        window_pool_names=lambda: ["swa"],
                        window_capacity_and_available=lambda name: (100000, 50000),
                    ),
                    _storage=lambda: SimpleNamespace(
                        retained_window_lengths=lambda: {"swa": 128}
                    ),
                    scheduler=SimpleNamespace(
                        running_batch=SimpleNamespace(reqs=[_req(m, 0, input_len=1000)]),
                        last_batch=None,
                    ),
                    _host_staged_admission_stats=None,
                    _window_tails=lambda n: {"swa": min(n, 128)},
                    _budgets_count_from_zero=lambda: False,
                    _need_space_for_single_req=lambda retractable: 0,
                    tree_cache=SimpleNamespace(window_evictable_size=lambda name: 0),
                    num_reserved_decode_tokens=0,
                )
                budgets = DecodePreallocQueue._window_allocatable_token_budgets(
                    queue,
                    retractable_tokens=0,
                    retractable_window_tokens={"swa": 30},
                    count_retracted=False,
                    n_active=1,
                    reserved_tokens=0,
                )
                # 50000 free, nothing evictable, no growth headroom left (1 * 128 < 50000 held):
                # the budget is free minus the running request's window demand net of retraction.
                self.assertEqual(
                    budgets, {"swa": 50000 - (128 + min(4096, CLIP_MAX_NEW_TOKEN) - 30)}
                )


@patch.object(msfp_lengthblind, "ENABLED", False)
class TestLengthBlindDisabled(CustomTestCase):
    def test_stand_in_is_max_new_tokens(self):
        for m in (1, 64, 100000):
            self.assertEqual(sched_max_new(_req(m, 10)), m)

    def test_running_offset_is_stock(self):
        adder = SimpleNamespace(new_token_ratio=0.25)
        offset = PrefillAdder._get_running_request_total_token_offset
        self.assertEqual(offset(adder, _req(1000, 100)), (1000 - 100) * 0.25)
        self.assertEqual(offset(adder, _req(1000, 100, ignore_eos=True)), 1000 - 100)

    def test_longest_output_sort_orders_by_max_new_tokens(self):
        queue = [_req(m, rid=str(i)) for i, m in enumerate((8, 100000, 512, 64))]
        SchedulePolicy._sort_by_longest_output(queue, False, 1)
        self.assertEqual([r.rid for r in queue], ["1", "2", "3", "0"])

    def test_retract_ratio_estimate_reads_max_new_tokens(self):
        short = [_req(16, 8), _req(16, 8)]
        long = [_req(100000, 8), _req(100000, 8)]
        self.assertGreater(
            NewTokenRatioTracker.estimate_new_token_ratio_after_retract(short),
            NewTokenRatioTracker.estimate_new_token_ratio_after_retract(long),
        )


if __name__ == "__main__":
    unittest.main()
