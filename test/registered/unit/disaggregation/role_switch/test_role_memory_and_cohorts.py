"""Real pool-sizing/request-allocation and policy cohort regressions, CPU only."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.role_switch.local import role_switch_memory as memory
from sglang.srt.disaggregation.role_switch.local.role_switch_admission import (
    admit_whole_prefill,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    fixed_dsv4_capabilities,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
    RoleSwitchControllerConfig,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_policy import (
    PrefillFirstPolicy,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillOutcome,
)
from sglang.srt.mem_cache.kv_cache_configurator import (
    DSV4PoolConfigurator,
    KVCacheConfigurator,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def kvc(width):
    # Synthetic layer geometry; constructor, byte sizing, finalizer, resolver
    # and request allocator are production code. No CUDA behavior is mocked.
    ratios = [4, 128, 4, 128]
    cfg = SimpleNamespace(
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        index_head_dim=128,
        context_len=1048576,
        compress_ratios=ratios,
        window_size=128,
        hf_config=SimpleNamespace(kv_source_layer_ids=list(range(4))),
    )
    return SimpleNamespace(
        kv_cache_dtype_str="fp8_e4m3",
        model_config=cfg,
        attn_dp_size=width,
        sliding_window_size=128,
        page_size=256,
        pp_size=1,
        layer_info=SimpleNamespace(start_layer=0, end_layer=4),
        spec_algorithm=SimpleNamespace(is_none=lambda: True, is_dspark=lambda: False),
        draft_runners=(),
        mambaish_config=None,
    )


class MemoryAndCohortTests(CustomTestCase):
    def test_native_and_role_same_physical_budget_and_allocated_slots(self):
        for requested in (4, 127, 128, 256):
            with (
                self.subTest(requested=requested),
                get_context().override_server_args(max_running_requests=requested),
                patch.object(memory, "dsv4_role_switch_enabled", return_value=True),
                patch.object(
                    memory,
                    "runtime_capabilities",
                    return_value=fixed_dsv4_capabilities(),
                ),
            ):
                native, role = kvc(4), kvc(1)
                planners = [
                    DSV4PoolConfigurator(native),
                    memory.create_configurator(DSV4PoolConfigurator, role),
                ]
                configs = []
                for source, planner in zip((native, role), planners):
                    config = planner.calculate_pool_sizes(8 << 30, 256)
                    count = memory.resolve_requests(
                        KVCacheConfigurator.resolve_max_num_reqs,
                        source,
                        config.max_total_num_tokens,
                    )
                    config.max_running_requests = count
                    configs.append(planner.finalize_with_max_running_requests(config))
                self.assertEqual(configs[0], configs[1])
                expected = max(1, requested // 4)
                self.assertEqual(configs[1].max_running_requests, expected)
                self.assertEqual(role.attn_dp_size, 1)
                pool = ReqToTokenPool(
                    size=expected,
                    row_width=256,
                    device="cpu",
                    enable_memory_saver=False,
                )
                rows = pool.alloc_rows(expected)
                self.assertEqual(len(rows), expected)
                self.assertIsNone(pool.alloc_rows(1))
                pool.free_rows(rows)
                self.assertEqual(pool.available_size(), expected)

    def test_flag_off_and_already_decode_budget_do_not_change_configurator(self):
        source = kvc(1)
        with patch.object(memory, "dsv4_role_switch_enabled", return_value=False):
            self.assertIs(memory.budget_view(source), source)
        source = kvc(4)
        with (
            patch.object(memory, "dsv4_role_switch_enabled", return_value=True),
            patch.object(
                memory, "runtime_capabilities", return_value=fixed_dsv4_capabilities()
            ),
        ):
            self.assertIs(memory.budget_view(source), source)

    def test_old_carry_age_does_not_preempt_runnable_prefill(self):
        cfg = RoleSwitchControllerConfig(2, max_ready_wait_s=0.1)
        status = dict(
            role="prefill",
            ready_carry_count=1,
            ready_carry_tokens=32768,
            oldest_ready_age_s=100,
            role_dwell_s=1,
            prefill_capacity_blocked=False,
        )
        policy = PrefillFirstPolicy()
        for queues in ({"waiting": 3}, {"chunked": 1}, {"waiting": 2, "chunked": 1}):
            with self.subTest(queues=queues):
                value = {**status, "queues": queues}
                self.assertIsNone(policy.choose_target(value, cfg))
                self.assertIsNone(
                    policy.choose_target({**value, "ready_carry_count": 4}, cfg),
                )
                self.assertEqual(
                    policy.choose_target(
                        {**value, "prefill_capacity_blocked": True}, cfg
                    ),
                    "decode",
                )
        for queues in ({}, {"bootstrap": 3}, {"room_waiters": 1}):
            self.assertEqual(
                policy.choose_target({**status, "queues": queues}, cfg), "decode"
            )

    def test_capacity_not_target_limits_live_and_same_pass_admissions(self):
        """The fifth input used to stop before the real FULL budget was checked."""
        from sglang.srt.managers.scheduler_components.request_list import ListKind
        from sglang.srt.mem_cache.kv.alloc.demand import PrefillWrite
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        cfg = RoleSwitchControllerConfig(2)
        for cfg in (cfg, replace(cfg, target_carry_count=1, target_carry_tokens=1)):
            with (
                self.subTest(cfg=cfg),
                get_context().override_server_args(
                    pd_role_switch_controller_config=cfg
                ),
            ):
                # Eight 16K requests with output/page headroom fit exactly;
                # even a partial first chunk must reserve the whole FULL input.
                required = 16896
                allocator = SimpleNamespace(
                    page_size=256,
                    state=None,
                    size_full=required * 8,
                    available_size=lambda: required * 8,
                )
                cache = SimpleNamespace(
                    supports_mamba=lambda: False, evictable_size=lambda: 0
                )
                budget = PrefillBudget(allocator, cache)
                adder = SimpleNamespace(
                    memory_budget=budget,
                    per_req_token_overhead=256,
                    ceil_paged_tokens=budget.ceil_paged_tokens,
                    can_run_list=[],
                )
                scheduler = SimpleNamespace(
                    disagg_carry_queue=[],
                    prefill_admission_no_token=False,
                    token_to_kv_pool_allocator=allocator,
                    request_lists=lambda: {
                        ListKind.PREFILL_LAUNCHED: adder.can_run_list,
                        ListKind.CHUNKED: adder.can_run_list,
                    },
                )

                def start(adder, req):
                    adder.can_run_list.append(req)
                    budget.reserve(
                        budget.price(
                            PrefillWrite(extend_input_len=2048, max_new_tokens=128)
                        )
                    )
                    return PrefillOutcome(
                        admitted=True, scan_verdict=AddReqResult.CONTINUE
                    )

                for index in range(9):
                    req = SimpleNamespace(
                        full_untruncated_fill_ids=[1] * 16384,
                        prefix_len=0,
                        sampling_params=SimpleNamespace(max_new_tokens=128),
                        output_ids=[],
                        kv=SimpleNamespace(kv_committed_len=2048),
                        origin_input_ids=[1] * 16384,
                    )
                    result = admit_whole_prefill(start, scheduler, adder, req)
                    self.assertEqual(
                        result.scan_verdict,
                        AddReqResult.CONTINUE if index < 8 else AddReqResult.NO_TOKEN,
                    )
                    self.assertEqual(result.admitted, index < 8)
                    self.assertEqual(len(adder.can_run_list), min(index + 1, 8))
                    self.assertEqual(budget.total_offset, required * min(index + 1, 8))
                    self.assertEqual(scheduler.prefill_admission_no_token, index == 8)
                    scheduler.disagg_carry_queue = adder.can_run_list[:]

    def test_targets_do_not_preempt_a_replenished_single_request(self):
        cfg = RoleSwitchControllerConfig(2, target_carry_count=1, target_carry_tokens=1)
        policy = PrefillFirstPolicy()
        status = dict(
            role="prefill",
            ready_carry_count=8,
            ready_carry_tokens=131072,
            role_dwell_s=10,
            oldest_ready_age_s=100,
            prefill_capacity_blocked=False,
        )
        self.assertIsNone(
            policy.choose_target({**status, "queues": {"waiting": 1}}, cfg)
        )
        self.assertEqual(policy.choose_target({**status, "queues": {}}, cfg), "decode")
        self.assertEqual(
            policy.choose_target(
                {**status, "queues": {"waiting": 1}, "prefill_capacity_blocked": True},
                cfg,
            ),
            "decode",
        )


if __name__ == "__main__":
    unittest.main()
