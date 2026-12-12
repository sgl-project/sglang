"""Transitional inline parity suite; not evidence of runtime support."""

import argparse
import unittest
from dataclasses import replace
from types import SimpleNamespace

import msgspec

from sglang.srt.disaggregation.role_switch.local.role_switch_agent import (
    RoleSwitchAgent,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    fixed_dsv4_capabilities,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_controller import (
    RoleSwitchController,
    RoleSwitchControllerConfig,
    choose_target,
    parse_controller_config,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_policy import create_policy
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def status(**changes):
    values = dict(
        role="prefill",
        ready_carry_count=1,
        ready_carry_tokens=100,
        prefill_capacity_blocked=False,
        oldest_ready_age_s=0,
        role_dwell_s=10,
        safe_to_switch=True,
        pending_prefill_count=0,
        decode_idle_for_s=0,
        unhealthy=False,
    )
    return {**values, **changes}


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = RoleSwitchControllerConfig(2)

    def test_watermarks_do_not_override_capacity_driven_prefill(self):
        self.assertIsNone(choose_target(status(), self.cfg))
        self.assertIsNone(
            choose_target(status(), replace(self.cfg, target_carry_tokens=100)),
        )
        self.assertEqual(choose_target(status(queues={}), self.cfg), "decode")

    def test_age_requires_min_batch_but_capacity_bypasses_batch_and_dwell(self):
        cfg = replace(self.cfg, min_carry_batch=4)
        self.assertIsNone(choose_target(status(oldest_ready_age_s=100), cfg))
        self.assertEqual(
            choose_target(status(prefill_capacity_blocked=True, role_dwell_s=0), cfg),
            "decode",
        )

    def test_pending_preempts_before_idle_grace_drain_and_dwell(
        self,
    ):
        self.assertEqual(
            choose_target(status(role="decode", pending_prefill_count=1), self.cfg),
            "prefill",
        )
        for change in ({"safe_to_switch": False}, {"role_dwell_s": 0}):
            self.assertEqual(
                choose_target(
                    status(role="decode", pending_prefill_count=1, **change), self.cfg
                ),
                "prefill",
            )
        self.assertIsNone(choose_target(status(role="decode"), self.cfg))
        self.assertEqual(
            choose_target(status(role="decode", decode_idle_for_s=1), self.cfg),
            "prefill",
        )

    def test_manual_is_explicit_only(self):
        self.assertIsNone(
            create_policy("manual").choose_target(
                status(prefill_capacity_blocked=True), self.cfg
            )
        )

    def test_config_fails_fast(self):
        for changes in (
            {"policy": "cluster_pd_ratio"},
            {"policy": []},
            {"min_carry_batch": 0},
            {"min_carry_batch": True},
            {"target_carry_tokens": -1},
            {"target_carry_tokens": 1.5},
            {"pending_prefill_max_requests": 0},
            {"pending_prefill_timeout_s": 0},
            {"decode_idle_grace_s": -1},
            {"switch_cooldown_s": -1},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                parse_controller_config({"decode_cuda_graph_memory_gb": 2, **changes})

    def test_capabilities_wire_and_coordinator_rank_coverage(self):
        caps = fixed_dsv4_capabilities()
        self.assertEqual(caps.prefill.attn_cp_size, caps.decode.attn_dp_size)
        self.assertEqual(caps.snapshot_ranks, (0, 1, 2, 3))
        self.assertEqual(
            msgspec.msgpack.decode(msgspec.msgpack.encode(caps), type=type(caps)), caps
        )
        altered = msgspec.structs.replace(caps, snapshot_ranks=(0, 1))
        controller = RoleSwitchController(
            SimpleNamespace(), self.cfg, capabilities=altered
        )
        self.assertEqual(controller.expected_ranks, (0, 1))
        controller.handle_snapshot(SimpleNamespace(state={"rank": 2}))
        self.assertFalse(controller.snapshots)
        agent = RoleSwitchAgent(
            SimpleNamespace(
                _pd_role_capabilities=caps,
                disaggregation_mode=SimpleNamespace(value="prefill"),
                _pd_snapshot_endpoint="ipc://test",
            )
        )
        info = agent.describe()
        self.assertEqual(info["snapshot_endpoint"], "ipc://test")
        self.assertEqual(info["pending_prefill_distribution"], "replicated")


if __name__ == "__main__":
    unittest.main()
